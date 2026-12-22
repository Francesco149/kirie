"""The rig: cels + landmarks -> a model. No part of it is drawn for one character; what differs per character comes from the
landmarks (face.json) and the few switches in cast.toml.

    BodyTurn (warp: body angles) > Breath (warp) > [BustR > BustL (warps)] > body
                                                 > Skull (rotation: roll) > head, and one turn warp per kind of depth > features, hair, extras"""
import json
import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from .cast import FEATURES
from .cels import rgba
from .finish import _neck_on, cel, tips
from .face import load
from .model import Model, grid, strip
from .pose import EAR, Arm, Body, Chest, Figure, Head, ROLL, ss
from . import arms, even, whole
from .gates import LIM
from .worn import Hat, Solid, reach, seated

X5, Y5 = (-30, -15, 0, 15, 30), (-30, -15, 0, 15, 30)
NAMES = {"eye_white": "EyeWhite", "iris": "Iris", "lash_low": "LashLow", "crease": "Crease", "lash_up": "LashUp", "lash_shut": "LashShut", "brow": "Brow"}
SIDE = {"L": "R", "R": "L"}                                                           # the picture's left is the character's right


def _at(far, k): return far[k][0], k


def scaled(a, box, scale):
    """a cel at a smaller size, its edge kept clean"""
    if scale == 1: return a, box
    p = a.astype(np.float32); p[..., :3] *= p[..., 3:] / 255; p = cv2.resize(p, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA); al = p[..., 3:]; a = np.dstack([np.where(al > .5, p[..., :3] * 255 / np.maximum(al, .5), 0), al]).round().clip(0, 255).astype(np.uint8); a[a[..., 3] < 3] = 0; return a, (box[0], box[1], box[2] / scale)


def _tucked(a, box, b, bbox):
    """legs under a short skirt: above its two lower corners (where it is widest) nothing of them looks out beside the cloth, only between its edges: a slit stays open"""
    al = b[..., 3] > 128; y = np.arange(a.shape[0]) * box[2] + box[1]; j = np.round((y - bbox[1]) / bbox[2]).astype(int); ok = (j >= 0) & (j < al.shape[0]); ok[ok] &= al[j[ok]].any(1)
    if not ok.any(): return a, lambda v: v
    r = al[j[ok]]
    edges = [r.argmax(1), r.shape[1] - 1 - r[:, ::-1].argmax(1)]
    edges = np.array(edges) * bbox[2] + bbox[0]
    rows = np.flatnonzero(ok)
    x = np.arange(a.shape[1]) * box[2] + box[0]
    a = a.copy(); a[:rows[0]] = 0
    centre = edges.mean(axis=1).mean()
    darts = []
    for side, edge in zip((-1, 1), edges):
        corner = np.argmax(side * edge)
        row = rows[corner]
        # If the hip is wider than its hem, a horizontal cut at the
        # corner leaves a shelf with no outline. Ease the intact outline
        # in under the corner, releasing the fit down the thigh.
        cols = np.flatnonzero(a[row, :, 3] > 128)
        excess = side * (x[cols[0 if side < 0 else -1]] - edge[corner]) if len(cols) else 0
        radius = abs(edge[corner] - centre)
        take = min(excess + 12, .26 * radius) if excess > 6 else 0
        if take: darts.append((side, radius, take, y[row]))
        for k, x_ in zip(rows[:corner + 1], edge):
            a[k, side * (x - x_) > take - 10] = 0

    def fit(V):
        Q = V.copy()
        for side, radius, take, hem in darts:
            u = side * (V[:, 0] - centre) / radius
            Q[:, 0] -= side * take * ss(.15, 1, u) * (1 - ss(.18, 1.28, (V[:, 1] - hem) / radius))
        return Q
    return a, fit


def _limb(q, far, B, m, add, P, phys, S, size, poses):
    """one part of a whole figure besides the torso: the legs, an arm, a skirt, something that hangs from a belt"""
    c, box = far[q]; over = c.parts[q].get("derived")
    if over: c.rigged[over](q); return                                                     # a piece of another cel that lies further forward: the same movement
    a = cel(c, q)
    fit = lambda v: v
    if c.parts[q].get("tucked"): a, fit = _tucked(a, box, cel(*_at(far, "body")), far["body"][1])
    a, box = scaled(a, box, S); pt = c.parts[q]; id = "".join(w.title() for w in q.split("_")); sp = pt.get("swing"); W_, H_ = size; R = B.R; shift = lambda q_: (lambda p, V: V)
    if q in ("arm_r", "arm_l"):
        A = Arm(a[..., 3], box, -1 if q == "arm_r" else 1, B.cx, {k: np.array(v) * [W_, H_] for k, v in pt.get("joints", {}).items()}); s = q[-1].upper(); far_ = float(pt.get("reach", 1.0)); X = dict(ParamBodyAngleX=(-10, 0, 10), ParamBodyAngleY=(-10, 0, 10), ParamBodyAngleZ=(-10, 0, 10), ParamBreath=(0, 1))
        for k, r in ((f"ParamArm{s}A", 30), (f"ParamArm{s}B", 30), (f"ParamHand{s}", 10)): P(k, -r, r)      # the names of Live2D's standard list; + spreads the arm
        if "ParamSwingArms" not in m.params: P("ParamSwingArms", -1, 1); P("ParamSwingArmsTip", -1, 1); phys.hang("Arms", [("ParamBodyAngleX", 60, "X"), ("ParamBodyAngleZ", 50, "Angle"), ("ParamBodyAngleY", 25, "X")], ("ParamSwingArms", "ParamSwingArmsTip"), .5 * np.hypot(*(A.tip - A.S)))      # (an arm is held, not hung: half as long)
        m.warp(f"Carry{s}", None, _rect(a, box, .25), 12, 6, X, lambda p, g: A.carry(g, B, p["ParamBodyAngleX"], p["ParamBodyAngleY"], p["ParamBodyAngleZ"], p["ParamBreath"]))
        shoulder = ({f"ParamArm{s}A": (-30, 0, 30), "ParamSwingArms": (-1, 0, 1), **({"ParamSwingArmsTip": (-1, 0, 1)} if A.side > 0 else {})}, lambda p: -A.side * (26 if p[f"ParamArm{s}A"] > 0 else 5) * far_ * p[f"ParamArm{s}A"] / 30 - 4 * (late(p["ParamSwingArms"], p["ParamSwingArmsTip"])[0] if A.side > 0 else p["ParamSwingArms"])); m.rotation(f"Shoulder{s}", f"Carry{s}", A.S, *shoulder)
        elbow = ({f"ParamArm{s}B": (-30, 0, 30), "ParamSwingArmsTip": (-1, 0, 1)}, lambda p: -A.side * ((30 if p[f"ParamArm{s}B"] > 0 else 8) * p[f"ParamArm{s}B"] / 30 + 5 * p["ParamSwingArmsTip"] * A.side * (.75 if A.side > 0 else 1))); hangs = poses.hang(q[-1], A, f"Shoulder{s}", shoulder, elbow, cel(c, q), far[q][1])      # (arms.py: with poses, what the arm hangs on can switch it off)
        loose = pt.get("drape", True) and A.hangs(a[..., 3], box); swung = {f"ParamArm{s}B": (-30, 0, 15, 30), f"ParamHand{s}": (-10, 0, 10), "ParamSwingArmsTip": (-1, 0, 1), **({f"ParamArm{s}A": (-30, 0, 30)} if loose else {})}
        def fn(p, V):
            e, h, t = p[f"ParamArm{s}B"] / 30, p[f"ParamHand{s}"] / 10, p["ParamSwingArmsTip"] * A.side * (.75 if A.side > 0 else 1)
            if loose: return A.hang(V, (22 if e > 0 else 8) * e + 3 * t, 12 * h + 2 * t, 6 * t, (26 if p[f"ParamArm{s}A"] > 0 else 5) * far_ * p[f"ParamArm{s}A"] / 30)
            if pt.get("drape"): return A.drape(V, (22 if e > 0 else 8) * e + 3 * t, 12 * h + 2 * t, 6 * t)      # (a panel beside the hand, not below it)
            return A.bend(V, (30 if e > 0 else 8) * e + 5 * t, 16 * h + 4 * t)
        add(id, a, box, hangs, 50, swung, fn); c.rigged = {**getattr(c, "rigged", {}), q: lambda o_: add(id + "Over", *scaled(cel(c, o_), far[o_][1], S), hangs, 50, swung, fn)}; poses.uppers(q[-1]); return A
    if not sp: add(id, a, box, "Breath", 80, {}, lambda p, V: fit(V)); return
    n1, n2 = f"ParamSwing{id}", f"ParamSwing{id}Tip"; P(n1, -1, 1); P(n2, -1, 1); x0, y0, x1, y1 = _rect(a, box, 0); L = long = y1 - y0; amp = np.radians(sp.get("amount", .75 * _amount(L, R)))
    if sp.get("root") == "waist":                                                         # cloth that hangs from a waistband all the way round: it sways, and the side it swings to flares while the other one closes
        def fn(p, V): q_ = np.clip((V[:, 1] - y0) / L, 0, 1); u = (V[:, 0] - (x0 + x1) / 2) / ((x1 - x0) / 2); s, t = p[n1], p[n2]; d = L * amp * (s * q_ ** 1.5 + .8 * t * np.clip((q_ - .3) / .7, 0, 1) ** 1.8); return V + np.c_[d * (1 + .45 * u * np.sign(s + t)), -np.abs(d) * .10 - .05 * L * amp * 10 * (s * u) * q_ ** 2]
        drive = [("ParamBodyAngleX", 70, "X"), ("ParamBodyAngleZ", 45, "Angle"), ("ParamBodyAngleY", 25, "X")]
    elif sp.get("fan"):                                                                   # several tails (wings, ribbons) on one cel: each curls about its own root, no two quite alike, and between them the picture goes over from one to the other
        o_ = np.array(box[:2]); T = [np.array(t_, float) * [a.shape[1] * box[2], a.shape[0] * box[2]] + o_ for t_ in sp["fan"]]; long = max(np.hypot(*np.diff(t_, axis=0).T).sum() for t_ in T); wide = float(sp.get("wide", .10)) * L; pin = sp.get("pin", .12)
        # A nearest-segment projection jumps between the sides of each
        # hooked tip. Blend arc lengths over a soft neighbourhood instead.
        def field(V, path):
            arc = np.r_[0, np.cumsum(np.hypot(*np.diff(path, axis=0).T))]
            u = np.linspace(0, 1, 41)
            line = np.stack([np.interp(u * arc[-1], arc, c) for c in path.T], 1)
            d = np.hypot(*(V[:, None] - line).transpose(2, 0, 1))
            near = d.min(1)
            w = np.exp(-.5 * (d ** 2 - near[:, None] ** 2) / wide ** 2)
            along = (w @ u) / w.sum(1)
            return near, np.clip((along - pin) / (.94 - pin), 0, 1)

        def fn(p, V):
            D, G = [], []
            for i, path in enumerate(T):
                dist, u = field(V, path)
                # Carry the whole fan on the first weight. Vary how early
                # each plume follows; open opposing tips on the second.
                side = np.sign(path[-1, 0] - path[0, 0]) or 1
                phase = 1.1 * i
                lead = .87 + .26 * np.cos(phase)
                trail = .56 + .25 * np.sin(phase)
                an = amp * (p[n1] * lead * u + p[n2] * side * trail * ss(.28, 1, u))
                x, y = (V - path[0]).T
                G.append(path[0] + np.c_[x * np.cos(an) - y * np.sin(an), x * np.sin(an) + y * np.cos(an)])
                D.append(dist)
            w = np.exp(-(np.array(D) - np.min(D, 0)) / wide)
            return np.sum(w[..., None] * G, axis=0) / w.sum(0)[:, None]
        drive = [("ParamBodyAngleX", 60, "X"), ("ParamBodyAngleZ", 45, "Angle"), ("ParamBodyAngleY", 25, "X"), ("ParamBreath", 35, "X")]
    else:
        al = a[..., 3] > 60; i = np.flatnonzero(al.any(1))[0]; r = np.array([np.flatnonzero(al[i]).mean() * box[2] + box[0], i * box[2] + box[1]]) if sp.get("root", "top") == "top" else np.array(sp["root"], float) * [W_, H_]; pin = sp.get("pin", .05)
        def fn(p, V): d = V - r; q_ = np.clip((np.hypot(*d.T) / L - pin) / (1 - pin), 0, 1.1); an = -amp * (p[n1] * q_ ** .7 + p[n2] * .9 * np.clip((q_ - .35) / .65, 0, 1.2) ** 1.5); return r + np.c_[d[:, 0] * np.cos(an) - d[:, 1] * np.sin(an), d[:, 0] * np.sin(an) + d[:, 1] * np.cos(an)]
        drive = WORN
    phys.hang(id, drive, (n1, n2), long, sp.get("length")); add(id, a, box, "Breath", 50, {n1: (-1, 0, 1), n2: (-1, 0, 1)}, fn)


def polyfit(x, y, n): return np.polynomial.Polynomial.fit(x, y, n)


class Eye:
    """One eye's curves. The lid line travels from the drawn upper edge T to a closed line C (or the smiling one S)."""
    def __init__(self, e, side):
        U, L = np.array(e["upper"]), np.array(e["lower"]); self.x0, self.x1 = e["x"]; self.w = self.x1 - self.x0; self.side = side; x = np.linspace(self.x0, self.x1, 80)
        self._t = (U[:, 0], U[:, 1]); self._b = (L[:, 0], L[:, 1]); t, b = np.interp(x, *self._t), np.interp(x, *self._b); self.h = float((b - t).max()); i = slice(4, -4)
        self._c = polyfit(x[i], t[i] * .20 + b[i] * .80, 2); self.cy = float(self._c((self.x0 + self.x1) / 2)); self.iris = e.get("iris"); self._l = None; self._r = {}
    def u(self, x): return np.clip((np.asarray(x, float) - self.x0) / self.w, 0, 1)
    def T(self, x): return np.interp(x, *self._t)
    def B(self, x): return np.interp(x, *self._b)
    def C(self, x):
        """the closed line; past the corners it runs on along its own slope"""
        x = np.asarray(x, float); c = np.clip(x, self.x0, self.x1); return self._c(c) + np.clip(self._c.deriv()(c), -.45, .45) * (x - c) * .8
    def lid(self, x):
        """what the upper lash is measured from: the edge of the white, and past its corners the middle of the lash itself"""
        x = np.asarray(x, float)
        if self._l is None: return self.T(x)
        return np.where((x < self.x0) | (x > self.x1), np.interp(x, *self._l), self.T(x))
    def follow(self, a, box):
        """learn the lash's own middle line outside the white"""
        al = a[..., 3] > 100; xs = np.flatnonzero(al.any(0)); X = xs * box[2] + box[0]; y = np.array([np.flatnonzero(al[:, i]).mean() for i in xs]) * box[2] + box[1]; y = nd.gaussian_filter1d(y, 6)
        for e, s in ((self.x0, X < self.x0), (self.x1, X > self.x1)):
            k = np.exp(-np.abs(X - e) / (.12 * self.w)); y = np.where(s, y + k * (self.T(e) - np.interp(e, X, y)), y)
        self._l = (X, y)
    def S(self, x): x = np.asarray(x, float); u = (x - self.x0) / self.w; a, b = self._c(self.x0), self._c(self.x1); v = np.clip(2 * u - 1, -1.35, 1.35); return a + (b - a) * np.clip(u, -.2, 1.2) + .10 * self.h - .52 * self.h * (1 - v ** 2)
    def shut(self, x, s): return self.C(x) + (self.S(x) - self.C(x)) * s
    def top(self, x, o, s): return self.shut(x, s) + (self.lid(x) + .05 * self.h * s - self.shut(x, s)) * o

    def hood(self, x, amount, lower=False):
        """Narrow the aperture most towards the nose, keeping the outer
        corner high. Both lash lines share the tilt; the pinch follows the
        local height so it runs out where the two edges meet."""
        u = self.u(x)
        t = ss(0, .90, u if self.side == "L" else 1 - u)
        dy = self.h * (.78 * t - .11)
        if lower:
            dy -= (.58 + .85 * t) * (self.B(x) - self.T(x))
        return amount * dy

    def rise(self, x, o, s):
        """how far the lower lid comes up: one smooth lift for the white's edge and the lower lashes alike"""
        k = (round(float(o), 4), round(float(s), 4))
        if k not in self._r:
            u = np.linspace(self.x0 + .12 * self.w, self.x1 - .12 * self.w, 30); up = self.shut(u, s) + (self.B(u) - .30 * self.h * s * (1 - (2 * self.u(u) - 1) ** 2) - self.shut(u, s)) * o; self._r[k] = polyfit(u, up - self.B(u), 2)
        return self._r[k](np.clip(x, self.x0 + .06 * self.w, self.x1 - .06 * self.w))
    def low(self, x, o, s): return self.B(x) + self.rise(x, o, s)


def paint_stroke(n=512, m=48, taper=.07, gap=0.0):
    """a pen stroke lying flat, as a coverage picture: thin at both ends, full in the middle"""
    S = 4; u = np.linspace(0, 1, n * S); half = .5 * np.clip(np.minimum(u, 1 - u) / taper, 0, 1) ** .5 * .50 + .12; v = (np.arange(m * S) + .5) / (m * S) - .5
    a = np.abs(v)[:, None] < half[None]
    if gap: a &= np.abs(u - .5)[None] > gap / 2
    return cv2.resize(a.astype(np.float32), (n, m), interpolation=cv2.INTER_AREA)


def flat(cov, rgb): return np.dstack([np.full((*cov.shape, 3), rgb, np.uint8), (np.clip(cov, 0, 1) * 255).round().astype(np.uint8)])


class Mouth:
    """Drawn in code, in the character's own ink: a lip line above, one below, the dark inside between them, tongue and teeth
    clipped by it. Two numbers shape it (open, form), so no shape is ever cross-faded into another."""
    STYLES = dict(plain={}, small=dict(wide=.8, deep=.85), wide=dict(wide=1.12), cat=dict(cat=1.0), fang=dict(fang=1, wide=1.09, deep=1.16))
    def __init__(self, f, style="plain", smirk=0):
        if not 0 <= smirk <= .35: raise ValueError("smirk must be between 0 and 0.35")
        self.smirk = smirk
        m = f["mouth"]; L = np.array(m["line"]); self.L = L; self.mx, self.a = float(L[:, 0].mean()), float(np.ptp(L[:, 0]) / 2); self.my = float(L[:, 1].mean()); self.lw = max(m["width"], .012 * f["head"]["R"])
        self.ink, self.skin, self.strips = np.array(m["color"]), np.array(m["skin"]), m["strips"]; self.st = self.STYLES.get(style, {}); self.room = f["head"]["chin"] - self.my
    def rest(self, t): return np.interp(t, np.linspace(-1, 1, len(self.L)), self.L[:, 1])
    def curves(self, t, o, f):
        """t -1..1 along the mouth -> x, y of the upper and of the lower line"""
        if self.st.get("fang"):
            return self._speak(t, o, f)
        a = self.a * (1 + .16 * max(f, 0) - .14 * max(-f, 0)) * self.st.get("wide", 1) * (1 - .10 * o * (1 - .8 * max(f, 0))) ; x = self.mx + a * t; q = 1 - t * t
        r_ = self.rest(t); r_ = r_.mean() + (r_ - r_.mean()) * (1 - .9 * max(-f, 0)); y = r_ + self.a * ((.10 * q - .16 * t * t) * max(f, 0) + (.17 * t * t - .07 * q) * max(-f, 0))
        if self.st.get("cat"): y = y + self.a * .16 * (np.abs(np.sin(np.pi * t)) - .5) * self.st["cat"]
        D = min(.98 * self.a, .56 * self.room) * self.st.get("deep", 1); p = 2.0 + .8 * max(f, 0) + .9 * max(-f, 0)
        up = y - o * D * .12 * q * (1 - .9 * max(f, 0)); dn = y + o * D * (1 + .02 * f) * (1 - .18 * max(-f, 0)) * np.clip(1 - np.abs(t) ** p, 0, 1) ** (.62 if f >= 0 else .5); return x, up, dn

    def _speak(self, t, o, f):
        """Relax the drawn smile into two arcs with common corners. In
        particular, don't carry the upper lip's little dip down the jaw."""
        smile, pout = max(f, 0), max(-f, 0)
        q = np.clip(1 - t*t, 0, 1)
        spread = 1 + .16 * smile - .14 * pout
        part = ss(0, .5, o)
        # A rounded vowel draws in further than an open grin.
        half = self.a * self.st["wide"] * spread * (1 - (.26 - .17 * smile) * part)
        x = self.mx + half * t
        shut = (self.rest(t) - self.my) * (1 - .9 * pout)
        shut += self.a * ((.10 * q - .07 * t*t - .04 * t) * smile + (.17 * t*t - .07 * q) * pout)
        if self.smirk and smile:
            # Keep the little break between the two strokes. Curl up the
            # fang side more, releasing into the usual parted smile. All
            # lip bands and the opening share this same line.
            curl = .25 * t*t + .75 * np.maximum(t, 0) ** 1.5
            shut -= self.a * self.smirk * smile * (curl - .15 * q)
        # Lift the fang side a little more. As she opens, the corners
        # release and the top lip bows over the teeth.
        corners = .04 - .12 * smile + .13 * pout - .06 * smile * t + .10 * o
        bow = (.24 - .10 * smile + .10 * pout + .09 * o) * q ** .68
        upper = self.my + (1 - part) * shut + part * self.a * (corners - bow)
        depth = min(.98 * self.a, .56 * self.room) * self.st["deep"]
        opening = np.interp(o, [0, .05, .12, .30, .5, 1], [0, .034, .10, .38, .67, 1])
        gap = opening * depth * (1 - .14 * pout) * q ** (.56 + .18 * smile)
        return x, upper, upper + gap


def build(cast, f, out, atlas=4096):
    H = Head(f); o = cast.t; R, cx = H.R, H.cx; W_, H_ = f["size"]; far = whole.parts(cast)      # far: the parts that come from the sheets of a whole figure
    if far:
        torso = _neck_on(cel(*_at(far, "body")), far["body"][1], H); w = json.loads((cast.run / "whole.json").read_text()); line, crotch = whole.outline(cast, far); B = Figure(f, torso[..., 3], o, far["body"][1], line, crotch or w["tips"], w["soles"])
        at = [min([0.0] + [b[0] for _, b in far.values()]) - .05 * W_, 0.0]; m = Model(out, (round(max([W_] + [b[0] + c.sheet_size()[0] * b[2] for c, b in far.values()]) + .05 * W_ - at[0]), round(w["soles"] * 1.012)), at)
    else: m = Model(out, f["size"]); body, _ = load(cast, "body"); B = Body(f, body[..., 3], o)
    B.chest_ = C_ = Chest(o["bust"], (W_, H_)) if o.get("bust") else None
    P = lambda *a, **k: m.param(*a, **k)
    for k in "XYZ": P(f"ParamAngle{k}", -30, 30)
    for s in "LR": P(f"ParamEye{s}Open", 0, 1, 1); P(f"ParamEye{s}Smile", 0, 1)
    P("ParamEyeBallX", -1, 1); P("ParamEyeBallY", -1, 1)
    for s in "LR":
        for k in ("Y", "Angle", "Form"): P(f"ParamBrow{s}{k}", -1, 1)
    P("ParamMouthForm", -1, 1); P("ParamMouthOpenY", 0, 1); P("ParamCheek", 0, 1)
    for k in "XYZ": P(f"ParamBodyAngle{k}", -10, 10)
    P("ParamBreath", 0, 1)
    for k in ("ParamHairFront", "ParamHairSide", "ParamHairSideTip", "ParamHairBack", "ParamHairBackTip"): P(k, -1, 1)

    M = .16 * W_; all_ = (-M, -M, W_ + M, H_ + M) if not far else (m.at[0], -M, m.at[0] + m.W, m.H + .02 * m.H)
    m.warp("BodyTurn", None, all_, 44 if far else 26, 26 if far else 22, dict(ParamBodyAngleX=(-10, 0, 10), ParamBodyAngleY=(-10, 0, 10), ParamBodyAngleZ=(-10, 0, 10)), lambda p, g: B.sway(g, p["ParamBodyAngleX"], p["ParamBodyAngleY"], p["ParamBodyAngleZ"]))
    m.warp("Breath", "BodyTurn", all_, 24 if far else 10, 6, dict(ParamBreath=(0, 1)), lambda p, g: B.breath(g, p["ParamBreath"]))
    top = "Breath"; phys = Strings(R); m.brows = {}; m.pair = even.brows(cast, f, LIM["even_mend"])
    if C_:                                                                     # each side a weight of its own, with a tip that comes after it (pose.Chest)
        for i, s in enumerate("RL"):                                                      # HER right is on the picture's left
            n = [f"ParamBust{s}{q}" for q in ("X", "Y", "Tip")]; [P(q, -1, 1) for q in n]
            m.warp(f"Bust{s}", top, all_ if not far else _rect(torso, far["body"][1], .1), 34, 28, {q: (-1, 0, 1) for q in n}, lambda p, g, i=i, n=n: C_.move(g, i, *(p[q] for q in n))); top = f"Bust{s}"
            L = 8.6 if i else 7.6                                                          # no two are alike: two of one length swing as one for ever
            phys.append((f"Bust{s}X", [("ParamBodyAngleX", 60, "X"), ("ParamAngleX", 20, "X"), ("ParamBodyAngleZ", 40, "Angle")], [(n[0], 1, .9)], [(0, 0, 1, 1, 1, 0), (0, L, .955, .9, 1.35, L)]))
            phys.append((f"Bust{s}Y", [("ParamBodyAngleY", 60, "X"), ("ParamAngleY", 20, "X"), ("ParamBreath", 20, "X"), ("ParamBodyAngleX", 35, "X", i == 0)], [(n[1], 1, 1.0), (n[2], 2, .8)], [(0, 0, 1, 1, 1, 0), (0, L, .965, .9, 1.3, L), (0, 1.6 * L, .93, .8, 1.2, .6 * L)]))      # in a turn one side comes forward and up while the other goes back
    m.rotation("Skull", "Breath", H.pivot, dict(ParamAngleZ=(-30, 0, 30)), lambda p: ROLL * p["ParamAngleZ"] / 30)

    XY = dict(ParamAngleX=X5, ParamAngleY=Y5); turns = {}
    def turn(kind, rect, cells=(16, 16), name=None, sag=None):
        """the warp that turns parts of one kind of depth, made when first needed. `sag`: how what hangs keeps hanging when the head tilts, fn(points, ParamAngleZ)"""
        key = name or f"Turn{str(kind).title().replace('.', '_').replace('-', 'm')}"
        if key not in turns: m.warp(key, "Skull", rect, *cells, dict(**XY, ParamAngleZ=(-30, 0, 30)) if sag else XY, lambda p, g: H.turn(sag(g, p["ParamAngleZ"]) if sag else g, kind, p["ParamAngleX"], p["ParamAngleY"])); turns[key] = rect
        return key
    face_rect = (cx - 1.35 * R, H.eye - 1.1 * R, cx + 1.35 * R, H.chin + .45 * R); layer = {}

    def tex(k, scale=1.0):
        a, box = (torso, far["body"][1]) if far and k == "body" else load(cast, k)
        if (k == "hair_long" or cast.parts[k].get("from") in ("nobody", "behind")) and cast.parts[k].get("on") != "body" and not cast.parts[k].get("derived") and box[1] + a.shape[0] * box[2] >= H_ - 4: a = tips(a)      # hair that leaves the picture at the bottom
        if k == "hair_back" and (n := cast.parts[k].get("outer")):                         # an inside of another colour than the hair has (red under white) shows beside it when she turns, where one would see its outside: beyond `n` of its half width it has the front hair's shade
            hf = load(cast, "hair_front")[0]; hc = hf[..., :3][hf[..., 3] > 250].astype(np.float32); lum = hc @ [.3, .59, .11]; hc = np.median(hc[(lum > np.percentile(lum, 22)) & (lum < np.percentile(lum, 45))], 0); p = a[..., :3].astype(np.float32); al = a[..., 3] > 128; v = p.max(-1); full = np.percentile(v[al], 60); x = np.abs(np.arange(a.shape[1]) * box[2] + box[0] - cx); x = x / x[al.any(0)].max(); w = ss(n - .02, n + .02, x)[None, :, None]; a = a.copy(); a[..., :3] = (p * (1 - w) + hc * np.clip(v / full, 0, 1)[..., None] * w).round().clip(0, 255).astype(np.uint8)
        return scaled(a, box, scale)
    S = o.get("texture_scale", .75)
    if far and (overlap := far["body"][0].parts["body"].get("overlap")):
        # Two sheets of one continuous garment. They meet line for line,
        # but their large gradients need not have the same exposure.
        # Feather only the upper sheet, where the lower is already behind it.
        start = far["legs"][1][1]
        _, top_y, scale = far["body"][1]
        n = len(torso)
        start_row = max((start - top_y) / scale, n * (1 - overlap))
        if start_row >= n - 1: raise ValueError("overlap needs the legs behind the torso")
        torso = torso.copy()
        torso[..., 3] = np.rint(torso[..., 3] * ss(n - 1, start_row, np.arange(n))[:, None])

    def add(id, a, box, parent, step, axes, fn, clip=None, name=None, behind=None):
        name = name or id; x0, y0 = m.texture(name, a); V, Q, T = grid(a, step / box[2], box)
        if behind is not None: T = T[np.argsort(behind(*V[T].mean(1).T), kind="stable")]          # what lies further back is drawn first, so an ear slips behind the cheek
        m.mesh(id, parent, name, V, Q - [x0, y0], T, axes, lambda p: fn(p, V), clip); return V

    def swing(a, box, spec, names):
        """how a part hangs: -> fn(points, root sway, tip sway). Nothing moves at the root, and the curve leaves it with no kink. `roots`: a pair (earrings), each side from its own."""
        roots = np.array(spec.get("roots") or [spec.get("root") or spec["along"][0]], float) * [W_, H_]; ys, xs = np.nonzero(a[::4, ::4, 3] > 60); pts = np.c_[xs * 4 * box[2] + box[0], ys * 4 * box[2] + box[1]]; pin = spec.get("pin", .06); near = lambda P: np.argmin([np.hypot(*(P - r).T) for r in roots], 0)
        w = near(pts); Ls = np.array([max(float(np.percentile(np.hypot(*(pts[w == i] - r).T), 98)) if (w == i).any() else 1.0, 1.0) for i, r in enumerate(roots)]); amp = np.radians(spec.get("amount", _amount(max(Ls), R)))
        if spec.get("along"):                                                             # only a loose end of something stiff: what lies along the line from its first to its second point
            p0, p1 = np.array(spec["along"], float) * [W_, H_]; L = np.hypot(*(p1 - p0)); e_ = (p1 - p0) / L; wide = spec.get("wide", .16); far_ = reach(a, box, p1, L)
            def go(V, s, t): d = V - p0; u = d @ e_ / L; v = np.abs(d @ [-e_[1], e_[0]]) / L; q = np.clip(u, 0, 1.1) * (1 - ss(wide, 1.7 * wide, v)) * (1 - ss(1.1, 1.35, far_(V))); an = -(s * amp * q ** 1.4 + t * amp * .9 * np.clip((q - .35) / .65, 0, 1.2) ** 1.6); c, n = np.cos(an), np.sin(an); return p0 + np.stack([d[:, 0] * c - d[:, 1] * n, d[:, 0] * n + d[:, 1] * c], 1)
            return go
        if len(roots) == 2 and not spec.get("rigid"):                                      # two halves of one thing (long hair): each swings from its own root, and behind the head the one passes into the other
            one = [swing(a, box, {**{k_: v_ for k_, v_ in spec.items() if k_ != "roots"}, "root": list(r / [W_, H_])}, names) for r in roots]; mid = roots[:, 0].mean(); o_ = 1 if roots[1, 0] > roots[0, 0] else -1
            return lambda V, s, t: (lambda h: one[0](V, s, t) * (1 - h) + one[1](V, *late(s, t)) * h)(ss(-.4 * R, .4 * R, o_ * (V[:, 0] - mid))[:, None])
        def go(V, s, t):
            i = near(V); root, L = roots[i], Ls[i]; d = V - root; s, t = (np.where(i > 0, b_, a_) for a_, b_ in zip((s, t), late(s, t))); q = np.clip((np.hypot(d[:, 0], d[:, 1]) / L - pin) / (1 - pin), 0, 1.15); an = -(s * amp * (q ** .8 if not spec.get("rigid") else np.ones(len(V))) + t * amp * .9 * np.clip((q - .35) / .65, 0, 1.2) ** 1.6 * (0 if spec.get("rigid") else 1)); c, n = np.cos(an), np.sin(an); return root + np.stack([d[:, 0] * c - d[:, 1] * n, d[:, 0] * n + d[:, 1] * c], 1)
        return go

    def fall(V, spec):
        """The inside locks of very long hair continue below the portrait.
        Let them down behind the sleeves, leaving the outer curls in place.
        Bend in after lengthening, so even a long extension stays monotone."""
        start, end, extra = np.array(spec["fall"]) * H_
        x, y = V.T
        inner = ss(*np.array(spec["inside"]) * W_, np.abs(x - cx))
        drop = inner * extra * np.clip((y - start) / (end - start), 0, 1.15) ** 1.25
        sweep = float(spec.get("gather", 0)) * W_ * ss(start, end + extra, y + drop)
        # Open the narrower tips a little as they fall free of the arm.
        flare = .35 * ss(end - .08 * H_, end + extra, y + drop)
        axis = cx + np.sign(x - cx) * .26 * W_
        return np.c_[x - np.sign(x - cx) * sweep + flare * (x - axis), y + drop]

    def hang():
        """long hair and the inner hair behind it are one thing and move in one warp. It hangs from the skull and lies on the back: it belongs to both, so it is a child of the body and takes the head's angles itself"""
        # Lower curls should lag a tilt, not sweep the full arc of the skull.
        spec = cast.parts["hair_long"]
        carry = spec.get("carry", .22)
        if "TurnHairLong" not in m.def_:
            r = np.array([_rect(*tex(q, S), .15) for q in ("hair_long", "hair_back") if q in cast.parts])
            bottom = r[:, 3].max()
            rows = 30
            if "fall" in spec:
                # Cover the full drop; extrapolating beyond the last grid row
                # magnifies the tiny differences between adjacent vertices.
                bottom += H_ * spec["fall"][2] * 1.2
                rows = 44
            rect = (r[:, 0].min(), r[:, 1].min(), r[:, 2].max(), bottom)
            m.warp("TurnHairLong", "Breath", rect, rows, 12, dict(**XY, ParamAngleZ=(-30, 0, 30)),
                   lambda p, g: H.hang(g, p["ParamAngleX"], p["ParamAngleY"], p["ParamAngleZ"], keep=carry, inset=spec.get("temple_inset", 0)))
        return "TurnHairLong"

    # Tucked locks: one texture, one warp, two draw orders. Split at a row
    # of the grid so shared vertices have identical UVs and motion at all keys.
    tuck = cast.parts.get("hair_front", {}).get("tuck")
    if tuck is not None and cast.order.index("hair_front") < cast.order.index("head"):
        raise ValueError("tuck needs hair_front after head")

    outer = cast.parts.get("hair_front", {}).get("behind_shoulders")
    if outer and cast.order.index("hair_front") < cast.order.index("body"):
        raise ValueError("behind_shoulders needs hair_front after body")
    if outer and tuck is not None:
        raise ValueError("choose either tuck or behind_shoulders")

    def front_hair():
        a, box = tex("hair_front", S)
        hanging = tuck is not None or cast.parts["hair_front"].get("free_sides", False)
        move = _hang(H, a, box, hanging)
        parent = turn("tucked" if hanging else "hair", _rect(a, box, .12), (32, 28), "TurnHair", move.sag)
        axes = dict(ParamHairFront=(-1, 0, 1), ParamHairSide=(-1, 0, 1), ParamHairSideTip=(-1, 0, 1)); front_hair.long = move.long
        def fn(p, V): return move(V, p["ParamHairFront"], p["ParamHairSide"], p["ParamHairSideTip"])
        made["hair_front"] = ("HairFront", parent, 44, axes, fn)
        if tuck is None and not outer:
            add("HairFront", a, box, parent, 44, axes, fn)
            return
        offset = m.texture("HairFront", a)
        if outer:
            # Keep a margin of cells around the original alpha silhouette:
            # snapping columns sideways must not uncover the painted edge.
            Y, L, U = np.array(outer["parting"]).T
            pad = int(np.ceil((max(np.ptp(L), np.ptp(U)) * W_ + 24) / box[2]))
            mask = cv2.dilate(a[..., 3], np.ones((1, 2 * pad + 1), np.uint8))
            V, Q, T = grid(np.broadcast_to(mask[..., None], a.shape), 24 / box[2], box)
            # The outer hair goes behind the shoulders but the central locks
            # stay in front. Follow the parting between them, widening the
            # central window again below the outer tips. Same UVs on the seam.
            # Put a column exactly on each ink boundary, in the texture
            # as well as in space. A centroid split alone leaves saw teeth.
            for edge in (L, U):
                target = np.interp(V[:, 1] / H_, Y, edge) * W_
                col = V[np.abs(V[:, 0] - target.mean()).argmin(), 0]
                delta = target - col
                weight = ss(np.max(np.abs(delta)) * 2 + 25, 0, np.abs(V[:, 0] - col))
                V[:, 0] += weight * delta
                Q[:, 0] += weight * delta / box[2]
            x, y = V[T].mean(1).T / np.array([[W_], [H_]])
            below = (y >= Y[0]) & (y <= Y[-1]) & ((x < np.interp(y, Y, L)) | (x > np.interp(y, Y, U)))
            # Let the cut ends continue under the shoulder. Ease back to
            # the original front tips below it, with no jump across the split.
            start, end, release, extra = np.array(outer["extend"]) * H_
            if not (start < end < release and 0 <= extra < (release - end) / 1.5):
                raise ValueError("behind_shoulders: leave room below the extension")
            y = V[:, 1]
            y += extra * ss(start, end, y) * ss(release, end, y)
        else:
            V, Q, T = grid(a, 44 / box[2], box)
            below = V[T, 1].min(1) >= tuck * H_
        if below.all() or not below.any(): raise ValueError("tuck must be within the front hair")
        def section(name, tris):
            u, inv = np.unique(tris, return_inverse=True)
            m.mesh(name, parent, "HairFront", V[u], Q[u] - offset, inv.reshape(-1, 3), axes, lambda p: fn(p, V[u]))
        section("HairTucked", T[below])
        return lambda: section("HairFront", T[~below])

    made, hats = {}, {}; poses = arms.rig(cast, B, m, P, S, phys)
    if poses.poses and not {f"arm_{p.side}" for p in poses.poses} <= set(far): raise ValueError("[arms] needs the whole figure (kirie whole): an upper body has no arm that could go")
    for k in cast.order:
        if cast.parts[k].get("shape") == "hat": _solid(cast, H, k, None, None, tex, (W_, H_), hats); H.cover = hats[k].cover()
    # Make the lobe pendants with the other accessories, but draw them
    # between tucked hair and cheek so that the far drop can pass behind it.
    behind = [k for k in cast.order if cast.parts[k].get("behind_cheek")]
    order = [k for k in cast.order if k not in behind]
    if behind: order[order.index("head"):order.index("head")] = behind
    pendants = []
    mouth_after = next((k for k in reversed(order) if k in FEATURES and k != "brow"), "brow")      # (brows may lie over the fringe, the mouth never does)
    for k in order:
        pt = cast.parts[k]
        if pt.get("derived"):                                                         # a piece of another cel that lies further forward: the same mesh function, the same warp
            if pt["derived"] in FEATURES: _feature(cast, f, H, m, pt["derived"], turn("brow" if pt["derived"] == "brow" else "lash", face_rect, (18, 18), "TurnBrow" if pt["derived"] == "brow" else "TurnLash"), over=k); continue
            id, T_, step, ax, fn = made[pt["derived"]]; a, box = tex(k, S); add(id + "Over", a, box, T_, step, ax, fn); continue
        if k == "body":
            if outer: draw_fringe = front_hair()
            for q in far or ["body"]:
                if q == "body_over": add("BodyOver", *scaled(cel(far[q][0], q), far[q][1], S), top, 56, {}, lambda p, V: V); continue
                if q != "body": _limb(q, far, B, m, add, P, phys, S, (W_, H_), poses); continue
                a, box = tex(k, S); x0, y0 = m.texture("Body", a); st = 40 if B.chest_ else 56; V, Q, T = grid(a, st / box[2], box)      # round things want points
                up = V[T][:, :, 1].min(1) < B.nape                                         # two meshes over one picture: only the neck needs the head's angles, and where they meet nothing moves
                made[k] = ("Body", top, st, dict(ParamAngleX=(-30, 0, 30), ParamAngleY=(-30, 0, 30), ParamAngleZ=(-30, 0, 30)), lambda p, V: B.neck_follow(V, H, p["ParamAngleX"], p["ParamAngleY"], p["ParamAngleZ"]))
                for id, tri, ax in (("Body", T[~up], {}), ("Neck", T[up], dict(ParamAngleX=(-30, 0, 30), ParamAngleY=(-30, 0, 30), ParamAngleZ=(-30, 0, 30)))):
                    u, inv = np.unique(tri, return_inverse=True); m.mesh(id, top, "Body", V[u], Q[u] - [x0, y0], inv.reshape(-1, 3), ax, lambda p, V=V[u]: B.neck_follow(V, H, p.get("ParamAngleX", 0), p.get("ParamAngleY", 0), p.get("ParamAngleZ", 0)))
        elif k == "hair_back":
            a, box = tex(k, S)
            ys = np.flatnonzero(a[..., 3].any(1)) * box[2] + box[1]; y0, y1 = max(ys[0], H.eye), ys[-1]; L = max(y1 - y0, .4 * R); sp = pt.get("swing"); r = _rect(a, box, .12); T_ = hang() if "hair_long" in cast.parts else turn("back", r, (16, 16), "TurnHairBack")
            if sp:
                go = swing(a, box, sp, None); fn = lambda p, V, go=go: go(V, p["ParamHairBack"], p["ParamHairBackTip"])
            else:
                def fn(p, V, y0=y0, L=L):
                    if "hair_long" in cast.parts: return V                                # hidden behind long hair it is only there so that nothing shows through: it does not swing out from behind it
                    q = np.clip((V[:, 1] - y0) / L, 0, 1.1); s, t = _sides(H, V[:, 0], p["ParamHairBack"], p["ParamHairBackTip"]); d = s * .15 * L * q ** 1.7 + t * .10 * L * np.clip((q - .4) / .6, 0, 1.2) ** 1.6; return V + np.c_[d, -d * d / (2.2 * L)]
            made[k] = ("HairBack", T_, 56, dict(ParamHairBack=(-1, 0, 1), ParamHairBackTip=(-1, 0, 1)), fn); add("HairBack", a, box, *made[k][1:])
            phys.hang("HairBack", HAIR, ("ParamHairBack", "ParamHairBackTip"), L, (sp or {}).get("length"))
        elif k == "head":
            poses.lowers("body"); a, box = tex(k, S)
            def fn(p, V):
                j = p["ParamMouthOpenY"] * .05 * (H.chin - H.eye) * ss(H.mouth - .15 * R, H.chin, V[:, 1]) * np.exp(-((V[:, 0] - cx) / (.75 * R)) ** 4); return H.turn(V + np.c_[j * 0, j], "face", p["ParamAngleX"], p["ParamAngleY"])
            inset = o.get("collar_shadow")
            if far and inset:
                _collar_shade(H, m, torso, far["body"][1], top, B, inset)
            if (w_ := float(o.get("chin_shadow", 1.0 if far or not _shaded(cast, H) else 0.0))) > 0: _neck_shadow(H, m, w_, cool=bool(inset))      # (an upper body's neck may have a painted one)
            whole_, ears = a, {}
            if H.ears: a, ears = _ears(H, a, box)
            for s, (e, _) in ears.items(): add(f"Ear{'R' if s < 0 else 'L'}", e, box, "Skull", .05 * R, dict(ParamAngleX=EARX, ParamAngleY=Y5), lambda p, V, s=s: (H.turn(V, "face", p["ParamAngleX"], p["ParamAngleY"]), float(p["ParamAngleX"] * s < 17)), behind=H.face)
            if tuck is not None: draw_fringe = front_hair()
            for args in pendants: add(*args)
            add("Head", a, box, "Skull", .05 * R, dict(**XY, ParamMouthOpenY=(0, 1)), fn, behind=H.face)
            if ears: _far_cheek(H, m, whole_, box, ears)
            if o.get("hair_shadow", .5) and "hair_front" in cast.parts: _shadow(cast, f, H, m, add, turn, o.get("hair_shadow", .5))
            if (cast.run / "tint.png").exists() and f.get("tint"):
                b = json.loads((cast.run / "face_box.json").read_text()); ta = np.asarray(Image.open(cast.run / "tint.png")).copy(); ta[ta[..., 3] < 4] = 0; add("SkinTint", ta, (b[0], b[1], (b[2] - b[0]) / ta.shape[1]), turn("face", face_rect, (18, 18), "TurnFace"), .10 * R, {}, lambda p, V: V, clip=["Head"])
            _cheeks(f, H, m, turn("face", face_rect, (18, 18), "TurnFace"))
        elif k in FEATURES:
            _feature(cast, f, H, m, k, turn("brow" if k == "brow" else "lash" if k in ("lash_up", "lash_low", "crease", "lash_shut") else "face", face_rect, (18, 18), {"brow": "TurnBrow", "lash_up": "TurnLash", "lash_low": "TurnLash", "crease": "TurnLash", "lash_shut": "TurnLash"}.get(k, "TurnFace")))
        elif k == "hair_front":
            if tuck is None and not outer: front_hair()
            else: draw_fringe()
            fringe, side = front_hair.long; phys.hang("HairFront", HAIR, ("ParamHairFront",), fringe); phys.hang("HairSide", HAIR, ("ParamHairSide", "ParamHairSideTip"), side)
        else:
            t = pt.get("tile"); a, box = tex(k, 1.0 if t else S); id = "".join(w.title() for w in k.split("_")); depth = {"hair_front": "hair", "hair_back": "back", "head": "face", "ear": EAR}.get(pt.get("rides"), pt.get("depth", "glasses" if k == "glasses" else "hair"))
            if pt.get("shape") or (depth == "hair" and not pt.get("rides") and pt.get("stiff", True)): depth = _solid(cast, H, k, a, box, tex, (W_, H_), hats)      # stiff, worn on the head or grown out of it: a solid of its own, pinned to the hair it touches
            if depth == EAR and (pt.get("swing") or {}).get("roots"):                        # hangs from the ear lobes: goes exactly where its lobe goes. In front of the hair it stays outside the cheek on the far side
                rt = np.array(pt["swing"]["roots"], float) * [W_, H_]; T_ = f"Turn{id}"
                ha = load(cast, "hair_front") if "hair_front" in cast.parts else None; cov = []
                for x_, y_ in rt: i_, j_ = (int((y_ - ha[1][1]) / ha[1][2]), int((x_ - ha[1][0]) / ha[1][2])) if ha else (0, 0); w_ = int(.06 * R / ha[1][2]) if ha else 0; pc = ha[0][max(i_ - w_, 0):max(i_ + w_, 0), max(j_ - w_, 0):max(j_ + w_, 0), 3] if ha else np.zeros((1, 1)); cov.append(float((pc > 128).mean()) if pc.size else 0.0)
                cov = ss(.35, .65, np.array(cov))                                         # a lobe that hair covers: on the near side the lock comes further over it, and what hangs there goes with the lock, or it seems to hang from nothing
                def hook(p, g, rt=rt, cov=cov, hide=k in behind):
                    ax, ay = p["ParamAngleX"], p["ParamAngleY"]
                    side = np.sign(rt[:, 0] - H.cx)
                    k_ = (cov * ss(0, .25, -side * np.sin(np.radians(19) * ax / 30)) * .85)[:, None]
                    d = H.turn(rt, "face", ax, ay) * (1 - k_) + H.turn(rt, "hair", ax, ay) * k_ - rt
                    if hide:
                        # The visible outline rolls forward, the far lobe goes back instead.
                        d[:, 0] -= side * .25 * R * np.maximum(0, side * ax / 30) ** 1.35
                    return g + d[np.argmin([np.abs(g[:, 0] - r[0]) for r in rt], 0)]
                m.warp(T_, "Skull", _rect(a, box, .3), 8, 15, XY, hook)
            elif k == "hair_long": T_ = hang()
            elif pt.get("on") == "body" and "drape" in pt:
                root = np.asarray(pt["swing"]["root"], float) * [W_, H_]
                contact = pt["drape"] * H_
                if contact <= root[1]: raise ValueError(f"{k}: drape must be below swing.root")
                T_ = f"Turn{id}"
                m.warp(T_, top, _rect(a, box, .25), 26, 8, dict(**XY, ParamAngleZ=(-30, 0, 30)),
                       lambda p, g: H.drape(g, p["ParamAngleX"], p["ParamAngleY"], p["ParamAngleZ"], root, contact, depth))
            elif pt.get("on") == "body": T_ = top
            elif (w_ := pt.get("swing")) and not w_.get("rigid") and not w_.get("along") and not t:
                rt = np.array(w_.get("roots") or [w_["root"]], float) * [W_, H_]; Ls = _lengths(a, box, rt); share = w_.get("plumb", .9 if max(Ls) < .9 * R else .65); T_ = turn(depth, _rect(a, box, .3), _cells(a, box, R) if isinstance(depth, Solid) else (14, 14), f"Turn{id}", lambda g, az, rt=rt, Ls=Ls, share=share, pin=w_.get("pin", .06): H.plumb(g, az, rt, Ls, share, pin))
            else: T_ = turn(depth, _rect(a, box, .15), _cells(a, box, R) if isinstance(depth, Solid) else (12, 12), f"Turn{id}")
            sp = pt.get("swing") or (dict(roots=[[(cx - .6 * R) / W_, H.eye / H_], [(cx + .6 * R) / W_, H.eye / H_]], lies=True, pin=.2) if k == "hair_long" else None)
            if sp:
                n1, n2 = f"ParamSwing{id}", f"ParamSwing{id}Tip"; P(n1, -1, 1); P(n2, -1, 1)
                long = max(_lengths(a, box, np.array(sp.get("roots") or [sp["root"]], float) * [W_, H_])) if "along" not in sp else np.hypot(*(np.diff(sp["along"], axis=0)[0] * [W_, H_]))
                if sp.get("lies"): sp["amount"] = .45 * _amount(long, R)                    # on her back, not free
                go = swing(a, box, sp, None)
                fn = lambda p, V, go=go, n1=n1, n2=n2: go(V, p[n1], p[n2]); ax = {n1: (-1, 0, 1), n2: (-1, 0, 1)}; drive = WORN if pt.get("on") == "body" and "drape" not in pt else HAIR      # (a lock draped over the shoulder still hangs from the head)
                if k == "hair_long" and "fall" in pt:
                    # Swing by height along the curtain. A radial swing about
                    # each temple strains neighbouring curls of unequal length.
                    y0 = np.mean(np.atleast_2d(sp.get("roots", sp.get("root", [.5, .3]))), axis=0)[1] * H_
                    length = long = sum(pt["fall"][1:]) * H_ - y0
                    def fn(p, V, n1=n1, n2=n2, spec=pt, start=y0, L=length, sp=sp):
                        x, y = fall(V, spec).T
                        pin = sp.get("pin", .1)
                        u = np.maximum(0, ((y - start) / L - pin) / (1 - pin))
                        side = ss(cx - R, cx + R, x)
                        s, t = _sides(H, x, p[n1], p[n2])
                        sway = s * u ** 1.5 * (1 - .12 * side)
                        tip = t * np.maximum(0, (u - .25) / .75) ** 2 * (.64 + .22 * side)
                        d = L * np.radians(sp.get("amount", _amount(L, R))) * (sway + tip)
                        return np.c_[x + d, y - d * d / (2 * L)]
                if sp.get("rigid") and depth == EAR:                                       # an earring hangs down, whatever the head does: gravity is in the mesh, physics only adds the swing
                    rr = np.array(sp.get("roots") or [sp["root"]], float) * [W_, H_]; drive = LOBE; ax["ParamAngleZ"] = (-30, 0, 30); f0 = fn
                    def fn(p, V, f0=f0, rr=rr): q = f0(p, V); c = rr[np.argmin([np.hypot(*(V - r).T) for r in rr], 0)]; w = -np.radians(.85 * ROLL * p["ParamAngleZ"] / 30); d = q - c; return c + np.c_[d[:, 0] * np.cos(w) - d[:, 1] * np.sin(w), d[:, 0] * np.sin(w) + d[:, 1] * np.cos(w)]
                phys.hang(id, drive, (n1, n2), long, sp.get("length"))
            else: fn, ax = (lambda p, V: V), {}
            args = (id, a, box, T_, 18 if t else 40, ax, fn)
            if k in behind: pendants.append(args)
            else: add(*args)
        if k == mouth_after and f.get("mouth"): _mouth(f, H, m, Mouth(f, o.get("mouth", "plain"), o.get("smirk", 0)), turn("face", face_rect, (18, 18), "TurnFace"), cast.run)
    for q in ("hair", "head"): poses.lowers(q)                                             # (the locks on her chest are one mesh with the fringe: what lies over them lies over the face too)
    drawn = _resting(m, o.get("rest", {}))
    extra = [dict(name="physics.setFps", args=dict(fps=FPS))] + [_physics(*x) for x in phys] + [dict(name="meta.setStandardGroups", args=dict(eyeBlink=["@param:ParamEyeLOpen", "@param:ParamEyeROpen"], lipSync=["@param:ParamMouthOpenY"]))] + expressions(m.brows, {p: m.params[p]["default"] - v for p, v in drawn.items()}) + poses.expressions()
    owner = {"HairBack": "hair_back", "Body": "body", "Neck": "body", "Head": "head", "EarR": "head", "EarL": "head", "FarCheekR": "head", "FarCheekL": "head", "HairFront": "hair_front", "HairTucked": "hair_front", **{"".join(w.title() for w in k.split("_")): k for k in cast.order}}; owner |= {n + c: k for k, n in NAMES.items() for c in "LR"}
    if far: owner = {i: q for i, q in owner.items() if i not in ("Body", "Neck")}
    mine = {"Body": "body", "Neck": "body", **{"".join(w.title() for w in q.split("_")): q for q in far if q != "body"}} if far else {}
    (m.out / "parts.json").write_text(json.dumps(dict(cels={i: owner[i] for i in m.meshes if i in owner}, sheets={i: [far[q][0].sheet, q] for i, q in mine.items() if i in m.meshes}, at=m.at.tolist(), size=[m.W, m.H], drawn=drawn, meshes=m.meshes, **({"arms": poses.info} if poses.info else {}), **({"twins": sum(poses.twins.values(), [])} if getattr(poses, "twins", None) else {}), **({"hanging": poses.hands_down} if poses.hands_down else {})))); log = m.write(cast.t.get("name", cast.name), extra, atlas=o.get("atlas", atlas)); return m, log


FPS = 60                                                                                # the physics steps at this rate whatever the program draws at: without it a swing takes twice as long to settle at 30 frames a second as at 120
# What throws a swing. The heaviest first: some players read only four inputs and drops the rest without a word. A nod counts as a push to the side, the only way a string can answer it
HAIR = [("ParamAngleX", 60, "X"), ("ParamAngleZ", 60, "Angle"), ("ParamAngleY", 40, "X"), ("ParamBodyAngleX", 40, "X"), ("ParamBodyAngleZ", 40, "Angle")]
LOBE = [("ParamAngleX", 60, "X"), ("ParamAngleZ", 45, "X"), ("ParamAngleY", 40, "X"), ("ParamBodyAngleX", 40, "X")]      # an earring: gravity is in its mesh
WORN = [("ParamBodyAngleX", 70, "X"), ("ParamBodyAngleZ", 50, "Angle"), ("ParamBodyAngleY", 30, "X")]                    # on the body: a turn of the head alone does not reach it


def _amount(long, R):
    """how far something of this drawn length swings, in degrees: the longer, the less"""
    return float(np.clip(7 * (7.5 * long / R / 35) ** -.22, 4, 13))


class Strings(list):
    """What swings, each on a string of its own. How long the string is follows from how long the thing is drawn (half a face is 7.5 cm): 5 for an earring, 14 for a tail, 22 for a mane to the knees, which is half a second, one and nearly one and a quarter a swing. No two are of one length, or they swing as one for ever"""
    def __init__(self, R): self.R = R
    def hang(self, name, drive, outs, long, length=None):
        r = float(length or np.clip(14 * (7.5 * long / self.R / 35) ** .42, 4, 24)); used = [s[3][1][5] for s in self]
        while not length and any(abs(np.log(r / u)) < .07 for u in used): r *= 1.03
        k = max(r / 9, 1) ** .7; back = len(self) % 2 == 1                                        # a longer string answers a push with a smaller angle; how far a thing swings is its `amount`'s business. (Not so its lean under a tilt)
        self.append((name, [(p, round(w / k, 1) if t == "Angle" else w, t, back and p == "ParamAngleY") for p, w, t in drive], [(o, i + 1, round(k, 3)) for i, o in enumerate(outs)], [(0, 0, 1, 1, 1, 0), (0, r, .92, .9, 1.2, r), (0, 2.15 * r, .9, .85, 1.1, 1.15 * r)][:len(outs) + 1]))      # every second one answers a nod to the other side


def late(s, t):
    """the other side of a pair: the same string's root and tip, mixed so that it swings as far and comes up to a tenth of a second after the first. (More of the tip, and it first flicks the wrong way)"""
    return .75 * s + .35 * t, .65 * t


def _sides(H, x, s, t):
    """root and tip sway of one mass of hair at x: its right side comes after its left"""
    h = ss(-.25 * H.R, .25 * H.R, np.asarray(x) - H.cx); a, b = late(s, t); return s * (1 - h) + a * h, t * (1 - h) + b * h


def _physics(name, inputs, outputs, particles):
    return dict(name="physics.addSetting", args=dict(name=name, inputs=[dict(parameter=f"@param:{p}", weight=w, type=t, **({"reflect": True} if back and back[0] else {})) for p, w, t, *back in inputs], outputs=[dict(parameter=f"@param:{p}", weight=100, type="Angle", particle=i, scale=s) for p, i, s in outputs],
                particles=[dict(x=x, y=y, mobility=a, delay=b, acceleration=c, radius=r) for x, y, a, b, c, r in particles], normalization=dict(position=dict(min=-10, default=0, max=10), angle=dict(min=-10, default=0, max=10))))


def _expr(name, off, **v):
    """off: how far the face she rests with is from the drawing. An expression is added to that, and is to end where it does on a face without one"""
    v = {k: round(x - off.get(k, 0), 3) for k, x in v.items()}; e = [dict(parameter=f"@param:{k}", value=x, blend="Add") for k, x in v.items() if x]; return dict(name="expression.create", args=dict(name=name, fadeIn=.25, fadeOut=.25, entries=e))


both = lambda k, v: {k.replace("#", s): v for s in "LR"}


def _resting(m, rest):
    """[rest] of the character file: the face she rests with becomes the model's defaults -> {parameter: where the drawing has it}"""
    for p, v in rest.items():
        if p not in m.params or not m.params[p]["lo"] <= v <= m.params[p]["hi"]: raise ValueError(f"[rest] {p} = {v}: no such parameter, or outside its range")
    drawn = {p: m.params[p]["default"] for p in rest}
    for p, v in rest.items(): m.params[p]["default"] = float(v); m.params[p]["keys"].add(float(v))
    return drawn


class Brow:
    """one brow's slant, measured on its cel, in degrees: + is worried (the inner end up), - is cross. ParamBrowAngle goes from a clear scowl to a clear worry whatever she is drawn with, so a face is asked for as a slant and not as a step: 15 degrees up from a brow drawn at -36 is still a frown"""
    CROSS, SAD = -22.0, 14.0
    def __init__(self, b, box, inn, drawn=None):
        ys, xs = np.nonzero(b[..., 3] > 76); self.drawn = -float(np.degrees(np.arctan(np.polyfit(xs, ys, 1, w=b[ys, xs, 3] / 255.)[0]))) * inn if drawn is None else drawn
        self.up, self.down = float(np.clip(self.SAD - self.drawn, 15, 55)), float(np.clip(self.drawn - self.CROSS, 9, 32))
    def turn(self, v): return v * (self.up if v > 0 else self.down)
    def aim(self, slant): d = slant - self.drawn; return float(np.clip(d / (self.up if d > 0 else self.down), -1, 1))


def expressions(brows, off):
    """the seven faces, from her own brows: brows = {side: Brow}"""
    slant = lambda fn: {f"ParamBrow{c}Angle": round(b.aim(fn(b.drawn)), 3) for c, b in brows.items()}
    return [_expr("happy", off, **both("ParamEye#Smile", 1), **both("ParamEye#Open", -1), ParamMouthForm=1, **both("ParamBrow#Y", .5), **both("ParamBrow#Form", .6), **slant(lambda d: max(d, 0))), _expr("smile", off, **both("ParamEye#Smile", .7), ParamMouthForm=1, **slant(lambda d: max(d, .5 * d))),
            _expr("angry", off, **slant(lambda d: min(d - 7, -20)), **both("ParamBrow#Y", -.8), **both("ParamEye#Open", -.15), ParamMouthForm=-.55, ParamMouthOpenY=.18),
            _expr("sad", off, **slant(lambda d: max(d + 6, 13)), **both("ParamBrow#Y", .5), **both("ParamBrow#Form", -.6), ParamMouthForm=-1, **both("ParamEye#Open", -.25), ParamEyeBallY=-.45),
            _expr("smug", off, **both("ParamEye#Open", -.35), **slant(lambda d: min(d, max(d - 10, -8))), ParamMouthForm=1), _expr("blush", off, ParamCheek=1), _expr("wink", off, ParamEyeLOpen=-1, ParamEyeLSmile=1, ParamMouthForm=1)]


def _solid(cast, H, k, a, box, tex, size, hats):
    """the shape of what is worn on the head (worn.py), from its own paint and that of the hair it sits on"""
    pt = cast.parts[k]; shape = pt.get("shape")
    if shape in ("hat", "brim"):
        h = k if shape == "hat" else pt.get("of", "hat")
        if h not in hats: b = next((q for q in cast.order if cast.parts[q].get("shape") == "brim" and cast.parts[q].get("of", "hat") == h), None); hats[h] = Hat(H, *tex(h, .5), np.array(cast.parts[h]["band"], float) * size, under=tex(b, .5) if b else None, depth=cast.parts[h].get("brim"))
        return hats[h].front() if shape == "hat" else hats[h].back()
    q = pt.get("sits", "hair_front" if "hair_front" in cast.parts else "head"); return seated(H, a, box, tex(q, .5), pt)


def _lengths(a, box, roots):
    """how far a hanging part reaches from each of its roots"""
    ys, xs = np.nonzero(a[::4, ::4, 3] > 60); P = np.c_[xs * 4 * box[2] + box[0], ys * 4 * box[2] + box[1]]; D = np.array([np.hypot(*(P - r).T) for r in roots]); w = D.argmin(0); return np.array([max(float(np.percentile(D[i, w == i], 98)), 1.0) if (w == i).any() else 1.0 for i in range(len(roots))])


def _cells(a, box, R):
    """rows and columns of the warp of a solid: fine enough for its roundness"""
    x0, y0, x1, y1 = _rect(a, box, .15); return tuple(int(np.clip(v / (.15 * R), 12, 44)) for v in (y1 - y0, x1 - x0))


def _rect(a, box, pad):
    ys, xs = np.nonzero(a[..., 3] > 0); x0, x1, y0, y1 = (xs.min() * box[2] + box[0], xs.max() * box[2] + box[0], ys.min() * box[2] + box[1], ys.max() * box[2] + box[1]); w, h = x1 - x0, y1 - y0; return x0 - pad * w, y0 - pad * h, x1 + pad * w, y1 + pad * h


def _hang(H, a, box, tucked=False):
    """front hair: the fringe sways from the hairline, the side locks from the temples, the longer the further"""
    cx, R = H.cx, H.R; al = a[..., 3] > 60; ys, xs = np.nonzero(al[::4, ::4]); x, y = xs * 4 * box[2] + box[0], ys * 4 * box[2] + box[1]; y0 = H.eye - .45 * (H.chin - H.eye); tips = [float(np.percentile(y[s], 99.5)) if s.any() else y0 for s in (x < cx - .55 * R, x > cx + .55 * R)]; mid = (np.abs(x - cx) < .5 * R); tip = float(np.percentile(y[mid], 99)) if mid.any() else H.eye; base = H.crown + .25 * H.H
    def lock(x, y):
        # A curl behind the jaw is a single lock, including the inside of
        # the loop. Don't pin its inner edge as though it were a short bang.
        free = ss(y0, H.eye + .1 * R, y) if tucked else ss(H.mouth, H.chin + .25 * R, y)
        return np.maximum(ss(.5 * R, .95 * R, np.abs(x - cx)), free)
    def go(V, f, s, t):
        x, y = V[:, 0], V[:, 1]; side = lock(x, y); q = np.clip((y - base) / max(tip - base, .2 * R), 0, 1.3); dx = f * .070 * R * q ** 1.8 * (1 - side)
        h = ss(-.25 * R, .25 * R, x - cx); L = tips[0] * (1 - h) + tips[1] * h - y0; L = np.maximum(L, .5 * R); q = np.clip((y - y0) / L, 0, 1.1); k = 1 - .12 * h; s, t = _sides(H, x, s, t); d = side * k * (.85 + .35 * ss(.7 * R, 1.8 * R, L)) * (s * .13 * L * q ** 1.76 + t * .11 * L * np.clip((q - .4) / .6, 0, 1.2) ** 1.6); dx = dx + d + f * .02 * R * side * q; return V + np.c_[dx, -(d * d) / (2.2 * L)]
    def sag(V, az):
        """the side locks hang down whatever the head does, the long ones nearly all the way; the fringe is too short to"""
        x, y = V[:, 0], V[:, 1]; h = ss(-.25 * R, .25 * R, x - cx); L = np.maximum(tips[0] * (1 - h) + tips[1] * h - y0, .5 * R); q = np.clip((y - y0) / L, 0, 1.1); side = lock(x, y); a = np.radians(ROLL * az / 30) * .75 * ss(.5 * R, 1.6 * R, L); d = side * np.sin(a * (.74 if tucked else 1)) * L * q ** 1.45; return V + np.c_[d, -(d * d) / (2 * L)]
    go.sag = sag; go.long = (max(tip - base, .2 * R), max(max(tips) - y0, .5 * R)); return go


def _shadow(cast, f, H, m, add, turn, strength):
    """the fringe's shadow on the skin: the fringe's own shape, a little lower, so it always fits and always follows"""
    a, box = load(cast, "hair_front"); R = H.R; s = .25; x0, x1, y0, y1 = int(H.cx - 1.3 * R), int(H.cx + 1.3 * R), int(H.crown), int(H.chin + .1 * R); al = cv2.resize(a[max(y0, 0):y1, max(x0, 0):x1, 3], None, fx=s, fy=s, interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    if (tuck := cast.parts["hair_front"].get("tuck")) is not None:
        y = max(y0, 0) + np.arange(len(al)) / s
        al *= ss(tuck * f["size"][1], tuck * f["size"][1] - .12 * R, y)[:, None]
    skin = np.array(f["mouth"]["skin"] if f.get("mouth") else [240, 205, 185]); ink = (skin * [.80, .62, .60]).clip(0, 255); t = flat(al, ink); t[t[..., 3] < 8] = 0; hang = _hang(H, *load(cast, "hair_front"), tuck is not None or cast.parts["hair_front"].get("free_sides", False)); off = np.array([.010 * R, .050 * R]); r = _rect(a, box, .12)
    add("HairShadow", t, (max(x0, 0), max(y0, 0), 1 / s), turn("hair", r, (32, 28), "TurnHair", hang.sag), 60, dict(ParamHairFront=(-1, 0, 1), ParamHairSide=(-1, 0, 1), ParamHairSideTip=(-1, 0, 1)), lambda p, V: (hang(V, p["ParamHairFront"], p["ParamHairSide"], p["ParamHairSideTip"]) + off, strength), clip=["Head"])


def _collar_shade(H, m, torso, box, parent, B, tint):
    """Occlusion inside a high collar. Follow the neck, not the jaw.
    Find the skin bounded by the ink walls above the V. Only a coverage
    mask: all the drawing remains on the body mesh underneath."""
    q = box[2]
    x, y = np.rint((np.array([H.cx, H.chin]) - box[:2]) / q).astype(int)
    r = round(H.R / q)
    l, t = max(0, x - r), max(0, y - r)
    tile = torso[t:y + r, l:x + r]
    seed = (max(0, y - t - r // 4), x - l)
    rgb = tile[..., :3].astype(float)
    skin = (np.max(np.abs(rgb - rgb[seed]), axis=2) < 48) & (tile[..., 3] > 170)
    labels, _ = nd.label(skin)
    if not labels[seed]: raise ValueError("collar_shadow: no skin above chin")
    inside = labels == labels[seed]
    # Taper away into the light below a lifted jaw.
    cov = nd.gaussian_filter(inside.astype(float), 1.)
    cov *= ss(.48, -.10, (np.arange(len(tile)) + t - y) / r)[:, None]
    a = flat(cov, tint)
    V, U, T = grid(a, 56 / q, (box[0] + l*q, box[1] + t*q, q))
    uv = U - m.texture("CollarShade", a)
    axes = {"ParamAngle" + k: (-30, 0, 30) for k in "XYZ"}
    m.mesh("CollarShade", parent, "CollarShade", V, uv, T, axes,
           lambda p: B.neck_follow(V, H, p["ParamAngleX"], p["ParamAngleY"], p["ParamAngleZ"]),
           clip=["Neck"], blend="multiplicative")


def _shaded(cast, H):
    """did the painter shade the neck where the chin covers it? A neck in one flat tone looks long as soon as the chin goes up: the shade there is the underside of the jaw"""
    M = rgba(cast.cels / "body.png"); F = rgba(cast.cels / "head.png"); y0, y1, x0, x1 = (int(v) for v in (H.chin - .22 * H.R, H.chin - .03 * H.R, H.cx - .25 * H.R, H.cx + .25 * H.R)); a, b = M[y0:y1, x0:x1].reshape(-1, 4), F[int(H.nose[1]):int(H.chin - .1 * H.R), x0:x1].reshape(-1, 4); a, b = a[a[:, 3] > 200], b[b[:, 3] > 200]; lum = lambda q: float(np.median(q[:, :3] @ [.3, .59, .11]))
    return len(a) > 200 and len(b) > 200 and lum(a) < .93 * lum(b)


def _neck_shadow(H, m, strength, cool=False):
    """the head's shadow on the neck: a layer of its own that only darkens what it falls on, skin, choker or collar. Its upper edge is the jaw and goes with it; the lower edge lies on the neck and follows half the way, so it grows shorter when she looks down and slides along when she turns. A shadow glued to the chin, or one painted on the neck, gives the drawing away in the first movement"""
    R = H.R; X = np.linspace(-.95, .95, 27) * R; ys = np.arange(H.crown, H.chin + 1); w = H.half(ys); jaw = np.array([ys[np.flatnonzero(w >= abs(x))[-1]] if (w >= abs(x)).any() else ys[0] for x in X]); low = nd.gaussian_filter1d(jaw + R * (.08 + .13 * np.exp(-(X / (.36 * R)) ** 2)), 1.6, mode="nearest"); rows = np.array([-.18, 0, .25, .5, .75, 1.0]); n = len(X)
    J = np.tile(np.c_[H.cx + X, jaw], (len(rows), 1)); v = np.repeat(rows, n); lo = np.tile(low, len(rows)); V = J + np.c_[0 * v, np.where(v < 0, v * R, (lo - J[:, 1]) * v)]; follow = 1 - .5 * np.clip(v, 0, 1); k = 256; g = np.mgrid[:k, :k][0] / (k - 1); cov = np.clip((1 - g) / .03, 0, 1) * strength; x0, y0 = m.texture("NeckShadow", flat(cov, (190, 198, 218) if cool else (218, 190, 192)))
    def fn(p):
        Q = H.turn(J, "face", p["ParamAngleX"], p["ParamAngleY"]); a = np.radians(ROLL * p["ParamAngleZ"] / 30); D = Q - H.pivot; Q = H.pivot + np.c_[D[:, 0] * np.cos(a) - D[:, 1] * np.sin(a), D[:, 0] * np.sin(a) + D[:, 1] * np.cos(a)]; return V + (Q - J) * follow[:, None]
    m.mesh("NeckShadow", "Breath", "NeckShadow", V, np.c_[np.tile(np.linspace(0, k - 1, n), len(rows)), np.repeat((rows + .18) / 1.18 * (k - 1), n)] - [x0, y0], strip(n - 1, len(rows) - 1), dict(ParamAngleX=X5, ParamAngleY=Y5, ParamAngleZ=(-30, 0, 30)), fn, clip=["Body", "Neck"], blend="multiplicative")


EARX = (-30, -20, -14, -8, 0, 8, 14, 20, 30)


def _ears(H, a, box):
    """the head without its ears, and the ears: one picture cut along the contour of the cheek, the ear going on a little underneath. Laid on each other they are the drawing again"""
    q = box[2]; al = a[..., 3] > 128; R = H.R; yy, xx = np.mgrid[:a.shape[0], :a.shape[1]]; X, Y = xx * q + box[0], yy * q + box[1]; d = np.abs(X - H.cx) - H.half(Y); over = al & (d > .07 * R) & (Y > H.ear - 1.3 * R) & (Y < H.ear + .35 * R); out, face = {}, a.copy(); lab, _ = nd.label(al & (d > 0))
    for s in (-1, 1):
        o = over & ((X - H.cx) * s > 0)
        if o.sum() * q * q < .01 * R * R: continue
        ids = np.unique(lab[o]); band = np.flatnonzero(o.any(1)); rows = slice(max(band[0] - int(.05 * R / q), 0), band[-1] + int(.05 * R / q)); z = np.zeros_like(al); z[rows] = (np.isin(lab, ids[ids > 0]) & ((X - H.cx) * s > 0))[rows]
        e = a.copy(); under = np.zeros_like(al); under[rows] = ((d > -.08 * R) & ((X - H.cx) * s > 0))[rows]; e[~(nd.binary_dilation(z, iterations=2) | under & al)] = 0; face[..., 3] = np.where(nd.binary_dilation(z, iterations=4) & (d > 0), 0, face[..., 3]); out[s] = (e, (band[0] * q + box[1], band[-1] * q + box[1]))
    face[face[..., 3] == 0] = 0; return face, out


def _far_cheek(H, m, a, box, ears):
    """The far cheek's own ink. From the front the ear grows out of the cheek with no line between them; in a turn it goes behind the cheek, and the edge it leaves has no ink. So a stroke lies there, on the contour of the face, for as long as that side is the far one"""
    al = a[..., 3] > 128; R, q = H.R, box[2]; lum = a[..., :3].astype(float).mean(-1); ink = np.percentile(a[al][:, :3].astype(float), 2, 0); half_ = (np.median(lum[al]) + ink.mean()) / 2      # (between ink and skin, whatever skin)
    wide = [int(np.argmax(lum[r, c[-1]::-1] > half_)) * q for r in range(int((H.crown + .35 * H.H - box[1]) / q), int((H.ear - .9 * R - box[1]) / q), 9) if 0 <= r < al.shape[0] and len(c := np.flatnonzero(al[r]))]; lw = float(np.clip(np.median(wide) if wide else 0, .02 * R, .05 * R))
    cov = paint_stroke(taper=.22); x0, y0 = m.texture("FarCheek", flat(cov, ink.round().astype(np.uint8))); n, rows = 24, 2; g = np.stack(np.meshgrid(np.linspace(0, 1, n + 1), np.linspace(0, 1, rows + 1)), -1).reshape(-1, 2); Q = g * [cov.shape[1] - 1, cov.shape[0] - 1] - [x0, y0]
    for s, (_, (t, b)) in ears.items():
        Y = np.linspace(t - .16 * R, b + .16 * R, n + 1); C = np.c_[H.cx + s * H.half(Y), Y]

        def fn(p, s=s, C=C):
            ax = p["ParamAngleX"]; T = H.turn(C, "face", ax, p["ParamAngleY"], slip=False); return np.c_[np.tile(T[:, 0], rows + 1) + s * lw / .74 * (.60 - g[:, 1]), np.tile(T[:, 1], rows + 1)], float(ax * s > 10)
        m.mesh(f"FarCheek{'R' if s < 0 else 'L'}", "Skull", "FarCheek", fn(dict(ParamAngleX=0, ParamAngleY=0))[0], Q, strip(n, rows), dict(ParamAngleX=EARX, ParamAngleY=Y5), fn)


def _cheeks(f, H, m, parent):
    n = 192; yy, xx = np.mgrid[:n, :n] / (n - 1) * 2 - 1; skin = np.array(f["mouth"]["skin"] if f.get("mouth") else [240, 205, 185]); col = (skin * [1.0, .62, .62]).clip(0, 255); cov = np.clip(1 - np.hypot(xx, yy), 0, 1) ** .9 * .75; a = flat(cov, col)
    if "ParamCheek" in m.params:
        x0, y0 = m.texture("Cheek", a); u = np.linspace(-1, 1, 7); g = np.stack(np.meshgrid(u, u), -1).reshape(-1, 2)
        for s, e in f["eyes"].items():
            c = np.array([(e["x"][0] + e["x"][1]) / 2 + (-1 if s == "L" else 1) * .05 * H.R, e["bot"][1] + .30 * (H.mouth - e["bot"][1])]); V = c + g * [.27 * H.R, .15 * H.R]; m.mesh(f"Cheek{SIDE[s]}", parent, "Cheek", V, (g + 1) / 2 * (n - 1) - [x0, y0], strip(6, 6), dict(ParamCheek=(0, 1)), lambda p, V=V: (V, p["ParamCheek"]))


LASH = [.089, .09, .091]                                                                 # how far open an eye changes over from its painted shut lash to the open one: up to the first it is shut, from the second on open, at the third the shut lash is gone. All at one place: two lashes that fade into each other lie at two heights, both grey, in every slow blink and for as long as a lid rests there


def _to_lower(cast, z, h, skin):
    """what lies between the eye white and the line of the lower lash, and under that line: white, unless the master has skin there. A lash that came back a little lower than the white ends would leave a slit of skin along it. Only the line counts, not the small lashes under it, and the edge of what is added never jumps from column to column. h: the eye's height in pixels"""
    if "lash_low" not in cast.parts or not (cast.run / "tile_face.png").exists(): return z & False
    la = load(cast, "lash_low")[0][..., 3] > 170; H, W = z.shape; x = np.flatnonzero(z.any(0)); zone = np.zeros_like(la); zone[:, x[0]:x[-1] + 1] = True; lab, n = nd.label(la & zone)
    if not n: return z & False
    line = lab == 1 + int(np.argmax(nd.sum(la, lab, range(1, n + 1)))); end = H - 1 - z[::-1].argmax(0); top = np.where(line.any(0), line.argmax(0), 0); M = np.asarray(Image.open(cast.run / "tile_face.png").convert("RGB").resize((W, H), Image.LANCZOS)).astype(int); deep = np.zeros(W)
    for c in x:
        g = top[c] - end[c]
        if not line[:, c].any() or g > .5 * h: continue
        if g > 2 and np.median(np.abs(M[end[c] + 1:top[c], c] - skin).max(-1)) < 45: continue      # skin in the master too: she is drawn that way
        deep[c] = max(g, 0) + max(1, int(.4 * np.argmin(np.r_[line[top[c]:, c], False])))
    i = np.arange(W); deep = np.minimum(np.minimum.accumulate(deep - i) + i, np.minimum.accumulate((deep + i)[::-1])[::-1] - i); y = np.arange(H)[:, None]; return (y > end) & (y <= end + deep) & z.any(0)


def _feature(cast, f, H, m, k, parent, over=None):
    from .face import sides
    a, box = load(cast, k); S = sides(a, box, H.cx); R = H.R
    for s, mask in S.items():
        if not mask.any(): continue
        E = Eye(f["eyes"][s], s); c = SIDE[s]; b = a.copy(); b[~nd.binary_dilation(mask, iterations=3)] = 0; nm = NAMES[k] + c
        deep = 0.0
        if k == "eye_white" and "lash_up" in cast.parts:                                  # no skin between the white and the lash: the white runs on under the lash wherever the lash lies over it
            la = load(cast, "lash_up")[0][..., 3] > 170; z = b[..., 3] > 128; r_ = int(.16 * E.h / box[2]); g = cv2.dilate(z.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_ + 1, 2 * r_ + 1))) > 0; low = _to_lower(cast, z, E.h / box[2], f["mouth"]["skin"] if f.get("mouth") else [240, 205, 185]); g = g & la | low | z; i_ = nd.distance_transform_edt(~nd.binary_erosion(z, iterations=3), return_distances=False, return_indices=True); w_ = g & ~nd.binary_erosion(z, iterations=2); b[w_, :3] = b[i_[0][w_], i_[1][w_], :3]; b[g, 3] = 255; deep = float(low.sum(0).max()) * box[2]
        x0, y0 = m.texture(nm, b) if not over else (0, 0); q = box[2]; ys, xs = np.nonzero(b[..., 3]); bx = (xs.min() * q + box[0] - 2, ys.min() * q + box[1] - 2, xs.max() * q + box[0] + 3, ys.max() * q + box[1] + 3); O, Sm = f"ParamEye{c}Open", f"ParamEye{c}Smile"
        if over:                                                                          # the same mesh, showing only the pieces that lie over the hair
            o_ = load(cast, over)[0].copy(); o_[~nd.binary_dilation(mask, iterations=3)] = 0
            if (o_[..., 3] > 60).sum() < 20: continue
            nm += "Over"; x0, y0 = m.texture(nm, o_)
        uv = lambda V: (V - [box[0], box[1]]) / q - [x0, y0]
        # A low brow can hood a relaxed eye. Sample the same motion on
        # both outlines and their mask. Release with raised brows, a blink
        # or smiling eyes (the lower lid already comes up then).
        hood = cast.parts.get("lash_up", {}).get("hood", 0)
        soft = cast.parts.get("lash_shut", {}).get("soft_blink", False)
        if not 0 <= hood <= .5: raise ValueError("lash_up.hood must be between 0 and 0.5")
        brow = f"ParamBrow{c}Y"
        lift = {f"ParamBrow{i}Y": (-1, 0, 1) for i in "RL"} if hood else {}
        part = (.3,) if hood else ()
        lid_axes = {O: (0, *LASH[:2], *part, 1), Sm: (0, 1), **lift}
        def drop(x, p, lower=False):
            if not hood: return 0
            # A single cocked brow should not open just that eye wide.
            low = max(0, -min(p[i] for i in lift))
            mix = .85 * low + .15 * max(0, -p[brow])
            amount = hood * mix * ss(.3, 1, p[O]) * (1 - .70 * p[Sm])
            return E.hood(x, amount, lower)

        if k == "eye_white":
            nc, r = 30, np.array([-.22, 0, .2, .4, .6, .8, 1, 2]); x = np.linspace(bx[0], bx[2], nc + 1); X = np.tile(x, len(r)); r_ = np.repeat(r, nc + 1); t, w = E.T(X), E.B(X) - E.T(X); w = np.maximum(w, 1.0); below = np.where(r_ > 1, np.maximum(.08 * w, deep + 2), 0); V = np.c_[X, t + np.minimum(r_, 1) * w + below]
            def fn(p, X=X, r_=r_, w=w, below=below):
                T_ = E.top(X, p[O], p[Sm]) + drop(X, p)
                B_ = E.low(X, p[O], p[Sm]) + drop(X, p, lower=True)
                over = (np.minimum(r_, 0) * w + below) * p[O]
                # Avoid coincident mask rows at the corners rounding past
                # one another when the lid keyforms are interpolated.
                gap = np.maximum(B_ - T_, .25 if (hood or soft) and p[O] else 0)
                return np.c_[X, T_ + np.clip(r_, 0, 1) * gap + over], float(p[O] >= LASH[1])
            m.mesh(nm, parent, nm, V, uv(V), strip(nc, len(r) - 1), lid_axes, fn)
        elif k == "iris":
            n = 8; V = np.stack(np.meshgrid(np.linspace(bx[0], bx[2], n + 1), np.linspace(bx[1], bx[3], n + 1)), -1).reshape(-1, 2); cc = np.array(E.iris["c"]); tx, ty = cast.parts[k].get("travel", .20) * E.w, .20 * E.h
            mid = lambda x_: float(E.T(x_) + E.B(x_)) / 2; rr = float(np.mean(E.iris["r"])); nose = 1 if s == "L" else -1; up_ = float(np.clip(cc[1] - E.T(cc[0]) - .42 * rr, .03 * E.h, ty)); dn_ = float(np.clip(E.B(cc[0]) - cc[1] - .42 * rr, .05 * E.h, ty))
            def fn(p, V=V):                                                                 # the eye's opening is slanted and half shut: an iris that only goes sideways ends under the lid. It follows the middle of the opening, goes less far towards the nose, and up and down only as far as there is room
                gx, gy = p["ParamEyeBallX"], p["ParamEyeBallY"]; d = V - cc; go = gx * tx * (.72 if gx * nose > 0 else 1.0); slope = .9 * (mid(cc[0] + go) - mid(cc[0])); return cc + d * [1 - .07 * abs(gx), 1 - .05 * abs(gy)] + [go, slope - gy * (up_ if gy > 0 else dn_)]
            m.mesh(nm, parent, nm, V, uv(V), strip(n, n), {"ParamEyeBallX": (-1, 0, 1), "ParamEyeBallY": (-1, 0, 1), O: (0, *LASH[:2], 1)}, lambda p, fn=fn: (fn(p), float(p[O] >= LASH[1])), clip=[f"EyeWhite{c}"])      # (a mask does not ask how opaque it is: the iris goes when its white goes)
        elif k == "brow":
            nc = 16; V = np.stack(np.meshgrid(np.linspace(bx[0], bx[2], nc + 1), np.linspace(bx[1], bx[3], 4)), -1).reshape(-1, 2); cc = np.array([(bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2]); inn = 1 if s == "L" else -1; hw = (bx[2] - bx[0]) / 2; own = m.brows[c] = Brow(b, box, inn, m.pair and -m.pair.slant[s])
            def fn(p, V=V, inn=inn, cc=cc, hw=hw, own=own):
                t = (V[:, 0] - cc[0]) / hw * inn; an = np.radians(own.turn(p[f"ParamBrow{c}Angle"])) * -inn; d = V - cc; W = cc + np.c_[d[:, 0] * np.cos(an) - d[:, 1] * np.sin(an), d[:, 0] * np.sin(an) + d[:, 1] * np.cos(an)]
                return W + np.c_[0 * t, -p[f"ParamBrow{c}Y"] * .10 * R - p[f"ParamBrow{c}Form"] * .05 * R * (1 - t * t)]
            to = uv(V)
            if m.pair:                                                                     # a pair: both are laid on what lies half way between them and move from there alike, so a face has one slant, one height and one bend (`odd = true` keeps each as it is drawn)
                E2 = m.pair; W0 = E2.rest(s, V); V = E2.M.back(W0, s)
                def fn(p, s=s, W0=W0, own=own): return E2.key(s, W0, own.turn(p[f"ParamBrow{c}Angle"]), 10 * p[f"ParamBrow{c}Y"], 5 * p[f"ParamBrow{c}Form"])
            m.mesh(nm, parent, nm, V, to, strip(nc, 3), {f"ParamBrow{c}Y": (-1, 0, 1), f"ParamBrow{c}Angle": (-1, 0, .5, 1), f"ParamBrow{c}Form": (-1, 0, 1)}, fn)
        else:
            step = max(4.0, (bx[2] - bx[0]) / 60); nc, nr = int((bx[2] - bx[0]) / step), max(3, int((bx[3] - bx[1]) / step)); V = np.stack(np.meshgrid(np.linspace(bx[0], bx[2], nc + 1), np.linspace(bx[1], bx[3], nr + 1)), -1).reshape(-1, 2); x, y = V[:, 0], V[:, 1]
            if k == "lash_up":
                E.follow(b, box); d = y - E.lid(x); al = b[..., 3] > 128; cols = np.linspace(E.x0 + .15 * E.w, E.x1 - .15 * E.w, 24); run = []      # the solid band of the lid line: how far up it is ink without a gap
                for u in cols:
                    j, i = int((E.T(u) - box[1]) / q), int((u - box[0]) / q); col = al[:, min(max(i, 0), al.shape[1] - 1)]; w = np.flatnonzero(col[max(j - 200, 0):j + 12][::-1]); run.append(0 if not len(w) else (np.argmax(np.diff(np.r_[w, w[-1] + 99]) > 1) + 1) * q)
                band = float(np.clip(np.percentile(run, 35), .06 * E.h, .45 * E.h))
                shut = "lash_shut" in cast.parts
                def fn(p, d=d, x=x, band=band):
                    # For a long wing, fold it flat, not through the lid.
                    # Thin the edge as the painted shut lash takes its place.
                    o_ = p[O]
                    z = np.interp(o_, [0, .3, 1], [.12 if soft else -.75, .70, 1])
                    th = .80 + .20 * o_
                    if soft: th *= np.interp(o_, [0, .09, .3], [.24, .67, 1])
                    e = np.where(d >= 0, d * (.20 + .80 * o_), np.where(d > -band, d * th, -band * th + (d + band) * z))
                    opacity = 1.0 if not shut else float(np.interp(o_, [0, *LASH[:2]], [0, 0, 1]))
                    return np.c_[x, E.top(x, o_, p[Sm]) + e + drop(x, p)], opacity
                m.mesh(nm, parent, nm, V, uv(V), strip(nc, nr), {O: (0, *LASH[:2], .3, 1) if shut else (0, .3, 1), Sm: (0, 1), **lift}, fn)
            elif k == "lash_shut":                                                    # painted closed lash: straightened along its own middle line, then laid on the rig's closed line, bowl or arch
                al = b[..., 3] > 100; cs = np.flatnonzero(al.any(0)); X = cs * q + box[0]; low = np.array([np.flatnonzero(al[:, i])[0] for i in cs]) * q + box[1]; mid = polyfit(X, nd.median_filter(low, 15), 3); w0, w1 = X[0], X[-1]
                # Anchor the closed lash at the inner corner and carry the
                # painted wing past the white to the same point as the open lid.
                span = cast.parts[k].get("span", 1.10)
                sc = (span * E.w) / (w1 - w0)
                ctr = E.x1 - .5 * span * E.w if s == "L" else E.x0 + .5 * span * E.w; nx = ctr + (x - (w0 + w1) / 2) * sc; d = (y - mid(np.clip(x, w0, w1))) * min(sc * 1.10 / span, 1.15)
                fade = LASH[1:]
                def closed(p):
                    line = E.shut(nx, p[Sm])
                    y = line + (E.T(nx) - line) * min(p[O], .12) * .8 + d
                    return np.c_[nx, y], float(np.interp(p[O], [0, *fade], [1, 1, 0]))
                m.mesh(nm, parent, nm, np.c_[nx, E.C(nx) + d], uv(V), strip(nc, nr), {O: (0, *fade, 1), Sm: (0, 1)}, closed)
            elif k == "lash_low":
                def lower_lash(fade):
                    def fn(p):
                        Y = y + E.rise(x, p[O], p[Sm]) + drop(x, p, lower=True)
                        return np.c_[x, Y], float(np.interp(p[O], [0, *LASH[:2]], fade))
                    return fn
                # shade under the eye (eye bags, a rosy rim) is skin: it stays when the line goes
                lum = b[..., :3].astype(np.float32) @ [.3, .59, .11]; op = b[..., 3] > 200; ink, sk = (np.percentile(lum[op], 4), float(np.dot(f["mouth"]["skin"] if f.get("mouth") else [240, 205, 185], [.3, .59, .11]))) if op.any() else (0, 1); soft = ss(.22, .42, (nd.minimum_filter(lum, 3) - ink) / max(sk - ink, 1)) * (b[..., 3] > 0)
                yy, xx = np.mgrid[:b.shape[0], :b.shape[1]]; below = yy * q + box[1] > E.B(xx[0] * q + box[0])[None]; r_ = max(2, int(.035 * E.h / q)); ball = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_ + 1, 2 * r_ + 1)); core = cv2.morphologyEx(((soft > .5) & (b[..., 3] > 60) & below & (np.abs(xx * q + box[0] - (E.x0 + E.x1) / 2) < .42 * E.w)).astype(np.uint8), cv2.MORPH_OPEN, ball); lb_, n_ = nd.label(core); sz_ = nd.sum(core, lb_, range(1, n_ + 1)) if n_ else [0]; core = np.isin(lb_, 1 + np.flatnonzero(np.asarray(sz_) > .25 * max(sz_))).astype(np.uint8) * (n_ > 0)      # an area, not the soft rim of a line
                if core.sum() * q * q > .10 * E.w * E.h:
                    d_ = (yy * q + box[1] - E.B(xx[0] * q + box[0])[None]) / E.h; bag = b.copy(); bag[..., 3] = (bag[..., 3] * ss(.03, .12, d_) * ss(.46, .36, np.abs(xx * q + box[0] - (E.x0 + E.x1) / 2) / E.w)).astype(np.uint8); bag[bag[..., 3] < 4] = 0; x1, y1 = m.texture("Under" + c, bag)
                    m.mesh("Under" + c, parent, "Under" + c, V, (V - [box[0], box[1]]) / q - [x1, y1], strip(nc, nr), lid_axes, lower_lash([1, 1, 0]))
                m.mesh(nm, parent, nm, V, uv(V), strip(nc, nr), lid_axes, lower_lash([0, 0, 1]))
            else:
                m.mesh(nm, parent, nm, V, uv(V), strip(nc, nr), {O: (0, *part, 1), Sm: (0, 1), **lift}, lambda p, x=x, y=y: (np.c_[x, y + .5 * (E.shut(x, .5 * p[Sm]) - E.T(x)) * (1 - p[O]) + .5 * drop(x, p)], .45 + .55 * p[O]))


def _canine(ivory):
    """One ivory cutting edge including the cusp, in units of mouth
    half-width. Shade from the lip, not from the bottom of the tooth."""
    v, t = np.mgrid[0:48, 0:256]
    t = t / 127.5 - 1
    depth = v / 47 * .40 - .05
    # The long inside slope sweeps into the incisors; the short outside
    # one turns back towards the corner. Soften just the very tip.
    slope = np.interp(t, [.25, .48, .63], [0, 1, 0])
    cusp = nd.gaussian_filter1d(slope ** 1.32, 1.1, axis=1)
    edge = .125 * (1 - .28 * t**2 - .72 * t**6) + .20 * cusp
    cover = ss(-.008, .008, edge - depth) * (1 - ss(.87, 1, abs(t)))
    light = .73 + .27 * ss(-.01, .08, depth) - .13 * ss(.60, 1, abs(t))
    return np.dstack((light[..., None] * ivory, 255 * cover)).astype(np.uint8)


def _mouth(f, H, m, M, parent, run):
    O, F = "ParamMouthOpenY", "ParamMouthForm"; axes = {O: (0, .5, 1), F: (-1, 0, 1)}; n = 28; t = np.sin(np.linspace(-np.pi / 2, np.pi / 2, n + 1)); warm = M.ink * .25 + np.array([150, 38, 48]) * .75
    # Sample the same aperture on every layer so the corners meet
    # between keyforms too, including on the way into the shut line.
    fang = M.st.get("fang")
    if fang: axes = {O: (0, .05, .12, .30, .5, 1), F: (-1, 0, 1)}
    lip_axes = axes if fang else {O: (0, .05, .12, .5, 1), F: (-1, 0, 1)}
    sk = M.skin / 255.; g = np.linspace(0, 1, 64)[:, None, None]; hole = np.dstack([np.broadcast_to(warm * .70 + (warm * 1.12 - warm * .70) * g ** .8, (64, 64, 3)), np.full((64, 64, 1), 255)]).clip(0, 255).astype(np.uint8); m.texture("MouthIn", hole); rows = np.linspace(0, 1, 6); Tt, Rr = np.tile(t, 6), np.repeat(rows, n + 1); uv = np.c_[(Tt + 1) / 2 * 59 + 2, Rr * 59 + 2]
    def cav(p): x, u, d = M.curves(Tt, p[O], p[F]); return np.c_[x, u + (d - u) * Rr], float(p[O] > .01)
    m.mesh("MouthIn", parent, "MouthIn", cav({O: 0, F: 0})[0], uv, strip(n, 5), axes if fang else {O: (0, .06, .5, 1), F: (-1, 0, 1)}, cav)
    N = 128; yy, xx = np.mgrid[:N, :N] / (N - 1) * 2 - 1; r_ = np.hypot(xx, yy); disc = np.clip((1 - r_) / .16, 0, 1); ton = (np.array([222, 108, 112]) * .8 + M.skin * .2)[None, None] * (1.04 - .20 * np.clip(yy + .2, 0, 1) - .12 * np.exp(-(xx / .10) ** 2) * (yy < .5))[..., None]; ton = np.dstack([ton.clip(0, 255), disc * 255]).astype(np.uint8); ton[ton[..., 3] == 0] = 0; tx, ty = m.texture("Tongue", ton); u9 = np.linspace(-1, 1, 9); G = np.stack(np.meshgrid(u9, u9), -1).reshape(-1, 2)
    def tongue(p):
        a = M.curves(np.array([-1., 0, 1]), p[O], p[F]); hw = (a[0][2] - a[0][0]) / 2; h = max(a[2][1] - a[1][1], 0); x = a[0][1] + G[:, 0] * .66 * hw; return np.c_[x, a[2][1] - .06 * h + G[:, 1] * .40 * h], float(p[O] > .01)
    V = np.array([M.mx, M.my]) + G * [.55 * M.a, .3 * M.a]; m.mesh("Tongue", parent, "Tongue", V, (G + 1) / 2 * (N - 1) - [tx, ty], strip(8, 8), axes, tongue, clip=["MouthIn"])
    ivory = np.clip(np.array([252, 246, 240]) * (.82 + .18 * sk), 0, 255)
    if fang:
        tee = _canine(ivory)
    else:
        v_, h_ = np.mgrid[:48, :256]; c_ = (h_ / 255 * 2 - 1); edge = np.clip((1 - np.abs(c_)) / .10, 0, 1) * np.clip((1 - v_ / 47.) / .16, 0, 1); lit = (.80 + .20 * np.clip(v_ / 47. / .45, 0, 1))[..., None]; tee = np.dstack([np.broadcast_to(ivory, (48, 256, 3)) * lit, edge * 255]).clip(0, 255).astype(np.uint8)
    tee[tee[..., 3] == 0] = 0; ex, ey = m.texture("Teeth", tee); tr = np.repeat([0, 1], n + 1); Td = np.tile(t, 2)
    def teeth(p):
        if fang:
            # Reveal a fixed-depth tooth from behind the lip. A narrow
            # vowel shows much less enamel than an open smile.
            x, u, _ = M.curves(.86 * Td, p[O], p[F])
            lift = .09 * (1 - ss(.23, .36, p[O]))
            show = ss(.23, .36, p[O]) * ss(0, .70, p[F])
            return np.c_[x, u + M.a * (.40 * tr - .05 - lift)], float(show)
        x, u, d = M.curves(Td * .93, p[O], p[F]); h = d - u
        k = np.minimum(.27 * h.max(), .24 * M.a) * (1 - .30 * Td ** 2 - .62 * Td ** 8)
        return np.c_[x, u - 2 + tr * (k + 2)], float(ss(.10, .32, p[O]))
    bite = {O: (0, .12, .23, .30, .36, .5, 1), F: (-1, 0, .70, 1)} if fang else {O: (0, .1, .25, .5, 1), F: axes[F]}
    m.mesh("Teeth", parent, "Teeth", teeth({O: 1, F: 0})[0], np.c_[(Td + 1) / 2 * 255, tr * 47] - [ex, ey], strip(n, 1), bite, teeth, clip=["MouthIn"])
    q = M.strips; um = q["u"]; ts = um * np.sin(np.linspace(-np.pi / 2, np.pi / 2, n + 1))
    def band(nm, pic, off, low, rows, opa):
        """a straightened strip of the artist's own paint, bent back along the upper or the lower line"""
        a = np.asarray(Image.open(run / f"mouth_{pic}.png")); 
        if (a[..., 3] > 40).mean() < .002: return
        a = a.copy(); a[a[..., 3] < 5] = 0; x0, y0 = m.texture(nm, a); r = np.linspace(0, 1, rows + 1); Tn, Rn = np.tile(ts, rows + 1), np.repeat(r, n + 1); g = off[0] + (off[1] - off[0]) * Rn
        def fn(p):
            x, u_, d_ = M.curves(np.clip(Tn, -1, 1), p[O], p[F]); x = x + (Tn - np.clip(Tn, -1, 1)) * M.a; y = d_ if low else u_; k = (1 - .22 * p[O]) if low else 1.0; return np.c_[x, y + g * k], float(opa(p[O]))
        tri = strip(n, rows)
        if low and fang and M.smirk:
            # Across the steep ends of the smile use the shorter diagonal:
            # on the left the lip descends towards the centre, on the
            # right it ascends. A long diagonal folds under the jaw warp
            # when looking down with the mouth wide open.
            for j in range(rows):
                for i in range(n // 2):
                    tl = j * (n + 1) + i
                    tr, bl = tl + 1, tl + n + 1
                    k = 2 * (j * n + i)
                    tri[k:k + 2] = [[tl, tr, bl], [tr, bl + 1, bl]]
        m.mesh(nm, parent, nm, fn({O: 0, F: 0})[0], np.c_[(Tn / um + 1) / 2 * (a.shape[1] - 1), Rn * (a.shape[0] - 1)] - [x0, y0], tri, lip_axes, fn)
    band("LipUp", "up", (-q["up"], 0), False, 3, lambda o: 1 - .3 * o); band("LipLow", "low", (0, q["low"]), True, 5, lambda o: 1 - .25 * o)
    for nm, up in (("LineLow", False), ("LineUp", True)):
        k = 1.0 if up else .72; st = flat(paint_stroke(gap=0), M.ink if up else np.clip(M.ink * .75 + warm * .25, 0, 255)); x0, y0 = m.texture(nm, st); v = np.repeat([-1, 1], n + 1)
        def line(p, up=up, k=k, v=v):
            x, u, d = M.curves(t, p[O], p[F]); y = u if up else d; dx, dy = np.gradient(x), np.gradient(y); L = np.hypot(dx, dy) + 1e-9; nx, ny = -dy / L, dx / L
            if fang:
                # Where columns crowd together, offset along the vertical
                # instead of crossing normals at a tightly curved corner.
                k_normal = ss(0, .12, 1 - abs(t))
                nx, ny = nx * k_normal, 1 + (ny - 1) * k_normal
            h = M.lw * k * float(np.interp(p[O], [0, .12, .5, 1], [.5, .6, .9, 1])); return np.c_[np.tile(x, 2) + np.tile(nx, 2) * v * h, np.tile(y, 2) + np.tile(ny, 2) * v * h], 1.0 if up else float(ss(0, .08, p[O]))
        line_ = line; line = (lambda p, g=line_, up=up: (g(p)[0], float(np.interp(p[O], [0, .05, .12], [0, 0, 1])))) ; m.mesh(nm, parent, nm, line({O: 0, F: 0})[0], np.c_[(Td + 1) / 2 * 511, np.repeat([0, 47], n + 1)] - [x0, y0], strip(n, 1), lip_axes, line)
    # Keep the two fine pen strokes legible at dialogue scale. Ease out
    # the extra weight before the open contours take over.
    weight = q["line"] * (1.55 if fang else 1)
    band("LineShut", "line", (-weight, weight), False, 2, lambda o: np.interp(o, [0, .05, .12], [1, .52 if fang else 1, 0]))
