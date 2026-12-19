"""The rig: cels + landmarks -> a model. No part of it is drawn for one character; what differs per character comes from the
landmarks (face.json) and the few switches in cast.toml.

    BodyTurn (warp: body angles) > Breath (warp) > [Bust (warp)] > body
                                                 > Skull (rotation: roll) > head, and one turn warp per kind of depth > features, hair, extras"""
import json
import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from .cast import FEATURES
from .cels import rgba
from .face import load
from .model import Model, grid, strip
from .pose import EAR, LOBE, Body, Head, ROLL, ss

X5, Y5 = (-30, -15, 0, 15, 30), (-30, -15, 0, 15, 30)
NAMES = {"eye_white": "EyeWhite", "iris": "Iris", "lash_low": "LashLow", "crease": "Crease", "lash_up": "LashUp", "lash_shut": "LashShut", "brow": "Brow"}
SIDE = {"L": "R", "R": "L"}                                                           # the picture's left is the character's right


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
        al = a[..., 3] > 100; xs = np.flatnonzero(al.any(0)); X = xs * box[2] + box[0]; y = np.array([np.flatnonzero(al[:, i]).mean() for i in xs]) * box[2] + box[1]; y = nd.gaussian_filter1d(y, 4)
        for e, s in ((self.x0, X < self.x0), (self.x1, X > self.x1)):
            k = np.exp(-np.abs(X - e) / (.06 * self.w)); y = np.where(s, y + k * (self.T(e) - np.interp(e, X, y)), y)
        self._l = (X, y)
    def S(self, x): x = np.asarray(x, float); u = (x - self.x0) / self.w; a, b = self._c(self.x0), self._c(self.x1); v = np.clip(2 * u - 1, -1.35, 1.35); return a + (b - a) * np.clip(u, -.2, 1.2) + .10 * self.h - .52 * self.h * (1 - v ** 2)
    def shut(self, x, s): return self.C(x) + (self.S(x) - self.C(x)) * s
    def top(self, x, o, s): return self.shut(x, s) + (self.lid(x) + .05 * self.h * s - self.shut(x, s)) * o
    def rise(self, x, o, s):
        """how far the lower lid comes up: one smooth lift for the white's edge and the lower lashes alike"""
        k = (round(float(o), 4), round(float(s), 4))
        if k not in self._r:
            u = np.linspace(self.x0 + .12 * self.w, self.x1 - .12 * self.w, 30); up = self.shut(u, s) + (self.B(u) - .30 * self.h * s * (1 - (2 * self.u(u) - 1) ** 2) - self.shut(u, s)) * o; self._r[k] = polyfit(u, up - self.B(u), 2)
        return self._r[k](np.clip(x, self.x0 + .06 * self.w, self.x1 - .06 * self.w))
    def low(self, x, o, s): return self.B(x) + self.rise(x, o, s)


def paint_stroke(n=512, m=48, taper=.16, gap=0.0):
    """a pen stroke lying flat, as a coverage picture: thin at both ends, full in the middle"""
    S = 4; u = np.linspace(0, 1, n * S); half = .5 * np.clip(np.minimum(u, 1 - u) / taper, 0, 1) ** .55 * .62 + .02; v = (np.arange(m * S) + .5) / (m * S) - .5
    a = np.abs(v)[:, None] < half[None]
    if gap: a &= np.abs(u - .5)[None] > gap / 2
    return cv2.resize(a.astype(np.float32), (n, m), interpolation=cv2.INTER_AREA)


def flat(cov, rgb): return np.dstack([np.full((*cov.shape, 3), rgb, np.uint8), (np.clip(cov, 0, 1) * 255).round().astype(np.uint8)])


class Mouth:
    """Drawn in code, in the character's own ink: a lip line above, one below, the dark inside between them, tongue and teeth
    clipped by it. Two numbers shape it (open, form), so no shape is ever cross-faded into another."""
    STYLES = dict(plain={}, small=dict(wide=.8, deep=.85), wide=dict(wide=1.12), cat=dict(cat=1.0), fang=dict(fang=1))
    def __init__(self, f, style="plain"):
        m = f["mouth"]; L = np.array(m["line"]); self.L = L; self.mx, self.a = float(L[:, 0].mean()), float(np.ptp(L[:, 0]) / 2); self.my = float(L[:, 1].mean()); self.lw = max(m["width"], .012 * f["head"]["R"])
        self.ink, self.skin, self.lips = np.array(m["color"]), np.array(m["skin"]), m["lips"]; self.st = self.STYLES.get(style, {}); self.room = f["head"]["chin"] - self.my
    def rest(self, t): return np.interp(t, np.linspace(-1, 1, len(self.L)), self.L[:, 1])
    def curves(self, t, o, f):
        """t -1..1 along the mouth -> x, y of the upper and of the lower line"""
        a = self.a * (1 + .16 * max(f, 0) - .14 * max(-f, 0)) * self.st.get("wide", 1) * (1 - .10 * o * (1 - .8 * max(f, 0))) ; x = self.mx + a * t; q = 1 - t * t
        y = self.rest(t) + self.a * ((.10 * q - .16 * t * t) * max(f, 0) + (.17 * t * t - .07 * q) * max(-f, 0))
        if self.st.get("cat"): y = y + self.a * .16 * (np.abs(np.sin(np.pi * t)) - .5) * self.st["cat"]
        D = min(.98 * self.a, .56 * self.room) * self.st.get("deep", 1); p = 2.0 + .8 * max(f, 0) + .9 * max(-f, 0)
        up = y - o * D * .12 * q * (1 - .9 * max(f, 0)); dn = y + o * D * (1 + .02 * f) * (1 - .18 * max(-f, 0)) * np.clip(1 - np.abs(t) ** p, 0, 1) ** (.62 if f >= 0 else .5); return x, up, dn


def build(cast, f, out, atlas=4096):
    H = Head(f); o = cast.t; m = Model(out, f["size"]); body, _ = load(cast, "body"); B = Body(f, body[..., 3], o); R, cx = H.R, H.cx; W_, H_ = f["size"]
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

    M = .16 * W_; whole = (-M, -M, W_ + M, H_ + M)
    m.warp("BodyTurn", None, whole, 10, 10, dict(ParamBodyAngleX=(-10, 0, 10), ParamBodyAngleY=(-10, 0, 10), ParamBodyAngleZ=(-10, 0, 10)), lambda p, g: B.sway(g, p["ParamBodyAngleX"], p["ParamBodyAngleY"], p["ParamBodyAngleZ"]))
    m.warp("Breath", "BodyTurn", whole, 10, 6, dict(ParamBreath=(0, 1)), lambda p, g: B.breath(g, p["ParamBreath"]))
    top = "Breath"; phys = []
    if (bust := o.get("bust")):
        P("ParamBustX", -1, 1); P("ParamBustY", -1, 1); rx, ry = bust["r"][0] * W_, bust["r"][1] * H_; give = bust.get("give", 1.0)
        def wob(p, g):
            d = np.zeros_like(g)
            for x, y in bust["at"]:
                u, v = (g[:, 0] - x * W_) / (1.35 * rx), (g[:, 1] - y * H_) / (1.45 * ry); k = (1 - ss(.25, 1, np.hypot(u, v))) * (.45 + .55 * ss(-.9, .25, v)); s = p["ParamBustY"]
                d[:, 0] += k * (p["ParamBustX"] * .13 * rx * give - (g[:, 0] - x * W_) * s * .05 * give); d[:, 1] += k * (s * .17 * ry * give + (g[:, 1] - y * H_) * s * .07 * give)
            return g + d
        m.warp("Bust", "Breath", whole, 34, 28, dict(ParamBustX=(-1, 0, 1), ParamBustY=(-1, 0, 1)), wob); top = "Bust"
        phys.append(("Bust", [("ParamAngleX", 25, "X"), ("ParamBodyAngleX", 70, "X"), ("ParamBodyAngleZ", 40, "Angle")], [("ParamBustX", 1, 1.0)], [(0, 0, 1, 1, 1, 0), (0, 8, .92, .9, 1.3, 8)]))
        phys.append(("BustY", [("ParamAngleY", 30, "X"), ("ParamBodyAngleY", 80, "X"), ("ParamBreath", 25, "X")], [("ParamBustY", 1, 1.0)], [(0, 0, 1, 1, 1, 0), (0, 8, .92, .9, 1.3, 8)]))
    m.rotation("Skull", "Breath", H.pivot, dict(ParamAngleZ=(-30, 0, 30)), lambda p: ROLL * p["ParamAngleZ"] / 30)

    XY = dict(ParamAngleX=X5, ParamAngleY=Y5); turns = {}
    def turn(kind, rect, cells=(16, 16), name=None):
        """the warp that turns parts of one kind of depth, made when first needed"""
        key = name or f"Turn{str(kind).title().replace('.', '_').replace('-', 'm')}"
        if key not in turns: m.warp(key, "Skull", rect, *cells, XY, lambda p, g: H.turn(g, kind, p["ParamAngleX"], p["ParamAngleY"])); turns[key] = rect
        return key
    face_rect = (cx - 1.35 * R, H.eye - 1.1 * R, cx + 1.35 * R, H.chin + .45 * R); layer = {}

    def tex(k, scale=1.0):
        a, box = load(cast, k)
        if scale != 1: p = a.astype(np.float32); p[..., :3] *= p[..., 3:] / 255; p = cv2.resize(p, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA); al = p[..., 3:]; a = np.dstack([np.where(al > .5, p[..., :3] * 255 / np.maximum(al, .5), 0), al]).round().clip(0, 255).astype(np.uint8); a[a[..., 3] < 3] = 0; box = (box[0], box[1], box[2] / scale)
        return a, box
    S = o.get("texture_scale", .75)

    def add(id, a, box, parent, step, axes, fn, clip=None, name=None, behind=None):
        name = name or id; x0, y0 = m.texture(name, a); V, Q, T = grid(a, step / box[2], box)
        if behind is not None: T = T[np.argsort(behind(*V[T].mean(1).T), kind="stable")]          # what lies further back is drawn first, so an ear slips behind the cheek
        m.mesh(id, parent, name, V, Q - [x0, y0], T, axes, lambda p: fn(p, V), clip); return V

    def swing(a, box, spec, names):
        """how a part hangs: -> fn(points, root sway, tip sway). Nothing moves at the root, and the curve leaves it with no kink. `roots`: a pair (earrings), each side from its own."""
        roots = np.array(spec.get("roots") or [spec["root"]], float) * [W_, H_]; ys, xs = np.nonzero(a[::4, ::4, 3] > 60); pts = np.c_[xs * 4 * box[2] + box[0], ys * 4 * box[2] + box[1]]; amp = np.radians(spec.get("amount", 9)); pin = spec.get("pin", .06); near = lambda P: np.argmin([np.hypot(*(P - r).T) for r in roots], 0)
        w = near(pts); Ls = np.array([max(float(np.percentile(np.hypot(*(pts[w == i] - r).T), 98)) if (w == i).any() else 1.0, 1.0) for i, r in enumerate(roots)])
        def go(V, s, t):
            i = near(V); root, L = roots[i], Ls[i]; d = V - root; q = np.clip((np.hypot(d[:, 0], d[:, 1]) / L - pin) / (1 - pin), 0, 1.15); an = -(s * amp * (q ** .8 if not spec.get("rigid") else np.ones(len(V))) + t * amp * .9 * np.clip((q - .35) / .65, 0, 1.2) ** 1.6 * (0 if spec.get("rigid") else 1)); c, n = np.cos(an), np.sin(an); return root + np.stack([d[:, 0] * c - d[:, 1] * n, d[:, 0] * n + d[:, 1] * c], 1)
        return go

    made = {}
    for k in cast.order:
        pt = cast.parts[k]
        if pt.get("derived"):                                                         # a piece of another cel that lies further forward: the same mesh function, the same warp
            id, T_, step, ax, fn = made[pt["derived"]]; a, box = tex(k, S); add(id + "Over", a, box, T_, step, ax, fn); continue
        if k == "body":
            a, box = tex(k, S); a = _neck_on(a, box, H); x0, y0 = m.texture("Body", a); V, Q, T = grid(a, 56 / box[2], box)
            up = V[T][:, :, 1].min(1) < B.base      # two meshes over one picture: only the neck needs the head's angles, and where they meet nothing moves
            made[k] = ("Body", top, 56, dict(ParamAngleX=(-30, 0, 30), ParamAngleY=(-30, 0, 30), ParamAngleZ=(-30, 0, 30)), lambda p, V: B.neck_follow(V, H, p["ParamAngleX"], p["ParamAngleY"], p["ParamAngleZ"]))
            for id, tri, ax in (("Body", T[~up], {}), ("Neck", T[up], dict(ParamAngleX=(-30, 0, 30), ParamAngleY=(-30, 0, 30), ParamAngleZ=(-30, 0, 30)))):
                u, inv = np.unique(tri, return_inverse=True); m.mesh(id, top, "Body", V[u], Q[u] - [x0, y0], inv.reshape(-1, 3), ax, lambda p, V=V[u]: B.neck_follow(V, H, p.get("ParamAngleX", 0), p.get("ParamAngleY", 0), p.get("ParamAngleZ", 0)))
        elif k == "hair_back":
            a, box = tex(k, S); a = _inside(cast, a, box, H) if pt.get("code") and "hair_front" in cast.parts else a; c0 = np.array([cx, H.eye]); box = (c0[0] - (c0[0] - box[0]) * .94, c0[1] - (c0[1] - box[1]) * .94, box[2] * .94) if pt.get("code") else box      # a little smaller than it was painted: it never looks out round the head
            ys = np.flatnonzero(a[..., 3].any(1)) * box[2] + box[1]; y0, y1 = max(ys[0], H.eye), ys[-1]; L = max(y1 - y0, .4 * R); sp = pt.get("swing"); r = _rect(a, box, .12); T_ = turn("back", r, (16, 16), "TurnHairBack")
            if sp:
                go = swing(a, box, sp, None); fn = lambda p, V, go=go: go(V, p["ParamHairBack"], p["ParamHairBackTip"])
            else:
                def fn(p, V, y0=y0, L=L):
                    q = np.clip((V[:, 1] - y0) / L, 0, 1.1); d = p["ParamHairBack"] * .15 * L * q ** 1.7 + p["ParamHairBackTip"] * .10 * L * np.clip((q - .4) / .6, 0, 1.2) ** 1.6; return V + np.c_[d, -d * d / (2.2 * L)]
            made[k] = ("HairBack", T_, 56, dict(ParamHairBack=(-1, 0, 1), ParamHairBackTip=(-1, 0, 1)), fn); add("HairBack", a, box, *made[k][1:])
            phys += [("HairBack", HAIR, [("ParamHairBack", 1, 1.0), ("ParamHairBackTip", 2, 1.0)], [(0, 0, 1, 1, 1, 0), (0, 14, .9, .8, 1.0, 14), (0, 26, .88, .75, 1.0, 12)])]
        elif k == "head":
            a, box = tex(k, S)
            def fn(p, V):
                j = p["ParamMouthOpenY"] * .05 * (H.chin - H.eye) * ss(H.mouth - .15 * R, H.chin, V[:, 1]) * np.exp(-((V[:, 0] - cx) / (.75 * R)) ** 4); return H.turn(V + np.c_[j * 0, j], "face", p["ParamAngleX"], p["ParamAngleY"])
            add("Head", a, box, "Skull", .05 * R, dict(**XY, ParamMouthOpenY=(0, 1)), fn, behind=H.face)
            if o.get("hair_shadow", .5) and "hair_front" in cast.parts: _shadow(cast, f, H, m, add, turn, o.get("hair_shadow", .5))
            _cheeks(f, H, m, turn("face", face_rect, (18, 18), "TurnFace"))
        elif k in FEATURES:
            _feature(cast, f, H, m, k, turn("brow" if k == "brow" else "lash" if k in ("lash_up", "lash_low", "crease", "lash_shut") else "face", face_rect, (18, 18), {"brow": "TurnBrow", "lash_up": "TurnLash", "lash_low": "TurnLash", "crease": "TurnLash", "lash_shut": "TurnLash"}.get(k, "TurnFace")))
        elif k == "hair_front":
            a, box = tex(k, S); hang = _hang(H, a, box); r = _rect(a, box, .12)
            made[k] = ("HairFront", turn("hair", r, (18, 16), "TurnHair"), 44, dict(ParamHairFront=(-1, 0, 1), ParamHairSide=(-1, 0, 1), ParamHairSideTip=(-1, 0, 1)), lambda p, V: hang(V, p["ParamHairFront"], p["ParamHairSide"], p["ParamHairSideTip"])); add("HairFront", a, box, *made[k][1:])
            phys += [("HairFront", HAIR, [("ParamHairFront", 1, 1.0)], [(0, 0, 1, 1, 1, 0), (0, 8, .92, .9, 1.3, 8)]), ("HairSide", HAIR, [("ParamHairSide", 1, 1.0), ("ParamHairSideTip", 2, 1.0)], [(0, 0, 1, 1, 1, 0), (0, 11, .9, .85, 1.1, 11), (0, 21, .88, .8, 1.05, 10)])]
        else:
            t = pt.get("tile"); a, box = tex(k, 1.0 if t else S); id = "".join(w.title() for w in k.split("_")); depth = {"hair_front": "hair", "hair_back": "back", "head": "face", "ear": EAR}.get(pt.get("rides"), pt.get("depth", "glasses" if k == "glasses" else "hair"))
            if depth in ("hair", "root") and not pt.get("rides") and (pt.get("stiff", True)):      # something stiff that grows out of the hair (a horn, a clip): one depth for all of it, that of the hair at its root, so it keeps its shape and its root stays put
                depth = _root_depth(H, a, box)
            depth = LOBE if depth == EAR and cast.order.index(k) > cast.order.index("head") else depth; T_ = top if pt.get("on") == "body" else turn(depth, _rect(a, box, .15), (12, 12), f"Turn{id}")
            if (sp := pt.get("swing")):
                n1, n2 = f"ParamSwing{id}", f"ParamSwing{id}Tip"; P(n1, -1, 1); P(n2, -1, 1); go = swing(a, box, sp, None); ln = float(sp.get("length", 10))
                fn = lambda p, V, go=go, n1=n1, n2=n2: go(V, p[n1], p[n2]); ax = {n1: (-1, 0, 1), n2: (-1, 0, 1)}; phys.append((id, HAIR, [(n1, 1, 1.0), (n2, 2, 1.0)], [(0, 0, 1, 1, 1, 0), (0, ln, .92, .85, 1.2, ln), (0, 2 * ln, .9, .8, 1.1, ln)]))
            else: fn, ax = (lambda p, V: V), {}
            add(id, a, box, T_, 18 if t else 40, ax, fn)
        if k == cast.order[max(cast.order.index(x) for x in FEATURES if x in cast.order)] and f.get("mouth"): _mouth(f, H, m, Mouth(f, o.get("mouth", "plain")), turn("face", face_rect, (18, 18), "TurnFace"))
    extra = [_physics(*x) for x in phys] + [dict(name="meta.setStandardGroups", args=dict(eyeBlink=["@param:ParamEyeLOpen", "@param:ParamEyeROpen"], lipSync=["@param:ParamMouthOpenY"]))] + EXPRESSIONS
    owner = {"HairBack": "hair_back", "Body": "body", "Neck": "body", "Head": "head", "HairFront": "hair_front", **{"".join(w.title() for w in k.split("_")): k for k in cast.order}}; owner |= {n + c: k for k, n in NAMES.items() for c in "LR"}
    (m.out / "parts.json").write_text(json.dumps(dict(cels={i: owner[i] for i in m.meshes if i in owner}, meshes=m.meshes))); log = m.write(cast.t.get("name", cast.name), extra, atlas=o.get("atlas", atlas)); return m, log


HAIR = [("ParamAngleX", 60, "X"), ("ParamAngleZ", 60, "Angle"), ("ParamBodyAngleX", 40, "X"), ("ParamBodyAngleZ", 40, "Angle")]


def _physics(name, inputs, outputs, particles):
    return dict(name="physics.addSetting", args=dict(name=name, inputs=[dict(parameter=f"@param:{p}", weight=w, type=t) for p, w, t in inputs], outputs=[dict(parameter=f"@param:{p}", weight=100, type="Angle", particle=i, scale=s) for p, i, s in outputs],
                particles=[dict(x=x, y=y, mobility=a, delay=b, acceleration=c, radius=r) for x, y, a, b, c, r in particles], normalization=dict(position=dict(min=-10, default=0, max=10), angle=dict(min=-10, default=0, max=10))))


def _expr(name, **v):
    e = [dict(parameter=f"@param:{k}", value=x, blend="Add") for k, x in v.items()]; return dict(name="expression.create", args=dict(name=name, fadeIn=.25, fadeOut=.25, entries=e))


both = lambda k, v: {k.replace("#", s): v for s in "LR"}
EXPRESSIONS = [_expr("happy", **both("ParamEye#Smile", 1), **both("ParamEye#Open", -1), ParamMouthForm=1, **both("ParamBrow#Y", .5)), _expr("smile", **both("ParamEye#Smile", .7), ParamMouthForm=1), _expr("angry", **both("ParamBrow#Angle", -1), **both("ParamBrow#Y", -.6), ParamMouthForm=-.8),
               _expr("sad", **both("ParamBrow#Angle", 1), **both("ParamBrow#Form", -.5), ParamMouthForm=-.8, **both("ParamEye#Open", -.2)), _expr("smug", **both("ParamEye#Open", -.35), **both("ParamBrow#Angle", -.4), ParamMouthForm=1), _expr("blush", ParamCheek=1), _expr("wink", ParamEyeLOpen=-1, ParamEyeLSmile=1, ParamMouthForm=1)]


def _root_depth(H, a, box):
    """the hair's depth where a part grows out of it: the pixels of the part nearest to the middle of the head"""
    ys, xs = np.nonzero(a[::4, ::4, 3] > 128); x, y = np.abs(xs * 4 * box[2] + box[0] - H.cx), ys * 4 * box[2] + box[1]; d = np.hypot(x, y - H.axis); n = d <= np.percentile(d, 12); return round(float(H.hair(H.cx + np.median(x[n]), np.median(y[n]))), 3)


def _inside(cast, a, box, H):
    """The inner back hair, made safe: its shade is the one the master shows where that hair is in view (else the front hair's own shadow), and what sticks out of its outline (a loose curl, a tip) is gone above the eyes: the front hair has those."""
    M = np.asarray(Image.open(cast.master).convert("RGB")); q = 4; W, h = M.shape[1] // q, M.shape[0] // q; S = lambda i: cv2.resize(i, (W, h), interpolation=cv2.INTER_AREA); m = S(M).astype(float); bg = np.median(m[:20].reshape(-1, 3), 0); me = S(rgba(cast.cels / "hair_back.png")); up = np.zeros((h, W), bool); lum = lambda i: i @ [.3, .59, .11]
    for k in cast.order[cast.order.index("hair_back") + 1:]:
        if not cast.parts[k].get("tile"): up |= S(rgba(cast.cels / f"{k}.png")[..., 3]) > 20
    ink = lum(me[..., :3].astype(float)) < .55 * np.median(lum(me[me[..., 3] > 250][:, :3].astype(float))); z = nd.binary_erosion(me[..., 3] > 250, iterations=2) & ~nd.binary_dilation(up, iterations=3) & ~ink & (np.abs(m - bg).max(-1) > 16)
    if z.sum() > 1e-4 * z.size: want = np.median(m[z], 0)
    else: f = S(rgba(cast.cels / "hair_front.png")); p = f[f[..., 3] > 250][:, :3].astype(float); l = lum(p); t = np.median(l); p = p[(l > .5 * t)]; l = l[l > .5 * t]; want = np.median(p[l < np.percentile(l, 22)], 0) * .94
    body = a[(a[..., 3] > 250)][:, :3].astype(float); l = lum(body); have = np.median(body[l > .6 * np.median(l)], 0); c = a[..., :3].astype(float); g = want / np.maximum(have, 8); l = lum(c)[..., None] / max(lum(have), 1); a = a.copy(); a[..., :3] = np.where(l < .55, c, np.minimum(c * g, 255)).astype(np.uint8)      # ink stays ink
    r = int(.10 * H.R / box[2]); al = (a[..., 3] > 128).astype(np.uint8); o = cv2.morphologyEx(al, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))); y = np.arange(a.shape[0]) * box[2] + box[1]; a[(y < H.eye)[:, None] & (nd.binary_dilation(o > 0, iterations=2) == 0)] = 0; return a


def _neck_on(a, box, H):
    """The neck is geometry, not art: the first clean row under the chin (ink, skin, ink) is carried straight up behind the head. Whatever the painter left there (a chin line, a hollow, half a jaw) is gone."""
    q = box[2]; cx, chin, R = int((H.cx - box[0]) / q), int((H.chin - box[1]) / q), H.R / q; g = a[..., :3].astype(float).mean(-1); al = a[..., 3] > 200
    for r in range(chin + 2, min(int(chin + .45 * R), a.shape[0] - 8)):
        if not al[r, cx]: continue
        row = al[r]; l = cx - int(np.argmin(row[cx::-1])) + 1; e = cx + int(np.argmin(row[cx:])) - 1; w = e - l
        if not .35 * R < w < 1.7 * R: continue
        i = max(3, int(.03 * R)); skin = np.median(g[r, l + 3 * i:e - 3 * i]); mid = g[r, l + 3 * i:e - 3 * i]
        if mid.min() < .78 * skin: continue                                              # a chin line or a collar crosses this row
        a = a.copy(); t = max(int(chin - .85 * R), 0); li = l + int(np.argmax(g[r, l:cx] > .72 * skin)); ri = e - int(np.argmax(g[r, e:cx:-1] > .72 * skin)); lw = int(np.clip(min(li - l, e - ri), 2, .035 * R)); ink = np.median(a[r, l:li + 1, :3].astype(float), 0) if li > l else np.array([30., 20, 20])
        c = nd.gaussian_filter1d(a[r - 2:r + 6, li:ri + 1, :3].astype(float).mean(0), .05 * R, axis=0, mode="nearest"); z = np.zeros(a.shape[:2], bool); z[:r, max(l - int(.5 * R), 0):e + int(.5 * R)] = True; a[z & (a[..., 3] > 0)] = 0
        a[t:r, li - lw:ri + lw + 1] = np.r_[ink, 255].astype(np.uint8); a[t:r, li:ri + 1, :3] = c.astype(np.uint8); n = int(.05 * R)
        for j in range(n):                                                                # the two meet without a seam
            f = (j + .5) / n; row = a[r + j, li:ri + 1]; a[r + j, li:ri + 1, :3] = (c * (1 - f) + row[:, :3] * f).astype(np.uint8) if (np.abs(row[:, :3] - c).max(-1) < 40).mean() > .9 else row[:, :3]
        return a
    return a


def _rect(a, box, pad):
    ys, xs = np.nonzero(a[..., 3] > 0); x0, x1, y0, y1 = (xs.min() * box[2] + box[0], xs.max() * box[2] + box[0], ys.min() * box[2] + box[1], ys.max() * box[2] + box[1]); w, h = x1 - x0, y1 - y0; return x0 - pad * w, y0 - pad * h, x1 + pad * w, y1 + pad * h


def _hang(H, a, box):
    """front hair: the fringe sways from the hairline, the side locks from the temples, the longer the further"""
    cx, R = H.cx, H.R; al = a[..., 3] > 60; ys, xs = np.nonzero(al[::4, ::4]); x, y = xs * 4 * box[2] + box[0], ys * 4 * box[2] + box[1]; y0 = H.eye - .45 * (H.chin - H.eye); tips = [float(np.percentile(y[s], 99.5)) if s.any() else y0 for s in (x < cx - .55 * R, x > cx + .55 * R)]; mid = (np.abs(x - cx) < .5 * R); tip = float(np.percentile(y[mid], 99)) if mid.any() else H.eye; base = H.crown + .25 * H.H
    def go(V, f, s, t):
        x, y = V[:, 0], V[:, 1]; side = ss(.5 * R, .95 * R, np.abs(x - cx)); q = np.clip((y - base) / max(tip - base, .2 * R), 0, 1.3); dx = f * .055 * R * q ** 1.8 * (1 - side)
        L = np.where(x < cx, tips[0], tips[1]) - y0; L = np.maximum(L, .5 * R); q = np.clip((y - y0) / L, 0, 1.1); k = np.where(x < cx, 1.0, .88); d = side * k * (s * .13 * L * q ** 1.76 + t * .10 * L * np.clip((q - .4) / .6, 0, 1.2) ** 1.6); dx = dx + d + f * .02 * R * side * q; return V + np.c_[dx, -(d * d) / (2.2 * L)]
    return go


def _shadow(cast, f, H, m, add, turn, strength):
    """the fringe's shadow on the skin: the fringe's own shape, a little lower, so it always fits and always follows"""
    a, box = load(cast, "hair_front"); R = H.R; s = .25; x0, x1, y0, y1 = int(H.cx - 1.3 * R), int(H.cx + 1.3 * R), int(H.crown), int(H.chin + .1 * R); al = cv2.resize(a[max(y0, 0):y1, max(x0, 0):x1, 3], None, fx=s, fy=s, interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    skin = np.array(f["mouth"]["skin"] if f.get("mouth") else [240, 205, 185]); ink = (skin * [.80, .62, .60]).clip(0, 255); t = flat(al, ink); t[t[..., 3] < 8] = 0; hang = _hang(H, *load(cast, "hair_front")); off = np.array([.010 * R, .050 * R]); r = _rect(a, box, .12)
    add("HairShadow", t, (max(x0, 0), max(y0, 0), 1 / s), turn("hair", r, (18, 16), "TurnHair"), 60, dict(ParamHairFront=(-1, 0, 1), ParamHairSide=(-1, 0, 1), ParamHairSideTip=(-1, 0, 1)), lambda p, V: (hang(V, p["ParamHairFront"], p["ParamHairSide"], p["ParamHairSideTip"]) + off, strength), clip=["Head"])


def _cheeks(f, H, m, parent):
    n = 192; yy, xx = np.mgrid[:n, :n] / (n - 1) * 2 - 1; skin = np.array(f["mouth"]["skin"] if f.get("mouth") else [240, 205, 185]); col = (skin * [1.0, .62, .62]).clip(0, 255); cov = np.clip(1 - np.hypot(xx, yy), 0, 1) ** .9 * .75; a = flat(cov, col)
    if "ParamCheek" in m.params:
        x0, y0 = m.texture("Cheek", a); u = np.linspace(-1, 1, 7); g = np.stack(np.meshgrid(u, u), -1).reshape(-1, 2)
        for s, e in f["eyes"].items():
            c = np.array([(e["x"][0] + e["x"][1]) / 2 + (-1 if s == "L" else 1) * .05 * H.R, e["bot"][1] + .30 * (H.mouth - e["bot"][1])]); V = c + g * [.27 * H.R, .15 * H.R]; m.mesh(f"Cheek{SIDE[s]}", parent, "Cheek", V, (g + 1) / 2 * (n - 1) - [x0, y0], strip(6, 6), dict(ParamCheek=(0, 1)), lambda p, V=V: (V, p["ParamCheek"]))


def _feature(cast, f, H, m, k, parent):
    from .face import sides
    a, box = load(cast, k); S = sides(a, box, H.cx); R = H.R
    for s, mask in S.items():
        if not mask.any(): continue
        E = Eye(f["eyes"][s], s); c = SIDE[s]; b = a.copy(); b[~nd.binary_dilation(mask, iterations=3)] = 0; nm = NAMES[k] + c
        x0, y0 = m.texture(nm, b); q = box[2]; ys, xs = np.nonzero(b[..., 3]); bx = (xs.min() * q + box[0] - 2, ys.min() * q + box[1] - 2, xs.max() * q + box[0] + 3, ys.max() * q + box[1] + 3); O, Sm = f"ParamEye{c}Open", f"ParamEye{c}Smile"
        uv = lambda V: (V - [box[0], box[1]]) / q - [x0, y0]
        if k == "eye_white":
            nc, r = 30, np.array([-.10, 0, .2, .4, .6, .8, 1, 1.08]); x = np.linspace(bx[0], bx[2], nc + 1); X = np.tile(x, len(r)); r_ = np.repeat(r, nc + 1); t, w = E.T(X), E.B(X) - E.T(X); w = np.maximum(w, 1.0); V = np.c_[X, t + r_ * w]
            def fn(p, X=X, r_=r_, w=w):
                T_, B_ = E.top(X, p[O], p[Sm]), E.low(X, p[O], p[Sm]); over = np.where(r_ < 0, r_, np.where(r_ > 1, r_ - 1, 0)) * w * p[O]; return np.c_[X, T_ + np.clip(r_, 0, 1) * np.maximum(B_ - T_, 0) + over], float(p[O] > .07)
            m.mesh(nm, parent, nm, V, uv(V), strip(nc, len(r) - 1), {O: (0, .06, .09, 1), Sm: (0, 1)}, fn)
        elif k == "iris":
            n = 8; V = np.stack(np.meshgrid(np.linspace(bx[0], bx[2], n + 1), np.linspace(bx[1], bx[3], n + 1)), -1).reshape(-1, 2); cc = np.array(E.iris["c"]); tx, ty = .20 * E.w, .20 * E.h
            def fn(p, V=V):
                gx, gy = p["ParamEyeBallX"], p["ParamEyeBallY"]; d = V - cc; return cc + d * [1 - .07 * abs(gx), 1 - .05 * abs(gy)] + [gx * tx, -gy * ty]
            m.mesh(nm, parent, nm, V, uv(V), strip(n, n), dict(ParamEyeBallX=(-1, 0, 1), ParamEyeBallY=(-1, 0, 1)), fn, clip=[f"EyeWhite{c}"])
        elif k == "brow":
            nc = 16; V = np.stack(np.meshgrid(np.linspace(bx[0], bx[2], nc + 1), np.linspace(bx[1], bx[3], 4)), -1).reshape(-1, 2); cc = np.array([(bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2]); inn = 1 if s == "L" else -1; hw = (bx[2] - bx[0]) / 2
            def fn(p, V=V, inn=inn, cc=cc, hw=hw):
                t = (V[:, 0] - cc[0]) / hw * inn; an = np.radians(10) * p[f"ParamBrow{c}Angle"] * -inn; d = V - cc; W = cc + np.c_[d[:, 0] * np.cos(an) - d[:, 1] * np.sin(an), d[:, 0] * np.sin(an) + d[:, 1] * np.cos(an)]
                return W + np.c_[0 * t, -p[f"ParamBrow{c}Y"] * .10 * R - p[f"ParamBrow{c}Form"] * .05 * R * (1 - t * t)]
            m.mesh(nm, parent, nm, V, uv(V), strip(nc, 3), {f"ParamBrow{c}Y": (-1, 0, 1), f"ParamBrow{c}Angle": (-1, 0, 1), f"ParamBrow{c}Form": (-1, 0, 1)}, fn)
        else:
            step = max(5.0, (bx[2] - bx[0]) / 44); nc, nr = int((bx[2] - bx[0]) / step), max(3, int((bx[3] - bx[1]) / step)); V = np.stack(np.meshgrid(np.linspace(bx[0], bx[2], nc + 1), np.linspace(bx[1], bx[3], nr + 1)), -1).reshape(-1, 2); x, y = V[:, 0], V[:, 1]
            if k == "lash_up":
                E.follow(b, box); d = y - E.lid(x); al = b[..., 3] > 128; cols = np.linspace(E.x0 + .15 * E.w, E.x1 - .15 * E.w, 24); run = []      # the solid band of the lid line: how far up it is ink without a gap
                for u in cols:
                    j, i = int((E.T(u) - box[1]) / q), int((u - box[0]) / q); col = al[:, min(max(i, 0), al.shape[1] - 1)]; w = np.flatnonzero(col[max(j - 200, 0):j + 12][::-1]); run.append(0 if not len(w) else (np.argmax(np.diff(np.r_[w, w[-1] + 99]) > 1) + 1) * q)
                band = float(np.clip(np.percentile(run, 35), .06 * E.h, .45 * E.h))
                def fn(p, d=d, x=x, band=band):
                    o_ = p[O]; z = np.interp(o_, [0, .3, 1], [-.75, .70, 1]); th = .80 + .20 * o_; e = np.where(d >= 0, d * (.20 + .80 * o_), np.where(d > -band, d * th, -band * th + (d + band) * z)); return np.c_[x, E.top(x, o_, p[Sm]) + e], 1.0 if not shut else float(np.interp(o_, [0, .06, .09], [0, 0, 1]))
                shut = "lash_shut" in cast.parts; m.mesh(nm, parent, nm, V, uv(V), strip(nc, nr), {O: (0, .06, .09, .3, 1) if shut else (0, .3, 1), Sm: (0, 1)}, fn)
            elif k == "lash_shut":                                                    # painted closed lash: straightened along its own middle line, then laid on the rig's closed line, bowl or arch
                al = b[..., 3] > 100; cs = np.flatnonzero(al.any(0)); X = cs * q + box[0]; low = np.array([np.flatnonzero(al[:, i])[0] for i in cs]) * q + box[1]; mid = polyfit(X, nd.median_filter(low, 15), 3); w0, w1 = X[0], X[-1]; sc = (1.10 * E.w) / (w1 - w0); ctr = (E.x0 + E.x1) / 2 + (-1 if s == "L" else 1) * .05 * E.w; nx = ctr + (x - (w0 + w1) / 2) * sc; d = (y - mid(np.clip(x, w0, w1))) * min(sc, 1.15)
                m.mesh(nm, parent, nm, np.c_[nx, E.C(nx) + d], uv(V), strip(nc, nr), {O: (0, .09, .12, 1), Sm: (0, 1)}, lambda p, nx=nx, d=d, E=E: (np.c_[nx, E.shut(nx, p[Sm]) + (E.T(nx) - E.shut(nx, p[Sm])) * min(p[O], .12) * .8 + d], float(np.interp(p[O], [0, .09, .12], [1, 1, 0]))))
            elif k == "lash_low":
                m.mesh(nm, parent, nm, V, uv(V), strip(nc, nr), {O: (0, .06, .09, 1), Sm: (0, 1)}, lambda p, x=x, y=y, E=E: (np.c_[x, y + E.rise(x, p[O], p[Sm])], float(np.interp(p[O], [0, .06, .09], [0, 0, 1]))))
            else:
                m.mesh(nm, parent, nm, V, uv(V), strip(nc, nr), {O: (0, 1), Sm: (0, 1)}, lambda p, x=x, y=y: (np.c_[x, y + .5 * (E.shut(x, .5 * p[Sm]) - E.T(x)) * (1 - p[O])], .45 + .55 * p[O]))


def _mouth(f, H, m, M, parent):
    O, F = "ParamMouthOpenY", "ParamMouthForm"; axes = {O: (0, .5, 1), F: (-1, 0, 1)}; n = 28; t = np.sin(np.linspace(-np.pi / 2, np.pi / 2, n + 1)); warm = M.ink * .25 + np.array([150, 38, 48]) * .75
    g = np.linspace(0, 1, 64)[:, None, None]; hole = np.dstack([np.broadcast_to((warm * .78 + (warm * 1.05 - warm * .78) * g), (64, 64, 3)), np.full((64, 64, 1), 255)]).clip(0, 255).astype(np.uint8); m.texture("MouthIn", hole); rows = np.linspace(0, 1, 6); Tt, Rr = np.tile(t, 6), np.repeat(rows, n + 1); uv = np.c_[(Tt + 1) / 2 * 59 + 2, Rr * 59 + 2]
    def cav(p): x, u, d = M.curves(Tt, p[O], p[F]); return np.c_[x, u + (d - u) * Rr], float(p[O] > .01)
    m.mesh("MouthIn", parent, "MouthIn", cav({O: 0, F: 0})[0], uv, strip(n, 5), {O: (0, .06, .5, 1), F: (-1, 0, 1)}, cav)
    N = 128; yy, xx = np.mgrid[:N, :N] / (N - 1) * 2 - 1; disc = np.clip((1 - np.hypot(xx, yy)) * N / 3, 0, 1); ton = flat(disc, np.clip(np.array([226, 112, 116]) * .85 + M.skin * .15, 0, 255)); ton[..., :3][(np.abs(xx) < .03) & (yy < .1) & (yy > -.6)] = np.clip(np.array([196, 84, 92]), 0, 255); m.texture("Tongue", ton); u9 = np.linspace(-1, 1, 9); G = np.stack(np.meshgrid(u9, u9), -1).reshape(-1, 2)
    def tongue(p):
        a = M.curves(np.array([-1., 0, 1]), p[O], p[F]); hw = (a[0][2] - a[0][0]) / 2; h = max(a[2][1] - a[1][1], 0); x = a[0][1] + G[:, 0] * .60 * hw; return np.c_[x, a[2][1] - .10 * h + G[:, 1] * .36 * h], float(p[O] > .01)
    V = np.array([M.mx, M.my]) + G * [.55 * M.a, .3 * M.a]; m.mesh("Tongue", parent, "Tongue", V, (G + 1) / 2 * (N - 1), strip(8, 8), axes, tongue, clip=["MouthIn"])
    tee = np.zeros((32, 256, 4), np.uint8); tee[..., :3] = (252, 248, 243); tee[..., 3] = 255; m.texture("Teeth", tee); tr = np.repeat([0, 1], n + 1); Td = np.tile(t, 2)
    def teeth(p): x, u, d = M.curves(Td, p[O], p[F]); h = (d - u); k = np.minimum(.30 * h.max(), .26 * M.a) * (1 - .35 * Td ** 2); return np.c_[x, u - 2 + tr * (k + 2)], float(ss(.05, .2, p[O]))
    m.mesh("Teeth", parent, "Teeth", teeth({O: 1, F: 0})[0], np.c_[(Td + 1) / 2 * 251 + 2, tr * 27 + 2], strip(n, 1), {O: (0, .1, .25, .5, 1), F: (-1, 0, 1)}, teeth, clip=["MouthIn"])
    if M.lips:
        b = np.clip(1 - np.abs(yy), 0, 1) ** .6 * np.clip(1 - np.abs(xx) ** 3, 0, 1); lip = flat(np.clip(b, 0, 1) * .8, np.array(M.lips["color"])); m.texture("Lips", lip)
        for nm, up in (("LipUp", True), ("LipLow", False)):
            th = max(M.lips["up" if up else "down"], 1.2 * M.lw); r4 = np.linspace(-1, 1, 4); Tl, Rl = np.tile(t, 4), np.repeat(r4, n + 1)
            def lips(p, up=up, th=th, Tl=Tl, Rl=Rl): x, u, d = M.curves(Tl, p[O], p[F]); return np.c_[x, (u - th * .42 if up else d + th * .42) + Rl * th * .62]
            m.mesh(nm, parent, "Lips", lips({O: 0, F: 0}), np.c_[(Tl + 1) / 2 * (N - 1), (Rl + 1) / 2 * (N - 1)], strip(n, 3), axes, lips)
    for nm, up in (("LineLow", False), ("LineUp", True)):
        k = 1.0 if up else .72; st = flat(paint_stroke(gap=0), M.ink if up else np.clip(M.ink * .75 + warm * .25, 0, 255)); x0, y0 = m.texture(nm, st); v = np.repeat([-1, 1], n + 1)
        def line(p, up=up, k=k, v=v):
            x, u, d = M.curves(t, p[O], p[F]); y = u if up else d; dx, dy = np.gradient(x), np.gradient(y); L = np.hypot(dx, dy) + 1e-9; nx, ny = -dy / L, dx / L; h = M.lw * k * 1.0; return np.c_[np.tile(x, 2) + np.tile(nx, 2) * v * h, np.tile(y, 2) + np.tile(ny, 2) * v * h], 1.0 if up else float(ss(0, .08, p[O]))
        m.mesh(nm, parent, nm, line({O: 0, F: 0})[0], np.c_[(Td + 1) / 2 * 511, np.repeat([0, 47], n + 1)] - [x0, y0], strip(n, 1), {O: (0, .08, .5, 1), F: (-1, 0, 1)}, line)
