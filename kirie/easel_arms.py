"""Arms in other poses, hands and things to hold, drawn by a language model: the easel with the finished figure lying pale on its paper, and on it the pose that the character file asks for ([arms.*], [hands.*], [things.*], docs/CAST.md).

A scene is one pose with one hand: `hold` (the hand it comes with) or `raised:open`. Its parts, back to front:

    POSE_upper     the upper arm, down to a round end about the elbow. It lies where the hanging arm lay, under the clothes of the torso
    HAND_palm      the hand, but for what lies over the thing it holds
    POSE_fore      forearm and cuff, over the wrist
    THING          what is held, whole; THING_swing what hangs from it, if the character file has a `swing` for it
    HAND_fingers   what lies over it

A pose for both arms is drawn on her right side; the other one is its mirror image. The guide, in blue: the bones and the joint, her own hanging arm laid into the pose (`own`: to take from), and hands with the right bones (hands.py).

What nobody has drawn before has gates of its own (`Raised.extra`): `sleeve`, `hand`, `thing`; `ink` and `palette` are those of the whole figure.

    python -m kirie.easel_arms RUN [--by ..] [--by2 ..] [--only POSE,HAND,THING,..]          all of it (`kirie draw NAME --arms`)
    python -m kirie.easel RUN --arms SCENE --dir draw/arms --check [PART]                    these gates, by hand (--sabotage PART breaks a finished part)

Places are pixels of the paper, as in easel_whole.py."""
import argparse, copy, json, re, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from . import arms, easel_whole as tall, hands, whole
from .arms import _unit, ang, rot
from .cast import ROOT, Cast
from .draw import Layer, Shape, hexa, lab
from .easel import Board
from .easel_whole import Tall
from .hands import DIGITS
from .pose import Arm, ss
from .rig import cel

LIM = dict(disc=.93, wide=(.72, 1.35), joint=(.82, 1.2), cuff=(.80, 1.25), end=.14, pattern=.45, folds=3, long=(.76, 1.28), thick=(.66, 1.42), over=.45, twin=.72, show=.45, size=(.86, 1.16), nails=1, wrist=.10, held=(.84, 1.18), tall=.80, forms=8, tone=6.0)
BLUE = (40, 120, 255)


# -- what the character file asks for ------------------------------------------------------------------------------------
def asked(cast): t = cast.t; return t.get("arms", {}), t.get("hands", {}), t.get("things", {})


def home(cast, hand):
    """the pose a hand is drawn in: the first that comes with it, else the first that can change to it"""
    A, _, _ = asked(cast); return next((p for p, t in A.items() if t.get("hand") == hand), None) or next((p for p, t in A.items() if hand in t.get("hands", [])), None) or next((p for p, t in A.items() if "hands" not in t), None)


def kind(name, t): return t.get("kind") or next((k for k in hands.KINDS if k in name), "cradle" if t.get("both") else "grip" if t.get("holds") else "open")


def parts_of(cast, pose, hand):
    """-> {part: words about it}, back to front"""
    A, H, T = asked(cast); a, h = A[pose], H[hand]; held = h.get("holds"); K = hands.KINDS[kind(hand, h)]; both = a.get("side") == "both"; two = " (drawn on her right side; the other arm is its mirror image)" if both else ""
    o = {f"{pose}_upper": f"the UPPER ARM of: {a['part']}{two}. From the shoulder down to the elbow, in its sleeve. It ends in a round elbow about the joint of the guide",
         f"{hand}_palm": f"the HAND: {h['part']}. {K.words}" + (f" On this part: palm, back of the hand, wrist and thumb. The four fingers that lie over the {held} are the next part." if held else " All of it is on this part."),
         f"{pose}_fore": f"the FOREARM of: {a['part']}{two}, with its cuff. From the elbow, where it begins as round as the upper arm ends, to the cuff, out of which the hand comes"}
    if held: o |= {held: T[held]["part"] + ". Complete, also where the hand covers it", **({f"{held}_swing": T[held]["swing"]["part"] + f". It hangs from the {held} at the place `root` of the guide and swings there: it is drawn hanging straight down from it, complete"} if T[held].get("swing", {}).get("part") else {}), f"{hand}_fingers": f"the FINGERS that lie over the {held}: index, middle, ring, pinky, and `back`: the strip of the hand at their roots, so that no {held} looks out between them there. The same hand as `{hand}_palm`"}
    return o


def hand_ids(L, wrist):
    """which shapes of a hanging arm are its hand"""
    o = {s.id for s in L.shapes if re.match("palm|thumb|index|middle|ring|pinky|nail|wrist|hand|web|mid_", s.id)}; return o | {s.id for s in L.shapes if s.on and s.on[0] in o} | {s.id for s in L.shapes if len(s.P) and s.kind != "edge" and s.P[:, 1].min() > wrist - 5}


class Raised(Tall):
    def __init__(self, run, scene, dir="draw/arms"):
        super().__init__(run, raw=True, dir="draw/whole"); c = self.cast; self.scene = scene; A, H, T = asked(c); self.pose, _, hand = scene.partition(":"); a = self.arm = A[self.pose]; self.hand_ = hand = hand or a["hand"]; h = H[hand]; self.held = h.get("holds"); self.both = a.get("side") == "both"; self.side = "l" if a.get("side") == "l" else "r"; self.measure(); self.dir = c.run / dir; self.dir.mkdir(exist_ok=True, parents=True)
        far = whole.parts(c); q = f"arm_{self.side}"; s, box = far[q]; img = cel(s, q); size = np.array([self.W0, self.H0], float); o = np.array([self.ox, 0.0]); H_ = Arm(img[..., 3], box, -1 if self.side == "r" else 1, self.man.cx, {k: np.array(v) * size for k, v in s.parts[q].get("joints", {}).items()}); _, _, mid, r = arms.cut(img, box, H_.S, H_.E, H_.Wr)
        self.hang = [H_.S + o, mid + o, H_.Wr + o]; self.r = float(r); self.S = self.hang[0]; self.E, self.Wr = (np.array(a[k], float) * size + o for k in ("elbow", "wrist")); self.k = self.man.hand / 1000; self.flip = 1.0 if self.side == "r" else -1.0
        self.img, self.box = img, (box[0] + self.ox, box[1], box[2]); self.names = parts_of(c, self.pose, hand)
        # the hand of the guide, and what it holds
        K = kind(hand, h); t = T.get(self.held, {}); R = self.man.R; w, tl = t.get("size", (.70, 1.15)); self.size = np.array([w, tl], float) * R; g = hands.hand(K, self.size[0] / 2 / self.k); f = ang(self.Wr - self.E); up = bool(t) and float(t.get("upright", 0)) > 0
        axis = g.axis * [self.flip, 1] if g.axis is not None else None; self.turn = float(-90 - ang(axis)) if up and axis is not None else f + 90 + float(h.get("tilt", 0)); put = lambda P: rot(np.asarray(P, float) * [self.flip, 1] * self.k, self.turn) + self.Wr; self.grip = self.axis = None
        if g.grip is not None and t:
            if self.both: self.Wr = np.array([self.man.cx + self.ox - rot(g.grip * [self.flip, 1] * self.k, self.turn)[0] - .16 * self.flip * self.size[0], self.Wr[1]])      # both hands hold one thing in the middle of her: how far out the wrist is follows from that. A little further out than one hand would: the fingertips do not meet
            self.grip, self.axis = put(g.grip), rot(axis, self.turn)
            if self.both: self.grip[0] = self.man.cx + self.ox
        self.g = g; self.joints = {d: put(P) for d, P in g.joints.items()}; self.width = 367 * self.k; self.dir_ = _unit(self.Wr - self.E); own = lambda s: f"{hand}_fingers" if t and any(s.id.startswith(d) for d in (*g.front, "back")) else f"{hand}_palm"; self.guide = Layer("guide"); self.of = {}
        for s in g.shapes:
            s = copy.deepcopy(s); s.P = put(s.P) if len(s.P) else s.P; s.width = [self.outline * .8] if s.width else None; self.guide.shapes.append(s)
            if s.kind != "edge": self.of.setdefault(own(s), []).append(s.id)
        if t and g.front: J = [self.joints[d][0] for d in DIGITS[1:]]; out = hands._outline([[(*((p - self.Wr) / self.k), .85 * hands.THICK[d][0]) for d, p in zip(DIGITS[1:], J)]], 6.0) * self.k + self.Wr; i = hands._few(out, 14); n = next(i_ for i_, s in enumerate(self.guide.shapes) if s.id in g.front); self.guide.shapes.insert(n, Shape("back", "fill", out[i], [False] * len(i), (255, 214, 200))); self.of[f"{hand}_fingers"].append("back")
        if t: n = next((i for i, s in enumerate(self.guide.shapes) if s.id == "back"), len(self.guide.shapes)); self.guide.shapes[n:n] = self._thing(t)
        self.root = None if not t.get("swing") else self.grip + self.axis * self.size[1] * float(t["swing"]["root"][1]) + np.array([-self.axis[1], self.axis[0]]) * self.size[0] * float(t["swing"]["root"][0])
        if self.root is not None: self.guide.shapes += [Shape("root", "ink", self.root + np.array([[-26, -26], [26, 26], [0, 0], [26, -26], [-26, 26]]), [True] * 5, BLUE, (), [6.0])]
        self.own = Layer("own"); self.own.shapes = self._own(self.layers.get(q)); self.sleeve_ = self._sleeve()
        # what lies on the paper: the finished figure without its hanging arm, and the new parts
        gone = {"arm_r", "arm_l"} if self.both else {q}; at = self.order.index(q); self.order.insert(at, f"{self.pose}_upper"); self.order = [p for p in self.order if p not in gone]; self.figure = [p for p in self.order if p in self.layers]; self.order += [p for p in self.names if p != f"{self.pose}_upper"]; self.mine_ = {p: None for p in self.names}; self.H0 = 0; self.drawn = True; self.design = Layer("design")
        for p, w_ in self.names.items(): c.parts[p] = dict(part=w_, hidden="", without="")
        if self.both: self.order = [x for p in self.order for x in ((p, p + "_m") if p in self.names and p != self.held else (p,))]
        for p in self.names:
            if (f_ := self.dir / f"{p}.txt").exists(): L = self.layers[p] = Layer(p); L.shapes = [tall.parse(l) for l in f_.read_text().splitlines() if l.strip()]
        self.sound = {}

    def _thing(self, t):
        """the body of what is held, about its grip: a box that narrows a little downwards, and the strip that the hand covers"""
        w, h = self.size / 2; g, a = self.grip, self.axis; n = np.array([-a[1], a[0]]); top = float(t.get("grip", .5)) * 2 * h; at = lambda x, y: g + n * x + a * y; low = float(t.get("narrow", .88)); P = [at(-w, top), at(w, top), at(w * low, top - 2 * h), at(-w * low, top - 2 * h)]; return [Shape("body", "fill", P, [True] * 4, (225, 235, 240)), Shape("body_e", "edge", [], [], None, ("body",), [self.outline])]

    def _laid(self, V, half):
        """places on the hanging arm -> where they are in the pose: its upper arm or its forearm, turned, and seen shorter as the rig does it (arms.pull)"""
        S, M, W = self.hang; A, B, C, D = (S, M, self.S, self.E) if half == "u" else (M, W, self.E, self.Wr); k = np.hypot(*(D - C)) / np.hypot(*(B - A)); return rot(arms.pull(np.asarray(V, float), A, B, k) - A, ang(D - C) - ang(B - A)) + C

    def _own(self, L):
        """her hanging arm as shapes, without its hand, cut at the elbow and laid into the pose: `u_..` the upper arm, `f_..` the forearm"""
        if L is None or not L.shapes: return []
        S, M, W = self.hang; m = _unit(_unit(M - S) + _unit(W - M)); hand_ = hand_ids(L, W[1]); out = []; n0 = np.array([-m[1], m[0]])
        for half, sg in (("u", -1), ("f", 1)):
            ids = {}
            for s in L.shapes:
                if s.id in hand_: continue
                if s.kind == "edge":
                    if s.on[0] in ids: q = copy.deepcopy(s); q.id, q.on = f"{half}_{s.id}", (f"{half}_{s.on[0]}",); q.width = [float(np.median(L.rim(s, L[s.on[0]], 6.0)[1])) if len(L.rim(s, L[s.on[0]], 6.0)[1]) else s.width[0]]; q.span = ids[s.on[0]]; out.append(q)
                    continue
                if s.on and s.on[0] not in ids: continue
                t = sg * ((s.P - M) @ m); q = copy.deepcopy(s); q.id, q.on, q.rimw = f"{half}_{s.id}", tuple(f"{half}_{i}" for i in s.on if i in ids), None
                if (t >= 0).all(): q.P = self._laid(s.P, half); ids[s.id] = s.span; out.append(q); continue
                D, u = s.curve(6.0); D = D[:-1] if s.closed else D; ins = sg * ((D - M) @ m) >= 0
                if ins.sum() < 4: continue
                if s.closed: k = int(np.flatnonzero(ins & ~np.roll(ins, 1))[0]) if not ins.all() else 0; D, ins = np.roll(D, -k, 0), np.roll(ins, -k)
                lab_, n = nd.label(ins); big = 1 + int(np.argmax(np.bincount(lab_)[1:])); z = lab_ == big; D = D[z]; w_ = None if s.closed or not s.width else np.interp(np.linspace(0, 1, 3), np.linspace(0, 1, int(z.sum())), s.widths(u)[z]); far = max(3, len(D) // 14); i = sorted({0, len(D) - 1, *range(0, len(D), far)}); D = D[i]; ids[s.id] = (0, len(D) - 1); P = self._laid(D, half); c = [j in (0, len(D) - 1) for j in range(len(D))]
                if s.closed and s.kind == "fill":                                          # it closes about the elbow in a half circle
                    e, (a, b) = self.E, (P[-1], P[0]); th0, th1 = np.radians(ang(a - e)), np.radians(ang(b - e)); way = (self.E - self.S) if half == "u" else (self.E - self.Wr); d = (th1 - th0) % (2 * np.pi); mid = th0 + d / 2; d = d if np.array([np.cos(mid), np.sin(mid)]) @ way > 0 else d - 2 * np.pi; tt = np.linspace(0, 1, 9)[1:-1]; ra = np.hypot(*(a - e)) * (1 - tt) + np.hypot(*(b - e)) * tt; arc = e + np.c_[np.cos(th0 + d * tt), np.sin(th0 + d * tt)] * ra[:, None]; ids[s.id] = None; P = np.vstack([P, arc]); c = [False] * len(P)
                q.P, q.corner = P, np.array(c, bool); q.width = list(w_) if w_ is not None else q.width; out.append(q)
        return out

    def _sleeve(self):
        """how wide her own sleeve is, at five places of each half, on both sides of the bone; and the cuff"""
        S, M, W = self.hang; o = {}
        for half, A, B in (("u", S, M), ("f", M, W)): v = _unit(B - A); o[half] = [self._across(lambda P: nd.map_coordinates((self.img[..., 3] > 128).astype(np.uint8), ((P - self.box[:2]) / self.box[2])[:, ::-1].T, order=0) > 0, A + t * (B - A), v) for t in (.35, .55, .75, .9)]
        v = _unit(W - M); o["cuff"] = self._across(lambda P: nd.map_coordinates((self.img[..., 3] > 128).astype(np.uint8), ((P - self.box[:2]) / self.box[2])[:, ::-1].T, order=0) > 0, W - .05 * np.hypot(*(W - M)) * v, v); return o

    @staticmethod
    def _across(on, p, v, far=700):
        u = np.arange(-far, far); g = on(p + u[:, None] * np.array([-v[1], v[0]])); l, _ = nd.label(g); i = np.flatnonzero(g)
        return 0.0 if not len(i) else float((l == l[i[np.abs(i - far).argmin()]]).sum())

    # -- the paper
    def known(self, frame): return np.zeros((1000, 1000), bool)
    def hidden(self, part): return None
    def sources(self): return dict(upper=self.upper, guide=self.guide, own=self.own)

    def mine(self, frame, parts=None, n=1000, back=None, ss=1):
        if self.both:
            X = 2 * (self.man.cx + self.ox)
            for p in self.names:
                if p == self.held or p not in self.layers: continue
                t = self.layers[p].text()
                if self.sound.get(p) != t:
                    L = Layer(p + "_m"); L.shapes = copy.deepcopy(self.layers[p].shapes); self.sound[p] = t; self.layers[p + "_m"] = L
                    for s in L.shapes: s.P = s.P * [-1, 1] + [X, 0] if len(s.P) else s.P; s.to = s.to and (s.to[0], *[(X - q[0], q[1]) for q in s.to[1:]])
            parts = parts and [*parts, *[p + "_m" for p in parts if p + "_m" in self.layers and p + "_m" in self.order]]
        return super().mine(frame, parts, n, back, ss)

    def lines(self, frame, n=1000):
        """the guide, as blue lines"""
        at, k = self.window(frame); k = k * 1000 / n; w = [max(1.6 * k, 5.0)]; G = [Shape(s.id, s.kind, s.P, s.corner, BLUE, s.on, w if s.width else None, alpha=0.0 if s.closed else 1.0, span=s.span) for s in (*[q for q in self.own.shapes if q.kind == "edge" or q.kind == "fill"], *self.guide.shapes) if s.kind != "shade"]; c = np.linspace(0, 2 * np.pi, 33); G += [Shape("b1", "ink", [self.S, self.E], [0, 0], BLUE, (), w), Shape("b2", "ink", [self.E, self.Wr], [0, 0], BLUE, (), w), Shape("b3", "ink", self.E + self.r * np.c_[np.cos(c), np.sin(c)], [0] * 33, BLUE, (), w)]
        if self.axis is not None: G.append(Shape("b4", "ink", [self.grip - self.axis * self.size[1], self.grip + self.axis * self.size[1]], [0, 0], BLUE, (), w))
        if not self.own.shapes: G += [Shape(f"w{i}", "ink", [a + sg * b * np.array([-v[1], v[0]]) for a, b in zip(A, H)], [0] * len(A), BLUE, (), w) for i, (A, H, v) in enumerate((( [self.S + t * (self.E - self.S) for t in (.35, .55, .75, .9)], self.sleeve_["u"], _unit(self.E - self.S)), ([self.E + t * (self.Wr - self.E) for t in (.35, .55, .75, .9)], self.sleeve_["f"], _unit(self.Wr - self.E)))) for sg in (-.5, .5)]
        L = Layer("g"); L.shapes = G; return L.render(at, k, (n, n), 1)

    def paper(self, frame, n=1000, guide=True, parts=None):
        fig, _ = self.mine(frame, self.figure, n, None, 2); o = 255 - (255 - fig) * .42; q = [p for p in self.names if p in self.layers]
        if q: d, A = self.mine(frame, q, n, o, 2); o = d
        else: A = np.zeros((n, n), np.float32)
        if guide: _, a = self.lines(frame, n); a = a * (1 - .65 * (A > .5)); o = o * (1 - a[..., None]) + np.array(BLUE) * a[..., None]
        return o.clip(0, 255).astype(np.uint8)

    def picture(self, frame, part=None): return Image.fromarray(self.paper(frame, guide=False))

    def marks(self, frame):
        (x, y), k = self.window(frame); m = dict(shoulder=self.S, elbow=self.E, wrist=self.Wr, **({"grip": self.grip} if self.grip is not None else {})); t = [f"{n} {(p[0] - x) / k:.0f},{(p[1] - y) / k:.0f}" for n, p in m.items()]; return f" The guide: {', '.join(t)}; the joint at the elbow is a circle of {self.r / k:.0f}."

    def look(self, frame, part=None, guide=True):
        if part == "own": self.count["look"] += 1; at, k = self.window(frame); c, a = self.own.render(at, k, (1000, 1000), 2); return f"`own`: her hanging arm laid into the pose, frame {self._f(frame)}.{self.marks(frame)}{self.list_(self.own, frame)}", Image.fromarray((np.array(self.bg, np.float32) * (1 - a[..., None]) + c).clip(0, 255).astype(np.uint8))
        if part and part not in self.names and part in self.layers: self.count["look"] += 1; return f"`{part}` of the finished figure, alone, frame {self._f(frame)}.{self.list_(self.layers[part], frame)}", self.alone(part, frame)
        t, im = super().look(frame, part, guide); return t.replace("The drawing's lines", "Her lines"), im

    def frame_all(self): P = np.vstack([self.S, self.E, self.Wr, *self.joints.values(), *([self.grip + .6 * self.size[1] * self.axis, self.grip - .6 * self.size[1] * self.axis] if self.grip is not None else [])]); P = np.vstack([P, P * [-1, 1] + [2 * (self.man.cx + self.ox), 0]]) if self.both else P; a, b = P.min(0) - 420, P.max(0) + 420; s = float((b - a).max()); c = (a + b) / 2; return (float(c[0] - s / 2), float(c[1] - s / 2), s)

    # -- the gates
    def on(self, part, P):
        """is a part painted at these places"""
        P = np.asarray(P, float); lo, hi = P.min(0) - 8, P.max(0) + 8; k = max(1.0, float((hi - lo).max()) / 900); a = self.layers[part].render(lo, k, tuple(int(v) for v in np.ceil((hi - lo) / k) + 1), 1)[1] > .5; q = ((P - lo) / k).astype(int); return a[q[:, 1], q[:, 0]]

    def sleeve(self, part):
        L, half = self.layers[part], "u" if part.endswith("_upper") else "f"; A, B = (self.S, self.E) if half == "u" else (self.E, self.Wr); v = _unit(B - A); out = []; k0 = self.E; say = lambda p, s, w: out.append((100, self._at(*p, s), f"sleeve: {w}")); name = "upper arm" if half == "u" else "forearm"
        yy, xx = np.mgrid[-1:1:25j, -1:1:25j]; D = np.c_[xx.ravel(), yy.ravel()]; D = D[np.hypot(*D.T) < .9]; back = D @ (v if half == "u" else -v) > 0; got = float(self.on(part, self.E + self.r * D[back]).mean()); self.said["disc"] = round(got, 2)
        if got < LIM["disc"]: say(self.E, 3.2 * self.r, f"the {name} does not reach round the elbow: it covers {100 * got:.0f}% of the half circle beyond the joint (in the guide), and a gap opens when the arm bends. Let it go on in a round end about the joint")
        W = [self._across(lambda P: self.on(part, P), A + t * (B - A), v) for t in (.35, .55, .75, .9)]; Q = [a / max(b, 1) for a, b in zip(W, self.sleeve_[half])]; self.said["wide"] = round(max(Q, key=lambda q: abs(np.log(max(q, .01)))), 2)
        for t, q in zip((.35, .55, .75, .9), Q):
            if not LIM["wide"][0] * (.8 if half == "f" and t > .7 else 1) <= q <= LIM["wide"][1]: say(A + t * (B - A), 3 * self.r, f"at 500,500 the {name} is {q:.2f} times as wide as her hanging arm is there: it is the same sleeve"); break      # (a wide sleeve slides back from the cuff of a raised arm: less of it there)
        j = self._across(lambda P: self.on(part, P), self.E + (.02 if half == "f" else -.02) * np.hypot(*(B - A)) * v, v) / (2 * self.r); self.said["joint"] = round(j, 2)
        if not LIM["joint"][0] <= j <= LIM["joint"][1]: say(self.E, 3.2 * self.r, f"across the elbow the {name} is {j:.2f} times as wide as the circle of the joint: both halves meet there, both as wide as the circle")
        ink = lambda S: sum(float(np.hypot(*np.diff(s.curve(6.0)[0], axis=0).T).sum()) for s in S if s.kind == "ink"); own = [s for s in self.own.shapes if s.id.startswith(half + "_")]; base = ink(own)
        if base > 4 * self.r:
            q = ink(L.shapes) / base; self.said["pattern"] = round(q, 2)
            if q < LIM["pattern"]: say((A + B) / 2, float(np.hypot(*(B - A))) + 2 * self.r, f"the pattern of her sleeve is missing on the {name}: it has {100 * q:.0f}% of the lines that are on her hanging arm. It follows the arm (`own` has it)")
        bend = 180 - abs(arms.wrap(ang(self.S - self.E) - ang(self.Wr - self.E)))
        if bend > 50:                                                                      # cloth gathers on the inner side of a bent elbow
            c = self.E + .75 * self.r * _unit(_unit(self.S - self.E) + _unit(self.Wr - self.E)); have = {(s.kind, tuple(np.round(s.P.mean(0)))) for s in self.own.shapes if len(s.P)}; n = [s.id for s in L.shapes if s.kind in ("ink", "shade") and np.hypot(*(s.curve(6.0)[0] - c).T).min() < .55 * self.r and (s.kind, tuple(np.round(s.P.mean(0)))) not in have]; self.said["folds"] = len(n)
            if len(n) < LIM["folds"]: say(c, 2.6 * self.r, f"the arm is bent, and round 500,500, on the inner side of the elbow, the {name} has {len(n)} folds or shadows: the cloth gathers there: short folds that run together at the crease, a shadow under each")
        if half == "f":
            t = np.linspace(-.35, .35, 141) * self.man.hand; z = self.on(part, self.Wr + t[:, None] * v); e = float(t[z].max()) / self.man.hand if z.any() else -1; self.said["end"] = round(e, 2); w = self._across(lambda P: self.on(part, P), self.Wr - .05 * np.hypot(*(B - A)) * v, v) / max(self.sleeve_["cuff"], 1); self.said["cuff"] = round(w, 2)
            if abs(e) > LIM["end"]: say(self.Wr, 900., f"the cuff ends {abs(e) * self.man.hand / .9:.0f} units {'beyond' if e > 0 else 'before'} the guide's wrist: the hand comes out of it there")
            if not LIM["cuff"][0] <= w <= LIM["cuff"][1]: say(self.Wr, 900., f"the cuff is {w:.2f} times as wide as the one on her hanging arm")
        else:
            if not self.on(part, self.S[None] + .15 * (self.E - self.S))[0]: say(self.S, 900., "the upper arm does not reach up to its shoulder joint: it begins there under the clothes of the torso, in a round cap")
        return out

    def masks(self, S, f, n=700):
        """{id: where it is painted} of closed shapes, in a frame"""
        o = {}
        for s in S: z = np.zeros((n, n), np.uint8); cv2.fillPoly(z, [np.round((s.curve(4.0)[0] - f[:2]) / f[2] * n).astype(np.int32)], 1); o[s.id] = z > 0
        return o

    def hand_frame(self): P = np.vstack([s.P for s in self.guide.shapes if len(s.P) and not s.id.startswith("body")]); a, b = P.min(0), P.max(0); s = float((b - a).max()) * 1.25; c = (a + b) / 2; return (float(c[0] - s / 2), float(c[1] - s / 2), s)

    def hand(self, part):
        L = self.layers[part]; f = self.hand_frame(); n = 700; px = f[2] / n; G = {s.id: s for s in self.guide.shapes if s.id in self.of[part]}; want = [i for i in G if i in ("palm", "back", *DIGITS)]; mg = self.masks(G.values(), f); out = []; say = lambda w, z=None: out.append((100, f if z is None else z, f"hand: {w}")); F = [s for s in L.shapes if s.kind == "fill"]; mine = {d: [s for s in F if re.match(rf"{d}(?![a-z])", s.id) and "nail" not in s.id] for d in want}; none = [d for d in want if not mine[d] and d != "back"]; other = [d for d in ("palm", *DIGITS) if d not in want and any(re.match(rf"{d}(?![a-z])", s.id) for s in F)]
        if none: say(f"there is no {', no '.join(none)}. Each is a fill of its own with that name (`take guide {','.join(none)}*` gives the guide's)")
        if other: say(f"{', '.join(other)} does not belong on this part, but on the hand's other one")
        mm = {d: np.any(list(self.masks(v, f).values()), 0) for d, v in mine.items() if v}; M = self.masks(F, f); top = np.zeros((n, n), bool); show = {}; good = 0; axis = {}; tg = np.zeros((n, n), bool); sg = {}
        for s in F[::-1]: d = next((d for d, v in mine.items() if s in v), None); show[d] = show.get(d, 0) + int((M[s.id] & ~top).sum()); top |= M[s.id]
        for d in [i for i in G if i in mg and G[i].kind == "fill"][::-1]: sg[d] = int((mg[d] & ~tg).sum()); tg |= mg[d]
        for d in want:
            if d not in mm or d in ("palm", "back"): continue
            c = np.argwhere(mg[d]); m0 = c.mean(0); ax = np.linalg.svd((c - m0)[::max(1, len(c) // 500)], full_matrices=False)[2][0]; long = lambda z: float(np.ptp((np.argwhere(z) - m0) @ ax)); thick = lambda z: 2 * float(nd.distance_transform_edt(np.pad(z, 1)).max()); a, b = long(mm[d]) / long(mg[d]), thick(mm[d]) / thick(mg[d]); same = float((mm[d] & mg[d]).sum() / max(mg[d].sum(), 1)); twin = max((float((mm[d] & mm[e]).sum() / max(min(mm[d].sum(), mm[e].sum()), 1)) for e in mm if e not in (d, "palm", "back")), default=0); seen = show.get(d, 0) / max(sg.get(d, 1), 1); bad = [w for w, x in ((f"is {a:.2f} times as long as the guide's", not LIM["long"][0] <= a <= LIM["long"][1]), (f"is {b:.2f} times as thick as the guide's", not LIM["thick"][0] <= b <= LIM["thick"][1]), ("does not lie where the guide's does", same < LIM["over"] and not (self.held and d == "thumb")), ("lies on another finger, the same shape twice", twin > LIM["twin"]), ("is nearly all covered", seen < LIM["show"] and sg.get(d, 0) > 120)) if x]; good += not bad; axis[d] = (a, b)      # (a thumb behind a glass may show its ball or its tip, as the drawer likes)
            if bad: say(f"`{d}` " + ", ".join(bad))
        self.said["digits"] = f"{good}/{sum(d in DIGITS for d in want)}"
        self.nails = [i[:-5] for i in G if i.endswith("_nail") and sg.get(i[:-5], 0) > 120 and not (self.held and i.startswith("thumb"))]      # (a thumb that goes round behind the thing has its nail there)
        for d in self.nails:
            c = np.argwhere(mg[d + "_nail"]).mean(0)[::-1] * px + f[:2]; have = [s for s in L.shapes if s.closed and "nail" in s.id and np.hypot(*(s.P.mean(0) - c)) < 95 * self.k * 1.4]
            if not have: say(f"`{d}` has no nail: it shows here, near the tip (name it nail_{d})", self._at(*c, 360.))
        if "palm" in mm:
            P = np.vstack([s.P for s in F]); Q = np.vstack([s.P for s in G.values()]); size = float(np.ptp(P @ self.dir_) / np.ptp(Q @ self.dir_)); self.said["size"] = round(size, 2); w = self.on(part, self.Wr - np.linspace(.02, LIM["wrist"], 8)[:, None] * self.man.hand * self.dir_).mean(); self.said["wrist"] = round(float(w), 2)
            if not LIM["size"][0] <= size <= LIM["size"][1]: say(f"it is {size:.2f} times as long as the guide's")
            if w < .99: say("the wrist ends in the open: it goes on under the cuff by a tenth of the hand's length beyond the wrist of the guide, its two sides without a step", self._at(*self.Wr, 700.))
        soft = [s for s in L.shapes if s.kind in ("shade", "ink") and "nail" not in s.id]
        if len(soft) < 2: say("it is flat: no shade and no line but the outline. A soft shade where one finger lies on another and under the cuff, two or three short lines where a finger bends")
        if self.held and part.endswith("_fingers") and self.held in self.layers and mm:
            z = np.any([m for d, m in mm.items()], 0); cup = cv2.resize(self.alpha(self.held, f), (n, n)) > .5; q = float((z & cup).sum() / max(z.sum(), 1)); self.said["over"] = round(q, 2)
            if q < .3: say(f"the fingers do not lie over the {self.held}: only {100 * q:.0f}% of them do")
        return out

    def thing(self, part):
        t = asked(self.cast)[2][part]; out = []; w, h = self.size; g, a = self.grip, self.axis; n = np.array([-a[1], a[0]]); f = self._at(*(g + a * (float(t.get("grip", .5)) - .5) * h), 1.5 * max(w, h)); say = lambda x: out.append((100, f, f"thing: {x}")); L = self.layers[part]
        q = self._across(lambda P: self.on(part, P), g, a) / w; self.said["held"] = round(q, 2); u = np.arange(-1.6 * h, 2.2 * h, 4.0); z = self.on(part, g + u[:, None] * a); up = float(t.get("grip", .5)); l = float(min(z[u > 0].sum() * 4 / (up * h), z[u <= 0].sum() * 4 / ((1 - up) * h))); self.said["tall"] = round(l, 2); u = np.arange(-1.2 * w, 1.2 * w, 4.0); z = np.flatnonzero(self.on(part, g + u[:, None] * n)); off = abs(float(u[z].mean())) / w if len(z) else 1; self.said["off"] = round(off, 2)
        if not LIM["held"][0] <= q <= LIM["held"][1]: say(f"where the hand holds it, it is {q:.2f} times as wide as the guide's: the fingers are bent round that width")
        if off > .12: say("it does not stand on the guide's axis")
        if l < LIM["tall"]: say(f"it is {l:.2f} times as tall as the guide's, above the hand or below it, or it has a hole where the hand holds it: it is complete, the hand is another part")
        if len(L.shapes) < LIM["forms"]: say(f"it is made of {len(L.shapes)} shapes: a thing in this drawing has its own light, shadow and details")
        return out

    def extra(self, part, frame=None):
        self.said = {}; X = []; h = part.startswith(self.hand_ + "_")
        for g in ((self.sleeve,) if part.startswith(self.pose + "_") else (self.hand,) if h else (self.hangs,) if part.endswith("_swing") else (self.thing,)) + (self.ink_, self.palette): X += g(part)
        if h or part.startswith(str(self.held)): X = [x for x in X if "with nothing in it" not in x[2]]      # (a hand and a cup have calm places)
        if h: X = [x for x in X if "the lines inside your forms" not in x[2]]      # (one finger's outline on another is an outline)
        if part.endswith("_swing") and .45 <= self.said.get("line", 1) <= 1: X = [x for x in X if "ink: your outlines" not in x[2]]      # (a small thing has a thinner line)
        if frame is None: return X
        x, y, s = frame; return [q for q in X if x < q[1][0] + q[1][2] / 2 < x + s and y < q[1][1] + q[1][2] / 2 < y + s] if s < 3000 else X

    def hangs(self, part):
        """what swings on the thing: it begins at its root and hangs below it"""
        P = np.vstack([s.P for s in self.layers[part].shapes if len(s.P)]) - self.root; f = self._at(*self.root, 700.); d = float(np.hypot(*P.T).min()) / self.man.R; up = float(-P[:, 1].min() / max(np.ptp(P[:, 1]), 1)); self.said["root"] = round(d, 2); out = []
        if d > .06 or not self.on(part, self.root[None] + [0, .04 * self.man.R])[0]: out.append((100, f, "thing: it does not begin at the guide's `root`: it swings about that place"))
        if up > .35: out.append((100, f, f"thing: {100 * up:.0f}% of it lie above the place it hangs from"))
        return out

    def palette(self, part):
        held = self.held and part.startswith(self.held)
        if held: named = self.named; self.named = [*named, *[np.array(tall.rgb(v), float) for v in asked(self.cast)[2][self.held].get("colours", [])]]
        try: return super().palette(part)
        finally:
            if held: self.named = named

    def ink_gate(self, part, frame):
        """(a finger has no line where it grows out of the hand, a forearm none where it begins at the elbow, a wrist none under its cuff)"""
        if self.layers[part].shapes and not any(s.kind in ("edge", "ink") for s in self.layers[part].shapes): return [(1000, "the outline has no ink: anywhere")]
        X = super().ink_gate(part, frame); (x, y), k = self.window(frame); keep = []
        for n, w in X:
            P = np.array([[float(v) for v in p] for p in re.findall(r"(-?\d+),(-?\d+)", w)]) * k + [x, y]; free = np.zeros(len(P), bool)
            if part.startswith(self.pose + "_"): free |= np.hypot(*(P - self.E).T) < 1.35 * self.r
            if part.endswith("_palm"): free |= (P - self.Wr) @ self.dir_ < .06 * self.man.hand
            if part.endswith("_fingers"): R = np.array([self.joints[d][0] for d in DIGITS]); free |= np.min([np.hypot(*(P - r).T) for r in R], 0) < 110 * self.k
            if not free.all(): keep.append((n, w))
        return keep

    def edges(self, part, frame): return self.ink_gate(part, frame)                        # (all of it is lifted off anyway: how far one lies under the other is asked by `sleeve` and `hand`)
    def done(self, part, leave=""): return Board.done(self, part, leave) if part not in self.names else self._done(part, leave)

    def _done(self, part, leave):
        self.count["done"] += 1
        if part not in self.layers or not self.layers[part].shapes: return f"nothing is drawn of `{part}`", None
        S, _, E = self.gate(part); ok = self.passes(part, S); out = [f"`{part}`: " + ", ".join(f"{k} {v}" for k, v in {**self.said, "faulty edge": S["bare"]}.items()) + "."] + [f"- frame {self._f(f)}: {w}" for f, w in E[:9]]; out.append("PASSED. Look at it once more, enlarged, with an artist's eye: gates measure, they do not see." if ok else f"LEFT AS IT IS: {leave}" if leave else "NOT DONE. Mend these, then call done again; or call it with `leave` and say why it stays."); return "\n".join(out), Image.fromarray(self.paper(self.frame_of(part), 1000, guide=False))

    def finished(self, f, n=1000): C, _ = self.mine(f, None, n, None, 2); return C.clip(0, 255).astype(np.uint8)

    # -- what the rig reads
    def _raster(self, L, pad=14):
        Q = np.vstack([s.curve(8.0)[0] for s in L.shapes if len(s.P)]); x0, y0 = np.floor(Q.min(0) - pad); x1, y1 = np.ceil(Q.max(0) + pad); c, a = L.render((x0, y0), 1.0, (int(x1 - x0), int(y1 - y0)), 2); return np.dstack([np.where(a[..., None] > 1e-3, c / np.maximum(a[..., None], 1e-3), 0), a * 255]).round().clip(0, 255), (float(x0), float(y0))

    def _round(self, a):
        """how far the round end reaches from the elbow, by angle: at the sides of the upper arm and of the forearm as wide as each is drawn there, and evenly from one to the next, so the ink of the joint runs into both outlines without a step"""
        K = []
        for p, B in ((f"{self.pose}_upper", self.S), (f"{self.pose}_fore", self.Wr)):
            v = _unit(self.E - B); n = np.array([-v[1], v[0]])
            for sg in (-1, 1): u = np.arange(0, 1.6 * self.r, 2.0); on = self.on(p, self.E - .01 * self.r * v + sg * u[:, None] * n) if p in self.layers and self.layers[p].shapes else u < self.r; K.append((np.arctan2(*(sg * n)[::-1]), float(np.clip(u[np.argmin(on)] if not on.all() else u[-1], .8 * self.r, 1.25 * self.r))))
        K.sort(); return np.interp(a, [k[0] for k in K], [k[1] for k in K], period=2 * np.pi)

    def joint(self, part):
        """one half of the arm with an end that is round about the elbow, whatever the arm does: the upper arm's with its ink, the forearm's a little smaller, without, and soft. As wide as the drawing is there, on either side"""
        half = "u" if part.endswith("_upper") else "f"; L = self.layers[part]; a, (x0, y0) = self._raster(L); e = self.E - [x0, y0]; v = _unit(self.E - self.S) if half == "u" else _unit(self.E - self.Wr); lw = self.outline; base = max((s for s in L.shapes if s.kind == "fill"), key=lambda s: float(np.prod(np.ptp(s.P, 0))))
        if half == "f":                                                                    # its own paint without the line, for the round end
            q = Layer(part); q.shapes = [s for s in L.shapes if s.kind != "edge"]; c2, a2 = q.render((x0, y0), 1.0, (a.shape[1], a.shape[0]), 2); inner = np.where(a2[..., None] > 1e-3, c2 / np.maximum(a2[..., None], 1e-3), np.array(base.color, np.float32)); inner = inner * a2[..., None] + np.array(base.color, np.float32) * (1 - a2[..., None])
        else: inner = a[..., :3] * (a[..., 3:] / 255) + np.array(base.color, np.float32) * (1 - a[..., 3:] / 255)
        yy, xx = np.mgrid[:a.shape[0], :a.shape[1]]; X, Y = xx - e[0], yy - e[1]; t = X * v[0] + Y * v[1]; d = np.hypot(X, Y); r = self._round(np.arctan2(Y, X)); out = a.copy(); z = t > 0
        if half == "u": disc = np.clip(r - d + .5, 0, 1); ring = np.clip(d - (r - lw) + .5, 0, 1)[..., None]; ink = np.array(self.ink); far = d > r - 3.2 * lw; plain = np.where((far & (inner @ [.3, .59, .11] < 60))[..., None], np.array(base.color, np.float32), inner); new = np.dstack([plain * (1 - ring) + ink * ring, 255 * disc])
        else: disc = ss(1.0, .92, d / np.maximum(r - 1.1 * lw, 1)); new = np.dstack([inner, 255 * disc])
        out[z] = new[z]; return out.round().clip(0, 255).astype(np.uint8), (x0 - self.ox, y0)

    def export(self, only=None):
        """this scene's parts as the files the rig reads (docs/CAST.md), joints included"""
        d = self.cast.run / "arms"; o = np.array([self.ox, 0.0]); P, H = self.pose, self.hand_; made = []
        def save(f, a, at, **j):
            if not (a[..., 3] > 128).any(): raise ValueError(f"{f}: nothing drawn")
            ys, xs = np.nonzero(a[..., 3] > 2); f = d / f; f.parent.mkdir(parents=True, exist_ok=True); Image.fromarray(a[ys.min():ys.max() + 1, xs.min():xs.max() + 1], "RGBA").save(f); f.with_suffix(".json").write_text(json.dumps(dict(at=[round(float(at[0] + xs.min()), 2), round(float(at[1] + ys.min()), 2)], px=1.0, **{k: np.round(v, 4).tolist() if not isinstance(v, str) else v for k, v in j.items()}, drawn=True), indent=1)); made.append(str(f.relative_to(d)))
        want = lambda p: p in self.layers and self.layers[p].shapes and (only is None or p in only); held = dict(grip=self.grip - o, axis=self.axis) if self.grip is not None else {}
        for p, L in self.layers.items():
            if p in self.names and L.shapes: (self.dir / f"{p}.svg").write_text(L.svg((self.W, self.H)))
        if want(f"{P}_upper"): a, at = self.joint(f"{P}_upper"); save(f"{P}/upper.png", a, at, S=self.S - o, E=self.E - o)
        if want(f"{P}_fore"): a, at = self.joint(f"{P}_fore"); save(f"{P}/fore.png", a, at, E=self.E - o, W=self.Wr - o)
        if want(f"{H}_palm"):                                                              # under the cuff the wrist goes on by a quarter of its width
            a, at = self._raster(self.layers[f"{H}_palm"]); yy, xx = np.mgrid[:a.shape[0], :a.shape[1]]; t = (xx + at[0] - self.Wr[0]) * self.dir_[0] + (yy + at[1] - self.Wr[1]) * self.dir_[1]; a[..., 3] *= np.clip(t + .25 * self.width + .5, 0, 1); save(f"hands/{H}/palm.png", a.round().astype(np.uint8), np.array(at) - o, W=self.Wr - o, dir=self.dir_, width=self.width, side=self.side, **held)
        if want(f"{H}_fingers"): a, at = self._raster(self.layers[f"{H}_fingers"]); save(f"hands/{H}/fingers.png", a.round().astype(np.uint8), np.array(at) - o)
        elif not self.held: (d / f"hands/{H}/fingers.png").unlink(missing_ok=True)
        if self.held and want(self.held): a, at = self._raster(self.layers[self.held]); save(f"things/{self.held}.png", a.round().astype(np.uint8), np.array(at) - o, **held)
        if self.held and want(f"{self.held}_swing"): a, at = self._raster(self.layers[f"{self.held}_swing"]); save(f"things/{self.held}_swing.png", a.round().astype(np.uint8), np.array(at) - o, root=self.root - o)
        t = self.cast.t.get("body", {}).get(f"arm_{self.side}") or {}; f = self.cast.run / f"draw/whole/arm_{self.side}.txt"
        if t.get("hands") and f.exists():                                                  # her hanging hand can change: the arm without it, and that hand alone
            L = Layer("a"); L.shapes = [tall.parse(l) for l in f.read_text().splitlines() if l.strip()]; I = hand_ids(L, self.hang[2][1]); A, B = Layer("a"), Layer("b"); A.shapes, B.shapes = [s for s in L.shapes if s.id not in I and not (s.on and s.on[0] in I)], [s for s in L.shapes if s.id in I or s.on and s.on[0] in I]; a, at = self._raster(A); S, M, W = self.hang; up, fo, e, _ = arms.cut(a.round().astype(np.uint8), (*at, 1.0), S, M, W, flat=True); s = self.side; save(f"hang_{s}/upper.png", up, np.array(at) - o, S=S - o, E=e - o); save(f"hang_{s}/fore.png", fo, np.array(at) - o, E=e - o, W=W - o); a, at = self._raster(B); save(f"hands/own_{s}/palm.png", a.round().astype(np.uint8), np.array(at) - o, W=W - o, dir=_unit(W - M), width=self.width, side=s)
        return made


TOOLS = copy.deepcopy(tall.TOOLS); TOOLS[0]["description"] = "See a square window of the paper as 1000 x 1000 pixels: the finished figure pale, what is drawn new in full colour, the guide in blue. A pixel in that picture is one unit in `draw` with the same frame. Several looks can be asked for at once. With `part`: that part alone, with a list of its shapes; also `own`, `guide`, a part of the finished figure (`arm_r`, `body` ..), or `reference` (the artist's own picture of her; the frame is then in its pixels)."


def call(B, n, a):
    if n == "look": return B.look(a["frame"], a.get("part") or None, a.get("guide", True))
    if n in ("draw", "done") and a["part"] not in B.names: raise ValueError(f"yours are: {', '.join(B.names)}")
Raised.call = call


def board(run, scene, dir="draw/arms"):
    """the easel of a scene: with a design picture it is traced (easel_trace.py), else drawn on the guide"""
    from . import easel_trace; return (easel_trace.Traced if traced(Cast(run), scene) else Raised)(run, scene, dir)


def traced(cast, scene):
    from . import easel_trace; return scene in easel_trace.poses(cast)


def tools(run, scene):
    from . import easel_trace; return easel_trace.tools() if traced(Cast(run), scene) else TOOLS


def brief(c, scene, parts, d, mend, say, base):
    """-> (the instructions, the task, the tools)"""
    from . import easel_trace
    if traced(c, scene): return easel_trace.brief(c, scene, parts, d, mend, say, base)
    B = Raised(str(c.run), scene, dir=d); A, H, T = asked(c); t = c.opt("whole", {}); q = B.M[::6, ::6].reshape(-1, 3).astype(np.float32); pal = B._palette(q[np.abs(q - B.bg).max(-1) > 10], 24); f = B.frame_all(); ref = f" The artist's own picture of her: look(frame, \"reference\"), {' x '.join(map(str, Image.open(c.run / 'ref.png').size))} pixels." if (c.run / "ref.png").exists() else ""; sk = [s for s in (B.layers.get("arm_r") or Layer("")).shapes if s.closed and s.color is not None and s.id.startswith(("palm", "wrist", "thumb", "index", "nail", "g1"))]; hc = ", ".join(dict.fromkeys(f"{hexa(s.color)} ({'nail' if s.id.startswith('nail') else 'light on a nail' if s.id.startswith('g1') else 'skin' if s.kind == 'fill' else 'skin in shade'})" for s in sk))
    colours = [*t.get("colours", []), *(T[B.held].get("colours", []) if any(p.startswith(str(B.held)) for p in parts) else [])]
    ask = f"""The paper is {B.W} x {B.H} pixels; the pose lies in the frame {B._f(f)}. Her outlines are about {B.outline:.0f} pixels wide, a hand's {.8 * B.outline:.0f}, the lines inside a form {B.inner:.0f} and thinner.{ref}
Who she is: {t.get('build', 'an adult')}.
The drawing's flat colours: {', '.join(f'{hexa(v)} {100 * s:.1f}%' for v, s in pal)}{'; and for this ' + ', '.join(colours) if colours else ''}. Her hanging hand: {hc}. The ink: {hexa(B.ink)}.
In pixels of the paper: shoulder {B._f(B.S)}, elbow {B._f(B.E)} (a circle of {B.r:.0f}), wrist {B._f(B.Wr)}{f', the hand holds at {B._f(B.grip)}' if B.grip is not None else ''}.
The parts of this pose, back to front: {', '.join(B.names)}.{' Drawn already: ' + ', '.join(p for p in B.names if p in B.layers and p not in parts) + '.' if any(p in B.layers and p not in parts for p in B.names) else ''}

""" + "\n".join(["Draw, in this order:" if len(parts) > 1 else "Draw:", *[f"`{p}`: {B.names[p]}\n" for p in parts]])
    if say: ask += "This is drawn already. An art director who saw it enlarged found these faults:\n" + say + "\nLook at each place, enlarged, without the guide. Put it right: redraw the shape, move it, add, take away. Keep what is good. Then look at the whole part once more and end with done."
    elif mend: ask += "Another hand has drawn this already and it did not pass. Begin with `done` on each: it says what is wrong and shows it. Put that right and keep what is good."
    else: ask += "Begin with looks: the whole pose, " + ("her hanging arm (`own`), her sleeve in the finished drawing" if any(p.startswith(B.pose + "_") for p in parts) else f"her hanging hand (`arm_{B.side}`), the place of the hand up close" if any(p.startswith(B.hand_ + "_") for p in parts) else "the guide's body in the hand") + ". Draw, then look at your part enlarged without the guide and mend what an artist would not leave: two or three rounds. A good drawing that needs one more round gets it. End each part with done."
    return base + (ROOT / "prompts/easel_arms.txt").read_text(), ask, ["look", "draw", "done"]


# -- a fresh pair of eyes ------------------------------------------------------------------------------------------------
REVIEW = """You are an art director with a hard eye for drawing, above all for hands. Before you is a character for an animation studio, in flat colours with ink lines, in a pose that is new. You see it for the first time. Judge only the arm that is raised (or both), its sleeve, the hand and what it holds; the rest is approved: look at it to know the artist's hand, line and finish. A window is a square [x, y, size] shown as 1000 x 1000.

Look at the whole pose, then at the hand enlarged so that it fills the window, at the fingers one by one, at the elbow and at the cuff. Ask of the hand: could a real hand do this? Is each finger as long and as thick as it should be beside the others, does it bend at its joints, does it come out of the hand where a finger does, does the thumb lie right, is each nail on its finger and foreshortened with it? Is it a good hand of an anime drawing or a glove? Ask of the sleeve: does the cloth bend where the arm bends, does the pattern follow, are the shadows on the right side? Ask of the thing: is it held or does it float?

Write down each fault that a viewer would notice with the tool `fault`: the part it belongs to, a window that holds it, and in one or two sentences what is wrong and how it should be instead, with places in units of that window. weight 3: ruins the picture (broken anatomy, a gap, a shape nobody can read), 2: a viewer sees it at once, 1: only a draughtsman sees it. The worst first, no more than eight, no praise, nothing about taste, the pose or the design. If it is good, write few. Then call `end`."""


# -- a gate that was never seen to fail proves nothing ---------------------------------------------------------------------
def sabotage(B, part):
    """break a finished part in the ways a drawer does, and see that the gate that is meant for it notices"""
    keep = B.layers[part]; sl = part.startswith(B.pose + "_"); hd = part.startswith(B.hand_ + "_"); th = part == B.held; fore = part.endswith("_fore"); pal = part.endswith("_palm"); n = c = 0; v = _unit(B.Wr - B.E) if fore else _unit(B.E - B.S); at = B.E; big = lambda L: max((s for s in L.shapes if s.kind == "fill"), key=lambda s: float(np.prod(np.ptp(s.P, 0)))); each = lambda L, fn: [setattr(s, "P", fn(s.P)) for s in L.shapes if len(s.P)]; digits = [d for d in ("index", "middle", "ring", "thumb") if any(s.id.startswith(d) for s in keep.shapes if s.kind == "fill") and d in B.of.get(part, [])]; d0 = digits[0] if digits else None; is_ = lambda s, d: s.id.startswith(d) or bool(s.on and s.on[0].startswith(d))
    def along(P, a, k, u): return P + np.outer((k - 1) * ((P - a) @ u), u)
    def stops(L): each(L, lambda P: P + np.outer(np.clip(((.25 * B.r) if fore else 0) - ((P - at) @ v if fore else -(P - at) @ v), 0, None) if fore else -np.clip((P - at) @ v + .25 * B.r, 0, None), v))      # it ends before the joint
    def thin(L): u = np.array([-v[1], v[0]]); each(L, lambda P: along(P, at, .6, u))
    def plain(L): L.shapes = [s for s in L.shapes if s.kind != "ink"]
    def stiff(L): q = B.E + .75 * B.r * _unit(_unit(B.S - B.E) + _unit(B.Wr - B.E)); L.shapes = [s for s in L.shapes if not (s.kind in ("ink", "shade") and np.hypot(*(s.curve(6.0)[0] - q).T).min() < .55 * B.r)]      # no fold at the elbow
    def short(L): each(L, lambda P: along(P, B.E, .8, v))
    def gone(L): L.shapes = [s for s in L.shapes if not is_(s, d0)]
    def stump(L): u = _unit(B.joints[d0][-1] - B.joints[d0][0]); [setattr(s, "P", along(s.P, B.joints[d0][0], .55, u)) for s in L.shapes if len(s.P) and is_(s, d0)]
    def sausage(L):
        for s in L.shapes:
            if len(s.P) and s.id.startswith(d0) and s.closed: Q = s.curve(6.0)[0]; u = np.linalg.svd(Q - Q.mean(0), full_matrices=False)[2][0]; s.P = along(s.P, s.P.mean(0), 1.9, np.array([-u[1], u[0]]))
    def twice(L): a, b = (next(s for s in L.shapes if s.id.startswith(d) and s.kind == "fill") for d in digits[:2]); a.P, a.corner = b.P + 6, b.corner.copy()
    def giant(L): each(L, lambda P: B.Wr + 1.35 * (P - B.Wr))
    def nailless(L): L.shapes = [s for s in L.shapes if "nail" not in s.id]
    def bare_wrist(L): each(L, lambda P: P + np.outer(np.clip(.02 * B.man.hand - (P - B.Wr) @ B.dir_, 0, None), B.dir_))
    def flat(L): L.shapes = [s for s in L.shapes if s.kind in ("fill", "edge") or "nail" in s.id]
    def slim(L): u = np.array([-B.axis[1], B.axis[0]]); each(L, lambda P: along(P, B.grip, .7, u))
    def low(L): each(L, lambda P: along(P, B.grip + B.axis * .5 * B.size[1], .55, B.axis))
    def cut(L): b = big(L); y = [B.grip + B.axis * s for s in (.2 * B.size[1], -.2 * B.size[1])]; L.shapes = [s for s in L.shapes if s.closed or s.kind == "edge"]; [setattr(s, "P", np.where((((s.P - B.grip) @ B.axis) < 0)[:, None], s.P + np.outer(np.clip(((s.P - B.grip) @ B.axis) + .7 * B.size[1], 0, None) * 0 + np.where(((s.P - B.grip) @ B.axis) < .2 * B.size[1], .2 * B.size[1] - (s.P - B.grip) @ B.axis, 0), B.axis), s.P)) for s in L.shapes if len(s.P)]      # only what looks out above the hand
    def heavy(L): [setattr(s, "width", [q * 2.0 for q in s.width]) or (s.on and L[s.on[0]] is not None and setattr(L[s.on[0]], "rimw", None)) for s in L.shapes if s.kind in ("edge", "ink")]
    def gaudy(L): big(L).color = (30, 200, 60)
    def lineless(L): L.shapes = [s for s in L.shapes if s.kind != "edge" and not (s.kind == "ink" and max(s.width) > .5 * B.outline)]
    S0, _, _ = B.gate(part); nail = bool(getattr(B, "nails", [])) and hd; print(f"{part} as it is: {'passes' if B.passes(part, S0) else 'FAILS'}  " + " ".join(f"{k} {v}" for k, v in S0.items())); norm = lambda w: re.sub(r"[-\d.]+", "", w); base = [norm(w) for _, w in B.gate(part)[2]]
    for f, gate, able in ((stops, "sleeve", sl), (thin, "sleeve", sl), (plain, "sleeve", sl and "pattern" in S0), (stiff, "sleeve", sl and "folds" in S0), (short, "sleeve", fore), (gone, "hand", hd and d0), (stump, "hand", hd and d0), (sausage, "hand", hd and d0), (twice, "hand", len(digits) > 1), (giant, "hand", hd), (nailless, "hand", hd and nail), (bare_wrist, "hand", pal), (flat, "hand", hd), (slim, "thing", th), (low, "thing", th), (cut, "thing", th), (heavy, "ink", True), (gaudy, "palette", True), (lineless, "the outline has no ink", True)):
        if not able: continue
        B.layers[part] = copy.deepcopy(keep); f(B.layers[part]); got = [w for _, w in B.gate(part)[2] if w.startswith(gate) and norm(w) not in base]; ok = bool(got); n += ok; c += 1; print(f"  {f.__name__:11} {'caught' if ok else 'MISSED'} by {gate:8.8} {got[0][:120] if got else ''}")
    B.layers[part] = keep; print(f"{n} of {c} caught"); return n == c


# -- all of it ------------------------------------------------------------------------------------------------------------
def scenes(cast):
    A, H, T = asked(cast); from . import easel_trace; tr = easel_trace.poses(cast); lh = {t.get("hand_l") for t in A.values()} | set(easel_trace.turning(cast.t)); o = [p for p, t in A.items() if t.get("hand") in H and p not in tr]; H = {h: t for h, t in H.items() if h not in lh and not any(A[p].get("hand") == h for p in tr if p in A)}; return o + [f"{home(cast, h)}:{h}" for h in H if home(cast, h) and A[home(cast, h)].get("hand") != h]


def main(a):
    c = Cast(a.run); d = f"{a.dir}/arms"; D = c.run / d; D.mkdir(parents=True, exist_ok=True); t0 = time.time(); total = []; A, H, T = asked(c); by_ = a.only and a.only.split(","); clock = lambda: f"{(time.time() - t0) / 60:5.1f} min"
    if not A: sys.exit(f"kirie: runs/{c.name}/cast.toml has no [arms]: say there which poses, hands and things she has (docs/CAST.md)")
    if not c.sheets(): sys.exit("kirie: arms in other poses need the whole figure first (`kirie draw NAME --whole`, or `kirie whole NAME`)")
    from . import easel_trace
    from .easel_run import claude
    if (tr := easel_trace.poses(c)):                                                       # poses with a design picture are traced
        S = scenes(c); mine = {q for s in tr for q in easel_trace.Traced(str(c.run), s, dir=d).names} | set(tr)
        if by_ is None or a.export or mine & set(by_) or a.ask and a.ask[0] in mine: easel_trace.run(a, c, tr)
        if not S or a.ask and a.ask[0] in mine or by_ is not None and set(by_) <= mine: return
    if (c.run / "draw/whole/arm_r.txt").exists() and not (c.run / "body/cels/arm_r.png").exists(): Tall(str(c.run)).export()
    S = scenes(c); jobs = []; done_ = set()                                                # (scene, its parts, wave): an arm and a thing need nobody; a hand needs its cuff and its thing
    for s in S:
        B = Raised(str(c.run), s, dir=d); first = s == B.pose
        for w, ps in ((0, [f"{B.pose}_fore", f"{B.pose}_upper"] if first else []), (0, [B.held] if B.held else []), (1, [f"{B.held}_swing"] if f"{B.held}_swing" in B.names else []), (1, [p for p in (f"{B.hand_}_fingers", f"{B.hand_}_palm") if p in B.names])):
            ps = [p for p in ps if p not in done_ and (by_ is None or {p, p.rsplit("_", 1)[0]} & set(by_))]; done_ |= set(ps); ps and jobs.append((s, ps, w))
    say_ = lambda p, s: f"{clock()}  {p:14} " + "  ".join(f"{k} {v}" for k, v in s.items() if k not in ("found", "false", "colour", "blob"))
    def session(scene, parts, by, mend=False, say="", tag=""):
        z = f"{d}/_{parts[0]}{tag}"; (c.run / z).mkdir(parents=True, exist_ok=True); q = [sys.executable, "-m", "kirie.easel_run", str(c.run), ",".join(parts), "--arms", scene, "--by", by, "--dir", z, "--seed", d, "--minutes", str(a.minutes), *(["--mend"] if mend or say else []), *(["--say", say] if say else [])]; r = subprocess.run(q, capture_output=True, text=True, cwd=ROOT)
        if r.returncode: print(f"  {parts}: {r.stderr[-600:]}", flush=True); return None
        R = json.loads(r.stdout.strip().splitlines()[-1]); total.append(dict(R, what=f"{parts[0]}{tag}")); return R, c.run / z
    def keep(scene, parts, z, force=False):
        """the new drawing takes the old one's place, unless more is wrong with it"""
        bad = []
        for p in parts:
            f, n = D / f"{p}.txt", z / f"{p}.txt"
            if not n.exists() or not n.read_text().strip(): bad.append(p); continue
            old = f.read_text() if f.exists() else ""; s0 = Raised(str(c.run), scene, dir=d).gate(p)[0] if old and not force else None; f.write_text(n.read_text()); B = Raised(str(c.run), scene, dir=d); s = B.gate(p)[0]
            if s0 and s.get("new", 0) > s0.get("new", 0) + 1: f.write_text(old); print(f"            {p}: no better, the old one stays: {s}", flush=True); continue
            if old: (D / f"{p}.before.old").write_text(old)
            ok = B.passes(p, s); print(say_(p, s) + ("" if ok else "   does not pass"), flush=True); ok or bad.append(p)
        return bad
    def go(jobs, by, **k):
        with ThreadPoolExecutor(3) as ex: res = list(ex.map(lambda j: session(j[0], j[1], by, **{**k, **(j[3] if len(j) > 3 else {})}), jobs))
        return [(j[0], keep(j[0], j[1], r[1]) if r else j[1]) for j, r in zip(jobs, res)]
    def end():
        T_ = dict(minutes=round((time.time() - t0) / 60, 1), dollars=round(sum(r["dollars"] or 0 for r in total), 2), sessions=len(total)); f = D / "total.json"; L = json.loads(f.read_text()) if f.exists() else []; f.write_text(json.dumps([*L, dict(T_, sessions_=total)], indent=1)); print(json.dumps(T_), flush=True)
        if not a.no_export:
            got = set()
            for s in S: B = Raised(str(c.run), s, dir=d); q = [p for p in B.names if p not in got]; got |= set(q); m = B.export(q); m and print(f"  {s}: {', '.join(m)}", flush=True)
    whose = lambda p: next(s for s, B in ((s, parts_of(c, s.partition(":")[0], s.partition(":")[2] or A[s]["hand"])) for s in S) if p in B)
    if a.ask: p = a.ask[0]; r = session(whose(p), [p], a.by2, say=f"- {a.ask[1]}", tag="_3"); r and keep(whose(p), [p], r[1], True); end(); return
    if a.export: end(); return
    if not a.finish:
        for w in (0, 1):
            J = [j for j in jobs if j[2] == w]
            for s, ps, _ in J: [(D / f"{p}.txt").rename(D / f"{p}.before.old") for p in ps if (D / f"{p}.txt").exists()]      # drawn anew
            bad = [(s, b) for s, b in go(J, a.by) if b]
            if bad and a.by2: go([(s, b, w) for s, b in bad], a.by2, mend=True, tag="_2")
    if by_ is None or a.finish:
        for n in range(a.reviews):
            todo = [s for s in S if by_ is None or set(by_) & {s, *s.split(":"), Raised(str(c.run), s, dir=d).hand_}]
            with ThreadPoolExecutor(3) as ex: res = list(ex.map(lambda s: review(str(c.run), s, d, a.by2), todo))
            say = {}
            for s, (F, cost) in zip(todo, res):
                total.append(dict(dollars=cost, what=f"review {n + 1} {s}")); (D / f"faults_{n + 1}_{s.replace(':', '_')}.json").write_text(json.dumps(F, indent=1)); print(f"{clock()}  review {n + 1} of {s}: {len(F)} faults, ${cost:.2f}", flush=True); [print(f"      {f['weight']} {f['part']}: {f['words']}", flush=True) for f in F]
                for f in F:
                    if (f.get("weight") or 1) >= 2: say.setdefault(f["part"], []).append((s, f"- frame {Board._f(f['frame'])}: {f['words']}"))
            if not say: break
            go([(q[0][0], [p], 0, dict(say="\n".join(w for _, w in q[:8]))) for p, q in say.items()], a.by2, tag=f"_r{n + 1}")
    end()


def review(run, scene, dir, by):
    B = Raised(run, scene, dir=dir); D = B.dir / f"_review_{scene.replace(':', '_')}"; D.mkdir(exist_ok=True); f = B.frame_all(); return tall.ask_review(D, REVIEW, f"The pose lies in the window {Board._f(f)}. The parts you judge, back to front: " + "; ".join(f"{p}: {w}" for p, w in B.names.items() if p in B.layers), [str(B.cast.run), "--dir", dir, "--arms", scene], by)


if __name__ == "__main__":
    from .easel_all import main as all_
    all_([*sys.argv[1:], "--arms"])
