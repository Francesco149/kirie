"""The rig of arms that are drawn whole, without a round joint ("free": true in the json of POSE/upper.png; docs/CAST.md "Arms in other poses").

Upper arm and forearm are cut from one drawing along a line that no joint could be made of. So nothing here turns about a pin: both bend by ONE field about the elbow. How much of the elbow's turn a place takes part in (`share`) depends on where it lies and hardly on which of the two it belongs to; near the elbow it does not at all, so what met at rest
meets in every pose; towards shoulder and wrist each comes to its own bone.

An elbow has many causes (the switch, the hand that is led, the angles by hand, the swing), and keyforms would have to be made for all of them together. Instead every mesh is there three times: on the upper arm's chain, on the forearm's, and on one between them that turns by half; two of them are never seen, and GLUE draws the third towards them, point by point, by its share.
That is skinning, done by the model itself at whatever angle its chains have; the one half way keeps the elbow from getting thin. The Cubism Core does the same (rig/core-check.mjs).

A switch: the copy of the hanging arm is one picture with its hand, bent by the same field. How far shoulder and elbow have come when the drawn arm takes over is looked for (`match`): where outline and hand of the two lie best upon each other. Before and after it the angles run through one smooth curve: the arm does not slow down there."""
import numpy as np
import cv2
from scipy.interpolate import CubicHermiteSpline, PchipInterpolator
from scipy import ndimage as nd
from . import arms
from .arms import ON, WAKE, Pic, ang, fold, lead, pull, rot, sides, wrap, _unit
from .pose import ss

DROP = 1.1                                                                              # how far below its place, in half face widths, two hands meet before they come up with a thing: low before her belly, the elbows out
SHOW = .17                                                                              # over how much of its way what she holds comes to be there, where it fades in
TURN = 45.0, 30.0                                                                       # where the drawing changes one hand has to lie on the other: so far the hanging hand turns in its wrist for that, and so far the drawn one comes to meet it
NEAR = .10                                                                              # what two hands lift to her mouth comes towards us: by so much larger at the end of its reach
TURNS = .15                                                                             # over how much of the switch a hand that turns over is seen from its edge, from where the pose's own arm comes. Two or three frames
SWAY = .3                                                                               # so far of the way to the drawing between a hand sinks that turns over from one pose to another
SIZE = .82, 1.22                                                                        # and so much may the one be larger than the other for both to come to the middle
SOFT = .95                                                                              # how far the bend reaches on either side of the elbow, in half widths of the sleeve. Less: a kink; more: a hose
SWING = (0, WAKE - .001, WAKE, .14, .26, .38, .499, .5, .501, .62, .74, .86, 1)           # keys of a switch: turns of up to 170 degrees, not on one straight line
GIVE = 0.0, .86                                                                         # the hanging forearm is seen shorter on its way: all of it up to the cuff, or the knit in its middle is crushed
CELL = 92                                                                               # master pixels between two points of a mesh that bends


def share(V, S, E, W, r, part=None, soft=None):
    """how much of the elbow's turn each place takes part in, 0 .. 1. part: "upper" or "fore", or None for an arm that is one picture. An arm drawn sharply bent has no line across it that parts upper from lower: there the whole elbow goes along by the same share"""
    V = np.asarray(V, float); u, f = _unit(S - E), _unit(W - E); n = f - u; s = np.hypot(*n) / 2; n = n / (2 * s); z = (soft or SOFT) * r; w = s * ss(-z, z, (V - E) @ n) + (1 - s) * .7
    if part != "upper": t = (V - E) @ f / np.hypot(*(W - E)); w = 1 - (1 - w) * (1 - ss(.05, .55, t)) if part else w
    if part == "upper": w = w * np.clip(np.hypot(*(V - S).T) / (1.45 * r), 0, 1)      # (by the distance from the shoulder, not along the bone: a sleeve that is pushed together bulges out beside it, and that bulge goes with the elbow)
    return w


def bent(V, E, w, a):
    """what the glue makes of a turn of a degrees: half of it at half the share"""
    A, M, F = V, E + rot(V - E, a / 2), E + rot(V - E, a); w = np.asarray(w)[:, None]; return np.where(w < .5, A + (M - A) * 2 * w, M + (F - M) * (2 * w - 1))


def width(p, E, W):
    """half the sleeve's width at the elbow: of the forearm's drawing, a third of the way up"""
    return float(np.clip(sides(p, E, W)[8:20].mean(), 60, 600))


def cover(P, T, box, q):
    m = np.zeros((int((box[3] - box[1]) / q), int((box[2] - box[0]) / q)), np.uint8)
    for t in ((P[T] - box[:2]) / q * 16).round().astype(np.int32): cv2.fillConvexPoly(m, t, 1, cv2.LINE_8, 4)
    return m > 0


def onto(A, B, X, R, cap=.8):
    """one outline laid on another, softly: neighbours go together -> how far each place of X goes with it. A, B: masks as lists of points along their edges"""
    from scipy.spatial import cKDTree
    A, B = A[:: max(1, len(A) // 400)], B[:: max(1, len(B) // 400)]; a = A.astype(float).copy(); tb = cKDTree(B)
    soft = lambda P, Q, D, s: (lambda K: K @ D / K.sum(1, keepdims=True))(np.exp(-(lambda d: (d - d.min(1, keepdims=True)) / (2 * s * s))(((P[:, None] - Q[None]) ** 2).sum(-1))))
    for s in np.linspace(.55, .10, 16) * R:
        t = B[tb.query(a)[1]] - a; n = np.ones(len(a)); i = cKDTree(a).query(B)[1]; np.add.at(t, i, B - a[i]); np.add.at(n, i, 1); a += .7 * soft(a, a, t / n[:, None], s)
    d = soft(X, A, a - A, .21 * R); return d * np.minimum(1, cap * R / np.maximum(np.hypot(*d.T), 1))[:, None]


def rim(m, B, q):
    e = m & ~nd.binary_erosion(m); return np.stack(np.nonzero(e)[::-1], 1) * q + B[:2] + q / 2


class Free(arms.Rig):
    drop, most = DROP, .8                                                               # (most: how far a hanging sleeve may give for the outline of the one that follows, in half face widths)
    def curve(self, h):
        """from hanging (0) to posed (1), through h where the drawing changes, with no jolt there"""
        m = min(1.7, 5.6 * min(h, 1 - h)); g = CubicHermiteSpline([0, .5, 1], [0, h, 1], [min(.8, 6 * h - 2 * m) if 6 * h > 2 * m else 0.0, m, 0.0]) if .2 < h < .9 else PchipInterpolator([0, .5, 1], [0, h, 1]); return lambda x: float(g(np.clip((x - WAKE) / (.5 - WAKE) / 2 if x < .5 else x, 0, 1)))

    # -- meshes on three chains ------------------------------------------------------------------------------------
    def skin(self, id, a, box, nodes, w, tex, own, moves=(None, None, None), hand=None, tris=None, step=CELL, put=None):
        """a mesh on the chains nodes = (upper, half, fore), glued by its shares. own: which of them it is seen on (0 or 2). moves: (axes, fn) for each. hand: (node, share) a fourth chain, the wrist's"""
        from .model import grid
        from .rig import scaled
        m = self.m; memo = self.__dict__.setdefault("tex", {})
        if tex not in memo: b, bx = scaled(a, box, self.scale); memo[tex] = (b, bx, m.texture(tex, b))
        b, bx, off = memo[tex]; V, Q, T = grid(b, step / bx[2], bx); V = put(V) if put else V; Q = Q - np.array(off)
        if tris is not None: k = tris(V[T].mean(1)); u, inv = np.unique(T[k], return_inverse=True); V, Q, T = V[u], Q[u], inv.reshape(-1, 3)
        w = w(V); order = (0, 1, 2) if own == 0 else (2, 1, 0); x = w if own == 0 else 1 - w; far = [np.clip(2 * x, 0, 1), np.clip(2 * x - 1, 0, 1)]
        L = [(f"{id}_{c}", nodes[i], moves[i], f) for i, c, f in zip(order[1:], "MO", far)] + ([(f"{id}_H", hand[0], None, hand[1](V))] if hand else []); G = []
        for o, node, mv, f in L:                                                           # (a twin has only the points that anything is drawn towards; what it is a mesh of does not matter)
            k = np.flatnonzero(f > 1e-3)
            if len(k) < 3: continue
            m.mesh(o, node, tex, V[k], Q[k], np.array([[i, i + 1, i + 2] for i in range(0, len(k) - 2, 3)] or [[0, 1, 2]]), mv[0] if mv else {}, (lambda p, g=mv[1], U=V[k]: (g(p, U), 0.0)) if mv else lambda p, U=V[k]: (U, 0.0)); G.append((o, k, f))
        mv = moves[own]; m.mesh(id, nodes[own], tex, V, Q, T, mv[0] if mv else {}, (lambda p: mv[1](p, V)) if mv else lambda p: V)
        for o, k, f in G: m.cmd("glue.create", exportId=f"Glue_{o}", meshA=f"@mesh:{id}", meshB=f"@mesh:{o}", pairs=[[int(i), round(float(f[i]), 5), n, 0] for n, i in enumerate(k)])
        self.twins = {**getattr(self, "twins", {}), id: [o for o, *_ in G]}; self.rest = {**getattr(self, "rest", {}), id: (V, T)}; return id

    def joint(self, n, u, E, causes, shifts=()):
        """the chains at an elbow. u: the upper arm's; causes: (name, axes, degrees); shifts: (name, axes, where the elbow goes when the upper arm is seen longer or shorter) -> (upper for what lies beyond the elbow, half, fore)"""
        j = u
        for k, ax, at in shifts: j = self._turn(f"{n}_at_{k}", j, E, ax, lambda q, at=at: dict(angle=0.0, at=at(q)))
        base = half = fore = j
        for k, ax, fn in causes: half = self._turn(f"{n}_half_{k}", half, E, ax, lambda q, fn=fn: fn(q) / 2); fore = self._turn(f"{n}_{k}", fore, E, ax, fn)
        return base, half, fore

    # -- where the drawing changes ---------------------------------------------------------------------------------
    def far(self, p):
        """how long upper arm and forearm of a pose are seen where the drawing changes, as shares of what is drawn. For both hands: the middle between the drawn and the hanging arm, or a forearm that points at us in the drawing would crush the other one's braid"""
        if not p.both: return 1.0, 1.0
        A = self.arm[p.side][0]; return tuple(float(np.clip((np.hypot(*u) / np.hypot(*v)) ** .5, .6, 1.6)) for u, v in ((A.E - A.S, p.E - p.S), (A.Wr - A.E, p.W - p.E)))

    def sleeves(self, p, A, a, box, d1, d2):
        """the hanging arm and the drawn one as coarse meshes, and what they look like at any angle -> (how the hand has to turn, look(h1, h2) -> points and triangles of the hanging arm, of its hand, of upper arm, forearm and hand of the drawn one, there where its shoulder and its elbow lack d - h)"""
        from .model import grid
        h = self.hands[p.turn or p.hand]; q = 14.0; R = self.R
        def low(pic, a=None): a = pic.a if a is None else a; return grid(np.where(a[..., 3:] > 128, a, 0), 60 / pic.box[2], pic.box, 0)
        V, _, T = low(Pic(a, box, {})); w = share(V, A.S, A.E, A.Wr, self.r0[p.side]); f1 = _unit(A.Wr - A.E); past = (V[T].mean(1) - A.Wr) @ f1 > 0; hb = V[(V - A.Wr) @ f1 > .05 * R].mean(0); hang_hand = wrap(ang(hb - A.Wr) - ang(f1))
        l1, l2 = self.far(p); g1, g2 = l1 * np.hypot(*(p.E - p.S)) / np.hypot(*(A.E - A.S)), l2 * np.hypot(*(p.W - p.E)) / np.hypot(*(A.Wr - A.E)); U, _, TU = low(p.upper); F, _, TF = low(p.fore); wu, wf = share(U, p.S, p.E, p.W, self.r1(p), "upper"), share(F, p.S, p.E, p.W, self.r1(p), "fore")
        K, _, TK = low(h.palm); flip = -1.0 if h.side != p.side else 1.0; b = wrap(ang(p.W - p.E) - ang(h.dir * [flip, 1])); K = p.W + rot((K - h.W) * [flip, 1], b)
        if h.fingers: K2, _, T2 = low(h.fingers); TK = np.r_[TK, T2 + len(K)]; K = np.r_[K, p.W + rot((K2 - h.W) * [flip, 1], b)]
        hand = wrap(ang(K.mean(0) - p.W) - ang(p.W - p.E)); size = lambda P, T: float(np.sqrt(cover(P, T, (*(P.min(0) - q), *(P.max(0) + 2 * q)), q).sum())) * q; z = float(np.clip(size(K, TK) / size(V, T[past]), *SIZE)) ** .5; fw = ss(-.08 * R, .12 * R, (V - A.Wr) @ f1)[:, None]; V0 = V; up = self.things[h.holds].upright if h.holds else 0.0
        def wrist(h1, h2):
            """-> how far the hanging hand has turned in its wrist by then, how far the drawn one still has to, how much larger or smaller each is than it is drawn, and where the drawn one points, seen from its forearm"""
            back = h1 + h2 - d1 - d2; level = -(back if p.both else up * float(np.clip(back, -self.level, self.level))); own = float(np.clip(.6 * back, -50, 50)) if p.both else 0.0; d = wrap(hand + level + own - hang_hand); hw = float(np.clip(d, -TURN[0], TURN[0])); c = own + float(np.clip(hw - d, -TURN[1], TURN[1])); return hw, c, z, 1 / z, wrap(hand + level + c)      # (hands round one thing do not turn with their forearms: they go along a little)
        self.dirs = {**getattr(self, "dirs", {}), p.key: (hand, size(K, TK))}
        E1, W1 = p.S + l1 * (p.E - p.S), p.S + l1 * (p.E - p.S) + l2 * (p.W - p.E); U = pull(U, p.S, p.E, l1); F = pull(F, p.E, p.W, l2) + E1 - p.E; K = K + W1 - p.W
        put = lambda V: pull(pull(V, A.S, A.E, g1), A.E + (g1 - 1) * (A.E - A.S), A.Wr + (g1 - 1) * (A.E - A.S), g2, *GIVE); Ea = A.S + g1 * (A.E - A.S)
        def look(h1, h2): e = h2 - d2; b = e + h1 - d1; hw, c, z1, z2, _ = wrist(h1, h2); H = put(V + fw * (A.Wr + z1 * rot(V - A.Wr, hw) - V)); Q_ = W1 + z2 * rot(K - W1, c - (b if p.both else up * float(np.clip(b, -self.level, self.level)))); s = lambda Q, w_: p.S + rot((bent(Q, E1, w_, e) if w_ is not None else E1 + rot(Q - E1, e)) - p.S, h1 - d1); return A.S + rot(bent(H, Ea, w, h2) - A.S, h1), s(U, wu), s(F, wf), s(Q_, None)
        return wrist, look, (T, past, TU, TF, TK), V0, q

    def match(self, p, X, d1, d2):
        """-> (how far the shoulder has come, how far the elbow) where the hanging arm and the drawn one are most alike"""
        hw, look, (T, past, TU, TF, TK), _, q = X; best = None; iou = lambda a, b: (a & b).sum() / max((a | b).sum(), 1)
        for x in np.arange(.45, .91, .05):
            for y in np.arange(.45, .91, .05):
                P, u, f, k = look(x * d1, y * d2); z = np.r_[P, u, f, k]; B = (*(z.min(0) - q), *(z.max(0) + 2 * q)); m = cover(P, T, B, q); mh = cover(P, T[past], B, q); kk = cover(k, TK, B, q); o = cover(f, TF, B, q); n = o | cover(u, TU, B, q) | kk; c = iou(m, n) + .5 * iou(mh, kk & ~o)
                c -= .2 * abs(x - y) + .5 * max(0, max(x, y) - .85) + .004 * max(0, abs(d2) * (1 - y) - 40) + .004 * max(0, abs(d2) * y - 125)      # (they come up together; what is left to the drawn arm must be a movement still, but no more than its drawing can bear; and the hanging arm has its limit too)
                if best is None or c > best[0]: best = c, float(x), float(y), iou(m, n)
        self.info_match = {**getattr(self, "info_match", {}), p.key: [round(v, 2) for v in best]}; return best[1], best[2]

    def morph(self, X, h1, h2):
        """what of the hanging arm's sleeve has to go where, for its outline to be the drawn one's when that takes over -> fn(rest points) -> shifts on the picture"""
        hw, look, (T, past, TU, TF, TK), V0, q = X; P, u, f, k = look(h1, h2); z = np.r_[P, u, f]; B = (*(z.min(0) - 3 * q), *(z.max(0) + 3 * q)); D = onto(rim(cover(P, T[~past], B, q), B, q), rim(cover(u, TU, B, q) | cover(f, TF, B, q), B, q), P, self.R, self.most)
        from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
        a, b = LinearNDInterpolator(V0, D), NearestNDInterpolator(V0, D); return lambda V: (lambda x: np.where(np.isnan(x), b(V), x))(a(V))

    def r1(self, p): return width(p.fore, p.E, p.W)
    def _up(self, p, w): a, b = (v ** w for v in self.far(p)); E = p.S + a * (p.E - p.S); return *fold(p.S, E, E + b * (p.W - p.E), p.W + [0, DROP * self.R * w]), a, b          # both arms on their way up with one thing -> the shoulder's degrees, the elbow's, how long either half is seen
    def end(self, p): return .5                                                             # how far on the switch the hanging arm goes
    def swing(self, p): return tuple(v for v in SWING if v <= .5) + (.501, 1)
    def onto_(self, p): return self.far(p), p                                               # whose length it takes on by then

    def hang(self, s, A, parent, shoulder, elbow, a, box):
        P = self.of(s)
        if s in self.down:                                                                 # another hand on the arm that hangs
            L = self.down[s].hands[1:]; ax = {f"ParamHand{s.upper()}_{h}": (0, WAKE, WAKE + .001, 1) for h in L}; [self.new(k, 0, 1, keys=ON) for k in ax]; parent = self._turn(f"Hangs{s.upper()}_hands", parent, A.S, ax, lambda q: dict(angle=0.0, opacity=float(all(q[k] <= WAKE for k in ax)))); self.arm = {**getattr(self, "arm", {}), s: (A, None, None, a, None, box, shoulder, elbow)}
        if not P: return parent
        for p in P:
            if (d := A.S - p.S) @ d > 9: S0, u = p.S, (p.E - p.S) / ((p.E - p.S) @ (p.E - p.S)); p.lay = lambda V, S0=S0, u=u, d=d: V + np.outer(1 - np.clip((V - S0) @ u, 0, 1), d); p.S = np.array(A.S, float)
        self.arm = {**getattr(self, "arm", {}), s: (A, None, None, a, None, box, shoulder, elbow)}; self.r0 = {**getattr(self, "r0", {}), s: float(np.clip(sides(Pic(a, box, {}), A.S, A.E)[-12:].mean(), 60, 600))}
        for x in "XY": self.new(f"ParamArm{s.upper()}{x}", -1, 1, keys=(-1, -.5, 0, .5, 1))
        for p in P: self.new(self.param(p), 0, 1, keys=SWING); parent = self._turn(f"Hangs{s.upper()}_{p.name}", parent, A.S, {self.param(p): (0, WAKE, WAKE + .001, 1)}, lambda q, k=self.param(p): dict(angle=0.0, opacity=float(q[k] <= WAKE)))
        for h in dict.fromkeys(h for p in P for h in p.hands[1:]): self.new(f"ParamHand{s.upper()}_{h}", 0, 1, keys=ON)
        a1, a2 = ang(A.E - A.S), ang(A.Wr - A.E); self.go = getattr(self, "go", {}); inward = -1 if s == "r" else 1
        for p in P:
            d1, d2 = wrap(ang(p.E - p.S) - a1), wrap(ang(p.W - p.E) - a2)
            if p.way and d2 * inward * (1 if p.way == "in" else -1) < 0: d2 -= 360 * np.sign(d2)
            e2 = d2 - d1                                                                   # the elbow's own turn: d2 is the forearm's on the picture
            X = self.sleeves(p, A, a, box, d1, e2)
            if p.both: u = self._up(p, 1.0); h1, h2 = d1 + u[0], e2 + u[1]; self.info_match = {**getattr(self, "info_match", {}), p.key: []}
            else: x, y = self.match(p, X, d1, e2); h1, h2 = x * d1, y * e2
            wrist = X[0](h1, h2); d1, e2 = (d if abs(d) > .5 else .5 for d in (d1, e2)); half = lambda q: float(np.clip((q - WAKE) / (.5 - WAKE), 0, 1)); f = (self.curve(h1 / d1), self.curve(h2 / e2)) if not p.both else (lambda q, h=h1 / d1: h * np.sin(np.pi / 2 * half(q)), lambda q, h=h2 / e2: h * half(q) ** 1.4)      # (to a thing for both hands: the elbows go out first, then the forearms swing in)
            self.go[p.key] = dict(d=(d1, e2), hub=(h1, h2), f=f, wrist=wrist, morph=self.morph(X, h1, h2))
        return parent

    def _down(self, s):
        """the arm as it hangs, its hand apart: it lies where the hanging arm lies, and shows as soon as another hand is asked for and no pose is on"""
        p = self.down[s]; A, *_, shoulder, elbow = self.arm[s]; C = s.upper(); n = f"{C}_down"; S, E, W = p.S, p.E, p.W; r = self.r1(p); ax = {f"ParamHand{C}_{h}": (0, WAKE, WAKE + .001, 1) for h in p.hands[1:]}; j = self._root(f"Arm{n}", A, S); j = self._turn(f"Arm{n}_on", j, S, ax, lambda q: dict(angle=0.0, opacity=float(any(q[k] > WAKE for k in ax))))
        for o in self.of(s): j = self._turn(f"Arm{n}_{o.name}", j, S, {self.param(o): (0, WAKE, WAKE + .001, 1)}, lambda q, k=self.param(o): dict(angle=0.0, opacity=float(q[k] <= WAKE)))
        u = self._turn(f"Arm{n}_A", j, S, *shoulder); N = self.joint(f"Fore{n}", u, E, [("B", *elbow)]); j = self._turn(f"Wrist{n}", N[2], W, {f"ParamHand{C}": (-10, 0, 10)}, lambda q: 16.0 * (1 if s == "r" else -1) * q[f"ParamHand{C}"] / 10); H = {h: arms.Rig._hand(self, p, self.hands[h], j, {}, False) for h in p.hands}
        self.skin(f"Arm{n}_upper", p.upper.a, p.upper.box, N, lambda V: share(V, S, E, W, r), f"Arm{n}_upper", 0)
        if p.cuff: self.mesh(f"Cuff{n}", p.cuff.a, p.cuff.box, N[2])
        for h in H.values(): self._lay(h, "palm")
        self.skin(f"Fore{n}", p.fore.a, p.fore.box, N, lambda V: share(V, S, E, W, r), f"Fore{n}", 2)
        self.hands_down[s] = dict(side=s, own="Arm" + C, upper=f"Arm{n}_upper", fore=f"Fore{n}", E=E.tolist(), W=W.tolist(), hand=p.hand, hands={h: dict(v["ids"], param=f"ParamHand{C}_{h}") for h, v in H.items()})

    def uppers(self, s):
        P = self.of(s)
        if s in self.down: self._down(s)
        if not P: return
        A, _, _, a, _, box, shoulder, elbow = self.arm[s]; C = s.upper(); r0 = self.r0[s]; long = (np.hypot(*(A.E - A.S)), np.hypot(*(A.Wr - A.E))); S, E, W = A.S, A.E, A.Wr; f = _unit(W - E); n_ = _unit(_unit(W - E) - _unit(S - E)); hand = lambda V: ss(-.08 * self.R, .12 * self.R, (V - W) @ f)
        for i, p in enumerate(P):
            k = self.param(p); n = f"{C}_{p.name}"; G = self.go[p.key]; end = self.end(p); l_, t_ = self.onto_(p); tw = G.get("twin"); g1, g2 = (l * np.hypot(*v) / n_l for l, v, n_l in zip(l_, (t_.E - t_.S, t_.W - t_.E), long)) if not tw else (1.0, 1.0); ax = {k: self.swing(p)}; half = lambda q, k=k, end=end: float(np.clip((q[k] - WAKE) / (end - WAKE), 0, 1)); soft = 1.0 if p.via else .5 * p.both
            to = lambda q, j, G=G, k=k, end=end: G["d"][j] * G["f"][j](q[k]) if q[k] < end else G["hub"][j]
            j = self._root(f"Go{n}", A, S); j = self._turn(f"Go{n}_S", j, S, ax, lambda q, to=to, k=k, end=end: dict(angle=to(q, 0), opacity=float(WAKE <= q[k] <= end)))
            for o in P[:i]: j = self._turn(f"Go{n}_{o.name}", j, S, {self.param(o): ON}, lambda q, k=self.param(o): dict(angle=0.0, opacity=float(q[k] < .5)))
            for o in P[i + 1:]: j = self._turn(f"Go{n}_{o.name}", j, S, {self.param(o): (0, WAKE - .001, WAKE, 1)}, lambda q, k=self.param(o): dict(angle=0.0, opacity=float(q[k] < WAKE)))
            u = self._turn(f"Go{n}_A", j, S, *shoulder); N = self.joint(f"Go{n}_E", u, E, [("S", ax, lambda q, to=to: to(q, 1)), ("B", *elbow)], [("long", ax, lambda q, half=half, g1=g1: S + g1 ** half(q) * (E - S))]); w = lambda V: share(V, S, E, W, r0)
            def to_(V, i, q, half=half, G=G, soft=soft, tw=tw, k=k):
                if tw: return tw(V, q[k], i / 2)
                c = half(q) ** 2; return c * (1 - soft * ss(.62, .84, (V - E) @ f / long[1]))[:, None] * rot(G["morph"](V), -(G["hub"][0] + G["hub"][1] * i / 2)) if c > 0 else 0.0      # (on each chain the same shift on the picture; the cuffs of two hands go along by half: such hands turn far in them, and a cuff that is pulled about as well tears off its hand)
            on = (ax, lambda q, V, half=half, g1=g1, to_=to_: pull(V, S, E, g1 ** half(q)) + to_(V, 0, q)); mid = (ax, lambda q, V, to_=to_: V + to_(V, 1, q)); far = (ax, lambda q, V, to_=to_: V + to_(V, 2, q)); near = (ax, lambda q, V, to_=to_: V + to_(V, 0, q)); beyond = (ax, lambda q, V, half=half, g2=g2, to_=to_: pull(V, E, W, g2 ** half(q), *GIVE) + to_(V, 2, q)); at = self._turn(f"Wrist_go{n}_at", N[2], W, ax, (lambda q, half=half, g2=g2: dict(angle=0.0, at=E + g2 ** half(q) * (W - E))) if not tw else lambda q, f=G["wrist_at"], k=k: dict(angle=0.0, at=f(q[k])[0])); H = self._turn(f"Wrist_go{n}", at, W, ax, (lambda q, half=half, hw=G["wrist"][0], z=G["wrist"][2]: dict(angle=hw * half(q), scale=z ** half(q))) if not tw else lambda q, f=G["wrist_at"], k=k: dict(angle=f(q[k])[1])); H = self._turn(f"Wrist_go{n}_hand", H, W, {f"ParamHand{C}": (-10, 0, 10)}, lambda q: 16.0 * (1 if s == "r" else -1) * q[f"ParamHand{C}"] / 10)
            self.skin(f"Go{n}_upper", a, box, (u, N[1], N[2]), w, f"Go{C}", 0, (on, mid, far), tris=lambda c: (c - E) @ n_ <= 0, step=48 if tw else 84)
            self.late.append((p.over, 0, lambda n=n, tw=tw, u=u, N=N, w=w, near=near, mid=mid, beyond=beyond, H=H: self.skin(f"Go{n}_fore", a, box, N, w, f"Go{C}", 2, (near, mid, beyond), hand=(H, hand if not tw else tw.past), tris=lambda c: (c - E) @ n_ > 0, step=48 if tw else 84)))
            if p.via: self._between(p, P[:i], P[i + 1:], A, shoulder, elbow, long)
            self._pose(p, A, shoulder, elbow, [o for o in P[i + 1:]], [o for o in P if o is not p and not p.both and (not p.via or self.straight(p, o))], long)

    def cup(self, p, h):
        """what a hand holds, when it stands upright: from the wrist to where it is held, which way its straw points and which way its top, on the picture"""
        t = self.things[h.holds]; flip = -1.0 if h.side != p.side else 1.0; base = wrap(ang(p.W - p.E) - ang(h.dir * [flip, 1])); axis = rot(h.axis * [flip, 1], base); base -= t.upright * float(np.clip(self.lean(wrap(ang(axis) + 90)), -50, 50)); axis = rot(h.axis * [flip, 1], base); j = t.pic.j.get("straw"); turn = ang(axis) - ang(t.axis); return rot((h.grip - h.W) * [flip, 1], base), ang(np.subtract(j[1], j[0])) + turn if j else None, ang(axis)

    def lean(self, a): return 0.0 if abs(a) < 8 else a                                        # (a cup tipped by a few degrees was drawn like that on purpose)

    def same(self, p, o):
        """do two poses hold the same thing? Then it goes from the one to the other and is never gone"""
        a, b = self.hands[p.hand].holds, self.hands[o.hand].holds; name = lambda x: self.things[x].same or x; return bool(a and b and name(a) == name(b))

    def straight(self, p, o):
        """and do they go straight from the one to the other, though there is a drawing between hanging and posed? With one thing in both hands, and with empty hands where one of them has a drawing of its own for turning over"""
        return self.same(p, o) or bool(p.via and o.via and not p.both and not o.both and (p.turn or o.turn) and not any(self.hands[x.hand].holds for x in (p, o)))

    def larger(self, p, o):
        """how much larger o's hand is drawn than p's, by its length and by its area: two pictures of one hand are rarely of one size. (The thing they share is, and keeps its own)"""
        def tip(h): z = np.concatenate([np.stack(np.nonzero(q.a[..., 3] > 128)[::-1], 1) * q.box[2] + q.box[:2] for q in (h.palm, h.fingers) if q]) - h.W; return float(np.percentile(np.hypot(*z[z @ h.dir > 0].T), 99.8))
        a, b = self.hands[p.hand], self.hands[o.hand]; return float(np.clip((tip(b) / tip(a) * self.dirs[o.key][1] / self.dirs[p.key][1]) ** .5, *SIZE))

    def mid(self, p, o):
        """how far shoulder and elbow of p turn on the way to o until the drawing changes: half of what lies between them. What two hands hold does not leave its way for one of them: there p goes all of it"""
        G, H = self.go[p.key], self.go[o.key]; dip = 0.0 if o.both or self.same(p, o) or "mid" not in G else SWAY; return [h - g for h, g in zip(H["hub"], G["d"])] if o.both else [(h - g) / 2 + dip * (m - (h + g) / 2) for h, g, m in zip(H["d"], G["d"], G.get("mid", H["d"]))]      # (empty hands sink a little on the way, towards the drawing between: an arm that hardly moves shows that its drawing changes)

    def meet(self, p, o):
        """half way between two poses: how the sleeve of p has to give for its outline to be that of o -> one fn for its upper arm and one for its forearm (points as they are drawn) -> shifts, each on its own chain"""
        from .model import grid
        from scipy.interpolate import RBFInterpolator
        q = 14.0; low = lambda pic: grid(np.where(pic.a[..., 3:] > 128, pic.a, 0), 60 / pic.box[2], pic.box, 0); H = self.go[o.key]["d"]; L = []; far = [h - g for h, g in zip(self.go[o.key]["hub"], H)]
        for a, b, D in ((p, o, self.mid(p, o)), (o, p, far if o.both else self.mid(o, p))):
            g1, g2 = (l * (np.hypot(*u) / np.hypot(*v)) ** ((0 if a.both else 1) if o.both else .5) for l, u, v in zip(self.far(o), (b.E - b.S, b.W - b.E), (a.E - a.S, a.W - a.E))); E = a.S + g1 * (a.E - a.S); r = self.r1(a); at = lambda V, X, part: a.S + rot(bent(X, E, share(V, a.S, a.E, a.W, r, part), D[1]) - a.S, D[0])
            U, _, TU = low(a.upper); F, _, TF = low(a.fore); L.append((U, at(U, pull(a.lay(U) if a.lay else U, a.S, a.E, g1), "upper"), TU, F, at(F, pull(F, a.E, a.W, g2, *(GIVE if o.both and not a.both else ())) + E - a.E, "fore"), TF, D))
        (U, P, TU, F, Q, TF, D), (_, P2, TU2, _, Q2, TF2, _) = L; z = np.r_[P, Q, P2, Q2]; B = (*(z.min(0) - 3 * q), *(z.max(0) + 3 * q)); d = onto(rim(cover(P, TU, B, q) | cover(Q, TF, B, q), B, q), rim(cover(P2, TU2, B, q) | cover(Q2, TF2, B, q), B, q), np.r_[P, Q], self.R, .4)
        def fn(V, d): f = RBFInterpolator(V, d, neighbors=24, smoothing=1.0, kernel="linear"); k = lambda X: np.hypot(*(X[:, None] - V[None]).transpose(2, 0, 1)).min(1); return lambda X: f(X) * (1 - ss(150, 500, k(X)))[:, None]
        f, g = fn(U, rot(d[:len(U)], -D[0])), fn(F, rot(d[len(U):], -(D[0] + D[1])))
        if o.both or not p.via: return f, g
        def rim_(V, B): u = B - p.E; t = np.clip((V - p.E) @ u / (u @ u), 0, 1); return ss(.1, .85, np.hypot(*(V - p.E - np.outer(t, u)).T) / self.r1(p))[:, None]      # (the edge of the sleeve gives, the bone in it stays: or the arm would be longer in one frame than in the next)
        return lambda V: f(V) * rim_(V, p.S), lambda V: g(V) * rim_(V, p.W)

    def leading(self, p, long):
        """the hand is led -> the parameters that do it, fn(params) -> degrees at shoulder and elbow, how long either half is seen then, all of it against the pose as it is drawn"""
        C = p.side.upper(); R = self.R; S, E, W = p.S, p.E, p.W; XY = {f"ParamArm{C}X": (-1, -.5, 0, .5, 1), f"ParamArm{C}Y": (-1, -.5, 0, .5, 1), "ParamBodyAngleX": (-10, 0, 10)}; far = p.reach if p.side == "r" else (p.reach[1], p.reach[0], *p.reach[2:]); memo = {}
        def led(q):
            """the hand is led, and in a turn it travels by its depth: what stands out before her goes further than her shoulder does"""
            v = tuple(q[x] for x in XY)
            if v not in memo: a = np.radians(21) * v[2] / 10; memo[v] = lead(S, E, W, W + R * np.array([v[0] * far[v[0] > 0], -v[1] * p.reach[2 if v[1] > 0 else 3]]) + [(p.depth[2] - p.depth[0]) * R * np.sin(a) - (W - S)[0] * (1 - np.cos(a)), 0], long) if any(v) else (0.0, 0.0, 1.0, 1.0)
            return memo[v]
        return XY, led

    def _pose(self, p, A, shoulder, elbow, later, others, long):
        if p.both: return self._both(p, A, later, long)
        C = p.side.upper(); n = f"{C}_{p.name}"; k = self.param(p); S, E, W = p.S, p.E, p.W; G = self.go[p.key]; r = self.r1(p); XY, led = self.leading(p, long); b0 = self.start(p); key = {k: self.keys(p)}; back = lambda q, j: G["d"][j] * (G["f"][j](max(q[k], b0)) - 1)
        # straight to another pose: not by way of the hanging arm, but through the middle of the two
        K, O_ = self.grid(p); both_ = lambda o: {k: K, self.param(o): O_}; way = lambda q: float(np.clip((1 - q[k]) / .5, 0, 1)); near = lambda q, o: min(way(q), min(1.0, 2 * q[self.param(o)]))
        by = {o.name: [lambda q, o=o, j=j: near(q, o) * self.mid(p, o)[j] - near(q, o) / max(way(q), 1e-9) * back(q, j) if way(q) > 0 else 0.0 for j in (0, 1)] for o in others}; ratio = {o.name: [l * (np.hypot(*u) / np.hypot(*v)) ** (1 if o.both else .5) for l, u, v in zip(self.far(o), (o.E - o.S, o.W - o.E), (E - S, W - E))] for o in others}; long_ = lambda q, o, j: ratio[o.name][j] ** near(q, o)
        j = self._root(f"Arm{n}", A, S); j = self._turn(f"Arm{n}_S", j, S, key, lambda q: dict(angle=back(q, 0), opacity=1.0 if p.via else float(q[k] >= .5))); j = self._shows(p, f"Arm{n}", j, others)
        for o in others: j = self._turn(f"Arm{n}_by_{o.name}", j, S, both_(o), by[o.name][0])
        for o in later: j = self._turn(f"Arm{n}_{o.name}", j, S, {self.param(o): ON}, lambda q, k=self.param(o): dict(angle=0.0, opacity=float(q[k] < .5)))
        j = self._turn(f"Arm{n}_lead", j, S, XY, lambda q: led(q)[0]); u = self._turn(f"Arm{n}_A", j, S, *shoulder)
        meets = {o.name: self.meet(p, o) for o in others}; legs = [(o.name, both_(o), (lambda q, o=o: near(q, o)), ratio[o.name], meets[o.name], 1.0 if o.both or p.via else .5, GIVE if o.both else ()) for o in others] + self.leg(p, others, near, way)
        N = self.joint(f"Fore{n}", u, E, [("E", key, lambda q: back(q, 1)), *[(f"by_{o.name}", both_(o), by[o.name][1]) for o in others], ("lead", XY, lambda q: led(q)[1]), ("B", *elbow)], [*[(f"off_{o}", axes, lambda q, w=w, l=l[0]: S + l ** w(q) * (E - S)) for o, axes, w, l, *_ in legs], ("lead", XY, lambda q: S + led(q)[2] * (E - S))])
        def warped(id, j, pic, A_, B_, x):
            """on the way to another pose both arms take on the length and the outline of the middle"""
            q_ = pic.box; m_ = .1 * max(pic.a.shape) * q_[2]; rect = (q_[0] - m_, q_[1] - m_, q_[0] + pic.a.shape[1] * q_[2] + m_, q_[1] + pic.a.shape[0] * q_[2] + m_)
            for o, axes, w, l, M, much, give in legs: self.m.warp(f"{id}_long_{o}", j, rect, 14, 14, axes, lambda q, V, w=w, l=l[x], M=M[x], much=much, give=give: pull(V, A_, B_, l ** w(q), *give) + much * w(q) ** 2 * M(V)); j = f"{id}_long_{o}"
            return j
        u_ = warped(f"Arm{n}", u, p.upper, S, E, 0); f_ = warped(f"Fore{n}", N[2], p.fore, E, W, 1)
        self.skin(f"Arm{n}_upper", p.upper.a, p.upper.box, (u_, N[1], N[2]), lambda V: share(V, S, E, W, r, "upper"), f"Arm{n}_upper", 0, ((XY, lambda q, V: pull(V, S, E, led(q)[2])), None, None), put=p.lay)
        j = N[2]
        for o, axes, w, l, *_ in legs: j = self._turn(f"Wrist{n}_off_{o}", j, W, axes, lambda q, w=w, l=l[1]: dict(angle=0.0, at=E + l ** w(q) * (W - E)))
        j = self._turn(f"Wrist{n}_at", j, W, XY, lambda q: dict(angle=0.0, at=E + led(q)[3] * (W - E))); j = self._turn(f"Wrist{n}", j, W, {f"ParamHand{C}": (-10, 0, 10)}, lambda q: 16.0 * (1 if p.side == "r" else -1) * q[f"ParamHand{C}"] / 10)
        H = self._ends(p, j, key, K, O_, dict(lead=(XY, lambda q: sum(led(q)[:2]))), shoulder, elbow, back, by, near, both_, others)
        self.late.append((p.over, 1, lambda: self.low(p, n, H, N, f_, r, (XY, lambda q, V: pull(V, E, W, led(q)[3]))))); self._tell(p, A, A.E, self.r0[p.side], long, H, n, free=True, soft=r, **self.told(p, n, others))

    def told(self, p, n, others):
        """what the gates want to know of a pose of one arm"""
        G = self.go[p.key]; return dict(hub=[round(float(v), 1) for v in G["hub"]], turn=[round(float(v), 1) for v in G["d"]], match=self.info_match[p.key], cuff=f"Cuff{n}" if p.cuff else None, straight=[o.name for o in others], **({"turns": TURNS} if p.turn else {}), **self.said(p))

    def _ends(self, p, j, key, K, O_, leads, shoulder, elbow, back, by, near, both_, others):
        """all hands of a pose, on the wrist j that has the pose's own places. leads: (axes, degrees) of what leads the forearm"""
        k = self.param(p); twin = [o for o in others if self.same(p, o)]; first = p is self.poses[next(i for i, q in enumerate(self.poses) if q.side == p.side)]; swing = lambda q: back(q, 1) + back(q, 0) + sum(by[o.name][0](q) + by[o.name][1](q) for o in twin)
        H = {h: self._hand(p, self.hands[h], j, dict(**leads, A=shoulder, B=elbow, bz=({"ParamBodyAngleZ": (-10, 0, 10)}, lambda q: 7.0 * .45 * q["ParamBodyAngleZ"] / 10), go=({**(key if not twin else {k: K}), **{self.param(o): O_ for o in twin}}, swing)), first, twin, near, self.wrists(p, h, back, by, near, both_, others, twin)) for h in p.hands}
        if p.turn: self.over(p, H[p.hand], [self.param(o) for o in others])
        return H

    def over(self, p, H, others):
        """the hand turns over: when the pose's own arm comes one sees a drawing of the hand from its edge first, then the hand itself. On its way out the same"""
        t = self.hands[p.turn]; k = self.param(p); W = p.W; flip = -1.0 if t.side != p.side else 1.0; base = wrap(ang(p.W - p.E) - ang(t.dir * [flip, 1])); near = lambda q: any(q[o] > .2 for o in others); A, B = .5 + TURNS, self.start(p) + TURNS; at = lambda q: A if near(q) else B; e = .001; ax = {k: (0, *(c + s for c in sorted({A, B}) for s in (-e, 0, e)), 1), **{o: (0, .2, .201, 1) for o in others}}; n = f"{p.side.upper()}_{p.name}"; j = H["parent"]
        H["own"]["turn"] = self._turn(f"Turning{n}", j, W, ax, lambda q: dict(angle=0.0, opacity=float(q[k] <= at(q) + e / 9))); H["parent"] = self._turn(f"Turned{n}", j, W, ax, lambda q: dict(angle=0.0, opacity=float(q[k] >= at(q) - e / 9)))
        H["L"]["turn"] = (t.palm, lambda V: W + rot((np.asarray(V, float) - t.W) * [flip, 1], base)); H["ids"]["turn"] = H["ids"]["palm"].replace("_palm", "_turn"); H["tex"]["turn"] = f"Hand_{t.name}_palm"

    def keys(self, p): return (0,) + tuple(v for v in SWING if v >= .499)
    def grid(self, p): return (0, .5, .62, .74, .86, 1), (0, .14, .26, .38, .5, 1)          # keys of a pose and of another one on the way from the one to the other
    def _shows(self, p, n, j, others): return j
    def leg(self, p, others, near, way): return []
    def said(self, p): return {}

    def wrists(self, p, h, back, by, near, both_, others, twin):
        """what a hand does in its wrist so that it lies on the other one where the drawing changes: on the hanging hand as it comes, on that of another pose on the way there"""
        k = self.param(p); G = self.go[p.key].get("arrive") or self.go[p.key]["wrist"]; b0 = self.start(p); up = self.things[self.hands[h].holds].upright if self.hands[h].holds else 0.0; mine, size = self.dirs[p.key]; O = [self.param(o) for o in others]; still = lambda q: ss(.25, 1, np.clip((1 - q[k]) / (1 - b0), 0, 1)) * float(np.prod([1 - min(1, 4 * q[x]) for x in O])); L = [("comes", {k: (0, *(b0 + (1 - b0) * v for v in (0, .12, .24, .36, .52, .75, 1))), **{x: (0, .25, 1) for x in O}}, lambda q: dict(angle=G[1] * still(q), scale=G[3] ** still(q)))]; clip = lambda a: float(np.clip(a, -self.level, self.level))
        for o in others:
            if o in twin: continue
            its, its_size = self.dirs[o.key]; W_ = self.go[o.key]["wrist"]; d = float(np.clip(wrap(W_[4] - mine), -70, 70)) if o.both else float(np.clip(wrap(its - mine) / 2, -50, 50)); z = float(np.clip(its_size / size, *SIZE)) ** .5 if not o.both else float(np.clip(its_size * W_[3] / size, *SIZE))
            def turn(q, o=o, d=d, z=z): b, n = back(q, 0) + back(q, 1), near(q, o); y = by[o.name][0](q) + by[o.name][1](q); return dict(angle=n * d - (1 - n) * up * clip(b + y) + up * clip(b), scale=z ** n)
            L.append((f"to_{o.name}", both_(o), turn))
        return L

    def low(self, p, n, H, N, f_, r, mv):
        """from the cuff's inside to the fingers, back to front"""
        S, E, W = p.S, p.E, p.W
        if p.cuff: self.mesh(f"Cuff{n}", p.cuff.a, p.cuff.box, f_, move=mv)
        for h in H.values(): self._lay(h, "palm"); self._lay(h, "turn")
        self.skin(f"Fore{n}", p.fore.a, p.fore.box, (N[0], N[1], f_), lambda V: share(V, S, E, W, r, "fore"), f"Fore{n}", 2, (None, None, mv))
        for h in H.values() if not p.both else (): self._held(h); self._lay(h, "fingers")

    def _hand(self, p, h, j, turns, first, twin=(), near=None, also=()):
        H = super()._hand(p, h, j, turns, first, also)
        if not twin or h.name != p.hand: return H
        # the same cup in both: the hands turn in their wrists until it stands at one place, it stays upright meanwhile. The straw that leans more stands up there like the other one's: it leans over when the hands have changed
        C = p.side.upper(); n = f"{C}_{p.name}_{h.name}"; k = self.param(p); g, straw, up = self.cup(p, h); K, O_ = self.grid(p); j = H["parent"]; T = H["own"]["thing"]; W = p.W; grip = H["grip"]; put = H["L"]["thing"][1]
        t = self.things[h.holds]
        for o in twin:
            g2, s2, up2 = self.cup(o, self.hands[o.hand]); tip = wrap(up2 - up) / 2; ax = {k: K, self.param(o): O_}; psi = wrap(ang(g2) - ang(g)) / 2; z = self.larger(p, o) ** .5; off = ((np.hypot(*g2) + np.hypot(*g)) / 2 / z - np.hypot(*g)) * _unit(g); turn = lambda q, o=o, psi=psi, z=z: dict(angle=psi * near(q, o), scale=z ** near(q, o)); j = self._turn(f"Meet{n}_{o.name}", j, W, ax, turn); T = self._turn(f"Meet{n}_{o.name}_thing", T, W, ax, turn); T = self._turn(f"Meet{n}_{o.name}_level", T, grip, ax, lambda q, o=o, psi=psi, off=off, tip=tip, z=z: dict(angle=(tip - psi) * near(q, o), at=grip + off * near(q, o), scale=z ** -near(q, o)))
            if H["stands"]:                                                                # (one straw in both: half way over when the hands change)
                ax_, lean_ = H["lean"]; H["lean"] = ({**ax_, **ax}, lambda q, o=o, f=lean_, d=(self.leans(o, self.hands[o.hand]) - self.leans(p, h)) / 2: f(q) + d * near(q, o))
            elif straw is not None and s2 is not None: own = abs(wrap(straw - up)) > abs(wrap(s2 - up2)); H["straw"] = (ax, lambda q, V, o=o, d=wrap(s2 - straw) - 2 * tip if own else 0.0: lean(V, *(put(np.array([v], float))[0] for v in t.pic.j["straw"]), d * near(q, o)))
        # (no fade while the other one is on)
        H["parent"] = j; H["own"].update({q: T for q in ("thing", "straw", "front") if q in H["own"]}); return H

    def held(self, p, h):
        """opacity of what is held, on the way from hanging: with the same thing in another pose's hand it is there all the time"""
        k = self.param(p); twin = [self.param(o) for o in self.of(p.side) if o is not p and not p.both and not o.both and self.same(p, o)]
        if self.pops(h): ax, fn = super().held(p, h); return {**ax, **{o: (0, .06, 1) for o in twin}}, lambda q: (lambda w: dict(angle=0.0, scale=w + (1 - w) * fn(q)["scale"]))(max([0.0, *[min(1.0, q[o] / .06) for o in twin]]))      # (one cup in two poses: from the one to the other nothing pops)
        return {k: (0, .5, .5 + SHOW, 1), **{o: (0, .2, .3, 1) for o in twin}}, lambda q: dict(angle=0.0, opacity=max([float(np.clip((q[k] - .5) / SHOW, 0, 1)), *[float(q[o] >= .3) for o in twin]]))

    def _lay(self, h, q):
        if q == "thing" and "straw" in h and q in h["L"]: pic, put = h["L"][q]; self.mesh(h["ids"][q], pic.a, pic.box, h["own"].get(q, h["parent"]), h["tex"][q], put, h["straw"], 46)
        else: super()._lay(h, q)

    def meets(self, p, h, axes, step): pass                                                 # (arms_comes.py: what a hand round a thing for both does as it comes)

    def whole(self, p): return False                                                       # (arms_via.py, arms_both.py: the one sleeve in a pose of both arms)

    def _sleeves(self, p, A, later, frame, there, led, lift, long_, main, rest, at_, X):
        """an arm in the sleeve of its pose -> its chains, how its forearm is seen longer, what that hangs on"""
        n = f"{p.side.upper()}_{p.name}"; k = self.param(p); S, E, W = p.S, p.E, p.W; r = self.r1(p)
        j = self._turn(f"Arm{n}", frame(f"Arm{n}_frame"), S, X, lambda q: dict(angle=0.0, at=there(q))); j = self._turn(f"Arm{n}_S", j, S, at_, lambda q: dict(angle=lift(q)[0], opacity=float(q[k] >= .5)))
        for o in later: j = self._turn(f"Arm{n}_{o.name}", j, S, {self.param(o): ON}, lambda q, k=self.param(o): dict(angle=0.0, opacity=float(q[k] < .5)))
        j = self._turn(f"Arm{n}_lead", j, S, main, lambda q: led(q)[0]); u = self._turn(f"Arm{n}_lean", j, S, rest, lambda q: led(q)[0]); N = self.joint(f"Fore{n}", u, E, [("E", at_, lambda q: lift(q)[1]), ("lead", main, lambda q: led(q)[1]), ("lean", rest, lambda q: led(q)[1])], [("long", at_, lambda q: S + long_(q, 0) * (E - S)), ("lead", main, lambda q: S + led(q)[2] * (E - S))])
        def longer(id, j, pic, A_, B_, i): x, y, z = pic.box; g = .1 * max(pic.a.shape) * z; self.m.warp(id, j, (x - g, y - g, x + pic.a.shape[1] * z + g, y + pic.a.shape[0] * z + g), 14, 14, at_, lambda q, V: pull(V, A_, B_, long_(q, i))); return id
        u_, f_ = longer(f"Arm{n}_long", u, p.upper, S, E, 0), longer(f"Fore{n}_long", N[2], p.fore, E, W, 1)
        self.skin(f"Arm{n}_upper", p.upper.a, p.upper.box, (u_, N[1], N[2]), lambda V: share(V, S, E, W, r, "upper"), f"Arm{n}_upper", 0, ((main, lambda q, V: pull(V, S, E, led(q)[2])), None, None), put=p.lay)
        return N, (main, lambda q, V: pull(V, E, W, led(q)[3])), f_

    def _both(self, p, A, later, long):
        """one arm of a pose for both. What they hold goes with her chest and is led by ParamArmRX and RY; both hands are one piece with it; each arm reaches for its hand, wherever that is"""
        C = p.side.upper(); n = f"{C}_{p.name}"; k = self.param(p); R, B, S, E, W = self.R, self.B, p.S, p.E, p.W; r = self.r1(p); h = self.hands[p.hand]; pair = self.pairs.setdefault(p.name, {}); C0 = pair.setdefault("C0", np.array([self.cup(p, h)[0][0] + W[0], W[1]])); X = dict(ParamBodyAngleX=(-10, 0, 10), ParamBodyAngleY=(-10, 0, 10), ParamBodyAngleZ=(-10, 0, 10), ParamBreath=(0, 1)); XY = dict(ParamArmRX=(-1, -.5, 0, .5, 1), ParamArmRY=(-1, 0, .25, .5, .75, 1)); steps = (0, .5, .625, .75, .875, 1); way = lambda q: float(np.clip((1 - q[k]) / .5, 0, 1)); memo = {}
        def chest(q):
            """where the thing goes with her, and how it leans: with the line of her shoulders, so that both arms go with it as one"""
            a, b, c, t = (q.get(x, 0) for x in X); mx = B.cx; u = [B.sway(B.breath(np.array([[2 * mx - S[0], S[1]], S])[:: 1 if S[0] > mx else -1], t), 0, 0, c) for c in (0.0, c)]; return B.sway(B.breath(C0[None], t), a, b, c)[0] + [(p.depth[2] - p.depth[0]) * R * np.sin(np.radians(21) * a / 10), 0], wrap(ang(u[1][1] - u[1][0]) - ang(u[0][1] - u[0][0]))
        def there(q): at, turn = chest(q); a = A.carry(S[None], B, *(q.get(x, 0) for x in X))[0]; return C0 + rot(a - at, -turn)      # her shoulder, seen from the thing
        def by(q): v, u = q.get("ParamArmRX", 0), q.get("ParamArmRY", 0); return R * np.array([v * p.reach[v > 0], -u * p.reach[2 if u > 0 else 3]])
        close = lambda q: 1 + NEAR * max(q.get("ParamArmRY", 0), 0)
        def led(q):
            v = tuple(q.get(x, 0) for x in (*XY, *X))
            if v not in memo: memo[v] = lead(S, E, W, C0 + close(q) * (W - C0) + by(q) - there(q) + S, long, 20.0) if any(v) else (0.0, 0.0, 1.0, 1.0)
            return memo[v]
        main = {**XY, "ParamBodyAngleX": (-10, -5, 0, 5, 10)}; rest = {x: X[x] for x in ("ParamBodyAngleY", "ParamBodyAngleZ", "ParamBreath")}; frame = lambda id: self._turn(id, None, C0, X, lambda q: (lambda a: dict(at=a[0], angle=a[1]))(chest(q))); up = {w: self._up(p, w) if w else (0.0, 0.0, 1.0, 1.0) for w in (0, .25, .5, .75, 1)}; at_ = {k: tuple(sorted({*ON, *steps}))}; step = lambda q: round(way(q) * 4) / 4; lift = lambda q: up[step(q)]; long_ = lambda q, i: up[step(q)][2 + i]
        if one := self._over_(p, A, long, X, XY, main, rest, chest, by, close, C0) if self.whole(p) else None: N = mv = f_ = None
        else: N, mv, f_ = self._sleeves(p, A, later, frame, there, led, lift, long_, main, rest, at_, X)
        if "at" not in pair:                                                               # the thing's own way: made once
            g = frame(f"Hold_{p.name}"); g = self._turn(f"Hold_{p.name}_up", g, C0, at_, lambda q: dict(angle=0.0, at=C0 + [0, self.drop * R * way(q)], opacity=float(q[k] >= .5)))
            for o in later: g = self._turn(f"Hold_{p.name}_{o.name}", g, C0, {self.param(o): ON}, lambda q, k=self.param(o): dict(angle=0.0, opacity=float(q[k] < .5)))
            pair["at"] = self._turn(f"Hold_{p.name}_lead", g, C0, XY, lambda q: dict(angle=0.0, at=C0 + by(q), scale=close(q)))
        H = {p.hand: super()._hand(p, h, pair["at"], {}, False)}; w_ = self.go[p.key].get("grip") or self.go[p.key]["wrist"]; H[p.hand]["parent"] = self._turn(f"Wrist{n}_comes", H[p.hand]["parent"], W, {k: (0, .5, .56, .62, .68, .74, .8, 1)}, lambda q: dict(angle=w_[1] * ss(.4, 1, way(q)), scale=w_[3] ** ss(.4, 1, way(q)))); self.meets(p, H[p.hand], at_, step); pair[p.side] = (H[p.hand], p, n, N, r, mv, f_, one)
        if "r" in pair and "l" in pair:
            def draw():
                S_ = [pair[s] for s in "rl"]
                for h_, p_, n_, N_, r_, mv, f, o in S_: o[0](h_) if o else self.low(p_, n_, {p_.hand: h_}, N_, f, r_, mv)
                self._held(S_[0][0]); [self._lay(x[0], "fingers") for x in S_]
            self.late.append((p.over, 1, draw))
        G = self.go[p.key]; self._tell(p, A, A.E, self.r0[p.side], long, H, n, both=p.name, lead="R", free=True, soft=r, hub=[round(float(v), 1) for v in G["hub"]], turn=[round(float(v), 1) for v in G["d"]], **{"cuff": f"Cuff{n}" if p.cuff else None, **self.said(p), **(one[1] if one else {})})
        if p.side == "l": self.info[p.key]["hands"][p.hand] |= {q: v for q, v in self.info[p.name]["hands"][next(x.hand for x in self.poses if x.key == p.name)].items() if q in ("thing", "straw", "front", "swing", "thing_name", "straw_at")}


def hold(V, T, p):
    """the triangle of a mesh that holds a point, or lies nearest to it, and the point's weights there"""
    a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]; x = lambda u, v: u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]; D = x(b - a, c - a); v, q = x(p - a, c - a) / D, x(b - a, p - a) / D; i = int(np.argmax(np.minimum(np.minimum(v, q), 1 - v - q))); return [int(k) for k in T[i]], [round(float(k), 5) for k in (1 - v[i] - q[i], v[i], q[i])]


def lean(V, foot, tip, d):
    """a straw leans over: what lies along it, above the hole it stands in, turns about that hole"""
    a = tip - foot; L = np.hypot(*a); a = a / L; X = V - foot; t, s = X @ a, X @ np.array([-a[1], a[0]]); w = ss(.02, .16, t / L) * (1 - ss(.26, .40, np.abs(s) / L)); return V + w[:, None] * (rot(X, d) - X)
