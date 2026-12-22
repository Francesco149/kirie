"""A hand in any pose, worked out from its bones: palm and five digits with the lengths they have in a grown hand, bent at their joints, turned to where the viewer stands, and flattened to outlines. It is for a hand what
mannequin.py is for a leg: the drawer starts from a hand whose fingers are as long as they are and lie over each other as they do, and the gates hold what was drawn against the same lines.

All of it is her RIGHT hand. The hand's own axes: x across the palm to the thumb's side, y from the wrist to the fingers, z out of the palm. The picture's: right, up, towards the viewer. 1000 units are the hand from its wrist to the tip
of the middle finger. With x right, y up, z to the viewer the palm is seen with the fingers up and the thumb on the right.

    KINDS: grip (round a glass, the fingers before it), cradle (the same round something wide, one of two hands), peace, open, fist, point, pinch"""
from dataclasses import dataclass, field
import cv2
import numpy as np
from scipy import ndimage as nd
from .draw import Shape

DIGITS = ("thumb", "index", "middle", "ring", "pinky")
ROOT_ = dict(index=(142, 505, 0), middle=(48, 528, 6), ring=(-46, 508, 4), pinky=(-130, 462, -4))      # the knuckles
LONG = dict(index=(232, 142, 108), middle=(258, 160, 114), ring=(238, 148, 112), pinky=(184, 108, 98))      # from the knuckle to the tip
THICK = dict(index=(50, 45, 40, 31), middle=(51, 46, 41, 32), ring=(48, 43, 38, 30), pinky=(42, 37, 33, 26))      # half as thick at knuckle, joints, tip
THUMB = ((92, 120, 22), (205, 165, 128), (72, 52, 47, 33))


@dataclass
class Kind:
    """fingers: {digit: (spread to the thumb's side, bend at the knuckle, at the middle joint, at the last)}, degrees; thumb: the directions of its three bones, in the hand's axes; y, x: where the hand's y and x point on the picture (right, up, to the viewer; x is
    made square to y); order: back to front; front: the digits that lie over what is held; words: for the drawer"""
    fingers: dict; thumb: tuple; y: tuple = (0, 1, 0); x: tuple = (1, 0, 0); order: tuple = ("palm", "pinky", "ring", "middle", "index", "thumb"); front: tuple = (); words: str = ""; round_: bool = False


KINDS = dict(
    open=Kind(dict(index=(7, 4, 8, 5), middle=(1, 2, 6, 4), ring=(-5, 5, 9, 6), pinky=(-14, 8, 12, 8)), ((.72, .62, .32), (.62, .76, .18), (.42, .90, .10)), (.02, 1, .10), (1, 0, 0),
              words="Her open hand, the palm to us, fingers up and loosely spread, none of them quite straight, the thumb on the side of her head. We see the insides of the fingers, so no nails but perhaps the thumb's from its side. Two or three thin short lines in the palm at most (the curve round the ball of the thumb is the one that matters), a soft shade in the hollow of the palm and between the roots of the fingers."),
    peace=Kind(dict(index=(11, 3, 5, 3), middle=(-9, 3, 6, 3), ring=(-2, 72, 104, 48), pinky=(-5, 74, 100, 46)), ((.52, .62, .58), (-.30, .72, .62), (-.86, .46, .22)), (.04, 1, .06), (1, 0, 0), ("palm", "middle", "index", "pinky", "ring", "thumb"),
               words="A peace sign with the palm to us: index and middle finger stretched up and apart, the V open down to where their roots meet. Ring finger and little finger are folded down on the palm: we see the backs of their last two bones, with the nail near the lower end, pointing down. The thumb lies across them, its tip on the ring finger, its nail to us. The two stretched fingers show their insides: no nails there."),
    fist=Kind(dict(index=(2, 78, 100, 55), middle=(0, 80, 102, 55), ring=(-2, 82, 102, 55), pinky=(-5, 82, 100, 52)), ((.50, .62, .60), (-.15, .74, .66), (-.92, .30, .25)), (.04, 1, .04), (1, 0, 0),
              words="A closed hand, the folded fingers to us: four backs of finger bones side by side, each with its nail at the lower end, the thumb lying across them."),
    point=Kind(dict(index=(3, 3, 6, 4), middle=(0, 76, 102, 52), ring=(-2, 78, 102, 52), pinky=(-5, 80, 100, 50)), ((.52, .62, .58), (-.18, .74, .64), (-.88, .42, .22)), (.04, 1, .04), (1, 0, 0), ("palm", "index", "pinky", "ring", "middle", "thumb"),
               words="The index finger stretched up, the other three folded on the palm with their nails to us, the thumb across the middle finger."),
    pinch=Kind(dict(index=(-4, 50, 62, 34), middle=(0, 30, 34, 20), ring=(-8, 18, 24, 16), pinky=(-18, 8, 16, 12)), None, (.05, 1, .10), (.86, 0, -.50), ("palm", "pinky", "ring", "middle", "thumb", "index"), ("index",),
               words="The tips of thumb and index finger meet and hold something thin, the other three fingers fan out behind them, each a little straighter than the one before."),
    grip=Kind(dict(index=(12, 0, 0, 0), middle=(7, 0, 0, 0), ring=(3, 0, 0, 0), pinky=(-1, 0, 0, 0)), ((.45, .60, .62), (.42, .30, .85), (.36, .00, .93)), (.16, .52, .84), (-.10, 1, 0), ("thumb", "palm", "pinky", "ring", "middle", "index"), DIGITS[1:], round_=True,
              words="Her hand closed round a glass, seen from in front. The four fingers come from the knuckles on the left, run side by side across the FRONT of the glass, the index finger highest, and bend away round its far side: backs of the fingers to us, the nail near the end of each. The thumb goes round behind the glass, so only its root at the back of the hand is seen, or its tip on the far side. The back of the hand is a narrow plane that goes down to the wrist."),
    cradle=Kind(dict(index=(27, 0, 0, 0), middle=(20, 0, 0, 0), ring=(14, 0, 0, 0), pinky=(7, 0, 0, 0)), ((.70, .58, .40), (.66, .52, .54), (.50, .44, .74)), (.44, .46, .77), (-.34, 1, 0), ("thumb", "palm", "pinky", "ring", "middle", "index"), DIGITS[1:], round_=True,
                words="One of two hands that hold something wide between them. The four fingers lie side by side on its FRONT, a little fanned, slanting up towards the middle, their backs to us, the nail near the end of each. The thumb lies behind it, near its upper rim. The back of the hand goes down to the wrist outside."))
unit = lambda v: np.asarray(v, float) / np.linalg.norm(v)


def _turn(axis, deg):
    a = np.radians(deg); k = unit(axis); K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]]); return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def bones(kind, radius=None):
    """-> ({digit: its joints in the hand's axes (4, 3)}, {digit: which way the back of its last bone looks}, the middle of what is held (3,) or None). radius: half as wide as what it goes round, in the hand's units"""
    K = KINDS[kind]; J, B = {}, {}; c = None
    if K.round_:                                                                          # the fingers lie on a round thing: each bone turns on until its middle touches it
        c = np.array([0, 470.0 - .12 * radius, radius + 62.0])
    for d in DIGITS[1:]:
        sp, *f = K.fingers[d]; p = np.array(ROOT_[d], float); P = [p]; u = _turn((0, 0, 1), -sp) @ [0, 1, 0]; ax = _turn((0, 0, 1), -sp) @ [1, 0, 0]; a = 0.0
        for i, L in enumerate(LONG[d]):
            if K.round_:
                r = radius + THICK[d][i + 1]; best = None
                for t in np.arange(a, a + 95, 1.0):
                    q = p + L * (_turn(ax, t) @ u); e = np.hypot(*(q - c)[1:]) - r
                    if best is None or abs(e) < best[0]: best = abs(e), t
                    if e <= 0: break
                a = best[1]
            else: a += f[i]
            p = p + L * (_turn(ax, a) @ u); P.append(p)
        J[d] = np.array(P); B[d] = _turn(ax, a) @ np.array([0, 0, -1.0])
    p = np.array(THUMB[0], float); P = [p]
    for v, L in zip(K.thumb or ((.55, .6, .6), (.3, .7, .6), (.1, .8, .5)), THUMB[1]): p = p + L * unit(v); P.append(p)
    if K.thumb is None:                                                                   # it meets the index finger's tip: bone by bone from there and back
        to = J["index"][-1] - 40 * B["index"]
        for _ in range(40):
            P[3] = to
            for i in (2, 1): P[i] = P[i + 1] + THUMB[1][i] * unit(P[i] - P[i + 1])
            for i in (0, 1, 2): P[i + 1] = P[i] + THUMB[1][i] * unit(P[i + 1] - P[i])
    J["thumb"] = np.array(P); v = unit(P[3] - P[2]); side = np.array([.35, -.1, 1.0] if kind in ("peace", "fist", "point") else [1.0, .1, -.55]); B["thumb"] = unit(side - (side @ v) * v); return J, B, c


def view(kind):
    """the picture's right, up, to the viewer, as rows, for places in the hand's axes"""
    K = KINDS[kind]; y = unit(K.y); x = np.array(K.x, float); x = unit(x - (x @ y) * y); return np.stack([x, y, np.cross(x, y)], 1)


Q, MID = .5, 900                                                                           # the outlines are taken off a picture with half a pixel a unit


def _outline(disks, soft=5.0):
    """chains of round pieces [(x, y, r), ..] on the picture -> their common outline, dense"""
    m = np.zeros((MID, MID), np.uint8)
    for C in disks:
        for (a, b) in zip(C, C[1:]):
            k = max(2, int(np.hypot(*(np.subtract(b, a)[:2])) / 3))
            for t in np.linspace(0, 1, k): x, y, r = np.asarray(a) * (1 - t) + np.asarray(b) * t; cv2.circle(m, (int((x * Q + MID / 2) * 16), int((y * Q + MID * .72) * 16)), int(r * Q * 16), 1, -1, cv2.LINE_AA, 4)
    g = nd.gaussian_filter(m.astype(float), soft * Q) > .5; c = max(cv2.findContours(g.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)[:, 0].astype(float); c = np.c_[nd.gaussian_filter1d(c[:, 0], 3, mode="wrap"), nd.gaussian_filter1d(c[:, 1], 3, mode="wrap")]; return (c - [MID / 2, MID * .72]) / Q


def _few(c, n, keep=()):
    """n points of a dense outline, close together where it bends; those of `keep` are among them -> (places in it)"""
    d = np.roll(c, -5, 0) - np.roll(c, 5, 0); a = np.unwrap(np.arctan2(d[:, 1], d[:, 0])); s = np.hypot(*(np.roll(c, -1, 0) - c).T); w = s / s.sum() + 1.2 * np.abs(nd.gaussian_filter1d(np.gradient(a), 3)) / (2 * np.pi); w = np.cumsum(w); i = np.minimum(np.searchsorted(w, np.linspace(0, w[-1], n, endpoint=False)), len(c) - 1); far = lambda k: min(abs(k - j) for j in keep) if len(keep) else 99; return sorted({*keep, *(int(k) for k in i if far(k) > 6)})


@dataclass
class Hand:
    """what a kind looks like: shapes with the wrist at 0, 0 and y DOWN, as on the picture, in units of the hand; forearm: the way the arm comes into the wrist; grip, axis: the middle of what is held and which way its upper end points; behind: digits that lie behind it"""
    kind: str; shapes: list; grip: np.ndarray | None; axis: np.ndarray | None; width: float; front: tuple; joints: dict = field(default_factory=dict)


def hand(kind, radius=None, skin=(255, 214, 200)):
    """-> Hand. radius: half as wide as what it goes round (only grip and cradle ask for it)"""
    K = KINDS[kind]; radius = radius or 230.0; J, back, c = bones(kind, radius); V = view(kind); see = lambda P: np.asarray(P, float) @ V.T; S = {}; flat = lambda P, r: [(p[0], -p[1], q) for p, q in zip(see(P), r)]; J["wrist"] = np.zeros((1, 3))
    w = 92.0; P = [[(-w + 34, -150, 0), (-w + 26, 40, 0), (-118, 250, 2), ROOT_["pinky"]], [(w - 40, -150, 0), (w - 30, 40, 0), (110, 210, 8), ROOT_["index"]], [ROOT_["pinky"], ROOT_["ring"], ROOT_["middle"], ROOT_["index"]], [(0, -150, 0), (0, 200, 0), ROOT_["middle"]], [(20, 200, 0), ROOT_["ring"]], [(60, 100, 10), (88, 260, 20), (105, 380, 10)]]; R = [[62, 62, 58, 46], [62, 62, 60, 50], [46, 50, 53, 50], [80, 110, 53], [110, 50], [70, 78, 56]]
    S["palm"] = _outline([flat(p, r) for p, r in zip(P, R)], 16.0)
    for d in DIGITS: r = list(THUMB[2] if d == "thumb" else THICK[d]); p = J[d]; p = p if d == "thumb" else np.vstack([p[0] - 34 * unit(p[1] - p[0]), p[1:]]); S[d] = _outline([flat(p, r)], 4.0)
    out = []
    for d in K.order:
        P = S[d]; span = None
        if d != "palm":                                                                   # where it grows out of the palm there is no line, unless it is folded: then that end is the knuckle's back
            q = see(J[d]) * [1, -1, 1]; b, r = q[0][:2], (THUMB[2] if d == "thumb" else THICK[d])[0]; way = unit(q[1][:2] - b) if np.hypot(*(q[1][:2] - b)) > 40 else None; near = np.hypot(*(P - b).T) < 2.2 * r
            if way is not None and sum(K.fingers.get(d, (0, 0))[1:]) < 150: root = near & ((P - b) @ way < (1.15 if not K.round_ else .2) * r)
            else: root = np.zeros(len(P), bool)
            if root.any() and not root.all(): k = next(i for i in range(len(P)) if root[i - 1] and not root[i]); P = np.roll(P, -k, 0); e = int(np.argmax(np.roll(root, -k))) - 1
            else: e = None
        if d == "palm" or e is None: i = _few(P, 24 if d == "palm" else 18); c_ = [False] * len(i)
        else: i = _few(P, 18, (0, e)); span = (0, i.index(e)); c_ = [j in (0, e) for j in i]
        P = P[i]
        out += [Shape(d, "fill", P, c_, skin), Shape(d + "_e", "edge", [], [], None, (d,), [7.0], span=span)]
        if d in back and (see(back[d])[2] > .18):                                         # its nail, if the back of its last bone looks this way
            a, b = see(J[d][-2]), see(J[d][-1]); r = (THUMB[2] if d == "thumb" else THICK[d]); u = (b - a)[:2]; L = max(np.hypot(*u), 1e-6); u = np.array([u[0], -u[1]]) / L; n = np.array([-u[1], u[0]]); off = see(back[d])[:2] * [1, -1] * r[-1] * .5; m = np.array([b[0], -b[1]]) + off * .9 + u * r[-1] * .05; l_ = max(.62 * L * .55, 14.0) + 6; w_ = r[-1] * (.45 + .42 * see(back[d])[2]); t = np.linspace(0, 2 * np.pi, 9)[:-1]; N = m + np.outer(np.cos(t) * l_, u) + np.outer(np.sin(t) * w_ * (1 + .12 * np.cos(t)), n); out.append(Shape(d + "_nail", "shade", N, [False] * len(N), (60, 60, 60), (d,)))
    g = a = None
    if c is not None: q = see(c); g = np.array([q[0], -q[1]]); a = see([1.0, 0, 0]); a = unit(np.array([a[0], -a[1]]))
    pal = S["palm"]; k = np.abs(pal[:, 1]) < 1e9; long = np.array([see([0, 1, 0])[0], -see([0, 1, 0])[1]]); long = unit(long) if np.hypot(*long) > .2 else np.array([0, -1.0]); n = np.array([-long[1], long[0]]); mid = [(p @ n) for p in pal[k]]; return Hand(kind, out, g, a, float(np.ptp(mid)), K.front, {d: np.c_[see(p)[:, 0], -see(p)[:, 1]] for d, p in J.items()})
