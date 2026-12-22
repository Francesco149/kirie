"""The hand of the guide: kirie's easel for arms (easel_arms.py) lays it on the paper in blue, the drawer starts from it, and the gates hold what was drawn against it. It is taken off a real hand's surface (handmesh.py): palm and five digits with the
lengths, swellings and overlaps they have in a soft hand, bent at their joints and turned to where the viewer stands.

All of it is her RIGHT hand. 1000 units are the hand from its wrist to the tip of the middle finger.

    KINDS: grip (round a glass, the fingers before it), cradle (the same round something wide, one of two hands), peace, open, fist, point, pinch"""
from dataclasses import dataclass, field, replace
import cv2
import numpy as np
from scipy import ndimage as nd
from . import handmesh as hm
from .draw import Shape

DIGITS = hm.DIGITS; BUILD = "soft"
THICK = dict(index=(63, 56, 48, 36), middle=(65, 58, 50, 38), ring=(61, 54, 47, 35), pinky=(53, 46, 40, 31))      # about half as thick at knuckle, joints, tip


@dataclass
class Kind:
    """of: the pose, a kind of handmesh.py; look: turned otherwise than there; words: for the drawer; round_: it closes round something"""
    of: hm.Kind; words: str; look: tuple | None = None; round_: bool = False


KINDS = dict(
    open=Kind(hm.KINDS["wave"],
              "Her open hand, the palm to us, fingers up and loosely spread, none of them quite straight, the thumb on the side of her head. We see the insides of the fingers, so no nails but perhaps the thumb's from its side. Two or three thin short lines in the palm at most (the curve round the ball of the thumb is the one that matters), a soft shade in the hollow of the palm and between the roots of the fingers.", (-10, 4, 0), False),
    peace=Kind(hm.KINDS["peace"],
              "A peace sign, the back of the hand to us: index and middle finger stretched and apart, the V open down to where their roots meet, their nails to us. Ring finger and little finger are folded into the palm: of each we see the first bone from its back and a short piece that turns away under it, no nail. The thumb is hidden behind them.", (190, 0, 0), False),
    fist=Kind(hm.KINDS["fist"],
              "A closed hand, the folded fingers to us: four backs of finger bones side by side, each with its nail at the lower end, the thumb lying across them.", (0, 0, 0), False),
    point=Kind(hm.KINDS["point"],
              "The index finger stretched, its nail to us, the other three folded into the palm, seen from the back of the hand, the thumb hidden behind them.", (170, 0, 0), False),
    pinch=Kind(hm.Kind(hm.Pose(dict(index=(-4, 50, 62, 34), middle=(0, 30, 34, 20), ring=(-8, 18, 24, 16), pinky=(-18, 8, 16, 12)), ((.62, .55, .56), (.35, .72, .60), (.05, .93, .36)))),
              "The tips of thumb and index finger meet and hold something thin, the other three fingers fan out behind them, each a little straighter than the one before.", (150, 0, 0), False),
    grip=Kind(hm.KINDS["grip"],
              "Her hand closed round a glass, seen from in front. The four fingers come from the knuckles on the left, run side by side across the FRONT of the glass, the index finger highest, and bend away round its far side: backs of the fingers to us, the nail near the end of each. The thumb goes round behind the glass, so only its root at the back of the hand is seen, or its tip on the far side. The back of the hand is a narrow plane that goes down to the wrist.", None, True),
    cradle=Kind(hm.KINDS["side"],
              "One of two hands that hold something wide between them. The four fingers lie side by side on its FRONT, a little fanned, slanting up towards the middle, their backs to us, the nail near the end of each. The thumb lies behind it, near its upper rim. The back of the hand goes down to the wrist outside.", None, True))


def _outline(disks, soft=5.0, q=.5, mid=900):
    """chains of round pieces [(x, y, r), ..] on the picture -> their common outline, dense"""
    m = np.zeros((mid, mid), np.uint8)
    for C in disks:
        for (a, b) in zip(C, C[1:]):
            for t in np.linspace(0, 1, max(2, int(np.hypot(*(np.subtract(b, a)[:2])) / 3))): x, y, r = np.asarray(a) * (1 - t) + np.asarray(b) * t; cv2.circle(m, (int((x * q + mid / 2) * 16), int((y * q + mid * .72) * 16)), int(r * q * 16), 1, -1, cv2.LINE_AA, 4)
    g = nd.gaussian_filter(m.astype(float), soft * q) > .5; c = max(cv2.findContours(g.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)[:, 0].astype(float); return (np.c_[nd.gaussian_filter1d(c[:, 0], 3, mode="wrap"), nd.gaussian_filter1d(c[:, 1], 3, mode="wrap")] - [mid / 2, mid * .72]) / q


def _few(c, n): return [int(i) for i in np.linspace(0, len(c), n, endpoint=False)]


@dataclass
class Hand:
    """what a kind looks like: shapes with the wrist at 0, 0 and y DOWN, as on the picture, in units of the hand; grip, axis: the middle of what is held and which way its upper end points; front: the digits that lie before it"""
    kind: str; shapes: list; grip: np.ndarray | None; axis: np.ndarray | None; width: float; front: tuple; joints: dict = field(default_factory=dict)


def hand(kind, radius=None, skin=(255, 214, 200), build=None):
    """-> Hand. radius: half as wide as what it goes round (only grip and cradle ask for it)"""
    K = KINDS[kind]; build = build or BUILD; P = replace(K.of.pose, look=K.look or K.of.pose.look); g = a = th = None; front = ()
    if K.round_: r = radius or 230.0; P, c = hm.around(P, r, build); th = (c, r, (900, 900)); m = c @ hm.view(P.look).T; g, a, front = np.array([m[0], -m[1]]), np.array([0, -1.0]), DIGITS[1:]
    S, J = hm.hand(P, build, skin=skin, lines=() if K.round_ else K.of.lines, thing=th, front=front); return Hand(kind, [s for s in S if s.id != "|"], g, a, 380.0, front, J)
