"""Hands that follow each other on one wrist, and the hanging sleeve that becomes the raised one unseen: what arms_via.py needs to know of either (docs/CAST.md "Hands in steps", "The hanging arm's twin").

Hands in steps. Every hand has marks (arms/hands/HAND/marks.json: tips, webs, knuckles, the sides of palm and wrist, by name). Two hands that follow each other are laid on each other by the marks both have: turned and sized about the wrist (`onto`), and what is left between them each gives half of (`between`). So where one drawing takes over from the other both are the same hand,
as far as a drawing can be bent, and from there on the fingers go on to the next.

The twin. arms/mid/twins.json says which place of the hanging arm is which of the drawing between. As that one comes in, the hanging arm's cloth is carried to where the other's is (`Twin`): braid on braid, outline on outline. Only shadows differ, and they fade."""
import json
import cv2
import numpy as np
from scipy import ndimage as nd
from scipy.interpolate import RBFInterpolator
from .arms import _unit, ang, pull, rot, wrap

TURN, SIZE, FAR = 38.0, (.86, 1.16), 150.0                                             # so far one hand is turned towards the next, so much larger or smaller it is seen for that; no mark of a hand goes further than this towards its neighbour's, in master pixels
_X = np.linspace(0, 1, 2001); _Y = _X ** 3 * (10 - 15 * _X + 6 * _X * _X)
moment = lambda v: float(np.interp(v, _Y, _X))                                          # where on the switch <-> when, in a movement that starts softly and settles
value = lambda x: float(np.interp(x, _X, _Y))


def spread(a, b, n):
    """n places on the switch from a to b, as far apart in time"""
    return [round(value(x), 4) for x in np.linspace(moment(a), moment(b), n)] if n > 1 else [round(b, 4)]


def local(h):
    """the marks of a hand seen from its wrist: across it and along it, as one complex number each"""
    u = h.dir; v = np.array([-u[1], u[0]]); return {k: complex((np.array(p) - h.W) @ v, (np.array(p) - h.W) @ u) for k, p in h.marks.items()}


def onto(A, B):
    """how the hand with the marks B has to be turned and sized about its wrist to lie on that with the marks A -> one complex number"""
    n = [k for k in A if k in B]
    if len(n) < 3: return 1 + 0j
    w = np.array([2.0 if k in ("wl", "wr", "hl", "hr") else 1.0 for k in n]); a, b = (np.array([M[k] for k in n]) for M in (A, B)); z = (w * a * b.conj()).sum() / (w * np.abs(b) ** 2).sum(); return complex(np.clip(np.abs(z), *SIZE) * np.exp(1j * np.radians(np.clip(np.degrees(np.angle(z)), -TURN, TURN))))


turned = lambda z: -float(np.degrees(np.angle(z)))                                      # degrees, as a rotation deformer counts them


def between(A, B, s, t, share=.5):
    """two hands laid on each other by s and t: how each has to give for their marks to meet, the first by `share` of the way -> (fn, fn) of places seen from the wrist -> shifts, or None where they have too little in common"""
    n = [k for k in A if k in B]
    if len(n) < 5: return None, None
    a, b = (np.array([M[k] for k in n]) * z for M, z in ((A, s), (B, t))); c = a + share * (b - a); hold = np.array([-170 - 170j, 170 - 170j, -170 - 330j, 170 - 330j, 0 - 250j])
    def fn(M, z):
        P = np.array([M[k] for k in n]); D = c / z - P; D = D * np.minimum(1, FAR / np.maximum(np.abs(D), 1e-9)); P, D = np.r_[P, hold], np.r_[D, 0 * hold]; f = RBFInterpolator(np.c_[P.real, P.imag], np.c_[D.real, D.imag], kernel="thin_plate_spline", smoothing=2.0); return lambda X: (lambda d: d[:, 0] + 1j * d[:, 1])(f(np.c_[X.real, X.imag]))
    return fn(A, s), fn(B, t)


def _over(m, q=8.0, pad=400):
    """how far a place beside or on a drawn arm goes with its forearm, 0 .. 1, by which of the two pictures is nearer -> (map, its corner, its pixel)"""
    P = [np.array([*p.box[:2], p.box[0] + p.a.shape[1] * p.box[2], p.box[1] + p.a.shape[0] * p.box[2]]) for p in (m.upper, m.fore)]; lo = np.minimum(P[0][:2], P[1][:2]) - pad; w, h = ((np.maximum(P[0][2:], P[1][2:]) + pad - lo) / q).astype(int)
    U, F = (cv2.warpAffine((p.a[..., 3] > 128).astype(np.uint8), np.float32([[p.box[2] / q, 0, (p.box[0] - lo[0]) / q], [0, p.box[2] / q, (p.box[1] - lo[1]) / q]]), (int(w), int(h)), flags=cv2.INTER_NEAREST) > 0 for p in (m.upper, m.fore)); du, df = (nd.distance_transform_edt(~x) for x in (U & ~F, F)); return nd.gaussian_filter((df <= du).astype(np.float32), 1.0), lo, q


class Twin:
    """the hanging arm's cloth on that of the drawing between"""
    def __init__(self, t, m, A, share, bent):
        L = [(k, q) for k, q in t["strokes"].items() if not q.get("loose") and q["on"] != ["palm"]]; X, Y = (np.array([p for _, q in L for p in q[s]], float) for s in ("hang", "here")); _, i = np.unique(X.round(), axis=0, return_index=True); self.to = RBFInterpolator(X[i], Y[i], kernel="thin_plate_spline", smoothing=300.0)      # (`loose`: another shape under the same name; the hand is one stiff piece and goes by its wrist)
        self.m, self.A, self.share, self.bent = m, A, share, bent; self.hang, self.here = (np.array(t[s]["W"], float) for s in ("hang", "here")); self.off = ang(t["here"]["dir"]) - ang(t["hang"]["dir"]); self.over = _over(m)

    def there(self, X, a, l, r):
        """places of the drawing between, as they are drawn -> where they are with shoulder and elbow turned by a, its halves seen l times as long"""
        m = self.m; S, E, W = m.S, m.E, m.W; E1 = S + l[0] * (E - S); o, (x, y), q = self.over; k = nd.map_coordinates(o, [(X[:, 1] - y) / q, (X[:, 0] - x) / q], order=1, mode="nearest")[:, None]; U = m.lay(X) if m.lay else X
        at = lambda V, Q, part: S + rot(self.bent(Q, E1, self.share(V, S, E, W, r, part), a[1]) - S, a[0]); return (1 - k) * at(U, pull(U, S, E, l[0]), "upper") + k * at(X, pull(X, E, W, l[1]) + E1 - E, "fore")
