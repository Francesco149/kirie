"""A hand in any pose as a drawing: a real hand's surface (data/hand.npz), bent at its joints, made soft or slim, seen from where the viewer stands, and taken down as shapes: one closed form a digit and the palm, back to front, and the ink where one
form ends before another. Where hands.py's rounds and cones say how long a finger is and where it lies, this also says how a palm swells, how fingers share one root and where a crease falls.

The surface is the right hand of the MakeHuman base mesh (hm08) with its default rig and weights, released as CC0 1.0 by its authors: 1700 points, cut off above the wrist and scaled so that the hand is 1000 long.

Her RIGHT hand; its own axes: x across the palm to the thumb's side, y from the wrist to the middle knuckle, z out of the palm. The picture's: right, up, towards the viewer. y grows DOWN in what comes out, as on the picture, and the wrist is at 0, 0."""
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np
from scipy import ndimage as nd
from .draw import Shape

DIGITS = ("thumb", "index", "middle", "ring", "pinky"); N = {d: i + 1 for i, d in enumerate(DIGITS)}
BONES = ["lowerarm01", "lowerarm02", "wrist", *[f"meta{i}" for i in (1, 2, 3, 4)], *[f"{d}{j}" for d in DIGITS for j in (1, 2, 3)]]
PARENT = {"lowerarm02": "lowerarm01", "wrist": "lowerarm02", **{f"meta{i}": "wrist" for i in (1, 2, 3, 4)}, "thumb1": "wrist", "index1": "meta1", "middle1": "meta2", "ring1": "meta3", "pinky1": "meta4", **{f"{d}{j}": f"{d}{j - 1}" for d in DIGITS for j in (2, 3)}}
# build: how thick against the mesh at the root and at the tip of a finger, how long the fingers are, how full the palm and the thumb's ball are, how broad the wrist
BUILD = dict(soft=dict(root=1.38, tip=1.34, long=1.50, palm=1.06, wrist=1.36, puff=22.0, thumb=1.18), average=dict(root=1.20, tip=1.14, long=1.48, palm=.94, wrist=1.08, puff=9.0, thumb=1.12), slim=dict(root=1.00, tip=.92, long=1.50, palm=.88, wrist=.96, puff=0.0, thumb=1.10))
_unit = lambda v: np.asarray(v, float) / max(np.linalg.norm(v), 1e-9)


def _turn(axis, deg): a = np.radians(deg); k = _unit(axis); K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]]); return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


_mesh = None
def mesh():
    global _mesh
    if _mesh is None: z = np.load(Path(__file__).parent / "data/hand.npz"); _mesh = dict(V=z["V"].astype(float), Q=z["Q"].astype(int), w=z["w"].astype(float) / 255, H={b: v for b, v in zip(BONES, z["H"].astype(float))}, T={b: v for b, v in zip(BONES, z["T"].astype(float))}); _mesh["w"] /= _mesh["w"].sum(1, keepdims=True)
    return _mesh


@dataclass
class Pose:
    """fingers: {digit: (spread to the thumb's side, bend at the knuckle, at the middle joint, at the last)}, degrees from a straight flat hand; thumb: the directions of its three bones, in the hand's axes; wrist: (back, to the thumb's side), degrees the
    forearm is bent against the hand; look: (yaw, pitch, roll): the hand turned about its own long axis (0: the palm to us, 180: its back), then tipped towards us, then turned on the picture (clockwise); or two directions on the picture (right, up, towards us): where the fingers point, and where the thumb's side of the palm points"""
    fingers: dict; thumb: tuple; look: tuple = (0, 0, 0); wrist: tuple = (0, 0); words: str = ""


def view(look):
    if len(look) == 2: y = _unit(look[0]); x = np.array(look[1], float); x = _unit(x - (x @ y) * y); return np.stack([x, y, np.cross(x, y)], 1)
    y, p, r = look; return _turn((0, 0, 1), -r) @ _turn((1, 0, 0), p) @ _turn((0, 1, 0), y)


PAD = dict(index=(66, 56, 48), middle=(68, 58, 50), ring=(64, 55, 47), pinky=(56, 47, 40))      # how far a finger's bones lie from what it touches

def around(pose, radius, build="soft", lift=62.0):
    """the fingers closed round something `radius` wide that lies across the palm: each bone bends on until it touches. What `pose` says of the bends is how much each stays open against that. -> the pose, the middle of the thing in the hand's axes"""
    M = mesh(); H, T = M["H"], M["T"]; g = BUILD[build]["long"]; c = np.array([0, 520.0 - .15 * radius, radius + lift]); F = {}
    for d in DIGITS[1:]:
        sp, *open_ = pose.fingers[d]; S = _turn((0, 0, 1), -sp); p = H[d + "1"].copy(); a = 0.0; b = []
        for i in range(3):
            L = np.linalg.norm(T[f"{d}{i + 1}"] - H[f"{d}{i + 1}"]) * g; r = radius + PAD[d][i]; was = a
            for t in np.arange(a, a + 95, 1.0):
                q = p + L * (S @ _turn((1, 0, 0), t) @ [0, 1.0, 0]); a = t
                if np.hypot(*(q - c)[1:]) <= r: break
            else: a = was + 40
            a = max(was, a - open_[i]); b.append(a - was); p = p + L * (S @ _turn((1, 0, 0), a) @ [0, 1.0, 0])
        F[d] = (sp, *b)
    k = 1000 / (np.linalg.norm(H["middle1"]) + g * sum(np.linalg.norm(T[f"middle{j}"] - H[f"middle{j}"]) for j in (1, 2, 3))); return Pose(F, pose.thumb, pose.look, pose.wrist, pose.words), c * k


def posed(pose, build="soft"):
    """-> points of the bent surface in the hand's axes, {digit: its four joints}"""
    M = mesh(); b = BUILD[build]; H, T, w = {k: v.copy() for k, v in M["H"].items()}, {k: v.copy() for k, v in M["T"].items()}, M["w"]; V = M["V"].copy(); ix = {k: i for i, k in enumerate(BONES)}
    # its build: about each bone's own axis, before anything bends
    nrm = np.zeros_like(V); q = M["Q"]; n = np.cross(V[q[:, 2]] - V[q[:, 0]], V[q[:, 3]] - V[q[:, 1]]); [np.add.at(nrm, q[:, i], n) for i in range(4)]; nrm /= np.maximum(np.linalg.norm(nrm, axis=1), 1e-9)[:, None]
    D = np.zeros_like(V)
    for k in BONES:
        a, z = H[k], T[k]; u = _unit(z - a); r = V - a; t = r @ u; off = r - np.outer(t, u); s = np.clip(t / np.linalg.norm(z - a), -.3, 1.2)
        if k[:-1] in N: j = int(k[-1]); f = np.interp((j - 1 + s) / 3, [0, 1], [b["root"], b["tip"]]) * (1.12 if k[:-1] == "thumb" and j > 1 else 1.0)
        elif k.startswith("lower"): f = np.full(len(V), b["wrist"])
        elif k == "wrist": f = np.interp(t, [0, 160], [b["wrist"], b["palm"]])
        else: f = np.full(len(V), b["palm"])
        D += w[:, [ix[k]]] * off * (f - 1)[:, None]
    ball = w[:, ix["thumb1"]] + w[:, ix["wrist"]] * .5 + w[:, [ix[f"meta{i}"] for i in (1, 2, 3, 4)]].sum(1) * .5; V = V + D + nrm * (ball * b["puff"])[:, None]
    G, P = {}, {}                                                                          # each bone's turn in the hand's axes, and where its head goes
    back, side = pose.wrist; Rw = _turn((0, 0, 1), side) @ _turn((1, 0, 0), -back)
    for k in BONES:
        d0 = T[k] - H[k]
        if k.startswith("lower"): G[k] = Rw; P[k] = Rw @ H[k]
        elif k in ("wrist",) or k.startswith("meta"): G[k] = np.eye(3); P[k] = H[k]
        else:
            d, j = k[:-1], int(k[-1]); pa = PARENT[k]; P[k] = H[k] if j == 1 else P[pa] + G[pa] @ (H[k] - H[pa]) * (b["long"] if d != "thumb" else b["thumb"] if j > 1 else 1.0)
            if d == "thumb": to = _unit(pose.thumb[j - 1]); u0 = _unit(d0); ax = np.cross(u0, to); s = np.linalg.norm(ax); G[k] = _turn(ax, np.degrees(np.arctan2(s, u0 @ to))) if s > 1e-6 else np.eye(3); G[k] = G[k] if j == 1 else G[k]
            else:
                sp, *f = pose.fingers[d]; S = _turn((0, 0, 1), -sp); ang = sum(f[:j]); R = S @ _turn((1, 0, 0), ang); u0 = _unit(d0); fl = np.array([0, 1.0, 0]); c = np.cross(u0, fl); s = np.linalg.norm(c); G[k] = R @ (_turn(c, np.degrees(np.arctan2(s, u0 @ fl))) if s > 1e-6 else np.eye(3))
    O = np.zeros_like(V)
    for k in BONES:
        i = ix[k]; r = V - H[k]
        if k[:-1] in N: u = _unit(T[k] - H[k]); L_, g = np.linalg.norm(T[k] - H[k]), b["long"] if k[:-1] != "thumb" else b["thumb"]; e0 = (.55 if k[:-1] != "thumb" else .5) * L_ if k[-1] == "1" else 0.0; h_ = r @ u; r = r + np.outer(np.clip(h_ - e0, 0, None) * ((g * L_ - e0) / (L_ - e0) - 1), u)
        O += w[:, [i]] * (r @ G[k].T + P[k])
    J = {d: np.array([P[f"{d}{j}"] for j in (1, 2, 3)] + [P[f"{d}3"] + G[f"{d}3"] @ (T[f"{d}3"] - H[f"{d}3"]) * (b["long"] if d != "thumb" else 1)]) for d in DIGITS}; J["wrist"] = np.zeros((1, 3)); J["arm"] = P["lowerarm01"][None]; J["back"] = {d: G[f"{d}3"] for d in DIGITS}
    k = 1000 / (np.linalg.norm(H["middle1"]) + b["long"] * sum(np.linalg.norm(T[f"middle{j}"] - H[f"middle{j}"]) for j in (1, 2, 3))); return O * k, {d: v * k if d != "back" else v for d, v in J.items()}


def finer(V, Q, times=2):
    """Catmull and Clark's: the surface made smooth"""
    for _ in range(times):
        n = len(V); fc = V[Q].mean(1); e = np.sort(np.stack([Q, np.roll(Q, -1, 1)], -1).reshape(-1, 2), 1); keep = e[:, 0] != e[:, 1]; U, inv = np.unique(e, axis=0, return_inverse=True); inv = inv.ravel(); f = np.repeat(np.arange(len(Q)), 4); cnt = np.bincount(inv, minlength=len(U)); fs = np.zeros((len(U), 3)); np.add.at(fs, inv, fc[f]); mid = V[U].mean(1); two = cnt == 2; ep = np.where(two[:, None], (V[U].sum(1) + fs) / 4, mid)
        val = np.zeros(n); fa = np.zeros((n, 3)); np.add.at(val, Q.ravel(), 1); np.add.at(fa, Q.ravel(), np.repeat(fc, 4, 0)); ev = np.zeros(n); es = np.zeros((n, 3)); [np.add.at(ev, U[:, i], 1) or np.add.at(es, U[:, i], mid) for i in (0, 1)]; bd = np.zeros(n, bool); bd[U[~two & (U[:, 0] != U[:, 1])].ravel()] = True
        m = np.maximum(ev, 1)[:, None]; NV = (fa / np.maximum(val, 1)[:, None] + 2 * es / m + (m - 3) * V) / m; NV[bd] = V[bd]; E = inv.reshape(-1, 4); k = np.arange(len(Q)); Q = np.concatenate([np.stack([Q[:, i], n + E[:, i], n + len(U) + k, n + E[:, i - 1]], 1) for i in range(4)]); V = np.vstack([NV, ep, fc])
    return V, Q


W0, CX, CY = 2400, 1200, 1300                                                              # the picture the lines are taken off: a pixel a unit, the wrist at CX, CY
BACK = dict(thumb=(.80, -.18, -.62))                                                       # which way a nail looks on the straight hand; a finger's: out of the back
_fine = {}


def _kin(times):
    """once a run: the fine surface's faces, which digit each belongs to, and which are nail"""
    if times not in _fine:
        M = mesh(); w = M["w"]; dg = np.stack([sum(w[:, i] for i, b in enumerate(BONES) if b[:-1] == d and b != "thumb1") for d in DIGITS] + [w[:, :7].sum(1) + w[:, BONES.index("thumb1")]], 1); V, Q = finer(np.hstack([M["V"], dg])[:, :3], M["Q"], times); G = np.hstack([finer(dg[:, i:i + 3], M["Q"], times)[0] for i in (0, 3)]); f = V[Q].mean(1); g = G[Q].mean(1); part = g[:, :6].argmax(1) + 1; nail = np.zeros(len(Q), bool)
        for d in DIGITS: a, b = M["H"][d + "3"], M["T"][d + "3"]; L = np.linalg.norm(b - a); u = (b - a) / L; k = np.array(BACK.get(d, (0, 0, -1.0))); k = _unit(k - (k @ u) * u); r = f - a; t = r @ u / L; off = r - np.outer(t * L, u); side = np.cross(u, k); ang = np.degrees(np.arctan2(off @ side, off @ k)); e = np.abs((t - .58) / .42) ** 4 + np.abs(ang / 50) ** 4; nail |= (part == N[d]) & (e < 1)
        _fine[times] = Q, part, nail, g
    return _fine[times]


def seen(pose, build="soft", times=2):
    """-> which part shows at each pixel (0 nothing, 6 the palm, else N), how near it is, how much its surface looks at us, where nails show, and the joints as they are seen"""
    O, J = posed(pose, build); Vw = view(pose.look); F, Q = finer(O, mesh()["Q"], times); _, part, nail, _ = _kin(times); X = F @ Vw.T; f = X[Q]; z = f[:, :, 2].mean(1); n = np.cross(f[:, 2] - f[:, 0], f[:, 3] - f[:, 1]); n /= np.maximum(np.linalg.norm(n, axis=1), 1e-9)[:, None]
    p16 = np.round(np.stack([f[:, :, 0] + CX, CY - f[:, :, 1]], -1) * 16).astype(np.int32); I = np.zeros((W0, W0), np.uint8); Z = np.full((W0, W0), -1e4, np.float32); Y = np.zeros((W0, W0, 3), np.float32); K = np.zeros((W0, W0), np.uint8); own = {i: np.zeros((W0, W0), np.uint8) for i in range(1, 7)}
    for i in np.argsort(z): q = p16[i]; j = int(part[i]); cv2.fillConvexPoly(I, q, j, 8, 4); cv2.fillConvexPoly(Z, q, float(z[i]), 8, 4); cv2.fillConvexPoly(Y, q, tuple(float(v) for v in n[i]), 8, 4); cv2.fillConvexPoly(K, q, j if nail[i] else 0, 8, 4); cv2.fillConvexPoly(own[j], q, 1, 8, 4)
    return I, Z, Y, K, own, {k: (v @ Vw.T) for k, v in J.items() if k != "back"}


def crease(pose, build, ln):
    """a line on the palm of the straight hand [(x, y), ..] -> where it runs on the picture, and how near it is"""
    M = mesh(); O, _ = posed(pose, build); X = O @ view(pose.look).T; V = M["V"]; pal = V[:, 2] > np.interp(V[:, 1], [0, 300, 600], [40, 40, 10]); ids = np.flatnonzero(pal); out = []
    for x, y in ln: d = np.hypot(V[ids, 0] - x, V[ids, 1] - y); i = ids[np.argsort(d)[:4]]; w = 1 / (np.sort(d)[:4] + 4); out.append((X[i] * w[:, None]).sum(0) / w.sum())
    return np.array(out) * [1, -1, 1]


# -- the ink ---------------------------------------------------------------------------------------------------------------
def _jit(f):
    try: import numba; return numba.njit(cache=True)(f)
    except ImportError: return f


@_jit
def _thin(a):
    """a band of pixels down to its middle line (Zhang and Suen)"""
    h, w = a.shape; ch = True
    while ch:
        ch = False
        for s in (0, 1):
            kill = []
            for y in range(1, h - 1):
                for x in range(1, w - 1):
                    if not a[y, x]: continue
                    p = (a[y - 1, x], a[y - 1, x + 1], a[y, x + 1], a[y + 1, x + 1], a[y + 1, x], a[y + 1, x - 1], a[y, x - 1], a[y - 1, x - 1]); b = 0; c = 0
                    for i in range(8): b += p[i]; c += 1 if p[i] == 0 and p[(i + 1) % 8] == 1 else 0
                    if b < 2 or b > 6 or c != 1: continue
                    if s == 0 and (p[0] * p[2] * p[4] or p[2] * p[4] * p[6]): continue
                    if s == 1 and (p[0] * p[2] * p[6] or p[0] * p[4] * p[6]): continue
                    kill.append((y, x))
            for y, x in kill: a[y, x] = 0; ch = True
    return a


def chains(m):
    """a thin line drawing -> [(places, is its start free, is its end free)]"""
    S = {(int(x), int(y)) for y, x in np.argwhere(m)}; nb = lambda p: [q for q in ((p[0] + a, p[1] + b) for a, b in ((1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, 1), (-1, -1), (1, -1))) if q in S and (p[0] == q[0] or p[1] == q[1] or (p[0], q[1]) not in S and (q[0], p[1]) not in S)]; deg = {p: len(nb(p)) for p in S}; J = {p for p in S if deg[p] > 2}; seen_ = set(); out = []
    def walk(p, q):
        c = [p, q]; seen_.add(q)
        while q not in J:
            t = [r for r in nb(q) if r not in seen_ and r != c[-2]]; t = [r for r in t if r in J][:1] or t
            if not t: break
            q = t[0]; c.append(q); q in J or seen_.add(q)
        return c
    for p in [p for p in S if deg[p] == 1] + sorted(J):
        if p in seen_: continue
        p in J or seen_.add(p)
        for q in nb(p):
            if q not in seen_ and not (p in J and q in J): c = walk(p, q); out.append((np.array(c, float), p not in J, c[-1] not in J))
    for p in S:
        if p not in seen_ and p not in J: seen_.add(p); q = nb(p); c = walk(p, q[0]) if q else [p]; out.append((np.array([*c, p], float), False, False))
    return out


def join(C, near=9.0):
    """where three lines meet, the two that run on into each other are one"""
    C = [[c, a, b] for c, a, b in C if len(c) > 3]; go = True
    way = lambda c, end: _u2(c[-1] - c[max(-22, -len(c))]) if end else _u2(c[0] - c[min(21, len(c) - 1)])
    while go:
        go = False; best = None
        for i in range(len(C)):
            for j in range(i + 1, len(C)):
                for ei in (0, 1):
                    for ej in (0, 1):
                        p, q = C[i][0][-1 if ei else 0], C[j][0][-1 if ej else 0]
                        if np.hypot(*(p - q)) > near: continue
                        s = -float(way(C[i][0], ei) @ way(C[j][0], ej))
                        if s > .55 and (best is None or s > best[0]): best = s, i, j, ei, ej
        if best: _, i, j, ei, ej = best; a, fa0, fa1 = C[i]; b, fb0, fb1 = C[j]; a, fa0 = (a, fa0) if ei else (a[::-1], fa1); b, fb1 = (b, fb1) if not ej else (b[::-1], fb0); C[i] = [np.vstack([a, b]), fa0, fb1]; del C[j]; go = True
    return C
_u2 = lambda v: v / max(np.hypot(*v), 1e-9)


def _few(P, closed, tol=2.2):
    """as few places as hold the curve: a point wherever the smooth curve through the others would miss it"""
    from .draw import pieces, sample
    n = len(P); keep = [0, n - 1] if not closed else [0, n // 3, 2 * n // 3]
    for _ in range(60):
        K = np.array(sorted(keep)); C, _u = sample(pieces(P[K], [False] * len(K), closed), 4.0); d = np.sqrt(((P[::3, None] - C[None]) ** 2).sum(-1)).min(1); i = int(d.argmax()) * 3
        if d.max() < tol: break
        far = [j for j in range(n) if min(abs(j - k) for k in keep) > 5]
        if not far: break
        keep.append(i if min(abs(i - k) for k in keep) > 5 else min(far, key=lambda j: abs(j - i)))
    return P[np.array(sorted(keep))]


def _filled(I, Z, on):
    """the narrow slits between two forms, closed, belong to what lies nearest"""
    h = on & (I == 0)
    if h.any(): i = nd.distance_transform_edt(I == 0, return_distances=False, return_indices=True); I = np.where(h, I[tuple(i)], I); Z = np.where(h, Z[tuple(i)], Z)
    return I, Z


def outline(m, soft=10.0, tol=2.2):
    m = nd.binary_fill_holes(m); c = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    if not c: return None
    c = max(c, key=len)[:, 0].astype(float); return None if len(c) < 24 else _few(np.c_[nd.gaussian_filter1d(c[:, 0], soft, mode="wrap"), nd.gaussian_filter1d(c[:, 1], soft, mode="wrap")][::2], True, tol)


def hand(pose, build="soft", skin=(255, 205, 190), ink=(20, 20, 26), wide=15.0, step=22.0, nail=(24, 22, 26), shade=None, glint=None, light=(-.42, .52, .74), dark=.18, thing=None, front=(), lines=(), arm=250.0):
    """-> ([Shape], {digit: joints on the picture, y down}). thing: (its middle in the hand's axes, half its width, how far it reaches up and down on the picture): something round and upright that the hand holds. `front`: what of the hand lies before
    it (digits, `palm`); these shapes come last, after one called `|`. wide: the outline's ink; arm: how far below the wrist it is inked (the rest is under the cuff)"""
    I, Z, Y, K, own, J = seen(pose, build); on = nd.binary_closing(I > 0, structure=np.ones((3, 3)), iterations=7); I, Z = _filled(I, Z, on); o = np.array([CX, CY]); out = []; flat = {d: np.c_[v[:, 0], -v[:, 1]] for d, v in J.items()}; name = {**{v: k for k, v in N.items()}, 6: "palm"}; ids_ = {v: k for k, v in name.items()}
    yy, xx = np.mgrid[:W0, :W0]; u = _u2(flat["arm"][0]); t = (xx - CX) * u[0] + (yy - CY) * u[1] if np.hypot(*flat["arm"][0]) > 200 else np.full(I.shape, -1e9)
    def drawn(I, Z, on):
        """the lines of what shows, cut where one part ends and the next begins -> [(places, width, part)]"""
        lo = np.where(on, Z, -1e4); low = nd.minimum_filter(lo, 5); m = on & (lo - low > step) | on & ~nd.binary_erosion(on, iterations=2); m &= t < arm; m = nd.binary_closing(nd.binary_dilation(m, iterations=2), iterations=3); d7, i7 = nd.distance_transform_edt((I == 7) | (I == 0), return_indices=True); near_ = np.where(d7 < 12, I[tuple(i7)], I); rim = nd.distance_transform_edt(on & (I < 7)); at = lambda A, c: A[np.clip(c[:, 1].astype(int), 0, W0 - 1), np.clip(c[:, 0].astype(int), 0, W0 - 1)]; o_ = []
        for c, a, b in join(chains(_thin(m.astype(np.uint8)))):
            s = float(np.hypot(*np.diff(c, axis=0).T).sum())
            if s < (70 if a and b else 34): continue
            closed = np.hypot(*(c[0] - c[-1])) < 3 and s > 300; c = np.stack([nd.gaussian_filter1d(c[:, i], 10, mode="wrap" if closed else "nearest") for i in (0, 1)], 1); w = np.where(nd.median_filter(at(rim, c), 31) < 9, wide, .74 * wide); w = nd.gaussian_filter1d(w, 20); r = np.r_[0, np.cumsum(np.hypot(*np.diff(c, axis=0).T))]; e = [0, min(130, .45 * s)]; w = w * (np.interp(r, e, [.12, 1]) if a else 1) * (np.interp(r[-1] - r, e, [.12, 1]) if b else 1); k = at(near_, c); k = np.array([np.bincount(k[max(0, i - 25):i + 26], minlength=8)[1:].argmax() + 1 for i in range(0, len(k), 6)]).repeat(6)[:len(c)]
            if thing is None: k[:] = np.bincount(k).argmax()
            for q in np.split(np.arange(len(c)), np.flatnonzero(np.diff(k)) + 1):
                if len(q) > 12 and k[q[0]] < 7: q = np.arange(max(q[0] - 2, 0), min(q[-1] + 3, len(c))); X = c[q]; j = [int(np.hypot(*(X - p).T).argmin()) for p in _few(X[::2] if len(X) > 40 else X, False)]; o_.append((X[j] - o, w[q][j], int(k[q[0]])))
        return o_
    F = {ids_[d] for d in front}; order = sorted(range(1, 7), key=lambda i: float(np.median(Z[I == i])) if (I == i).any() else -1e4); L = drawn(I, Z, on)
    for ln in lines:                                                                      # creases: places on the straight hand's palm, carried along by the pose
        P = crease(pose, build, ln); v = Z[(CY + P[:, 1]).astype(int).clip(0, W0 - 1), (CX + P[:, 0]).astype(int).clip(0, W0 - 1)] < P[:, 2] + 40
        if v.mean() > .6: L.append((P[v][:, :2], .6 * wide * np.sin(np.linspace(.12, np.pi - .25, int(v.sum()))), 6))
    if thing is not None and F:                                                            # what lies before the thing ends against it, not against the hand behind it
        c, r, (up, dn) = np.asarray(thing[0]) @ view(pose.look).T, thing[1], thing[2]; dx, y_ = xx - CX - c[0], CY - yy - c[1]; z = np.where((np.abs(dx) < r) & (y_ < up) & (y_ > -dn), c[2] + np.sqrt(np.clip(r * r - dx * dx, 0, None)), -1e4); cup = z > np.where(np.isin(I, list(F)), Z + 110, -9e3); I2, Z2 = np.where(cup, 7, I), np.where(cup, z - 300, np.where(on, Z, -1e4)).astype(np.float32); L = [q for q in L if q[2] not in F] + [q for q in drawn(I2.astype(np.uint8), Z2, on | cup) if q[2] in F]; vis = np.isin(I2, list(F))
    else: vis = on
    n = 0; sh = lambda q: nd.binary_opening(q, iterations=3)
    for g, grp in enumerate(([i for i in order if i not in F], [i for i in order if i in F])):
        if g and grp: out.append(Shape("|", "ink", [[0, 0], [0, 0]], [False] * 2, None, (), [0.0]))
        for i in grp:                                                                     # (a finger's root goes a step into the palm)
            P = outline(nd.binary_dilation(own[i] > 0, iterations=5) & on if i != 6 else own[i] > 0)
            if P is not None: out.append(Shape(name[i], "fill", P - o, [False] * len(P), skin))
        have = tuple(name[i] for i in grp if any(s.id == name[i] for s in out))
        if shade is not None and grp:                                                     # one flat second tone where a form turns away from the light
            q = nd.binary_opening((nd.gaussian_filter((Y @ _unit(light)).astype(np.float32), 5) < dark) & on & np.isin(I, grp), iterations=11); l, _c = nd.label(q)
            for j, z in enumerate(nd.find_objects(l)):
                P = outline(l == j + 1, 6.0) if (l[z] == j + 1).sum() > 7000 else None
                if P is not None: n += 1; out.append(Shape(f"{have[0]}_s{n}", "shade", P - o, [False] * len(P), shade, have))
        for i in grp:
            m = sh((K == i) & (I == i)); P = outline(m, 3.0, 1.6)
            if P is None or cv2.contourArea(P.astype(np.float32)) < 260: continue
            out.append(Shape(name[i] + "_nail", "fill", P - o, [False] * len(P), nail))
            if glint is not None and cv2.contourArea(P.astype(np.float32)) > 1500:         # its light: a short bow along the side the light comes from
                c = P.mean(0); a = _u2(flat[name[i]][3] - flat[name[i]][2]); b = np.array([-a[1], a[0]]); b = b if b @ [light[0], -light[1]] > 0 else -b; l_, w_ = np.abs((P - c) @ a).max(), np.abs((P - c) @ b).max(); G = np.array([c + a * x * l_ + b * y * w_ for x, y in ((-.45, .55), (.1, .62), (.6, .42))]); out.append(Shape(name[i] + "_light", "ink", G - o, [False] * 3, glint, (name[i] + "_nail",), [2.0, .24 * w_, 2.0]))
        for i in grp:
            for P, w, k in L:
                if k == i: n += 1; out.append(Shape(f"{name[i]}_l{n}", "ink", P, [False] * len(P), ink, (), [float(v) for v in w]))
    return out, flat


# -- hands that are ready ----------------------------------------------------------------------------------------------------
_BALL = (((112, 470), (60, 430), (22, 370), (8, 300), (14, 230)),); _HOLD = ("palm", *DIGITS[1:]); _BEHIND = ((.45, .6, .62), (.42, .3, .85), (.36, 0, .93))


@dataclass
class Kind:
    """pose; holds: it closes round what it holds; front: what of it lies before that; lines: creases; size: the hand's length as a share of the head's height, crown to chin"""
    pose: Pose; holds: bool = False; front: tuple = (); lines: tuple = (); size: float = .50


KINDS = dict(
    wave=Kind(Pose(dict(index=(11, 2, 12, 8), middle=(2, 4, 8, 6), ring=(-7, 10, 16, 12), pinky=(-17, 14, 30, 18)), ((.70, .60, .38), (.72, .66, .20), (.52, .84, .10)), (-14, 4, 4), words="the open hand, the palm to us, each finger bent a little differently, the little finger most, the thumb out"), lines=_BALL, size=.55),
    peace=Kind(Pose(dict(index=(12, 6, 6, 4), middle=(-10, 8, 10, 5), ring=(-2, 80, 95, 40), pinky=(-6, 84, 95, 40)), ((.5, .62, .6), (-.1, .75, .65), (-.7, .6, .35)), (190, 0, 58), words="index and middle finger apart, seen from the back of the hand, the other two folded, the thumb hidden behind them"), size=.51),
    point=Kind(Pose(dict(index=(3, 4, 8, 5), middle=(0, 76, 96, 40), ring=(-2, 80, 98, 40), pinky=(-6, 84, 98, 40)), ((.5, .62, .6), (-.1, .75, .65), (-.7, .6, .35)), (170, 0, 0), words="the index finger stretched, the others folded, seen from the back"), size=.50),
    fist=Kind(Pose(dict(index=(2, 80, 95, 40), middle=(0, 82, 97, 40), ring=(-2, 84, 99, 40), pinky=(-6, 86, 100, 40)), ((.5, .62, .6), (-.1, .75, .65), (-.7, .6, .35)), (180, 0, 0), words="closed, the back to us"), size=.48),
    grip=Kind(Pose(dict(index=(10, 12, 0, 0), middle=(3, 2, 0, 0), ring=(-3, 0, -6, -6), pinky=(-9, -4, -12, -12)), _BEHIND, ((.55, .34, .77), (-.40, 1, .08)), (-48, 0), words="closed round a glass or a cup, the back of the hand from three quarters, the fingers before it, the thumb behind"), True, _HOLD, size=.50),
    side=Kind(Pose(dict(index=(8, 8, 0, 0), middle=(2, 2, 0, 0), ring=(-3, 0, -4, -4), pinky=(-9, 0, -8, -8)), _BEHIND, ((.42, .20, .88), (-.24, 1, .02)), (-48, 0), words="laid round the wall of something wide"), True, _HOLD, size=.48),
    under=Kind(Pose(dict(index=(6, 6, 24, 18), middle=(1, 12, 30, 20), ring=(-3, 18, 34, 22), pinky=(-8, 24, 38, 24)), ((.55, .55, .62), (.35, .6, .72), (.1, .55, .83)), ((.95, .12, .25), (0, -.3, 1)), words="palm up below something, the fingers under its foot, the thumb up its wall"), front=("thumb",), size=.48),
    hang=Kind(Pose(dict(index=(2, 8, 18, 10), middle=(-1, 12, 22, 12), ring=(-3, 18, 28, 16), pinky=(-6, 24, 34, 18)), ((.55, .75, .36), (.25, .93, .25), (.12, .97, .2)), (150, 0, 176), words="hanging, from three quarters of the back, the thumb towards the thigh"), size=.48))
