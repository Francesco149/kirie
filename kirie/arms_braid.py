"""The braid of a sleeve as a layer of its own (docs/CAST.md "The braid that turns away").

One sleeve is bent into every pose, and its braid with it: round a tight elbow that looks like a hose. A real sleeve turns there. On the forearm the braid runs straight from the cuff to the elbow and on, out of sight; the upper arm turns about its own length, and its braid goes round to the back.
So of the drawing between (arms_via.py) there is a sleeve without a braid, and its braid alone, lines only. The braid is laid on the sleeve twice, once clipped by the upper arm and once by the forearm, both by one rule (`Band.at`). In the drawing between it lies just where it was drawn; from there to the pose
    on the forearm   it straightens onto the line that the pose's own drawing has it on, its loops as large as they were;
    on the upper arm it goes round as on a cylinder: outwards, narrower and narrower, over the outer edge.

    arms/POSE/upper_plain.png, fore_plain.png     the sleeve of the drawing between without its braid, in the frames of upper.png and fore.png
    arms/POSE/braid.png     braid.json: at, px, way (its middle line from the shoulder to the cuff), half (how wide it is beside that)
    arms/POSE/upper_leaves.png, fore_leaves.png     folds of the drawing between that would only be crushed further up: they go on the way
    arms/POSE/upper_shade.png, fore_shade.png     of a pose: soft folds of its own on the upper arm, beneath the forearm and over it, where its drawing has them. They come over the last third of the way
    arms/POSE/braid.json    of a pose: line (two places of its braid's middle on the forearm, from the cuff towards the elbow)

python -m kirie.arms_braid RUN     writes them from the easel's files: draw/arms/MID.twins.toml says which strokes are the braid's (`braid`), and [along] which of a pose's forearm are (POSE = pattern; beside.POSE = how many pixels to the side its lower end goes, seen up the arm to the right, where the one sleeve has a fold of its own there)"""
import json, re, sys, tomllib
from dataclasses import dataclass
import numpy as np
from scipy import ndimage as nd
from .arms import _unit, rot
from .arms_free import cover
from .pose import ss

ROW, COLS = 36, 4                                                                       # master pixels between two rows of the band, how many cells it has across
ROUND = 150.0                                                                           # degrees the upper arm turns about its length until the pose: more than a quarter, or the braid's inner half would be left at the edge
HOLD, PAST = (10, 110), 200                                                             # from the cuff on: where the braid still lies as the cloth does, where it runs straight; how much of the band beyond the elbow's edge the forearm has
CALM = 120.0                                                                            # master pixels over which the bend is smoothed
TOP = 260.0                                                                             # so far its upper end is drawn up under the collar while the arm turns, in master pixels
AWAY = 900.0                                                                            # so far what of it is out of sight by then keeps away from the elbow: between two keys everything goes straight, and that way would lead across the sleeve
TIP = 30.0, 190.0                                                                       # where a braid that ends on the upper arm has its point, from the forearm's edge, and over how much of its length it narrows to it
EARLY = .6                                                                             # by this share of the turn the forearm's braid is straight


@dataclass
class Braid:
    pic: object; way: np.ndarray; half: float; upper: object; fore: object; leaves: tuple = (None, None)


def load(d, side=""):
    """what lies beside the drawing between, in its folder -> Braid or None. side "_l": her left arm's"""
    from . import arms
    if not (d / f"braid{side}.png").exists(): return None
    b = arms._pic(d / f"braid{side}.png", ("way", "half")); u, f = (arms._pic(d / f"{k}_plain{side}.png") for k in ("upper", "fore")); return Braid(b, np.array(b.j["way"], float), float(b.j["half"]), u, f, pair(d, "leaves", side))


def pair(d, n, side=""):
    """a picture for the upper arm and one for the forearm, where there are any"""
    from . import arms
    return tuple(arms._pic(d / f"{k}_{n}{side}.png") if (d / f"{k}_{n}{side}.png").exists() else None for k in ("upper", "fore"))


def line(f):
    """the middle of a pose's own braid on its forearm, by its bone: (share of the way from elbow to wrist, how far beside it) at two places, from the cuff towards the elbow"""
    p = f.parent / f"braid{'_l' if f.stem.endswith('_l') else ''}.json"
    if not p.exists(): return None
    j, b = json.loads(f.with_suffix(".json").read_text()), json.loads(p.read_text())["line"]; E, W = np.array(j["E"], float), np.array(j["W"], float); v = (W - E) / np.hypot(*(W - E)); X = np.array(b, float) - E; return np.c_[X @ v, X @ [-v[1], v[0]]]


def lattice(rows, cols):
    i = np.arange((rows - 1) * (cols + 1)).reshape(rows - 1, cols + 1)[:, :-1].ravel(); a, b, c, d = i, i + 1, i + cols + 1, i + cols + 2; return np.r_[np.c_[a, b, d], np.c_[a, d, c]]


class Band:
    """the braid's mesh and where it goes. part: fn of places of the drawing between -> how far they go with the forearm. cloth: fn(params, places, part 0 or 1) -> (where the sleeve has them, the elbow, how far that is bent), the shoulder left alone"""
    def __init__(self, B, m, over, cloth):
        from .easel_twins import Way
        w = Way(B.way[::-1]); self.B, self.m, self.cloth = B, m, cloth; n = int(round(w.long / ROW)); s = np.linspace(-.01, 1.01, n + 1); t = np.linspace(-1, 1, COLS + 1) * B.half; self.step = 1.02 * w.long / n; self.s = np.repeat(s * w.long, COLS + 1); self.t = np.tile(t, n + 1); self.V = w.at(self.s / w.long, self.t); self.T = lattice(n + 1, COLS); self.long = w.long
        mid = w.at(s, 0 * s); nrm = w.at(s, 0 * s + 1.0) - mid; self.rows = n + 1; self.C = mid; self.edge = [self._rim(mid, nrm * g) for g in (1, -1)]; self.over = over; h = np.degrees(np.unwrap(np.arctan2(*np.gradient(mid, axis=0).T[::-1]))); h = np.abs(h - h[(s > .05) & (s < .22)].mean()); z = float(h[(s > .8) & (s < .93)].mean()); self.bend = float(s[np.argmax(h > .04 * z)] * w.long), float(s[np.argmax(h > .85 * z)] * w.long); self.k = over(self.V); self.ke = [over(e) for e in self.edge]
        # which side is the outer one: away from the wrist, seen from the upper arm
        self.out = 0 if (self.edge[0][-1] - self.edge[1][-1]) @ (m.W - m.E) < 0 else 1; self.memo = {}; self.size = 1.0

    def _rim(self, P, d):
        """from the braid's middle outwards to where the sleeve ends"""
        u = np.arange(0, 900, 6.0); X = P[:, None] + d[:, None] * u[None, :, None]; on = np.zeros(X.shape[:2], bool)
        for p in (self.m.upper, self.m.fore): c = ((X - p.box[:2]) / p.box[2]).astype(int); ok = (c >= 0).all(-1) & (c[..., 0] < p.a.shape[1]) & (c[..., 1] < p.a.shape[0]); z = np.zeros(on.shape, bool); z[ok] = p.a[c[ok][:, 1], c[ok][:, 0], 3] > 128; on |= z
        r = nd.gaussian_filter1d(np.where(on.all(1), 300.0, u[np.argmin(on, 1)]), 1.5, mode="nearest"); return P + d * r[:, None]

    def lies(self, q, V, k):
        m = self.m; A, E1, e = self.cloth(q, m.lay(V) if m.lay else V, 0); F, *_ = self.cloth(q, V, 1); return (1 - k)[:, None] * A + k[:, None] * F, E1, e

    def at(self, q, turn, lines):
        """where the band is, the shoulder left alone. turn: 0 as drawn .. 1 as in the pose. lines: two places of the pose's line and how far from the cuff its braid is seen"""
        key = tuple(sorted(q.items())), turn > 0
        if key in self.memo: return self.memo[key]
        P, E1, e = self.lies(q, self.V, self.k)
        if turn > 0:
            m = self.m; E = m.E; n = COLS + 1; v = _unit(m.W - E); nrm = np.array([-v[1], v[0]]); (a, b), far = lines; size = self.size; far = far / size; s = self.s[::n]; H = P.reshape(-1, n, 2); mid = self.lies(q, self.C, self.over(self.C))[0]; bend, turned = self.bend
            # on the forearm: along the line
            b = E1 + rot(b[0] * v + b[1] * nrm, e); c0 = mid[0]; d = _unit(b - c0); nd_ = np.array([-d[1], d[0]]); side = np.sign((P[COLS] - P[0]) @ nd_) or 1.0; Y = (c0 + np.outer((self.s - s[0]) * size, d) + np.outer(self.t * side, nd_)).reshape(H.shape); g = ss(0, 1, turn / EARLY) * ss(*HOLD, s); Y = H + g[:, None, None] * (Y - H)
            # the bend goes on along that line until it is out of sight, and takes its cloth with it: less of it the nearer to the shoulder
            out = turn * max(far + self.B.half + 60 - bend, 0.0); less = 1 - np.clip((s - turned - out) / max(s[-1] - turned - out, 200.0), 0, 1); row = lambda A, x: np.stack([np.stack([np.interp(x, s, A[:, c, z]) for z in (0, 1)], -1) for c in range(A.shape[1])], 1); x = s - less * out; one = lambda A: row(A, np.array([bend]))[0].mean(0); Z = row(H, x) + (less * out * size)[:, None, None] * d + (one(Y) - one(H)) * less[:, None, None]
            # the upper arm turns about its length, and its cloth with it, as on a cylinder: outwards, narrower the nearer to the edge, and round to the back. In the bend it does so by and by
            up = _unit(E1 - m.S); u = np.array([-up[1], up[0]]); O, I = (float((self.lies(q, self.edge[i], self.ke[i])[0][s > turned] @ u).mean()) for i in (self.out, 1 - self.out)); r, c = (O - I) / 2, (O + I) / 2; mids = (Z[:, 0] + Z[:, -1]) / 2; f0 = float(np.clip(((H[s > turned].mean(1) @ u).mean() - c) / r, -.9, .9)); r = abs(r)
            o = (Z[:, -1] - Z[:, 0]) * (1 - 2 * self.out); o /= np.hypot(*o.T)[:, None]; l = ((Z - mids[:, None]) * o[:, None]).sum(-1); f = f0 + l / r; f = np.where(f < 1, np.arcsin(np.clip(f, -1, 1)), np.pi / 2 + (f - 1) / .8) + np.radians(ROUND) * turn * ss(bend, turned, x)[:, None]; f = np.where(f < np.pi / 2, np.sin(f), 1 + .8 * (f - np.pi / 2)); Z = mids[:, None] + (r * (f - f0))[..., None] * o[:, None]
            Z = Z - (TOP * min(1.0, 2 * turn) * ss(s[-1] - 480, s[-1] - 60, s))[:, None, None] * up      # (its upper end stays under what covers it there)
            k = ss(bend - 100, bend + 200, x)[:, None, None]; P = Y + k * (Z - Y); k = min(1.0, 5 * turn) * (ss(bend - 350, bend - 150, x) * (1 - ss(turned, turned + 150, x)))[:, None, None]; P = (P + k * (nd.gaussian_filter1d(P, CALM / ROW, axis=0, mode="nearest") - P))
            aside = _unit(_unit(_unit(E1 - m.S) + d) + 1.5 * _unit(o[s > turned].mean(0))); far = bend + 430 + turn * max(far - bend - 430, 0.0); P = (P + (AWAY * ss(.38, .62, turn) * ss(far + self.B.half + 40, far + self.B.half + 260, s))[:, None, None] * aside).reshape(-1, 2)      # (where the one goes over into the other there is no kink)
        self.memo[key] = P, E1, e; return self.memo[key]

    def ends(self, q, turn):
        """an upper arm that stays before her keeps its braid: it lies as the cloth does and ends in a point above the elbow, before the forearm begins. turn: 0 as drawn .. 1 so"""
        key = tuple(sorted(q.items())), "ends"
        if key in self.memo: return self.memo[key]
        P, E1, e = self.at(q, 0.0, None); n = COLS + 1; s = self.s[::n]; H = P.reshape(-1, n, 2); c = H.mean(1); foot = float(s[np.flatnonzero(self.over(self.C) > .1).max()]) + TIP[0]; g = float(ss(0, .3, turn)); w = np.clip((s - foot) / TIP[1], 0, 1) ** .55; end = np.array([np.interp(foot, s, c[:, i]) for i in (0, 1)]); Z = np.where((s > foot)[:, None], c, end)[:, None] + (H - c[:, None]) * w[:, None, None]; self.memo[key] = (H + g * (Z - H)).reshape(-1, 2), E1, e; return self.memo[key]

    def keys(self, K):
        """the keys the band needs on the way up to a pose: those of the sleeve, and more of them while its cloth goes round"""
        K = sorted(K); more = [round((a + b) / 2, 4) for a, b in zip(K, K[1:]) if .55 < (a + b) / 2 < .8 and b - a > .09]; return tuple(sorted({*(k for k in K if not .93 < k < .99 or not more), *more}))

    def rows_of(self, far):
        """which rows ever show on the upper arm, which on the forearm"""
        far = far / self.size; return (max(0, int((self.bend[0] - 330) / ROW)), self.rows), (0, min(self.rows, int(np.ceil((far + PAST) / ROW)) + 1))


def seen(rig, band, q, line):
    """how far from the cuff the braid runs on the forearm of a pose before the sleeve's own edge ends it. q: the parameters of that pose"""
    m = band.m; c = rig.coarse(m); g = 14.0; U = band.cloth(q, c["U0"], 0)[0]; F, E1, e = band.cloth(q, c["F"], 1); V = np.r_[U, F]; B = (*(V.min(0) - 2 * g), *(V.max(0) + 2 * g)); on = cover(U, c["TU"], B, g) | cover(F, c["TF"], B, g); v = _unit(m.W - m.E); nr = np.array([-v[1], v[0]]); b = m.E + line[1][0] * v + line[1][1] * nr; s0 = m.E + rot(band.lies(q, band.C[:1], band.over(band.C[:1]))[0] - E1, -e)[0]; d = _unit(b - s0); u = np.arange(200, 2600, 6.0); X = E1 + rot(s0 + np.outer(u, d) - m.E, e); i = ((X - B[:2]) / g).astype(int); ok = (i >= 0).all(1) & (i[:, 0] < on.shape[1]) & (i[:, 1] < on.shape[0]); z = np.zeros(len(u), bool); z[ok] = on[i[ok, 1], i[ok, 0]]; return float(u[np.argmin(z)])


def skin(rig, id, band, rows, w, nodes, own, axes, at, tex, clip):
    """the band's rows as a mesh on the three chains of an elbow, glued by its shares as the sleeve is (arms_free.Free.skin). nodes: (chain, where its elbow is on it: None on the shoulder's, else how much of the turn it has)"""
    m = rig.m; memo = rig.__dict__.setdefault("tex", {}); pic = band.B.pic
    if tex not in memo:
        from .rig import scaled
        b, bx = scaled(pic.a, pic.box, rig.scale); memo[tex] = (b, bx, m.texture(tex, b))
    _, bx, off = memo[tex]; k = np.arange(rows[0] * (COLS + 1), rows[1] * (COLS + 1)); T = lattice(rows[1] - rows[0], COLS); V = band.V[k]; Q = (V - bx[:2]) / bx[2] - np.array(off); w = w[k]; E = band.m.E
    def on(h):
        def fn(q):
            P, E1, e = at(q); P = P[k]; return P if h is None else E + rot(P - E1, -h * e)
        return fn
    order = (0, 1, 2) if own == 0 else (2, 1, 0); x = w if own == 0 else 1 - w; far = [np.clip(2 * x, 0, 1), np.clip(2 * x - 1, 0, 1)]; G = []
    for i, c, f in zip(order[1:], "MO", far):
        z = np.flatnonzero(f > 1e-3)
        if len(z) < 3: continue
        node, h = nodes[i]; m.mesh(f"{id}_{c}", node, tex, V[z], Q[z], np.array([[i, i + 1, i + 2] for i in range(0, len(z) - 2, 3)]), axes, lambda q, z=z, g=on(h): (g(q)[z], 0.0)); G.append((f"{id}_{c}", z, f))
    node, h = nodes[own]; m.mesh(id, node, tex, V, Q, T, axes, on(h), clip=clip)
    for o, z, f in G: m.cmd("glue.create", exportId=f"Glue_{o}", meshA=f"@mesh:{id}", meshB=f"@mesh:{o}", pairs=[[int(i), round(float(f[i]), 5), n, 0] for n, i in enumerate(z)])
    rig.twins = {**getattr(rig, "twins", {}), id: [o for o, *_ in G]}; rig.rest = {**getattr(rig, "rest", {}), id: (V, T)}; return id


# -- the files ---------------------------------------------------------------------------------------------------------
def saved(B, f, shapes, **j):
    """a part's shapes as a picture of the rig, with what it has to know"""
    from PIL import Image
    from .draw import Layer
    L = Layer(f.stem); L.shapes = shapes; a, at = B._raster(L); ys, xs = np.nonzero(a[..., 3] > 2); Image.fromarray(a[ys.min():ys.max() + 1, xs.min():xs.max() + 1], "RGBA").save(f); f.with_suffix(".json").write_text(json.dumps(dict(at=[round(float(at[0] + xs.min() - B.ox), 2), round(float(at[1] + ys.min()), 2)], px=1.0, **j, drawn=True)))


def write(run, side=""):
    """side "_l": her left arm's, where the drawing between has files of its own for it (easel_twins.py --left)"""
    from pathlib import Path
    from PIL import Image
    from .draw import Layer, Shape
    from .easel_trace import Traced
    from .easel_twins import Way, read
    run = Path(run)
    for t in sorted((run / "draw/arms").glob("*.twins.toml")):
        n = t.name.split(".")[0]; T = tomllib.loads(t.read_text())
        if side and not (t.parent / f"{n}_fore_l.base").exists(): continue
        own = lambda p: p.endswith("_l") == bool(side); at_ = lambda p, k: f"{p[:-2] if side else p}/{k}{side}"; txt = lambda p, k: f"{p[:-2] if side else p}_{k}{side}.txt"      # (a pose of both arms: NAME and NAME_l)
        if side: T.update(json.loads((t.parent / f"{n}.left.json").read_text()), braid=T["left"]["braid"])
        B = Traced(run, n); d = B.dir; out = run / "arms" / n; o = np.array([B.ox, 0.0])
        save = lambda f, shapes, **j: saved(B, f, shapes, **j)
        fold = T.get("folds", {}); gone = set(fold.get("leave", [])); free = lambda s: (setattr(s, "on", ()), s)[1]
        for k in ("upper", "fore"):
            (out / f"{k}_leaves{side}.png").unlink(missing_ok=True); L = [free(s) for s in read(d / f"{n}_{k}{side}.base") if s.id in gone]
            if L: save(out / f"{k}_leaves{side}.png", L)
        S = [s for k in ("upper", "fore") for s in read(d / f"{n}_{k}{side}.base")]; dark, lit = (np.array(next(s.color for s in S if s.kind == w), float) for w in ("shade", "fill")); shade = tuple(int(v) for v in np.round(255 * dark / lit))      # (it only darkens: the sleeve's outline stays the ink it is)
        for p, w in fold.items():
            if p == "leave" or not own(p): continue
            for k, at in (("upper", "under"), ("fore", "over")):
                (run / f"arms/{at_(p, k + '_shade')}.png").unlink(missing_ok=True); L = [free(next(s for s in read(d / txt(p, q)) if s.id == i)) for q, i in (x.split(":") for x in w.get(at, []))]
                for s in L: s.color = shade
                if L: save(run / f"arms/{at_(p, k + '_shade')}.png", L)
        for k in ("upper", "fore"): j = json.loads((out / f"{k}{side}.json").read_text()); save(out / f"{k}_plain{side}.png", [s for s in read(d / f"{n}_{k}{side}.base") if s.id not in gone], **{x: j[x] for x in "SEW" if x in j})
        S = [s for s in read(d / f"{n}_fore{side}.txt") if re.fullmatch(T["braid"], s.id)]; way = Way(T["here"]); X = np.vstack([s.curve(4.0)[0] for s in S]); half = float(np.abs(way.of(X)[1]).max()) + 14; hang = Way(T["hang"]); cuff = [s for s in read(d / f"{n}_fore{side}.txt") if s.id == "cuff"]
        for s in S: s.on = ()
        L = Layer("braid"); L.shapes = S; a, at = B._raster(L); c = Layer("cuff"); c.shapes = cuff; ca, cat = B._raster(c)
        x, y = (np.array(cat) - at).astype(int); H, W = a.shape[:2]; M = np.zeros((H, W)); h, w = ca.shape[:2]; X0, Y0, X1, Y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H); M[Y0:Y1, X0:X1] = ca[Y0 - y:Y1 - y, X0 - x:X1 - x, 3]; a = a.copy(); a[..., 3] = (a[..., 3] * (1 - M / 255)).round().astype(np.uint8)      # (it goes in under the cuff)
        c = np.linspace(-.01, 1.01, 80); X = np.vstack([way.at(c, 0 * c + v) for v in (-half, half)]) - at; (x0, y0), (x1, y1) = (np.floor(X.min(0) - 12).astype(int), np.ceil(X.max(0) + 12).astype(int)); b = np.zeros((y1 - y0, x1 - x0, 4), np.uint8); u0, v0, u1, v1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H); b[v0 - y0:v1 - y0, u0 - x0:u1 - x0] = a[v0:v1, u0:u1]; b[:8, :8] = b[-8:, -8:] = (0, 0, 0, 4); a, at = b, at + [x0, y0]      # (two corners nobody sees: the picture is as large as the band, or its edge would be smeared over what lies beyond)
        ys, xs = np.nonzero(a[..., 3] > 2); Image.fromarray(a[ys.min():ys.max() + 1, xs.min():xs.max() + 1], "RGBA").save(out / f"braid{side}.png"); q = np.linspace(0, 1, 60); (out / f"braid{side}.json").write_text(json.dumps(dict(at=[round(float(at[0] + xs.min() - o[0]), 2), round(float(at[1] + ys.min()), 2)], px=1.0, way=np.round(way.at(q, 0 * q) - o, 1).tolist(), half=round(half, 1), loop=round(hang.long / way.long, 3), drawn=True))); print(f"{n}{side}: braid {way.long:.0f} long (hanging {hang.long:.0f}), {half:.0f} wide on either side, its tightest bend {way.tight:.0f}")
        for p, pat in T.get("along", {}).items():
            if p == "beside" or not own(p): continue
            S = [s for s in read(d / txt(p, "fore")) if s.kind == "ink" and re.fullmatch(pat, s.id)]; X = np.vstack([s.curve(4.0)[0] for s in S]) - o; j = json.loads((run / f"arms/{at_(p, 'fore')}.json").read_text()); E, W_ = np.array(j["E"], float), np.array(j["W"], float); v = _unit(W_ - E); nr = np.array([-v[1], v[0]]); u, z = (X - E) @ v, (X - E) @ nr; c = np.linspace(u.min() + 60, u.max() - 60, 14); mid = np.array([(z[np.abs(u - g) < 90].min() + z[np.abs(u - g) < 90].max()) / 2 for g in c]); b, a_ = np.polyfit(c, mid, 1); L = [E + g * v + (a_ + b * g) * nr for g in (u.max(), u.min())]; L[1] = L[1] + T["along"].get("beside", {}).get(p, 0.0) * nr; wide = float(np.median([np.ptp(z[np.abs(u - g) < 90]) for g in c])); (run / f"arms/{at_(p, 'braid')}.json").write_text(json.dumps(dict(line=np.round(L, 1).tolist(), half=round(wide / 2, 1)))); print(f"{p}: {len(S)} strokes, {np.degrees(np.arctan(b)):.1f} degrees off the forearm, {wide:.0f} wide, off its line by {np.abs(mid - a_ - b * c).max():.0f} at most")


if __name__ == "__main__": [write(sys.argv[1] if "/" in sys.argv[1] else f"runs/{sys.argv[1]}", s) for s in ("", "_l")]
