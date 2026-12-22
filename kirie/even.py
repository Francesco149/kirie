"""Is what comes in pairs a pair? One side of the face is laid on the other in a mirror and both are measured in the same way, on the cels and on the
finished model: how long, how steep, how high, how far from the middle, how thick, how bent, and what is left over then. All in percent of half the
face's width, angles in degrees. The brows are also made even here: points move, half of the difference on each side, no paint is touched."""
import json
import numpy as np
from .cast import FEATURES
from .face import blobs, load, sides

THIN = {"crease": 2.0, "lash_low": 2.0}                                                  # hairlines and single small lashes: twice as far apart is still a pair to the eye
SAY = {"long": "{0} is {1:.0f} % longer than {2}", "slant": "{0} rises {1:.0f} degrees more steeply towards the outside than {2}", "high": "{0} sits higher than {2}, by {1:.1f} % of half the face's width", "in": "{0} begins further from the middle of the face than {2}, by {1:.1f} % of half the face's width",
       "thick": "{0} is {1:.0f} % thicker than {2}", "bend": "{0} is arched more than {2}, by {1:.1f} % of half the face's width", "shape": "the two are drawn in different shapes ({1:.1f} % of half the face's width)"}


class Mirror:
    """the line the face is mirrored about. It goes through the middle between the eyes, and leans as far as everything drawn at the eyes agrees on, up to 1.5 degrees: what is more than that is an eye that sits higher than the other. In its frame x runs outwards on both sides and y upwards"""
    def __init__(self, f, S):
        c = [{s: np.average(P, 0, w) for s, (P, w) in S[k].items()} for k in ("eye_white", "lash_up", "lash_low") if k in S]; d = [q["R"] - q["L"] for q in c]; self.R = f["head"]["R"] / 100; lean = np.median([np.arctan(v[1] / v[0]) for v in d]) if c else 0.0
        self.t = float(np.clip(lean, -LEAN, LEAN)); m = np.median([(q["L"] + q["R"]) / 2 for q in c], 0) if c else [f["head"]["cx"], np.mean([e["bot"][1] for e in f["eyes"].values()])]; self.o = np.array(m, float); self.high = float(np.tan(lean) * np.median([v[0] for v in d]) / self.R) if c else 0.0      # (+: the picture's right eye is the lower one)
        self.A = np.array([[np.cos(self.t), -np.sin(self.t)], [np.sin(self.t), np.cos(self.t)]])
    def to(self, P, side): q = (np.asarray(P, float) - self.o) @ self.A / self.R; return q * [1 if side == "R" else -1, -1]
    def back(self, Q, side): return (np.asarray(Q, float) * [1 if side == "R" else -1, -1] * self.R) @ self.A.T + self.o


LEAN = np.radians(1.5)


class Stroke:
    """one side of a pair in the mirror's frame: a straight line through it from the inner end to the outer one, and how its middle runs beside that line"""
    N = 180
    def __init__(self, Q, w, px):
        p = np.polyfit(Q[:, 0], Q[:, 1], 1, w=np.sqrt(w)); a = np.arctan(p[0]); self.e, self.n = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)]); o = np.array([Q[:, 0].mean(), np.polyval(p, Q[:, 0].mean())]); u, v = (Q - o) @ self.e, (Q - o) @ self.n
        b = np.linspace(u.min(), u.max() + 1e-6, self.N + 1); i = np.clip(np.digitize(u, b) - 1, 0, self.N - 1); W = np.bincount(i, w, self.N); m = np.bincount(i, w * v, self.N) / np.maximum(W, 1e-6); ok = np.flatnonzero(W > .04 * np.percentile(W, 90)); u0, u1 = b[ok[0]], b[ok[-1] + 1]      # (a tip that fades out ends where a twenty-fifth of the ink is left)
        s = (b[1:] + b[:-1]) / 2; t = np.linspace(.02, .98, 25); self.long = float(u1 - u0); self.slant = float(np.degrees(a)); self.start = o + u0 * self.e; self.mid = np.interp(u0 + t * self.long, s[ok], m[ok]); self.wide = np.interp(u0 + t * self.long, s[ok], W[ok]) * px * px / (b[1] - b[0])
        self.thick = float(w.sum() * px * px / self.long); self.bend = float(self.mid[12] - (self.mid[1] + self.mid[-2]) / 2); self.poly = np.polyfit(t, self.mid, 3); self.centre = self.start + .5 * self.long * self.e + self.mid[12] * self.n


def differ(a, b, skip=()):
    """how the picture's right one (b) differs from the left one (a)"""
    pc = lambda x, y: float(200 * (y - x) / (x + y)); d = dict(long=pc(a.long, b.long), slant=b.slant - a.slant, high=float(b.centre[1] - a.centre[1]), thick=pc(a.thick, b.thick) if abs(a.thick - b.thick) > .6 else 0.0, bend=b.bend - a.bend, shape=float(np.abs((a.mid - a.bend * _arch) - (b.mid - b.bend * _arch)).mean() + .5 * np.abs(a.wide * b.thick / a.thick - b.wide).mean())); d["in"] = float(b.start[0] - a.start[0]); return {k: v for k, v in d.items() if k not in skip}


_arch = 1 - (2 * np.linspace(.02, .98, 25) - 1) ** 2


def worst(d, lim, k=""):
    """-> (how many times over the limit the worst of them is, which)"""
    f = THIN.get(k, 1.0); return max((abs(v) / (lim[q] * f), q) for q, v in d.items() if q in lim)


def words(d, lim, k="", least=1.0):
    """what a person would say of it, the worst first. HER right is the picture's left"""
    f = THIN.get(k, 1.0); o = sorted(((abs(v) / (lim[q] * f), q, v) for q, v in d.items() if q in lim), reverse=True); o = [x for x in o if x[0] > least] or o[:1]; one, two = "the one on the picture's right (her left)", "the one on the picture's left (her right)"
    return "; ".join(SAY[q].format(*((one, abs(v), two) if v > 0 else (two, abs(v), one))) for _, q, v in o[:3])


def points(cast, f, k):
    """a cel's paint on both sides of the face -> {side: (places on the master, how opaque)}, size of one pixel; None when a side is missing"""
    if k not in cast.parts or not (cast.cels / f"{k}.png").exists(): return None, 1.0
    a, box = load(cast, k); al = a[..., 3]; out = {}
    for s, m in sides(a, box, f["head"]["cx"]).items(): ys, xs = np.nonzero(m & (al > 25)); out[s] = (np.c_[xs, ys] * box[2] + [box[0], box[1]], al[ys, xs] / 255.)
    return (out if min(len(p) for p, _ in out.values()) > 60 else None), box[2]


def pairs(cast, f):
    """-> (Mirror, {part: (its points by side, size of one pixel)})"""
    S = {k: q for k in FEATURES if (q := points(cast, f, k))[0]}; return Mirror(f, {k: q[0] for k, q in S.items()}), S


def pair(M, S, px, seen=None):
    """both sides as Strokes. seen(points) -> which of them nothing covers: then only what shows on both sides is taken; None when that is too little"""
    out = {}
    for s, z in (("L", "R"), ("R", "L")):
        P, w = S[s]; Q = M.to(P, s)
        if seen: on = seen(P) & seen(M.back(Q, z)); P, w, Q = P[on], w[on], Q[on]
        if w.sum() < (.35 * S[s][1].sum() if seen else 30): return None
        out[s] = Stroke(Q, w, px / M.R)
    return out


def ears(cast, f, M, seen):
    """what the head's outline has beside the cheeks, when both can be seen at rest: {side: (top, lower end, how far out)} or None"""
    if "head" not in cast.parts or not f["head"]["ears"]: return None
    a, box = load(cast, "head"); h = f["head"]; H = h["chin"] - h["crown"]; y = np.arange(int(h["crown"] + .42 * H), int(h["crown"] + .92 * H)); w = np.array(h["width"])[y - h["crown"]]; x = np.arange(a.shape[1]); out = {}
    for s, g in (("L", -1), ("R", 1)):
        m = max(blobs((a[y, :, 3] > 128) & ((x[None] - h["cx"]) * g > w[:, None] + .02 * h["R"]), .01 * h["R"] ** 2), key=lambda q: q[0], default=None)
        if m is None: return None
        ys, xs = np.nonzero(m[1]); P = np.c_[xs, y[ys]]
        if seen(P).mean() < .6: return None
        Q = M.to(P, s); out[s] = tuple(float(np.percentile(Q[:, i], v)) for i, v in ((1, 98), (1, 2), (0, 97)))
    return out


class Even:
    """the two brows as one pair: a common length, slant, height, place, bend and thickness, half way between the two. .rest(side, points) lays one side's points there; .key(...) moves both in the same way"""
    def __init__(self, M, two, cap, ink, px):
        self.M, self.two = M, two; a, b = two["L"], two["R"]; self.d = differ(a, b); go = lambda s, k, v: (1 if s == "L" else -1) * float(np.clip(v / 2, -cap[k] / 2, cap[k] / 2)); self.to = {}
        for s, q in two.items():                                                          # what the rig will not take on stays, and gate `even` says so
            L = q.long * (1 + go(s, "long", self.d["long"]) / 100); an = np.radians(q.slant + go(s, "slant", self.d["slant"])); e, n = np.array([np.cos(an), np.sin(an)]), np.array([-np.sin(an), np.cos(an)]); o = two["R" if s == "L" else "L"]; poly = q.poly + (o.poly - q.poly) * min(.5, cap["bend"] / 2 / max(abs(self.d["bend"]), 1e-6)); m = np.polyval(poly, .5); c = q.centre + [0, go(s, "high", self.d["high"])]
            c[0] = q.centre[0] + go(s, "in", float(b.centre[0] - a.centre[0])); self.to[s] = dict(L=L, e=e, n=n, poly=poly, start=c - .5 * L * e - m * n, c=c, fat=float(np.clip((q.thick + o.thick) / 2 / q.thick, .9, 1.1)))
        if all(abs(self.d[k]) <= cap[k] for k in cap if k != "shape"):                    # what the fit left over: the line through a stroke follows its ink, and that moves a little when it is bent and stretched
            for _ in range(3):
                r = differ(*(Stroke(self.rest(s, P), w, px / M.R) for s, (P, w) in sorted(ink.items())))
                for s, g in (("L", .5), ("R", -.5)): t = self.to[s]; an = np.arctan2(*t["e"][::-1]) + np.radians(g * r["slant"]); m = np.polyval(t["poly"], .5); t["e"], t["n"] = np.array([np.cos(an), np.sin(an)]), np.array([-np.sin(an), np.cos(an)]); t["L"] *= 1 + g * r["long"] / 100; t["c"] = t["c"] + [g * r["in"], g * r["high"]]; t["start"] = t["c"] - .5 * t["L"] * t["e"] - m * t["n"]
        self.slant = {s: float(np.degrees(np.arctan2(*t["e"][::-1]))) for s, t in self.to.items()}
        if abs(self.d["slant"]) <= cap["slant"]: self.slant = dict.fromkeys(self.slant, sum(self.slant.values()) / 2)      # one number for both: a face turns them by the same angle
    def rest(self, s, P):
        q, t = self.two[s], self.to[s]; d = self.M.to(P, s) - q.start; u, v = d @ q.e / q.long, d @ q.n; c = np.clip(u, 0, 1); return t["start"] + np.outer(u * t["L"], t["e"]) + np.outer((v - np.polyval(q.poly, c)) * t["fat"] + np.polyval(t["poly"], c), t["n"])
    def key(self, s, W, turn, up, arch):
        """W: points from rest(); turn: degrees, + lifts the inner end"""
        c = self.to[s]["c"]; an = -np.radians(turn); d = W - c; t = d[:, 0] / (.5 * self.to[s]["L"] * self.to[s]["e"][0]); return self.M.back(c + np.c_[d[:, 0] * np.cos(an) - d[:, 1] * np.sin(an), d[:, 0] * np.sin(an) + d[:, 1] * np.cos(an)] + np.c_[0 * t, up + arch * (1 - t * t)], s)


def brows(cast, f, cap):
    """-> Even, or None where they are said to be odd or are not both there"""
    if cast.parts.get("brow", {}).get("odd"): return None
    M, S = pairs(cast, f); two = pair(M, *S["brow"]) if "brow" in S else None; return Even(M, two, cap, *S["brow"]) if two else None


def shown(model3, params, drawn):
    """the poses in which the two sides are to match: as drawn, every expression, the brows at both ends. What the character file gives one side only ([rest], one low brow) is meant and is evened out for the look; a wink is odd by design"""
    ex = model3.parent; j = {p["id"]: p["def"] for p in params}; mean = {}
    for p, v in j.items():
        q = p.replace("BrowL", "Brow#").replace("BrowR", "Brow#").replace("EyeL", "Eye#").replace("EyeR", "Eye#")
        if "#" in q: mean[p] = (j[q.replace("#", "L")] + j[q.replace("#", "R")]) / 2
    X = [("rest", dict(drawn))]
    for q in sorted((ex / "expressions").glob("*.json")):
        n = q.name.split(".")[0]; off = {p["Id"]: p["Value"] for p in json.loads(q.read_text())["Parameters"]}
        if n != "wink": X.append((n, {p: (j[p] if p in off else mean.get(p, j[p])) + off.get(p, 0) for p in {*off, *mean} if p in j}))
    X += [(f"brow {k} {v}", {**drawn, **{f"ParamBrow{c}{k}": v for c in "LR"}}) for k in ("Y", "Angle", "Form") for v in (-1, 1)]; return X
