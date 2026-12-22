"""A drawing between that nobody sees come: the arm on its way up (`mid`, docs/CAST.md) made of the hanging arm's own strokes, so that the one drawing can be laid on the other (docs/DRAW.md "The hanging arm's twin").

An image model draws the bent sleeve well and its braid with a loop too many. So only the sleeve's outline, folds and shadows are traced from the design; the braid is the hanging arm's, stroke by stroke, carried along the braid's course in the
design (by share of its length and of its width), and the hand is the hanging hand, turned into place. No session, no picture model.

    draw/arms/POSE.twins.toml     hang, here: the middle line of the braid in the hanging arm and in the design, from the collar to the cuff, [[x, y], ..]; braid: which strokes, a pattern; line.NAME = [[x, y], ..] pairs of outlines, see below;
                                  turn: degrees the hand is turned beyond the forearm (0: as it hangs);
                                  joint: pixels the wrist's joint is moved along the hand (negative: into the cuff), until it lies as far under the rim as that of the other hands; loose: a pattern, shapes that are others under the same names (shadows, folds): they do not say where cloth goes; short.NAME = N: only so many of a stroke's places count
    draw/arms/POSE_upper.base     the sleeve without its braid, in the easel's language: what is traced from the design. A shape that the hanging arm has too bears its name
    draw/arms/POSE_fore.base      (its first shape is the cloth: the braid is seen on it as far as that goes, so a stroke that crosses the elbow lies on both)
    draw/arms/POSE_cuff.base

    python -m kirie.easel_twins RUN POSE --left     her left arm, once the right one is there ([left], see `left`)
    python -m kirie.easel_twins RUN POSE     -> POSE_upper, POSE_fore, POSE_cuff, HAND_palm (.txt and the rig's files) and arms/POSE/twins.json:
                                  {"strokes": {NAME: {"hang": [[x, y] * 12], "here": [[x, y] * 12], "on": ["upper", ..]}}, ..} in pixels of the master: where each stroke of the one goes on the other

Places are pixels of the paper (easel_whole.py)."""
import copy, json, re, sys, tomllib
import numpy as np
from scipy import ndimage as nd
from scipy.interpolate import CubicSpline
from . import easel_whole as tall
from .arms import _unit
from .draw import Layer, Shape
from .easel_trace import HAND, Traced

N = 12                                                                                  # points a stroke in twins.json
read = lambda f: [tall.parse(l) for l in f.read_text().splitlines() if l.strip()]
length = lambda P: np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]


def even(P, n):
    """n places along a line, evenly"""
    d = length(P); t = np.linspace(0, d[-1], n); return np.c_[np.interp(t, d, P[:, 0]), np.interp(t, d, P[:, 1])]


def alike(A, B, tries=48):
    """two closed shapes, N places on each: B's begin where they fit A's best when it is turned, moved and scaled"""
    area = lambda P: (P[:, 0] * np.roll(P[:, 1], -1) - P[:, 1] * np.roll(P[:, 0], -1)).sum(); B = B if area(A) * area(B) > 0 else B[::-1]; a = even(A, N + 1)[:N]; Q = even(B, tries * N + 1)[:-1]; z = lambda P: (P - P.mean(0)) @ [1, 1j]; u = z(a)
    return a, min((np.roll(Q, -i, 0)[::tries] for i in range(0, tries * N, N)), key=lambda q: float(np.abs(z(q) - (np.vdot(u, z(q)) / np.vdot(u, u).real) * u).sum()))


class Way:
    """a middle line: place <-> (share of its length, how far beside it)"""
    def __init__(self, P, soft=30.0):
        P = np.asarray(P, float); d = length(P); Q = CubicSpline(d, P)(np.linspace(0, d[-1], 1200)); far = 400.0; a, b = _unit(Q[0] - Q[25]), _unit(Q[-1] - Q[-25]); t = np.arange(far, 0, -1.0)[:, None]; self.long = float(length(Q)[-1]); Q = even(np.vstack([Q[0] + a * t, Q, Q[-1] + b * t[::-1]]), int(self.long + 2 * far)); s = soft / max(length(Q)[1], 1e-6)
        self.P = nd.gaussian_filter1d(Q, s, axis=0, mode="nearest"); T = np.gradient(self.P, axis=0); self.N = np.c_[-T[:, 1], T[:, 0]] / np.hypot(*T.T)[:, None]; self.s = (length(self.P) - far) / self.long; h = np.unwrap(np.arctan2(T[:, 1], T[:, 0])); self.tight = float(1 / max(np.abs(np.gradient(h, length(self.P))).max(), 1e-9))
    def of(self, X):
        i = np.hypot(X[:, None, 0] - self.P[None, :, 0], X[:, None, 1] - self.P[None, :, 1]).argmin(1); return self.s[i], ((X - self.P[i]) * self.N[i]).sum(1)
    def at(self, s, t): f = lambda A: np.c_[np.interp(s, self.s, A[:, 0]), np.interp(s, self.s, A[:, 1])]; return f(self.P) + f(self.N) * np.asarray(t)[:, None]


def wide(way, S):
    """how wide the braid is on both sides of its middle, by share of its length: the outermost places of its strokes"""
    X = np.vstack([s.curve(4.0)[0] for s in S]); s, t = way.of(X); c = np.linspace(.05, .95, 8); return c, np.array([[t[np.abs(s - v) < .09].min(), t[np.abs(s - v) < .09].max()] for v in c])


def lay(run, pose):
    B, H = Traced(run, pose), Traced(run, "hang"); q = B.side; T = tomllib.loads((B.dir / f"{pose}.twins.toml").read_text()); old = Layer("arm"); old.shapes = read(B.cast.run / f"draw/whole/arm_{q}.txt")      # (as the body sheet shows it: its ink is settled)
    a, b = Way(T["hang"]), Way(T["here"]); braid = [s for s in old.shapes if s.kind == "ink" and re.fullmatch(T["braid"], s.id)]; half = T.get("half"); c, w = wide(a, braid); print(f"{pose}: the braid is {a.long:.0f} long as it hangs, {b.long:.0f} here; its tightest bend here has a radius of {b.tight:.0f}, it is {-w[:, 0].mean():.0f} and {w[:, 1].mean():.0f} wide beside its middle")
    k = np.array(half, float) / np.array([-w[:, 0].mean(), w[:, 1].mean()]) if half else np.ones(2)
    def go(P): s, t = a.of(np.asarray(P, float)); return b.at(s, t * np.where(t < 0, k[0], k[1]))
    laid = [Shape(s.id, "ink", go(s.P), s.corner, s.color, (), list(s.width)) for s in braid]; out = {}
    for part in ("upper", "fore", "cuff"):
        L = out[f"{pose}_{part}"] = Layer(part); L.shapes = read(B.dir / f"{pose}_{part}.base"); cloth = L.shapes[0].id
        if part != "cuff": i = next((i for i, s in enumerate(L.shapes) if s.id.startswith("cuff")), len(L.shapes)); L.shapes[i:i] = [Shape(s.id, "ink", s.P, s.corner, s.color, (cloth,), s.width) for s in laid if part == "fore" or a.of(np.asarray(old[s.id].P))[0].min() < T["upto"]]      # (the upper arm's go on under the forearm)
    # the hand: turned with the forearm, about the wrist
    j = json.loads((B.cast.run / f"arms/hands/own_{q}/palm.json").read_text()); o = np.array([B.ox, 0.0]); W0, W1 = np.array(j["W"]) + o, B.J[q]["W"]; u, v = _unit(j["dir"]), _unit(B.J[q]["W"] - B.J[q]["E"]); t = np.arctan2(v[1], v[0]) - np.arctan2(u[1], u[0]) + np.radians(T.get("turn", 0)); R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]); hand = lambda P: W1 + (np.asarray(P, float) - W0) @ R.T
    L = out[f"{B.hand[q]}_palm"] = Layer("palm"); L.shapes = [copy.deepcopy(s) for s in H.arm_of(old)[1]]
    for s in L.shapes: s.P = hand(s.P) if len(s.P) else s.P
    # which place of the one is which place of the other
    pairs = {}
    def pair(n, A, C, on, loose=False): k = T.get("short", {}).get(n); A, C = A[:k], C[:k]; pairs[n] = dict(hang=np.round(A - o, 1).tolist(), here=np.round(C - o, 1).tolist(), on=on, **({"loose": True} if loose or re.fullmatch(T.get("loose", "-"), n) else {}))
    for s in braid: P = even(s.curve(2.0)[0], N); pair(s.id, P, go(P), [p.split("_")[-1] for p in out if out[p][s.id] is not None])
    for p, L in out.items():
        for s in L.shapes:
            m = old[s.id]
            if s.id in pairs or m is None or m.kind != s.kind or s.kind == "edge" or s.id == T.get("cloth", "sl"): continue
            if p.endswith("_palm"): P = even(m.curve(2.0)[0], N); C = hand(P)
            elif s.closed: P, C = alike(m.curve(2.0)[0], s.curve(2.0)[0])
            else: P, C = even(m.curve(2.0)[0], N), even(s.curve(2.0)[0], N)
            pair(s.id, P, C, [p.split("_")[-1]], s.closed and not p.endswith("_palm"))      # (where a closed shape begins is anybody's guess: it is no hold for a map)
    for n, l in T.get("line", {}).items(): P, C = (np.vstack([even(np.array(g, float), 6)[(i > 0):] for i, g in enumerate(l[x])]) for x in ("hang", "here")); pair(n, P, C, l["on"])      # (outlines in stretches: from one place that both have to the next)
    for p, L in out.items(): (B.dir / f"{p}.txt").write_text(L.text())
    made = Traced(run, pose).export(); far = T.get("joint", 0.0); W0, W1 = W0 + far * u, W1 + far * v
    for g in (f"{pose}/fore.json", f"{pose}/cuff.json", f"hands/{B.hand[q]}/palm.json"): z = json.loads((h := B.cast.run / "arms" / g).read_text()); z["W"] = np.round(W1 - o, 3).tolist(); h.write_text(json.dumps(z))
    f = B.cast.run / f"arms/{pose}/twins.json"; f.write_text(json.dumps(dict(strokes=pairs, hang=dict(W=(W0 - o).tolist(), dir=u.tolist()), here=dict(W=(W1 - o).tolist(), dir=v.tolist())), indent=1)); print(f"  {len(pairs)} strokes have their twin, {len(braid)} of them the braid's; {', '.join(made)}"); return pairs


def left(run, pose):
    """the same for her left arm: the design's sleeve turned over, with the strokes of the arm that hangs there. [left] of POSE.twins.toml: braid, a pattern; names: what a stroke of the right arm is called on the left one. Where its braid runs and where its outline lies as it hangs is found: the right arm turned over, laid on the left one
    -> draw/arms/POSE_PART_l (.base, .txt), POSE.left.json (hang, here: the braid's middle), arms/POSE/{upper,fore,cuff}_l and twins_l.json"""
    from .arms_braid import saved
    from .arms_free import onto
    from PIL import Image
    B = Traced(run, pose); T = tomllib.loads((B.dir / f"{pose}.twins.toml").read_text()); L = T["left"]; o = np.array([B.ox, 0.0]); c = B.cast; R_, A = (read(c.run / f"draw/whole/arm_{s}.txt") for s in "rl"); of = lambda S, n: next((s for s in S if s.id == n), None); names = L.get("names", {}); edge = lambda S: np.vstack([even(s.curve(2.0)[0], 500) for s in S if s.id in (T.get("cloth", "sl"), "cuff")]); a, b = edge(R_), edge(A); m = a[:, 0].min() + b[:, 0].max(); dy = b[:, 1].min() - a[:, 1].min(); over = lambda P: np.c_[m - np.asarray(P, float)[:, 0], np.asarray(P, float)[:, 1] + dy]; half = np.ptp(a[:, 0]); soft = lambda P: over(P) + onto(over(a), b, over(P), half, .3)
    braid = [s for s in A if s.kind == "ink" and re.fullmatch(L["braid"], s.id)]; hang = soft(T["hang"])
    for _ in range(3):
        w = Way(hang); g = np.linspace(0, 1, 10); q, t = w.of(np.vstack([s.curve(4.0)[0] for s in braid])); near = [t[np.abs(q - v) < .07] for v in g]; mid = np.array([(n.min() + n.max()) / 2 if len(n) > 20 else np.nan for n in near]); mid = np.interp(g, g[~np.isnan(mid)], mid[~np.isnan(mid)]); hang = w.at(g, nd.gaussian_filter1d(mid, .8, mode="nearest"))
    x = (json.loads((c.run / f"arms/{pose}/upper.json").read_text())["S"][0] + c.t["body"]["arm_l"]["joints"]["shoulder"][0] * Image.open(c.run / "master.png").size[0]) / 2 + B.ox
    turn = lambda P: np.c_[2 * x - np.asarray(P, float)[:, 0], np.asarray(P, float)[:, 1]]; here = turn(T["here"]); w0, w1 = Way(hang), Way(here); go = lambda P: w1.at(*w0.of(np.asarray(P, float))); laid = [Shape(s.id, "ink", go(s.P), s.corner, s.color, (), list(s.width)) for s in braid]; pairs = {}; out = {}
    pair = lambda n, P, C, on, loose=False: pairs.update({n: dict(hang=np.round(P - o, 1).tolist(), here=np.round(C - o, 1).tolist(), on=on, **({"loose": True} if loose else {}))})
    for part in ("upper", "fore", "cuff"):
        S = read(B.dir / f"{pose}_{part}.base")
        for s in S: s.P = turn(s.P) if len(s.P) else s.P
        base = Layer(part); base.shapes = list(S); (B.dir / f"{pose}_{part}_l.base").write_text(base.text()); cloth = S[0].id
        if part != "cuff": i = next((i for i, s in enumerate(S) if s.id.startswith("cuff")), len(S)); S[i:i] = [Shape(s.id, "ink", s.P, s.corner, s.color, (cloth,), s.width) for s in laid if part == "fore" or w0.of(np.asarray(of(A, s.id).P))[0].min() < T["upto"]]
        l = out[part] = Layer(part); l.shapes = S; (B.dir / f"{pose}_{part}_l.txt").write_text(l.text()); j = json.loads((c.run / f"arms/{pose}/{part}.json").read_text()); saved(B, c.run / f"arms/{pose}/{part}_l.png", S, **{k: (turn([np.array(j[k]) + o])[0] - o).tolist() for k in "SEW" if k in j}, **({"free": True} if j.get("free") else {}))
        for s in S:
            k = of(A, names.get(s.id, "-"))
            if k is None or s.closed or k.closed: continue
            P, C = even(k.curve(2.0)[0], N), even(s.curve(2.0)[0], N); Q = soft(even(of(R_, s.id).curve(2.0)[0], N)); P = P if np.hypot(*(P - Q).T).sum() < np.hypot(*(P[::-1] - Q).T).sum() else P[::-1]; pair(s.id, P, C, [part])
    for s in braid: P = even(s.curve(2.0)[0], N); pair(s.id, P, go(P), [p for p in ("upper", "fore") if out[p][s.id] is not None])
    for n, l in T.get("line", {}).items(): P, C = (np.vstack([even(np.array(g, float), 6)[(i > 0):] for i, g in enumerate(l[q])]) for q in ("hang", "here")); pair(n, soft(P), turn(C), l["on"])
    t = json.loads((c.run / f"arms/{pose}/twins.json").read_text()); W0 = soft([np.array(t["hang"]["W"]) + o])[0] - o; W1 = turn([np.array(t["here"]["W"]) + o])[0] - o; f = c.run / f"arms/{pose}/twins_l.json"; f.write_text(json.dumps(dict(strokes=pairs, hang=dict(W=W0.tolist(), dir=[-t["hang"]["dir"][0], t["hang"]["dir"][1]]), here=dict(W=W1.tolist(), dir=[-t["here"]["dir"][0], t["here"]["dir"][1]])), indent=1)); (B.dir / f"{pose}.left.json").write_text(json.dumps(dict(hang=np.round(hang, 1).tolist(), here=np.round(here, 1).tolist())))
    X = soft(a); from_ = lambda P, Q: float(np.percentile(np.hypot(*(P[:, None] - Q[None]).transpose(2, 0, 1)).min(1), 95)); print(f"{pose}, her left arm: {len(pairs)} strokes, {len(braid)} of them the braid's ({w0.long:.0f} long as it hangs, {w1.long:.0f} here); the right arm turned over lies on it to {from_(X, b):.0f} px"); return pairs


if __name__ == "__main__": lay(f"runs/{sys.argv[1]}" if "/" not in sys.argv[1] else sys.argv[1], sys.argv[2]) if "--left" not in sys.argv else left(f"runs/{sys.argv[1]}" if "/" not in sys.argv[1] else sys.argv[1], sys.argv[2])
