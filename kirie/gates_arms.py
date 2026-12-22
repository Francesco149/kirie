"""Gates on arms in other poses, on hands and on what they hold: on their files, and on the exported model (docs/GATES.md "On arms")."""
import itertools, json
import cv2
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from . import arms, arms_steps as steps, whole
from .gates import LIM
from .gates_model import strain, track
from .look import Shot
from .rig import cel

BX, BY, BZ = (f"ParamBodyAngle{c}" for c in "XYZ")
say = lambda p: json.dumps({k.removeprefix("Param"): round(v, 3) for k, v in p.items()}).replace('"', "")


def _wide(a, box, at, way):
    """how wide a cel is across a bone, at a place"""
    n = np.array([-way[1], way[0]]); c = (np.asarray(at) - box[:2]) / box[2]; u = np.arange(-1200, 1200); g = c + u[:, None] * n; on = nd.map_coordinates((a[..., 3] > 128).astype(np.uint8), g[:, ::-1].T, order=0) > 0; lab, _ = nd.label(on); i = np.flatnonzero(on); return float((lab == lab[i[np.abs(i - 1200).argmin()]]).sum()) * box[2] if len(i) else 0.0


def files(cast, f, info, R):
    """joint: does the arm fit her? hand: is it hers?"""
    poses, hands, _ = arms.load(cast); r = f["head"]["R"]; far = whole.parts(cast); own = {}
    for p in poses:
        if p.via and p is next(q for q in poses if q.via): _free(cast, f, p.via, info[p.key], hands, R)
        if p.free: _free(cast, f, p, info[p.key], hands, R); c, box = far[f"arm_{p.side}"]; a = cel(c, f"arm_{p.side}"); ys = np.flatnonzero(a[..., 3].any(1)); own.setdefault(p.side, (arms.ink_width(a) * box[2], arms.skin(a[int(ys[0] + .8 * np.ptp(ys)):]))); continue
        q = info[p.key]; S, E, W = (np.array(v) for v in q["hang"]); L = lambda a, b: float(np.hypot(*(np.subtract(a, b)))); up, fo, off = L(p.E, p.S) / L(E, S), L(p.W, p.E) / L(W, E), L(p.S, S) / r; u, v = arms._unit(p.E - p.S), arms._unit(p.W - p.E); a, b = _wide(p.upper.a, p.upper.box, p.E - .06 * L(p.E, p.S) * u, u), _wide(p.fore.a, p.fore.box, p.E + .06 * L(p.W, p.E) * v, v); wide = max(a, b) / max(min(a, b), 1)
        lo, hi = LIM["arm_bone"]; ok = lo <= up <= hi and lo <= fo <= hi and off <= LIM["arm_shoulder"] and wide <= LIM["arm_wide"]
        why = [w for w, bad in ((f"the upper arm is {up:.2f} of the hanging one's", not lo <= up <= hi), (f"the forearm is {fo:.2f} of the hanging one's", not lo <= fo <= hi), ("its shoulder is not at her shoulder", off > LIM["arm_shoulder"]), (f"upper arm and forearm are not equally wide at the elbow ({a:.0f} and {b:.0f})", wide > LIM["arm_wide"])) if bad]
        R.add("joint", p.key, [round(x, 2) for x in (up, fo, off, wide)], [lo, hi, LIM["arm_shoulder"], LIM["arm_wide"]], ok, note="; ".join(why))
        cuff = _wide(p.fore.a, p.fore.box, p.W - .05 * L(p.W, p.E) * v, v)
        for h in p.hands: k = hands[h].width / max(cuff, 1); R.add("joint", f"{p.key}+{h}", round(k, 2), LIM["cuff"], k <= LIM["cuff"], note="" if k <= LIM["cuff"] else "the hand is wider than the cuff it comes out of")
        if p.side not in own: c, box = far[f"arm_{p.side}"]; a = cel(c, f"arm_{p.side}"); ys = np.flatnonzero(a[..., 3].any(1)); own[p.side] = arms.ink_width(a) * box[2], arms.skin(a[int(ys[0] + .8 * np.ptp(ys)):])
    if not own: return
    ink, skin = next(iter(own.values()))
    for n, h in hands.items():
        if not any(n in p.hands for p in poses): continue
        size, line, tone = h.width / r, max(arms.ink_width(z.a) * z.box[2] for z in ((h.palm, h.fingers) if h.fingers and any(p.free for p in poses) else (h.palm,))) / ink, float(np.abs(arms.tones(h.palm.a) - skin).max(1).min()) if skin.any() and arms.skin(h.palm.a).any() else 0.0; (a, b), (c, d) = LIM["hand_size"], LIM["hand_line"]; c = LIM["free_line"] if any(p.free for p in poses) else c; why = [w for w, bad in (("another size than her hands", not a <= size <= b and not any(p.free for p in poses)), (f"its line is {line:.2f} times hers", not c <= line <= d), ("another skin", tone > LIM["hand_skin"])) if bad]
        R.add("hand", n, [round(size, 2), round(line, 2), round(tone)], [LIM["hand_size"], LIM["hand_line"], LIM["hand_skin"]], not why, note="; ".join(why))


def _tip(h):
    """a hand as it is drawn -> how long it is from the wrist to the farthest fingertip, in master pixels"""
    z = [np.stack(np.nonzero(p.a[..., 3] > 128)[::-1], 1) * p.box[2] + p.box[:2] for p in (h.palm, h.fingers) if p]; d = (np.concatenate(z) - h.W); return float(np.hypot(*d[(d @ h.dir) > 0].T).max())


def _free(cast, f, p, q, hands, R):
    """an arm without a round joint. joint: does it fit her? size: is it a full, soft hand in a wide cuff? The shares are those of a soft figure; [arm_size] in the character file has its own for another build"""
    S, E, W = (np.array(v) for v in q["hang"]); L = lambda a, b: float(np.hypot(*np.subtract(a, b))); r = f["head"]["R"]; long, off = (L(p.E, p.S) + L(p.W, p.E)) / (L(E, S) + L(W, E)), L(p.S, S) / r; lo, hi = LIM["arm_whole"]; fits = lo <= long <= hi; at = off <= LIM["arm_shoulder"]      # (where the elbow lies in a wide sleeve is anybody's guess; how long the whole arm is one sees)
    R.add("joint", p.key, [round(long, 2), round(off, 2)], [lo, hi, LIM["arm_shoulder"]], fits and at, note="" if fits and at else f"the arm is {long:.2f} of the hanging one's length" if not fits else "its shoulder is not at her shoulder")
    v = arms._unit(p.W - p.E); s = p.via or p if q.get("one") else p; w = arms._unit(s.W - s.E); cuff = max(_wide(s.fore.a, s.fore.box, s.W - .22 * r * w, w), _wide(s.cuff.a, s.cuff.box, s.W, w) if s.cuff else 0.0); tall = f["head"]["chin"] - f["head"]["crown"]; M = {**LIM["arm_size"], **(cast.t.get("arm_size") or {})}
    for h in p.hands:
        h = hands[h]; j = h.palm.j; wrist = float(j.get("wrist", .62 * h.width)); long = _tip(h); view = j.get("view", "grip"); got = dict(wrist=wrist / long, cuff=cuff / long); got |= dict(length=long / tall, palm=h.width / long) if view in ("palm", "back") else {}; words = dict(length="its length to her head's height", palm="the palm's width to the hand's length", wrist="the wrist's width to the hand's length", cuff="the cuff's width to the hand's length"); bad = [k for k, x in got.items() if not M[k][0] <= x <= M[k][1]]
        if view == "grip": bad = [k for k in bad if got[k] < M[k][0]]                      # (fingers that go round something look short: then everything else is wide beside them)
        R.add("size", f"{p.key}+{h.name}", [round(got[k], 2) for k in got], [M[k] for k in got], not bad, note="; ".join(f"{words[k]} is {got[k]:.2f}, not {M[k][0]} to {M[k][1]}" for k in bad)); k = wrist / max(cuff, 1); R.add("joint", f"{p.key}+{h.name}", round(k, 2), LIM["cuff"], k <= LIM["cuff"], note="" if k <= LIM["cuff"] else "the wrist is wider than the cuff it comes out of")


def rest(cast, m3, info, r, R):
    """the arm in its pose is the picture it was taken from: per cent of the pixels where the arm shows that have another colour there"""
    from PIL import Image
    L = [(n, q, 1) for n, q in info.items()]; v = next((q for q in info.values() if q.get("via") and not q.get("both") and q["side"] == "r"), None)
    if v and not v["via"].get("fade"): L.append((v["via"]["name"], dict(param=v["param"], free=True, hand="_", hands={"_": {k: v["via"][k] for k in ("palm", "fingers") if k in v["via"]}}, **{k: v["via"][k] for k in ("upper", "fore", "cuff")}), .5))      # (the drawing between, there where it is as it was drawn. One that is the hanging arm's own stroke by stroke has another braid than its design, on purpose: `twins` judges it)
    for n, q, at in L:
        f = cast.run / f"arms/design/{n.removesuffix('_l')}.png"
        if not q.get("free") or not f.exists() or n.endswith("_l") and info.get(n[:-2]): continue
        if q.get("one") and any(q["hand"] == z["hand"] for m_, z in info.items() if m_ != n) and cast.t["arms"][n].get("move"): continue      # (its hand was drawn for another pose: its design shows another one)
        j = json.loads(f.with_suffix(".json").read_text()); S = Shot(m3, [{q["param"]: at}]); both = [q] + [z for z in info.values() if z is not q and z.get("both") and z.get("both") == q.get("both")]; cloth = {q["upper"], q["fore"], q["cuff"], *_braid(q)} if q.get("one") else set(); mine = {i for z in both for i in _pieces(z)} - cloth; z = np.concatenate([S.points(0, i) for i in mine | cloth if i and S.op[0, S.ids.index(i)] > 0]); box = (*(z.min(0) - 5), *(z.max(0) + 5)); w = 700; seen = None
        odd = {z["hands"][z["hand"]].get(k) for k in ("thing", "straw", "front") for z in both if {"same", "is"} & (cast.t.get("things", {}).get(z["hands"][z["hand"]].get("thing_name")) or {}).keys()}      # (the same cup as in another picture has that one's colours, not this one's)
        for i, a in S.layers(0, box, w): k = a[..., 3]; seen, every = (np.zeros_like(k), np.zeros_like(k)) if seen is None else (seen, every); seen = np.maximum(seen * (1 - k), k * (i in mine - odd)); every = np.maximum(every * (1 - k), k * (i in mine or i in cloth))
        im = np.asarray(Image.open(f).convert("RGB").crop([int(round((box[i] - j["at"][i % 2]) / j["px"])) for i in range(4)]).resize(seen.shape[::-1], Image.BOX)).astype(float); mine_ = np.asarray(Image.fromarray(S.draw(0, box, w, smooth=2)).resize(seen.shape[::-1])); d = np.abs(ndi(mine_) - ndi(im)).max(-1); m = nd.binary_erosion(seen > .5, iterations=2); v = 100 * float((d[m] > 60).sum()) / max(int(nd.binary_erosion(every > .5, iterations=2).sum() if cloth else m.sum()), 1); ok = v <= LIM["arm_rest"]; R.add("rest", f"arm {n}", round(v, 2), LIM["arm_rest"], ok, note="" if ok else "per cent of the arm that are not what the design shows there")


ndi = lambda a: nd.gaussian_filter(np.asarray(a, float), (1.2, 1.2, 0))
def _braid(q): return [*(q["braid"][k] for k in ("upper", "fore")), *q["braid"].get("folds", [])] if "braid" in q else []
def _pieces(q): return [i for i in (q["upper"], q["fore"], q.get("cuff"), *_braid(q), *(v for h in q["hands"].values() for k, v in h.items() if k in arms.PIECES)) if i]


def _notch(S, k, ids, box, r, w=300):
    """how much of the sleeve is missing: holes in it, and clefts narrower than a fifth of half her face, in half face widths squared"""
    L = [a[..., 3] for _, a in S.layers(k, box, w, only=set(ids))]; m = np.pad(np.max(L, 0) > .5, 40); q = (box[2] - box[0]) / w / r; n = max(1, int(.10 / q)); y, x = np.ogrid[-n:n + 1, -n:n + 1]; full = nd.binary_closing(m, x * x + y * y <= n * n); return float((nd.binary_fill_holes(full) & ~m).sum()) * q * q


def _folded(S, k, id, D, j, over=None):
    """the share of a mesh that lies on its face; of what the forearm over it leaves to be seen"""
    T = S.T[S.ids.index(id)]; f = lambda P: (lambda a, b, c: (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1]))(*(P[T[:, i]] for i in range(3))); a, b = f(D.points(j, id)), f(S.points(k, id))
    if over: P = S.points(k, id); c = P[T].mean(1); z = np.r_[P, S.points(k, over)]; box = (*(z.min(0) - 20), *(z.max(0) + 20)); w = 260; A = S.layers(k, box, w, only={over}); m = A[0][1][..., 3]; i = ((c - box[:2]) * w / (box[2] - box[0])).astype(int); a = a * (m[i[:, 1].clip(0, m.shape[0] - 1), i[:, 0].clip(0, w - 1)] < .5); total = np.abs(f(D.points(j, id))).sum(); return float(np.abs(a)[a * b < 0].sum() / max(total, 1e-9))
    return float(np.abs(a)[a * b < 0].sum() / max(np.abs(a).sum(), 1e-9))


def shape(cast, m3, info, r, R):
    """the one sleeve of all poses has the outline that each pose's own drawing has: how far they are apart, the cuff left out"""
    for p in arms.load(cast)[0]:
        q = info[p.key]
        if not q.get("one"): continue
        S = Shot(m3, [{q["param"]: 1}]); z = np.concatenate([S.points(0, q[k]) for k in ("upper", "fore")]); m = .2 * r; box = (*(z.min(0) - m), *(z.max(0) + m)); w = 400; k = w / (box[2] - box[0]); own = np.zeros((int(round((box[3] - box[1]) * k)), w), np.float32); E, W = np.array(p.E), np.array(q["W"])
        for i, c in enumerate((p.upper, p.fore)):
            a = cv2.warpAffine(c.a[..., 3].astype(np.float32) / 255, np.float32([[c.box[2] * k, 0, (c.box[0] - box[0]) * k], [0, c.box[2] * k, (c.box[1] - box[1]) * k]]), own.shape[::-1], flags=cv2.INTER_AREA); own = np.maximum(own, a)
        e = own > .5; e &= ~nd.binary_erosion(e); ys, xs = np.nonzero(e); a, b = np.c_[xs, ys] / k + box[:2], _edge(S, 0, (q["upper"], q["fore"]), box, w); a, b = (x[(x - E) @ (W - E) / ((W - E) @ (W - E)) < .7] for x in (a, b)); d = _apart(a, b) / r; lim = LIM["arm_shape"]; R.add("rest", f"arm {p.key} outline", round(d, 3), lim, d <= lim, note="" if d <= lim else "the sleeve is this many half face widths from the outline this pose was drawn with")


def bends(m3, info, r, R):
    """an arm that bends by one field: no hole and no cleft opens in it, and it does not fold over itself. In the reach of its pose, and on its way there (where it has more to do, for a few frames)"""
    for n, q in info.items():
        if not q.get("free"): continue
        k = q["param"]; near = poses_of(q); at = q.get("at", .5); end = q["via"]["at"][0] if q.get("via") else .5; way = [{k: at + (1 - at) * v} for v in (.0025, .2, .44, .72)]; S = Shot(m3, [{k: 1}, *near, *way]); ids = (q["upper"], q["fore"]); size = lambda S, i, ids: (lambda z: (*(z.min(0) - 20), *(z.max(0) + 20)))(np.concatenate([S.points(i, x) for x in ids])); base = _notch(S, 0, ids, size(S, 0, ids), r); H = [_notch(S, i, ids, size(S, i, ids), r) - base for i in range(1, S.n)]; F = [max(_folded(S, i, x, S, 0, over=ids[1] if x == ids[0] else None) for x in ids) for i in range(1, S.n)]; go = [{k: max(end * v, arms.WAKE + .002)} for v in (.1, .3, .5, .7, .9, .9975)]; G = Shot(m3, [{}, *go]); g0 = _notch(G, 1, q["go"], size(G, 1, q["go"]), r); Hg = [_notch(G, i, q["go"], size(G, i, q["go"]), r) - g0 for i in range(1, G.n)]; Fg = [max(_folded(G, i, x, G, 0) for x in q["go"]) for i in range(1, G.n)]; a = len(near); P = [*near, *way, *go]
        if v := q.get("via"):
            mid = [{k: v["at"][0] + (v["at"][1] - v["at"][0]) * x} for x in ((.5 - v["at"][0]) / (v["at"][1] - v["at"][0]), .01, .25, .75, .99)]; M = Shot(m3, mid); m0 = _notch(M, 0, (v["upper"], v["fore"]), size(M, 0, (v["upper"], v["fore"])), r); P += mid[1:]; Hg += [_notch(M, i, (v["upper"], v["fore"]), size(M, i, (v["upper"], v["fore"])), r) - m0 for i in range(1, M.n)]; Fg += [max(_folded(M, i, x, M, 0, over=v["fore"] if x == v["upper"] else None) for x in (v["upper"], v["fore"])) for i in range(1, M.n)]
        H, F = H + Hg, F + Fg; i = int(np.argmax(H)); ok = H[i] <= LIM["arm_hole"]; R.add("hole", f"arm {n}", round(max(H[i], 0.0), 3), LIM["arm_hole"], ok, note="" if ok else f"the sleeve opens at {say(P[i])}, in half face widths squared")
        i, j = int(np.argmax(F[:a])), a + int(np.argmax(F[a:])); lim = LIM["arm_fold"]; ok = F[i] <= lim[0] and F[j] <= lim[1]; R.add("elbow", n, [round(F[i], 3), round(F[j], 3)], lim, ok, note="" if ok else f"this share of the cloth lies on its face at {say(P[i if F[i] > lim[0] else j])}")


def passed_on(cast, m3, info, r, R):
    """one thing in two poses: on the way from the one hand to the other it is there all the time, and stays where it is when the drawing changes"""
    things = cast.t.get("things", {}); who = lambda q: (lambda t: t and (things.get(t, {}).get("is") or things.get(t, {}).get("same", t)))(q["hands"][q["hand"]].get("thing_name"))
    for a, b in itertools.combinations([n for n, q in info.items() if not q.get("both") and q.get("free")], 2):
        p, q = info[a], info[b]
        if p["side"] != q["side"] or not who(p) or who(p) != who(q): continue
        V = (0, .1, .2, .3, .4, .4989, .5011, .6, .7, .8, .9, 1); S = Shot(m3, [{p["param"]: 1 - v, q["param"]: v} for v in V]); D = Shot(m3, [{p["param"]: 1}, {q["param"]: 1}]); T = [x["hands"][x["hand"]]["thing"] for x in (p, q)]; own = [_size(D, i, t) for i, t in enumerate(T)]; seen = [max(float(S.op[k, S.ids.index(t)]) * _size(S, k, t) / o for t, o in zip(T, own)) for k in range(S.n)]; op = min(seen); at = []
        for i, (x, t, k) in enumerate(zip((p, q), T, (5, 6))): g = np.array(x["hands"][x["hand"]]["grip"]); tr, w = _hold(D.points(i, t), D.T[D.ids.index(t)], g); at.append(w @ S.points(k, t)[tr])
        straws(S, D, (p, q), (5, 6), f"{a}+{b}", r, R); d = float(np.hypot(*(at[0] - at[1]))) / r; ok = op >= LIM["same"][0] and max(seen) <= 2 - LIM["same"][0] and d <= LIM["same"][1]; R.add("switch", f"{a}+{b} {who(p)}", [round(op, 2), round(d, 3)], LIM["same"], ok, note="" if ok else "what she holds is gone or smaller on the way" if op < LIM["same"][0] else "what she holds swells on the way" if max(seen) > 2 - LIM["same"][0] else "what she holds jumps from the one hand to the other by this many half face widths")


def straws(S, D, L, at, name, r, R):
    """a straw that is a piece of its own: where its open end is when the hands change, and where it stands in the lid all the time"""
    o = [q["hands"][q["hand"]] for q in L]
    if not all("straw" in x for x in o): return
    P = lambda k, i, id, p: (lambda t, w: w @ S.points(k, id)[t])(*_hold(D.points(i, id), D.T[D.ids.index(id)], np.array(p))); a, b = (P(k, i, x["straw"], x["straw_at"][1]) for i, (x, k) in enumerate(zip(o, at))); jump = float(np.hypot(*(a - b))) / r; off = max(float(np.hypot(*(P(k, i, x["straw"], x["straw_at"][0]) - P(k, i, x["thing"], x["straw_at"][0])))) / r for i, x in enumerate(o) for k in range(S.n) if S.op[k, S.ids.index(x["straw"])] > .5); lim = LIM["straw"]; ok = jump <= lim[0] and off <= lim[1]
    R.add("switch", f"{name} straw", [round(jump, 3), round(off, 3)], lim, ok, note="" if ok else "the straw's end jumps when the hands change, by this many half face widths" if jump > lim[0] else "the straw leaves the hole it stands in, by this many half face widths")


def turned(m3, info, R):
    """a hand that turns over is seen from its edge on every way that goes from the back of a hand to its palm: for this share of the switch"""
    for n, q in info.items():
        t = q["hands"][q["hand"]].get("turn")
        if not t: continue
        s = q["side"]; V = np.round(np.arange(0, 1.0001, .01), 4)
        for name, at in [(n, lambda v: {q["param"]: v}), *((f"{o}+{n}", lambda v, o=o: {info[o]["param"]: 1 - v, q["param"]: v}) for o in info if o != n and info[o]["side"] == s and not info[o].get("both"))]:
            S = Shot(m3, [at(float(v)) for v in V]); seen = [float((S.op[:, S.ids.index(i)] > .5).mean()) for i in (t, q["hands"][q["hand"]]["palm"])]; lim = LIM["turned"]; ok = lim[0] <= seen[0] <= lim[1] and seen[1] > .05; R.add("switch", f"{name} turns over", round(seen[0], 2), lim, ok, note="" if ok else "the hand turns from its back to its palm in one frame: its edge is seen for this share of the way" if seen[0] < lim[0] else "the hand is seen from its edge for too long")


def _size(S, k, id): P, T = S.points(k, id), S.T[S.ids.index(id)]; u, v = P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]; return float(np.sqrt(np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]).sum() / 2))


def meet(m3, info, r, R):
    """where one hand takes over from another, the two have to be of a size and point one way: seen for one frame, that is a hand that turns, not a hand that is swapped"""
    J = [(n, at, c, s) for s in "rl" if any(q.get("free") for q in info.values() if q["side"] == s) for n, at, C in ways(info, s) for c in sorted({*C, *hand_cuts(info, n)}) if not ((h := info.get(n, {}).get("behind")) and h["fade"][0] <= c <= h["fade"][1])]      # (behind her nobody sees a hand change: `fetched`)
    if not J: return
    S = Shot(m3, [at(c + e) for _, at, c, _ in J for e in (-.0015, .0015)] + [{}] + [{q["param"]: 1} for q in info.values()]); home = 2 * len(J); w = 300; hold = {}
    for i, q in enumerate(info.values()):
        a, b = np.array(q["hang"][1]), np.array(q["hang"][2]); P0, T = S.points(home, q["go"][1]), S.T[S.ids.index(q["go"][1])]; hold[q["go"][0]] = (q["go"][1], *_hold(P0, T, b), None, T[(P0[T].mean(1) - b) @ arms._unit(b - a) > .05 * r]); o = q["hands"][q["hand"]]; hold[q["upper"]] = (q["fore"], *_hold(S.points(home + 1 + i, q["fore"]), S.T[S.ids.index(q["fore"])], np.array(q["W"])), [o[x] for x in ("palm", "turn", "fingers") if x in o] + on_the_way(q), None)
        if v := q.get("via"): hold[v["upper"]] = (v["fore"], *v["joints"]["W"], [v[x] for x in ("palm", "fingers") if x in v] + on_the_way(q) + ([o[x] for x in ("palm", "turn", "fingers") if x in o] if q.get("one") else []), None)      # (one sleeve: whichever hand is on it)
    def hand(k, s):
        on = next((u for q in info.values() if q["side"] == s for _, _, _, u, *_ in stages(q) if S.op[k, S.ids.index(u)] > .5), None)
        if on is None: return 0.0, .01, np.zeros((1, 2))
        id, t, u, ids, T = hold[on]; c = np.array(u) @ S.points(k, id)[t]; box = (*(c - 2 * r), *(c + 2 * r)); L = [a[..., 3] for _, a in S.layers(k, box, w, only=set(ids or [id]))]; m = np.max(L, 0) > .5 if L else np.zeros((w, w), bool)
        if T is not None: h = np.zeros(m.shape, np.uint8); [cv2.fillConvexPoly(h, np.round((x - box[:2]) * w / (4 * r) * 16).astype(np.int32), 1, cv2.LINE_8, 4) for x in S.points(k, id)[T]]; m &= h > 0
        ys, xs = np.nonzero(m)
        if not len(xs): return 0.0, .01, np.zeros((1, 2))                                  # (no hand at all: far too small)
        Z = np.c_[xs, ys] * 4 * r / w + box[:2]; return arms.ang(Z.mean(0) - c), float(np.sqrt(len(Z))), (Z - c)[::7]
    done, lies = {}, {}
    for i, (n, _, c, s) in enumerate(J): (a, x, A), (b, y, B) = hand(2 * i, s), hand(2 * i + 1, s); done.setdefault(n, []).append((abs(arms.wrap(b - a)), max(x, y) / min(x, y))); step = c in hand_cuts(info, n); step and lies.setdefault(n, []).append((_beside(A, B) / r, c))
    for n, L in done.items(): d, z = (max(v) for v in zip(*L)); lim = LIM["hands_meet"]; top = lim[0]["+" in n]; ok = d <= top and z <= lim[1]; R.add("switch", f"{n} hands", [round(d), round(z, 2)], [top, lim[1]], ok, note="" if ok else "the hand that comes points elsewhere than the one that goes, by this many degrees" if d > top else "the one hand is larger than the other by this")
    for n, L in lies.items(): d, c = max(L); lim = LIM["hands_lie"]; ok = d <= lim; R.add("switch", f"{n} hands in steps", round(d, 3), lim, ok, note="" if ok else f"the hand that comes at {c:.2f} has another outline than the one that goes, by this many half face widths")


def _beside(A, B):
    """two shapes as places in them: how far what only the one covers lies from the other, nineteen in twenty of it nearer than this"""
    return float(max(np.percentile(cKDTree(b).query(a)[0], 95) for a, b in ((A, B), (B, A))))


def twins(cast, m3, info, r, R):
    """the drawing between fades in over the hanging arm: all the while its strokes lie on that one's own, or one sees two sleeves. How far apart nineteen in twenty places are, in half face widths"""
    for n, q in info.items():
        v = q.get("via") or {}; f = cast.run / f"arms/{v.get('name')}/twins.json"
        if "fade" not in v or not f.exists(): continue
        a, b = v["fade"]; k = q["param"]; P = [{}, {k: .5}, *({k: a + (b - a) * x} for x in (.02, .3, .7, .98))]; S = Shot(m3, P); T = {i: S.T[S.ids.index(i)] for i in (*q["go"], v["upper"], v["fore"])}; J = []
        if q.get("both"): continue                                                          # (at .5 it is on its way to the thing: the same drawing, judged in the other poses)
        for s in json.loads(f.read_text())["strokes"].values():
            if s.get("loose") or not {"upper", "fore"} & set(s["on"]): continue
            for x, y in zip(s["hang"][::2], s["here"][::2]):
                g = max(((i, *_hold(S.points(0, i), T[i], np.array(x))) for i in q["go"]), key=lambda z: z[2].min()); h = max(((i, *_hold(S.points(1, i), T[i], np.array(y))) for i in (v["upper"], v["fore"])), key=lambda z: z[2].min())
                if min(g[2].min(), h[2].min()) > -.2: J.append((g, h))
        d, i = max((float(np.percentile([np.hypot(*(g[2] @ S.points(i, g[0])[g[1]] - h[2] @ S.points(i, h[0])[h[1]])) for g, h in J], 95)) / r, i) for i in range(2, S.n)); j = 4; e, c = (w @ S.points(j, v["fore"])[t] for t, w in (v["joints"][x] for x in "EW")); z = np.concatenate([S.points(j, x) for x in (*q["go"], v["upper"], v["fore"])]); box = (*(z.min(0) - 20), *(z.max(0) + 20)); g, h = (x[(x - c) @ arms._unit(c - e) < -.25 * r] for x in (_edge(S, j, G, box, 600) for G in (q["go"], (v["upper"], v["fore"])))); o = _apart(g, h) / r; lim = LIM["twins"]; ok = d <= lim[0] and o <= lim[1]      # (places on the two meshes, and the outlines of what is painted on them, up to the cuff)
        R.add("switch", f"{n} twins", [round(d, 3), round(o, 3)], lim, ok, note="" if ok else f"the sleeve that comes in lies this many half face widths beside the hanging one at {say(P[i if d > lim[0] else j])}: one sees two")


def cuffs(m3, info, r, R):
    """a wrist comes out of its cuff and nowhere else: skin beside the rim, further up the arm than the rim itself, in half face widths squared, more than the drawing has"""
    for n, q in info.items():
        if not q.get("free"): continue
        k = q["param"]; at = q.get("at", .5); P = [{k: 1}, *poses_of(q), *({k: v} for v in (at + .002, at + .06, at + .15, at + .25)), *({k: 1, f"ParamHand{q['side'].upper()}": v} for v in (10, -10)), *({k: 1, f"ParamArm{q.get('lead', q['side'].upper())}Y": v} for v in (.25, .5, .75))]; S = Shot(m3, P); o = q["hands"][q["hand"]]; ids = (q["fore"], q["fore"]); J = [_hold(S.points(0, q["fore"]), S.T[S.ids.index(q["fore"])], np.array(q[x])) for x in "EW"]; A = []
        for i in range(S.n):
            e, c = (w @ S.points(i, q["fore"])[t] for t, w in J); u = arms._unit(c - e); box = (*(c - .9 * r), *(c + .9 * r)); w = 240; over = np.zeros((w, w)); skin = np.zeros((w, w))
            for id, a in S.layers(i, box, w): a = a[:w, :w, 3]; skin = skin * (1 - a) if id not in (o["palm"], o.get("turn"), *on_the_way(q)) else np.maximum(skin * (1 - a), a)
            ys, xs = np.nonzero(skin > .5); t = (np.c_[xs, ys] * 1.8 * r / w + box[:2] - c) @ u; A.append(float((t < -.06 * r).sum()) * (1.8 / w) ** 2)
        i = int(np.argmax(A)); v = A[i] - A[0]; ok = v <= LIM["cuff_skin"]; R.add("cuff", f"arm {n}", round(v, 4), LIM["cuff_skin"], ok, note="" if ok else f"her wrist looks out beside its cuff at {say(P[i])}")


def seamless(m3, info, r, R, steps=30, w=420, each=None):
    """what a viewer sees change in an arm that moves: on every way, in steps as fine as the frames of half a second, the picture of one step carried to the next by the meshes it is made of (and by dense flow, for what little they do not carry), against the picture that is there: per cent of the sleeve, and of the hand, that has another colour. An arm that only moves has nothing left; one step that has is a drawing that changes. What she holds does not count (`switch`)
    each: a list that gets (way, value of the step, sleeve, hand) of every step in which anything is left"""
    import copy
    V = (np.arange(steps + 1) + .37) / (steps + 1); V[0], V[-1] = 0, 1; BG = np.array([203, 197, 188], np.float32); flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); home = Shot(m3, [{}]); past = {}
    for q in info.values():                                                               # (the hand of the hanging arm is one picture with its sleeve)
        a, b = np.array(q["hang"][1]), np.array(q["hang"][2]); id = q["go"][1]; T = home.T[home.ids.index(id)]; past[id] = T[(home.points(0, id)[T].mean(1) - b) @ arms._unit(b - a) > -.02 * r]
    for s in "rl":
        L = ways(info, s)
        if not L: continue
        mine = [q for q in info.values() if q["side"] == s]; cloth = {x for q in mine for _, _, _, u, f, _ in stages(q) for x in (u, f)} | {x for q in mine for x in (q.get("cuff"), (q.get("via") or {}).get("cuff"), *_braid(q)) if x}; hands = {x for q in mine for o in (*q["hands"].values(), q.get("via") or {}) for x in (o.get("palm"), o.get("turn"), o.get("fingers")) if x} | {x for q in mine for x in on_the_way(q)}; things = {o[x] for q in info.values() for o in q["hands"].values() for x in ("thing", "straw", "front", "swing") if x in o}; S = Shot(m3, [at(float(v)) for _, at, _ in L for v in V]); n = len(V); D = [S.ids.index(x) for x in sorted(cloth | hands)]; C, G = copy.copy(S), copy.copy(S); C.P = np.concatenate([S.P[1:], S.P[-1:]]); G.P = np.concatenate([S.P[:1], S.P[:-1]])      # (the step before, its meshes where the next step has them; and the other way round: where drawings change one of the two may be on a way of its own)
        def look(X, k, box):
            c = np.zeros((int(round((box[3] - box[1]) * w / (box[2] - box[0]))), w, 4), np.float32); on = np.zeros(c.shape[:2], np.uint8)      # 1 sleeve, 2 hand, 3 what she holds
            for id, a in X.layers(k, box, w, only=cloth | hands | things):
                al = a[..., 3]; c = c * (1 - al[..., None]) + a; on[al > .5] = 1 if id in cloth else 2 if id in hands else 3
                if id in past: h = np.zeros(on.shape, np.uint8); [cv2.fillConvexPoly(h, np.round((t - box[:2]) * w / (box[2] - box[0]) * 16).astype(np.int32), 1, cv2.LINE_8, 4) for t in X.points(k, id)[past[id]]]; on[(h > 0) & (al > .5)] = 2
            return c[..., :3] * 255 + (1 - c[..., 3:]) * BG, on
        for i, (name, *_) in enumerate(L):
            worst = {1: (0.0, 0), 2: (0.0, 0)}
            for k in range(i * n, (i + 1) * n - 1):
                if np.abs(S.op[k, D] - S.op[k + 1, D]).max() < .002: continue             # (the same meshes: whatever is seen to change is their motion)
                if not any(S.op[k + d, x] > .5 for d in (0, 1) for x in D): continue
                got = {1: 1e9, 2: 1e9}
                for X, Y, i0, i1 in ((C, S, k, k + 1), (G, S, k + 1, k)):
                    P = np.concatenate([Z.points(i_, S.ids[x]) for Z, i_ in ((X, i0), (Y, i1)) for x in D if Z.op[i_, x] > .01]); box = (*(P.min(0) - .15 * r), *(P.max(0) + .15 * r)); (a, on), (b, on2) = look(X, i0, box), look(Y, i1, box); g = [cv2.cvtColor(x.clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY) for x in (b, a)]; f = flow.calc(*g, None); yy, xx = np.mgrid[:a.shape[0], :a.shape[1]].astype(np.float32); far = .06 * r * w / (box[2] - box[0]); f *= np.minimum(1, far / np.maximum(np.hypot(f[..., 0], f[..., 1]), 1e-6))[..., None]; to = lambda x, how: cv2.remap(x, xx + f[..., 0], yy + f[..., 1], how, borderMode=cv2.BORDER_REPLICATE)
                    d = np.abs(ndi(to(a, cv2.INTER_LINEAR)) - ndi(b)).max(-1) > 40; on = to(on, cv2.INTER_NEAREST); held = (on == 3) | (on2 == 3); hand = ((on == 2) | (on2 == 2)) & ~held; sleeve = ((on == 1) | (on2 == 1)) & ~held & ~hand; got = {z: min(got[z], 100 * float((d & q_).sum()) / max(q_.sum(), 1)) for z, q_ in ((1, sleeve), (2, hand))}
                if S.op[k, S.ids.index(mine[0]["own"])] > .5: continue      # (the copy that takes the hanging arm's place: `switch` begins)
                if (h := info.get(name, {}).get("behind")) and h["fade"][0] - .03 <= V[k - i * n] <= h["fade"][1] + .03: got[2] = 0.0      # (behind her, where `fetched` sees to it that nobody sees the hand change)
                for z in worst: worst[z] = max(worst[z], (got[z], k))
                if each is not None: each.append((name, round(float(V[k - i * n]), 3), round(got[1], 1), round(got[2], 1)))
            for z, part in ((1, "sleeve"), (2, "hand")): v, k = worst[z]; lim = LIM["seamless"][z - 1]; ok = v <= lim; R.add("seamless", f"{name} {part}", round(v, 1), lim, ok, note="" if ok else f"per cent of the {part} that is another drawing from one frame to the next at {say(L[i][1](round(float(V[k - i * n]), 3)))}")


def fold(m3, info, r, R):
    """a sleeve that turns away, not a hose bent round a corner: in the pose the braid runs straight along the forearm, its loops as large as on the hanging arm, and the upper arm has turned its own to the back.
    Four numbers: degrees between braid and forearm; degrees by which any piece of it leaves its own line; how large its loops are, the smallest and the largest, against the hanging arm's; how much of the braid's ink that the upper arm shows in the drawing between is still there. (A pose of both arms: the braid lies as in its design (`lean`), its loops are as short as they are meant to be (`size`), and the upper arm keeps its own (`stays`))"""
    for n, q in info.items():
        if "braid" not in q: continue
        b = q["braid"]; C = b["across"]; k = q["param"]; S = Shot(m3, [{k: 1}, {k: .5}]); J = [_hold(S.points(0, q["fore"]), S.T[S.ids.index(q["fore"])], np.array(q[x])) for x in "EW"]; e, c = (w @ S.points(0, q["fore"])[t] for t, w in J); u = arms._unit(e - c); w = 700; got = []
        def look(i): P = np.concatenate([S.points(i, q[x]) for x in ("upper", "fore")]); box = (*(P.min(0) - 20), *(P.max(0) + 20)); return box, w / (box[2] - box[0]), {id: a[..., 3] for id, a in S.layers(i, box, w, only={q["upper"], q["fore"], b["upper"], b["fore"]})}
        def ink(i, line=None):
            """what of the braid is seen on the upper arm: beside the forearm and not on the line that the forearm's goes on along"""
            box, f, L = look(i); m = L.get(b["upper"], np.zeros((1, 1))) * (1 - L[q["fore"]])
            if line is not None: a, d = line; y, x = np.mgrid[:m.shape[0], :m.shape[1]]; X = np.stack([x, y], -1) / f + box[:2] - a; m = m * ((np.abs(X @ [-d[1], d[0]]) > 1.15 * b["half"]) | (X @ d < 0))
            return float(m.sum()) / f ** 2
        box, f, L = look(0); P = S.points(0, b["fore"]).reshape(-1, C, 2); M = P[:, C // 2]; on = np.max([L[q["fore"]], L[q["upper"]]], 0) > .5; g = ((M - box[:2]) * f).astype(int); ok = (g >= 0).all(1) & (g[:, 0] < on.shape[1]) & (g[:, 1] < on.shape[0]); ok[ok] = on[g[ok, 1], g[ok, 0]]; last = int(np.argmin(ok)) if not ok[1:].all() and ok[1] else len(ok) - 1; last = last if last else int(1 + np.argmin(ok[1:])); V = M[1:last]; z = max(2, round(200 / b["step"]))
        if len(V) < z + 2: R.add("fold", n, None, LIM["fold"], False, note="no braid is seen on the forearm"); continue
        d = arms._unit(V[-1] - V[0]); off = abs(arms.wrap(arms.ang(d) - arms.ang(u) - b.get("lean", 0.0))); D = V[z:] - V[:-z]; bent = max(abs(arms.wrap(arms.ang(x) - arms.ang(d))) for x in D); size = np.hypot(*D.T) / (z * b["step"]) / b["loop"] / b.get("size", 1.0); left = ink(0, (V[0], d)) / max(ink(1), 1.0) if not b.get("stays") else 0.0; lim = LIM["fold"]; bad = [t for t, x in (("the braid does not run along the forearm, by so many degrees", off > lim[0]), ("the braid is bent like a hose, by so many degrees", bent > lim[1]), ("its loops are not as large as on the hanging arm", size.min() < lim[2][0] or size.max() > lim[2][1]), ("the upper arm still shows its braid", left > lim[3])) if x]
        R.add("fold", n, [round(float(off), 1), round(float(bent), 1), round(float(size.min()), 2), round(float(size.max()), 2), round(left, 3)], lim, not bad, note="; ".join(bad))


def behind(m3, info, down, r, R):
    """no cloth on the front of a hand beyond the cuff's near rim: the cuff's side corners lie behind it. With the hand turned to either side, in every pose, on the way and hanging, in half face widths squared"""
    J = []                                                                                  # (name, forearm, hand, poses, elbow and wrist as weights on its mesh, or where they are and in which pose)
    for n, q in info.items():
        if not q.get("free"): continue
        C = q["side"].upper(); o = q["hands"][q["hand"]]; k = q["param"]; at = q.get("at", .5); J.append((n, q["fore"], list(dict.fromkeys([*(o[x] for x in ("palm", "turn") if x in o), *on_the_way(q)])), [{k: 1}, *({k: v, f"ParamHand{C}": h, f"ParamArm{C}B": b} for v in (1, *((at + .03, at + .15) if at < .8 else (at - .15, at + .04))) for h, b in ((-10, 0), (10, 0), (5, 8), (-5, -8)))], None, (q["E"], q["W"], {k: 1})))
        if v := q.get("via"): J.append((f"{n} {v['name']}", v["fore"], [v["palm"]], [{k: .5, f"ParamHand{C}": h} for h in (-10, 0, 10)], [v["joints"][x] for x in "EW"], None))
    for s, q in down.items():
        for h, o in q["hands"].items():
            if "E" in q and h != q["hand"]: J += [(f"hanging {x}", q["fore"], [q["hands"][x]["palm"]], [{o["param"]: v, f"ParamHand{s.upper()}": y} for y in (0, -10, 10)], None, (q["E"], q["W"], {o["param"]: v})) for x, v in ((h, 1), (q["hand"], .3))]
    w = 420
    for name, fore, hand, P, J_, where in J:
        if J_ is None: B = Shot(m3, [where[2]]); J_ = [_hold(B.points(0, fore), B.T[B.ids.index(fore)], np.array(p, float)) for p in where[:2]]
        S = Shot(m3, P); worst = (0.0, 0)
        for k in range(S.n):
            if S.op[k, S.ids.index(fore)] < .5: continue
            a, c = (np.array(u) @ S.points(k, fore)[t] for t, u in J_); v = arms._unit(c - a); box = (*(c - 1.1 * r), *(c + 1.1 * r)); f = w / (2.2 * r); L = {id: x[..., 3] > .5 for id, x in S.layers(k, box, w, only={fore, *hand})}
            if fore not in L or len(L) < 2: continue
            m = L[fore]; z = np.zeros((w, w), np.uint8); [cv2.fillPoly(z, [h.round().astype(np.int32)], 1) for h in arms.horns(m, np.array([w / 2, w / 2]), v)]; h = np.any([x for id, x in L.items() if id != fore], 0); worst = max(worst, (float((h & m & (z > 0)).sum()) / (r * f) ** 2, k))
        lim = LIM["cuff_front"]; ok = worst[0] <= lim; R.add("cuff", f"{name} front", round(worst[0], 4), lim, ok, note="" if ok else f"the cuff's corner lies on the front of the hand at {say(P[worst[1]])}")


class Look:
    """one Shot of many poses, the first of them the pose as it is drawn"""
    def __init__(self, m3, q, P): self.q = q; self.P = [{q["param"]: 1}, *P]; self.S = Shot(m3, self.P); self.k = {id: i for i, id in enumerate(self.S.ids)}
    def on(self, k, id): return float(self.S.op[k, self.k[id]])


def _edge(S, k, ids, box, w=360):
    """the outline of some meshes together, in master pixels"""
    L = [a[..., 3] for _, a in S.layers(k, box, w, only=set(ids))]
    if not L: return None
    m = np.max(L, 0) > .5; e = m & ~nd.binary_erosion(m); ys, xs = np.nonzero(e); return np.c_[xs, ys] * (box[2] - box[0]) / w + box[:2]


def _apart(a, b):
    """how far two outlines are from each other: nine tenths of either lie nearer to the other than this"""
    return 1e9 if a is None or b is None or not len(a) or not len(b) else float(max(np.percentile(cKDTree(b).query(a)[0], 90), np.percentile(cKDTree(a).query(b)[0], 90)))


def _hold(P, T, p):
    """the triangle that holds a point, or lies nearest to it, and its weights"""
    a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]; D = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1]); v = ((p[0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (p[1] - a[:, 1])) / D; q = ((b[:, 0] - a[:, 0]) * (p[1] - a[:, 1]) - (p[0] - a[:, 0]) * (b[:, 1] - a[:, 1])) / D; i = int(np.argmax(np.minimum(np.minimum(v, q), 1 - v - q))); return T[i], np.array([1 - v[i] - q[i], v[i], q[i]])


def stages(q):
    """the drawings of one arm that share its switch, in order -> [(name, from, to, upper arm, forearm, what its hand is made of)]"""
    at = q.get("at", .5); v = q.get("via"); o = [q["hands"][q["hand"]][k] for k in ("palm", "turn", "fingers") if k in q["hands"][q["hand"]]]; return [("hanging", arms.WAKE, v["at"][0] if v else at, *q["go"], None), *([("between", *v["at"], v["upper"], v["fore"], [v[k] for k in ("palm", "fingers") if k in v])] if v else []), ("posed", at, 1.0, q["upper"], q["fore"], o)]


def on_the_way(q):
    """the hands that follow each other before a pose's own comes"""
    return (q.get("via") or {}).get("steps", {}).get("hands", [])


def hand_cuts(info, name):
    """where on a way (`ways`) one hand of several takes over from another"""
    st = lambda n: (info[n].get("via") or {}).get("steps"); a, *b = name.split("+")
    if not b: return list(st(a)["at"]) if st(a) else []
    o = []
    for p, q, f in ((a, b[0], lambda v: v), (b[0], a, lambda v: 1 - v)):
        if z := st(p): o += [round(f(c), 6) for c in z["by"][q]] if q in z["by"] else [round(1 - f(c), 6) for c in z["at"] if c > .5]
    return o


def ways(info, s):
    """every way of one arm: up to each pose, and from each straight to every other -> [(name, value -> parameters, the values where a drawing takes over)]"""
    N = [n for n, q in info.items() if q["side"] == s]; o = []; cuts = lambda q: [a for _, a, *_ in stages(q)][1:]
    for n in N: q = info[n]; o.append((n, lambda v, q=q: {q["param"]: v}, cuts(q)))
    for a, b in itertools.combinations(N, 2):
        p, q = info[a], info[b]; same = b in p.get("straight", ()) and p.get("via") and not q.get("both"); o.append((f"{a}+{b}", lambda v, p=p, q=q: {p["param"]: 1 - v, q["param"]: v}, [.5] if same or not p.get("via") else sorted({round(1 - p["at"], 6), .5, *([q["at"]] if not q.get("both") else [])})))
    return o


def switches(m3, info, r, R):
    """exactly one arm a side, whole, at every point of a switch, and no jump where the drawing changes"""
    P, who = [], []; by = {s: [n for n, q in info.items() if q["side"] == s] for s in "rl"}; base = (0, arms.WAKE - .0005, arms.WAKE + .0015, .25, .45, .55, .75, 1)
    for s, N in by.items():
        for n, at, C in ways(info, s): V = sorted({*(v for v in base if min((abs(v - c) for c in C), default=1) > .002), *(round(c + e, 4) for c in C for e in (-.0015, 0, .0015))}); P += [at(v) for v in V]; who.append((s, n, V, C))
        for n in N:
            for h, o in info[n]["hands"].items():
                if h != info[n]["hand"]: V = [0, .25, .4985, .5, .5015, .75, 1]; P += [{info[n]["param"]: 1, o["param"]: v} for v in V]; who.append((s, f"{n}:{h}", V, [.5]))
    S = Shot(m3, P); i = 0; drawn = Shot(m3, [{}]); joints = {}
    for q in info.values():                                                               # elbow and wrist of every arm, as weights on its forearm's mesh, from the pose it is drawn in
        for id, k, a, b in ((q["fore"], None, q["E"], q["W"]), (q["go"][1], 0, *q["hang"][1:])): D = Shot(m3, [{q["param"]: 1}]) if k is None else drawn; joints[id] = [_hold(D.points(0, id), D.T[D.ids.index(id)], np.array(p)) for p in (a, b)]
        if v := q.get("via"): joints[v["fore"]] = [v["joints"][x] for x in "EW"]
    def ends(G, k): id = next(x for x in G if x in joints); Q = S.points(k, id); return [np.array(w) @ Q[t] for t, w in joints[id]]
    for s, n, V, C in who:
        pieces = {info[m]["own"]: [info[m]["own"]] for m in by[s]} | {u: [u, f] for m in by[s] for _, _, _, u, f, _ in stages(info[m])}; ids = {j: S.ids.index(j) for j in pieces}; palms = {o[k]: info[m]["upper"] for m in by[s] for o in info[m]["hands"].values() for k in ("palm", "turn") if k in o} | {info[m]["via"]["palm"]: info[m]["via"]["upper"] for m in by[s] if info[m].get("via")} | {h: info[m]["via"]["upper"] if info[m].get("both") else info[m]["upper"] for m in by[s] for h in on_the_way(info[m])}; bad, shown = "", {}; fades = {info[m]["via"]["upper"]: info[m]["go"][0] for m in by[s] if (info[m].get("via") or {}).get("fade")}
        for j, v in enumerate(V):
            op = {x: float(S.op[i + j, d]) for x, d in ids.items()}; full = [x for x, o in op.items() if o > .999]; some = [x for x, o in op.items() if .001 < o <= .999 and op.get(fades.get(x), 0) <= .999]; h = [x for x in palms if S.op[i + j, S.ids.index(x)] > .001]; need = [x for x in full if x in palms.values()]; shown[v] = full; step = v in C
            if not full or some or (len(full) != 1 and not step): bad = bad or f"{len(full)} whole and {len(some)} half visible arms at {say(P[i + j])}"
            elif (len(h) != len(need) if not step else not len(need) <= len(h) <= 2): bad = bad or f"{len(h)} hands on {len(need)} arms at {say(P[i + j])}"
        R.add("switch", n, 0 if not bad else 1, 0, not bad, note=bad)
        for a, b, name in [(1, 2, "begins")] * (V[1] < arms.WAKE) + [(V.index(round(c - .0015, 4)), V.index(round(c + .0015, 4)), "changes" + (f" {c:.2f}" if len(C) > 1 else "")) for c in C]:
            A, B = ([x for g in shown[V[k]] for x in pieces[g]] for k in (a, b))
            if ":" in n or A == B or not A or not B: continue
            A, B = (A[:1], B) if name == "begins" else (A, B)
            z = np.concatenate([S.points(i + k, x) for k, G in ((a, A), (b, B)) for x in G]); box = (*(z.min(0) - 20), *(z.max(0) + 20)); x, y = _edge(S, i + a, A, box), _edge(S, i + b, B, box)
            if name != "begins": x, y = (e[(e - w) @ arms._unit(w - c) < 0] for e, G, k in ((x, A, a), (y, B, b)) for c, w in [ends(G, i + k)])      # (from the cuff on it is another hand: that is what the switch is for)
            d = _apart(x, y) / r; lim = LIM["free_jump"]["+" in n or name != "begins" and len(C) > 1 and not name.endswith(f"{C[0]:.2f}")] if name != "begins" and info[by[s][0]].get("free") else LIM["switch_jump"]; ok = d <= lim; R.add("switch", f"{n} {name}", round(d, 3), lim, ok, note="" if ok else f"the arm jumps by this many half face widths at {say(P[i + b])}")
        i += len(V)


def bend(m3, info, r, R):
    """how far a drawing is bent on any way, in degrees from what it was drawn for, and how much of its cloth is drawn out or crushed: the pattern of a sleeve bears a third of a turn, then its braid tangles and its cuff tears off. length: is her upper arm on its way ever seen longer than at its ends or hanging, or shorter than at its shorter end? Then it is rubber: it stretches as the arm comes up, and snaps back"""
    if not any(q.get("free") for q in info.values()): return
    home = Shot(m3, [{}] + [{q["param"]: 1} for q in info.values()]); V = np.round(np.arange(.03, 1, .03), 3); T = {}; plain = {q["fore"] for q in info.values() if q.get("braid", {}).get("stays")}; one = {q["upper"] for q in info.values() if q.get("one")}      # (a sleeve that is corrected in its pose bears a little more)
    for i, q in enumerate(info.values()):
        v = q.get("via"); T[q["upper"]] = (q["fore"], *[(id, *_hold(home.points(i + 1, id), home.T[home.ids.index(id)], np.array(q[x]))) for id, x in ((q["upper"], "S"), (q["fore"], "E"), (q["fore"], "W"))], arms.wrap(arms.ang(np.subtract(q["W"], q["E"])) - arms.ang(np.subtract(q["E"], q["S"]))))
        S_, E, W = q["hang"]; T[q["go"][0]] = (q["go"][1], *[(id, *_hold(home.points(0, id), home.T[home.ids.index(id)], np.array(x))) for id, x in ((q["go"][0], S_), (q["go"][1], E), (q["go"][1], W))], arms.wrap(arms.ang(np.subtract(W, E)) - arms.ang(np.subtract(E, S_))))
        if v: T[v["upper"]] = (v["fore"], *[(id, *v["joints"][x]) for id, x in ((v["upper"], "S"), (v["fore"], "E"), (v["fore"], "W"))], arms.wrap(arms.ang(np.subtract(v["W"], v["E"])) - arms.ang(np.subtract(v["E"], v["S"]))))
    for s in "rl":
        L = ways(info, s)
        if not L: continue
        P = [at(v) for _, at, _ in L for v in V]; S = Shot(m3, P); at = lambda k, j: np.array(j[2]) @ S.points(k, j[0])[j[1]]
        for i, (n, *_) in enumerate(L):
            worst, rag = (0.0, 0, ""), (0.0, 0, ""); long = []
            for j in range(len(V)):
                k = i * len(V) + j
                for up, (fo, a, b, c, own) in T.items():
                    if up in S.ids and S.op[k, S.ids.index(up)] > .5: x, y, z = (at(k, t) for t in (a, b, c)); bent = abs(arms.wrap(arms.ang(z - y) - arms.ang(y - x) - own)); worst = max(worst, (bent, k, up), key=lambda v: v[0] / LIM["one_bend" if v[2] in one else "arm_bend"][0]); long.append((float(np.hypot(*(y - x))), k)); rag = max(rag, (_ragged(S, k, fo) if fo not in plain else 0.0, k, fo))      # (a forearm that points at us and has its braid on a layer of its own has no pattern that could tangle: `fold` looks at that)
            lim = LIM["one_bend" if worst[2] in one else "arm_bend"]; ok = worst[0] <= lim[0] and rag[0] <= lim[1]; R.add("bend", f"arm {n}", [round(worst[0]), round(rag[0], 2)], lim, ok, note="" if ok else f"{worst[2]} is bent by this many degrees from what it was drawn for at {say(P[worst[1]])}" if worst[0] > lim[0] else f"the pattern of {rag[2]} tangles at {say(P[rag[1]])}: this share of it is drawn out or crushed")
            q = [info[m] for m in n.split("+")]; ends = [float(np.hypot(*np.subtract(x["E"], x["S"]))) for x in q]; hangs = float(np.hypot(*np.subtract(*q[0]["hang"][:2]))); a, b = min(long), max(long); got = a[0] / min(*ends, hangs), b[0] / max(*ends, hangs); lim = LIM["arm_length"]; ok = got[0] >= lim[0] and got[1] <= lim[1]
            R.add("length", f"arm {n}", [round(x, 2) for x in got], lim, ok, note="" if ok else f"her upper arm is seen {got[1]:.2f} times as long as at either end of this way at {say(P[b[1]])}: it stretches and snaps back. The elbow of the drawing between lies too low" if got[1] > lim[1] else f"her upper arm shrinks to {got[0]:.2f} of its shorter end at {say(P[a[1]])}")


def _ragged(S, k, id):
    """the share of a cloth whose pattern is no longer what was drawn: three times as long one way as the other, against the picture itself, or turned over"""
    d = S.ids.index(id); T, P, U = S.T[d], S.points(k, id), S.U[d] * _paper(S, d); e = lambda X: np.stack([X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]]], -1); A, B = e(U), e(P); D = np.linalg.det(A); ok = np.abs(D) > 1e-6; J = B[ok] @ np.linalg.inv(A[ok]); w = np.abs(D[ok]); s = np.linalg.svd(J, compute_uv=False); return float(w[s[:, 0] > 3 * np.maximum(s[:, 1], 1e-9)].sum() / max(w.sum(), 1e-9))


def _paper(S, d): t = S.tex(S.j["texture"][d], 1.0); return np.array([t.shape[1], t.shape[0]], float)


def elbow(L, k, E, r, upper, fore, width=220):
    """-> (the nearest gap to the elbow, how far the outline stands out on its outer side), in radii of the joint"""
    S = L.S; e, s, w = (track(S, k, i, p)[0] for i, p in ((upper, E), (upper, L.a), (fore, L.b))); b = 1.9 * r; m = np.zeros((width, width), bool)
    for _, a in S.layers(k, (e[0] - b, e[1] - b, e[0] + b, e[1] + b), width, only={upper, fore}): m |= a[:width, :width, 3] > .5
    ys, xs = np.mgrid[:width, :width]; D = np.stack([xs + .5 - width / 2, ys + .5 - width / 2], -1) * 2 * b / width; d = np.hypot(D[..., 0], D[..., 1]); near = float(d[~m].min()) if (~m).any() else b; u, v = arms._unit(s - e), arms._unit(w - e); out = (D @ u < -.3 * r) & (D @ v < -.3 * r) & m & (d < 1.7 * r); return near / r, float(np.percentile(d[out], 99.5)) / r if out.sum() > 30 else 1.0


def poses_of(q):
    """what a raised arm goes through: led to every side, bent, swung, with the body turned and leaning"""
    C = q["side"].upper(); X, Y, k = f"ParamArm{q.get('lead', C)}X", f"ParamArm{q.get('lead', C)}Y", {q["param"]: 1}; P = [{**k, X: x, Y: y} for x, y in itertools.product((-1, 0, 1), repeat=2) if x or y] + [{**k, X: x, Y: y, BX: b} for x, y, b in ((.75, .75, 5), (-.75, .25, -5), (.25, -.75, 10), (-.25, .75, -10), (.6, .8, 0), (.75, -.25, 0))]
    P += [{**k, **p} for p in ({BX: 10}, {BX: -10}, {BZ: 10}, {BZ: -10}, {BY: 10, "ParamBreath": 1}, {BY: -10}, {f"ParamArm{C}A": 15}, {f"ParamArm{C}A": -30}, {f"ParamArm{C}B": 30}, {f"ParamArm{C}B": -30}, {"ParamSwingArms": 1, "ParamSwingArmsTip": 1}, {"ParamSwingArms": -1, "ParamSwingArmsTip": -1}, {BX: 10, BZ: -10, X: 1, Y: 1})]; return P


def moving(m3, info, r, R, S0):
    home = Shot(m3, [{}])
    for n, q in info.items():
        C = q["side"].upper(); free = q.get("free"); S_, E, W = (np.array(q[k]) for k in "SEW"); T = poses_of(q); at_ = q.get("at", .5); half = [{q["param"]: v} for v in ((.5011, .65, .8) if at_ == .5 else (at_ + .002, at_ + .12, at_ + .24))]; L = Look(m3, q, T + half); S = L.S; L.a, L.b = S_ + .4 * (E - S_), E + .6 * (W - E)
        if not free: rad = elbow(L, 0, E, q["radius"], q["upper"], q["fore"])[0] * q["radius"]
        if not free: z = [(*elbow(L, k, E, rad, q["upper"], q["fore"]), k) for k in range(1, S.n)]; lo, hi = min(z), max(z, key=lambda v: v[1]); G = Shot(m3, [{}, *({q["param"]: v} for v in (.03, .15, .3, .4989))]); g = Look.__new__(Look); g.S = G; hs, he, hw = (np.array(v) for v in q["hang"]); g.a, g.b = hs + .4 * (he - hs), he + .6 * (hw - he); y = [(*elbow(g, k, he, q["radius"], *q["go"]), k) for k in range(1, G.n)]
        for part, (a, ka), (b, kb), P in () if free else ((n, (lo[0], lo[2]), (hi[1], hi[2]), L.P), (n + " going", (min(y)[0], min(y)[2]), max((v[1], v[2]) for v in y), [{}, *({q["param"]: v} for v in (.03, .15, .3, .4989))])): ok = a >= LIM["elbow"][0] and b <= LIM["elbow"][1]; R.add("elbow", part, [round(a, 2), round(b, 2)], LIM["elbow"], ok, note="" if ok else f"a gap or a pinch at {say(P[ka])}" if a < LIM["elbow"][0] else f"a knuckle stands out at {say(P[kb])}")
        # the hand goes where it is led, and by its depth in a turn
        if q.get("both"):                                                                  # (what two hands hold: the hands go with it, and each forearm has to be where its hand is)
            o = q["hands"][q["hand"]]; w = max((float(np.hypot(*(track(S, k, q["fore"], W) - track(S, k, o["palm"], W))[0])) / r, k) for k in range(len(T) + 1)); ok = w[0] <= LIM["cuffs"]; R.add("lead", n, round(w[0], 3), LIM["cuffs"], ok, note="" if ok else f"hand and forearm come apart by this many half face widths at {say(L.P[w[1]])}")
        rc = q["reach"] if C == "R" else [q["reach"][1], q["reach"][0], *q["reach"][2:]]; worst = (0.0, 0); far = lambda p: r * np.array([p.get(f"ParamArm{C}X", 0) * rc[p.get(f"ParamArm{C}X", 0) > 0], -p.get(f"ParamArm{C}Y", 0) * rc[2 if p.get(f"ParamArm{C}Y", 0) > 0 else 3]]); wrist = [track(S, k, q["fore"], W)[0] for k in range(S.n)]; sh = [track(S, k, q["upper"], S_)[0] for k in range(S.n)]
        if q.get("one"): J = _hold(home.points(0, q["go"][0]), home.T[home.ids.index(q["go"][0])], np.array(q["hang"][0])); z = [J[1] @ S.points(k, q["go"][0])[J[0]] for k in range(S.n)]; sh = [S_ + v - z[0] for v in z]      # (its cloth gives at the shoulder as well: the joint itself is where the hanging arm's copy has it)
        for k, p in enumerate(L.P):
            if set(p) <= {q["param"], f"ParamArm{C}X", f"ParamArm{C}Y", BX} and p[q["param"]] == 1: t = np.radians(21) * p.get(BX, 0) / 10; want = W - S_ + far(p) + [(q["depth"][2] - q["depth"][0]) * r * np.sin(t) - (W - S_)[0] * (1 - np.cos(t)), 0]; worst = max(worst, (float(np.hypot(*(wrist[k] - sh[k] - want))) / r, k))
        ok = worst[0] <= LIM["lead"]; q.get("both") or R.add("lead", n, round(worst[0], 3), LIM["lead"], ok, note="" if ok else f"the hand is not where it was led, in half face widths, at {say(L.P[worst[1]])}")
        for id, stay in ((q["upper"], 0), (q["fore"], 0)):
            if free and id == q["upper"]: continue                                       # (pushed together behind the forearm, where nobody sees it: `elbow` judges what is seen of it)
            if q.get("one"):                                                              # (by its area: in the crook of the elbow the cloth lies in folds that count for nothing)
                a, b = 0.0, 9.0
                for k in range(1, len(T) + 1): v = strain(S.points(0, id), S.points(k, id), t := S.T[S.ids.index(id)]); P0 = S.points(0, id); e, g = P0[t[:, 1]] - P0[t[:, 0]], P0[t[:, 2]] - P0[t[:, 0]]; m_ = np.abs(e[:, 0] * g[:, 1] - e[:, 1] * g[:, 0]); at = lambda x, p: (lambda o: x[o][np.searchsorted(np.cumsum(m_[o]) / m_.sum(), p)])(np.argsort(x)); a, b = max(a, float(at(v[0], .99))), min(b, float(at(np.abs(v[1]), .01)))
                ok = a <= LIM["stretch"] and b >= LIM["squash"]; R.add("stretch", id, [round(a, 2), round(b, 2)], [LIM["stretch"], LIM["squash"]], ok, note="" if ok else "an arm that is led becomes rubber"); continue
            s = [strain(S.points(0, id), S.points(k, id), S.T[S.ids.index(id)]) for k in range(1, len(T) + 1)]; a, b = max(float(np.percentile(v[0][v[2]], 99)) for v in s), min(float(np.percentile(np.abs(v[1][v[2]]), 1)) for v in s); ok = a <= LIM["stretch"] and b >= LIM["squash"]; R.add("stretch", id, [round(a, 2), round(b, 2)], [LIM["stretch"], LIM["squash"]], ok, note="" if ok else "an arm that is led becomes rubber")
        # what lies over what
        mine = {q["upper"], q["fore"], *_braid(q), *([q["cuff"]] if q.get("cuff") else []), *(v for h in q["hands"].values() for k, v in h.items() if k in arms.PIECES)} | ({i for z in info.values() if z.get("both") == q["both"] for i in (z["upper"], z["fore"], *([z["cuff"]] if z.get("cuff") else []), *(v for k, v in z["hands"][z["hand"]].items() if k in arms.PIECES))} if q.get("both") else set()); front = mine - {z["upper"] for z in info.values()}; worst = (0.0, 0, ""); body = {i for i in S.ids if i.startswith(("Body", "Neck", "Bell", "Skirt", "Legs", "Arm", "Go"))} | set(S0["body"])
        for k in range(len(T) + 1):
            z = np.concatenate([S.points(k, i) for i in front if L.on(k, i) > 0]); box = (*(z.min(0) - 5), *(z.max(0) + 5)); w = 260; A = S.layers(k, box, w); al = np.zeros(A[0][1].shape[:2], np.float32); hid = {}
            for id, a in A:
                if id in front: al = np.maximum(al, a[..., 3])
                elif id not in mine and (q["over"] != "body" or id in body): c = float((np.minimum(al, a[..., 3])).sum()); al = al * (1 - a[..., 3]); hid[id] = c
            full = max(float(np.max([a[..., 3] for i, a in A if i in front], 0).sum()), 1); v = sum(hid.values()) / full
            if v > worst[0]: worst = (v, k, max(hid, key=hid.get))
        ok = worst[0] <= LIM["through"]; R.add("through", n, round(worst[0], 3), LIM["through"], ok, note="" if ok else f"{worst[2]} lies over the raised arm at {say(L.P[worst[1]])}, and the arm should lie over the {q['over']}")
        for h, o in q["hands"].items():
            if "thing" in o: _grip(m3, n, q, h, o, r, R, T + (half[1:] if "grown" not in o else [{q["param"]: round((1 + o["grown"]) / 2, 3)}]))      # (while a thing grows the hands make room for it)


def under(S, own, sheets, r, width=900):
    """what the hanging arm covers must be finished, for now it can go away. A cel that ends where the arm began has an edge that runs along the arm's outline just inside it: -> (the longest such run in half face widths, whose). By its shape, not by its ink: on a black skirt no ink can be seen"""
    z = S.points(0, own); m = .2 * r; box = (*(z.min(0) - m), *(z.max(0) + m)); q = width / (box[2] - box[0]); L = S.layers(0, box, width); arm = next(a[..., 3] for id, a in L if id == own) > .5; near = nd.binary_dilation(arm & ~nd.binary_erosion(arm), iterations=max(2, int(.03 * r * q))) & nd.binary_erosion(arm, iterations=2); worst = (0.0, "")
    for id, a in L:
        if id == own: break                                                               # (what lies over the arm can be seen anyway)
        if id not in sheets: continue
        b = a[..., 3] > .5; e = b & ~nd.binary_erosion(b) & near; lab, n = nd.label(e, np.ones((3, 3)))
        for w in nd.find_objects(lab): worst = max(worst, (float(np.hypot(*(s.stop - s.start for s in w))) / q / r, id))
    return worst


def comes_and_goes(m3, info, things, r, R):
    """what is held is neither there nor gone from one frame to the next: the largest step in a tenth of a change, of its opacity, or of its size if it comes with a pop. That one is never seen half transparent; it is nearly whole when it comes, low, where the hand is on its way, gets a little too large, and settles"""
    V = [round(v, 3) for v in np.arange(0, 1.001, .02)]; J = [(n, q["hands"][h]["thing"], {q["param"]: 1} if h != q["hand"] or z else {}, (q["hands"][z or h]["param"]) if h != q["hand"] or z else q["param"]) for n, q in info.items() for h in q["hands"] if "thing" in q["hands"][h] for z in ([None] if h != q["hand"] else [None, *[k for k in q["hands"] if k != h]])]
    grown(m3, info, things, R, r); J = [x for x in J if next(things[h["thing_name"]].comes for h in info[x[0]]["hands"].values() if h.get("thing") == x[1]) not in ("grow", "behind")]
    if not J: return
    S = Shot(m3, [{**up, k: v} for _, _, up, k in J for v in V])
    for i, (n, id, up, k) in enumerate(J):
        d = S.ids.index(id); o = S.op[i * len(V):(i + 1) * len(V), d]; q = info[n]; pop = things[next(h["thing_name"] for h in q["hands"].values() if h.get("thing") == id)].comes == "pop"
        if pop:
            g = np.array(next(h["grip"] for h in q["hands"].values() if h.get("thing") == id)); z = np.array([_size(S, i * len(V) + j, id) for j in range(len(V))]); z = z / max(z[0] * (o[0] > 0), z[-1] * (o[-1] > 0), 1e-9); veil = bool(((o > .02) & (o < .98)).any()); on = np.flatnonzero(o > .5); w = float(z[on].min()); top = float(z[on].max()); go = k == q["param"]; tr, wt = _hold(S.points(i * len(V) + int(on[-1]), id), S.T[d], g); far = [wt @ S.points(i * len(V) + int(x), id)[tr] for x in (on[0], on[-1])]; far = float(np.hypot(*(far[1] - far[0]))) / r if go else 1.0; lim = LIM["held_pop"]; ok = not veil and w >= lim[0] and lim[1] <= top <= lim[2] and far >= lim[3]; R.add("switch", f"{n} {id} by {k.removeprefix('Param')}", [round(w, 2), round(top, 2), round(far, 2)], lim, ok, note="" if ok else "what she holds is half transparent on its way" if veil else "what she holds is a toy between her fingers when it comes: it has to be there nearly whole" if w < lim[0] else "it comes to be there where it stays: it has to come up with the hand, this many half face widths at least" if far < lim[3] else "what she holds does not get a little too large and settle"); continue
        w = float(np.abs(o[5:] - o[:-5]).max()); ok = w <= LIM["held_step"]; R.add("switch", f"{n} {id} by {k.removeprefix('Param')}", round(w, 2), LIM["held_step"], ok, note="" if ok else "what she holds is there in one frame and gone in the next")


def grown(m3, info, things, R, r_, frames=24, fine=4, w=420):
    """a thing that grows out of her hand: how much of it is seen, as the side of a square, against what is seen of it in the pose. Never half transparent; hidden by the hand when it comes to be there; in no frame of eight tenths of a second much more than in the one before, on the way up as on every straight way to or from another pose; a little too large, once, and settled"""
    G = {n: o for n, q in info.items() if (o := q["hands"][q["hand"]]).get("thing_name") and things[o["thing_name"]].comes in ("grow", "behind") and n == q.get("both", n)}; V = [round(float(steps.value(x)), 4) for x in np.linspace(0, 1, frames * fine + 1)]
    for s in "rl":
        for name, at, _ in ways(info, s):
            N = [n for n in name.split("+") if n in G]
            if N == [name] and "behind" in info[name]: fetched(m3, info[name], name, G[name], things[G[name]["thing_name"]], r_, R); continue
            if not N or len(N) == 2 and things[G[N[0]]["thing_name"]].picture == things[G[N[1]]["thing_name"]].picture: continue      # (one thing in two poses: `passed_on`)
            S = Shot(m3, [at(v) for v in V] + [{info[n]["param"]: 1} for n in N])
            for i, n in enumerate(N):
                ids = {G[n][k] for k in arms.PIECES if k in G[n] and k in ("thing", "straw", "front", "swing")}; d = S.ids.index(G[n]["thing"]); o = S.op[:len(V), d]; P = S.points(len(V) + i, G[n]["thing"]); z = np.array([_size(S, k, G[n]["thing"]) for k in range(len(V))]) / _size(S, len(V) + i, G[n]["thing"]); veil = bool(((o > .02) & (o < .98)).any())
                def seen(k):
                    Q = np.concatenate([S.points(k, x) for x in ids]); c = (Q.min(0) + Q.max(0)) / 2; e = .55 * float(np.ptp(P, axis=0).max()) * 1.3; box = (c[0] - e, c[1] - e, c[0] + e, c[1] + e); left = np.zeros((w, w), np.float32)
                    for id, a in S.layers(k, box, w): left = left[:a.shape[0], :a.shape[1]] * (1 - a[..., 3]); left = np.maximum(left, a[..., 3]) if id in ids else left
                    return float((left > .5).sum())
                full = seen(len(V) + i); on = np.flatnonzero(o > .5); a = np.zeros(len(V)); a[on] = [(seen(k) / max(full, 1)) ** .5 for k in on]; first = max([float(a[k]) for k in on if (k and o[k - 1] <= .5) or (k + 1 < len(V) and o[k + 1] <= .5)] or [0.0]); step = float(np.abs(a[fine:] - a[:-fine]).max()); top = float(z[on].max()) if len(on) else 0.0; lim = LIM["held_grows"]; ok = full > 0 and not veil and first <= lim[0] and step <= lim[1] and lim[2] <= top <= lim[3]
                R.add("switch", f"{name} {G[n]['thing_name']} grows", [round(first, 2), round(step, 2), round(top, 2)], lim, ok, note="" if ok else "nothing of what she holds is seen in the pose itself" if not full else "what she holds is half transparent on its way" if veil else "what she holds is seen beside her fingers in the first frame in which it is there" if first > lim[0] else "what she holds is much larger, or gone, from one frame to the next" if step > lim[1] else "what she holds does not get a little too large and settle")


def fetched(m3, q, n, o, thing, r, R, frames=39, fine=4, w=420):
    """a thing she takes from behind her: whole from the first moment to the last, and nobody sees it come. How much of it is seen in the first frame in which it is there (nothing: behind her), and how much of the hand that is changed there; the most that comes into sight in a quarter of a frame at thirty a second, so also where the arm comes before her (the parts of it and of the hand that held it, as the side of a square); and by how many degrees it leans, where at least a third of it is seen: never head down"""
    V = [round(float(steps.value(x)), 4) for x in np.linspace(0, 1, frames * fine + 1)]; a = q["behind"]["fade"]; V = sorted({*V, a[1] - .0005, a[1] + .0005, *(q["behind"]["out"] + e for e in (0, .001))}); S = Shot(m3, [{q["param"]: v} for v in V] + [{q["param"]: 1}]); P = S.points(len(V), o["thing"]); full_ = _size(S, len(V), o["thing"]); d = S.ids.index(o["thing"]); op = S.op[:len(V), d]; veil = bool(((op > .02) & (op < .98)).any()); whole = [_size(S, k, o["thing"]) / full_ for k in range(len(V)) if op[k] > .5]; e = .75 * float(np.ptp(P, axis=0).max()); K = {k: {o[x] for x in k if x in o} for k in (("thing", "straw", "front"), ("palm", "fingers"))}; go = q["go"][1]
    def seen(k, ids):
        Q = np.concatenate([S.points(k, x) for x in ids]); c = (Q.min(0) + Q.max(0)) / 2; left = np.zeros((w, w), np.float32)
        for id, x in S.layers(k, (c[0] - e, c[1] - e, c[0] + e, c[1] + e), w): left = left[:x.shape[0], :x.shape[1]] * (1 - x[..., 3]); left = np.maximum(left, x[..., 3]) if id in ids else left
        return float((left > .5).sum())
    def share(ids): full = seen(len(V), ids); return np.array([(seen(k, ids) / full) ** .5 if op[k] > .5 else 0.0 for k in range(len(V))])
    A, B = (share(ids) for ids in K.values()); i = int(np.flatnonzero(op > .5)[0]); first = float(max(A[i], B[i])); step = float(max(np.abs(np.diff(x[i:] ** 2)).max() for x in (A, B)))
    j = S.ids.index(go); W_ = np.array(q["hang"][2]); u = arms._unit(W_ - np.array(q["hang"][1])); H = S.points(0, go); T = S.T[j]; past = ((H[T].mean(1) - W_) @ u) > .15 * r; k = max(x for x in range(len(V)) if S.op[x, j] > .5); c = S.points(k, go)[T[past]].mean(1); box = (*(c.min(0) - 20), *(c.max(0) + 20)); gone = 0.0
    own = np.zeros((w, w), np.float32); f = w / max(box[2] - box[0], box[3] - box[1]); hand = np.zeros((w, w), np.uint8); [cv2.fillConvexPoly(hand, ((t - box[:2]) * f).round().astype(np.int32), 1) for t in S.points(k, go)[T[past]]]; left = np.zeros((w, w), np.float32)
    for id, x in S.layers(k, (box[0], box[1], box[0] + w / f, box[1] + w / f), w): x = x[:w, :w]; left = left[:x.shape[0], :x.shape[1]] * (1 - x[..., 3]); left = np.maximum(left, x[..., 3]) if id == go else left
    gone = float((left * hand[:left.shape[0], :left.shape[1]] > .5).sum() / max(hand.sum(), 1)); g, ax = np.array(o["grip"]), np.array(o["axis"]); at = [track(S, k, o["thing"], [g, g + 100 * ax]) for k in range(len(V))]; tip = max([abs(arms.wrap(arms.ang(y - x) - arms.ang(ax))) for (x, y), v in zip(at, A) if v ** 2 > .33] or [0.0]); lim = LIM["held_fetched"]; ok = not veil and min(whole) >= lim[0] and first <= lim[1] and gone <= lim[2] and step <= lim[3] and tip <= lim[4]
    R.add("switch", f"{n} {o['thing_name']} fetched", [round(min(whole), 2), round(first, 2), round(gone, 2), round(step, 2), round(tip)], lim, ok, note="" if ok else "what she holds is half transparent on its way" if veil else "what she fetches is not whole all the way" if min(whole) < lim[0] else "what she fetches is seen to appear: it comes to be there in the open, not behind her" if first > lim[1] else "the empty hand is seen to change" if gone > lim[2] else "what she fetches jumps from behind her to before her" if step > lim[3] else "what she fetches is carried head down")


def hanging(m3, down, info, r, R):
    """another hand on the arm that hangs: one arm with one hand at every point, and nobody sees that a stiff copy takes over"""
    for s, q in down.items():
        for h, o in q["hands"].items():
            if h == q["hand"]: continue
            V = (0, arms.WAKE - .0005, arms.WAKE + .0015, .25, .4989, .5011, .75, 1); S = Shot(m3, [{o["param"]: v} for v in V]); bad = ""
            for j, v in enumerate(V):
                on = [x for x in (q["own"], q["upper"]) if S.op[j, S.ids.index(x)] > .001]; palms = [x["palm"] for x in q["hands"].values() if S.op[j, S.ids.index(x["palm"])] > .001]
                if len(on) != 1 or len(palms) != (on == [q["upper"]]): bad = bad or f"{len(on)} arms with {len(palms)} hands at {say({o['param']: v})}"
            z = S.points(1, q["own"]); box = (*(z.min(0) - 20), *(z.max(0) + 20)); d = _apart(_edge(S, 1, [q["own"]], box), _edge(S, 2, [q["upper"], q["fore"], q["hands"][q["hand"]]["palm"]], box)) / r; ok = not bad and d <= LIM["switch_jump"]; R.add("switch", f"hanging {s}:{h}", round(d, 3), LIM["switch_jump"], ok, note=bad or ("" if ok else "the arm jumps when its hand begins to change"))


def _grip(m3, n, q, h, o, r, R, T):
    """what she holds stays in her hand: at one place of the palm, the palm behind it, the fingers before it; upright if it should be"""
    own = {} if h == q["hand"] else {o["param"]: 1}; L = Look(m3, q, [{**p, **own} for p in T] + [{q["param"]: 1, f"ParamHand{q['side'].upper()}": v, **own} for v in (10, -10)]); S = L.S; S.P[0] = S.P[0] if not own else Shot(m3, [{q["param"]: 1, **own}]).P[0]; g = np.array(o["grip"]); ax = np.array(o["axis"]); w = max((float(np.hypot(*(track(S, k, o["thing"], g) - track(S, k, o["palm"], g))[0])) / r, k) for k in range(S.n)); R.add("grip", f"{n}:{h}", round(w[0], 3), LIM["grip"], w[0] <= LIM["grip"], note="" if w[0] <= LIM["grip"] else f"{o['thing_name']} slides in the hand at {say(L.P[w[1]])}, in half face widths")
    order = [o[k] for k in ("palm", "thing", "straw", "front", "fingers") if k in o]; bad = next((k for k in range(S.n) if not all(S.rank[k, L.k[a]] < S.rank[k, L.k[b]] for a, b in zip(order, order[1:]))), None); z = S.points(0, o["thing"]); box = (*(z.min(0) - 5), *(z.max(0) + 5)); over, see, tot, hold = 1.0, 0.0, 1.0, 0.0
    A = S.layers(0, box, 260); fin = next((a[..., 3] for id, a in A if id == o.get("fingers")), None)
    for id, a in reversed(A):
        if id == o["thing"]: tot = float(a[..., 3].sum()); see = float((a[..., 3] * over).sum()) / tot; hold = float((a[..., 3] * fin).sum()) / tot if fin is not None else 0.0
        over = over * (1 - a[..., 3])
    ok = bad is None and see >= LIM["held_seen"] and hold >= LIM["held_by"]; R.add("grip", f"{n}:{o['thing_name']}", [round(see, 2), round(hold, 2)], [LIM["held_seen"], LIM["held_by"]], ok, note="" if ok else "palm, thing and fingers do not lie in this order" if bad is not None else "hardly anything of it can be seen" if see < LIM["held_seen"] else "no finger lies over it: it floats")
    if o["upright"] >= .99:
        t = []
        for k, p in enumerate(L.P):
            if p.get(q["param"]) == 1 and not p.get(f"ParamHand{q['side'].upper()}"): a, b = track(S, k, o["thing"], [g, g + 100 * ax]); t.append((abs(arms.wrap(arms.ang(b - a) + 90 - (arms.wrap(arms.ang(ax) + 90) if q.get("free") else 0))), k))      # (a little of a tilt may be drawn)
        v = max(t); R.add("grip", f"{n}:{o['thing_name']} upright", round(v[0], 1), LIM["tilt"], v[0] <= LIM["tilt"], note="" if v[0] <= LIM["tilt"] else f"it tips over by this many degrees at {say(L.P[v[1]])}")


def check(cast, m3, info, f, R):
    q = info.get("arms") or {}; r = f["head"]["R"]; hanging(m3, info.get("hanging", {}), q, r, R)
    if not q: return
    comes_and_goes(m3, q, arms.load(cast)[2], r, R); meet(m3, q, r, R); bend(m3, q, r, R); twins(cast, m3, q, r, R); cuffs(m3, q, r, R); S0 = dict(body=[i for i, k in info["cels"].items() if cast.parts.get(k, {}).get("on") == "body"]); files(cast, f, q, R); S = Shot(m3, [{}])
    for own in dict.fromkeys(p["own"] for p in q.values()): v, id = under(S, own, info["sheets"], r); ok = v <= LIM["under"]; R.add("through", f"under {info['sheets'][own][1]}", round(v, 2), LIM["under"], ok, note="" if ok else f"{id} ends where the arm hung on it, along this many half face widths: with the arm up there is a hole", ticket="" if ok else f"The {info['sheets'][id][1]} goes on complete underneath the arm, with its own outline, folds and shade.")
    seamless(m3, q, r, R); fold(m3, q, r, R); behind(m3, q, info.get("hanging", {}), r, R); shape(cast, m3, q, r, R); turned(m3, q, R); switches(m3, q, r, R); moving(m3, q, r, R, S0); rest(cast, m3, q, r, R); bends(m3, q, r, R); passed_on(cast, m3, q, r, R)
