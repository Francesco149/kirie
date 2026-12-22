"""Gates on the exported model: its own points, in the poses that break models (see gates.py for the rules)."""
import itertools, json
import cv2
import numpy as np
from numba import njit
from PIL import Image
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from .ground import ground
from .cast import FEATURES
from .gates import LIM, STANDARD, Cels, name, pct, say
from .look import Shot, _tri, sheet

A = "ParamAngle"; B = "ParamBodyAngle"


class Window:
    """a Shot seen through the window of one sheet of a whole figure: its pixels, its size"""
    def __init__(self, S, at, px, size, sheets=()): self.sheets = set(sheets); self.S, self.at_, self.px = S, np.array(at, float), px; self.W, self.H = size; self.ids, self.T, self.n, self.j = S.ids, S.T, S.n, S.j
    def points(self, k, id): return (self.S.points(k, id) - self.at_) / self.px
    def layers(self, k, box=None, width=700, **o): return self.S.layers(k, (self.at_[0], self.at_[1], self.at_[0] + self.W * self.px, self.at_[1] + self.H * self.px), width, **o)


def body_poses(params, drawn={}):
    """what breaks a body: leans, turns, arms, cloth"""
    arm = lambda a, b, h: {f"ParamArm{c}A": a for c in "LR"} | {f"ParamArm{c}B": b for c in "LR"} | {f"ParamHand{c}": h for c in "LR"}; sw = [p for p in params if p.startswith(("ParamSwing", "ParamBust"))]
    P = [drawn, {B + "X": 10}, {B + "X": -10}, {B + "Z": 10}, {B + "Z": -10}, {B + "Y": 10, "ParamBreath": 1}, {B + "Y": -10}, arm(30, 0, 0), arm(-30, -30, 0), arm(15, 30, 10), arm(0, 30, -10), {p: 1 for p in sw}, {p: -1 for p in sw}, {**{p: 1 for p in sw}, **arm(20, 10, 0), B + "X": 10, B + "Z": -10}]; up = [p for p in params if p.startswith("ParamPose")]; P += [q for p in up for q in ({p: 1}, {p: 1, B + "X": 10, B + "Z": 10}, {p: 1, B + "X": -10, B + "Z": -10})]      # (an arm that is up no longer covers what it hung over)
    return [{k: v for k, v in p.items() if k in params} for p in P]


def poses(params, drawn={}):
    """the first is the drawing itself, which everything is measured from: where she rests with another face (`[rest]`), her parameters are put back for it. In all others she wears her own"""
    P = [dict(drawn)]
    P += [{A + "X": x, A + "Y": y} for x, y in itertools.product((-30, 0, 30), repeat=2) if x or y] + [{A + "Z": z, A + "X": x} for z, x in ((-30, 0), (30, 0), (30, 30), (-30, -30), (30, -30), (-30, 30))]
    P += [{B + "X": 10, A + "X": 30}, {B + "X": -10, A + "X": -30}, {B + "Z": 10, A + "Z": 30}, {B + "Z": -10, A + "Z": -30, A + "Y": 30}, {B + "Y": 10, "ParamBreath": 1, A + "Y": 30}, {B + "Y": -10, A + "Y": -30}]
    sw = [p for p in params if p.startswith(("ParamHair", "ParamSwing", "ParamBust"))]; P += [{p: 1 for p in sw}, {p: -1 for p in sw}, {**{p: 1 for p in sw}, A + "X": 30, A + "Z": -30}, {**{p: -1 for p in sw}, A + "X": -30, A + "Z": 30}]; return P


@njit(cache=True)
def _index(buf, P, T, w, h):
    for k in range(T.shape[0]):
        a, b, c = T[k, 0], T[k, 1], T[k, 2]; ax, ay, bx, by, cx, cy = P[a, 0], P[a, 1], P[b, 0], P[b, 1], P[c, 0], P[c, 1]; D = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
        if abs(D) < 1e-9: continue
        x0, x1 = max(int(np.floor(min(ax, bx, cx) - .5)), 0), min(int(np.ceil(max(ax, bx, cx) + .5)), w); y0, y1 = max(int(np.floor(min(ay, by, cy) - .5)), 0), min(int(np.ceil(max(ay, by, cy) + .5)), h)
        for y in range(y0, y1):
            for x in range(x0, x1):
                px, py = x + .5, y + .5; v = ((px - ax) * (cy - ay) - (cx - ax) * (py - ay)) / D; q = ((bx - ax) * (py - ay) - (px - ax) * (by - ay)) / D
                if v >= -1e-6 and q >= -1e-6 and v + q <= 1 + 1e-6: buf[y, x] = k


def strain(P0, P1, T):
    """per triangle: the largest and smallest stretch, negative when it is turned over"""
    e0 = np.stack([P0[T[:, 1]] - P0[T[:, 0]], P0[T[:, 2]] - P0[T[:, 0]]], -1); e1 = np.stack([P1[T[:, 1]] - P1[T[:, 0]], P1[T[:, 2]] - P1[T[:, 0]]], -1); d = np.linalg.det(e0); ok = np.abs(d) > 1e-6; J = np.zeros_like(e0); J[ok] = e1[ok] @ np.linalg.inv(e0[ok]); s = np.linalg.svd(J, compute_uv=False); det = np.linalg.det(J); return s[:, 0], s[:, 1] * np.sign(det + (det == 0)), ok


def track(S, k, part, pts):
    """where points of the resting drawing are in pose k, carried by the mesh of that part"""
    P0, P1, T = S.points(0, part), S.points(k, part), S.T[S.ids.index(part)]; out = []
    for p in np.atleast_2d(pts):
        a, b, c = P0[T[:, 0]], P0[T[:, 1]], P0[T[:, 2]]; D = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1]); D = np.where(np.abs(D) < 1e-9, 1e-9, D); v = ((p[0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (p[1] - a[:, 1])) / D; q = ((b[:, 0] - a[:, 0]) * (p[1] - a[:, 1]) - (p[0] - a[:, 0]) * (b[:, 1] - a[:, 1])) / D; i = np.argmax(np.minimum(np.minimum(v, q), 1 - v - q)); t = T[i]; out.append(P1[t[0]] * (1 - v[i] - q[i]) + P1[t[1]] * v[i] + P1[t[2]] * q[i])
    return np.array(out)


def check_model(cast, f, R, C=None, far=None, width=640):
    """far: the Cels of a whole figure's sheets, {sheet: Cels}, where they are at hand"""
    m3 = next((cast.run / "model/export").glob("*.model3.json")); info = json.loads((cast.run / "model/parts.json").read_text()); parts = info["cels"]; S = Shot(m3, [{}]); params = [p["id"] for p in S.j["params"]]; drawn = info.get("drawn", {}); PS = poses(params, drawn); S = Shot(m3, PS); C = C or Cels(cast); W, H = S.W, S.H; inner = next((i for i in S.ids if parts.get(i) == "hair_back"), None) if "hair_long" in cast.parts else None
    _motion(cast, S, PS, C, parts, R, width, inner)
    if info.get("sheets"):                                                                 # the rest of a whole figure, sheet by sheet, in poses of its own
        Q = body_poses(params, drawn); F = Shot(m3, Q)
        for c in cast.sheets(): s = json.loads((c.run / "sheet.json").read_text()); _motion(c, Window(F, s["at"], s["px"], s["size"], info["sheets"]), Q, (far or {}).get(c.sheet) or Cels(c), {i: q for i, (sh, q) in info["sheets"].items() if sh == c.sheet}, R, width, only=True)
        _stand(F, Q, f, R, info["sheets"])
        _seams(S, PS, {i: q for i, (_, q) in info["sheets"].items()}, R, " (head)")        # neck and body too: only the head's own poses move the one against the other
    _rest(cast, S, f, R); _turn(S, PS, f, R, W and width / W); _travel(cast, S, PS, f, R, parts); _through(S, PS, f, R); _gap(cast, S, PS, f, R, parts); _torso(cast, m3, f, R, [i for i in S.ids if parts.get(i) == "body"] + [i for i, (_, q) in (info.get("sheets") or {}).items() if q == "body"]); _bend(S, PS, f, R, C); _seat(cast, S, PS, f, R, C, parts); _eyes(m3, f, R); _blink(m3, f, R); _even(cast, m3, f, R, S.j["params"], drawn); _physics(m3, R); _cloth(cast, m3, f, info, R); from . import gates_arms; gates_arms.check(cast, m3, info, f, R); st_ = next((cast.run / "model/export").glob("*.moc3")).stat().st_size / 1e6
    n = sum(v for i, v in zip(S.ids, S.j["verts"]) if i not in info.get("twins", ())); lim = (LIM["verts"], LIM["moc_mb"]) if not info.get("sheets") else (1.4 * LIM["verts"], 2 * LIM["moc_mb"]); R.add("size", "moc3", [n, round(st_, 1)], list(lim), n <= lim[0] and st_ <= lim[1]); return S


def _motion(cast, S, PS, C, parts, R, width, inner=None, only=False):
    """edges that come into view, triangles turned over or torn, two meshes of one drawing that come apart: through all poses, in the window of the cels they are compared with"""
    ids = S.ids; W, H = S.W, S.H; fr = width / W; h = int(round(H * fr)); mil = 1000 / width; bare, folds, st = {}, {}, {}
    # edges a cel has only because something covered it: no ink, hidden at rest
    raw = {}
    for k in C.order:
        if k in ("eye_white", "iris", "lash_low", "crease", "lash_up", "brow", "glasses") or cast.parts[k].get("derived"): continue
        e, ink = C.outline(k); z = e & ~ink & nd.binary_erosion(C.above(k), iterations=2)
        if not only and "hair_back" in C.a and (k == "hair_long" or cast.parts[k].get("rides") == "hair_back"): z &= ~nd.binary_erosion(C.a["hair_back"][..., 3] > 128, iterations=4)      # (with more hair right behind it an edge is no bare edge)
        lab, n = nd.label(z, np.ones((3, 3))); z &= np.isin(lab, 1 + np.flatnonzero(nd.sum(z, lab, range(1, n + 1)) > .008 * C.W)) if n else z; raw[k] = np.repeat(nd.binary_dilation(z).astype(np.float32)[..., None], 4, 2)
    ghost = (0.0, 0, (0, 0, 0, 0))
    for k in range(S.n):
        L = S.layers(k, None, width); over = np.ones((h, width), np.float32)
        if inner:                                                                          # ghost: with long hair the inside never has an outline of its own
            rest_ = np.zeros((h, width), bool); mine = rest_.copy()
            for id, a in L:
                if id == inner: mine = a[..., 3] > .5
                else: rest_ |= a[..., 3] > .5
            g = nd.binary_opening(mine & ~rest_, iterations=1); sil = nd.binary_fill_holes(nd.binary_closing(np.pad(rest_, 12), iterations=6))[12:-12, 12:-12]; g &= ~sil; v = 1e4 * g.sum() / (width * h)
            if v > ghost[0]: ghost = (v, k, _b(g))
        for id, a in reversed(L):
            see = a[..., 3] * over; d = ids.index(id); q = parts.get(id)
            if q in raw and raw[q].any() and k:
                b, c = np.zeros((h, width, 4), np.float32), np.zeros((h, width), np.uint8); _tri(b, c, S.points(k, id) * fr, S.points(0, id) / [W, H] * [C.W, C.H], S.T[d], raw[q], width, h); z = (b[..., 0] * 255 * over * (a[..., 3] > .2) > .45); lab, n = nd.label(z, np.ones((3, 3)))
                if n:
                    s = nd.sum(z, lab, range(1, n + 1)); i = int(np.argmax(s)); v = float(s[i]) * mil / 2.4                  # the marks are about two pixels wide
                    if v > bare.get(q, (0,))[0]: o = nd.find_objects(lab)[i]; bare[q] = (v, k, (o[1].start, o[0].start, o[1].stop, o[0].stop))
            if k and see.max() > .05 and (not only or q) and not id.startswith(("Mouth", "Line", "Lip", "Teeth", "Tongue", "HairShadow", "NeckShadow", "Cheek")):
                s1, s2, ok = strain(S.points(0, id), S.points(k, id), S.T[d]); ix = np.full((h, width), -1, np.int64); _index(ix, S.points(k, id) * fr, S.T[d], width, h); z = (ix >= 0) & (see > .3); t = ix[z]
                if len(t):
                    fl = np.zeros((h, width), bool); fl[z] = s2[t] < 0; v = 1e4 * fl.sum() / (width * h)
                    if v > folds.get(id, (0,))[0]: folds[id] = (v, k, _b(fl))
                    if len(t) > 80:
                        hi, lo = float(np.percentile(s1[t], 99)), float(np.percentile(np.abs(s2[t]), 1)); w = max(hi / LIM["stretch"], LIM["squash"] / max(lo, 1e-3))
                        if w > st.get(id, (0,))[0]: st[id] = (w, k, round(hi, 2), round(lo, 2))
            over *= 1 - a[..., 3]
    if only:                                                                               # at rest the meshes of a sheet are its cels, nothing moved
        a = C.stack(); L = dict(S.layers(0, None, width)); c = np.empty((h, width, 3), np.float32); c[:] = C.bg
        for id, l in S.layers(0, None, width):
            if id in (S.sheets if cast.sheet == "body" else parts): c = l[..., :3] * 255 + c * (1 - l[..., 3:])
        for g in C.guests[1]: g = cv2.resize(g, (width, h), interpolation=cv2.INTER_AREA); c = g[..., :3] + c * (1 - g[..., 3:] / 255)
        d = nd.binary_opening(nd.uniform_filter(np.abs(cv2.resize(a, (width, h), interpolation=cv2.INTER_AREA) - c).max(-1), 3) > 58, iterations=1); d[:int(.06 * h) if cast.sheet == "body" else 0] = False; v = 1e4 * d.sum() / d.size; R.add("rest", cast.sheet, round(v, 1), LIM["rest_total"], v <= LIM["rest_total"], [pct(_b(d), (width, h))] if v > LIM["rest_total"] else [], note="the model at rest against this sheet's cels")
    _seams(S, PS, parts, R)
    pv = lambda k: json.dumps({a.replace("Param", ""): b for a, b in PS[k].items()}).replace('"', "") if len(PS[k]) < 5 else f"pose {k}"
    for q in raw:
        v, k, b = bare.get(q, (0, 0, (0, 0, 0, 0))); ok = v <= LIM["bare_run"] or getattr(R, "ink", 1) < .5
        R.add("bare", q, round(v, 1), LIM["bare_run"], ok, [] if ok else [pct(b, (width, h))], note="" if ok else f"an unfinished edge comes into view at {pv(k)}", ticket=f"{name(cast, q).capitalize()} has to go on further underneath what covers it: its edge there is not a drawn end. It continues by another 10% of the canvas and closes with its own ink outline.")
    for id, (v, k, b) in folds.items(): R.add("fold", id, round(v, 2), LIM["fold"], v <= LIM["fold"], [pct(b, (width, h))] if v > LIM["fold"] else [], note=f"turned over at {pv(k)}" if v > LIM["fold"] else "")
    if inner: R.add("ghost", "hair_back", round(ghost[0], 1), LIM["ghost"], ghost[0] <= LIM["ghost"], [pct(ghost[2], (width, h))] if ghost[0] > LIM["ghost"] else [], note=f"the inner hair looks out behind the long hair at {pv(ghost[1])}" if ghost[0] > LIM["ghost"] else "")
    for id, (w, k, hi, lo) in st.items(): R.add("stretch", id, [hi, lo], [LIM["stretch"], LIM["squash"]], w <= 1, note=f"at {pv(k)}" if w > 1 else "")


def _seams(S, PS, parts, R, tag=""):
    seam = {}                                                                              # two meshes over one drawing: where they share a point at rest they share it in every pose
    for q in {v for v in parts.values()}:
        for i, j in itertools.combinations([i for i in S.ids if parts.get(i) == q], 2):
            d, n = cKDTree(S.points(0, i)).query(S.points(0, j)); s = np.flatnonzero(d < .05)
            if len(s): v = [float(np.hypot(*(S.points(k, i)[n[s]] - S.points(k, j)[s]).T).max()) for k in range(S.n)]; k = int(np.argmax(v)); seam[f"{i}+{j}"] = (v[k], k)
    for id, (v, k) in seam.items(): R.add("seam", id + tag, round(v, 2), LIM["seam_px"], v <= LIM["seam_px"], note=f"two meshes of one drawing come apart at {json.dumps(PS[k])}" if v > LIM["seam_px"] else "")


def _b(z): ys, xs = np.nonzero(z); return (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1) if len(xs) else (0, 0, 0, 0)


def _rest(cast, S, f, R):
    """the finished model at rest is the master: all of it, and by itself the mouth, which no cel gate sees (code draws it)"""
    M = np.asarray(Image.open(cast.master).convert("RGB")); w = S.W // 3; m = cv2.resize(M, (w, S.H // 3), interpolation=cv2.INTER_AREA).astype(int); a = cv2.resize(S.draw(0, None, w, bg=tuple(int(v) for v in ground(m))), (w, S.H // 3)).astype(int); D = np.abs(a - m).max(-1); z = nd.binary_opening(nd.uniform_filter(D.astype(np.float32), 3) > 58, iterations=1); h = f["head"]; yy, xx = np.mgrid[:m.shape[0], :w] * 3; z &= ~((np.abs(xx - h["cx"]) < .9 * h["R"]) & (yy > h["chin"] - .5 * h["R"]) & (yy < h["chin"] + .45 * h["R"]) & (m.mean(-1) < a.mean(-1) - 20))      # the master's own shadow under the chin is not wanted: the rig throws one that moves
    info = json.loads((cast.run / "model/parts.json").read_text()); far = info.get("sheets") or {}
    if far:                                                                                # a whole figure's body is drawn anew on its own sheet and measured there: here only what lies on it, the head and the hair
        top = np.zeros(z.shape, bool)
        for id, a_ in S.layers(0, None, w): al = cv2.resize(a_[..., 3], (w, S.H // 3)) > .5; top = (top & ~al) if id in far else (top | al)
        z &= nd.binary_erosion(top, iterations=2)
    v = 1e4 * z.sum() / z.size; R.add("rest", "model", round(v, 1), LIM["rest_total"], v <= LIM["rest_total"], [pct(_b(z), (z.shape[1], z.shape[0]))] if v > LIM["rest_total"] else [], note="the model at rest against the master, hundredths of a percent of the canvas")
    if f.get("mouth"):
        L = np.array(f["mouth"]["line"]) / 3; hw = np.ptp(L[:, 0]) / 2; y0, y1, x0, x1 = int(L[:, 1].min() - .55 * hw), int(L[:, 1].max() + .6 * hw), int(L[:, 0].min() - .15 * hw), int(L[:, 0].max() + .15 * hw); d = nd.uniform_filter(D[y0:y1, x0:x1].astype(np.float32), 3); v = float((d > 40).mean()); R.add("rest", "mouth", round(v, 3), LIM["rest_mouth"], v <= LIM["rest_mouth"], [pct((x0, y0, x1, y1), (w, S.H // 3))] if v > LIM["rest_mouth"] else [], note="the closed mouth does not look like the master's" if v > LIM["rest_mouth"] else "")


def _turn(S, PS, f, R, fr):
    h = f["head"]; fw = 2 * h["R"]; at = {(p.get(A + "X", 0), p.get(A + "Y", 0)): k for k, p in enumerate(PS) if set(p) <= {A + "X", A + "Y"}}; n0 = np.array(f["nose"]); d = [float(track(S, at[x, 0], "Head", n0)[0][0] - n0[0]) / fw for x in (30, -30)]; lo, hi = LIM["nose_turn"]
    R.add("turn", "nose", [round(v, 3) for v in d], LIM["nose_turn"], lo <= d[0] <= hi and lo <= -d[1] <= hi and abs(d[0] + d[1]) < .03, note="how far the nose travels, in face widths, right and left")
    for x, far, near in ((30, "EyeWhiteL", "EyeWhiteR"), (-30, "EyeWhiteR", "EyeWhiteL")):
        w = [np.ptp(S.points(at[x, 0], e)[:, 0]) / np.ptp(S.points(0, e)[:, 0]) for e in (far, near)]; q = float(w[0] / w[1]); R.add("turn", f"far eye {x}", round(q, 2), LIM["far_eye"], LIM["far_eye"][0] <= q <= LIM["far_eye"][1], note="far eye's width against the near one's, both against rest")
    worst = (0, 0)
    for (x, y), k in at.items():
        L = dict(S.layers(k, (h["cx"] - 1.6 * h["R"], h["crown"], h["cx"] + 1.6 * h["R"], h["chin"] + .3 * h["R"]), 500, only={"Head", "EyeWhiteL", "EyeWhiteR"})); off = sum(float((L[e][..., 3] * (L["Head"][..., 3] < .5)).sum()) for e in ("EyeWhiteL", "EyeWhiteR") if e in L); worst = max(worst, (off, k))
    R.add("turn", "eyes on face", round(worst[0]), 6, worst[0] <= 6, note="eye white drawn beside the face" if worst[0] > 6 else "")


def _bend(S, PS, f, R, C):
    """a strand that falls over the forehead curves evenly when she turns. A corner in the depth of the hair shows as a hard bend in every strand at one height"""
    h = f["head"]; r = h["R"]; H = h["chin"] - h["crown"]; at = {(p.get(A + "X", 0), p.get(A + "Y", 0)): k for k, p in enumerate(PS) if set(p) <= {A + "X", A + "Y"}}; eye = np.mean([e["bot"][1] for e in f["eyes"].values()]); y = np.linspace(h["crown"] + .06 * H, eye - .16 * H, 34); w = max(2, int(round(.07 * H / (y[1] - y[0])))); worst = (0.0, 0, 0)
    if "HairFront" not in S.ids: return
    q = C.W / S.W; see = nd.binary_erosion(C.a["hair_front"][..., 3] > 128, iterations=2) & ~C.above("hair_front")
    for x in h["cx"] + np.linspace(-.55, .55, 9) * r:
        P = np.c_[np.full(len(y), x), y]; on = see[np.clip((y * q).astype(int), 0, see.shape[0] - 1), int(x * q)]; lab, n = nd.label(on)
        if not n: continue
        run = np.flatnonzero(lab == 1 + np.argmax(nd.sum(on, lab, range(1, n + 1)))); P = P[run]      # the longest piece of hair on this line that can be seen
        if len(P) < 3 * w: continue
        for k in (at[30, 0], at[-30, 0]):
            an = np.degrees(np.arctan(np.gradient(nd.gaussian_filter1d(track(S, k, "HairFront", P)[:, 0] - x, 1.2, mode="nearest"), P[:, 1]))); d = np.abs(an[w:] - an[:-w])[1:-1]; i = int(d.argmax()); worst = max(worst, (float(d[i]), k, float(P[i + 1 + w // 2, 1])))
    R.add("bend", "hair_front", round(worst[0], 1), LIM["bend"], worst[0] <= LIM["bend"], note="" if worst[0] <= LIM["bend"] else f"the fringe bends {worst[0]:.0f} degrees at {100 * worst[2] / S.H:.0f}% of the height when she turns")


def _seat(cast, S, PS, f, R, C, parts):
    """what is worn on the head goes with the hair it touches. It may lie further forward and lead a little; when it lags behind, or the hair slides through under it, it floats"""
    h = f["head"]; r = h["R"]; at = {(p.get(A + "X", 0), p.get(A + "Y", 0)): k for k, p in enumerate(PS) if set(p) <= {A + "X", A + "Y"}}; q = C.W / S.W
    if "HairFront" not in S.ids: return
    hair = C.a["hair_front"][..., 3] > 128
    for id, k in parts.items():
        p = cast.parts.get(k, {})
        if id not in S.ids or k in STANDARD or k in FEATURES or p.get("derived") or p.get("on") == "body" or p.get("rides") in ("ear", "hair_back", "head") or p.get("shape") == "brim" or k in ("glasses", "hair_long"): continue
        m = C.a[k][..., 3] > 128; rim = m & ~nd.binary_erosion(m, iterations=2) & nd.binary_erosion(hair, iterations=2)
        if rim.sum() < 20: rim = m & nd.binary_dilation(hair, iterations=2)
        if rim.sum() < 20: continue
        ys, xs = np.nonzero(rim); i = np.linspace(0, len(xs) - 1, 40).astype(int); P = np.c_[xs[i], ys[i]] / q; lag, lead = [], []
        for (x, y), ax in (((30, 0), 0), ((-30, 0), 0), ((0, 30), 1), ((0, -30), 1)):
            d = (track(S, at[x, y], id, P) - track(S, at[x, y], "HairFront", P))[:, ax] * (np.sign(x) if x else -np.sign(y)) / r; lag.append(float(np.percentile(-d, 75))); lead.append(float(np.percentile(d, 75)))
        v = [round(max(lag), 3), round(max(lead), 3)]; ok = v[0] <= LIM["seat_lag"] and v[1] <= LIM["seat_lead"]; R.add("seat", k, v, [LIM["seat_lag"], LIM["seat_lead"]], ok, note="" if ok else "it does not move as if it sat on the head: " + ("it stays behind the hair under it" if v[0] > LIM["seat_lag"] else "it runs ahead of the hair under it") + " (half face widths)")


def _gap(cast, S, PS, f, R, parts):
    """right under the chin there is the neck or a collar, however she turns and nods; not the background, and not the hair behind her"""
    h = f["head"]; r = h["R"]; worst = (0.0, 0); body = {i for i in S.ids if i.startswith(("Body", "Neck")) or cast.parts.get(parts.get(i), {}).get("on") == "body"}      # (what she wears round the neck is no hole)
    for k in [k for k, p in enumerate(PS) if {a for a, v in p.items() if v} <= {A + "X", A + "Y"}]:
        x, y = track(S, k, "Head", [[h["cx"], h["chin"] - .03 * r]])[0]; x -= .4 * (x - h["cx"]); see = np.zeros((60, 60), np.float32)      # towards the neck
        for id, a in S.layers(k, (x - .11 * r, y, x + .11 * r, y + .22 * r), 60, only=body): see = np.maximum(see, a[:60, :60, 3])
        worst = max(worst, (float((see < .5).mean()), k))
    R.add("gap", "neck", round(worst[0], 3), LIM["gap"], worst[0] <= LIM["gap"], note="" if worst[0] <= LIM["gap"] else f"a hole between chin and neck at {json.dumps(PS[worst[1]])}")


def _stand(S, Q, f, R, sheets):
    """she stands on her soles: whatever the body does they stay where they are; and an arm keeps its length, however it is moved"""
    r = f["head"]["R"]; id = next((i for i, (sh, q) in sheets.items() if q == "legs"), None)
    if id: p = S.points(0, id); low = p[:, 1] > p[:, 1].max() - .25 * r; v = [float(np.hypot(*(S.points(k, id) - p)[low].T).max()) / r for k in range(S.n)]; k = int(np.argmax(v)); R.add("stand", "legs", round(v[k], 3), LIM["sole"], v[k] <= LIM["sole"], note="" if v[k] <= LIM["sole"] else f"the feet slide at {json.dumps(Q[k])}")
    for id, (sh, q) in sheets.items():
        if q not in ("arm_r", "arm_l"): continue
        p = S.points(0, id); a, b = p[:, 1].argmin(), p[:, 1].argmax(); n0 = np.hypot(*(p[a] - p[b])); straight = [k for k in range(S.n) if not any(Q[k].get(f"ParamArm{c}B") for c in "LR")]; v = max((abs(np.hypot(*(S.points(k, id)[a] - S.points(k, id)[b])) / n0 - 1), k) for k in straight); R.add("stand", q, round(float(v[0]), 3), LIM["arm"], v[0] <= LIM["arm"], note="" if v[0] <= LIM["arm"] else f"the arm changes its length at {json.dumps(Q[v[1]])}")


def _torso(cast, m3, f, R, ids):
    """chest: when her breasts swing, all of each swings: the drawn underside goes at least about half as far as the tip, while the collarbone and the ribs below stay. aslant: when the body turns it turns; the line down its middle does not lean over, in degrees. ids: the meshes of the torso"""
    from .pose import Chest
    h = f["head"]; r = h["R"]; b = cast.opt("bust"); t = lambda **k: {f"ParamBust{s}{a}": v for s in "LR" for a, v in k.items()}; P = [{}, {B + "X": 10}, {B + "X": -10}] + ([t(Y=1), t(Y=-1), t(X=1), t(X=-1)] if b else []); S = Shot(m3, P); cx = cast.opt("body_cx", h["cx"])
    def follow(p):
        """a point of the drawing through all poses, on the mesh that holds it"""
        def inside(i): q, T = S.points(0, i), S.T[S.ids.index(i)]; a, b_, c = q[T[:, 0]], q[T[:, 1]], q[T[:, 2]]; k = lambda u, v: (v[:, 0] - u[:, 0]) * (p[1] - u[:, 1]) - (v[:, 1] - u[:, 1]) * (p[0] - u[:, 0]); w = np.stack([k(a, b_), k(b_, c), k(c, a)]); return bool(((w >= 0).all(0) | (w <= 0).all(0)).any())
        i = next((i for i in ids if inside(i)), None); return None if i is None else np.array([track(S, k, i, p)[0] for k in range(S.n)]) - p
    low = S.H * .985 if S.full[3] <= 1.2 * S.H else h["chin"] + 4.6 * r; a = follow([cx, h["chin"] + 1.35 * r]); c = next((q for y in np.linspace(low, h["chin"] + 2.6 * r, 9) if (q := follow([cx, low := float(y)])) is not None), None)
    if a is not None and c is not None: v = max(abs(np.degrees(np.arctan((a[k, 0] - c[k, 0]) / (low - h["chin"] - 1.35 * r)))) for k in (1, 2)); R.add("aslant", "body", round(float(v), 1), LIM["aslant"], v <= LIM["aslant"], note="" if v <= LIM["aslant"] else "turning, she leans over sideways like a wet box: below the chest too little goes along")
    if not b: return
    C = Chest(b, (S.W, S.H)); vol, still, far = [], [], []
    for i in (0, 1):
        tip, und = follow(C.at[i]), follow(C.under[i] - [0, .06 * C.ry[i]]); rest = [q for q in (follow([C.mid, C.at[i, 1] - 2.1 * C.ry[i]]), follow([C.under[i, 0], C.under[i, 1] + (C.hang + .12) * C.ry[i]])) if q is not None]
        if tip is None or und is None: continue
        d = lambda q, k: float(np.hypot(*q[k])); vol += [d(und, k) / max(d(tip, k), 1e-6) for k in (3, 4)]; still += [d(q, k) / max(d(tip, k), 1e-6) for q in rest for k in (3, 4, 5, 6)]; far += [d(tip, k) / C.ry[i] for k in (3, 4)]
    if vol: R.add("chest", "volume", round(min(vol), 2), LIM["chest_volume"], min(vol) >= LIM["chest_volume"], note="how far the drawn underside goes, as a share of the tip's way" + ("" if min(vol) >= LIM["chest_volume"] else ": only the upper part of her breasts moves, the rest is stuck to the ribs"))
    if still: R.add("chest", "ribs", round(max(still), 2), LIM["chest_still"], max(still) <= LIM["chest_still"], note="how far collarbone and ribs go along, as a share of the tip's way")
    if far: v = min(far) / max(C.give, .1); R.add("chest", "travel", round(v, 2), LIM["chest_travel"], v >= LIM["chest_travel"], note="the tip's way at full swing, in half heights of a breast")


def _cloth(cast, m3, f, info, R):
    """a wide sleeve whose cloth hangs on below the hand hangs wherever the arm goes: by how many degrees it leaves the vertical"""
    from . import whole
    from .pose import Arm
    from .rig import cel
    mine = {q: i for i, (sh, q) in (info.get("sheets") or {}).items() if q in ("arm_r", "arm_l")}; far = whole.parts(cast) if mine else {}
    for q, id in mine.items():
        c, box = far[q]; a = cel(c, q); A = Arm(a[..., 3], box, -1 if q == "arm_r" else 1, f["head"]["cx"], {k: np.array(v) * f["size"] for k, v in c.parts[q].get("joints", {}).items()})
        if not A.hangs(a[..., 3], box): continue
        s = q[-1].upper(); P = [{}, {f"ParamArm{s}A": 30}, {f"ParamArm{s}B": 30}, {f"ParamArm{s}A": 30, f"ParamArm{s}B": 30}, {f"ParamArm{s}A": 20, f"ParamArm{s}B": 10}]; S = Shot(m3, P); al = a[..., 3] > 128; end = float(np.flatnonzero(al.sum(1) > 4)[-1]) * box[2] + box[1]; mid = lambda y: [float(np.flatnonzero(al[int((y - box[1]) / box[2])]).mean()) * box[2] + box[0], y]; J = [mid(A.Wr[1] + t * (end - A.Wr[1])) for t in (.55, .92)]
        v = [track(S, k, id, J) for k in range(S.n)]; d = [abs(float(np.degrees(np.arctan2(*(p[1] - p[0])) - np.arctan2(*(v[0][1] - v[0][0]))))) for p in v]; k = int(np.argmax(d)); ok = d[k] <= LIM["cloth"]; R.add("cloth", id, round(d[k], 1), LIM["cloth"], ok, note="" if ok else f"the cloth below her hand goes with the arm instead of hanging, by this many degrees at {P[k]}")


def _through(S, PS, f, R, width=520):
    """background seen through the head when she turns or tilts, where there was none at rest: beside an ear, between the hair and what it is tied into. A gap that is drawn (lace, an open curl) goes with the mesh it is drawn on: carried back to rest by that mesh it is a gap there too. So a pixel counts only when every part round it says that something covered this place at rest. In percent of a square as wide as half the face"""
    h = f["head"]; r = h["R"]; box = (h["cx"] - 2 * r, h["crown"] - .5 * r, h["cx"] + 2 * r, h["chin"] + 1.2 * r); q = width / (box[2] - box[0]); o = np.array(box[:2]); out = []
    def look(k):
        al, top = None, None
        for id, a in S.layers(k, box, width):
            if al is None: al, top = np.zeros(a.shape[:2], np.float32), np.full(a.shape[:2], -1)
            top[a[..., 3] > .5] = S.ids.index(id); al = np.maximum(al, a[..., 3])
        return al, top
    rest = look(0)[0] > .5; full = nd.binary_erosion(rest, iterations=2)                  # (a hair's breadth beside an edge is not covered)
    def solid(a): z = np.pad(a[..., 3], 8); return z[z > .1].size and (z > .9).sum() / nd.binary_closing(z > .1, iterations=5).sum() > .72
    lace = {S.ids.index(id) for id, a in S.layers(0, box, width) if not solid(a) and not id.startswith(("Eye", "Iris", "Lash", "Brow", "Crease", "Line", "Lip", "Mouth", "SkinTint"))}      # what one can see through anyway: a veil, lace, glasses
    for k, p in enumerate(PS):
        if not p or not {a for a, v in p.items() if v} <= {A + c for c in "XYZ"}: continue
        al, top = look(k); hole = nd.binary_opening(nd.binary_fill_holes(al > .5) & (al < .5), iterations=1); lab, n = nd.label(hole); bad = np.zeros_like(hole)
        for i, w in enumerate(nd.find_objects(lab)):
            w = tuple(slice(max(s.start - 4, 0), s.stop + 4) for s in w); z = lab[w] == i + 1; rim = nd.binary_dilation(z, iterations=3) & ~z; ids, n_ = np.unique(top[w][rim], return_counts=True); ids = [d for d, c in zip(ids, n_) if d >= 0 and c > .08 * rim.sum()]; ys, xs = np.nonzero(z); P = np.c_[xs + w[1].start, ys + w[0].start] / q + o; ok = np.ones(len(P), bool)
            if lace & set(ids): continue
            for d in ids:
                a, b = S.points(k, S.ids[d]), S.points(0, S.ids[d]); g, j = cKDTree(a).query(P, k=min(4, len(a))); g = 1 / (g + 1e-3); Q = P - ((a - b)[j] * g[..., None]).sum(1) / g.sum(1)[:, None]; u = np.round((Q - o) * q).astype(int); ok &= full[np.clip(u[:, 1], 0, full.shape[0] - 1), np.clip(u[:, 0], 0, width - 1)]
            hd = S.points(k, "Head"), S.points(0, "Head"); g, j = cKDTree(hd[0]).query(P); Q = P - (hd[0] - hd[1])[j]; ok &= (np.abs(Q[:, 0] - h["cx"]) < 1.35 * r) & (Q[:, 1] < h["chin"])      # (below the chin hair and neck may part as they like)
            bad[ys[ok] + w[0].start, xs[ok] + w[1].start] = True
        bad = nd.binary_opening(bad, iterations=1); b = _b(bad); out.append((100 * float(bad.sum()) / (q * r) ** 2, k, [100 * v / m for v, m in zip((b[0] / q + o[0], b[1] / q + o[1], b[2] / q + o[0], b[3] / q + o[1]), (S.W, S.H, S.W, S.H))]))
    v, k, w = max(out, default=(0.0, 0, [])); R.add("window", "head", round(v, 2), LIM["window"], v <= LIM["window"], [w] if v > LIM["window"] else [], note=f"the background shows through at {json.dumps({a[10:]: b for a, b in PS[k].items()})}: what lies there ends where something lay on it at rest" if v > LIM["window"] else ""); return out


def _travel(cast, S, PS, f, R, parts):
    """what is behind the head's axis travels less than the face, whichever way she turns, or it seems to slide the wrong way; and what hangs below the shoulders lies on the back and hardly follows the head at all"""
    h = f["head"]; at = {tuple(sorted((a, b) for a, b in p.items() if b)): k for k, p in enumerate(PS)}; pose = lambda **k: at[tuple(sorted((A + a, b) for a, b in k.items()))]; r = h["R"]; kx, ky, kz = pose(X=30), pose(Y=-30), pose(Z=30)
    def go(id, k, axis, lo, hi): p = S.points(0, id); s = (p[:, 1] > lo) & (p[:, 1] < hi); return abs(float(np.median((S.points(k, id) - p)[s, axis]))) / r if s.sum() > 8 else None
    rise = -float((track(S, pose(Y=30), "Head", [h["cx"], h["chin"] - .06 * r])[0] - [h["cx"], h["chin"] - .06 * r])[1]) / r; R.add("neck", "head", round(rise, 3), LIM["neck"], rise <= LIM["neck"], note="" if rise <= LIM["neck"] else "looking up lifts the chin so far that the neck grows long, in half face widths")
    face = (go("Head", kx, 0, h["crown"], h["chin"]), go("Head", ky, 1, h["crown"], h["chin"]))
    for id, q in parts.items():
        p = cast.parts.get(q, {})
        if id not in S.ids or p.get("on") == "body" or not (q in ("hair_back", "hair_long") or p.get("rides") == "hair_back"): continue
        v = [go(id, kx, 0, h["crown"], h["chin"] + .3 * r), go(id, ky, 1, h["crown"], h["chin"] + .3 * r)]; v = [a / b for a, b in zip(v, face) if a is not None]
        if v: ok = max(v) <= LIM["behind"]; R.add("travel", q, [round(x, 2) for x in v], LIM["behind"], ok, note="" if ok else "it lies behind the head and travels with the face, or past it: turning and nodding, as a share of the face's way")
        if q == "hair_long" and (w := [x for x in (go(id, kx, 0, h["chin"] + 2.4 * r, 1e9), go(id, kz, 0, h["chin"] + 2.4 * r, 1e9)) if x is not None]): ok = max(w) <= LIM["back"]; R.add("travel", q + " low", [round(x, 2) for x in w], LIM["back"], ok, note="" if ok else "the hair on her back goes with the head instead of the body, in half face widths")


def _eyes(m3, f, R):
    O = lambda o, s: {f"ParamEye{x}Open": o for x in "LR"} | {f"ParamEye{x}Smile": s for x in "LR"}; P = [O(o, s) for s in (0, 1) for o in (0, .2, .4, .6, .8, 1)] + [{A + "X": 30, A + "Y": 30, **O(0, 0)}]; S = Shot(m3, P); h = f["head"]; ey = np.mean([e["bot"][1] for e in f["eyes"].values()]); box = (h["cx"] - h["R"], ey - .7 * h["R"], h["cx"] + h["R"], ey + .3 * h["R"]); wd = 1100; px = (box[2] - box[0]) / wd
    shut, gap = 0.0, (0.0, "")
    for k, p in enumerate(P):
        L = S.layers(k, box, wd); over = np.ones(L[0][1].shape[:2], np.float32); see = {}
        for id, a in reversed(L):
            if id.startswith(("Hair", "Cord", "Swing")): continue
            see[id] = a[..., 3] * over; over *= 1 - a[..., 3]
        if p["ParamEyeLOpen"] == 0: shut = max(shut, sum(float(v.sum()) for i, v in see.items() if i.startswith(("EyeWhite", "Iris"))) * 100 / (wd * wd))
        else:
            for c in "LR":
                w = (see.get(f"EyeWhite{c}", 0 * over) + see.get(f"Iris{c}", 0 * over)) > .5; l = dict(L).get(f"LashUp{c}"); cols = np.flatnonzero(w.any(0))
                if l is None or len(cols) < 12: continue
                g = []
                for x in cols[len(cols) // 10: -max(1, len(cols) // 10)]:
                    y = int(np.argmax(w[:, x])); u = np.flatnonzero(l[:y + 1, x, 3] > .4); g.append((y - u[-1] - 1) * px if len(u) else 0)
                v = float(np.percentile(g, 92)) if g else 0.0; gap = max(gap, (v, f"open {p['ParamEyeLOpen']} smile {p['ParamEyeLSmile']}"))
    Q = [{}] + [{f"ParamEyeBall{a}": v} for a in "XY" for v in (1, -1)]; G = Shot(m3, Q); part = []                 # the gaze: whichever way she looks, as much of the one iris shows as of the other, and neither goes under a lid
    for k in range(G.n):
        L = dict(G.layers(k, box, 700)); part.append([float((L[f"Iris{c}"][..., 3] * (1 - L[f"LashUp{c}"][..., 3])).sum()) if f"Iris{c}" in L and f"LashUp{c}" in L else 1.0 for c in "LR"])
    w = min((min(part[k][c] / max(part[0][c], 1) for c in (0, 1)), k) for k in range(1, G.n)); R.add("gaze", "eyes", round(w[0], 2), LIM["gaze"], w[0] >= LIM["gaze"], note="" if w[0] >= LIM["gaze"] else f"an iris goes under its lid at {json.dumps(Q[w[1]])}")
    R.add("shut", "eyes", round(shut, 3), LIM["shut_white"], shut <= LIM["shut_white"], note="eye white or iris showing in a shut eye" if shut > LIM["shut_white"] else ""); R.add("lid", "eyes", round(gap[0], 1), LIM["lid_gap_px"], gap[0] <= LIM["lid_gap_px"], note=f"skin between the lash and the white at {gap[1]}" if gap[0] > LIM["lid_gap_px"] else "")


def _blink(m3, f, R):
    """a slow blink, looked at where the open lash gives way to the shut one. ghost lash: two lashes at once, both half transparent. leak: iris or white over or beside the shut lash (a mask does not ask how opaque it is, so an iris can outlive its white)"""
    O = lambda o, s=0: {f"ParamEye{x}Open": o for x in "LR"} | {f"ParamEye{x}Smile": s for x in "LR"}; low = [(o, s) for o in (0, .03, .05, .08) for s in (0, .5, 1)]; way = [.05, .06, .07, .075, .08, .085, .095, .1, .11, .12, .14]; P = [O(1)] + [O(*q) for q in low] + [O(o) for o in way]; S = Shot(m3, P)
    h = f["head"]; r = h["R"]; ey = np.mean([e["bot"][1] for e in f["eyes"].values()]); box = (h["cx"] - r, ey - .7 * r, h["cx"] + r, ey + .3 * r); wd = 1100; px = 2 * r / wd; eye = sum((e["x"][1] - e["x"][0]) * (e["bot"][1] - e["top"]) for e in f["eyes"].values()) / px ** 2; leak, two = (0.0, 0), (0.0, 0)
    for k in range(1, S.n):
        L = S.layers(k, box, wd); over = np.ones((int(round(wd / 2)), wd), np.float32); ink = 1 - over
        if k <= len(low):
            v = 0.0
            for id, a in reversed(L):
                if id.startswith(("Hair", "Cord", "Swing")): continue
                if id.startswith(("EyeWhite", "Iris")): v += float((a[..., 3] * over).sum())
                over = over * (1 - a[..., 3])
            leak = max(leak, (100 * v / eye, k)); continue
        for id, a in L:
            if id.startswith(("LashUp", "LashShut")) and not id.endswith("Over"): ink = 1 - (1 - ink) * (1 - a[..., 3])
        two = max(two, (float(nd.binary_opening((ink > .2) & (ink < .85), iterations=1).sum() / max((ink > .1).sum(), 1)), k))
    at = lambda k: f"open {P[k]['ParamEyeLOpen']} smile {P[k]['ParamEyeLSmile']}"
    R.add("ghost lash", "eyes", round(two[0], 2), LIM["ghost_lash"], two[0] <= LIM["ghost_lash"], note=f"the lashes are half transparent at {at(two[1])}" if two[0] > LIM["ghost_lash"] else ""); R.add("leak", "eyes", round(leak[0], 2), LIM["leak"], leak[0] <= LIM["leak"], note=f"iris or white shows at a shut lash at {at(leak[1])}, in percent of the eye" if leak[0] > LIM["leak"] else "")


def _even(cast, m3, f, R, params, drawn):
    """both sides of the finished face, as they are drawn on screen, laid on each other in a mirror: at rest, in every expression, with the brows at both ends"""
    from . import even
    P = even.shown(m3, params, drawn); S = Shot(m3, [p for _, p in P]); h = f["head"]; r = h["R"]; ey = np.mean([e["bot"][1] for e in f["eyes"].values()]); box = (h["cx"] - 1.3 * r, ey - 1.2 * r, h["cx"] + 1.3 * r, ey + .4 * r); wd = 1300; px = 2.6 * r / wd; side = {"R": "L", "L": "R"}; bad = {}
    def pts(L, n):
        q = {}
        for c, s in side.items():
            a = L.get(n + c)
            if a is None: return None
            ys, xs = np.nonzero(a[..., 3] > .1); q[s] = (np.c_[xs + .5, ys + .5] * px + box[:2], a[ys, xs, 3].astype(float))
        return q if min(len(p) for p, _ in q.values()) > 60 else None
    M = None
    for i, (n, _) in enumerate(P):
        L = dict(S.layers(i, box, wd, only={x + c for x in ("Brow", "EyeWhite", "LashUp", "LashShut", "LashLow") for c in "LR"}))
        if M is None: M = even.Mirror(f, {k: q for k, x in (("eye_white", "EyeWhite"), ("lash_up", "LashUp"), ("lash_low", "LashLow")) if (q := pts(L, x))})
        up, shut = pts(L, "LashUp"), pts(L, "LashShut")
        for part, q, lim in (("brow", pts(L, "Brow"), LIM["even_model"]), ("lash_up", max((x for x in (up, shut) if x), key=lambda x: x["L"][1].sum(), default=None), {k: v for k, v in LIM["even"].items() if k not in ("thick", "shape")})):
            if q is None or cast.parts.get(part, {}).get("odd"): continue
            two = even.pair(M, q, px); d = even.differ(two["L"], two["R"]); v, _ = even.worst(d, lim); bad[part] = max(bad.get(part, (0, "", "")), (v, n, even.words(d, lim)))
    for part, (v, n, say) in bad.items(): R.add("even", {"brow": "brows on screen", "lash_up": "lids on screen"}[part], round(v, 2), 1, v <= 1, note=f"at {n}: {say}" if v > 1 else "")


def _physics(m3, R):
    n = 60; fr = [{A + "X": 25 * np.sin(t / n * 2 * np.pi * 1.1), A + "Z": 12 * np.sin(t / n * 2 * np.pi * .8), A + "Y": 15 * np.sin(t / n * 2 * np.pi * .9), B + "X": 6 * np.sin(t / n * 2 * np.pi * 1.1), B + "Y": 5 * np.sin(t / n * 2 * np.pi * .9)} for t in range(2 * n)] + [{A + "X": 0, A + "Z": 0, A + "Y": 0, B + "X": 0, B + "Y": 0}] * (4 * n)
    S = Shot(m3, dict(clip=dict(fps=n, frames=[{k: float(v) for k, v in p.items()} for p in fr]))); rd = S.read
    if not rd or not rd[0]: return R.add("physics", "all", None, LIM["alive"], False, note="the model has no physics outputs")
    for k in rd[0]:
        v = np.array([r[k] for r in rd]); mv, end = float(np.ptp(v[:2 * n])), float(np.abs(v[-n // 2:]).max()); sat = float((np.abs(v[:2 * n]) > .985).mean()); R.add("physics", k.replace("Param", ""), [round(mv, 2), round(end, 3), round(sat, 2)], [LIM["alive"], LIM["settle"], .35], mv >= LIM["alive"] and end <= LIM["settle"] and sat < .35, note="" if mv >= LIM["alive"] and end <= LIM["settle"] and sat < .35 else "does not move, does not come to rest, or hangs at its limit")
