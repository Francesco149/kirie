"""Gates on arms in other poses, on hands and on what they hold: on their files, and on the exported model (docs/GATES.md "On arms")."""
import itertools, json
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from . import arms, whole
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
        size, line, tone = h.width / r, arms.ink_width(h.palm.a) * h.palm.box[2] / ink, float(np.abs(arms.skin(h.palm.a) - skin).max()) if skin.any() and arms.skin(h.palm.a).any() else 0.0; (a, b), (c, d) = LIM["hand_size"], LIM["hand_line"]; why = [w for w, bad in (("another size than her hands", not a <= size <= b), (f"its line is {line:.2f} times hers", not c <= line <= d), ("another skin", tone > LIM["hand_skin"])) if bad]
        R.add("hand", n, [round(size, 2), round(line, 2), round(tone)], [LIM["hand_size"], LIM["hand_line"], LIM["hand_skin"]], not why, note="; ".join(why))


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


def switches(m3, info, r, R):
    """exactly one arm a side, whole, at every point of a switch, and no jump where the drawing changes"""
    P, who = [], []; by = {s: [n for n, q in info.items() if q["side"] == s] for s in "rl"}; V = (0, arms.WAKE - .0005, arms.WAKE + .0015, .25, .45, .4989, .5, .5011, .55, .75, 1)
    for s, N in by.items():
        for n in N: P += [{info[n]["param"]: v} for v in V]; who.append((s, n, V))
        for a, b in itertools.combinations(N, 2): P += [{info[a]["param"]: 1 - v, info[b]["param"]: v} for v in V]; who.append((s, f"{a}+{b}", V))
        for n in N:
            for h, o in info[n]["hands"].items():
                if h != info[n]["hand"]: P += [{info[n]["param"]: 1, o["param"]: v} for v in V]; who.append((s, f"{n}:{h}", V))
    S = Shot(m3, P); i = 0; drawn = Shot(m3, [{}]); joints = {}
    for q in info.values():                                                               # elbow and wrist of every arm, as weights on its forearm's mesh, from the pose it is drawn in
        for id, k, a, b in ((q["fore"], None, q["E"], q["W"]), (q["go"][1], 0, *q["hang"][1:])): D = Shot(m3, [{q["param"]: 1}]) if k is None else drawn; joints[id] = [_hold(D.points(0, id), D.T[D.ids.index(id)], np.array(p)) for p in (a, b)]
    def ends(G, k): id = next(x for x in G if x in joints); Q = S.points(k, id); return [w @ Q[t] for t, w in joints[id]]
    for s, n, V in who:
        ids = {j: S.ids.index(j) for m in by[s] for j in (info[m]["own"], info[m]["upper"], info[m]["go"][0])}; pieces = {info[m]["own"]: [info[m]["own"]] for m in by[s]} | {info[m]["upper"]: [info[m]["upper"], info[m]["fore"]] for m in by[s]} | {info[m]["go"][0]: info[m]["go"] for m in by[s]}; palms = {o["palm"]: info[m]["upper"] for m in by[s] for o in info[m]["hands"].values()}; bad, shown = "", {}
        for j, v in enumerate(V):
            op = {x: float(S.op[i + j, d]) for x, d in ids.items()}; full = [x for x, o in op.items() if o > .999]; some = [x for x, o in op.items() if .001 < o <= .999]; h = [x for x in palms if S.op[i + j, S.ids.index(x)] > .001]; need = [x for x in full if x in palms.values()]; shown[v] = full
            if not full or some or (len(full) != 1 and v != .5): bad = bad or f"{len(full)} whole and {len(some)} half visible arms at {say(P[i + j])}"
            elif (len(h) != len(need) if v != .5 else not len(need) <= len(h) <= 2): bad = bad or f"{len(h)} hands on {len(need)} arms at {say(P[i + j])}"
        R.add("switch", n, 0 if not bad else 1, 0, not bad, note=bad)
        for a, b, name in ((1, 2, "begins"), (5, 7, "changes")):
            A, B = ([x for g in shown[V[k]] for x in pieces[g]] for k in (a, b))
            if ":" in n or A == B or not A or not B: continue
            A, B = (A[:1], B) if name == "begins" else (A, B)
            z = np.concatenate([S.points(i + k, x) for k, G in ((a, A), (b, B)) for x in G]); box = (*(z.min(0) - 20), *(z.max(0) + 20)); x, y = _edge(S, i + a, A, box), _edge(S, i + b, B, box)
            if name == "changes": x, y = (e[(e - w) @ arms._unit(w - c) < 0] for e, G, k in ((x, A, a), (y, B, b)) for c, w in [ends(G, i + k)])      # (from the cuff on it is another hand: that is what the switch is for)
            d = _apart(x, y) / r; ok = d <= LIM["switch_jump"]; R.add("switch", f"{n} {name}", round(d, 3), LIM["switch_jump"], ok, note="" if ok else f"the arm jumps by this many half face widths at {say(P[i + b])}")
        i += len(V)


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
    for n, q in info.items():
        C = q["side"].upper(); S_, E, W = (np.array(q[k]) for k in "SEW"); T = poses_of(q); half = [{q["param"]: v} for v in (.5011, .65, .8)]; L = Look(m3, q, T + half); S = L.S; L.a, L.b = S_ + .4 * (E - S_), E + .6 * (W - E); rad = elbow(L, 0, E, q["radius"], q["upper"], q["fore"])[0] * q["radius"]
        z = [(*elbow(L, k, E, rad, q["upper"], q["fore"]), k) for k in range(1, S.n)]; lo, hi = min(z), max(z, key=lambda v: v[1]); G = Shot(m3, [{}, *({q["param"]: v} for v in (.03, .15, .3, .4989))]); g = Look.__new__(Look); g.S = G; hs, he, hw = (np.array(v) for v in q["hang"]); g.a, g.b = hs + .4 * (he - hs), he + .6 * (hw - he); y = [(*elbow(g, k, he, q["radius"], *q["go"]), k) for k in range(1, G.n)]
        for part, (a, ka), (b, kb), P in ((n, (lo[0], lo[2]), (hi[1], hi[2]), L.P), (n + " going", (min(y)[0], min(y)[2]), max((v[1], v[2]) for v in y), [{}, *({q["param"]: v} for v in (.03, .15, .3, .4989))])): ok = a >= LIM["elbow"][0] and b <= LIM["elbow"][1]; R.add("elbow", part, [round(a, 2), round(b, 2)], LIM["elbow"], ok, note="" if ok else f"a gap or a pinch at {say(P[ka])}" if a < LIM["elbow"][0] else f"a knuckle stands out at {say(P[kb])}")
        # the hand goes where it is led, and by its depth in a turn
        if q.get("both"):                                                                  # (what two hands hold: the hands go with it, and each forearm has to be where its hand is)
            o = q["hands"][q["hand"]]; w = max((float(np.hypot(*(track(S, k, q["fore"], W) - track(S, k, o["palm"], W))[0])) / r, k) for k in range(len(T) + 1)); ok = w[0] <= LIM["cuffs"]; R.add("lead", n, round(w[0], 3), LIM["cuffs"], ok, note="" if ok else f"hand and forearm come apart by this many half face widths at {say(L.P[w[1]])}")
        rc = q["reach"] if C == "R" else [q["reach"][1], q["reach"][0], *q["reach"][2:]]; worst = (0.0, 0); far = lambda p: r * np.array([p.get(f"ParamArm{C}X", 0) * rc[p.get(f"ParamArm{C}X", 0) > 0], -p.get(f"ParamArm{C}Y", 0) * rc[2 if p.get(f"ParamArm{C}Y", 0) > 0 else 3]]); wrist = [track(S, k, q["fore"], W)[0] for k in range(S.n)]; sh = [track(S, k, q["upper"], S_)[0] for k in range(S.n)]
        for k, p in enumerate(L.P):
            if set(p) <= {q["param"], f"ParamArm{C}X", f"ParamArm{C}Y", BX} and p[q["param"]] == 1: t = np.radians(21) * p.get(BX, 0) / 10; want = W - S_ + far(p) + [(q["depth"][2] - q["depth"][0]) * r * np.sin(t) - (W - S_)[0] * (1 - np.cos(t)), 0]; worst = max(worst, (float(np.hypot(*(wrist[k] - sh[k] - want))) / r, k))
        ok = worst[0] <= LIM["lead"]; q.get("both") or R.add("lead", n, round(worst[0], 3), LIM["lead"], ok, note="" if ok else f"the hand is not where it was led, in half face widths, at {say(L.P[worst[1]])}")
        for id, stay in ((q["upper"], 0), (q["fore"], 0)):
            s = [strain(S.points(0, id), S.points(k, id), S.T[S.ids.index(id)]) for k in range(1, len(T) + 1)]; a, b = max(float(np.percentile(v[0][v[2]], 99)) for v in s), min(float(np.percentile(np.abs(v[1][v[2]]), 1)) for v in s); ok = a <= LIM["stretch"] and b >= LIM["squash"]; R.add("stretch", id, [round(a, 2), round(b, 2)], [LIM["stretch"], LIM["squash"]], ok, note="" if ok else "an arm that is led becomes rubber")
        # what lies over what
        mine = {q["upper"], q["fore"], *(v for h in q["hands"].values() for k, v in h.items() if k in ("palm", "thing", "swing", "fingers"))} | ({i for z in info.values() if z.get("both") == q["both"] for i in (z["upper"], z["fore"], *(v for k, v in z["hands"][z["hand"]].items() if k in ("palm", "thing", "swing", "fingers")))} if q.get("both") else set()); front = mine - {z["upper"] for z in info.values()}; worst = (0.0, 0, ""); body = {i for i in S.ids if i.startswith(("Body", "Neck", "Bell", "Skirt", "Legs", "Arm", "Go"))} | set(S0["body"])
        for k in range(len(T) + 1):
            z = np.concatenate([S.points(k, i) for i in front if L.on(k, i) > 0]); box = (*(z.min(0) - 5), *(z.max(0) + 5)); w = 260; A = S.layers(k, box, w); al = np.zeros(A[0][1].shape[:2], np.float32); hid = {}
            for id, a in A:
                if id in front: al = np.maximum(al, a[..., 3])
                elif id not in mine and (q["over"] != "body" or id in body): c = float((np.minimum(al, a[..., 3])).sum()); al = al * (1 - a[..., 3]); hid[id] = c
            full = max(float(np.max([a[..., 3] for i, a in A if i in front], 0).sum()), 1); v = sum(hid.values()) / full
            if v > worst[0]: worst = (v, k, max(hid, key=hid.get))
        ok = worst[0] <= LIM["through"]; R.add("through", n, round(worst[0], 3), LIM["through"], ok, note="" if ok else f"{worst[2]} lies over the raised arm at {say(L.P[worst[1]])}, and the arm should lie over the {q['over']}")
        for h, o in q["hands"].items():
            if "thing" in o: _grip(m3, n, q, h, o, r, R, T + half[1:])


def under(S, own, sheets, r, width=900):
    """what the hanging arm covers must be finished, for now it can go away. A cel that ends where the arm began has an edge that runs along the arm's outline just inside it: -> (the longest such run in half face widths, whose). By its shape, not by its ink: on a black skirt no ink can be seen"""
    z = S.points(0, own); m = .2 * r; box = (*(z.min(0) - m), *(z.max(0) + m)); q = width / (box[2] - box[0]); L = S.layers(0, box, width); arm = next(a[..., 3] for id, a in L if id == own) > .5; near = nd.binary_dilation(arm & ~nd.binary_erosion(arm), iterations=max(2, int(.03 * r * q))) & nd.binary_erosion(arm, iterations=2); worst = (0.0, "")
    for id, a in L:
        if id == own: break                                                               # (what lies over the arm can be seen anyway)
        if id not in sheets: continue
        b = a[..., 3] > .5; e = b & ~nd.binary_erosion(b) & near; lab, n = nd.label(e, np.ones((3, 3)))
        for w in nd.find_objects(lab): worst = max(worst, (float(np.hypot(*(s.stop - s.start for s in w))) / q / r, id))
    return worst


def comes_and_goes(m3, info, R):
    """what is held is neither there nor gone from one frame to the next: the largest step of its opacity in a tenth of a change"""
    V = [round(v, 3) for v in np.arange(0, 1.001, .02)]; J = [(n, q["hands"][h]["thing"], {q["param"]: 1} if h != q["hand"] or z else {}, (q["hands"][z or h]["param"]) if h != q["hand"] or z else q["param"]) for n, q in info.items() for h in q["hands"] if "thing" in q["hands"][h] for z in ([None] if h != q["hand"] else [None, *[k for k in q["hands"] if k != h]])]
    if not J: return
    S = Shot(m3, [{**up, k: v} for _, _, up, k in J for v in V])
    for i, (n, id, up, k) in enumerate(J): d = S.ids.index(id); o = S.op[i * len(V):(i + 1) * len(V), d]; w = float(np.abs(o[5:] - o[:-5]).max()); ok = w <= LIM["held_step"]; R.add("switch", f"{n} {id} by {k.removeprefix('Param')}", round(w, 2), LIM["held_step"], ok, note="" if ok else "what she holds is there in one frame and gone in the next")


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
    order = [o[k] for k in ("palm", "thing", "fingers") if k in o]; bad = next((k for k in range(S.n) if not all(S.rank[k, L.k[a]] < S.rank[k, L.k[b]] for a, b in zip(order, order[1:]))), None); z = S.points(0, o["thing"]); box = (*(z.min(0) - 5), *(z.max(0) + 5)); over, see, tot, hold = 1.0, 0.0, 1.0, 0.0
    A = S.layers(0, box, 260); fin = next((a[..., 3] for id, a in A if id == o.get("fingers")), None)
    for id, a in reversed(A):
        if id == o["thing"]: tot = float(a[..., 3].sum()); see = float((a[..., 3] * over).sum()) / tot; hold = float((a[..., 3] * fin).sum()) / tot if fin is not None else 0.0
        over = over * (1 - a[..., 3])
    ok = bad is None and see >= LIM["held_seen"] and hold >= LIM["held_by"]; R.add("grip", f"{n}:{o['thing_name']}", [round(see, 2), round(hold, 2)], [LIM["held_seen"], LIM["held_by"]], ok, note="" if ok else "palm, thing and fingers do not lie in this order" if bad is not None else "hardly anything of it can be seen" if see < LIM["held_seen"] else "no finger lies over it: it floats")
    if o["upright"] >= .99:
        t = []
        for k, p in enumerate(L.P):
            if p.get(q["param"]) == 1 and not p.get(f"ParamHand{q['side'].upper()}"): a, b = track(S, k, o["thing"], [g, g + 100 * ax]); t.append((abs(arms.wrap(arms.ang(b - a) + 90)), k))
        v = max(t); R.add("grip", f"{n}:{o['thing_name']} upright", round(v[0], 1), LIM["tilt"], v[0] <= LIM["tilt"], note="" if v[0] <= LIM["tilt"] else f"it tips over by this many degrees at {say(L.P[v[1]])}")


def check(cast, m3, info, f, R):
    q = info.get("arms") or {}; r = f["head"]["R"]; hanging(m3, info.get("hanging", {}), q, r, R)
    if not q: return
    comes_and_goes(m3, q, R); S0 = dict(body=[i for i, k in info["cels"].items() if cast.parts.get(k, {}).get("on") == "body"]); files(cast, f, q, R); S = Shot(m3, [{}])
    for own in dict.fromkeys(p["own"] for p in q.values()): v, id = under(S, own, info["sheets"], r); ok = v <= LIM["under"]; R.add("through", f"under {info['sheets'][own][1]}", round(v, 2), LIM["under"], ok, note="" if ok else f"{id} ends where the arm hung on it, along this many half face widths: with the arm up there is a hole", ticket="" if ok else f"The {info['sheets'][id][1]} goes on complete underneath the arm, with its own outline, folds and shade.")
    switches(m3, q, r, R); moving(m3, q, r, R, S0)
