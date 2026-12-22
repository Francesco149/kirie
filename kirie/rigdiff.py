"""kirie rigdiff A B: what differs between two built models. Change the code, build again, and see that nothing moved but what should.
A and B: a run (its model), a folder with a model in it, or a .model3.json."""
import json, pathlib
import numpy as np
from .cast import ROOT
from .gates_model import body_poses, poses, track
from .look import Shot


def find(x):
    p = pathlib.Path(x); p = p if p.exists() else ROOT / "runs" / x
    m = p if p.is_file() else next((f for d in ("model/export", "export", ".") for f in sorted((p / d).glob("*.model3.json"))), None)
    if not m: raise SystemExit(f"rigdiff: no model in {x}. Build it first: kirie rig NAME")
    return m


def every(params):
    """the gates' poses, and every parameter by itself at both of its ends and halfway"""
    ids = [p["id"] for p in params]; P = [*poses(ids), *body_poses(ids)]
    for p in params: P += [{p["id"]: v} for v in (p["min"], (p["min"] + p["def"]) / 2, (p["max"] + p["def"]) / 2, p["max"]) if v != p["def"]]
    known = set(ids); return [dict(q) for q in dict.fromkeys(tuple(sorted((k, v) for k, v in p.items() if k in known)) for p in P)]


def say(p): return " ".join(f"{k.removeprefix('Param')}={v:g}" for k, v in p.items()) if len(p) < 6 else f"{len(p)} parameters at once ({' '.join(f'{k[5:]}={v:g}' for k, v in list(p.items())[:3])} ...)" if p else "rest"


def files(m):
    """what the model file names besides the drawing: physics, expressions, groups"""
    j = json.loads(m.read_text()); r = j.get("FileReferences", {}); one = lambda f: json.loads((m.parent / f).read_text()); out = {"groups": j.get("Groups"), "expressions": {e["Name"]: one(e["File"]) for e in r.get("Expressions", [])}}
    ph = one(r["Physics"]) if r.get("Physics") else {}; names = {d["Id"]: d["Name"] for d in ph.get("Meta", {}).get("PhysicsDictionary", [])}; out["physics"] = {names.get(s["Id"], s["Id"]): {k: v for k, v in s.items() if k != "Id"} for s in ph.get("PhysicsSettings", [])}; out["physics meta"] = {k: v for k, v in ph.get("Meta", {}).items() if k != "PhysicsDictionary"}; return out


def run(a, b, px=.2, out=None):
    """-> True when the two are the same (nothing further apart than `px` master pixels)"""
    A, B = find(a), find(b); pa, pb = ({p["id"]: p for p in Shot(m, [{}]).j["params"]} for m in (A, B)); both = [p for k, p in pa.items() if k in pb]; P = every(both); S, T = Shot(A, P), Shot(B, P); D = dict(a=str(A), b=str(B), poses=len(P), lines=[], meshes={})
    def tell(*x): D["lines"].append(" ".join(map(str, x))); print("  " + D["lines"][-1])
    print(f"  A {A}\n  B {B}\n  {len(P)} poses, lengths in master pixels")
    for what, x, y in (("parameter", pa, pb), ("mesh", dict.fromkeys(S.ids), dict.fromkeys(T.ids))):
        for k in sorted(x.keys() - y.keys()): tell(what, k, "only in A")
        for k in sorted(y.keys() - x.keys()): tell(what, k, "only in B")
    for p in both:
        w = {k: (p[k], pb[p["id"]][k]) for k in ("min", "max", "def") if p[k] != pb[p["id"]][k]}
        if w: tell("parameter", p["id"], w)
    if tuple(S.full) != tuple(T.full): tell("canvas", S.full, "->", T.full)
    same = [i for i in S.ids if i in T.ids]; od = lambda Q: [i for i in (Q.ids[d] for d in np.argsort(Q.rank[0], kind="stable")) if i in same]; oa, ob = od(S), od(T)
    if oa != ob: k = next(k for k in range(len(oa)) if oa[k] != ob[k]); tell("draw order differs from", oa[k], "/", ob[k], "on")
    rows = []
    for i in same:
        d, e = S.ids.index(i), T.ids.index(i); one = len(S.T[d]) == len(T.T[e]) and (S.T[d] == T.T[e]).all() and S.U[d].shape == T.U[e].shape
        if one: far = np.array([np.hypot(*(S.points(k, i) - T.points(k, i)).T) for k in range(S.n)])
        else: at = S.points(0, i); at = at[np.linspace(0, len(at) - 1, min(len(at), 160)).astype(int)]; far = np.array([np.hypot(*(track(S, k, i, at) - track(T, k, i, at)).T) for k in range(S.n)])      # another net over the same drawing: places on the drawing are compared, not points
        see = (S.op[:, d] > 0) | (T.op[:, e] > 0); far = far * see[:, None]; op = np.abs(S.op[:, d] - T.op[:, e]); k, q = int(far.max(1).argmax()), int(op.argmax()); r = dict(far=round(float(far.max()), 2), half=round(float(np.median(far[k])), 2), pose=P[k], rest=round(float(far[0].max()), 2), poses=int((far.max(1) > px).sum()), points=[len(S.U[d]), len(T.U[e])], opacity=round(float(op[q]), 3), at=P[q])
        r["masks"] = [[Q.ids[m] for m in Q.j["masks"][n] if m >= 0] for Q, n in ((S, d), (T, e))]
        if r["far"] > px or r["opacity"] > .01 or not one or r["masks"][0] != r["masks"][1]: D["meshes"][i] = r; rows.append((i, r, one))
    for i, r, one in sorted(rows, key=lambda x: -x[1]["far"]): tell(f"{i:16}", f"up to {r['far']} px at {say(r['pose'])} (half of it {r['half']}, at rest {r['rest']}), in {r['poses']} poses" if r["far"] > px else "same place", *([] if one else [f"| another net: {r['points'][0]} -> {r['points'][1]} points"]), *([f"| opacity {r['opacity']} off at {say(r['at'])}"] if r["opacity"] > .01 else []), *([f"| masks {r['masks'][0]} -> {r['masks'][1]}"] if r["masks"][0] != r["masks"][1] else []))
    if tuple(S.full) == tuple(T.full):                                                     # the paint: the same points may carry another picture
        w = min(1400, int(S.full[2] - S.full[0])); d = np.abs(S.draw(0, S.full, w).astype(int) - T.draw(0, T.full, w)).max(-1) > 12; D["paint"] = round(100 * float(d.mean()), 3)
        if d.any(): ys, xs = np.nonzero(d); f = (S.full[2] - S.full[0]) / w; tell(f"the picture at rest differs in {D['paint']}% of it, between {[round(float(v)) for v in (xs.min() * f + S.full[0], ys.min() * f + S.full[1])]} and {[round(float(v)) for v in (xs.max() * f + S.full[0], ys.max() * f + S.full[1])]}")
    fa, fb = files(A), files(B)
    for k in fa:
        if isinstance(fa[k], dict): d = [n for n in dict.fromkeys([*fa[k], *fb[k]]) if fa[k].get(n) != fb[k].get(n)]; d and tell(f"{k} differ:", ", ".join(d))
        elif fa[k] != fb[k]: tell(k, "differ")
    print(f"  {len(same) - len(rows)} of {len(same)} meshes the same" + ("" if D["lines"] else ": the two are one model"))
    if out: pathlib.Path(out).write_text(json.dumps(D, indent=1))
    return not D["lines"]
