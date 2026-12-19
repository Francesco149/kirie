"""The loop: check the cels, send every failure back to the painter as a ticket that says what is wrong and where, keep the
better of the two pictures, until nothing fails or the rounds are used up. Nobody looks at anything here; a person is asked
only about what is left over (kirie check, the sheets)."""
import json, shutil
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
from . import cels, face, gates

VIEWED = ("cut", "double", "hole")


def badness(R, k):
    """how far a part is over its limits, all gates together"""
    b = 0.0
    for r in R.rows:
        if r["part"] != k or r["ok"]: continue
        v, l = r["value"], r["limit"]; b += 1 + (min(float(v) / max(float(l), 1e-6), 50) / 50 if isinstance(v, (int, float)) and isinstance(l, (int, float)) and r["gate"] != "pair" else .5)
    return b


def look(cast):
    R = gates.Report(); gates.solve_order(cast)
    try: f = face.measure(cast)
    except (SystemExit, Exception) as e: f = None; print(f"  face: {str(e)[:120]}")       # noqa: BLE001  (a cel can be so wrong that there is no face to measure)
    gates.check_cels(cast, R, f); return R


def run(cast, rounds=3, painter=None):
    tries = cast.run / "tries"; tries.mkdir(exist_ok=True); log = []; R = look(cast); n0 = len(R.bad())
    for n in range(1, rounds + 1):
        T = {}
        for r in R.bad():
            if r["part"] in cast.parts and r["ticket"]: T.setdefault(r["part"], []).append(r)
        if not T: break
        print(f"round {n}: " + "; ".join(f"{k} ({', '.join(x['gate'] for x in v)})" for k, v in T.items()), flush=True)
        with ThreadPoolExecutor(4) as ex:                                                  # a part behind others: its own view is mended first
            list(ex.map(lambda k: cels.mend(cast, k, " ".join(dict.fromkeys(r["ticket"] for r in T[k] if r["gate"] in VIEWED)), painter, n), [k for k in T if cast.parts[k].get("from") and any(r["gate"] in VIEWED for r in T[k])]))
        T = {k: [r["ticket"] for r in v] for k, v in T.items()}
        was = {k: badness(R, k) for k in T}; take = {}
        for k in T:
            j = json.loads((cast.cels / f"{k}.json").read_text()); take[k] = int(j.get("take") or 0) + 1
            for x in ("png", "json"): shutil.copy(cast.cels / f"{k}.{x}", tries / f"{k}.{n}.{x}")
        cels.paint(cast, list(T), tickets={k: " ".join(dict.fromkeys(t)) for k, t in T.items()}, takes=take, painter=painter); Q = look(cast)
        for k in T:
            now = badness(Q, k); better = now < was[k]; log.append(dict(round=n, part=k, gates=[r["gate"] for r in R.bad() if r["part"] == k], before=round(was[k], 2), after=round(now, 2), kept="new" if better else "old")); print(f"  {k}: {was[k]:.2f} -> {now:.2f}{'' if better else ' (kept the old one)'}", flush=True)
            if not better:
                for x in ("png", "json"): shutil.copy(tries / f"{k}.{n}.{x}", cast.cels / f"{k}.{x}")
                j = json.loads((cast.cels / f"{k}.json").read_text()); j["take"] = take[k]; (cast.cels / f"{k}.json").write_text(json.dumps(j))
        R = look(cast)
    for k in {r["part"] for r in R.bad() if r["part"] in cast.parts and cast.parts[r["part"]].get("code")}:      # the painter did not manage: code draws it
        Image.fromarray(cels.clean(cels.CODE[cast.parts[k]["code"]](cast, k)), "RGBA").save(cast.cels / f"{k}.png"); j = json.loads((cast.cels / f"{k}.json").read_text()); j.update(source="code", place={}); (cast.cels / f"{k}.json").write_text(json.dumps(j)); log.append(dict(part=k, kept="code")); print(f"  {k}: drawn in code"); R = look(cast)
    f = cast.run / "fix.json"; f.write_text(json.dumps(dict(failures_before=n0, failures_after=len(R.bad()), log=log), indent=1)); gates.show(R, "cels: "); return R
