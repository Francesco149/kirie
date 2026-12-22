"""The loop: check the cels, send every failure back to the painter as a ticket that says what is wrong and where, keep the
better of the two pictures, until nothing fails or the rounds are used up. Nobody looks at anything here; a person is asked
only about what is left over (kirie check, the sheets)."""
import contextlib, io, json, pathlib, shutil, tempfile
import numpy as np
from PIL import Image
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from . import cels, face, gates
from .cast import Cast

VIEWED = ("cut", "double", "hole")


def badness(R, k):
    """how far a part is over its limits, all gates together"""
    b = 0.0
    for r in R.rows:
        if r["part"] != k or r["ok"]: continue
        v, l = r["value"], r["limit"]; w = 4 if r["gate"] == "cut" and v > gates.LIM["cut_inked"] else 1      # an edge cut along a shoulder shows in every movement; a curl drawn another way shows to nobody who does not hold the master beside it
        b += w * (1 + (min(float(v) / max(float(l), 1e-6), 50) / 50 if isinstance(v, (int, float)) and isinstance(l, (int, float)) and r["gate"] != "pair" else .5))
    return b


def look(cast):
    R = gates.Report(); gates.solve_order(cast)
    try: f = None if cast.sheet else face.measure(cast)
    except (SystemExit, Exception) as e: f = None; print(f"  face: {str(e)[:120]}")       # noqa: BLE001  (a cel can be so wrong that there is no face to measure)
    gates.check_cels(cast, R, f); return R


def _alone(job):
    """how bad part k is with its new picture and every other cel as it was"""
    run, k, n, sheet = job; run = pathlib.Path(run)
    with tempfile.TemporaryDirectory() as t:
        d = pathlib.Path(t) / run.name; d.mkdir()
        if sheet:                                                                          # a sheet lies in its character's folder, beside the neighbours it shows
            d = pathlib.Path(t) / run.parent.name; d.mkdir()
            for f in run.parent.iterdir():
                if f.name != sheet: (d / f.name).symlink_to(f)
            d = d / sheet; d.mkdir()
        for f in run.iterdir():
            if f.is_file() and f.suffix in (".toml", ".json", ".png"): shutil.copy(f, d / f.name)
        shutil.copytree(run / "cels", d / "cels")                                          # the finished ones too: they are named by what they were made from, so only what the new picture touches is made again
        for x in ("png", "json"): shutil.copy(run / "tries" / f"{k}.{n}.new.{x}", d / "cels" / f"{k}.{x}")
        with contextlib.redirect_stdout(io.StringIO()): return badness(look(Cast(d) if not sheet else Cast(d.parent, sheet)), k)


def _code(cast, k, R, tries, log):
    """the same cel drawn in code; kept when the gates like it better than the painted one"""
    was = badness(R, k); png, js = cast.cels / f"{k}.png", cast.cels / f"{k}.json"; j = json.loads(js.read_text())
    if j.get("source") == "code": return R
    for x in (png, js): shutil.copy(x, tries / f"{k}.painted{x.suffix}")
    Image.fromarray(cels.clean(cels.CODE[cast.parts[k]["code"]](cast, k)), "RGBA").save(png); js.write_text(json.dumps({**j, "source": "code", "place": {}})); Q = look(cast); now = badness(Q, k); log.append(dict(part=k, before=round(was, 2), after=round(now, 2), kept="code" if now < was else "old")); print(f"  {k}: {was:.2f} -> {now:.2f} drawn in code{'' if now < was else ' (kept the painted one)'}", flush=True)
    if now < was: return Q
    for x in (png, js): shutil.copy(tries / f"{k}.painted{x.suffix}", x)
    return look(cast)


def _trim(cast, R, tries):
    """flat pieces of the front hair that really lie behind the neck: code takes them off, no painter needed"""
    t = False
    for r in R.bad():
        if r["gate"] == "cut" and r["part"] == "hair_front" and "BEHIND" in r["ticket"]:
            C = gates.Cels(cast); e, ink = C.outline("hair_front"); z = np.zeros_like(e)
            for x0, y0, x1, y1 in r["where"]: z[int(y0 * C.H / 100):int(y1 * C.H / 100) + 1, int(x0 * C.W / 100):int(x1 * C.W / 100) + 1] = True
            keep = tries / "hair_front.0.png"; shutil.copy(cast.cels / "hair_front.png", keep); t = cels.trim(cast, "hair_front", z & e & ~ink); print(f"  hair_front: {100 * t:.1f}% of it, flat pieces that lie behind the neck, trimmed off")
    if "hair_long" in cast.parts:
        keep = tries / "hair_front.whole.png"; shutil.copy(cast.cels / "hair_front.png", keep); was = badness(R, "hair_front"); h = cels.hand_back(cast, gates.Cels(cast))
        if h:
            Q = look(cast); now = badness(Q, "hair_front"); print(f"  hair_front: {100 * h:.1f}% of it, locks that the long hair has already, handed back{'' if now <= was else ', no better: put back'}")
            if now <= was: return Q
            shutil.copy(keep, cast.cels / "hair_front.png"); return look(cast)
    return look(cast) if t else R


def run(cast, rounds=3, painter=None):
    from .painter import choose, config
    if not (painter or choose("paint")): raise SystemExit(f"kirie fix sends cels back to an image model, and none is set up here. Cels that a language model drew go back to it: kirie check {cast.name}, then kirie draw {cast.name} --fix (docs/DRAW.md)")
    peels = config().get("painter", {}).get(painter or choose("paint"), {}).get("kind") == "comfy"; tries = cast.run / "tries"; tries.mkdir(exist_ok=True); log = []; done = set(); R = look(cast); n0 = len(R.bad())
    R = _trim(cast, R, tries)
    for k in [k for k in cast.parts if cast.parts[k].get("code") and badness(R, k)]: R = _code(cast, k, R, tries, log)      # a surface nobody sees at rest: code first, it costs nothing
    for n in range(1, rounds + 1):
        T = {}
        for r in R.bad():
            if r["part"] in cast.parts and r["ticket"] and r["part"] not in done: T.setdefault(r["part"], []).append(r)
        if not T: break
        print(f"round {n}: " + "; ".join(f"{k} ({', '.join(x['gate'] for x in v)})" for k, v in T.items()), flush=True)
        with ThreadPoolExecutor(4) as ex:                                                  # a part behind others: its own view is mended first (a part that is peeled off has its own steps instead)
            if not peels: list(ex.map(lambda k: cels.mend(cast, k, " ".join(dict.fromkeys(r["ticket"] for r in T[k] if r["gate"] in VIEWED)), painter, n), [k for k in T if cast.parts[k].get("from") and any(r["gate"] in VIEWED for r in T[k])]))
        T = {k: [r["ticket"] for r in v] for k, v in T.items()}
        was = {k: badness(R, k) for k in T}; take = {}
        for k in T:
            j = json.loads((cast.cels / f"{k}.json").read_text()); take[k] = int(j.get("take") or 0) + 1
            for x in ("png", "json"): shutil.copy(cast.cels / f"{k}.{x}", tries / f"{k}.{n}.{x}")
        cels.paint(cast, list(T), tickets={k: " ".join(dict.fromkeys(t)) for k, t in T.items()}, takes=take, painter=painter)
        for k in T:                                                                        # every new picture is judged alone, among the old others: a head that went wrong must not cost the hair its place
            for x in ("png", "json"): shutil.copy(cast.cels / f"{k}.{x}", tries / f"{k}.{n}.new.{x}"); shutil.copy(tries / f"{k}.{n}.{x}", cast.cels / f"{k}.{x}")
        with ProcessPoolExecutor(min(3, len(T))) as ex: now_ = dict(zip(T, ex.map(_alone, [(str(cast.run), k, n, cast.sheet) for k in T])))
        for k in T:
            now = now_[k]; better = now < was[k]; done |= {k} if now > was[k] - .15 and now else set(); log.append(dict(round=n, part=k, gates=[r["gate"] for r in R.bad() if r["part"] == k], before=round(was[k], 2), after=round(now, 2), kept="new" if better else "old")); print(f"  {k}: {was[k]:.2f} -> {now:.2f}{'' if better else ' (kept the old one)'}{'; no third picture' if k in done else ''}", flush=True)
            if better:
                for x in ("png", "json"): shutil.copy(tries / f"{k}.{n}.new.{x}", cast.cels / f"{k}.{x}")
            else: j = json.loads((cast.cels / f"{k}.json").read_text()); j["take"] = take[k]; (cast.cels / f"{k}.json").write_text(json.dumps(j))
        R = _trim(cast, look(cast), tries)
    for k in dict.fromkeys(r["part"] for r in R.bad() if r["gate"] == "double" and r["part"] in cast.parts and not cast.parts[r["part"]].get("code")):
        shutil.copy(cast.cels / f"{k}.png", tries / f"{k}.copies.png"); t = cels.uncopy(cast, k, [q for q in cast.order[cast.order.index(k) + 1:] if not cast.parts[q].get("tile") and not cast.parts[q].get("derived")]); was = badness(R, k); Q = look(cast); ok = badness(Q, k) < was - .5 and t < .18;      # (a cel that is mostly copies is the wrong picture: what is left of it is rags)
        log.append(dict(part=k, kept="copies taken out" if ok else "old")); print(f"  {k}: copies of what lies on it taken out in code ({100 * t:.1f}% of it){'' if ok else ', no better: put back'}")
        if ok: R = Q
        else: shutil.copy(tries / f"{k}.copies.png", cast.cels / f"{k}.png"); R = look(cast)
    f = cast.run / "fix.json"; f.write_text(json.dumps(dict(failures_before=n0, failures_after=len(R.bad()), log=log), indent=1)); gates.show(R, "cels: "); return R
