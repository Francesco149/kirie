"""Every picture that was already paid for gets its chance: all cached takes of a part go through the gates, the best one stays."""
import json, shutil
import numpy as np
from PIL import Image
from . import cels, face, gates


def pick(cast, k, quiet=False):
    """-> [(badness, file)], best first; the best is now the cel"""
    t = cast.parts[k].get("tile"); M = np.asarray(Image.open(cast.run / "tile_face.png" if t else cast.master).convert("RGB")); keep = [(cast.cels / f"{k}.{x}").read_bytes() for x in ("png", "json")]; out = []
    try: f = face.measure(cast)
    except BaseException: f = None                                                       # noqa: BLE001
    def score():
        R = gates.Report(); gates.check_cels(cast, R, f, only=k); w = dict(cut=3, hole=3, place=3, veil=2, double=1.0, nape=2, spill=1, pair=3, restack=1); s = 0.0
        for r in R.rows:
            if r["part"] == k and not r["ok"]: v, l = r["value"], r["limit"]; s += w.get(r["gate"], 1) * (1 + (min(float(v) / max(float(l), 1e-6), 40) / 10 if isinstance(v, (int, float)) and isinstance(l, (int, float)) else 1))
        return s, [r["gate"] for r in R.rows if r["part"] == k and not r["ok"]]
    out.append((*score(), "the one in use"))
    for p in sorted((cast.run / "cache").glob(f"{k}-*.png")):
        a = cels.rgba(p)
        if a[..., 3].min() > 200 or a.shape[:2] != M.shape[:2]: continue                   # not a cel of this canvas
        a = cels.clean(a); info = dict(new=True)
        if not cast.parts[k].get("new"): a, info = cels.place(a, M)
        Image.fromarray(cels.clean(a), "RGBA").save(cast.cels / f"{k}.png"); (cast.cels / f"{k}.json").write_text(json.dumps(dict(source=p.name, take=0, ticket="", place=info, view=None))); out.append((*score(), p.name))
    for a in out[1:]: pass
    b = min(out, key=lambda q: q[0])
    if b[2] == "the one in use": (cast.cels / f"{k}.png").write_bytes(keep[0]); (cast.cels / f"{k}.json").write_bytes(keep[1])
    else:
        a = cels.clean(cels.rgba(cast.run / "cache" / b[2])); info = dict(new=True)
        if not cast.parts[k].get("new"): a, info = cels.place(a, M)
        Image.fromarray(cels.clean(a), "RGBA").save(cast.cels / f"{k}.png"); j = json.loads(keep[1]); j.update(source=b[2], place=info); (cast.cels / f"{k}.json").write_text(json.dumps(j))
    if not quiet:
        for s, g, n in sorted(out, key=lambda q: q[0]): print(f"  {s:6.2f}  {n}  {', '.join(g) or 'nothing fails'}")
    return out
