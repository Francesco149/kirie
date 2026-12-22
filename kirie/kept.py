"""Results that take long and depend on files alone, kept until one of those files changes. What counts is what is in a file, not when it was
written: a cel painted again, another character file, another prompt or one changed line of code is another key."""
import functools, hashlib, json
from .cast import ROOT


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else ""


@functools.cache
def code(): return "".join(sha(p) for p in sorted([*(ROOT / "kirie").glob("*.py"), ROOT / "kirie/gates.json", *(ROOT / "prompts").glob("*.toml")]))


def cels(cast, over=True):
    """every file that says how a cast looks: its cels, what lies beside them, and for a sheet of a whole figure the neighbours it shows. over=False: without the pieces that solving the order itself cuts"""
    runs = [cast.run] if not cast.sheet else [cast.run.parent, *[p for p in (cast.run.parent / s for s in ("body", "legs", "back")) if p.exists()]]
    return [p for r in runs for p in sorted([*r.glob("cels/*.png"), *(q for q in r.glob("cels/*.json") if not q.name.startswith(".")), *(r / n for n in ("cast.toml", "master.png", "tile_face.png", "face_box.json", "sheet.json", "whole.json")), *([r / "order.json"] if r != cast.run else [])]) if over or r != cast.run or not p.stem.endswith("_over")]


def look(store, files, extra, made):
    """-> (what was kept for exactly these files or None, a function that keeps a new result). made(): the files a result wrote, which have to be there as it left them"""
    k = hashlib.sha256((code() + repr(extra) + "".join(f"{p.name}:{sha(p)}|" for p in files)).encode()).hexdigest(); old = json.loads(store.read_text()) if store.exists() else {}; now = lambda: {p.name: sha(p) for p in made()}
    hit = old["value"] if old.get("key") == k and old.get("made") == now() else None
    return hit, lambda value: store.write_text(json.dumps(dict(key=k, made=now(), value=value)))
