"""The character file. runs/<name>/cast.toml is the only thing written by hand for a character (by you or by your agent,
looking at the master); everything else is made from it. docs/CAST.md explains every key."""
import json, pathlib, tomllib

ROOT = pathlib.Path(__file__).resolve().parent.parent
FEATURES = ["eye_white", "iris", "lash_low", "crease", "lash_up", "lash_shut", "brow"]
ORDER = ["hair_back", "hair_long", "body", "head", *FEATURES, "hair_front"]                       # back to front; extras say where they go


class Cast:
    def __init__(self, run):
        self.run = pathlib.Path(run) if "/" in str(run) else ROOT / "runs" / run
        self.name = self.run.name
        f = self.run / "cast.toml"
        self.t = tomllib.loads(f.read_text()) if f.exists() else {}
        base = tomllib.loads((ROOT / "prompts/parts.toml").read_text())
        mine = self.t.get("parts", {})
        self.parts = {}
        for k in [*base, *[k for k in mine if k not in base]]:
            p = {**base.get(k, {}), **mine.get(k, {})}
            for x in ("part", "hidden", "without"):                                  # "+ ..." adds to the standard wording instead of replacing it
                v = mine.get(k, {}).get(x)
                if v and v.startswith("+"):
                    p[x] = base[k][x] + v[1:]
                p.setdefault(x, "")
            if not p.get("off"):
                self.parts[k] = p
        if any("earring" in (k + p["part"]).lower() for k, p in self.parts.items() if k not in base) and "head" in self.parts:      # earrings that hang by themselves are not on the head as well
            h = self.parts["head"]; h["part"] = h["part"].replace(" (with their earrings)", " (bare ears)"); h["without"] += "" if "earring" in h["without"] else ", no earrings"
        order = [k for k in ORDER if k in self.parts]
        for k, p in self.parts.items():
            if k not in order:
                a = p.get("over") or p.get("under") or order[-1]
                order.insert(order.index(a) + (1 if "under" not in p else 0), k)
        self.first = list(order)                                                         # as the cast file has it, before the pictures were asked
        f = self.run / "order.json"                                                      # solved from the cels (gates.solve_order); a part added since keeps its place from the cast file
        if f.exists():
            o = json.loads(f.read_text())
            for k in o:
                if k.endswith("_over") and (self.cels / f"{k}.png").exists(): self.parts[k] = dict(derived=k[:-5], part="", hidden="", without="", **({"tile": "face"} if k[:-5] in FEATURES else {}))
            if set(o) == set(self.parts): order = o
        self.order = order

    @property
    def master(self): return self.run / "master.png"

    @property
    def cels(self): return self.run / "cels"

    def opt(self, key, default=None): return self.t.get(key, default)
