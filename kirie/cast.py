"""The character file. runs/<name>/cast.toml is the only thing written by hand for a character (by you or by your agent,
looking at the master); everything else is made from it. docs/CAST.md explains every key."""
import json, pathlib, tomllib

ROOT = pathlib.Path(__file__).resolve().parent.parent
FEATURES = ["eye_white", "iris", "lash_low", "crease", "lash_up", "lash_shut", "brow"]
ORDER = ["hair_back", "hair_long", "body", "head", *FEATURES, "hair_front"]                       # back to front; extras say where they go


SHEETS = dict(body=["arm_r", "arm_l", "body"], legs=["legs"], back=[])                       # the rest of the figure (whole.py): back to front, again only a first guess. back: what stands out behind the whole of her (tails, wings), from a picture of its own


class Cast:
    """a character, or one sheet of it: `sheet` is None for the head and the upper body, else a window on the whole figure with parts and a master of its own"""
    def __init__(self, run, sheet=None):
        self.run = pathlib.Path(run) if "/" in str(run) else ROOT / "runs" / run
        self.name = self.run.name; self.sheet = sheet
        f = self.run / "cast.toml"
        self.t = tomllib.loads(f.read_text()) if f.exists() else {}
        base = tomllib.loads((ROOT / "prompts/parts.toml").read_text())
        mine = self.t.get("parts", {})
        if sheet:
            base = {k: v for k, v in tomllib.loads((ROOT / "prompts/figure.toml").read_text()).get(sheet, {}).items() if k != "view"}; mine = {k: v for k, v in self.t.get(sheet, {}).items() if isinstance(v, dict)}; self.run = self.run / sheet; self.name += f"/{sheet}"
        self.parts = {}
        for k in [*base, *[k for k in mine if k not in base]]:
            p = {**base.get(k, {}), **mine.get(k, {})}
            if k in mine and "off" not in mine[k]: p.pop("off", None)                       # a part that is spoken of is wanted
            for x in ("part", "hidden", "without"):                                  # "+ ..." adds to the standard wording instead of replacing it
                v = mine.get(k, {}).get(x)
                if v and v.startswith("+"):
                    p[x] = base[k][x] + v[1:]
                p.setdefault(x, "")
            if not p.get("off"):
                self.parts[k] = p
        f = self.run.parent / "whole.json"
        if sheet == "body" and f.exists():                                               # a drawn figure knows where its elbows and wrists are (easel_whole.py)
            for k, v in json.loads(f.read_text()).get("joints", {}).items(): k in self.parts and self.parts[k].setdefault("joints", v)
        if any(not sheet and "earring" in (k + p["part"]).lower() for k, p in self.parts.items() if k not in base) and "head" in self.parts:      # earrings that hang by themselves are not on the head as well
            h = self.parts["head"]; h["part"] = h["part"].replace(" (with their earrings)", " (bare ears)"); h["without"] += "" if "earring" in h["without"] else ", no earrings"
        order = [k for k in (SHEETS[sheet] if sheet else ORDER) if k in self.parts]
        for k, p in self.parts.items():
            if k not in order:
                a = p.get("over") or p.get("under") or (order[-1] if order else "")
                order.insert(order.index(a) + (1 if "under" not in p else 0) if a in order else 0, k)      # (what it should lie on may be switched off)
        self.said = bool(said := (self.t.get(sheet, {}) if sheet else self.t).get("order"))                 # an order written in the character file is not solved, it is taken
        if self.said: order = [k for k in said if k in self.parts] + [k for k in order if k not in said]
        self.first = list(order)                                                         # as the cast file has it, before the pictures were asked
        f = self.run / "order.json"                                                      # solved from the cels (gates.solve_order); a part added since keeps its place from the cast file
        if f.exists():
            o = json.loads(f.read_text())
            if self.said and [k for k in o if not k.endswith("_over") and k != "brow"] != [k for k in order if k != "brow"]: o = []      # (where the brow lies is found, not said)
            for k in o:
                if k.endswith("_over") and (self.cels / f"{k}.png").exists(): self.parts[k] = dict(derived=k[:-5], part="", hidden="", without="", **({"tile": "face"} if k[:-5] in FEATURES else {}))
            if set(o) == set(self.parts): order = o
        self.order = order

    def sheets(self): return [Cast(self.run, s) for s in SHEETS if (self.run / s / "cels").exists()] if not self.sheet else []

    def sheet_size(self): return json.loads((self.run / "sheet.json").read_text())["size"]

    @property
    def master(self): return self.run / "master.png"

    @property
    def cels(self): return self.run / "cels"

    def opt(self, key, default=None): return self.t.get(key, default)
