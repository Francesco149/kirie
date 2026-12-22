"""The gates. Each one looks for one kind of fault that people actually reported on rigged drawings (docs/DEFECTS.md), says
where it is, and, when a new picture can cure it, writes the ticket for the painter. `kirie check` runs them all.

Two rules: a gate measures the thing itself (the cel, the exported model), never the plan for it; and a gate that has not been
seen to fail on a broken example (kirie sabotage) proves nothing."""
import json
import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from .ground import ground
from .cast import FEATURES, ORDER as STANDARD, ROOT
from .cels import drift, premul, rgba
from .face import load
from .finish import cel, chin_shadow

LIM = json.loads((ROOT / "kirie/gates.json").read_text())
WORDS = dict(hair_back="the back hair", hair_front="the front hair", body="the body and clothes", head="the head", tail="the ponytail", braid="the braid")


def name(cast, k): return WORDS.get(k) or cast.parts[k]["part"].split(":")[0].lower()


class Report:
    def __init__(self): self.rows = []
    def add(self, gate, part, value, limit, ok, where=(), ticket="", view="", note=""):
        self.rows.append(dict(gate=gate, part=part, value=value, limit=limit, ok=bool(ok), where=[[round(float(v), 1) for v in w] for w in where], ticket=ticket, view=view, note=note))
    def bad(self): return [r for r in self.rows if not r["ok"]]


def pct(box, size):
    """x0, y0, x1, y1 in pixels -> percent of the picture"""
    return [100 * box[0] / size[0], 100 * box[1] / size[1], 100 * box[2] / size[0], 100 * box[3] / size[1]]


def say(p): return f"between {p[0]:.0f}% and {p[2]:.0f}% of the width and between {p[1]:.0f}% and {p[3]:.0f}% of the height"


def half(a, f): return cv2.resize(a, (a.shape[1] // f, a.shape[0] // f), interpolation=cv2.INTER_AREA)


_SMALL = {}                                                                               # cels at the size the gates use, by file and time: one look needs each of them three times


def small(f, size):
    k = (str(f), f.stat().st_mtime_ns, size)
    if k not in _SMALL:
        if len(_SMALL) > 90: _SMALL.clear()
        big = next((q for (g, t, z), q in _SMALL.items() if g == k[0] and t == k[1] and z[0] % size[0] == 0 and z[1] % size[1] == 0 and z != size), None); a = rgba(f) if big is None else big; m = a.shape[1] // size[0]
        if a.shape[1] != m * size[0] or a.shape[0] != m * size[1]: _SMALL[k] = premul_resize(a, size)
        else:                                                                             # only the window that holds the cel
            o = np.zeros((size[1], size[0], 4), np.uint8); al = a[..., 3]; ys, xs = np.flatnonzero(al.max(1)), np.flatnonzero(al.max(0))
            if len(ys): y0, y1, x0, x1 = ys[0] // m, ys[-1] // m + 1, xs[0] // m, xs[-1] // m + 1; o[y0:y1, x0:x1] = premul_resize(a[y0 * m:y1 * m, x0 * m:x1 * m], (x1 - x0, y1 - y0))
            _SMALL[k] = o
    return _SMALL[k].copy()


class Cels:
    """all cels at a third of their size, in master coordinates"""
    def __init__(self, cast, f=3):
        self.cast, self.f = cast, f; self.M = half(np.asarray(Image.open(cast.master).convert("RGB")), f); self.H, self.W = self.M.shape[:2]; self.a = {}
        fb = cast.run / "face_box.json"; b = json.loads(fb.read_text()) if fb.exists() else None
        for k in cast.order:
            p = cast.cels / f"{k}.png"
            if not p.exists(): continue
            o = cel(cast, k, file=True); a = o if o is not None and not isinstance(o, np.ndarray) else None
            if a is not None and not cast.parts[k].get("tile"): self.a[k] = small(a, (self.W, self.H)); continue
            a = o if a is None else rgba(a)
            if cast.parts[k].get("tile"):
                x0, y0, x1, y1 = [v // f for v in b]; c = np.zeros((self.H, self.W, 4), np.uint8); q = premul_resize(a, (x1 - x0, y1 - y0)); X0, Y0, X1, Y1 = max(x0, 0), max(y0, 0), min(x1, self.W), min(y1, self.H); c[Y0:Y1, X0:X1] = q[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0]; a = c
            else: a = premul_resize(a, (self.W, self.H))
            self.a[k] = a
        self.bg = ground(self.M); e = np.abs(self.M.astype(int) - self.bg).max(-1) < 10; lab, _ = nd.label(e); t = np.unique(np.r_[lab[0], lab[:, 0], lab[:, -1]]); self.empty = np.isin(lab, t[t > 0]); self.f = f      # the background proper: what hangs together with the picture's edge (a white shirt is not background)
        self.shade = None; self.pm = {}
        if cast.opt("hair_shadow", .5) and "hair_front" in self.a and "head" in self.a:                  # the fringe's shadow on the skin, which the rig adds
            al = self.a["hair_front"][..., 3] / 255.; hd = self.a["head"][..., 3] > 128; w = np.ptp(np.flatnonzero(hd.any(0))) / 2 if hd.any() else 0; self.shade = nd.shift(al, (.050 * w, .010 * w), order=1) * cast.opt("hair_shadow", .5)
        self.order = [k for k in cast.order if k in self.a and not cast.parts[k].get("new")]; self.elsewhere = None; self.guests = self._guests(cast) if cast.sheet else ([], []); self.deep = {k: cast.parts[k].get("behind") == "legs" for k in self.order}
        c = chin_shadow(cast); self.chin = None if c is None else premul_resize(c, (self.W, self.H)).astype(np.float32)

    def _guests(self, cast):
        """the neighbours that a sheet of the whole figure shows as well, but that are painted elsewhere: the legs under the body, a bell of the upper body on it. They are laid in the picture and never judged. -> (what lies under this sheet's parts, what lies on them)"""
        from .cast import Cast
        up = Cast(cast.run.parent); me = json.loads((cast.run / "sheet.json").read_text()); q = me["px"] * self.f; under, over = [], []
        def lay(c, k, box): T = np.array([[q / box[2], 0, (me["at"][0] - box[0]) / box[2]], [0, q / box[2], (me["at"][1] - box[1]) / box[2]]], np.float32); a = premul(rgba(c.cels / f"{k}.png")) if (c.cels / f"{k}.png").exists() else None; return None if a is None else cv2.warpAffine(cv2.GaussianBlur(a, (0, 0), .4 * q / box[2]), T, (self.W, self.H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        if cast.sheet == "body" and (cast.run.parent / "legs/sheet.json").exists(): l = Cast(cast.run.parent, "legs"); s = json.loads((l.run / "sheet.json").read_text()); under = [lay(l, k, (*s["at"], s["px"])) for k in l.order]
        if cast.sheet == "body": over = [lay(up, k, (0, 0, 1.0)) for k in up.order if up.parts[k].get("on") == "body" and not up.parts[k].get("tile")]
        # hands and sleeves that hang into the picture of the legs, a veil behind her shoulders, all of her in front of her tails: where a part of another sheet is what this picture shows, or lies over a place that is empty here (the belly above the shorts, under a sweater), no part of this one is missing
        z = np.zeros((self.H, self.W), bool); empty = ~np.any([self.a[k][..., 3] > 60 for k in self.order], 0); near = {"body": [up], "legs": [Cast(cast.run.parent, "body")], "back": [Cast(cast.run.parent, "body"), Cast(cast.run.parent, "legs"), up]}[cast.sheet]
        for c in near:
            box = (0, 0, 1.0) if not c.sheet else (lambda s: (*s["at"], s["px"]))(json.loads((c.run / "sheet.json").read_text())) if (c.run / "sheet.json").exists() else None
            for k in c.order if box else ():
                if not c.parts[k].get("tile") and not (cast.sheet == "body" and k in ("body", "head")) and (x := lay(c, k, box)) is not None: z |= (x[..., 3] > 128) & (nd.uniform_filter(np.minimum(np.abs(x[..., :3] - self.M).max(-1), 90), 7) < 34) | (x[..., 3] > 200) & (empty | (cast.sheet == "back"))
        self.elsewhere = nd.binary_dilation((nd.binary_fill_holes if cast.sheet == "back" else np.asarray)(nd.binary_closing(z, iterations=4)), iterations=4) if z.any() else None
        return [x for x in under if x is not None], [x for x in over if x is not None]

    def above(self, k, th=128):
        z = np.zeros((self.H, self.W), bool)
        for q in self.order[self.order.index(k) + 1:]:
            if q not in FEATURES: z |= self.a[q][..., 3] > th
        return z

    def stack(self, skip=()):
        c = np.empty((self.H, self.W, 3), np.float32); c[:] = self.bg
        deep = [k for k in self.order if self.deep.get(k)]                                 # what lies behind the legs as well: the back of a jacket, a long cape
        for k in [*deep, None, *[k for k in self.order if k not in deep]]:
            if k is None:
                for a in self.guests[0]: c = a[..., :3] + c * (1 - a[..., 3:] / 255)
                continue
            if k in skip: continue
            if k not in self.pm:                                                          # each cel once, premultiplied, in the window that holds it
                a = self.a[k].astype(np.float32); al = a[..., 3:] / 255; z = a[..., 3] > 0
                if k == "iris" and "eye_white" in self.a: al = al * (self.a["eye_white"][..., 3:] / 255)
                ys, xs = np.flatnonzero(z.any(1)), np.flatnonzero(z.any(0)); w = (slice(ys[0], ys[-1] + 1), slice(xs[0], xs[-1] + 1)) if len(ys) else (slice(0, 0), slice(0, 0)); self.pm[k] = (w, (a[..., :3] * al)[w], (1 - al)[w])
            if k == "head" and self.chin is not None and "body" in self.a: h = self.chin[..., 3:] / 255 * (self.a["body"][..., 3:] / 255.); c = self.chin[..., :3] * h + c * (1 - h)
            w, p_, q_ = self.pm[k]; c[w] = p_ + c[w] * q_
            if k == "head" and self.shade is not None: a = self.a[k].astype(np.float32); h = (self.shade * (self.a["head"][..., 3] / 255.))[..., None]; c = c * (1 - h) + np.array([.80, .62, .60]) * np.median(a[a[..., 3] > 250][:, :3], 0) * h
        for a in self.guests[1]: c = a[..., :3] + c * (1 - a[..., 3:] / 255)
        return c

    def outline(self, k, r=4):
        """-> edge pixels of a cel, and whether each carries ink: darker within r pixels than the paint further in"""
        a = self.a[k]; al = a[..., 3] > 128; e = al & ~nd.binary_erosion(al); e[[0, -1]] = False; e[:, [0, -1]] = False; e[-3:] = False; g = a[..., :3].astype(np.float32) @ [.3, .59, .11]; big = np.where(al, g, 255.); lo = nd.minimum_filter(big, 2 * r + 1); w = al.astype(np.float32); n = 12 * r + 1; mean = nd.uniform_filter(g * w, n) / np.maximum(nd.uniform_filter(w, n), 1e-4)
        return e, (lo < mean - np.maximum(np.minimum(14, .42 * mean), .16 * mean)) | (lo < 22)      # on nearly black hair ink is only a little darker, and black paint is its own ink


def _ink(i):
    """lightness of a picture, and how much darker each place is than what lies round it: a line"""
    l = (i @ np.float32([.3, .59, .11])).astype(np.float32); return l, cv2.morphologyEx(l, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))


def marks(M, S, bg):
    """where two pictures of one thing are drawn differently, not just toned differently -> (ink that the other has nowhere near, paint against bare background)"""
    a, b = _ink(M.astype(np.float32)), _ink(S.astype(np.float32)); un = lambda p, q: (p[1] > 45) & (nd.maximum_filter(q[1], 5) < .45 * p[1]) | (p[0] < 50) & (nd.minimum_filter(q[0], 5) > p[0] + 60); sky = [np.abs(i.astype(np.float32) - bg).max(-1) < 12 for i in (M, S)]; return un(a, b) | un(b, a), sky[0] ^ sky[1]


def solve_order(cast):
    """which extra part lies over which: the order that gives the master back. Needs no opinion, only the cels. -> runs/<name>/order.json"""
    from . import kept                                                                    # (an order solved from the same cels is taken, as long as it and the pieces it cut are as they were left)
    old, keep = kept.look(cast.run / ".solved.json", kept.cels(cast, over=False), None, lambda: [cast.run / "order.json", *sorted(cast.cels.glob("*_over.*"))])
    if old:
        for k in [k for k in cast.parts if k.endswith("_over") and k not in old["pieces"]]: cast.parts.pop(k)
        cast.parts.update(old["pieces"]); cast.order = list(old["order"]); return cast.order
    full = _solve(cast); keep(dict(order=full, pieces={k: v for k, v in cast.parts.items() if k.endswith("_over")})); return full


def _solve(cast):
    if getattr(cast, "said", False): full = interleave(cast, [k for k in cast.order if not k.endswith("_over")]); (cast.run / "order.json").write_text(json.dumps(full)); cast.order = full; return full
    C = Cels(cast, 6); base = [k for k in cast.order if k in C.a]; free = [k for k in base if (k not in STANDARD or cast.sheet) and not cast.parts[k].get("new")]
    if not base: return cast.order
    for k in free:                                                                        # an order from an earlier run may still have it in front
        if cast.parts[k].get("from") in ("nobody", "behind") and "body" in C.order and k in cast.first and cast.first.index(k) < cast.first.index("body") < len(cast.first) and C.order.index(k) > C.order.index("body"): C.order.remove(k); C.order.insert(C.order.index("body"), k)
    D = lambda: np.minimum(np.abs(C.stack() - C.M).max(-1), 90); e0 = e = float(D().mean()); now = D()
    for _ in range(2):
        moved = False
        for k in free:
            keep = list(C.order); rest = [q for q in keep if q != k]; best = (3.0, None, None); n = max(int((C.a[k][..., 3] > 128).sum()), 1)      # it must match the master better by 3 levels over the part's own area
            behind = cast.parts[k].get("from") in ("nobody", "behind") and "body" in keep and k in cast.first and cast.first.index(k) < cast.first.index("body")      # what hangs behind the shoulders stays behind them, however well its edge fits theirs
            for i in range(len(rest) + 1):
                if behind and i > rest.index("body"): break
                if (cast.sheet or cast.parts[k].get("rides") == "ear") and cast.parts[k].get("under") in rest and i > rest.index(cast.parts[k]["under"]): break      # said in the character file: what lies behind a body may look like it
                if 0 < i < len(rest) and rest[i] in FEATURES and rest[i - 1] in FEATURES: continue      # nothing goes between the layers of an eye
                C.order = rest[:i] + [k] + rest[i:]
                if C.order == keep: continue
                v = D(); g = float((now - v).sum() / n)
                if g > best[0] + .3: best = (g, i, v)
            C.order = keep
            if best[1] is not None: C.order = rest[:best[1]] + [k] + rest[best[1]:]; now = best[2]; moved = True
        if not moved: break
    e = float(now.mean())
    full = list(C.order)
    for k in cast.order:                                                                  # the closed lash is not in the stack: it goes with the open one
        if k not in full: full.insert(full.index("lash_up") + 1 if cast.parts[k].get("new") and "lash_up" in full else len(full), k)
    if full != cast.order: print(f"  order: {' < '.join(k for k in full if k not in FEATURES)}  ({e0:.2f} -> {e:.2f} off the master)")
    d = {k: np.abs(C.a[k][..., :3].astype(int) - C.M).max(-1) for k in C.order}
    for q in [q for q in ("hair_front", "hair_long", "body") if q in full and q in C.a]:      # a part that wins somewhere against what now lies on it goes above it: interleave() gives the other its places back
        for k in [k for k in full[:full.index(q)] if k in free and not (cast.sheet and cast.parts[k].get("under") == q) and not (cast.parts[k].get("from") in ("nobody", "behind") and "body" in cast.first and k in cast.first and cast.first.index(k) < cast.first.index("body"))]:      # (what hangs behind her stays there, also when it holds a copy of the front hair that fits better than the front hair itself)
            both = (C.a[k][..., 3] > 128) & (C.a[q][..., 3] > 200); e = {i: nd.uniform_filter(np.minimum(d[i], 90).astype(np.float32) * both, 5) / np.maximum(nd.uniform_filter(both.astype(np.float32), 5), .05) for i in (q, k)}; win = nd.binary_opening(both & (e[k] + 7 < e[q]) & (e[k] < 30), iterations=1)
            if 1e4 * win.sum() / win.size > .8: full.remove(k); full.insert(full.index(q) + 1, k)
    full = interleave(cast, full); (cast.run / "order.json").write_text(json.dumps(full)); cast.order = full; return full


def interleave(cast, order):
    """A horn that grows out between the locks lies over the hair and under some of it: no order can say that. Where the lower
    cel looks like the master and the one on top of it does not, the lower one belongs in front: those pieces of it are lifted
    into a cel of their own (<part>_over) that lies on top and moves with the part it came from."""
    for k in [k for k in order if k.endswith("_over")]: order.remove(k); (cast.cels / f"{k}.png").unlink(missing_ok=True); cast.parts.pop(k, None)
    if "brow" in order: order.remove("brow"); order.insert(max([order.index(q) + 1 for q in FEATURES if q in order] or [len(order)]), "brow")      # back among the eyes, until it is found over the hair again
    cast.order = order; C = Cels(cast); out = list(order); d = {k: np.abs(C.a[k][..., :3].astype(int) - C.M).max(-1) for k in C.order}
    for q in [q for q in C.order if q in ("hair_back", "hair_front", "body", "hair_long", "arm_r", "arm_l")]:
        lift = np.zeros((C.H, C.W), bool); top = None; tops = []
        for k in C.order[C.order.index(q) + 1:]:
            if k in FEATURES or (k in STANDARD if q != "hair_back" else k != "body") or cast.parts[k].get("tile") or cast.parts[k].get("derived"): continue      # tips of the back hair may hang in front of a hood or a collar
            clear = ~C.above(k); both = (C.a[k][..., 3] > 128) & (C.a[q][..., 3] > 200) & clear; e = {i: nd.uniform_filter(np.minimum(d[i], 90).astype(np.float32) * both, 7) / np.maximum(nd.uniform_filter(both.astype(np.float32), 7), .05) for i in (q, k)}; z = both & ((e[q] + 7 < e[k]) & (e[q] < 30) | (e[q] + 22 < e[k]) & (e[q] < 60))      # which of the two looks like the master round here
            z = nd.binary_closing(nd.binary_opening(z, iterations=2), iterations=4) & (C.a[q][..., 3] > 128) & ~(both & (e[k] + 7 < e[q])); lab, n = nd.label(z)
            if n: z &= np.isin(lab, 1 + np.flatnonzero(1e4 * nd.sum(z, lab, range(1, n + 1)) / z.size > .6))
            allb = (C.a[k][..., 3] > 128) & (C.a[q][..., 3] > 128); dark = allb & ~clear                                   # where both are hidden at rest nobody can compare: they lie there as they do at the nearest place that shows
            if z.any() and dark.any() and q != "hair_back": w = clear & allb; i = nd.distance_transform_edt(~w, return_distances=False, return_indices=True); z |= dark & z[i[0], i[1]]
            mid = [C.a[x][..., 3] > 60 for x in C.order[C.order.index(q) + 1:C.order.index(k)] if x not in FEATURES and not x.endswith("_over")]      # what lies between the two stays in front of the lower one
            if mid: z &= ~np.any(mid, 0)
            if q == "hair_back" and "head" in C.a: hd_ = C.a["head"][..., 3] > 128; r_ = np.ptp(np.flatnonzero(hd_.any(0))) / 2; y_ = np.flatnonzero(hd_.any(1))[-1]; x_ = np.flatnonzero(hd_.any(0)).mean(); yy_, xx_ = np.mgrid[:C.H, :C.W]; z &= ~((np.abs(xx_ - x_) < .75 * r_) & (yy_ > y_ - .45 * r_) & (yy_ < y_ + .35 * r_))      # black right under the jaw is the head's shadow, not hair
            if z.any(): w_ = np.ptp(np.flatnonzero((C.a["head"][..., 3] > 128).any(0))) / 2 if "head" in C.a else 160; lift |= (nd.distance_transform_edt(~z) < .15 * w_) & ~((C.a[k][..., 3] > 128) & (d[k] < 30) & ~z) & (C.a[q][..., 3] > 0) & (~np.any(mid, 0) if mid else True) & (clear if q == "hair_back" else True); top = k; tops.append(k)
        if top is None: continue
        a = cel(cast, q).copy(); m = cv2.resize(nd.gaussian_filter(lift.astype(np.float32), .8), (a.shape[1], a.shape[0]), interpolation=cv2.INTER_CUBIC); a[..., 3] = (a[..., 3] * np.clip((m - .5) * 6 + .5, 0, 1)).astype(np.uint8); a[a[..., 3] == 0] = 0; id = f"{q}_over"
        (cast.cels / f"{id}.json").write_text(json.dumps(dict(in_front_of=tops))); Image.fromarray(a, "RGBA").save(cast.cels / f"{id}.png"); cast.parts[id] = dict(derived=q, part=f"{q} in front of {top}", hidden="", without="")
        if id in out: out.remove(id)
        out.insert(out.index(top) + 1, id); print(f"  {q} comes out in front of {top} in places: {id}")
    if "hair_front" in C.a:                                                                # lashes and brows that the artist drew over the hair
        b = json.loads((cast.run / "face_box.json").read_text()) if (cast.run / "face_box.json").exists() else None; hf = C.a["hair_front"][..., 3] > 200
        for q in [q for q in ("lash_up", "brow") if q in C.a and b]:
            on = [C.a[k][..., 3] > 60 for k in C.order[C.order.index("hair_front") + 1:] if k not in FEATURES and not k.endswith("_over") and not cast.parts[k].get("tile")]; both = (C.a[q][..., 3] > 110) & hf & ~np.any(on or [np.zeros_like(hf)], 0); z = both & (d[q] + 25 < d["hair_front"]); lab, n = nd.label(nd.binary_dilation(z))
            if n: z &= np.isin(lab, 1 + np.flatnonzero(nd.sum(z, lab, range(1, n + 1)) > 14))
            whole = q == "brow" and cast.parts[q].get("over") == "hair_front"             # (said in the character file: pale brows on a pale fringe differ too little to be found)
            if 1e4 * z.sum() / z.size < .15 and not whole: continue
            if q == "brow":                                                               # over the fringe anywhere is over it everywhere. The pieces that match at rest come apart as soon as brow and hair move their own ways
                out.remove(q); out.insert(max(out.index(x) for x in ("hair_front", "hair_front_over", "lash_up_over") if x in out) + 1, q); print("  brow lies over the hair"); continue
            w_ = np.ptp(np.flatnonzero((C.a["head"][..., 3] > 128).any(0))) / 2 if "head" in C.a else 160; g = (nd.distance_transform_edt(~z) < .17 * w_) & ~(both & ~z & (d["hair_front"] + 25 < d[q])); a = rgba(cast.cels / f"{q}.png").copy(); n_ = a.shape[0]; x0, y0, x1, y1 = [v // C.f for v in b]; m = cv2.resize(nd.gaussian_filter(np.pad(g, 400)[y0 + 400:y1 + 400, x0 + 400:x1 + 400].astype(np.float32), .7), (n_, n_), interpolation=cv2.INTER_CUBIC); a[..., 3] = (a[..., 3] * np.clip((m - .5) * 4 + .5, 0, 1)).astype(np.uint8); a[a[..., 3] == 0] = 0; id = f"{q}_over"
            Image.fromarray(a, "RGBA").save(cast.cels / f"{id}.png"); cast.parts[id] = dict(derived=q, tile="face", part=f"{q} drawn over the hair", hidden="", without=""); last = max(out.index(x) for x in ("hair_front", "hair_front_over") if x in out); out.insert(last + 1, id); print(f"  {q} is drawn over the hair in places: {id}")
    return out

def premul_resize(a, size):
    p = a.astype(np.float32); p[..., :3] *= p[..., 3:] / 255; p = cv2.resize(p, size, interpolation=cv2.INTER_AREA); al = p[..., 3:]; return np.dstack([np.where(al > .5, p[..., :3] * 255 / np.maximum(al, .5), 0), al]).round().clip(0, 255).astype(np.uint8)


def runs(mask, gap=3):
    """thin marks -> [(length in pixels, box)], longest first"""
    if not mask.any(): return []
    lab, n = nd.label(nd.binary_dilation(mask, iterations=gap)); out = []
    for i, s in enumerate(nd.find_objects(lab)):
        z = mask[s] & (lab[s] == i + 1); out.append((int(z.sum()), (s[1].start, s[0].start, s[1].stop, s[0].stop)))
    return sorted(out, reverse=True)


def chest_lines(M, C, R):
    """how much of the marked outline of each breast, from its widest point down to its underside, lies on something drawn that runs the same way: an ink line, the edge of a shadow. 1: all of it"""
    q = max(R / 90, 1); m = cv2.resize(M, None, fx=1 / q, fy=1 / q, interpolation=cv2.INTER_AREA).astype(np.float32); g = [nd.gaussian_filter(m, (1.5, 1.5, 0), order=o) for o in ((0, 1, 0), (1, 0, 0))]; k = (np.abs(g[0]) + np.abs(g[1])).argmax(-1)[..., None]; gx, gy = [np.take_along_axis(a, k, 2)[..., 0] for a in g]; n = np.hypot(gx, gy); out = []
    for i, sg in enumerate((-1, 1)):
        hit = []
        for t in np.radians(np.arange(0, 96, 3)):
            v = np.array([sg * np.cos(t) / C.rx[i], np.sin(t) / C.ry[i]]); v /= np.hypot(*v); d = np.arange(-9, 10)[:, None]; X, Y = np.round((C.at[i] + [sg * C.rx[i] * np.cos(t), C.ry[i] * np.sin(t)]) / q + d * v).astype(int).T; ok = (X >= 0) & (X < n.shape[1]) & (Y >= 0) & (Y < n.shape[0]); X, Y = X[ok], Y[ok]
            hit.append(float((np.clip(n[Y, X] / 6, 0, 1) * (np.abs(gx[Y, X] * v[0] + gy[Y, X] * v[1]) > .85 * n[Y, X])).max()) if len(X) else 0.0)
        out.append(.6 * np.mean(hit[:16]) + .4 * np.mean(hit[16:]))
    return min(out)


def check_chest(cast, R, f):
    """chest: what the character file marks as her breasts are her breasts, all of them. The widest and the lowest point of each, in half face widths below the chin and out from the middle. In every character
    made so far the undersides lie 2.9 to 4.3 below and the sides 1.4 to 2.2 out, whatever her build and her clothes: a neckline or the top of a dress lies higher. (Not in head lengths: where the skull ends under hair and hat is a guess.) Then the drawing itself: along the marked outline something is drawn. -> runs/<name>/chest.jpg, to be looked at"""
    from .pose import Chest
    b = cast.opt("bust")
    if not b or not f: return
    h = f["head"]; W, H = f["size"]; C = Chest(b, (W, H)); low = float(C.under[:, 1].mean() - h["chin"]) / h["R"]; out = float(np.abs(C.side[:, 0] - C.mid).mean()) / h["R"]; M = np.asarray(Image.open(cast.master).convert("RGB")); box = (C.side[0, 0] / W, (C.at[:, 1] - C.ry).min() / H, C.side[1, 0] / W, C.under[:, 1].max() / H); where = [[100 * v for v in box]]
    say_ = f"Look at runs/{cast.name}/chest.jpg. `side` in the character file is the widest point of each breast, `under` the lowest, where its underside is drawn: an outline, the edge of the shadow below it, the place where the cloth falls in. Not the neckline and not the edge of the top. `kirie grid {cast.name}` shows the places."
    for what, v, key, note in (("underside", low, "chest_under", "half face widths from the chin down to the undersides"), ("side", out, "chest_side", "half face widths from the middle out to the sides"), ("lines", float(chest_lines(M, C, h["R"])), "chest_lines", "how much of the marked outline is drawn")):
        l, u = LIM[key]; ok = l <= v <= u; R.add("chest", what, round(v, 2), LIM[key], ok, where=[] if ok else where, note=note, ticket=say_)
    y0, y1 = int(h["chin"]), int(min(C.under[:, 1].max() + 1.2 * C.ry.max(), H)); x0, x1 = int(max(h["cx"] - 2.4 * h["R"], 0)), int(min(h["cx"] + 2.4 * h["R"], W)); q = 1000 / (x1 - x0); P = cv2.resize(M[y0:y1, x0:x1], None, fx=q, fy=q, interpolation=cv2.INTER_AREA).copy(); at = lambda p: tuple(int(v) for v in (np.array(p) - [x0, y0]) * q)
    for i in (0, 1):
        cv2.ellipse(P, at(C.at[i]), (int(C.rx[i] * q), int(C.ry[i] * q)), 0, 0, 360, (255, 0, 160), 2, cv2.LINE_AA)
        for p in (C.side[i], C.under[i]): cv2.circle(P, at(p), 9, (0, 120, 255), -1, cv2.LINE_AA)
    Image.fromarray(P).save(cast.run / "chest.jpg", quality=90)


def check_cels(cast, R, f=None, only=None):
    C = Cels(cast); W, H = C.W, C.H; mil = lambda px: 1000 * px / W; area = lambda n: 1e4 * n / (W * H)                # permille of the width; hundredths of a percent of the canvas
    inked = [(lambda e, i, s: (int((s & i).sum()), int(s.sum())))(*C.outline(k), C.outline(k)[0] & ~nd.binary_dilation(C.above(k), iterations=3)) for k in C.order if k not in FEATURES and not cast.parts[k].get("derived")]; q_ = np.sum(inked, 0) if inked else (0, 1); R.ink = C.ink = float(q_[0] / max(q_[1], 1)); C.inked = C.ink > .5
    for k in C.order:
        if cast.parts[k].get("derived") or (only and k != only): continue
        a = C.a[k]; al = a[..., 3]; nm = name(cast, k); shown = (al > 128) & ~C.above(k); vis = shown.sum() / max((al > 128).sum(), 1); j = json.loads((cast.cels / f"{k}.json").read_text()).get("place", {}) if (cast.cels / f"{k}.json").exists() else {}
        # place: the cel sits on the master, all of it
        note = json.loads((cast.cels / f"{k}.json").read_text()) if (cast.cels / f"{k}.json").exists() else {}
        if vis > .08 and k not in FEATURES and not (cast.parts[k].get("code") and note.get("source") == "code") and not note.get("drawn"):      # what was drawn in code from the other cels is in place by construction; what a language model drew was judged line by line on the easel
            d = j.get("drift"); ok = d is not None and d <= LIM["place_px"] and j.get("regions", 0) >= 2
            R.add("place", k, d, LIM["place_px"], ok, ticket=f"{nm.capitalize()} came back at another size or place than in the master. Trace it: every line that is visible in the master lies on exactly the same pixel, at exactly the same size.")
        # veil: paint is opaque
        if not cast.parts[k].get("tile"): e = max(8, min(al.shape) // 60); v = float(np.mean([(z > 128).mean() for z in (al[:e, :e], al[:e, -e:], al[-e:, :e], al[-e:, -e:])])); R.add("backdrop", k, round(v, 2), LIM["backdrop"], v <= LIM["backdrop"], ticket=f"{nm.capitalize()} came back with its backdrop. Everything round it is fully transparent.")
        inner = nd.binary_erosion(al > 40, iterations=3); v = float((inner & (al < 235)).sum() / max(inner.sum(), 1)); R.add("veil", k, round(v, 3), LIM["veil"], v <= LIM["veil"] or k in ("glasses", "lash_low", "brow", "crease"), ticket=f"{nm.capitalize()} came back partly see-through. Its inside is fully opaque paint.")
        if k == "eye_white":                                                               # ring: ink round the white hides under the lash while the eye is open, and stays standing when the lid comes down
            z = al > 200; l = a[..., :3].astype(np.float32) @ np.float32([.3, .59, .11]); v = float((z & (l < .45 * np.median(l[z]))).sum() / z.sum()) if z.any() else 0.0; R.add("ring", k, round(v, 3), LIM["ring"], v <= LIM["ring"], ticket="The eye whites came back with a dark outline round them. They are flat shapes of eye white alone: no lash line, no lid line, no ink on any side.")
        if k == "lash_low" and "eye_white" in C.a:                                         # frame: the lower lash line belongs to the lower half of the eye. What reaches round the top of it, or strokes of the cheek below it, stay in the air when the eye closes
            w = C.a["eye_white"][..., 3] > 128; l = al > 128; xs = np.flatnonzero(w.any(0)); v = 0.0
            for s in ((np.s_[:, :(xs[0] + xs[-1]) // 2], np.s_[:, (xs[0] + xs[-1]) // 2:]) if len(xs) > 8 else ()):
                ys, ly = np.flatnonzero(w[s].any(1)), np.flatnonzero(l[s].any(1))
                if len(ys) > 3 and len(ly): t, h = ys[0], ys[-1] - ys[0]; v = max(v, float(l[s][:int(t + .3 * h)].sum() / l[s].sum()) / .22, (ly[-1] - ys[-1]) / h / .95)
            R.add("frame", k, round(v, 2), LIM["frame"], v <= LIM["frame"], ticket="The lower lash lines came back with more than that: they are only the line along the lower lid with its small lashes, in the lower half of each eye. Nothing runs up round the outer corner or along the top of the eye, and no stroke of the cheek is on them.")
        if k in FEATURES or k == "glasses": continue
        # cut: an edge of this cel that runs along the outline of something lying on it. Only what covered it ends there, not the thing itself.
        e, ink = C.outline(k); under = np.zeros_like(e); src = C.order[C.order.index(k) + 1:]
        worst = []
        for q in [q for q in C.order if q != k]:                                           # also what lies below: hair that really belongs behind the neck ends at the neck
            if q in FEATURES or cast.parts[q].get("derived") or (q not in src and k != "hair_front"): continue
            b = C.a[q][..., 3] > 128; eb = b & ~nd.binary_erosion(b); near = nd.distance_transform_edt(~eb) <= 2.2; z = e & near & (nd.binary_dilation(b, iterations=2) if q in src else ~C.above(k))
            def way(m): g = nd.gaussian_filter(m.astype(np.float32), 3); return np.arctan2(nd.sobel(g, 0), nd.sobel(g, 1))
            t = np.abs(np.sin(way(al > 128) - way(b))); z &= t < .30                                      # the two outlines run the same way
            for n, bx in runs(z):
                if mil(n) > LIM["cut_run"]:
                    ys, xs = np.nonzero(z[bx[1]:bx[3], bx[0]:bx[2]]); raw = float((~ink[ys + bx[1], xs + bx[0]]).mean())      # ... and no ink closes the cel there. Strands that cross the cut are dark too, so it is the share of the whole run that counts
                    if C.inked and raw < .30: continue
                    i2 = nd.distance_transform_edt(~nd.binary_erosion(b, iterations=2), return_distances=False, return_indices=True); yy_, xx_ = i2[0][ys + bx[1], xs + bx[0]], i2[1][ys + bx[1], xs + bx[0]]; p = np.abs(C.a[q][yy_, xx_, :3].astype(int) - C.M[yy_, xx_]).max(-1)      # and the master really shows that other part there
                    if q not in src or np.median(p) < 45: worst.append((mil(n), bx, q))
        if cast.parts[k].get("from") and "body" in src and json.loads((cast.cels / f"{k}.json").read_text()).get("source") != "code" and not (k == "hair_back" and "hair_long" in C.a):      # a raw end right at the body's edge: a strand sliced off where the shoulder began
            d_ = np.maximum(nd.distance_transform_edt(C.a["body"][..., 3] > 128), nd.distance_transform_edt(C.a["body"][..., 3] <= 128)); sliced = [(mil(n), bx, "body") for n, bx in runs(e & ~ink & (d_ <= 9)) if mil(n) > LIM["cut_run"]] if C.inked else []
        else: sliced = []
        if cast.parts[k].get("from") and "body" in src:      # what hangs behind the shoulders and follows their outline for long was cut along it, also when the painter closed the cut with ink
            b = C.a["body"][..., 3] > 128; eb = b & ~nd.binary_erosion(b); way = lambda m: (lambda g: np.arctan2(nd.sobel(g, 0), nd.sobel(g, 1)))(nd.gaussian_filter(m.astype(np.float32), 3)); z = e & (nd.distance_transform_edt(~eb) <= 4) & nd.binary_dilation(b, iterations=4); z &= np.abs(np.sin(way(al > 128) - way(b))) < .30
            if not cast.parts[k].get("code"): worst += [(mil(n), bx, "hollow") for n, bx in runs(z) if mil(n) > LIM["cut_inked"]]
        worst = [w for w in sorted(worst, key=lambda w: -w[0]) if not (k == "body" and f and w[1][3] * C.f < f["head"]["chin"])]
        worst = ([] if cast.parts[k].get("code") else worst) + sliced                      # the inner back hair is meant to follow the outline of what lies on it, just inside; only a sliced end is a fault there
        R.add("cut", k, round(worst[0][0], 1) if worst else 0, LIM["cut_run"], not worst, [pct(w[1], (W, H)) for w in worst[:4]], view=cast.parts[k].get("from", ""),
              ticket=" ".join(f"{nm.capitalize()}, {say(pct(_grow(w[1], W, H), (W, H)))}: the side towards the middle of the picture has a smooth hollow there in the shape of the shoulder that once stood in front of it. Nobody stands there now. Fill the hollow completely with hair: the mass keeps its full width on the way down, it reaches 8 to 12% of the picture's width further in towards the middle, and that side runs down in its own loose waves with its own ink outline to its own pointed tips. Its OUTER side stays exactly as it is now, line for line, every lock that flicks outward included." if w[2] == "hollow" else f"{nm.capitalize()} holds something, {say(pct(_grow(w[1], W, H), (W, H)))}, that ends in a straight cut along {name(cast, w[2])}: it lies BEHIND {name(cast, w[2])} in the master and belongs to another cel. Take that piece away." if w[2] not in src and w[2] != "hollow" else f"{nm.capitalize()}, {say(pct(_grow(w[1], W, H), (W, H)))}, ends in an unnatural clean cut along the line where {name(cast, w[2])} was, as if sliced with a knife. It does not end there: what stops at that line grows on in the same direction by another 8 to 15% of the canvas height, separates and narrows to its own natural, pointed, outlined ends. The cut line is gone." for w in worst[:2]))
        # double: strokes that belong to a cel lying on it. At rest nothing shows; the moment she moves there are two.
        grad = lambda i: np.hypot(nd.sobel(i, 0), nd.sobel(i, 1)); lum = lambda i: i[..., :3].astype(np.float32) @ [.3, .59, .11]; line = (grad(lum(a)) > 90) & nd.binary_erosion(al > 200, iterations=3)
        for q in src:
            if q in FEATURES or cast.parts[q].get("derived") or (k, q) == ("body", "head"): continue
            z = line & (C.a[q][..., 3] > 250) & (nd.distance_transform_edt(C.a[q][..., 3] > 128) < .030 * W); n = int(z.sum())      # only what a movement can bring into view
            if n < 400 and (n < 60 or n < .25 * line.sum()): continue                        # a small part (an earring) counts when most of it is there twice
            eq = z & (np.abs(a[..., :3].astype(int) - C.a[q][..., :3]).max(-1) < 26) & (grad(lum(C.a[q])) > 55); same = float(eq.sum() / n)
            if same > (.6 if cast.parts[k].get("code") else LIM["double"]):
                sp = runs(nd.binary_opening(nd.uniform_filter(eq.astype(np.float32), 9) > .15), 8)[:2]; w = [pct(x[1], (W, H)) for x in sp] or [pct(_box(eq), (W, H))]
                if n < 400: R.add("double", q, round(same, 2), LIM["double"], False, w, ticket=f"{name(cast, q).capitalize()} still holds {name(cast, k)}, which is another cel, {' and '.join(say(x) for x in w)}. Take it away completely: there is only {name(cast, q)} underneath."); continue
                R.add("double", k, round(same, 2), LIM["double"], False, w, ticket=f"The cel still holds a copy of {name(cast, q)}, which is another cel: the strands {' and '.join(say(x) for x in w)}. Take those strands away completely; underneath lies only {nm}, in its own quieter tone.")
        # hole: a gap in this cel exactly where something lay on it
        if vis > 0:                                                                  # spill: paint where the master shows empty background
            z = nd.binary_opening((al > 128) & C.empty & ~C.above(k, 60), iterations=2); v = area(z.sum()); R.add("spill", k, round(v, 2), LIM["spill"], v <= LIM["spill"], [pct(_box(z), (W, H))] if v > LIM["spill"] else [], ticket=f"{nm.capitalize()} reaches out where the master shows only empty background, " + (say(pct(_box(z), (W, H))) if z.any() else "") + ". It is smaller than that: it stays inside the outline the character has in the master.")
        if k == "hair_back" and cast.parts[k].get("code") and f and "hair_long" not in C.a:                           # nape: the inner mass is short. A long one swings out over the shoulders as a dark wedge
            lo = np.flatnonzero((al > 128).sum(1) > 3)[-1] * C.f; far = (lo - f["head"]["chin"]) / f["head"]["R"]; seen_low = np.flatnonzero((shown & (nd.uniform_filter(shown.astype(np.float32), 5) > .9)).any(1)); far = min(far, .8) if len(seen_low) and seen_low[-1] * C.f > lo - .2 * f["head"]["R"] else far
            R.add("nape", k, round(float(far), 2), LIM["nape"], far <= LIM["nape"], ticket=f"The mass is far too long. It is only the hair at the back of the skull: it ends at the nape, a little below the chin, no lower than {100 * (f['head']['chin'] + .55 * f['head']['R']) / (C.H * C.f):.0f}% of the height, in pointed outlined tips. Nothing hangs over the shoulders or the chest.")
        if not cast.parts[k].get("solid"): continue
        en = nd.binary_fill_holes(al > 128) & ~(al > 128) & C.above(k); lab, n = nd.label(en); big = [(area(s), o) for s, o in zip(nd.sum(en, lab, range(1, n + 1)), nd.find_objects(lab))] if n else []; big = [b for b in big if b[0] > LIM["hole"]]
        R.add("hole", k, round(max([b[0] for b in big], default=0), 2), LIM["hole"], not big, [pct((o[1].start, o[0].start, o[1].stop, o[0].stop), (W, H)) for _, o in big[:4]], ticket=f"{nm.capitalize()} has a hole " + (say(pct((big[0][1][1].start, big[0][1][0].start, big[0][1][1].stop, big[0][1][0].stop), (W, H))) if big else "") + " where something lay on it. It is one closed surface: the hole is filled with its own material.")
    # restack: the cels laid on each other are the master again
    D = np.abs(C.stack() - C.M).max(-1); D = np.where(nd.minimum_filter(D, 5) > 0, D, 0); z = nd.binary_opening(nd.uniform_filter(D, 3) > 58, iterations=1); m = f and f.get("mouth")
    if C.guests[0]:                                                                       # a neighbour painted elsewhere may lie a few pixels off and have its own folds: only the parts of this sheet are judged
        own_ = np.max([C.a[k][..., 3] for k in C.order], 0) > 60; g = (np.max([x[..., 3] for x in C.guests[0]], 0) > 60) & ~own_; z &= ~(nd.binary_dilation(g, iterations=2) & (nd.minimum_filter(np.abs(C.stack() - C.M).max(-1), 9) < 70))
    if C.guests[1]: z &= ~nd.binary_dilation(np.max([x[..., 3] for x in C.guests[1]], 0) > 30, iterations=2)
    if C.elsewhere is not None: z &= ~C.elsewhere
    if f:                                                                                 # the open middle of the face is looked at harder: a nose, a mole, freckles
        h = f["head"]; yy, xx = np.mgrid[:H, :W] * C.f; e0 = max(v["bot"][1] for v in f["eyes"].values()) + .10 * h["R"]; mid = (np.abs(xx - h["cx"]) < .6 * h["R"]) & (yy > e0) & (yy < h["chin"] - .08 * h["R"]) & ~nd.binary_dilation(C.above("head", 8), iterations=int(.09 * h["R"] / C.f)); z |= nd.binary_opening(nd.uniform_filter(D, 3) > 30, iterations=1) & mid
    if m: L = np.array(m["line"]) / C.f; z[int(L[:, 1].min() - max(12, m["strips"]["up"] / C.f)):int(L[:, 1].max() + max(14, m["strips"]["low"] / C.f)), int(L[:, 0].min() - 8):int(L[:, 0].max() + 8)] = False      # the mouth is drawn by the rig
    lab, n = nd.label(nd.binary_dilation(z, iterations=2)); bl = sorted(((area(a_), o) for a_, o in zip(nd.sum(z, lab, range(1, n + 1)), nd.find_objects(lab))), key=lambda b: -b[0]) if n else []; ink, bare = marks(C.M, C.stack(), C.bg)
    def weight(o):                                                                        # in the middle of the face a speck matters: a nose, a mole, a lash
        if not f: return 1
        h = f["head"]; x, y = (o[1].start + o[1].stop) / 2 * C.f, (o[0].start + o[0].stop) / 2 * C.f; e = min(v["top"] for v in f["eyes"].values()); return 5 if abs(x - h["cx"]) < .62 * h["R"] and e < y < h["chin"] - .06 * h["R"] else 1
    skin = (C.a["head"][..., 3] > 128) & ~C.above("head") if "head" in C.a else np.zeros((H, W), bool)      # the open face, eyes included: there every mark counts, ink or not
    def drawn(o):                                                                         # shape: a line, a mark, an edge of the master that is missing, extra or somewhere else. The rest is shade: the same drawing in another tone, which nobody sees who does not hold the master beside it
        zz = (lab[o] > 0) & z[o]; u = int((ink[o] & nd.binary_dilation(zz)).sum()); return weight(o) > 1 and skin[o][zz].mean() > .5 or u >= 12 and u > .18 * zz.sum() or bare[o][zz].mean() > .35
    shade = [b for b in bl if not drawn(b[1])]; bl = [b for b in bl if drawn(b[1])]; w = [b for b in bl if b[0] * weight(b[1]) > LIM["restack_blob"]]
    # who is to blame: the cel that lies on top there, or, where ours is empty, the cel next to it whose paint looks like what is missing
    own, covers, light = {}, {}, {}
    for v, o in [b for b in shade if b[0] > LIM["restack_blob"]]:
        zz = (lab[o] > 0) & z[o]; k = next((k for k in reversed(C.order) if not cast.parts[k].get("derived") and (C.a[k][o][..., 3] > 128)[zz].mean() > .5), "all"); light.setdefault(k, []).append((v, o))
    for v, o in w:
        zz = (lab[o] > 0) & z[o]; best = (0, None)
        for k in reversed(C.order):
            al = C.a[k][o][..., 3] > 128; n_ = int((al & zz).sum())
            if n_ > .5 * zz.sum() and not cast.parts[k].get("derived"): best = (n_, k); break
        miss = best[1] is None or (best[1] in ("body", "hair_back") and np.abs(np.median(C.M[o][zz].astype(float), 0) - np.median(C.a[best[1]][o][..., :3][zz].astype(float), 0)).max() > 60 and np.median(C.M[o][zz].astype(float), 0).max() > 60)      # ink and black shadow are every part's colour: they belong to the cel they lie on
        if miss:                                                                            # something of the master is not there: whose colour is it?
            t = np.median(C.M[o][zz].astype(float), 0); g = [slice(max(x.start - 60, 0), x.stop + 60) for x in o]; c = []
            for k in C.order:
                p = C.a[k][g[0], g[1]]; p = p[p[..., 3] > 200][:, :3].astype(float)
                if len(p) > 60 and not cast.parts[k].get("derived"): c.append((float((np.abs(p - t).max(-1) < 24).mean()), k))
            if c and max(c)[0] > .04:
                top, kk = best[1], max(c)[1]; under_ = C.a[kk][o]; shows = top and C.order.index(kk) < C.order.index(top) and ((under_[..., 3] > 128) & (np.abs(under_[..., :3].astype(int) - C.M[o]).max(-1) < 40) & zz).sum() > .4 * zz.sum()
                if shows: own.setdefault(top, []).append((v, o, False)); covers.setdefault(top, set()).add(kk); continue      # it is there and right, only something lies on it that ends earlier in the master
                best = (0, kk)
        if best[1]: own.setdefault(best[1], []).append((v, o, miss))
    sky = np.abs(C.M.astype(int) - C.bg).max(-1) < 12
    def right(r, o): return np.where(r[o][..., 3] > 128, np.abs(r[o][..., :3].astype(int) - C.M[o]).max(-1) < 40, sky[o])
    seen = []
    for k in ("body", "hair_back"):                                                        # finish: the painter's cel had it right and our own finishing took it away. No new picture cures that
        if not w or k not in C.a: continue
        raw = premul_resize(rgba(cast.cels / f"{k}.png"), (W, H)); ours = []
        for v, o in w: zz = (lab[o] > 0) & z[o]; ours += [(v, o, True)] if right(raw, o)[zz].mean() > .5 > right(C.a[k], o)[zz].mean() else []      # every difference, also one that nobody was blamed for
        for p_ in list(own): own[p_] = [x for x in own[p_] if not any(x[1] == y[1] for y in ours)]
        seen += [x[1] for x in ours]
        if ours: R.add("finish", k, round(sum(x[0] for x in ours), 2), LIM["restack_blob"], False, [pct((o[1].start, o[0].start, o[1].stop, o[0].stop), (W, H)) for _, o, _ in ours], note="the painted cel is right here, the code that finishes it (kirie/finish.py) is not. No new picture helps. Compare the two (cels/ and cels/.final/): often it only closed a hidden edge; if it damaged good paint, finish.py wants repair")
    own = {k: v for k, v in own.items() if v}
    for k, bl_ in own.items():
        bx = [pct((o[1].start, o[0].start, o[1].stop, o[0].stop), (W, H)) for _, o, _ in bl_]; R.add("restack", k, round(sum(v * weight(o) for v, o, _ in bl_), 2), LIM["restack_blob"], False, bx[:6], ticket=f"Compare {name(cast, k)} with the master {' and '.join(say(x) for x in bx[:3])}: it is missing or drawn differently there. Trace the master exactly: every strand, edge and detail of {name(cast, k)} that is visible in the master is there, at the same place, in the same colours." + (f" It reaches too far: there the master shows {' and '.join(name(cast, x) for x in sorted(covers[k]))} in plain view, which is another cel. Take away what covers it and close the edge where the master has it." if k in covers else ""))
    for k, b in light.items(): R.add("shade", k, round(sum(v for v, _ in b), 2), None, True, [pct((o[1].start, o[0].start, o[1].stop, o[0].stop), (W, H)) for _, o in b[:6]], note="drawn as in the master, in another tone")
    named = [x[1] for v in own.values() for x in v] + seen; rest = [b for b in bl if b[1] not in named]; tot = sum(b[0] for b in rest); R.add("restack", "all", round(tot, 2), LIM["restack_total"], tot <= LIM["restack_total"], [pct((o[1].start, o[0].start, o[1].stop, o[0].stop), (W, H)) for _, o in rest[:6]], note="what is drawn differently and charged to no part, everything together")
    Image.fromarray(np.hstack([C.M, C.stack().clip(0, 255).astype(np.uint8), np.repeat((D * 2).clip(0, 255).astype(np.uint8)[..., None], 3, 2)])).resize((int(W * 3 * 900 / H), 900)).save(cast.run / "restack.jpg", quality=90)
    # pair: both sides of the face are there and of a size
    if f:
        from .face import sides
        for k in FEATURES:
            if k not in cast.parts or not (cast.cels / f"{k}.png").exists() or (only and k != only): continue
            a, box = load(cast, k); S = {s: v.sum() for s, v in sides(a, box, f["head"]["cx"]).items()}; q = min(S.values()) / max(max(S.values()), 1); R.add("pair", k, round(float(q), 2), LIM["pair"], q >= LIM["pair"], ticket=f"{nm_(cast, k)} must be there for both eyes, each complete, at the same size and place as in the master.")
        if not only and not cast.sheet: check_even(cast, R, f, C)
    return C


def check_even(cast, R, f, C):
    """even: what comes in pairs is a pair: the picture's left one against the right one in a mirror. The value says how many times further apart they are than good hand-drawn pairs go; the brows may be further apart than that, as far as the rig evens them out by moving points"""
    from . import even
    L = LIM["even"]; M, S = even.pairs(cast, f); odd = lambda k: cast.parts.get(k, {}).get("odd"); W, H = f["size"]; at = lambda k: (lambda P: [pct((*P.min(0), *P.max(0)), (W, H))])(np.concatenate([p for p, _ in S[k][0].values()]))
    def seen(k):                                                                          # what hair, a hat or, for what lies in the eye, the lid covers in the master is the painter's guess
        z = C.above(k) if k in C.order else np.zeros((H // C.f + 1, W // C.f + 1), bool)
        if k in ("iris", "eye_white"): z = z | np.any([C.a[q][..., 3] > 128 for q in ("lash_up", "lash_low") if q in C.a] or [z], 0) | (C.a["eye_white"][..., 3] < 128 if k == "iris" else False)
        def fn(P): i = np.round(P / C.f).astype(int); ok = (i >= 0).all(1) & (i[:, 0] < z.shape[1]) & (i[:, 1] < z.shape[0]); i = np.clip(i, 0, [z.shape[1] - 1, z.shape[0] - 1]); return ok & ~z[i[:, 1], i[:, 0]]
        return fn
    for k, (q, px) in S.items():
        if odd(k): continue
        skip = {"iris": ("in",), "lash_shut": ("long", "slant", "high", "in", "bend")}.get(k, ()); two = even.pair(M, q, px); d = even.differ(two["L"], two["R"], skip); v, _ = even.worst(d, L, k); note = ""      # (she may look to a side; and the rig lays a shut lash along its own line, at the eye's width)
        if v > 1 and k != "lash_shut":
            t = even.pair(M, q, px, seen(k)); w = 0.0 if t is None else even.worst(e := even.differ(t["L"], t["R"], skip), L, k)[0]
            if w < v: note = "where both sides show; under the hair or the lid they differ more"; v, d = w, (d if t is None else e)
        say = even.words(d, L, k); mend = k == "brow" and v > 1 and even.worst(d, LIM["even_mend"])[0] <= 1
        R.add("even", k, round(v, 2), 1, v <= 1 or mend, at(k) if v > 1 else [], note=f"{say}{': the rig evens it out' if mend else ''}" if v > 1 else note,
              ticket=f"{nm_(cast, k)} are no pair: {say}. The two mirror each other about the middle of the face: the same length, slant, height, thickness and shape. Where the master itself draws them unevenly do not trace the difference: draw both the way that lies half way between the two." if v > 1 else "")
    if "eye_white" in S and not odd("eye_white"):
        v = abs(M.high); R.add("even", "eyes", round(v, 1), LIM["even_eyes"], v <= LIM["even_eyes"], at("eye_white") if v > LIM["even_eyes"] else [], note=f"the eye on the picture's {'left' if M.high > 0 else 'right'} sits {v:.1f} % of half the face's width higher than the other" if v > LIM["even_eyes"] else "")
    if (e := even.ears(cast, f, M, seen("head"))) and not odd("head"):
        n = ("top", "lower end", "outer edge"); d = [b - a for a, b in zip(e["L"], e["R"])]; i = int(np.argmax(np.abs(d) / [1, 1, 1.6])); v = abs(d[i]) / (1.6 if i == 2 else 1); R.add("even", "ears", round(v, 1), LIM["even_ears"], v <= LIM["even_ears"], note=f"the {n[i]} of the ear on the picture's right lies {abs(d[i]):.0f} % of half the face's width further {('up' if d[i] > 0 else 'down') if i < 2 else ('out' if d[i] > 0 else 'in')} than the other's" if v > LIM["even_ears"] else "", ticket="The two ears are no pair: they sit at the same height, stand out equally far and have the same size, as in a mirror.")


def nm_(cast, k): return cast.parts[k]["part"].split(":")[0]


def _grow(b, W, H): d = .02 * W; return max(b[0] - d, 0), max(b[1] - d, 0), min(b[2] + d, W), min(b[3] + d, H)


def _box(z): ys, xs = np.nonzero(z); return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1


def show(R, stage=""):
    for r in R.rows:
        if not r["ok"]: print(f"  FAIL {r['gate']:8} {r['part']:11} {r['value']} (limit {r['limit']}) {'at ' + str(r['where'][:3]) if r['where'] else ''} {r['note']}")
    if any(r["gate"] == "shade" for r in R.rows): print("  shade    in another tone than the master, drawn the same; nothing to repaint: " + ", ".join(f"{r['part']} {r['value']}" for r in R.rows if r["gate"] == "shade"))
    for r in R.rows:
        if r["gate"] == "even" and r["ok"] and r["note"].endswith("evens it out"): print(f"  even     {r['part']} {r['value']}: {r['note']}")
    ok = sum(r["ok"] for r in R.rows); print(f"  {stage}{ok}/{len(R.rows)} gates passed")
