"""Painting the cels: each part is one picture of its own, drawn whole by the painter from the master, then cleaned and put
in its place. Nothing of the master is ever pasted into a cel and no cel is cut out of another picture: that is where
halos, seams, and holes shaped like whatever lay on top come from (docs/METHOD.md)."""
import hashlib, json, os, tomllib
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from .cast import ROOT
from .painter import Painter

PROMPT, DRAW = ((ROOT / f"prompts/{n}.txt").read_text() for n in ("part", "draw"))
VIEWS = tomllib.loads((ROOT / "prompts/views.toml").read_text())


def rgba(p): return np.asarray(Image.open(p).convert("RGBA"))


def prompt(cast, k, ticket=""):
    p = cast.parts[k]
    note = "\n".join(x for x in (p.get("note", ""), f"THE LAST TRY WAS REJECTED. {ticket}" if ticket else "") if x)
    if p.get("own"): return p["own"].format(without=p["without"], notes=note).strip()
    return (DRAW if p.get("new") else PROMPT).format(part=p["part"], hidden=p["hidden"], without=p["without"], notes=note).strip()


def face_box(cast):
    """the face tile: a square of the master round the features, found from the bald head (without its ears: the widest run at the height of the cheeks would hold them)"""
    if (b := cast.opt("face_box")):
        return tuple(b)
    if (f := cast.run / "face_box.json").exists(): return tuple(json.loads(f.read_text()))      # fixed once made: every cel painted from the tile lies by it, also after the head is painted again
    a = rgba(cast.cels / "head.png")[..., 3] > 128
    ys = np.flatnonzero(a.any(1)); top, bot = ys[0], ys[-1]
    lab, n = nd.label(a[top:bot]); xs = np.flatnonzero((lab == 1 + np.argmax(nd.sum(a[top:bot], lab, range(1, n + 1)))).any(0))
    w = xs[-1] - xs[0]; cx = (xs[0] + xs[-1]) / 2; s = int(w * 1.06); y1 = int(bot + .03 * w)
    return int(cx - s / 2), y1 - s, int(cx - s / 2) + s, y1


def clean(a, speck=48):
    """what a cel must be before anything measures it: no faint veil, no specks, no colour where nothing is drawn"""
    a = a.copy(); al = a[..., 3]
    al[al < 12] = 0; al[al > 246] = 255
    lab, n = nd.label(al > 0, np.ones((3, 3)))
    if n > 1:
        sz = np.bincount(lab.ravel(), minlength=n + 1); pk = nd.maximum(al, lab, range(n + 1))
        drop = np.flatnonzero((sz < speck) | (np.asarray(pk) < 90)); drop = drop[drop > 0]
        al[np.isin(lab, drop)] = 0
    a[al == 0] = 0
    return a


def sized(a, w, h):
    """a picture of another size, its edge kept clean: no colour of empty pixels in it, and no stairs when a small one is enlarged"""
    p = a.astype(np.float32); p[..., :3] *= p[..., 3:] / 255; p = cv2.resize(p, (w, h), interpolation=cv2.INTER_AREA if w < a.shape[1] else cv2.INTER_CUBIC); al = p[..., 3:].clip(0, 255); return np.dstack([np.where(al > 1, p[..., :3] * 255 / np.maximum(al, 1), 0), al]).round().clip(0, 255).astype(np.uint8)


def main_pieces(a, part=.04):
    """only the strokes that matter: flecks beside a lash are noise"""
    lab, n = nd.label(a[..., 3] > 60, np.ones((3, 3))); sz = np.bincount(lab.ravel(), minlength=n + 1); sz[0] = 0; keep = nd.binary_dilation(np.isin(lab, np.flatnonzero(sz >= part * sz.max())), iterations=4); a = a.copy(); a[~keep] = 0; return a


def bleed(a, r=12):
    """the colour of the edge runs on a little into the empty pixels round it, so no sampler ever mixes black or white into an outline"""
    al = a[..., 3]
    solid = al > 24
    if not solid.any(): return a
    d, i = nd.distance_transform_edt(~solid, return_indices=True)
    o = a.copy(); z = ~solid & (d <= r)
    o[..., :3][z] = a[..., :3][i[0][z], i[1][z]]
    return o


def drift(a, m, cells=7, reach=24):
    """How far the cel sits from the master, region by region. In each cell the pixels that carry lines are matched at every
    small shift; a pixel that something else covers in the master costs no more than `cap`, so covered parts do not vote.
    -> [(x, y, dx, dy, gain)] : the cel at (x, y) belongs dx, dy further; gain: how much better that fits (0..1)"""
    h, w = a.shape[:2]; cap = 70.0; f = max(1, round(max(h, w) / 1800))                    # work at about 1800 px
    A, M = (cv2.resize(i, (w // f, h // f), interpolation=cv2.INTER_AREA).astype(np.float32) for i in (a, m))
    al = cv2.erode((A[..., 3] > 250).astype(np.uint8), np.ones((3, 3))) > 0
    g = cv2.cvtColor(A[..., :3], cv2.COLOR_RGB2GRAY); e = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)) * al
    if not al.any(): return []
    ys, xs = np.nonzero(al); y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    st = max(48, int(max(y1 - y0, x1 - x0) / cells)); out = []; r = max(2, int(np.ceil(reach / f))); rng = np.random.default_rng(1)
    S = [(dx, dy) for dy in range(-r, r + 1) for dx in range(-r, r + 1)]
    for cy in range(y0, y1, st):
        for cx in range(x0, x1, st):
            E = e[cy:cy + st, cx:cx + st]; q = np.argwhere(E > 60)
            if len(q) < 60: continue
            q = q[rng.permutation(len(q))[:500]] + [cy, cx]; c = A[q[:, 0], q[:, 1], :3]
            cost = np.array([np.minimum(np.abs(M[np.clip(q[:, 0] + dy, 0, M.shape[0] - 1), np.clip(q[:, 1] + dx, 0, M.shape[1] - 1), :3] - c).max(-1), cap).mean() for dx, dy in S]).reshape(2 * r + 1, 2 * r + 1)
            j, i = np.unravel_index(cost.argmin(), cost.shape); best, here = cost[j, i], cost[r, r]
            if best > .62 * np.median(cost) or i in (0, 2 * r) or j in (0, 2 * r): continue                                       # nothing in the master looks like it: covered, or redrawn
            sub = lambda l, c0, u: 0 if l + u - 2 * c0 <= 1e-6 else .5 * (l - u) / (l + u - 2 * c0)
            dx = i - r + (sub(cost[j, i - 1], best, cost[j, i + 1]) if 0 < i < 2 * r else 0); dy = j - r + (sub(cost[j - 1, i], best, cost[j + 1, i]) if 0 < j < 2 * r else 0)
            out.append((float(q[:, 1].mean() * f), float(q[:, 0].mean() * f), float(dx * f), float(dy * f), float(1 - best / max(here, 1e-6))))
    return out


def place(a, m):
    """the cel put where the master has it: a shift and scale through the regions' drift, only when they agree that it is off"""
    h, w = a.shape[:2]; d = np.array(drift(a, m)).reshape(-1, 5)
    info = dict(regions=len(d), drift=None, fitted=False)
    if not len(d): return a, info
    off = lambda q: round(float(np.percentile(np.hypot(q[:, 2], q[:, 3]), 80)), 2)
    info["drift"] = off(d)
    if info["drift"] > 1.2 and len(d) >= 2:
        x, y, u, v = d[:, 0], d[:, 1], d[:, 0] + d[:, 2], d[:, 1] + d[:, 3]; k = np.ones(len(d))
        for _ in range(8):                                                                  # u = s x + tx, v = s y + ty, regions that disagree lose their vote
            W = k / k.sum(); mx, my, mu, mv = (W * x).sum(), (W * y).sum(), (W * u).sum(), (W * v).sum(); den = (W * ((x - mx) ** 2 + (y - my) ** 2)).sum()
            s = (W * ((x - mx) * (u - mu) + (y - my) * (v - mv))).sum() / den if den > (.04 * w) ** 2 and len(d) > 3 else 1.0
            tx, ty = mu - s * mx, mv - s * my; r = np.hypot(s * x + tx - u, s * y + ty - v); k = 1 / (1 + (r / 1.5) ** 2)
        if .92 < s < 1.08:
            T = np.array([[s, 0, tx], [0, s, ty]], np.float32); p = a.astype(np.float32); p[..., :3] *= p[..., 3:] / 255
            q = cv2.warpAffine(p, T, (w, h), flags=cv2.INTER_CUBIC); al = q[..., 3:].clip(0, 255)
            q = np.dstack([np.where(al > 1, q[..., :3] * 255 / np.maximum(al, 1), 0), al]).round().clip(0, 255).astype(np.uint8)
            d2 = np.array(drift(q, m)).reshape(-1, 5)
            if len(d2) and off(d2) < .75 * info["drift"]:
                info.update(fitted=True, scale=round(float(s), 4), shift=[round(float(tx + (s - 1) * mx), 1), round(float(ty + (s - 1) * my), 1)], before=info["drift"], drift=off(d2)); a, d = q, d2
    bad = [[round(float(v), 1) for v in q[:4]] for q in d if np.hypot(q[2], q[3]) > 4 and q[4] > .25]
    if bad: info["moved"] = bad                                                              # regions that still sit elsewhere than in the master: [x, y, dx, dy]
    return a, info


def view(cast, name, painter=None, repair="", take=0):
    """a whole picture of the character with something taken off -> runs/<name>/views/<view>.png. `repair`: one thing to mend in it, said with its place."""
    P = Painter(painter, cast.run); d = cast.run / "views"; d.mkdir(exist_ok=True); f = d / f"{name}.png"; m = Image.open(cast.master).convert("RGB"); v = {**VIEWS.get(name, {}), **cast.opt("views", {}).get(name, {})}
    if f.exists() and not repair: return f
    src = f if repair else cast.master if v.get("of", "master") == "master" else view(cast, v["of"], painter)
    if repair: keep = d / f"{name}.before.png"; keep.write_bytes(f.read_bytes()); src = keep
    t = VIEWS["repair"]["text"].format(what=repair) if repair else v["text"].format(extra=v.get("extra", "")); p = P.paint(t.strip(), [src], size="4k", aspect=aspect(m), take=take, label=f"view_{name}"); im = Image.open(p).convert("RGB")
    if im.size != m.size: im = im.resize(m.size, Image.LANCZOS)
    im.save(f); print(f"  view {name}{': repaired' if repair else ''}", flush=True); return f


def own_view(cast, k):
    """a view mended for this part alone, if the loop made one"""
    v = f'{cast.parts[k].get("from", "")}@{k}'; return v if (cast.run / "views" / f"{v}.png").exists() else None


def mend(cast, k, what, painter=None, take=0):
    """a ticket for a part that lies behind: first the view it is painted from is put right (for this part only), then the part is painted again from it"""
    v = cast.parts[k]["from"]; own = f"{v}@{k}"; f = cast.run / "views" / f"{own}.png"
    f.write_bytes(view(cast, v, painter).read_bytes())                                     # always from the clean view: repairs on repairs wear a picture out
    view(cast, own, painter, repair=what, take=take)


def aspect(m): return min(("3:4", "2:3", "4:5", "1:1", "9:16"), key=lambda a: abs(int(a.split(":")[0]) / int(a.split(":")[1]) - m.width / m.height))


def hair_inside(cast, k):
    """the inner back hair drawn in code: the silhouette of the hair that lies in front of it, a little smaller, closed behind the neck, in the hair's own shadow tone with quiet strands and an ink line. Plainer than a painted one, and never wrong; nobody sees it at rest."""
    h, f = rgba(cast.cels / "hair_front.png"), rgba(cast.cels / "head.png"); H, W = h.shape[:2]; q = 4; S = lambda a: cv2.resize(a, (W // q, H // q), interpolation=cv2.INTER_AREA); hs, fs = S(h), S(f); al = hs[..., 3] > 128; hd = fs[..., 3] > 128
    ys, xs = np.flatnonzero(hd.any(1)), np.flatnonzero(hd.any(0)); chin, w = ys[-1], np.ptp(xs); z = nd.binary_fill_holes((cv2.morphologyEx(np.pad(al | hd, 60).astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (81, 81))) > 0)[60:-60, 60:-60] | al | hd); yy, xx = np.mgrid[:z.shape[0], :z.shape[1]]
    cx = xs.mean(); n = 9; f = (xx - cx) / w * n + .5; i = np.floor(f).astype(int); ln = np.array([.07, .13, .09, .15, .10, .14, .08, .12])[i % 8]; low = chin + w * (ln * (1 - np.abs(2 * (f - i) - 1 + .25 * np.sign(xx - cx)).clip(0, 1) ** 1.6) + .02) - .10 * w * ((xx - cx) / (.6 * w)) ** 2; long = cast.parts[k].get("between", "hair_long"); lf = cast.cels / f"{long}.png"; hangs = lf.exists() and long in cast.parts      # `between`: the two tails it closes the gap of
    if hangs:                                          # long hair hangs on both sides: the inside goes on down between them and behind the body, and ends nowhere in sight
        g = S(rgba(lf))[..., 3] > 128; bd = S(rgba(cast.cels / "body.png"))[..., 3] > 128 if (cast.cels / "body.png").exists() else g; row = np.maximum.accumulate(g, 1) & np.maximum.accumulate(g[:, ::-1], 1)[:, ::-1]; row = cv2.erode(row.astype(np.uint8), np.ones((1, 2 * int(.13 * w) + 1), np.uint8)) > 0; z = np.where(yy > chin - .5 * w, row | hd, z); low = np.where(bd | g, chin + .9 * w, np.maximum(low, np.where(np.maximum.accumulate(bd[::-1], 0)[::-1], chin + .9 * w, low)))
    if hangs and long != "hair_long": z &= (np.abs(xx - cx) < .50 * w); low = np.minimum(low, chin + .36 * w)      # between tails it is a curtain behind the neck, short and narrow: a tilt must not swing it out over a shoulder
    z &= yy < low; z = nd.binary_erosion(z, iterations=max(2, int((.075 if hangs else .018) * w))); soft = nd.gaussian_filter(z.astype(np.float32), 2.0); z = soft > .5
    px = hs[al][:, :3].astype(float); lum = px.mean(1); ink = np.percentile(px, 2, 0); base = np.median(px[(lum > np.percentile(lum, 15)) & (lum < np.percentile(lum, 50))], 0) * .70
    if "between" in cast.parts[k] and hangs: t_ = S(rgba(lf)); t_ = t_[t_[..., 3] > 128][:, :3].astype(float); l_ = t_.mean(1); dark = t_[(l_ > 45) & (l_ < .66 * np.percentile(l_, 90))]; base = np.median(dark, 0) * .85 if len(dark) > 400 else base      # the shade the tails have on their inner side
    rng = np.random.default_rng(3); r = (xx - cx) / np.maximum(40, .35 * w + .25 * (yy - ys[0])); s = nd.gaussian_filter1d(rng.normal(size=400), 2.2); t = np.interp(r * 60 + 200, np.arange(400), s); t = t / (np.abs(s).max() + 1e-6)
    c = base * (1 + .05 * t[..., None] - .12 * np.clip((yy - ys[0]) / (chin - ys[0]), 0, 1)[..., None]); e = nd.distance_transform_edt(z) <= max(1.5, .0045 * w); c = np.where(e[..., None], ink, c)
    i = nd.distance_transform_edt(~z, return_distances=False, return_indices=True); c = c[i[0], i[1]]; a = np.clip((cv2.resize(soft, (W, H), interpolation=cv2.INTER_CUBIC) - .5) * 5 + .5, 0, 1); o = np.dstack([cv2.resize(c.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR), a * 255]).round().clip(0, 255).astype(np.uint8); o[o[..., 3] == 0] = 0; return o


def premul(a): p = a.astype(np.float32); p[..., :3] *= p[..., 3:] / 255; return p


def trim(cast, k, seed):
    """A cel that holds a flat piece of something that really lies behind (the inner hair beside the neck, painted along with the front curls): the piece starts at a raw edge that runs along the neck or the jaw (`seed`, a mask at a third of the size), and ends at the next ink line. It is taken off; the cel behind shows there. -> how much went, in parts of the cel"""
    a = rgba(cast.cels / f"{k}.png").copy(); H, W = a.shape[:2]; h, w = seed.shape; s = cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA); al = s[..., 3] > 128; c = s[..., :3].astype(int); lum = c @ [3, 6, 1] / 10; ink = lum < .5 * np.median(lum[al]); gone = np.zeros_like(al); lab, n = nd.label(nd.binary_dilation(seed, iterations=4))
    for i in range(1, n + 1):
        ring = (lab == i) & nd.binary_dilation(seed & (lab == i), iterations=7) & nd.binary_erosion(al, iterations=3) & ~ink
        if ring.sum() < 8: continue
        t = np.median(c[ring], 0); same = nd.binary_opening((np.abs(c - t).max(-1) < 22) & al, iterations=1); l2, _ = nd.label(same); ids = np.unique(l2[ring & same]); r = np.isin(l2, ids[ids > 0])
        if 0 < r.sum() < .12 * al.sum(): gone |= r
    if not gone.any(): return 0.0
    gone = nd.binary_closing(gone, iterations=3) & al; rim = al & ~gone; near = nd.binary_dilation(gone, iterations=8); thin = rim & ~nd.binary_dilation(nd.binary_opening(rim, iterations=4), iterations=5) & near; gone |= thin; rim = al & ~gone; lab, n = nd.label(rim); sz = nd.sum(rim, lab, range(1, n + 1)); gone |= np.isin(lab, 1 + np.flatnonzero(sz < .02 * al.sum()))      # the ink that closed the piece on its outer side goes with it
    m = cv2.resize(nd.gaussian_filter(gone.astype(np.float32), .7), (W, H), interpolation=cv2.INTER_CUBIC); was = a.copy(); a[..., 3] = (a[..., 3] * (1 - np.clip((m - .5) * 5 + .5, 0, 1))).astype(np.uint8); was[..., 3] -= a[..., 3]; was[was[..., 3] == 0] = 0
    lab, n = nd.label(a[..., 3] > 0, np.ones((3, 3))); sz = np.bincount(lab.ravel()); z = np.isin(lab, np.flatnonzero(sz < 4e-4 * W * H)) & (lab > 0) & cv2.resize(nd.binary_dilation(gone, iterations=12).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool); was[z] = a[z]; a[z] = 0      # crumbs of ink left along the cut go with the piece
    Image.fromarray(clean(was), "RGBA").save(cast.cels / ".behind.png"); Image.fromarray(clean(a), "RGBA").save(cast.cels / f"{k}.png"); behind(cast, mark=True); return float(gone.sum() / al.sum())      # the piece is good paint, in its place: the inner back hair gets it (finish.py)


def behind(cast, mark=False):
    """the piece that trim() took off the front hair, as long as the front hair is still the picture it was taken from"""
    f, j = cast.cels / ".behind.png", cast.cels / ".behind.json"; h = hashlib.sha1((cast.cels / "hair_front.png").read_bytes()).hexdigest() if (cast.cels / "hair_front.png").exists() else ""
    if mark: j.write_text(json.dumps(h)); return f
    return f if f.exists() and j.exists() and json.loads(j.read_text()) == h else None


def hand_back(cast, C, k="hair_front", low="hair_long"):
    """Locks that belong to the long hair and were painted along with the front hair: they come out raw (an outer edge with no ink) right on top of the same paint. From that edge to the next ink line the cel below has them already, so the front hair gives them back. C: gates.Cels. -> how much went, in parts of the cel"""
    if k not in C.a or low not in C.a: return 0.0
    a, b = C.a[k], C.a[low]; al, bl = a[..., 3] > 128, b[..., 3] > 128; e, ink = C.outline(k); f = lambda i: cv2.GaussianBlur(i[..., :3].astype(np.float32), (0, 0), 2.0); lum = a[..., :3].astype(np.float32) @ [.3, .59, .11]; dark = lum < .62 * np.median(lum[al]); same = al & bl & (np.abs(f(a) - f(b)).max(-1) < 34)
    raw = e & ~ink & nd.binary_erosion(bl, iterations=2) & nd.binary_dilation(same, iterations=3); lab, n = nd.label(nd.binary_dilation(raw, iterations=3)); gone = np.zeros(al.shape, np.float32); q = C.W / 1168; hd = nd.binary_dilation(C.a["head"][..., 3] > 60, iterations=int(10 * q)) if "head" in C.a else np.zeros_like(al)
    for i, o in enumerate(nd.find_objects(lab), 1):
        z = (lab == i) & raw
        if z.sum() < 16 * q: continue
        ys = np.flatnonzero(z.any(1)); y0, y1 = ys[0], ys[-1]; rows = np.zeros_like(al); rows[y0:min(y1 + int(14 * q), C.H)] = True; free = al & rows & ~dark & (same | nd.binary_dilation(z, iterations=4)); l2, _ = nd.label(free); ids = np.unique(l2[nd.binary_dilation(z, iterations=4) & free]); r = np.isin(l2, ids[ids > 0])
        over = np.flatnonzero((r & hd).any(1))                                            # what lies over the head stays: an ear may be under it
        if len(over): y0 = over[-1] + 1; r[:y0] = False
        if not 16 * q < r.sum() < .25 * al.sum(): continue
        ramp = np.clip((np.arange(C.H) - y0) / (22 * q), 0, 1)[:, None]; gone = np.maximum(gone, r * ramp)
    if not gone.any(): return 0.0
    g = gone > .5; line = al & dark & nd.binary_dilation(g, iterations=5) & ~nd.binary_dilation(al & ~dark & ~g, iterations=3); gone = np.maximum(gone, line); rest = al & (gone < .5); lab, n = nd.label(rest); sz = np.bincount(lab.ravel()); gone[(lab > 0) & np.isin(lab, np.flatnonzero(sz < .012 * al.sum()))] = 1      # the ink that closed the piece on its far side, and crumbs
    gone = np.maximum(gone, nd.binary_dilation(gone > .5, iterations=4) & ~nd.binary_dilation(al & (gone < .5), iterations=1))      # its soft rim too
    o = rgba(cast.cels / f"{k}.png").copy(); m = np.clip(cv2.resize(nd.gaussian_filter(gone, .8), (o.shape[1], o.shape[0]), interpolation=cv2.INTER_CUBIC), 0, 1); o[..., 3] = (o[..., 3] * np.clip(1 - m * 1.15, 0, 1)).astype(np.uint8); o[o[..., 3] == 0] = 0; held = behind(cast); Image.fromarray(clean(o), "RGBA").save(cast.cels / f"{k}.png"); held and behind(cast, mark=True); return float((gone > .5).sum() / al.sum())


def uncopy(cast, k, others):
    """The last cure for a cel that still holds copies of strands lying on it: the copies are taken out. Where the cel's own paint lies on both sides of such a strand it is closed across (nobody sees more than its edge); where it does not, there was nothing of it."""
    a = rgba(cast.cels / f"{k}.png").copy(); q = 3; H, W = a.shape[:2]; S = lambda i: cv2.resize(i, (W // q, H // q), interpolation=cv2.INTER_AREA); s = S(a); al = s[..., 3] > 128; eq = np.zeros_like(al)
    for o in others: b = S(rgba(cast.cels / f"{o}.png")); z = al & (b[..., 3] > 200); eq |= z & (nd.uniform_filter((np.abs(s[..., :3].astype(int) - b[..., :3]).max(-1) < 24).astype(np.float32) * z, 7) > .6)
    eq = nd.binary_dilation(nd.binary_opening(eq, iterations=2), iterations=3) & al
    if not eq.any(): return 0.0
    own = al & ~eq; lab, n = nd.label(own); sz = nd.sum(own, lab, range(1, n + 1)); own = np.isin(lab, 1 + np.flatnonzero(sz > .004 * al.sum())); r = int(.022 * W / q); fill = cv2.morphologyEx(np.pad(own, r).astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))[r:-r, r:-r].astype(bool) & al & ~own
    c = cv2.inpaint(s[..., :3].copy(), ((~own) & nd.binary_dilation(fill, iterations=6)).astype(np.uint8), 5, cv2.INPAINT_TELEA); up = lambda i: cv2.resize(i, (W, H), interpolation=cv2.INTER_CUBIC); keep = np.clip((up(nd.gaussian_filter((own | fill).astype(np.float32), .7)) - .5) * 5 + .5, 0, 1); f = np.clip(up(nd.gaussian_filter(fill.astype(np.float32), .7)), 0, 1)[..., None]
    a[..., :3] = (a[..., :3] * (1 - f) + up(c) * f).clip(0, 255).astype(np.uint8); a[..., 3] = (a[..., 3] * keep).astype(np.uint8); Image.fromarray(clean(a), "RGBA").save(cast.cels / f"{k}.png"); return float(eq.sum() / al.sum())


CODE = {"hair_inside": hair_inside}                                                       # cels that can be drawn without a painter (parts.toml: code = ...)


def tile(cast):
    b = face_box(cast); t = cast.run / "tile_face.png"
    im = Image.open(cast.master).convert("RGB").crop(b).resize((2048, 2048), Image.LANCZOS); im.save(t)
    (cast.run / "face_box.json").write_text(json.dumps(b)); return t


def paint(cast, keys=None, tickets=None, takes=None, painter=None, sizes=("4k", "2k"), parallel=int(os.environ.get("KIRIE_PARALLEL", 6))):
    """paints the parts (all, or `keys`), cleans and places them -> cels/<part>.png, cels/<part>.json"""
    P = Painter(painter, cast.run); cast.cels.mkdir(exist_ok=True); tickets, takes = tickets or {}, takes or {}; ar = aspect(Image.open(cast.master))

    def one(k):
        try: return paint_one(k)
        except RuntimeError as e:
            if not (cast.cels / f"{k}.png").exists(): raise
            print(f"  {k}: {e} (the old cel stays)", flush=True)

    def paint_one(k):
        t = cast.parts[k].get("tile"); src = cast.run / "tile_face.png" if t else cast.run / "views" / f"{v}.png" if (v := own_view(cast, k) or cast.parts[k].get("from")) and not peels else cast.master
        f = peeled[k] if peels else P.paint(prompt(cast, k, tickets.get(k, "")), [src] + ([cast.run / look] if (look := cast.parts[k].get("look")) else []), size=sizes[1] if t else cast.parts[k].get("size", sizes[0]), aspect="1:1" if t else ar, transparent=True, take=takes.get(k, 0), label=k)
        a = rgba(f); M = np.asarray(Image.open(src if t else cast.master).convert("RGB"))
        if a.shape[:2] != M.shape[:2]: a = sized(a, M.shape[1], M.shape[0])
        a = clean(a); a = main_pieces(a) if k == "lash_shut" else a; was = a; a, info = (a, dict(new=True)) if cast.parts[k].get("new") else place(a, M)
        if peels and not t and (info.get("drift") or 99) > 3 and (off := json.loads(f.with_suffix(".json").read_text())["off"]) <= 4: a, info = was, dict(regions=max(2, info["regions"]), drift=min(off, 3.0), fitted=False, peeled=True)      # on a long smooth outline the patches slide; every step of it lay on the picture before
        if peels and t and info.get("fitted") and info["drift"] > 3: a, info = was, {**info, "fitted": False}      # a fit that does not fit moves a good eye
        a = clean(a); Image.fromarray(a, "RGBA").save(cast.cels / f"{k}.png")
        (cast.cels / f"{k}.json").write_text(json.dumps(dict(source=f.name, take=takes.get(k, 0), ticket=tickets.get(k, ""), place=info, view=own_view(cast, k))))
        print(f"  {k}: {info}", flush=True)

    peels = P.spec["kind"] == "comfy"; peeled = {}                                        # local models get there step by step, over pictures that many parts share
    def peel_(K): from . import peel; peeled.update(peel.paint(cast, [k for k in K if not cast.parts[k].get("code")], takes, P)) if peels else None
    keys = [k for k in (keys or cast.parts) if k in cast.parts and not cast.parts[k].get("derived")]
    late = [k for k in keys if cast.parts[k].get("tile")]; early = [k for k in keys if k not in late]; need = {cast.parts[k]["from"] for k in early if cast.parts[k].get("from")} if not peels else set()
    if peels: coded = [k for k in early if cast.parts[k].get("code")]; early = [k for k in early if k not in coded]; peel_(early)
    with ThreadPoolExecutor(parallel) as ex:
        vs = {v: ex.submit(view, cast, v, painter) for v in need}; first = [ex.submit(one, k) for k in early if not cast.parts[k].get("from")]
        for v in vs.values(): v.result()
        first += [ex.submit(one, k) for k in early if cast.parts[k].get("from")]
        for x in first: x.result()
    for k in coded if peels else []:                                                       # what nobody sees at rest is drawn in code at once
        Image.fromarray(clean(CODE[cast.parts[k]["code"]](cast, k)), "RGBA").save(cast.cels / f"{k}.png"); (cast.cels / f"{k}.json").write_text(json.dumps(dict(source="code", take=0, ticket="", place={}, view=None))); print(f"  {k}: drawn in code", flush=True)
    if late:                                                                              # the face tile needs the head: it says where the face is. So nothing is built on a head that does not lie on the master's
        for n in (1, 2):
            j = json.loads((cast.cels / "head.json").read_text()); d = j.get("place", {}); ok = d.get("regions", 0) >= 2 and (d.get("drift") or 99) <= 3.0
            if ok or "head" not in keys: break
            print("  head: not in its place, painted again before the face is cut to it", flush=True); tickets["head"] = "The head came back at another size or place than in the master. Trace it: the jaw, the ears and the nose lie on exactly the same pixels, at exactly the same size. Everything where the hair, the neck and the body were is empty."; takes["head"] = int(j.get("take") or 0) + 1; peel_(["head"]); one("head")
        tile(cast); peel_(late)
        with ThreadPoolExecutor(parallel) as ex: list(ex.map(one, late))
    print(f"  {P.money(P.spent())} spent in this run")
