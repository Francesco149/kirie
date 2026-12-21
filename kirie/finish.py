"""What code does to a painted cel before anyone uses it. Gates and rig both read cels through `cel()`, so they see the same thing.

body: the neck is geometry, carried straight up behind the head. hair_back: the shade the master shows, no loose ends above the eyes."""
import hashlib, json
import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from .ground import ground
from .cels import rgba
_rgba = rgba


class Skull:
    """the three numbers of the head this needs, from the bald head alone"""
    def __init__(self, cast):
        from .face import head_shape
        f = cast.cels / "head.png"; s = cast.cels / ".skull.json"; t = str(f.stat().st_mtime_ns); j = json.loads(s.read_text()) if s.exists() else {}
        if j.get("t") != t: h = head_shape(rgba(f)); j = dict(t=t, cx=h["cx"], crown=h["crown"], chin=h["chin"], R=h["R"]); s.write_text(json.dumps(j))
        self.cx, self.crown, self.chin, self.R = j["cx"], j["crown"], j["chin"], j["R"]; self.eye = self.chin - .48 * (self.chin - self.crown)


def _behind(cast):
    from .cels import behind                                                               # (cels.py reads this file's results, so not at the top)
    return behind(cast)


def cel(cast, k, file=False):
    """a cel as it is used (full size, master coordinates or its tile's). file: the file that holds it, where there is one"""
    rgba = (lambda p: p) if file else _rgba
    f = cast.cels / f"{k}.png"
    if cast.sheet:
        arms = [cast.cels / f"{q}.png" for q in ("arm_r", "arm_l") if k == "body" and q in cast.order and cast.order.index(q) < cast.order.index(k) and (cast.cels / f"{q}.png").exists()]
        if arms and not cast.parts[k].get("derived"):
            key = hashlib.sha256("".join(f"{p.name}{p.stat().st_mtime_ns}" for p in [f, cast.master, *arms]).encode() + open(__file__, "rb").read()).hexdigest()[:16]; d = cast.cels / ".final"; o = d / f"{k}-{key}.png"
            if not o.exists(): d.mkdir(exist_ok=True); [x.unlink(missing_ok=True) for x in d.glob(f"{k}-*.png")]; a = _back(cast, _rgba(f), arms); t = o.with_suffix(f".{id(a)}.part"); Image.fromarray(a, "RGBA").save(t, "PNG"); t.rename(o)
            return rgba(o)
        if cast.parts[k].get("derived") or not _above(cast, k): return rgba(f)
        from .cast import Cast
        key = hashlib.sha256("".join(f"{p.name}{p.stat().st_mtime_ns}" for p in [f, *_above(cast, k)]).encode() + open(__file__, "rb").read()).hexdigest()[:16]; d = cast.cels / ".final"; o = d / f"{k}-{key}.png"
        if not o.exists():
            d.mkdir(exist_ok=True); [x.unlink(missing_ok=True) for x in d.glob(f"{k}-*.png")]
            a = _flank(cast, _rgba(f), cast.parts[k]["ends"]) if cast.parts[k].get("ends") else _cap(cast, k, _rgba(f)) if k in ("arm_l", "arm_r") else _under(cast, k, _rgba(f), Skull(Cast(cast.run.parent)).R / json.loads((cast.run / "sheet.json").read_text())["px"])      # (an arm swings out from under everything: it ends where it is drawn to end)
            t = o.with_suffix(f".{id(a)}.part"); Image.fromarray(a, "RGBA").save(t, "PNG"); t.rename(o)
        return rgba(o)
    if not (cast.cels / "head.png").exists(): return rgba(f)
    if k not in ("body", "hair_back"):
        over = [q for q in cast.order if q.endswith("_over") and (j := cast.cels / f"{q}.json").exists() and k in json.loads(j.read_text()).get("in_front_of", [])]      # only where locks really come out in front of this very part
        if cast.parts[k].get("from") not in ("nobody", "behind") or cast.parts[k].get("derived") or cast.parts[k].get("on") == "body": return _root(cast, k, _rgba(f), over) if over else rgba(f)
        key = hashlib.sha256("".join(f"{p.name}{p.stat().st_mtime_ns}" for p in [f, cast.cels / "head.png", *_above(cast, k)]).encode() + repr(over).encode() + open(__file__, "rb").read()).hexdigest()[:16]; d = cast.cels / ".final"; o = d / f"{k}-{key}.png"
        if not o.exists(): d.mkdir(exist_ok=True); [x.unlink(missing_ok=True) for x in d.glob(f"{k}-*.png")]; a = _under(cast, k, _rgba(f), Skull(cast).R); a = _root(cast, k, a, over) if over else a; t = o.with_suffix(f".{id(a)}.part"); Image.fromarray(a, "RGBA").save(t, "PNG"); t.rename(o)
        return rgba(o)
    if k == "hair_back" and not cast.parts[k].get("code"): return rgba(f)
    need = [f, cast.cels / "head.png"] + ([cast.cels / f"{q}.png" for q in cast.order if (cast.cels / f"{q}.png").exists() and not cast.parts[q].get("tile") and not cast.parts[q].get("derived")] if k == "hair_back" else []) + [x for x in [_behind(cast)] if k == "hair_back" and x]; key = hashlib.sha256("".join(f"{p.name}{p.stat().st_mtime_ns}" for p in need).encode() + open(__file__, "rb").read()).hexdigest()[:16]; d = cast.cels / ".final"; o = d / f"{k}-{key}.png"
    if not o.exists():
        d.mkdir(exist_ok=True); [x.unlink(missing_ok=True) for x in d.glob(f"{k}-*.png")]; H = Skull(cast); a = _rgba(f); a = a if k == "hair_back" and cast.parts[k].get("between") else _neck_on(a, (0, 0, 1.0), H) if k == "body" else _inside(cast, a, (0, 0, 1.0), H); a = _nape(cast, a, H) if k == "hair_back" and "hair_long" not in cast.parts and not cast.parts[k].get("between") else a; a = _spread(cast, a, H) if k == "hair_back" and "hair_long" not in cast.parts and not cast.parts[k].get("between") else a; t = o.with_suffix(f".{id(a)}.part"); Image.fromarray(a, "RGBA").save(t, "PNG"); t.rename(o)
    return rgba(o)


def _nape(cast, a, H):
    """The inner side of a bob. The painter lets it end in an arch where neck, collar or headphones lay over it, and in a tilt the arch comes into view as a straight cut with the wall behind it. So behind the neck it goes on down to nearly where its sides end, in its own colour, and ends in points with its own ink. Only under a cover: nothing that shows at rest changes."""
    q = 4; h, w = a.shape[:2]; S = lambda i: cv2.resize(i, (w // q, h // q), interpolation=cv2.INTER_AREA); s = S(a); al = s[..., 3] > 128; R, cx = H.R / q, H.cx / q; yy, xx = np.mgrid[:al.shape[0], :al.shape[1]]; cover = np.zeros_like(al)
    for f in _above(cast, "hair_back"): cover |= S(rgba(f)[..., 3]) > 200
    m_ = max(2, int(.05 * R)); cover = nd.binary_erosion(cv2.morphologyEx(np.pad(cover, 4 * m_).astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * m_ + 1, 2 * m_ + 1)))[4 * m_:-4 * m_, 4 * m_:-4 * m_] > 0, iterations=2); low = np.where(al.any(0), al.shape[0] - 1 - al[::-1].argmax(0), -1); col = np.arange(len(low)); side = [low[(col > cx + u * R) & (col < cx + v * R)] for u, v in ((-1.2, -.3), (.3, 1.2))]
    if min(len(v) and v.max() for v in side) <= 0: return a
    tips = [int(np.argmax(np.where((col > cx + u * R) & (col < cx + v * R), low, -1))) for u, v in ((-1.2, -.3), (.3, 1.2))]; y = min(low[tips[0]], low[tips[1]]); mid = float(np.median(low[int(cx - .25 * R):int(cx + .25 * R)]))
    if not .22 * R < y - mid < 1.3 * R: return a                                           # no arch, or no hair there at all
    u = np.clip((xx - tips[0]) / max(tips[1] - tips[0], 1), 0, 1); saw = np.abs((u * 6.3 + .5 * np.sin(7 * u + 1)) % 2 - 1) ** .7; end = y - .04 * R - .20 * R * saw; inside = (xx > tips[0]) & (xx < tips[1]); top = np.where(low > 0, low, al.shape[0])[None]; new = inside & (yy > mid - .12 * R) & (yy <= end) & ~al & cover & (yy > np.minimum(top, mid) - .5 * R); lab, n = nd.label(new | al); new &= np.isin(lab, np.unique(lab[al]))
    if new.sum() < .02 * R * R: return a
    lum = s[..., :3].astype(np.float32) @ [.3, .59, .11]; near = al & (yy > mid - .5 * R) & inside; ink = lum < .6 * np.median(lum[near]); c = np.median(s[near & ~ink][:, :3].astype(float), 0); inkc = np.percentile(s[al][:, :3].astype(float), 1.5, 0); up = lambda i, m=cv2.INTER_CUBIC: cv2.resize(i.astype(np.float32), (w, h), interpolation=m)
    both = al | new; soft = np.clip((up(nd.gaussian_filter(both.astype(np.float32), 1.0)) - .5) * 5 + .5, 0, 1); zone = up(nd.binary_dilation(new, iterations=2), cv2.INTER_NEAREST) > .5; A = a[..., 3] / 255.; na = np.where(zone, np.maximum(A, soft), A); lw = max(2.0, .014 * H.R); line = np.clip(lw + .5 - nd.distance_transform_edt(na > .5), 0, 1) * zone
    old = ink & al & nd.binary_dilation(new, iterations=max(2, int(.05 * R))) & cover; k_ = np.clip((up(nd.gaussian_filter((new | old).astype(np.float32), .7)) - .25) / .4, 0, 1) * (up(cover, cv2.INTER_NEAREST) > .5); k_ = np.maximum(k_, (1 - A) * zone)[..., None]      # (the ink that closed the arch is inside now, and goes)
    fill = c * (1 - line[..., None]) + inkc * line[..., None]; o = np.dstack([a[..., :3] * (1 - k_) + fill * k_, na * 255]).clip(0, 255).astype(np.uint8); o[o[..., 3] == 0] = 0; return o


def _spread(cast, a, H):
    """The inner hair must not end where the thing before it does. An ear, a headband, the edge of a tail each goes its own way in a turn or a tilt, and hair that ended right behind them leaves a window with the wall in it. Two places: where it meets other hair at her back (tails, a mane) under an ear, it goes on behind that hair, by a quarter of the head's half width; and a bite between its locks under a collar or a headband closes. Only under a cover: nothing that shows at rest changes."""
    q = 4; h, w = a.shape[:2]; S = lambda i: cv2.resize(i, (w // q, h // q), interpolation=cv2.INTER_AREA); s = S(a); al = s[..., 3] > 128; R, cx, chin, eye = H.R / q, H.cx / q, H.chin / q, H.eye / q; yy, xx = np.mgrid[:al.shape[0], :al.shape[1]]; hair, other, back = np.zeros_like(al), np.zeros_like(al), np.zeros_like(al)
    for k in cast.order[cast.order.index("hair_back") + 1:]:
        if cast.parts[k].get("tile") or cast.parts[k].get("derived") or not (cast.cels / f"{k}.png").exists(): continue
        b = S(rgba(cast.cels / f"{k}.png")[..., 3]) > 200
        if cast.parts[k].get("rides") == "hair_back" and cast.parts[k].get("from") in ("nobody", "behind"): back |= b
        if k in ("body", "head") or cast.parts[k].get("on") == "body": other |= b
        else: hair |= b
    disc = lambda n: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * n + 1, 2 * n + 1)); far = lambda m: nd.distance_transform_edt(~m) if m.any() else np.full(m.shape, 1e6); cover = nd.binary_erosion(hair | other, iterations=2); deep = nd.distance_transform_edt(np.pad(hair | other, 1, constant_values=True))[1:-1, 1:-1] > .10 * R; da, db = far(al), far(back)
    meet = (da < .15 * R) & (db < .15 * R) & nd.binary_dilation(other, iterations=2) & (np.abs(xx - cx) > .6 * R) & (yy > eye - .5 * R) & (yy < chin); new = (far(meet) < .30 * R) & (da < .26 * R) & cover & deep      # (under an ear, from where the two meet)
    n = int(.12 * R); bite = (cv2.morphologyEx(np.pad(al, 2 * n).astype(np.uint8), cv2.MORPH_CLOSE, disc(n))[2 * n:-2 * n, 2 * n:-2 * n] > 0) & ~al & nd.binary_erosion(other, iterations=2) & (yy > eye); lab, k = nd.label(bite); new |= np.isin(lab, 1 + np.flatnonzero(np.asarray(nd.sum(bite, lab, range(1, k + 1))) > .012 * R * R)) if k else bite      # (what lies between two of its points is no bite)
    new = nd.binary_propagation(al, mask=al | new) & ~al; m_ = max(1, int(.03 * R)); new &= cv2.morphologyEx(np.pad(al | new, 4 * m_).astype(np.uint8), cv2.MORPH_OPEN, disc(m_))[4 * m_:-4 * m_, 4 * m_:-4 * m_] > 0      # (no thorns)
    if new.sum() < .004 * R * R: return a
    lum = s[..., :3].astype(np.float32) @ [.3, .59, .11]; flat_ = al & (lum > .6 * np.median(lum[al])) & nd.binary_erosion(al, iterations=2); i = nd.distance_transform_edt(~flat_, return_distances=False, return_indices=True); c = cv2.GaussianBlur(s[i[0], i[1], :3].astype(np.float32), (0, 0), .04 * R); ink = np.percentile(s[al][:, :3].astype(float), 1.5, 0); up = lambda i, m=cv2.INTER_CUBIC: cv2.resize(i.astype(np.float32), (w, h), interpolation=m)
    soft = np.clip((up(nd.gaussian_filter((al | new).astype(np.float32), 1.0)) - .5) * 5 + .5, 0, 1); zone = up(nd.binary_dilation(new, iterations=2), cv2.INTER_NEAREST) > .5; A = a[..., 3] / 255.; na = np.where(zone, np.maximum(A, soft), A); lw = max(2.0, .014 * H.R); line = np.clip(lw + .5 - nd.distance_transform_edt(na > .5), 0, 1) * zone
    old = al & ~nd.binary_erosion(al, iterations=max(2, int(.03 * R))) & nd.binary_dilation(new, iterations=max(2, int(.03 * R))) & (hair | other); k_ = np.clip((up(nd.gaussian_filter((new | old).astype(np.float32), .7)) - .25) / .4, 0, 1) * (up(hair | other, cv2.INTER_NEAREST) > .5); k_ = np.maximum(k_, (1 - A) * zone)[..., None]      # (the ink of the old edge is inside now, and goes)
    fill = up(c, cv2.INTER_LINEAR) * (1 - line[..., None]) + ink * line[..., None]; o = np.dstack([a[..., :3] * (1 - k_) + fill * k_, na * 255]).clip(0, 255).astype(np.uint8); o[o[..., 3] == 0] = 0; return o


def _back(cast, a, arms):
    """Clothes that came back reaching further over an arm than in the master (a second cuff): where the arm's own cel is what the master shows and the clothes are not, they end."""
    q = 3; H, W = a.shape[:2]; S = lambda i: cv2.resize(i, (W // q, H // q), interpolation=cv2.INTER_AREA); m, s = S(np.asarray(Image.open(cast.master).convert("RGB"))).astype(int), S(a); f = lambda i: nd.uniform_filter(np.minimum(np.abs(i[..., :3].astype(int) - m).max(-1), 90).astype(np.float32), 9); gone = np.zeros(m.shape[:2], bool)
    for p in arms: b = S(_rgba(p)); gone |= (s[..., 3] > 128) & (b[..., 3] > 200) & (f(b) < 26) & (f(s) > f(b) + 14)
    gone = cv2.morphologyEx(cv2.morphologyEx(gone.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((15, 15))), cv2.MORPH_OPEN, np.ones((11, 11))) > 0; lab, n = nd.label(gone); gone = np.isin(lab, 1 + np.flatnonzero(nd.sum(gone, lab, range(1, n + 1)) > 8e-4 * gone.size)) if n else gone
    if not gone.any(): return a
    al = s[..., 3] > 60; rest = al & ~gone; lab, n = nd.label(nd.binary_opening(rest, iterations=3)); sz = nd.sum(rest, lab, range(1, n + 1)); keep = nd.binary_dilation(np.isin(lab, 1 + np.flatnonzero(np.asarray(sz) > .02 * al.sum())), iterations=4) & rest; gone = al & ~keep      # what is left of the piece outside goes too
    g = np.clip((cv2.resize(nd.gaussian_filter(gone.astype(np.float32), 1.2), (W, H), interpolation=cv2.INTER_CUBIC) - .5) * 5 + .5, 0, 1); a = a.copy(); A = a[..., 3] * (1 - g); e = (nd.distance_transform_edt(A > 128) < .0022 * W) & nd.binary_dilation(cv2.resize(gone.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0, iterations=12); ink = np.percentile(a[a[..., 3] > 250][:, :3].astype(float), 1, 0); a[e & (A > 128), :3] = ink.astype(np.uint8); a[..., 3] = A.astype(np.uint8); from .cels import clean; return clean(a, 900)      # (and no crumbs)


def _flank(cast, a, over):
    """cloth that comes out from under a hem (a skirt under a sweater): what lies beside the hem is hidden by the arms only, and stands there as a cut corner when they go up. Its side runs in one inked line from the end of the hem to its own outermost point"""
    b = rgba(cast.cels / f"{over}.png")[..., 3] > 128; al = a[..., 3] > 128; a = a.copy(); H, W = al.shape; ys = np.flatnonzero(b.any(1)); low = np.arange(int(ys[-1] - .16 * np.ptp(ys)), ys[-1]); cx = int(np.median(np.flatnonzero(al.any(0)))); inkc = np.percentile(a[al][:, :3].astype(float), 1.5, 0); lw = max(4.0, W / 480); yy, xx = np.mgrid[:H, :W]
    for s in (-1, 1):
        ends = np.array([(np.flatnonzero(b[y]) * s).max() * s for y in low]); i = int((ends * s).argmax()); y0 = int(low[i]); x0 = int(ends[i]) - s * int(.012 * W); c = np.flatnonzero(al[y0:].any(0)); x1 = int((c * s).max() * s); y1 = y0 + int(np.flatnonzero(al[y0:, x1])[-1])
        if (x1 - x0) * s < 4: continue
        side = (xx - x0) * s > 0; d = ((yy - y0) * (x1 - x0) * s - (xx - x0) * s * (y1 - y0)) / np.hypot(x1 - x0, y1 - y0); gone = side & (d < 0); near = side & (d >= 0) & (d < lw) & al; a[..., 3] = np.where(gone, 0, a[..., 3]); k = np.clip(lw - d, 0, 1)[..., None] * near[..., None]; a[..., :3] = (a[..., :3] * (1 - k) + inkc * k).astype(np.uint8)
    a[a[..., 3] == 0] = 0; return a


def _cap(cast, k, a):
    """An arm is asked to go on under what covers its top, and painters like to go on as far as the shoulder: where that stands out over the empty background beside the body, the arm ends lower, in a round cap with its own ink, under its cover."""
    q = 4; H, W = a.shape[:2]; S = lambda i: cv2.resize(i, (W // q, H // q), interpolation=cv2.INTER_AREA); m = S(np.asarray(Image.open(cast.master).convert("RGB"))).astype(int); bg = np.median(m[:8, :20].reshape(-1, 3), 0); e = np.abs(m - bg).max(-1) < 14; lab, _ = nd.label(e); t = np.unique(np.r_[lab[:, 0], lab[:, -1]]); e = nd.binary_erosion(np.isin(lab, t[t > 0]), iterations=2); al = S(a[..., 3]) > 128; up = np.zeros_like(al)
    for f in _above(cast, k): up |= S(rgba(f)[..., 3]) > 60
    rows = np.flatnonzero(al.any(1)); out = al & e & ~up; out[rows[0] + int(.4 * np.ptp(rows)):] = False; out = nd.binary_opening(out, iterations=1)
    if out.sum() < 30: return a
    y = int(np.flatnonzero(out.any(1))[-1]) + int(.006 * H / q); r = al[min(y + int(.04 * H / q), al.shape[0] - 1)]; xs = np.flatnonzero(r); c, w = (xs[0] + xs[-1]) / 2 * q, np.ptp(xs) / 2 * q * 1.04; h = .55 * w; yy, xx = np.mgrid[:H, :W]; u = np.clip(np.abs(xx - c) / w, 0, 1); d = yy - (y * q + h * (1 - np.sqrt(1 - u ** 2))); A = a[..., 3] * np.clip(d + .5, 0, 1); lw = .0022 * W; k_ = np.clip(lw + .5 - np.abs(d - lw), 0, 1)[..., None]; ink = np.percentile(a[a[..., 3] > 250][:, :3].astype(float), 1.5, 0); o = np.dstack([a[..., :3] * (1 - k_) + ink * k_, A]).clip(0, 255).astype(np.uint8); o[o[..., 3] == 0] = 0; return o


def _above(cast, k):
    """the painted cels that lie on part k, the features left out"""
    return [cast.cels / f"{q}.png" for q in cast.order[cast.order.index(k) + 1:] if not cast.parts[q].get("tile") and not cast.parts[q].get("derived") and (cast.cels / f"{q}.png").exists()]


def _under(cast, k, a, R):
    """Whatever the painter is told, a thing that lies behind others tends to stop where they begin: at a raw edge with no ink, or at a bite in the shape of an ear. At rest nobody sees it, in the first movement everybody does. So it grows on underneath: from its raw edges by a third of the head's half width, and across the bites in it, never out from under its cover. It takes the colour it had at that edge and closes with its own ink. Nothing that shows at rest changes."""
    q = 4; H, W = a.shape[:2]; S = lambda i: cv2.resize(i, (W // q, H // q), interpolation=cv2.INTER_AREA); s = S(a); al = s[..., 3] > 128; cover, skull = np.zeros_like(al), np.zeros_like(al); r = R / q; disc = lambda n: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * n + 1, 2 * n + 1))
    for f in _above(cast, k):
        b = S(rgba(f)[..., 3]) > 200; cover |= b
        if f.stem in ("head", "hair_front"): skull |= b
    cover, skull = (nd.binary_erosion(x, iterations=2) for x in (cover, skull)); lum = s[..., :3].astype(np.float32) @ [.3, .59, .11]; g = np.where(al, lum, 255.); w = al.astype(np.float32); mean = nd.uniform_filter(lum * w, 25) / np.maximum(nd.uniform_filter(w, 25), 1e-4); ink = (g < mean - np.maximum(np.minimum(14, .42 * mean), .16 * mean)) | (g < 22); edge = al & ~nd.binary_erosion(al, border_value=1); raw = edge & ~nd.binary_dilation(ink, iterations=3) & nd.binary_dilation(cover, iterations=2); fat = lambda n_: nd.binary_dilation(cv2.morphologyEx(np.pad(al, 60).astype(np.uint8), cv2.MORPH_OPEN, disc(max(2, int(n_ * r))))[60:-60, 60:-60] > 0, iterations=2); raw &= fat(.07) | (cast.sheet is not None)      # black paint is its own ink. A thin lock that ends under a cover ends there: only a broad mass has a cut to mend
    way = lambda m: (lambda g_: (nd.sobel(g_, 0), nd.sobel(g_, 1)))(nd.gaussian_filter(m.astype(np.float32), 3)); (ay, ax), (by, bx) = way(al), way(cover); turn_ = (ay * by + ax * bx) / np.maximum(np.hypot(ay, ax) * np.hypot(by, bx), 1e-6); closed = edge & cover & (nd.distance_transform_edt(cover) < .16 * r) & (turn_ < -.93) & (not cast.sheet) & fat(.11); raw |= closed      # also where the painter closed the cut with ink: it runs along the cover's own edge, just inside. (Not on a body: an arm moves away from what it covers)
    lab, n = nd.label(nd.binary_dilation(raw, iterations=max(2, int(.03 * r))))
    if n: raw &= np.isin(lab, 1 + np.flatnonzero(nd.sum(raw, lab, range(1, n + 1)) > .12 * r))      # a speck is a gap in the ink line
    yy, xx = np.mgrid[:al.shape[0], :al.shape[1]]; saw = np.abs(((xx + .35 * yy) / (.15 * r) + .6 * np.sin(xx / (.23 * r))) % 2 - 1); dist, (ri, rj) = nd.distance_transform_edt(~raw, return_indices=True); vy, vx = yy - ri, xx - rj; ahead = -(vy * ay[ri, rj] + vx * ax[ri, rj]) / np.maximum(np.hypot(vy, vx) * np.hypot(ay[ri, rj], ax[ri, rj]), 1e-6); dist = np.where((ahead > .62) | (dist < 1.5), dist, 1e6)      # only onwards, the way the hair was going: sideways it would fill the gaps between the locks
    grow = (nd.gaussian_filter(np.clip(1.5 - dist / (.34 * r * (1 if cast.sheet else .45 + .55 * saw)), 0, 1), (.05 if cast.sheet else .02) * r) > .5) if raw.any() else raw; n_ = int(.32 * r); bites = (cv2.morphologyEx(np.pad(al, n_).astype(np.uint8), cv2.MORPH_CLOSE, disc(n_))[n_:-n_, n_:-n_] > 0) & skull & ~al; inner = cast.cels / "hair_back.png"; behind_ = nd.binary_erosion(S(cel(cast, "hair_back")[..., 3]) > 128, iterations=max(2, int(.05 * r))) if not cast.sheet and k != "hair_back" and "hair_back" in cast.parts and inner.exists() else np.zeros_like(al); grow &= ~behind_; bites &= ~behind_; i_ = nd.distance_transform_edt(~(nd.binary_erosion(al, iterations=3) & ~nd.binary_dilation(ink, iterations=1)), return_distances=False, return_indices=True); alike = (lambda c_: np.abs(c_[..., :3].astype(float) - np.median(S(cel(cast, "hair_back"))[..., :3][behind_].astype(float), 0)).max(-1) < 60) if behind_.any() else (lambda c_: False); fade = edge & cover & behind_ & alike(s); cut_ = closed & behind_ & ~fade & alike(s[i_[0], i_[1]])      # with more hair of the same shade right behind it nothing has to grow: such an edge only fades out, also where the painter closed the cut with ink: that line is the outline of an ear, and stays standing when the ear goes (of another shade, black before green, it would be a hole)
    new = (nd.gaussian_filter((grow | bites | al).astype(np.float32), .05 * r) > .5) & cover & ~al & (grow | bites); lab, n = nd.label(new)
    if n: new &= np.isin(lab, 1 + np.flatnonzero(nd.sum(new, lab, range(1, n + 1)) > .002 * r * r))
    if fade.any() or cut_.any(): d_ = lambda m: nd.distance_transform_edt(~m) if m.any() else np.full(m.shape, 1e6); f_ = np.where(al & cover & behind_, np.clip(np.minimum(d_(fade) / (.12 * r), (d_(cut_) - .045 * r) / (.04 * r)), 0, 1), 1).astype(np.float32); a = a.copy(); a[..., 3] = (a[..., 3] * np.clip(cv2.resize(nd.gaussian_filter(f_, 1), (W, H), interpolation=cv2.INTER_LINEAR), 0, 1)).astype(np.uint8); a[a[..., 3] == 0] = 0
    if not new.any(): return a
    both = al | new; m_ = max(1, int(.05 * r)); z = al | (cv2.morphologyEx(np.pad(both, 4 * m_).astype(np.uint8), cv2.MORPH_OPEN, disc(m_))[4 * m_:-4 * m_, 4 * m_:-4 * m_] > 0); lab, n = nd.label(z); z = np.isin(lab, np.unique(lab[al])) & z; new = z & ~al      # no thorns, no islands
    own = nd.binary_erosion(al, iterations=3) & ~nd.binary_dilation(ink, iterations=1); px = s[own][:, :3].astype(np.float32); l_ = lum[own]; px = px[(l_ >= np.percentile(l_, 8)) & (l_ <= np.percentile(l_, 32))]; c = np.broadcast_to(np.median(px, 0) if len(px) else np.median(s[al][:, :3], 0), s[..., :3].shape).astype(np.float32).copy()      # one flat tone, the shade of this very hair: what lies under a cover is in shadow, and smears give it away
    if not cast.sheet: thin = ink & ~nd.binary_dilation(nd.binary_opening(ink, iterations=4), iterations=3); body_ = nd.binary_erosion(al, iterations=2) & ~nd.binary_dilation(thin, iterations=1); i = nd.distance_transform_edt(~body_, return_distances=False, return_indices=True); on = s[i[0], i[1], :3].astype(np.float32); c = np.where((grow & ~bites)[..., None], on, c)      # hair goes on as the strands right above it: the nearest colours, black ones too, carried on without a blur
    inkc = np.percentile(s[al][:, :3].astype(float), 1.5, 0); up = lambda i, m=cv2.INTER_CUBIC: cv2.resize(i.astype(np.float32), (W, H), interpolation=m)
    soft = np.clip((up(nd.gaussian_filter(z.astype(np.float32), 1.0)) - .5) * 5 + .5, 0, 1); near = up(nd.binary_dilation(new, iterations=2), cv2.INTER_NEAREST) > .5; A = a[..., 3] / 255.; na = np.where(near, np.maximum(A, soft), A); lw = max(2.0, .016 * R); d = nd.distance_transform_edt(na > .5); back = nd.binary_dilation(new, iterations=3) & (nd.binary_erosion(S(rgba(inner)[..., 3]) > 128, iterations=max(2, int(.05 * r))) if not cast.sheet and "hair_back" in cast.parts and inner.exists() else np.zeros_like(al)); line = (1 - up(nd.gaussian_filter(back.astype(np.float32), 1))) * np.clip(lw + .5 - d, 0, 1) * (up(nd.binary_dilation(new, iterations=1), cv2.INTER_NEAREST) > .5); fill = up(c, cv2.INTER_LINEAR); fill = fill * (1 - line[..., None]) + inkc * line[..., None]      # ink only where it ends anew
    seam = ink & al & nd.binary_dilation(new if not cast.sheet else bites & new, iterations=max(2, int(.035 * r))) & cover;
    k_ = np.where(near | (up(seam, cv2.INTER_NEAREST) > .5), np.clip((up(new | seam) - .3) / .4, 0, 1), 0); k_ = np.maximum(k_, (1 - A) * near)[..., None];      # (the ink that closed the cut is inside now, and goes)
    o = a[..., :3] * (1 - k_) + fill * k_; out = np.dstack([o, na * 255]).clip(0, 255).astype(np.uint8); out[out[..., 3] == 0] = 0; return out


def _root(cast, k, a, over):
    """A part that grows out from between the locks (a horn, an ear): its hidden root runs under them only as far as a movement can uncover. A longer one comes out on their other side."""
    q = 4; H, W = a.shape[:2]; S = lambda i: cv2.resize(i, (W // q, H // q), interpolation=cv2.INTER_AREA); al = S(a[..., 3]) > 128; up = np.zeros_like(al)
    for o in over: up |= S(rgba(cast.cels / f"{o}.png")[..., 3]) > 128
    see = al & ~up
    if not see.any() or not (al & up).any(): return a
    r = .085 * Skull(cast).R / q; d = nd.distance_transform_edt(~nd.binary_opening(see, iterations=2)); keep = np.clip((cv2.resize(nd.gaussian_filter((d <= r).astype(np.float32), 1.2), (W, H), interpolation=cv2.INTER_CUBIC) - .5) * 5 + .5, 0, 1); a = a.copy(); a[..., 3] = (a[..., 3] * keep).astype(np.uint8); a[a[..., 3] == 0] = 0; return a


def _inside(cast, a, box, H):
    """The inner back hair, made safe whatever was painted. One closed mass, strictly inside the silhouette of the hair that lies on it, in the shade the master shows where that hair is in view (else the front hair's own shadow), closed with an ink line wherever the master has empty background beside it. Where the front hair gave up a piece that lies behind the neck (cels.trim), that piece is the art and the mass under it is flat."""
    q, M = 4, np.asarray(Image.open(cast.master).convert("RGB")); W, h = M.shape[1] // q, M.shape[0] // q; S = lambda i: cv2.resize(i, (W, h), interpolation=cv2.INTER_AREA); lum = lambda i: i @ [.3, .59, .11]; disc = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)); R = H.R / q; yy, xx = np.mgrid[:h, :W]
    m = S(M).astype(float); bg = ground(m); me, hf = S(a), S(rgba(cast.cels / "hair_front.png")); hd = S(rgba(cast.cels / "head.png"))[..., 3] > 128; up = np.zeros((h, W), bool)
    for k in cast.order[cast.order.index("hair_back") + 1:]:
        if not cast.parts[k].get("tile"): up |= S(rgba(cast.cels / f"{k}.png")[..., 3]) > 20
    f = _behind(cast); P = rgba(f) if f else None; p4 = S(P) if P is not None else None
    # shade: the master's, where it shows
    paint = p4 if P is not None else me; ink = lum(paint[..., :3].astype(float)) < .55 * np.median(lum(paint[paint[..., 3] > 250][:, :3].astype(float))); see = (paint[..., 3] > 250) & ~ink & (np.abs(m - bg).max(-1) > 16)
    if P is None: see = nd.binary_erosion(see, iterations=2) & ~nd.binary_dilation(up, iterations=3)
    c = hf[hf[..., 3] > 250][:, :3].astype(float); l = lum(c); t = np.median(l); c = c[l > .5 * t]; l = l[l > .5 * t]; dark = np.median(c[l < np.percentile(l, 22)], 0) * .94
    if lum(dark) > .72 * np.median(l): dark = np.median(c, 0) * .62                         # flat hair with hardly a shadow on it
    if P is None and see.any(): see &= (np.abs(m - dark).max(-1) < 75) | (np.abs(m - me[..., :3].astype(float)).max(-1) < 45)                        # what shows there may be a hat or a wall
    if see.sum() > 1e-4 * see.size: want = np.median(m[see] if P is None else p4[see][:, :3].astype(float), 0)
    else: want = dark
    if lum(want) > .84 * np.median(l) and not (np.abs(want - dark).max() > 70 and np.ptp(want) > 60): want = dark      # strays of the front hair: the inside is never as light as the outside (a lining of another colour may be)
    # shape: the painter's own drawing, left alone. Only what is plainly wrong is touched: a big piece over empty background, loose ends above the eyes, a hollow in the middle
    e = np.abs(m - bg).max(-1) < 10; lab, _ = nd.label(e); t = np.unique(np.r_[lab[0], lab[:, 0], lab[:, -1]]); outer = np.isin(lab, t[t > 0]); o = nd.binary_opening((np.abs(m - bg).max(-1) < 9) & ~up & ~outer, iterations=1); lab, k = nd.label(o); sz = nd.sum(o, lab, range(1, k + 1)) if k else []
    e = outer | np.isin(lab, 1 + np.flatnonzero(np.asarray(sz) > .008 * R * R)); sky = o & (me[..., 3] < 128)            # the background: what hangs together with the picture's edge, and the gaps between locks. Only specks are backed by it, and none the painter left open
    n = int(.5 * R); long_ = S(rgba(cast.cels / "hair_long.png"))[..., 3] > 128 if "hair_long" in cast.parts and (cast.cels / "hair_long.png").exists() else np.zeros_like(hd); sil = cv2.morphologyEx(np.pad((hf[..., 3] > 128) | hd | long_, n).astype(np.uint8), cv2.MORPH_CLOSE, disc(int(.35 * R)))[n:-n, n:-n] > 0; sil = cv2.morphologyEx(nd.binary_fill_holes(sil).astype(np.uint8), cv2.MORPH_OPEN, disc(int(.12 * R))) > 0; inner = cv2.erode(sil.astype(np.uint8), disc(max(2, int(.03 * R)))) > 0; chin = H.chin / q
    z = me[..., 3] > 128; top = yy < H.eye / q; z &= ~top | (cv2.dilate(sil.astype(np.uint8), disc(2)) > 0); z = nd.binary_fill_holes(z | (cv2.erode(hd.astype(np.uint8), disc(max(2, int(.10 * R)))) > 0) & inner & (yy < chin - .35 * R)); core = hd | (S(rgba(cast.cels / "body.png")[..., 3]) > 128); big = P is not None and (p4[..., 3] > 128).sum() > .08 * z.sum()
    if big: v = z | (p4[..., 3] > 128); z |= (cv2.morphologyEx(np.pad(v, n).astype(np.uint8), cv2.MORPH_CLOSE, disc(int(.45 * R)))[n:-n, n:-n] > 0) & (yy > chin - .5 * R) & (yy < np.flatnonzero((p4[..., 3] > 128).any(1))[-1] - .04 * R) & core      # only straight behind the neck and the jaw: anywhere else the mass ends where it was drawn to end
    over = z & ~up & (e | ((np.abs(m - want).max(-1) > 70) & (lum(m) > .5 * lum(want)))); lab, k = nd.label(over); sz = nd.sum(over, lab, range(1, k + 1)) if k else []; bite = np.isin(lab, 1 + np.flatnonzero(np.asarray(sz) > 5e-5 * z.size)); z &= ~nd.binary_dilation(bite, iterations=1) & ~sky; e = bite
    if not long_.any():                                                                    # where the painted cel shows and already is what the master shows, nothing is touched (small curls at the neck). Crumbs go
        good = ~up & (me[..., 3] > 128) & (np.abs(m - me[..., :3].astype(float)).max(-1) < 45); z |= nd.binary_closing(np.pad(good, 3), iterations=2)[3:-3, 3:-3] & (me[..., 3] > 128); lab, k = nd.label(z); sz = np.bincount(lab.ravel()); z &= ~np.isin(lab, np.flatnonzero(sz < .006 * R * R))
    if long_.any():                                                                        # long hair carries the outline. The inside stays well within it, smooth, or it looks out behind every curl as a second, darker one
        al4 = long_ | hd | (hf[..., 3] > 128); row = np.maximum.accumulate(al4, 1) & np.maximum.accumulate(al4[:, ::-1], 1)[:, ::-1]; row = cv2.morphologyEx(np.pad(row, n).astype(np.uint8), cv2.MORPH_OPEN, disc(int(.45 * R)))[n:-n, n:-n] > 0; z = (cv2.erode(row.astype(np.uint8), disc(int(.09 * R))) > 0) & (yy > H.eye / q - .1 * R) & (np.abs(xx - H.cx / q) < 1.5 * R); low = np.flatnonzero((z | (me[..., 3] > 128)).any(1)); z &= yy < chin + 1.6 * R; e = nd.binary_opening((np.abs(m - bg).max(-1) < 10) & ~up, iterations=1) & z; z &= ~e      # a gap between the locks that shows at rest stays one
    soft = nd.gaussian_filter(z.astype(np.float32), 1.4); H0, W0 = a.shape[:2]; al = np.clip((cv2.resize(soft, (W0, H0), interpolation=cv2.INTER_CUBIC) - .5) * 5 + .5, 0, 1); same = cv2.resize((nd.binary_dilation(z ^ (me[..., 3] > 128), iterations=3)).astype(np.uint8), (W0, H0), interpolation=cv2.INTER_NEAREST) == 0; al = np.where(same, a[..., 3] / 255., al)      # where nothing was changed the edge is the painter's own
    if long_.any():                                                                        # the shade the long hair itself has behind the neck
        lg = S(rgba(cast.cels / "hair_long.png")); w = (lg[..., 3] > 250) & (np.abs(xx - H.cx / q) < .55 * R) & (yy > H.eye / q) & (yy < chin + .3 * R)
        if w.sum() > .01 * R * R: c = lg[w][:, :3].astype(float); l = lum(c); want = np.median(c[(l > .5 * np.median(l)) & (l <= np.median(l) * 1.05)], 0)
    grown = False
    for q_ in [q_ for q_ in cast.order if q_ != "hair_long" and cast.parts[q_].get("rides") == "hair_back" and cast.parts[q_].get("from") in ("nobody", "behind") and (cast.cels / f"{q_}.png").exists()]:      # tails or a mane that also hang behind the neck: the inside is of their shade, or it shows as another layer when she looks up
        lg = S(rgba(cast.cels / f"{q_}.png")); w = (lg[..., 3] > 250) & (np.abs(xx - H.cx / q) < .42 * R) & (yy > chin - .2 * R) & (yy < chin + .9 * R)
        if w.sum() > .12 * R * R:
            c = lg[w][:, :3].astype(float); l = lum(c); want = np.median(c[l > .6 * np.median(l)], 0)
            v = cv2.morphologyEx(np.pad(z | (lg[..., 3] > 128), n).astype(np.uint8), cv2.MORPH_CLOSE, disc(int(.6 * R)))[n:-n, n:-n]; z |= (cv2.erode(v, disc(max(2, int(.07 * R)))) > 0) & (yy > chin - .7 * R) & (yy < chin + .8 * R) & (np.abs(xx - H.cx / q) < .95 * R); grown = True      # and it reaches down behind their upper edge
    if grown: al = np.clip((cv2.resize(nd.gaussian_filter(z.astype(np.float32), 1.4), (W0, H0), interpolation=cv2.INTER_CUBIC) - .5) * 5 + .5, 0, 1)
    # paint: flat, or the painted cel brought to that shade, its ink left alone
    col = np.broadcast_to(want, (H0, W0, 3)).astype(np.float32).copy(); body = a[a[..., 3] > 250][:, :3].astype(float); inkc = np.percentile(body, 1.5, 0)
    l = lum(body); have = np.median(body[l > .6 * np.median(l)], 0); c = a[..., :3].astype(np.float32); rel = (lum(c) / max(lum(have), 1))[..., None]; c = np.where(rel < .55, want if grown else c, np.minimum(c * (want / np.maximum(have, 8)), 255)); k = a[..., 3:] / 255.; col = c * k + col * (1 - k)
    lw = max(2.0, .014 * H.R); solid = al > .5; d = nd.distance_transform_edt(solid); near = cv2.dilate(cv2.resize(e.astype(np.uint8), (W0, H0), interpolation=cv2.INTER_NEAREST), disc(int(2 * lw) + q)) > 0; k = (np.clip(lw + .5 - d, 0, 1) * near)[..., None]; col = col * (1 - k) + inkc * k; out = np.dstack([col, al * 255])
    if P is not None and big: p = P.astype(np.float32); t = p[..., 3:] / 255; o = t + al[..., None] * (1 - t); out = np.dstack([(p[..., :3] * t + col * al[..., None] * (1 - t)) / np.maximum(o, 1e-4), o * 255])
    out = out.clip(0, 255).astype(np.uint8); out[out[..., 3] == 0] = 0; return out


def _walls(a, g, r, cx, R):
    """the neck in row r: the first ink line on either side of the skin (hood and collar may stand right behind it, so the end of the paint says nothing). -> outer left, inner left, inner right, outer right; None where the row is not a clean one"""
    al = a[r, :, 3] > 200; i = max(3, int(.03 * R))
    if not al[cx - i:cx + i + 1].all(): return None
    skin = np.median(g[r, cx - i:cx + i + 1]); dark = ~al | (g[r] < .5 * skin); l = cx - int(np.argmax(dark[cx::-1])); e = cx + int(np.argmax(dark[cx:]))
    if not dark[l] or not dark[e] or not .35 * R < e - l < 1.5 * R: return None
    mid = g[r, l + 3 * i:e - 3 * i]
    if mid.min() < .72 * np.median(mid): return None
    li, ri = l + 1, e - 1; ink = al & (g[r] < .5 * skin)
    while l > 0 and ink[l - 1] and li - l < .06 * R: l -= 1
    while e < len(al) - 1 and ink[e + 1] and e - ri < .06 * R: e += 1
    return l, li, ri, e


def _neck_on(a, box, H):
    """The neck goes on behind the head as geometry, not art. Where the painter's own neck is right (two ink walls, skin, nothing across) it stays and only grows on from its top; whatever else is there above that row (a chin line, a hollow, half a jaw) is gone."""
    q = box[2]; cx, chin, R = int((H.cx - box[0]) / q), int((H.chin - box[1]) / q), H.R / q; g = a[..., :3].astype(float).mean(-1); al = a[..., 3] > 200; t = max(int(chin - .85 * R), 0); n = max(4, int(.05 * R)); r = t; end = min(int(chin + .45 * R), a.shape[0] - n - 8); W = {}
    row = lambda y: W[y] if y in W else W.setdefault(y, _walls(a, g, y, cx, R))
    while r < end:
        p, o = row(r), row(r + n)
        if not p or not o or max(abs(p[1] - o[1]), abs(p[2] - o[2])) > .7 * n: r += 1; continue      # the walls of a neck stand; a jaw's run together
        low = [y for y in range(r + n, chin - int(.25 * R)) if al[y, cx] and g[y, cx - n:cx + n].min() < .5 * np.median(g[r, p[1]:p[2]])]                        # a line across the middle above the chin: what stands over it is a face
        y = chin - int(.25 * R); v = row(y) if y > r + n else None
        if low: r = max(low) + 1; continue
        if v and v[2] - v[1] < .8 * (p[2] - p[1]): r += 1; continue
        break
    if r < end:
        r += 2; l, li, ri, e = row(r) or p; lw = int(np.clip(min(li - l, e - ri), 2, .035 * R)); ink = np.median(np.r_[a[r, l:li, :3], a[r, ri + 1:e + 1, :3]].astype(float), 0); free = [not al[r, max(l - 2 * n, 0)], not al[r, min(e + 2 * n, a.shape[1] - 1)]]; m = int(.5 * R)
        a = a.copy(); c = nd.gaussian_filter1d(a[r:r + 6, li + 2:ri - 1, :3].astype(float).mean(0), .05 * R, axis=0, mode="nearest"); c = np.pad(c, ((2, 2), (0, 0)), "edge"); z = np.zeros(a.shape[:2], bool); z[:r, max(l - m if free[0] else l, 0):(e + m if free[1] else e) + 1] = True; a[z & (a[..., 3] > 0)] = 0
        a[t:r, li - lw:ri + lw + 1] = np.r_[ink, 255].astype(np.uint8); a[t:r, li:ri + 1, :3] = c.astype(np.uint8)
        for j in range(n):                                                                # the two meet without a seam
            f = (j + .5) / n; x = a[r + j, li:ri + 1]; a[r + j, li:ri + 1, :3] = (c * (1 - f) + x[:, :3] * f).astype(np.uint8) if (np.abs(x[:, :3] - c).max(-1) < 40).mean() > .9 else x[:, :3]
        return a
    # no neck to be found: a high collar stands right under the chin. Whatever of a face the painter left on the body goes (skin and the ink round it, not the collar), and a plain neck stands in the collar
    w = int(.36 * R); lim = chin + int(.10 * R); z = np.zeros(a.shape[:2], bool); z[:lim, max(cx - int(1.15 * R), 0):cx + int(1.15 * R)] = True; o = a; pale = z & (a[..., 3] > 250) & (g > 150)
    if pale.sum() < 50: return a
    skin = np.median(a[pale & (np.abs(np.arange(a.shape[1]) - cx) < .3 * R)][:, :3].astype(float), 0); hue = lambda x: cv2.cvtColor((x / 255).astype(np.float32).reshape(-1, 1, 3), cv2.COLOR_RGB2LAB)[:, 0, 1:]; u = hue(skin[None])[0]; f = np.zeros_like(z); px = a[z][:, :3]; h = hue(px); ch = np.hypot(*h.T)
    f[z] = (np.abs(px - skin).max(-1) < 26) | ((ch > .8 * np.hypot(*u)) & (ch > 8) & (h @ u > .80 * ch * np.hypot(*u))); f = nd.binary_opening(f & al, iterations=2); d = max(3, int(.045 * R)); cloth = nd.binary_dilation(nd.binary_opening(al & ~f & (g >= 110), iterations=4), iterations=d + 4); f |= nd.binary_dilation(f, iterations=d) & (g < 110) & z & ~cloth; f = nd.binary_closing(f, iterations=3) & z
    a = a.copy(); a[f] = 0; lab, n_ = nd.label((a[..., 3] > 0) & z); sz = np.bincount(lab.ravel()); out = np.unique(lab[lim - 1]); a[(lab > 0) & ~np.isin(lab, out)] = 0; col = np.flatnonzero(a[:, cx, 3] > 200); top = int(col[0]) if len(col) else chin + 4
    s_ = skin * [.90, .80, .79]; ink = np.percentile(o[pale][:, :3], 1, 0) * .3; lw = max(2, int(.013 * R)); new = np.zeros_like(a); b = top + int(.10 * R); new[t:b, cx - w:cx + w] = np.r_[s_, 255].astype(np.uint8); new[t:b, cx - w - lw:cx - w] = new[t:b, cx + w:cx + w + lw] = np.r_[ink, 255].astype(np.uint8); k = a[..., 3:] / 255.; return np.dstack([a[..., :3] * k + new[..., :3] * (1 - k), np.maximum(a[..., 3], new[..., 3])]).astype(np.uint8)


def chin_shadow(cast):
    """The dark shadow right under the chin, where the artist drew one: it belongs to neither the head nor the neck, so no painter returns it. Its shape is measured (where the master is much darker than the painted neck, touching the jaw), drawn flat in its own tone, and runs on under the jaw so that the head can move. -> picture at a quarter size, or None"""
    if any(not (cast.cels / f"{k}.png").exists() for k in ("head", "body")): return None
    q, M = 4, np.asarray(Image.open(cast.master).convert("RGB")); W, h = M.shape[1] // q, M.shape[0] // q; S = lambda i: cv2.resize(i, (W, h), interpolation=cv2.INTER_AREA); H = Skull(cast); cx, chin, R = H.cx / q, H.chin / q, H.R / q; m, b = S(M).astype(float), S(cel(cast, "body")); hd = S(rgba(cast.cels / "head.png"))[..., 3]; lum = lambda i: i[..., :3].astype(float) @ [.3, .59, .11]; yy, xx = np.mgrid[:h, :W]; up = np.zeros((h, W), bool)
    for k in cast.order[cast.order.index("head") + 1:]:
        if k in cast.parts and not cast.parts[k].get("tile") and not cast.parts[k].get("derived") and (cast.cels / f"{k}.png").exists(): up |= S(rgba(cast.cels / f"{k}.png")[..., 3]) > 40
    near = nd.distance_transform_edt(hd < 128); z = (hd < 40) & ~up & (b[..., 3] > 200) & (near < .24 * R) & (yy > chin - .6 * R) & (np.abs(xx - cx) < .9 * R) & (lum(m) < lum(b) - 42) & (lum(m) < .62 * np.median(lum(b)[(hd < 40) & (b[..., 3] > 200) & (near < .3 * R) & (np.abs(xx - cx) < .3 * R)] if ((hd < 40) & (b[..., 3] > 200) & (near < .3 * R) & (np.abs(xx - cx) < .3 * R)).any() else [255])); z = nd.binary_opening(z, iterations=1); lab, n = nd.label(z)
    if not n: return None
    z &= np.isin(lab, np.unique(lab[z & (near < .05 * R)])); z &= lab > 0
    if z.sum() < .012 * R * R: return None
    tone = np.median(m[z], 0); cols = np.flatnonzero(z.any(0)); f = np.zeros_like(z)
    for x in range(cols[0], cols[-1] + 1):                                                # every column from the shadow's lower edge up under the jaw
        y = np.flatnonzero(z[:, x]); y = y if len(y) else None; e = np.flatnonzero(hd[:, x] >= 40); e = e[e < chin + .1 * R]
        if y is not None and len(e): f[max(int(e[-1] - .22 * R), 0):y[-1] + 1, x] = True
    f = nd.binary_closing(np.pad(f, 4), iterations=3)[4:-4, 4:-4]; a = np.zeros((h, W, 4), np.uint8); a[..., :3] = tone.astype(np.uint8); a[..., 3] = (np.clip(nd.gaussian_filter(f.astype(np.float32), .8), 0, 1) * 255).astype(np.uint8); a[a[..., 3] < 4] = 0; return a


def tips(a):
    """Hair that runs out of the bottom of the picture ends in a straight cut there, and the first movement of the head lifts that cut into view. Every lock that crosses the edge goes on below it, in its own direction and colours, and narrows to a point. -> the picture, taller if there was anything to do"""
    H, W = a.shape[:2]; al = a[..., 3] > 128; row = H - 3; on = al[row]
    if on.sum() < .004 * W: return a
    lum = a[..., :3].astype(np.float32) @ [.3, .59, .11]; n = int(.16 * H); out = np.zeros((H + n, W, 4), np.uint8); out[:H] = a; lab, k = nd.label(on); back = int(.035 * H)
    for i in range(1, k + 1):
        xs = np.flatnonzero(lab == i)
        if len(xs) < 4: continue
        x0, x1 = xs[0], xs[-1]; w = x1 - x0 + 1; strip_ = lum[row - 4:row + 1, x0:x1 + 1].mean(0); m = np.median(strip_); dark = strip_ < m - max(5, .30 * m); cuts = [0] + [int((g[0] + g[-1]) / 2) for g in np.split(np.flatnonzero(dark), np.flatnonzero(np.diff(np.flatnonzero(dark)) > 2) + 1) if len(g) and .03 * W < g.mean() < w - .03 * W] + [w]      # a broad mass is several locks: it parts at its ink lines
        while max(np.diff(cuts)) > .055 * W: j = int(np.argmax(np.diff(cuts))); cuts.insert(j + 1, (cuts[j] + cuts[j + 1]) // 2)
        for c0, c1 in zip(cuts[:-1], cuts[1:]):
            lw = c1 - c0
            if lw < 4: continue
            mid = x0 + (c0 + c1) / 2; cc, trail = (x0 + x1) / 2, []
            for y in range(row, row - back, -2):                                          # the lock's own way, followed upwards
                r_ = al[y]; q_ = int(np.clip(cc, 0, W - 1))
                if not r_[q_]: break
                l_ = q_ - int(np.argmin(r_[q_::-1])) + 1; e_ = q_ + int(np.argmin(r_[q_:])) - 1; l_, e_ = (l_ if l_ <= q_ else 0), (e_ if e_ >= q_ else W - 1)
                if e_ - l_ > 2.2 * w + 12: break
                cc = (l_ + e_) / 2; trail.append((y, cc))
            slope = float(np.polyfit(*np.array(trail).T, 1)[0]) if len(trail) > 8 else 0.0; slope = float(np.clip(slope, -1.2, 1.2)); L = int(min(max(2.6 * lw, .03 * H), n - 2)); src = a[row - 1, x0 + c0:x0 + c1].astype(np.float32); ink = np.percentile(a[row - 40:row, x0:x1 + 1][al[row - 40:row, x0:x1 + 1]][:, :3].astype(np.float32), 2, 0); t = np.arange(L + 3); half = np.maximum(lw / 2 * (1 - (t / L).clip(0, 1) ** 1.7), 0); cx = mid + slope * t * (1 - .35 * t / L); edge = max(2.0, .0011 * W)
            for j in range(L + 3):
                y = row + j; h = half[j]
                if y >= H + n or h < .5: break
                xx = np.arange(max(int(cx[j] - h), 0), min(int(cx[j] + h) + 1, W)); u = (xx - (cx[j] - h)) / max(2 * h, 1e-3); c = src[(u * (lw - 1)).clip(0, lw - 1).astype(int), :3]; d = np.minimum(xx - (cx[j] - h), (cx[j] + h) - xx); g = np.clip((edge + 1 - d) / 1.5, 0, 1)[:, None] if j > 6 else 0; c = c * (1 - g) + ink * g; keep = out[y, xx, 3] < 128; out[y, xx[keep], :3] = c[keep].astype(np.uint8) if np.ndim(c) else c; out[y, xx[keep], 3] = 255
    al_ = out[H - 3:, :, 3].astype(np.float32); out[H - 3:, :, 3] = np.maximum(nd.gaussian_filter(al_, .7), 0).astype(np.uint8); z = out[..., 3] == 0; out[z] = 0; return out
