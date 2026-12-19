"""What code does to a painted cel before anyone uses it. Gates and rig both read cels through `cel()`, so they see the same thing.

body: the neck is geometry, carried straight up behind the head. hair_back: the shade the master shows, no loose ends above the eyes."""
import hashlib, json
import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from .cels import rgba


class Skull:
    """the three numbers of the head this needs, from the bald head alone"""
    def __init__(self, cast):
        from .face import head_shape
        f = cast.cels / "head.png"; s = cast.cels / ".skull.json"; t = str(f.stat().st_mtime_ns); j = json.loads(s.read_text()) if s.exists() else {}
        if j.get("t") != t: h = head_shape(rgba(f)); j = dict(t=t, cx=h["cx"], crown=h["crown"], chin=h["chin"], R=h["R"]); s.write_text(json.dumps(j))
        self.cx, self.crown, self.chin, self.R = j["cx"], j["crown"], j["chin"], j["R"]; self.eye = self.chin - .48 * (self.chin - self.crown)


def cel(cast, k):
    """a cel as it is used (full size, master coordinates or its tile's)"""
    f = cast.cels / f"{k}.png"
    if not (cast.cels / "head.png").exists(): return rgba(f)
    if k not in ("body", "hair_back"):
        i = cast.order.index(k) if k in cast.order else -1; over = [q for q in cast.order[i + 1:] if q.endswith("_over")] if i >= 0 and cast.parts.get(k, {}).get("part") and k not in ("head", "hair_front") and not cast.parts[k].get("tile") else []
        return _root(cast, k, rgba(f), over) if over else rgba(f)
    if k == "hair_back" and not cast.parts[k].get("code"): return rgba(f)
    need = [f, cast.cels / "head.png"] + ([cast.cels / f"{q}.png" for q in cast.order if (cast.cels / f"{q}.png").exists() and not cast.parts[q].get("tile")] if k == "hair_back" else []) + [x for x in [cast.cels / ".behind.png"] if k == "hair_back" and x.exists()]; key = hashlib.sha256("".join(f"{p.name}{p.stat().st_mtime_ns}" for p in need).encode() + open(__file__, "rb").read()).hexdigest()[:16]; d = cast.cels / ".final"; o = d / f"{k}-{key}.png"
    if not o.exists():
        d.mkdir(exist_ok=True); [x.unlink(missing_ok=True) for x in d.glob(f"{k}-*.png")]; H = Skull(cast); a = rgba(f); a = _neck_on(a, (0, 0, 1.0), H) if k == "body" else _inside(cast, a, (0, 0, 1.0), H); t = o.with_suffix(f".{id(a)}.part"); Image.fromarray(a, "RGBA").save(t, "PNG"); t.rename(o)
    return rgba(o)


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
    m = S(M).astype(float); bg = np.median(m[:20].reshape(-1, 3), 0); me, hf = S(a), S(rgba(cast.cels / "hair_front.png")); hd = S(rgba(cast.cels / "head.png"))[..., 3] > 128; up = np.zeros((h, W), bool)
    for k in cast.order[cast.order.index("hair_back") + 1:]:
        if not cast.parts[k].get("tile"): up |= S(rgba(cast.cels / f"{k}.png")[..., 3]) > 20
    f = cast.cels / ".behind.png"; P = rgba(f) if f.exists() else None; p4 = S(P) if P is not None else None
    # shade: the master's, where it shows
    paint = p4 if P is not None else me; ink = lum(paint[..., :3].astype(float)) < .55 * np.median(lum(paint[paint[..., 3] > 250][:, :3].astype(float))); see = (paint[..., 3] > 250) & ~ink & (np.abs(m - bg).max(-1) > 16)
    if P is None: see = nd.binary_erosion(see, iterations=2) & ~nd.binary_dilation(up, iterations=3)
    c = hf[hf[..., 3] > 250][:, :3].astype(float); l = lum(c); t = np.median(l); c = c[l > .5 * t]; l = l[l > .5 * t]; dark = np.median(c[l < np.percentile(l, 22)], 0) * .94
    if P is None and see.any(): see &= np.abs(m - dark).max(-1) < 75                        # what shows there may be a hat or a wall
    if see.sum() > 1e-4 * see.size: want = np.median(m[see] if P is None else p4[see][:, :3].astype(float), 0)
    else: want = dark
    # shape: the painter's own drawing, left alone. Only what is plainly wrong is touched: a big piece over empty background, loose ends above the eyes, a hollow in the middle
    e = np.abs(m - bg).max(-1) < 10; lab, _ = nd.label(e); t = np.unique(np.r_[lab[0], lab[:, 0], lab[:, -1]]); outer = np.isin(lab, t[t > 0]); o = nd.binary_opening((np.abs(m - bg).max(-1) < 9) & ~up & ~outer, iterations=1); lab, k = nd.label(o); sz = nd.sum(o, lab, range(1, k + 1)) if k else []
    e = outer | np.isin(lab, 1 + np.flatnonzero(np.asarray(sz) > .06 * R * R))            # the background: what hangs together with the picture's edge, and wide gaps (between a lock and the neck). Small loops in the hair are backed by it
    n = int(.5 * R); sil = cv2.morphologyEx(np.pad((hf[..., 3] > 128) | hd, n).astype(np.uint8), cv2.MORPH_CLOSE, disc(int(.35 * R)))[n:-n, n:-n] > 0; sil = cv2.morphologyEx(nd.binary_fill_holes(sil).astype(np.uint8), cv2.MORPH_OPEN, disc(int(.12 * R))) > 0; inner = cv2.erode(sil.astype(np.uint8), disc(max(2, int(.03 * R)))) > 0; chin = H.chin / q
    z = me[..., 3] > 128; top = yy < H.eye / q; z &= ~top | (cv2.dilate(sil.astype(np.uint8), disc(2)) > 0); z = nd.binary_fill_holes(z | (cv2.erode(hd.astype(np.uint8), disc(max(2, int(.10 * R)))) > 0) & inner & (yy < chin - .35 * R)); core = hd | (S(rgba(cast.cels / "body.png")[..., 3]) > 128); big = P is not None and (p4[..., 3] > 128).sum() > .08 * z.sum()
    if big: v = z | (p4[..., 3] > 128); z |= (cv2.morphologyEx(np.pad(v, n).astype(np.uint8), cv2.MORPH_CLOSE, disc(int(.45 * R)))[n:-n, n:-n] > 0) & (yy > chin - .5 * R) & (yy < np.flatnonzero((p4[..., 3] > 128).any(1))[-1] - .04 * R) & core      # only straight behind the neck and the jaw: anywhere else the mass ends where it was drawn to end
    over = z & ~up & (e | ((np.abs(m - want).max(-1) > 70) & (lum(m) > .5 * lum(want)))); lab, k = nd.label(over); sz = nd.sum(over, lab, range(1, k + 1)) if k else []; bite = np.isin(lab, 1 + np.flatnonzero(np.asarray(sz) > 2.5e-4 * z.size)); z &= ~nd.binary_dilation(bite, iterations=1); e = bite
    soft = nd.gaussian_filter(z.astype(np.float32), 1.4); H0, W0 = a.shape[:2]; al = np.clip((cv2.resize(soft, (W0, H0), interpolation=cv2.INTER_CUBIC) - .5) * 5 + .5, 0, 1); same = cv2.resize((nd.binary_dilation(z ^ (me[..., 3] > 128), iterations=3)).astype(np.uint8), (W0, H0), interpolation=cv2.INTER_NEAREST) == 0; al = np.where(same, a[..., 3] / 255., al)      # where nothing was changed the edge is the painter's own
    # paint: flat, or the painted cel brought to that shade, its ink left alone
    col = np.broadcast_to(want, (H0, W0, 3)).astype(np.float32).copy(); body = a[a[..., 3] > 250][:, :3].astype(float); inkc = np.percentile(body, 1.5, 0)
    l = lum(body); have = np.median(body[l > .6 * np.median(l)], 0); c = a[..., :3].astype(np.float32); rel = (lum(c) / max(lum(have), 1))[..., None]; c = np.where(rel < .55, c, np.minimum(c * (want / np.maximum(have, 8)), 255)); k = a[..., 3:] / 255.; col = c * k + col * (1 - k)
    lw = max(2.0, .014 * H.R); solid = al > .5; d = nd.distance_transform_edt(solid); near = cv2.dilate(cv2.resize(e.astype(np.uint8), (W0, H0), interpolation=cv2.INTER_NEAREST), disc(int(2 * lw) + q)) > 0; k = (np.clip(lw + .5 - d, 0, 1) * near)[..., None]; col = col * (1 - k) + inkc * k; out = np.dstack([col, al * 255])
    if P is not None and big: p = P.astype(np.float32); t = p[..., 3:] / 255; o = t + al[..., None] * (1 - t); out = np.dstack([(p[..., :3] * t + col * al[..., None] * (1 - t)) / np.maximum(o, 1e-4), o * 255])
    out = out.clip(0, 255).astype(np.uint8); out[out[..., 3] == 0] = 0; return out


def _neck_on(a, box, H):
    """The neck is geometry, not art: the first clean row under the chin (ink, skin, ink) is carried straight up behind the head. Whatever the painter left there (a chin line, a hollow, half a jaw) is gone."""
    q = box[2]; cx, chin, R = int((H.cx - box[0]) / q), int((H.chin - box[1]) / q), H.R / q; g = a[..., :3].astype(float).mean(-1); al = a[..., 3] > 200
    for r in range(chin + 2, min(int(chin + .45 * R), a.shape[0] - 8)):
        if not al[r, cx]: continue
        row = al[r]; l = cx - int(np.argmin(row[cx::-1])) + 1; e = cx + int(np.argmin(row[cx:])) - 1; w = e - l
        if not .35 * R < w < 1.7 * R: continue
        i = max(3, int(.03 * R)); skin = np.median(g[r, l + 3 * i:e - 3 * i]); mid = g[r, l + 3 * i:e - 3 * i]
        if mid.min() < .78 * skin: continue                                              # a chin line or a collar crosses this row
        a = a.copy(); t = max(int(chin - .85 * R), 0); li = l + int(np.argmax(g[r, l:cx] > .72 * skin)); ri = e - int(np.argmax(g[r, e:cx:-1] > .72 * skin)); lw = int(np.clip(min(li - l, e - ri), 2, .035 * R)); ink = np.median(a[r, l:li + 1, :3].astype(float), 0) if li > l else np.array([30., 20, 20])
        c = nd.gaussian_filter1d(a[r - 2:r + 6, li:ri + 1, :3].astype(float).mean(0), .05 * R, axis=0, mode="nearest"); z = np.zeros(a.shape[:2], bool); z[:r, max(l - int(.5 * R), 0):e + int(.5 * R)] = True; a[z & (a[..., 3] > 0)] = 0
        a[t:r, li - lw:ri + lw + 1] = np.r_[ink, 255].astype(np.uint8); a[t:r, li:ri + 1, :3] = c.astype(np.uint8); n = int(.05 * R)
        for j in range(n):                                                                # the two meet without a seam
            f = (j + .5) / n; row = a[r + j, li:ri + 1]; a[r + j, li:ri + 1, :3] = (c * (1 - f) + row[:, :3] * f).astype(np.uint8) if (np.abs(row[:, :3] - c).max(-1) < 40).mean() > .9 else row[:, :3]
        return a
    # no clean row: a high collar stands right under the chin. Whatever of a face the painter left on the body goes, and a plain neck stands in the collar
    w = int(.36 * R); z = np.zeros(a.shape[:2], bool); z[:chin + 2, max(cx - int(1.15 * R), 0):cx + int(1.15 * R)] = True; was = a; a = a.copy(); lab, n = nd.label(al & (np.arange(a.shape[0])[:, None] < chin + int(.02 * R))); low = al.copy(); low[:chin + int(.02 * R)] = False
    plate = z & (a[..., 3] > 0); shoulder = np.zeros_like(plate); wide = np.flatnonzero((al & ~z)[:chin].any(1)); a[plate] = 0; col = np.flatnonzero(a[:, cx, 3] > 200); top = int(col[0]) if len(col) else chin + 4; skin = was[(was[..., 3] > 250) & z][:, :3]
    if len(skin) < 50: return was
    s_ = np.median(skin, 0) * [.90, .80, .79]; ink = np.percentile(skin, 1, 0); lw = max(2, int(.013 * R)); t = max(int(chin - .85 * R), 0); new = np.zeros_like(a); new[t:top + int(.10 * R), cx - w:cx + w] = np.r_[s_, 255].astype(np.uint8); new[t:top + int(.10 * R), cx - w - lw:cx - w] = new[t:top + int(.10 * R), cx + w:cx + w + lw] = np.r_[ink, 255].astype(np.uint8); k = a[..., 3:] / 255.; a = np.dstack([a[..., :3] * k + new[..., :3] * (1 - k), np.maximum(a[..., 3], new[..., 3])]).astype(np.uint8); return a
