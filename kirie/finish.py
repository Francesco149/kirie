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
    if k not in ("body", "hair_back") or not (cast.cels / "head.png").exists(): return rgba(f)
    if k == "hair_back" and not cast.parts[k].get("code"): return rgba(f)
    need = [f, cast.cels / "head.png"] + ([cast.cels / f"{q}.png" for q in cast.order if (cast.cels / f"{q}.png").exists() and not cast.parts[q].get("tile")] if k == "hair_back" else []) + [x for x in [cast.cels / ".behind.png"] if k == "hair_back" and x.exists()]; key = hashlib.sha256("".join(f"{p.name}{p.stat().st_mtime_ns}" for p in need).encode() + open(__file__, "rb").read()).hexdigest()[:16]; d = cast.cels / ".final"; o = d / f"{k}-{key}.png"
    if not o.exists():
        d.mkdir(exist_ok=True); [x.unlink(missing_ok=True) for x in d.glob(f"{k}-*.png")]; H = Skull(cast); a = rgba(f); a = _neck_on(a, (0, 0, 1.0), H) if k == "body" else _inside(cast, a, (0, 0, 1.0), H); t = o.with_suffix(f".{id(a)}.part"); Image.fromarray(a, "RGBA").save(t, "PNG"); t.rename(o)
    return rgba(o)


def _inside(cast, a, box, H):
    """The inner back hair, made safe: its shade is the one the master shows where that hair is in view (else the front hair's own shadow), and what sticks out of its outline (a loose curl, a tip) is gone above the eyes: the front hair has those."""
    M = np.asarray(Image.open(cast.master).convert("RGB")); q = 4; W, h = M.shape[1] // q, M.shape[0] // q; S = lambda i: cv2.resize(i, (W, h), interpolation=cv2.INTER_AREA); m = S(M).astype(float); bg = np.median(m[:20].reshape(-1, 3), 0); me = S(rgba(cast.cels / "hair_back.png")); up = np.zeros((h, W), bool); lum = lambda i: i @ [.3, .59, .11]
    for k in cast.order[cast.order.index("hair_back") + 1:]:
        if not cast.parts[k].get("tile"): up |= S(rgba(cast.cels / f"{k}.png")[..., 3]) > 20
    ink = lum(me[..., :3].astype(float)) < .55 * np.median(lum(me[me[..., 3] > 250][:, :3].astype(float))); z = nd.binary_erosion(me[..., 3] > 250, iterations=2) & ~nd.binary_dilation(up, iterations=3) & ~ink & (np.abs(m - bg).max(-1) > 16)
    if z.sum() > 1e-4 * z.size: want = np.median(m[z], 0)
    else: f = S(rgba(cast.cels / "hair_front.png")); p = f[f[..., 3] > 250][:, :3].astype(float); l = lum(p); t = np.median(l); p = p[(l > .5 * t)]; l = l[l > .5 * t]; want = np.median(p[l < np.percentile(l, 22)], 0) * .94
    body = a[(a[..., 3] > 250)][:, :3].astype(float); l = lum(body); have = np.median(body[l > .6 * np.median(l)], 0); c = a[..., :3].astype(float); g = want / np.maximum(have, 8); l = lum(c)[..., None] / max(lum(have), 1); a = a.copy(); a[..., :3] = np.where(l < .55, c, np.minimum(c * g, 255)).astype(np.uint8)      # ink stays ink
    r = int(.10 * H.R / box[2]); al = (a[..., 3] > 128).astype(np.uint8); o = cv2.morphologyEx(al, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))); y = np.arange(a.shape[0]) * box[2] + box[1]; a[(y < H.eye)[:, None] & (nd.binary_dilation(o > 0, iterations=2) == 0)] = 0
    # where the master shows empty background nothing may show: the mass ends there, with an ink line of its own
    e = np.abs(m - bg).max(-1) < 10; lab, _ = nd.label(e); t = np.unique(np.r_[lab[0], lab[:, 0], lab[:, -1]]); e = np.isin(lab, t[t > 0]) | nd.binary_opening((np.abs(m - bg).max(-1) < 9) & ~up, iterations=1); up_ = lambda z: cv2.resize(nd.gaussian_filter(z.astype(np.float32), .8), (a.shape[1], a.shape[0]), interpolation=cv2.INTER_CUBIC); free = up_(~nd.binary_dilation(e, iterations=1)); z = np.clip((free - .5) * 6 + .5, 0, 1); cutoff = (a[..., 3] > 128) & (free < .5)
    if cutoff.sum() > 50:
        a[..., 3] = (a[..., 3] * z).astype(np.uint8); lw = max(2.0, .014 * H.R); al = a[..., 3] > 128; d = nd.distance_transform_edt(al); near = nd.binary_dilation(cv2.resize((e).astype(np.uint8), (a.shape[1], a.shape[0]), interpolation=cv2.INTER_NEAREST) > 0, iterations=int(2 * lw)); k = (np.clip(lw + .5 - d, 0, 1) * near)[..., None]; inkc = np.percentile(body, 1.5, 0); a[..., :3] = (a[..., :3] * (1 - k) + inkc * k).astype(np.uint8); a[a[..., 3] == 0] = 0
    f = cast.cels / ".behind.png"
    if f.exists(): p = rgba(f).astype(np.float32); al = p[..., 3:] / 255; b = a.astype(np.float32); o = al + b[..., 3:] / 255 * (1 - al); a = np.dstack([np.where(o > 0, (p[..., :3] * al + b[..., :3] * b[..., 3:] / 255 * (1 - al)) / np.maximum(o, 1e-4), 0), o * 255]).clip(0, 255).astype(np.uint8)
    # one closed mass: what is left open inside it, under the neck and the jaw, is filled with its own shade
    r = int(.14 * H.R / 4); al = cv2.resize(a[..., 3], (W, h)) > 128; f = cv2.morphologyEx(np.pad(al, r).astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))[r:-r, r:-r] > 0; f = (f | nd.binary_fill_holes(f | e) & nd.binary_dilation(f, iterations=r)) & ~al & ~nd.binary_dilation(e, iterations=3)
    if f.any(): g = up_(nd.binary_dilation(f, iterations=2)); z = (g > .5) & (a[..., 3] < 250); q_ = a[..., 3:][z] / 255.; a[z] = np.c_[a[..., :3][z] * q_ + want * (1 - q_), np.full(int(z.sum()), 255)].clip(0, 255).astype(np.uint8)
    return a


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
    return a
