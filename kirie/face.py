"""Landmarks, measured on the cels themselves: they are separate drawings, so where the eye opening, the lid line, the iris or
the jaw is needs no detector, only arithmetic. Everything in master pixels, y down. Sides: L and R are the picture's left
and right here; the rig gives them the character's side names (Cubism: ParamEyeLOpen is the character's left, the picture's right)."""
import json
import numpy as np
import cv2
from PIL import Image
from scipy import ndimage as nd
from .cels import rgba


def load(cast, k):
    """(cel, box): the cel and where its pixel (0,0) and one pixel of it lie on the master: (x0, y0, size of one pixel)"""
    from .finish import cel
    a = cel(cast, k)
    if cast.parts[k].get("tile"):
        b = json.loads((cast.run / "face_box.json").read_text()); return a, (b[0], b[1], (b[2] - b[0]) / a.shape[1])
    return a, (0, 0, 1.0)


def blobs(mask, least):
    lab, n = nd.label(mask, np.ones((3, 3)))
    return [(int(s), lab == i + 1) for i, s in enumerate(nd.sum(mask, lab, range(1, n + 1))) if s >= least]


def sides(a, box, cx):
    """a pair of features -> {"L": mask, "R": mask} by the side of the face each piece lies on"""
    al = a[..., 3] > 100; xs = np.arange(a.shape[1]) * box[2] + box[0]; out = {}
    lab, n = nd.label(al, np.ones((3, 3)))
    if not n: return {"L": al & False, "R": al & False}
    cm = np.array(nd.center_of_mass(al, lab, range(1, n + 1)))[:, 1] * box[2] + box[0]
    for s, q in (("L", cm < cx), ("R", cm >= cx)): out[s] = np.isin(lab, 1 + np.flatnonzero(q))
    return out


def edge(mask, box, top=True):
    """the top (or bottom) edge of a shape as (x, y) on the master, one point a column, smoothed"""
    xs = np.flatnonzero(mask.any(0)); m = mask[:, xs]
    y = m.argmax(0) if top else mask.shape[0] - 1 - m[::-1].argmax(0)
    y = nd.gaussian_filter1d(nd.median_filter(y.astype(float), 9, mode="nearest"), 3, mode="nearest")
    return np.stack([xs * box[2] + box[0], y * box[2] + box[1]], 1)


def head_shape(a):
    al = a[..., 3] > 128; s, m = max(blobs(al, 500), key=lambda q: q[0]); m = nd.binary_opening(m, np.ones((9, 9)))
    ys = np.flatnonzero(m.any(1)); crown, chin = int(ys[0]), int(ys[-1]); H = chin - crown
    l = np.array([np.flatnonzero(r)[0] if r.any() else 0 for r in m[crown:chin + 1]], float); r = np.array([np.flatnonzero(q)[-1] if q.any() else 0 for q in m[crown:chin + 1]], float)
    up = slice(int(.22 * H), int(.5 * H)); R = float((r - l)[up].max() / 2); tip = np.flatnonzero(m[chin - max(2, H // 200)]); cx = float(np.median(np.r_[(l + r)[up] / 2, tip.mean()]))
    # the jaw: half width from the chin upwards, until the ear (or the cheek) is reached; above it the width eases to R
    c = int(round(cx)); q = m[crown:chin + 1]; run = lambda b: np.where(b.all(1), b.shape[1], np.argmin(b, 1)).astype(float)      # from the middle outwards to the first gap: a hoop beside the jaw is not the jaw
    hw = np.minimum(run(q[:, c::-1]), run(q[:, c:])); y = np.arange(len(hw)); w = np.full(len(hw), R); j = len(hw) - 1; stop = int(.5 * H)
    g = nd.gaussian_filter1d(hw, H / 250)
    calm = False
    while j > stop:                                                                       # going up, a jaw only gets steeper; where the width suddenly runs out again an ear (or a lock) begins
        d = g[j - 1] - g[j]; calm |= d < .7 and j < .9 * H
        if calm and d > 1.3: break
        w[j] = min(g[j], R); j -= 1
    ear = j < len(hw) - 2 and j > stop
    top = min(int(.45 * H), j); w[top:j + 1] = np.interp(np.arange(top, j + 1), [top, j + 1], [R, w[min(j + 1, len(w) - 1)]])
    return dict(cx=cx, crown=crown, chin=chin, R=R, jaw_from=crown + j, ears=bool(ear), width=nd.gaussian_filter1d(w, H / 120).round(1).tolist())


def mouth_line(cast, f):
    """the closed mouth: what the master has below the nose that the bare head has not, where no hair hangs"""
    b = json.loads((cast.run / "face_box.json").read_text()); n = 2048; k = (b[2] - b[0]) / n
    t = np.asarray(Image.open(cast.run / "tile_face.png").convert("RGB")).astype(int)
    crop = lambda p: np.asarray(Image.open(cast.cels / f"{p}.png").convert("RGBA").crop(b).resize((n, n), Image.LANCZOS))
    hd = crop("head"); D = np.abs(t - hd[..., :3]).max(-1) * (hd[..., 3] > 250)
    for p in ("hair_front", *[q for q in cast.order if cast.order.index(q) > cast.order.index("hair_front") and not cast.parts[q].get("derived")]):
        if not cast.parts[p].get("tile"): D[nd.binary_dilation(crop(p)[..., 3] > 20, iterations=8)] = 0
    for p in [q for q in cast.order if cast.parts[q].get("tile") and q not in ("eye_white", "iris") and not cast.parts[q].get("derived")]:         # glasses, lower lashes: not a mouth either
        D[nd.binary_dilation(cv2.resize(rgba(cast.cels / f"{p}.png")[..., 3], (n, n)) > 20, iterations=10)] = 0
    eyes = max(e["bot"][1] for e in f["eyes"].values()); y0, y1 = int((eyes + .18 * (f["head"]["chin"] - eyes) - b[1]) / k), int((f["head"]["chin"] - .1 * (f["head"]["chin"] - eyes) - b[1]) / k)
    cx = (f["head"]["cx"] - b[0]) / k; hw = .55 * f["head"]["R"] / k; D[:y0] = 0; D[y1:] = 0; D[:, :int(cx - hw)] = 0; D[:, int(cx + hw):] = 0
    lum = t.mean(-1); skin = np.median(t[(hd[..., 3] > 250) & (D < 12) & (np.arange(n)[:, None] > y0) & (np.arange(n)[:, None] < y1)].reshape(-1, 3), 0)
    R_ = f["head"]["R"] / k; D = D * nd.binary_erosion(hd[..., 3] > 250, iterations=int(.055 * R_))      # the jaw's own line is not a mouth
    def lines(d, l):                                                                       # strokes that lie across the middle of the face, wider than high
        c = []
        for s_, m_ in blobs(nd.binary_closing((D > d) & (lum < skin.mean() - l), np.ones((3, 9))), 30):
            x_ = np.flatnonzero(m_.any(0)); y_ = np.flatnonzero(m_.any(1)); w_ = np.ptp(x_) + 1
            if w_ > .10 * R_ and w_ > 1.3 * np.ptp(y_) and abs(x_.mean() - cx) < .30 * R_: c.append((s_, m_, w_))
        return c
    c = lines(45, 35) or lines(22, 8)                                                      # dark ink first; a mouth drawn in pink or brown next
    if not c: return None
    s, m, wd = max(c, key=lambda q: q[2])
    for s2, m2, w2 in c:                                                                  # a line drawn in two strokes
        if m2 is not m and abs(nd.center_of_mass(m2)[0] - nd.center_of_mass(m)[0]) < .25 * max(wd, .3 * R_) and w2 > .12 * wd: m = m | m2
    xs = np.flatnonzero(m.any(0)); painted = np.percentile(m.sum(0)[xs], 75) > .13 * wd
    if painted:                                                                           # painted lips: the mouth is as wide as they are, the line is somewhere in them
        al = nd.binary_fill_holes(nd.binary_closing((D > 22) & nd.binary_dilation(m, iterations=int(.10 * wd)), iterations=3)); lb, nn = nd.label(al); al = lb == 1 + np.argmax(nd.sum(al, lb, range(1, nn + 1))); xs = np.flatnonzero(al.any(0))
    else: al = nd.binary_dilation(m, iterations=max(3, int(.02 * wd)))
    x0, x1 = int(xs[0]), int(xs[-1]); wd = x1 - x0; r0, r1 = int(np.flatnonzero(al.any(1))[0]) - 4, int(np.flatnonzero(al.any(1))[-1]) + 5; C = nd.gaussian_filter(lum, .8)[r0:r1, x0:x1 + 1].copy(); C[~al[r0:r1, x0:x1 + 1]] = 255
    cost = np.zeros_like(C); back = np.zeros(C.shape, int); cost[:, 0] = C[:, 0]                # the darkest path from corner to corner that does not jump: it runs through the gap artists leave in the middle
    for j in range(1, C.shape[1]):
        p3 = np.stack([np.r_[np.inf, cost[:-1, j - 1]] + 6, cost[:, j - 1], np.r_[cost[1:, j - 1], np.inf] + 6]); back[:, j] = p3.argmin(0) - 1; cost[:, j] = C[:, j] + p3.min(0)
    i = int(cost[:, -1].argmin()); path = [i]
    for j in range(C.shape[1] - 1, 0, -1): i = i + back[i, j]; path.append(i)
    yy = nd.gaussian_filter1d(np.array(path[::-1], float) + r0, .03 * wd, mode="nearest"); xs = np.arange(x0, x1 + 1); dark = lum[yy.round().astype(int), xs]; inkl = float(np.percentile(dark, 12)); near = np.abs(np.arange(n)[:, None] - np.interp(np.arange(n), xs, yy)[None]) < .07 * wd; near[:, :x0 - 3] = False; near[:, x1 + 4:] = False
    th = (inkl + min(float(skin.mean()), float(np.median(lum[al])))) / 2; line = near & (lum < th); col = np.median(t[line & (lum <= np.percentile(lum[line], 35))], 0); thick = line.sum(0)[xs]; thick = float(np.percentile(thick[thick > 0], 70)) if (thick > 0).any() else 3.0
    # the artist's own line and lips, straightened along the path: u from corner to corner, v away from the line. The rig bends them back
    U, Vn = 384, 96; u = np.linspace(-1.06, 1.06, U); px = (x0 + x1) / 2 + u * wd / 2; py = np.interp(px, xs, yy); up, dn, half = .30 * wd, .62 * wd, max(2.6 * thick, .05 * wd); grab = lambda I, v: cv2.remap(I.astype(np.float32), np.broadcast_to(px[None], (len(v), U)).astype(np.float32), (py[None] + v[:, None]).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    T, Dm = t.astype(np.float32), nd.gaussian_filter(D.astype(np.float32), .8); fade = lambda k: np.clip((1 - k) / .12, 0, 1); end = np.clip((1.06 - np.abs(u)) / .05, 0, 1); out = {}
    v = np.linspace(-half, half, 48); c = grab(T, v); l = c.mean(-1); a_ = np.clip((th + 14 - l) / max(th + 14 - inkl - 8, 1), 0, 1) * fade(np.abs(v) / half)[:, None]; out["line"] = np.dstack([np.broadcast_to(col, c.shape) * .5 + np.minimum(c, col + 25) * .5, a_ * 255])
    noline = T.copy(); hole = nd.binary_dilation(line, iterations=3); idx = nd.distance_transform_edt(hole, return_distances=False, return_indices=True); noline = noline[idx[0], idx[1]]; Dn = Dm[idx[0], idx[1]]      # under the line the lip goes on
    for nm, v in (("up", np.linspace(-up, 0, 64)), ("low", np.linspace(0, dn, Vn))): c = grab(noline, v); a_ = np.clip((grab(Dn, v) - 7) / 16, 0, 1) * fade(np.abs(v) / (up if nm == "up" else dn))[:, None] * end[None]; out[nm] = np.dstack([c, a_ * 255])
    for nm, z in out.items(): Image.fromarray(z.clip(0, 255).astype(np.uint8), "RGBA").save(cast.run / f"mouth_{nm}.png")
    g = np.linspace(-1, 1, 49); return dict(line=[[round(float((x0 + x1) / 2 + q * wd / 2) * k + b[0], 2), round(float(np.interp((x0 + x1) / 2 + q * wd / 2, xs, yy)) * k + b[1], 2)] for q in g], width=round(thick * k, 2), color=[int(v) for v in col], skin=[int(v) for v in skin], strips=dict(up=round(up * k, 2), low=round(dn * k, 2), line=round(half * k, 2), u=1.06), tint=round(float((out["low"][..., 3] > 60).mean() + (out["up"][..., 3] > 60).mean()), 3))


def tint(cast, f):
    """The soft colour an artist lays on the skin and no cel carries: lid shading, the shade beside the nose, a blush. It is what the master still has over the stacked cels in the open middle of the face, where nothing but skin lies. -> tint.png, in the tile"""
    b = json.loads((cast.run / "face_box.json").read_text()); n = 1024; k = (b[2] - b[0]) / n; R = f["head"]["R"] / k; out = cast.run / "tint.png"; out.unlink(missing_ok=True); t = np.asarray(Image.open(cast.run / "tile_face.png").convert("RGB").resize((n, n), Image.LANCZOS)).astype(np.float32); crop = lambda p: np.asarray(Image.open(cast.cels / f"{p}.png").convert("RGBA").crop(b).resize((n, n), Image.LANCZOS)); til = lambda p: np.asarray(Image.open(cast.cels / f"{p}.png").convert("RGBA").resize((n, n), Image.LANCZOS))
    hd = crop("head"); c = hd[..., :3].astype(np.float32); ok = nd.binary_erosion(hd[..., 3] > 250, iterations=int(.03 * R)); skin = np.median(hd[ok][:, :3], 0)
    for p in cast.order:
        if cast.parts[p].get("new") or cast.parts[p].get("derived") or not (cast.cels / f"{p}.png").exists(): continue
        if cast.parts[p].get("tile"): a = til(p)[..., 3] > 12; ok &= ~nd.binary_dilation(a, iterations=max(2, int(.008 * R)))
        elif p not in ("head", "body", "hair_back"): ok &= ~nd.binary_dilation(crop(p)[..., 3] > 12, iterations=int(.05 * R))
    if f.get("mouth"): L = (np.array(f["mouth"]["line"]) - [b[0], b[1]]) / k; y, x = np.mgrid[:n, :n]; ok &= ~((x > L[:, 0].min() - .1 * R) & (x < L[:, 0].max() + .1 * R) & (y > L[:, 1].min() - .2 * R) & (y < L[:, 1].max() + .25 * R))
    d = cv2.GaussianBlur(t - c, (0, 0), 1.0); D = np.abs(d).max(-1); z = ok & (D > 8) & (D < 90) & (d.mean(-1) < 6); lab, m = nd.label(nd.binary_opening(z, iterations=1)); sz = nd.sum(z, lab, range(1, m + 1)) if m else []; z = np.isin(lab, 1 + np.flatnonzero(np.asarray(sz) > .0012 * R * R))
    if z.sum() < .002 * R * R: return
    al = np.clip((D - 5) / 12, 0, 1) * nd.gaussian_filter(nd.binary_dilation(z, iterations=2).astype(np.float32), 1.6) * nd.gaussian_filter(ok.astype(np.float32), 1.2); Image.fromarray(np.dstack([t, al * 255]).clip(0, 255).astype(np.uint8), "RGBA").save(out); f["tint"] = round(float(z.sum() / (R * R)), 4)


def measure(cast):
    """all landmarks -> face.json, and beside it the mouth's strips and the skin's tint"""
    from . import kept
    old, keep = kept.look(cast.run / ".measured.json", kept.cels(cast), cast.order, lambda: [cast.run / f"{n}" for n in ("face.json", "mouth_line.png", "mouth_up.png", "mouth_low.png", "tint.png")])
    if old: return json.loads((cast.run / "face.json").read_text())
    f = _measure(cast); keep(True); return f


def _measure(cast):
    hd, _ = load(cast, "head"); f = dict(size=[hd.shape[1], hd.shape[0]], head=head_shape(hd), eyes={}); cx = f["head"]["cx"]; P = {k: load(cast, k) for k in ("eye_white", "iris", "lash_up", "lash_low", "crease", "brow") if k in cast.parts}
    S = {k: sides(a, b, cx) for k, (a, b) in P.items()}
    for s in "LR":
        b = P["eye_white"][1]; w = max(blobs(S["eye_white"][s], 50), key=lambda q: q[0], default=(0, None))[1]
        if w is None: raise SystemExit(f"face: no eye white on the picture's {'left' if s == 'L' else 'right'}")
        T, B = edge(w, b), edge(w, b, False); ym, xm = np.nonzero(S["iris"][s]); ib = P["iris"][1]
        e = dict(top=T[:, 1].min(), bot=[float(B[:, 0].mean()), float(B[:, 1].max())], x=[float(T[0, 0]), float(T[-1, 0])], upper=T[:: max(1, len(T) // 60)].round(2).tolist(), lower=B[:: max(1, len(B) // 60)].round(2).tolist())
        if len(xm): e["iris"] = dict(c=[round(float((xm.min() + xm.max()) / 2 * ib[2] + ib[0]), 2), round(float((ym.min() + ym.max()) / 2 * ib[2] + ib[1]), 2)], r=[round(float(np.ptp(xm) / 2 * ib[2]), 2), round(float(np.ptp(ym) / 2 * ib[2]), 2)])
        e["top"] = float(e["top"]); f["eyes"][s] = e
    f["mouth"] = mouth_line(cast, f)
    eb = max(e["bot"][1] for e in f["eyes"].values()); my = np.mean([p[1] for p in f["mouth"]["line"]]) if f["mouth"] else f["head"]["chin"] - .25 * (f["head"]["chin"] - eb); R = f["head"]["R"]
    g = hd[..., :3].astype(int).mean(-1); z = np.abs(g - cv2.medianBlur(np.ascontiguousarray(g[::4, ::4]).round().astype(np.uint8), 41).astype(float).repeat(4, 0).repeat(4, 1)[:g.shape[0], :g.shape[1]]) if g.shape[0] % 4 == 0 and g.shape[1] % 4 == 0 else np.abs(g - np.median(g))
    yy, xx = np.mgrid[:g.shape[0], :g.shape[1]]; z = (z > 14) & (np.abs(xx - cx) < .22 * R) & (yy > f["eyes"]["L"]["top"]) & (yy < my - .06 * R); q = [b for b in blobs(z, 12) if nd.center_of_mass(b[1])[0] > eb - .1 * (my - eb)]      # below the eyes: a crease between the brows is no nose
    f["nose"] = [round(float(v), 1) for v in (lambda c: (c[1], c[0]))(nd.center_of_mass(max(q, key=lambda t: t[0])[1]))] if q else [cx, (eb + 2 * my) / 3]
    tint(cast, f); (cast.run / "face.json").write_text(json.dumps(f)); return f


def picture(cast, f, out):
    """the landmarks on the master, to look at"""
    im = cv2.cvtColor(np.asarray(Image.open(cast.master).convert("RGB")), cv2.COLOR_RGB2BGR); h = f["head"]; I = lambda p: [tuple(int(v) for v in q) for q in p]
    poly = lambda p, c: cv2.polylines(im, [np.array(I(p), np.int32)], False, c, 4)
    ys = np.arange(h["crown"], h["chin"] + 1, 8); w = np.array(h["width"])[ys - h["crown"]]
    poly(np.c_[h["cx"] - w, ys], (255, 120, 0)); poly(np.c_[h["cx"] + w, ys], (255, 120, 0)); poly([(h["cx"], h["crown"]), (h["cx"], h["chin"])], (200, 200, 0))
    for e in f["eyes"].values():
        poly(e["upper"], (0, 0, 255)); poly(e["lower"], (0, 160, 0))
        if "iris" in e: cv2.ellipse(im, tuple(int(v) for v in e["iris"]["c"]), tuple(int(v) for v in e["iris"]["r"]), 0, 0, 360, (255, 0, 255), 4)
    if f["mouth"]: poly(f["mouth"]["line"], (0, 0, 255))
    cv2.circle(im, tuple(int(v) for v in f["nose"]), 8, (0, 255, 255), 4)
    R, m = h["R"], int(.3 * h["R"]); im = im[max(0, h["crown"] - m):h["chin"] + m, int(h["cx"] - 1.5 * R):int(h["cx"] + 1.5 * R)]
    cv2.imwrite(str(out), cv2.resize(im, None, fx=900 / im.shape[0], fy=900 / im.shape[0], interpolation=cv2.INTER_AREA))
