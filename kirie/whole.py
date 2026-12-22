"""The whole figure. The master shows the upper body, as large as the painter can draw it: that is where everybody looks. The rest is drawn by going on from
it: the master is laid, smaller, at the top of a tall empty canvas, and the painter finishes the figure down to the soles. So both pictures are one drawing,
and where one lies on the other is arithmetic. -> runs/<name>/whole.png, whole.json

Nobody paints cels from the tall picture: it is too small. Two windows are opened on it, each a picture of its own as large as the master, with parts and
gates of its own (cast.Cast(name, sheet)):

    body    from the mouth to the fingertips: first the body alone, with head and hair taken off; then the torso, the arms, a skirt from that
    legs    from the hips to the soles

A third sheet, `back`, is not a window on the tall picture but a drawing of its own (behind, below): tails, wings, what is wider than any of her pictures.

All places stay master pixels; a sheet only says where its corner lies and how large one of its pixels is."""
import json, shutil, tomllib
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage as nd
from .cast import ROOT, Cast
from .painter import Painter

SIZE = (3060, 5440)                                                                       # 9:16 at 4K, as the painter returns it
LARGE = {"3:4": (3504, 4672), "9:16": (3060, 5440)}


def rgb(p): return np.asarray(Image.open(p).convert("RGB"))


def frame(cast, heads, size=SIZE):
    """the tall canvas in master pixels: x0, y0, size of one of its pixels. `heads`: the figure's height in heads, hair included"""
    M = rgb(cast.master); H, W = M.shape[:2]; bg = np.median(M[:40].reshape(-1, 3), 0); h = json.loads((cast.run / "face.json").read_text())["head"]; col = np.abs(M[:, int(h["cx"] - .5 * h["R"]):int(h["cx"] + .5 * h["R"])].astype(int) - bg).max(-1) > 24; top = int(np.flatnonzero(col.mean(1) > .5)[0]); feet = top + heads * (h["chin"] - top); tall = feet / .965
    s = max(tall / size[1], W / size[0]); return M, bg, dict(at=[h["cx"] - s * size[0] / 2, 0.0], px=s, feet=feet / (s * size[1]), top=top)


def unfinished(M, bg, f, size=SIZE):
    """the master on the tall canvas"""
    W, H = size; k = 1 / f["px"]; m = cv2.resize(M, None, fx=k, fy=k, interpolation=cv2.INTER_AREA).astype(np.float32); o = np.empty((H, W, 3), np.float32); o[:] = bg; x, y = round(-f["at"][0] * k), round(-f["at"][1] * k); x0, x1 = max(x, 0), min(x + m.shape[1], W); o[y:y + m.shape[0], x0:x1] = m[:, x0 - x:x1 - x]; return o.round().astype(np.uint8)


def draw(cast, takes=2, notes="", painter=None):
    t = cast.opt("whole", {}); size = tuple(t.get("canvas", SIZE)); M, bg, f = frame(cast, float(t.get("heads", 6.5)), size); src = cast.run / "whole_start.png"; Image.fromarray(unfinished(M, bg, f, size)).save(src); refs = [src]; second = ""
    if t.get("ref") and (cast.run / "ref.png").exists(): refs.append(cast.run / "ref.png"); second = "\nTHE SECOND PICTURE shows the same character in the original illustration. Take from it what she wears below the waist, how her legs, hands and shoes are drawn, and how the artist sets hard black shadows. Not its pose, not its background.\n"
    P = Painter(painter, cast.run); local = P.spec["kind"] == "comfy"; refs = refs[:1] if local else refs; p = (ROOT / f"prompts/whole{'_short' if local else ''}.txt").read_text().format(wear=t.get("wear", ""), build=t.get("build", "an adult"), feet=round(100 * f["feet"]), second=second, notes=notes).strip()
    def one(i): shutil.copy(P.paint(p, refs, size="4k", aspect="9:16", take=i, label="whole"), cast.run / f"whole_{i}.png"); print(f"  whole_{i}.png {Image.open(cast.run / f'whole_{i}.png').size}", flush=True)
    with ThreadPoolExecutor(4) as ex: list(ex.map(one, range(takes)))
    for i in range(takes): print(f"  whole_{i}: {fit(cast, cast.run / f'whole_{i}.png')['note']}")
    print(f"look at {cast.run}/whole_*.png, then: kirie whole {cast.name} --pick N")


def pick(cast, n):
    shutil.copy(cast.run / f"whole_{n}.png", cast.run / "whole.png"); w = fit(cast, cast.run / "whole.png"); w["sheets"] = windows(cast, w); (cast.run / "whole.json").write_text(json.dumps(w, indent=1)); print(f"  {w['note']}"); [print(f"  {k}: from {v['at']} in master pixels, {v['px']:.2f} of them to one of its own, {v['aspect']}") for k, v in w["sheets"].items()]; return w


def fit(cast, f):
    """where the tall picture lies on the master: x = a u + b, y = c v + d, from the lines they share. The painter keeps the drawing, but not always its size to the last pixel"""
    from .cels import drift
    M = rgb(cast.master); w = rgb(f); H, W = w.shape[:2]; _, bg, g = frame(cast, float(cast.opt("whole", {}).get("heads", 6.5)), tuple(cast.opt("whole", {}).get("canvas", SIZE))); sx = g["px"] * tuple(cast.opt("whole", {}).get("canvas", SIZE))[0] / W; sy = g["px"] * tuple(cast.opt("whole", {}).get("canvas", SIZE))[1] / H      # master pixels to one of its own
    h = int(M.shape[0] * .97 / sy); T = np.array([[1 / sx, 0, -g["at"][0] / sx], [0, 1 / sy, -g["at"][1] / sy]], np.float32); m = cv2.warpAffine(cv2.GaussianBlur(M, (0, 0), .45 * sx), T, (W, h), flags=cv2.INTER_LINEAR, borderValue=tuple(float(v) for v in bg)); a = np.dstack([m, np.where(np.abs(m.astype(int) - bg).max(-1) > 10, 255, 0).astype(np.uint8)])
    g4 = lambda i: nd.gaussian_filter(cv2.resize(cv2.cvtColor(i, cv2.COLOR_RGB2GRAY), (W // 4, h // 4), interpolation=cv2.INTER_AREA).astype(np.float32), 1); (ox, oy), _ = cv2.phaseCorrelate(g4(m), g4(w[:h]), cv2.createHanningWindow((W // 4, h // 4), cv2.CV_32F)); ox, oy = round(4 * ox), round(4 * oy)      # the whole drawing may have slipped by more than the fine measure can see
    if max(abs(ox), abs(oy)) > 6: a = cv2.warpAffine(a, np.float32([[1, 0, ox], [0, 1, oy]]), (W, h)); print(f"  the figure slipped by {ox}, {oy} px")
    else: ox = oy = 0
    d = np.array(drift(a, w[:h])).reshape(-1, 5)
    if len(d) < 6:                                                                         # drawn again more freely: whole patches still find their place where single lines do not
        G, Gw = cv2.cvtColor(a[..., :3], cv2.COLOR_RGB2GRAY), cv2.cvtColor(w[:h], cv2.COLOR_RGB2GRAY); n, r, d = 260, 60, []
        for y in range(r, h - n - r, 200):
            for x in range(r, W - n - r, 200):
                if (a[y:y + n, x:x + n, 3] > 128).mean() < .6 or G[y:y + n, x:x + n].std() < 18: continue
                q = cv2.matchTemplate(Gw[y - r:y + n + r, x - r:x + n + r], G[y:y + n, x:x + n], cv2.TM_CCOEFF_NORMED); _, v, _, t = cv2.minMaxLoc(q)
                if v > .8: d.append((x + n / 2, y + n / 2, t[0] - r, t[1] - r, v))
        d = np.array(d, float).reshape(-1, 5)
    if len(d) < 6: return dict(x=[sx, g["at"][0]], y=[sy, g["at"][1]], feet=g["feet"], note="DOES NOT LIE ON THE MASTER: the painter moved or redrew the figure. Draw again")
    d[:, 0] -= ox; d[:, 1] -= oy; d[:, 2] += ox; d[:, 3] += oy
    def line(p, q):                                                                       # q = k p + t, the regions that disagree lose their vote
        v = np.ones(len(p))
        for _ in range(12): k, t = np.polyfit(p, q, 1, w=np.sqrt(v)); r = np.abs(k * p + t - q); v = 1 / (1 + (r / 1.2) ** 2)
        return k, t, float(np.median(r))
    kx, tx, rx = line(d[:, 0], d[:, 0] + d[:, 2]); ky, ty, ry = line(d[:, 1], d[:, 1] + d[:, 3]); a, c = sx / kx, sy / ky; return dict(x=[a, g["at"][0] - a * tx], y=[c, g["at"][1] - c * ty], feet=g["feet"], note=f"on the master: {len(d)} regions, off by {rx * sx:.1f} and {ry * sy:.1f} master pixels after the fit (size {1 / kx:.4f} x {1 / ky:.4f})")


def windows(cast, w):
    """the two windows, from the figure's own outline: the fingertips are where the arms end beside the hips"""
    W = rgb(cast.run / "whole.png"); bg = np.median(W[:40].reshape(-1, 3), 0); z = nd.binary_opening(np.abs(W.astype(int) - bg).max(-1) > 16, iterations=3); H = z.shape[0]; ys = np.flatnonzero(z.any(1)); X = lambda u: w["x"][0] * u + w["x"][1]; Y = lambda v: w["y"][0] * v + w["y"][1]; f = json.loads((cast.run / "face.json").read_text()); h = f["head"]; cx = (h["cx"] - w["x"][1]) / w["x"][0]
    def runs(r): e = np.flatnonzero(np.diff(np.r_[0, r.astype(np.int8), 0])); return [(a, b) for a, b in zip(e[::2], e[1::2]) if b - a > 4]
    half = np.ptp(np.flatnonzero(z[int(.3 * H):int(.6 * H)].any(0))) / 2; tips = max((y for y in range(int(.3 * H), int(.75 * H)) if (q := runs(z[y])) and (q[0][1] < cx - .35 * half or q[-1][0] > cx + .35 * half) and len(q) >= 2 and max(abs(q[0][0] - cx), abs(q[-1][1] - cx)) > .6 * half and any(a < cx - .05 * half and b > cx + .05 * half or abs((a + b) / 2 - cx) < .5 * half for a, b in q)), default=int(.55 * H)); tips = int(cast.opt("whole", {}).get("hands", 0) * H) or tips; feet = ys[-1]      # `hands`: said in the character file where a coat or a wide skirt hangs lower than the fingertips
    def window(y0, y1, x0, x1, pad):
        best = None
        for asp, (tw, th) in LARGE.items():
            px = max((y1 - y0) / th, (x1 - x0) / (tw * (1 - pad)), .8)
            if best is None or px < best["px"] - .02: c = (x0 + x1) / 2; best = dict(at=[round(c - px * tw / 2, 1), round(y0, 1)], px=round(px, 5), size=[tw, th], aspect=asp)
        return best
    box = lambda a, b: (lambda c: (X(c[0]), X(c[-1])))(np.flatnonzero(z[a:b].any(0)))
    top = f["mouth"]["line"][24][1] if f.get("mouth") else h["chin"] - .4 * h["R"]; low = tips + .07 * (feet - tips); up = cast.opt("whole", {}).get("legs_from", 0) * H or tips - .42 * (feet - tips); y_ = int((Y(0) * 0 + h["chin"] + .6 * h["R"] - w["y"][1]) / w["y"][0]); w["tips"], w["soles"] = Y(tips), Y(feet)
    inner = z[int(up):int(tips)].copy(); inner[:, :max(int(cx - .72 * half), 0)] = False; inner[:, int(cx + .72 * half):] = False; lx = np.flatnonzero(inner.any(0)); fx = np.flatnonzero(z[int(tips) + 8:].any(0)); a, b = min(lx[0], fx[0]), max(lx[-1], fx[-1])
    return dict(body=window(top - .12 * h["R"], Y(low), *box(y_, int(low)), .03), legs=window(Y(up), Y(feet) + .02 * (Y(feet) - Y(up)), X(a), X(b), .08))


def soft(cast, w, s):
    """what the tall picture shows in a window, enlarged, and the master itself where there is one: soft below, sharp above, all of it in place"""
    W, H = s["size"]; T = np.array([[s["px"] / w["x"][0], 0, (s["at"][0] - w["x"][1]) / w["x"][0]], [0, s["px"] / w["y"][0], (s["at"][1] - w["y"][1]) / w["y"][0]]], np.float32); big = rgb(cast.run / "whole.png"); bg = np.median(big[:40].reshape(-1, 3), 0); o = cv2.warpAffine(big, T, (W, H), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=tuple(float(v) for v in bg)).astype(np.float32)
    M = rgb(cast.master); T = np.array([[s["px"], 0, s["at"][0]], [0, s["px"], s["at"][1]]], np.float32); m = cv2.warpAffine(M, T, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE).astype(np.float32); x = np.arange(W) * s["px"] + s["at"][0]; y = np.arange(H) * s["px"] + s["at"][1]; k = np.clip((M.shape[0] - 60 - y) / 60, 0, 1)[:, None, None] * (np.clip(x / 30, 0, 1) * np.clip((M.shape[1] - x) / 30, 0, 1))[None, :, None]; return (m * k + o * (1 - k)).clip(0, 255).astype(np.uint8)


VIEWS = tomllib.loads((ROOT / "prompts/figure.toml").read_text())


def view(cast, sheet, painter=None, take=0, notes=""):
    """the picture a sheet's cels are painted from, and measured against -> runs/<name>/<sheet>/master.png"""
    w = json.loads((cast.run / "whole.json").read_text()); s = w["sheets"][sheet]; c = Cast(cast.run, sheet); c.run.mkdir(exist_ok=True); src = c.run / "soft.png"; Image.fromarray(soft(cast, w, s)).save(src); v = VIEWS[sheet]["view"]; P = Painter(painter, cast.run); p = src
    for i, t in enumerate(v["short"] if P.spec["kind"] == "comfy" else [v["text"]]): p = P.paint(t.format(keep=cast.t.get(sheet, {}).get("keep", v.get("keep", "")), notes=notes).strip(), [p], size="4k", aspect=s["aspect"], take=take, label=f"sheet_{sheet}" + f"_{i + 1}" * (i > 0))
    im = Image.open(p).convert("RGB")
    if im.size != tuple(s["size"]): im = im.resize(s["size"], Image.LANCZOS)
    im.save(c.master); (c.run / "sheet.json").write_text(json.dumps(s)); print(f"  {sheet}: {c.master}", flush=True); return c


def mend(cast, sheet, what, painter=None, take=0, window=None):
    """one thing put right in a sheet's picture, said with its place; everything else stays. window: [x0, y0, x1, y1], fractions: only that part is sent, enlarged, and only what changed in it is taken (a hand is too small for a model that sees the whole sheet). x0 > x1: it is sent mirrored, so the same words and the same take give the other hand"""
    c = Cast(cast.run, sheet); s = json.loads((c.run / "sheet.json").read_text()); from .cels import VIEWS as V
    keep = c.run / "master.before.png"; keep.write_bytes(c.master.read_bytes()); P = Painter(painter, cast.run); src = keep
    if window: im = Image.open(keep).convert("RGB"); flip = window[0] > window[2]; x0, x1 = sorted((window[0], window[2])); b = [round(v * im.size[i % 2]) for i, v in enumerate((x0, window[1], x1, window[3]))]; src = c.run / "window.png"; o = im.crop(b); (ImageOps.mirror(o) if flip else o).save(src)
    n = Image.open(P.paint(V["repair"]["text"].format(what=what).strip() if not window or P.spec["kind"] != "comfy" else what, [src], size="1k" if window else "4k", aspect="3:4" if window else s["aspect"], take=take, label=f"sheet_{sheet}" + "_window" * bool(window))).convert("RGB")
    if window:
        from .master import changed
        o = Image.open(src); n = n.resize(o.size, Image.LANCZOS); z, part = changed(o, n); d = np.abs(np.asarray(o).astype(int) - np.asarray(n)).max(-1) > 16; d = nd.binary_dilation(nd.binary_opening(d, iterations=2), iterations=10); z = Image.fromarray(np.maximum(np.asarray(z), (cv2.GaussianBlur(d.astype(np.float32), (0, 0), 2.5) * 255).astype(np.uint8))); w = Image.composite(n, o, z); im.paste(ImageOps.mirror(w) if flip else w, b[:2]); n = im; print(f"  {part:.0%} of the window is new")
    if P.spec["kind"] == "comfy": from . import comfy; n = comfy.flat(n)                    # (the new piece brought a backdrop of its own tone)
    n.resize(s["size"], Image.LANCZOS).save(c.master); print(f"  {sheet}: mended; what it was is {keep.name}", flush=True)


def parts(cast):
    """what the rig needs of the sheets: the order of all their parts, back to front, and for each its cast and where its pixel (0, 0) lies -> {part: (cast, (x0, y0, size of a pixel))}, or {} for an upper body"""
    out = {}
    for c in sorted(cast.sheets(), key=lambda c: ("back", "legs", "body").index(c.sheet)):  # the legs stand behind all that the body sheet has, and behind them what the sheet `back` has
        s = json.loads((c.run / "sheet.json").read_text())
        for k in c.order: out[k] = (c, (*s["at"], s["px"]))
    return dict(sorted(out.items(), key=lambda q: (q[1][0].sheet != "back", q[1][0].parts[q[0]].get("behind") != "legs"))) if "body" in out else {}


def behind(cast):
    """the sheet `back`: what stands out behind the whole figure and is wider than any of its pictures. [back] in the character file: `picture` (a drawing of her with it, in the run), `pins`: two places of that drawing
    and where they are on the master, fractions of each. The size and the place of the sheet follow from them; its cels are painted from that drawing. No picture is bought here (docs/CAST.md)"""
    from .cels import aspect
    t = cast.t.get("back", {})
    if not {"picture", "pins"} <= t.keys(): raise SystemExit(f"kirie: runs/{cast.name}/cast.toml has no [back] with `picture` and `pins` (docs/CAST.md)")
    im = Image.open(cast.run / t["picture"]).convert("RGB"); M = Image.open(cast.master).size; c = Cast(cast.run, "back"); c.run.mkdir(exist_ok=True); (c.run / "cels").mkdir(exist_ok=True)
    (p0, m0), (p1, m1) = [[np.array(a) * s for a, s in zip(q, (im.size, M))] for q in t["pins"]]; k = float(np.hypot(*(m1 - m0)) / np.hypot(*(p1 - p0)))
    shape = aspect(im); a, b = (int(v) for v in shape.split(":")); W, H = im.size; canvas = (max(W, round(H * a / b)), max(H, round(W * b / a)))      # a painter returns a few shapes only: the drawing gets margins up to one of them, or its cels come back stretched
    if canvas != im.size: o = Image.new("RGB", canvas, tuple(int(v) for v in np.median(np.asarray(im)[:40].reshape(-1, 3), 0))); at = ((canvas[0] - W) // 2, (canvas[1] - H) // 2); o.paste(im, at); im = o; p0 = p0 + at
    f = max(1.0, 4096 / max(im.size)); size = [round(v * f) for v in im.size]
    im.resize(size, Image.LANCZOS).save(c.master); (c.run / "sheet.json").write_text(json.dumps(dict(at=[round(float(v), 1) for v in m0 - p0 * k], px=round(k / f, 5), size=size, aspect=shape))); print(f"  back: {c.master}, {k / f:.2f} master pixels to one of its own"); return c


def outline(cast, P):
    """half the width of the body, height by height, without the arms and without a skirt that stands off: what turns as one solid"""
    from .finish import cel
    lo = min(b[1] for _, b in P.values()); hi = max(b[1] + c_.shape[0] * b[2] for k, (c, b) in P.items() for c_ in [cel(c, k)]); ys = np.arange(lo, hi, 8.0); h = json.loads((cast.run / "face.json").read_text())["head"]; cx = cast.opt("body_cx", h["cx"]); w = np.zeros(len(ys)); crotch = None
    for k in [k for k in ("legs", "body") if k in P]:
        c, b = P[k]; al = cel(c, k)[..., 3] > 128; r = ((ys - b[1]) / b[2]).astype(int); ok = (r >= 0) & (r < al.shape[0]); i = al[np.clip(r, 0, al.shape[0] - 1)] & ok[:, None]; x = np.arange(al.shape[1]) * b[2] + b[0]; any_ = i.any(1); l = np.where(any_, x[i.argmax(1)], cx); e = np.where(any_, x[al.shape[1] - 1 - i[:, ::-1].argmax(1)], cx); w = np.where(any_, np.maximum(w if k == "legs" else 0, (e - l) / 2), w)
        # Small openings in lace near the floor are not a division into
        # legs. With a single long gown, fall back to the figure's hip guide.
        if k == "legs" and not c.parts[k].get("floor_length"): m = int((cx - b[0]) / b[2]); q = int(.10 * h["R"] / b[2]); gap = (~al[:, m - q:m + q]).any(1) & al.any(1); f = np.flatnonzero(gap & (np.arange(len(gap)) > .15 * len(gap))); crotch = float(f[0] * b[2] + b[1]) if len(f) else None
    i = np.flatnonzero(w > 0); w = nd.gaussian_filter1d(np.interp(ys, ys[i], w[i]), .12 * h["R"] / 8); return (ys, w), crotch
