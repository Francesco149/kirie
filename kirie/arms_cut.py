"""Arms cut out of a design picture: `arms/design/POSE.png`, a picture of the whole figure in the framing of the rigged one, that anybody may have made (an image model, an artist). For a painted figure this is the way to its arms; for a drawn one these are stand-ins until they are traced.

Somebody looks at the picture and writes down a rough polygon for every part, in the picture's own pixels, give or take WIDE. cut() moves its edge to the ink: inside the polygon all belongs to the part, in the strip along its edge whole flat areas do or do not, and an outline goes with the area it borders.
What the picture does not show, for something lies over it, is a second polygon (`under`), filled with a flat colour and inked, and only there where the covering part hides it. So at rest the parts together are the picture.

A character's polygons are a python file with SPEC (examples/suzu/arms_cut.py); it is run with that file: python -m kirie.arms_cut RUN SPEC.py"""
import importlib.util, json, sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as nd

WIDE, LINE = 16, 14                                                                      # how far off a polygon may be, and how thick an outline is, in the picture's pixels


def poly(shape, P, soft=False):
    m = np.zeros(shape, np.uint8); cv2.fillPoly(m, [np.round(np.array(P, float) * 16).astype(np.int32)], 255, cv2.LINE_AA if soft else cv2.LINE_8, 4); return m if soft else m > 0


def clean(rgb, classes):
    """flat colours again: classes = {name: (colour in the picture, her own colour)}, the first of them the ink. A pixel between ink and an area keeps its share of both, so edges stay smooth"""
    raw = np.array([c[0] for c in classes.values()], float); own = np.array([c[1] for c in classes.values()], float); a = cv2.bilateralFilter(rgb, 7, 30, 5).astype(float); d = np.stack([np.linalg.norm(a - c, axis=-1) for c in raw], -1); k = d.argmin(-1); sure = d.min(-1) < 34; area = sure & (k > 0); area = nd.binary_opening(area, iterations=2)
    i = nd.distance_transform_edt(~area, return_distances=False, return_indices=True); near = k[i[0], i[1]]; w = [.3, .59, .11]; lum = a @ w; L = raw @ w; t = np.clip((lum - L[0] - 6) / (L[near] - L[0] - 12), 0, 1); t = np.where(area & (k == near), 1, t)[..., None]; return (own[0] * (1 - t) + own[near] * t).round().clip(0, 255).astype(np.uint8)


def snap(rgb, P, wide=WIDE, many=False):
    """a rough polygon -> the part's own mask"""
    lum = rgb.astype(float) @ [.3, .59, .11]; m = poly(lum.shape, P); e = nd.distance_transform_edt(m); o = nd.distance_transform_edt(~m); core, near = e > wide, (e > 0) | (o <= wide); ink = lum < 34; lab, n = nd.label(~nd.binary_dilation(ink) & near); size = np.bincount(lab.ravel(), minlength=n + 1); part = np.bincount(lab[m], minlength=n + 1) / np.maximum(size, 1); part[0] = 0; take = part > .5
    area = take[lab] & near & (o <= wide); line = nd.distance_transform_edt(~nd.binary_opening(area | core, iterations=3)) <= LINE; m = nd.binary_fill_holes(core | area | (line & near & (ink | nd.binary_dilation(ink, iterations=2))))
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))); m = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 5) > .5; lab, n = nd.label(m); return lab == 1 + np.argmax(np.bincount(lab.ravel())[1:]) if n > 1 and not many else m      # (lines of what lies behind end at the outline: what sticks out of it goes)


def under(m, fill, ink, lw=LINE):
    """something nobody sees at rest: a flat shape with an outline -> premultiplied-free RGBA"""
    t = np.clip(nd.distance_transform_edt(m) - lw + .5, 0, 1)[..., None]; return np.dstack([(np.array(ink) * (1 - t) + np.array(fill) * t).round().astype(np.uint8), edge(m)])


def lay(lo, hi):
    """one RGBA over another"""
    a, b = hi[..., 3:] / 255., lo[..., 3:] / 255.; o = a + b * (1 - a); return np.dstack([(hi[..., :3] * a + lo[..., :3] * b * (1 - a)) / np.maximum(o, 1e-6), 255 * o]).round().clip(0, 255).astype(np.uint8)


def edge(m): return (cv2.GaussianBlur(m.astype(np.float32), (0, 0), .8) * 255).round().astype(np.uint8)


def save(f, a, at, px, **j):
    ys, xs = np.nonzero(a[..., 3] > 2); x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1; f.parent.mkdir(parents=True, exist_ok=True); Image.fromarray(a[y0:y1, x0:x1], "RGBA").save(f); f.with_suffix(".json").write_text(json.dumps(dict(at=[float(at[0] + x0 * px), float(at[1] + y0 * px)], px=px, **j)))


def room(d, a, b):
    """a sheet of the figure grows until it holds the box a .. b (master pixels): every picture of it gets the same margin"""
    f = json.loads((d / "sheet.json").read_text()); px, at, (w, h) = f["px"], np.array(f["at"]), f["size"]; l, t = (int(max(0, np.ceil(v))) for v in (at - a) / px); r, u = (int(max(0, np.ceil(v))) for v in (np.array(b) - at) / px - [w, h])
    if not l + t + r + u: return
    for p in (d / "master.png", *(d / "cels").glob("*.png")):
        c = np.asarray(Image.open(p)); m = Image.open(p).mode; Image.fromarray(np.pad(c, ((t, u), (l, r), (0, 0)), mode="constant" if m == "RGBA" else "edge")).save(p)
    f["at"] = [float(at[0] - l * px), float(at[1] - t * px)]; f["size"] = [w + l + r, h + t + u]; (d / "sheet.json").write_text(json.dumps(f))


def parts(rgb, spec, classes, colours):
    """spec: {part: dict(shape = polygon, under = polygon, fill = colour's name, by = parts that cover it, less = parts that lie over it, keep = its colours stay)} in any order -> {part: RGBA}"""
    flat = clean(rgb, classes); M = {k: snap(rgb, s["shape"], s.get("wide", WIDE), s.get("many", False)) if "shape" in s else np.zeros(rgb.shape[:2], bool) for k, s in spec.items()}
    for k, s in spec.items():
        for q in s.get("more", ()): M[k] |= poly(rgb.shape[:2], q)
        for q in s.get("within", ()): M[k] &= poly(rgb.shape[:2], q)
    seen = {k: M[k] & ~np.any([M[q] for q in s.get("less", ())] or [np.zeros_like(M[k])], 0) for k, s in spec.items()}; o = {}
    for k, s in spec.items():
        own = rgb
        if s.get("keep") and s.get("less"): z = nd.binary_dilation(np.any([M[q] for q in s["less"]], 0), iterations=12) & nd.binary_dilation(M[k], iterations=12); own = cv2.inpaint(rgb, z.astype(np.uint8), 5, cv2.INPAINT_TELEA) if s.get("mend", True) else rgb; seen[k] |= z & M[k] & ~np.any([M[q] for q in s["less"]], 0)      # (what lies over it has left its line and its shade there)
        if "gain" in s: own = (255 * (own / 255.) ** np.array(s["gain"])).round().astype(np.uint8)
        a = np.dstack([own if s.get("keep") else flat, edge(seen[k])])
        for q, lw in ([(s["under"], s.get("line", LINE))] if "under" in s else []):
            hide = np.any([M[b] for b in s.get("by", ())] or [np.zeros_like(M[k])], 0)
            for b in s.get("where", ()): hide |= poly(rgb.shape[:2], b)
            m = poly(rgb.shape[:2], q) & nd.binary_erosion(hide | seen[k], iterations=2); u = under(m | seen[k], colours[s.get("fill", "cloth")], colours["ink"], lw); a = lay(u, a)      # (inked where it ends, also where it had to stop short: some pose will show that)
        o[k] = a
    return o, M


def cut(run, S):
    """S: a module with JOINTS {pose: {S, E, W ..}}, POSES {pose: parts}, HANG, CLASSES, COLOURS -> the files of docs/CAST.md"""
    run = Path(run)
    for n, sp in S.POSES.items():
        d = run / "arms/design"; j = json.loads((d / f"{n}.json").read_text()); at, px = np.array(j["at"], float), float(j["px"]); rgb = np.asarray(Image.open(d / f"{n}.png").convert("RGB")); P = np.concatenate([np.array(q, float) for s in sp["parts"].values() for q in (*(s[k] for k in ("shape", "under") if k in s), *s.get("more", ()))]); box = (*np.maximum(P.min(0) - 60, 0).astype(int), *np.minimum(P.max(0) + 60, rgb.shape[1::-1]).astype(int)); x, y = (int(v) for v in box[:2]); rgb = rgb[box[1]:box[3], box[0]:box[2]]; off = lambda s: {**s, **{k: [(u - x, v - y) for u, v in s[k]] for k in ("shape", "under") if k in s}, **{k: [[(u - x, v - y) for u, v in q] for q in s[k]] for k in ("more", "within", "where") if k in s}}
        o, _ = parts(rgb, {k: off(s) for k, s in sp["parts"].items()}, S.CLASSES, S.COLOURS); at = at + np.array([x, y]) * px; J = S.JOINTS[n]
        for k, a in o.items():
            s = sp["parts"][k]
            if s.get("only"): continue
            if q := s.get("sheet"):                                                        # a part of the figure itself: it fills its sheet
                ys, xs = np.nonzero(a[..., 3] > 2); room(run / q, at + [xs.min() * px - 20, ys.min() * px - 20], at + [xs.max() * px + 20, ys.max() * px + 20])
                w, h = Image.open(run / s["to"]).size; f = json.loads((run / q / "sheet.json").read_text()); M = np.float32([[px / f["px"], 0, (at[0] - f["at"][0]) / f["px"]], [0, px / f["px"], (at[1] - f["at"][1]) / f["px"]]]); b = a.astype(np.float32); b[..., :3] *= b[..., 3:] / 255; b = cv2.warpAffine(b, M, (w, h), flags=cv2.INTER_LINEAR); b[..., :3] /= np.maximum(b[..., 3:], 1) / 255; Image.fromarray(b.round().clip(0, 255).astype(np.uint8), "RGBA").save(run / s["to"]); continue
            save(run / (s["to"] if "to" in s else f"arms/{n}/{k}.png"), a, at, px, **{q: J[v] for q, v in s.get("joints", {}).items()}, **s.get("json", {}), cut=True)


if __name__ == "__main__":
    q = importlib.util.spec_from_file_location("spec", sys.argv[2]); S = importlib.util.module_from_spec(q); q.loader.exec_module(S); cut(sys.argv[1], S)
