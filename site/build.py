"""The web page, from finished runs: `python site/build.py OUT` -> a folder to publish. Every picture on it comes out of runs/beni and runs/suzu, the moving figures are the exported models."""
import json, math, shutil, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from kirie import story                                                                    # noqa: E402
from kirie.cast import ROOT, Cast, FEATURES                                                # noqa: E402
from kirie.look import Shot                                                                # noqa: E402
from kirie.pose import YAW                                                                 # noqa: E402
from kirie.view import LIB                                                                 # noqa: E402

WHO = ["suzu", "beni"]
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "runs/_site").resolve()


def paper():
    """the cut paper behind the figure: rings of leaves and slits, as one shape with holes"""
    P = lambda r, a: f"{500 + r * math.cos(a):.1f} {500 + r * math.sin(a):.1f}"; T = 2 * math.pi; d = ""
    n = 48; d += "M" + "L".join(P(r, T * (i + o) / n) for i in range(n) for r, o in ((455, 0), (495, .5))) + "Z"      # the toothed edge
    def leaves(n, r0, r1, w, turn=0.0):
        s = ""
        for i in range(n): a = T * (i + turn) / n; m = (r0 + r1) / 2; h = w / m; s += f"M{P(r0, a)}Q{P(m, a + h)} {P(r1, a)}Q{P(m, a - h)} {P(r0, a)}Z"
        return s
    d += leaves(48, 405, 446, 9) + leaves(24, 318, 396, 17, .5) + leaves(24, 332, 384, 7) + leaves(12, 222, 306, 25)
    return f'<svg class="cut" viewBox="0 0 1000 1000" aria-hidden="true"><g><path fill="currentColor" fill-rule="evenodd" d="{d}"/></g></svg>'


def figure(c, out):
    """one model for the page: half-size textures as WebP, a still of the very frame the live one starts with -> what live.js has to know"""
    ex = c.run / "model/export"; m3 = next(ex.glob("*.model3.json")); j = json.loads(m3.read_text()); R = j["FileReferences"]; d = out / "models" / c.name; d.mkdir(parents=True)
    for k in ("Moc", "Physics", "DisplayInfo"): shutil.copy(ex / R[k], d / R[k])
    for e in R["Expressions"]: (d / e["File"]).parent.mkdir(exist_ok=True); shutil.copy(ex / e["File"], d / e["File"])
    for i, t in enumerate(R["Textures"]): im = Image.open(ex / t).convert("RGBA"); a = np.asarray(im).astype(np.float32); p = a.copy(); p[..., :3] *= p[..., 3:] / 255; q = np.asarray([np.asarray(Image.fromarray(p[..., k]).resize((im.width // 2, im.height // 2), Image.BOX)) for k in range(4)]).transpose(1, 2, 0); al = q[..., 3:]; o = np.dstack([np.where(al > .5, q[..., :3] * 255 / np.maximum(al, .5), 0), al]).round().clip(0, 255).astype(np.uint8); R["Textures"][i] = f"t{i}.webp"; Image.fromarray(o).save(d / f"t{i}.webp", quality=90, method=6, exact=True)
    (d / m3.name).write_text(json.dumps(j)); S = Shot(m3, [{}]); h = json.loads((c.run / "face.json").read_text())["head"]; r = h["R"]; x0, y0, x1, y1 = S.full; W, H = x1 - x0, y1 - y0; top, low = h["crown"] - 1.15 * r, h["chin"] + 4.6 * r; w = (low - top) * 1.25; b = (h["cx"] - w / 2, top, h["cx"] + w / 2, low); st = out / f"{c.name}.webp"; Image.fromarray(S.draw(0, b, 1150, bg=None, smooth=2)).save(st, quality=88, method=6)
    return dict(name=c.t.get("name", c.name), model=f"models/{c.name}/{m3.name}", still=st.name, size=[float(W), float(H)], head=[float((h["cx"] - x0) / W), float((h["chin"] - .55 * r - y0) / H)], frame=[float((h["cx"] - x0) / W), float(((top + low) / 2 - y0) / H), float((low - top) / H)], expressions=[e["Name"] for e in R["Expressions"]])


def straight(im):
    """draw() gives premultiplied colours: undo it for a file with alpha"""
    a = np.asarray(im).astype(np.float32); al = a[..., 3:]; return Image.fromarray(np.dstack([np.where(al > 2, a[..., :3] * 255 / np.maximum(al, 1), 0), al]).clip(0, 255).astype(np.uint8))


def steps(c):
    """the short way through Beni's run"""
    r = story.Run(c); B = []; pic, esc = story.pic, story.esc; last = lambda s, k: next((p for p in reversed(r.of(k, sheet=s)) if p["kept"]), r.of(k, sheet=s)[-1])
    fig = lambda src, cap, cls="", tile=False, alt="": f'<figure class="{cls}">' + (f'<div class="tile"><img loading="lazy" alt="{alt}" src="{src}"></div>' if tile else f'<img loading="lazy" alt="{alt}" src="{src}">') + (f"<figcaption>{cap}</figcaption>" if cap else "") + "</figure>"
    sec = lambda t, p, b: B.append(f"<section><h2>{t}</h2><p>{p}</p>{b}</section>")
    M = r.of("master"); sec("She is drawn once from the front", f"The picture may have any pose. This drawing is what everything later is measured against, so here somebody looks hard: {len(M)} were drawn, one was still her.", '<div class="two">' + fig(pic(Image.open(c.run / "ref.png").convert("RGB"), w=900), "what went in", alt="Beni leaning on a bar, a glass before her") + fig(pic(Image.open(c.master).convert("RGB"), w=900), "the drawing everything is measured against", alt="Beni from the front") + "</div>")
    P = [("", k) for k in ("hair_front", "head", "hair_long", "pin", "tassel", "earring")] + [("body", k) for k in ("body", "arm_r")] + [("legs", k) for k in ("legs", "coat")]; parts = [fig(pic(story.crop(last(s, k)["file"], story.content([last(s, k)["file"]])), 400), story.nice(k), "", True, story.nice(k)) for s, k in P]; parts.insert(4, fig(pic(story.crop(last("", "lash_up")["file"], story.content([last("", "lash_up")["file"]])), w=500), "lashes, from an enlarged face", "wide", True, "upper lashes"))
    sec("Every part is painted whole", "Each one is asked for alone, at exactly its place, with the side nobody sees: the skull under the hair, the dress behind the arms, the black lining of the coat.", f'<div class="parts">{"".join(parts)}</div>')
    V = [p for p in r.of("hair_long", sheet="")]; b = story.content([p["file"] for p in V]); tries = "".join(fig(pic(story.crop(p["file"], b), 420), f'<b>{p["t"][11:16]}{", kept" if p["kept"] else ""}</b>' + (esc(story._short(p["ticket"], 190)) if p["ticket"] else "first try" if i == 0 else "the picture it is traced from had changed"), "kept" if p["kept"] else "out", True, f"back hair, try {i + 1}") for i, p in enumerate(V)); n = sum(bool(p["ticket"]) for p in r.all)
    sec("What is wrong goes back, with an address", f"Code compares every part with the drawing and writes down what is off and where, in percent of the picture. {n} of Beni's {len(r.all)} pictures were painted on such a ticket. This is her back hair.", f'<div class="tries">{tries}</div>')
    f = json.loads((c.run / "face.json").read_text()); hd = f["head"]; R, cx = hd["R"], hd["cx"]; S = Shot(next((c.run / "model/export").glob("*.model3.json")), [{}, {"ParamAngleX": 30}, {"ParamAngleX": -30}, {"ParamAngleX": 22, "ParamAngleY": 12}]); box = (cx - 1.75 * R, hd["crown"] - .95 * R, cx + 1.75 * R, hd["chin"] + .75 * R); deep = lambda i: (S.points(1, i)[:, 0] - S.points(2, i)[:, 0]) / (2 * np.sin(YAW) * R)
    sec("The flat drawing gets a shape", "Eyes, lids, mouth and jaw are measured on the parts. Then every point gets a depth, and a turn of the head is the turn of that solid.", '<div class="three">' + fig(pic(Image.open(c.run / "face.jpg"), w=760), "measured, not guessed", alt="lines on eyes, mouth and jaw") + fig(pic(story.shade(S, 0, box, 760, deep, -.1, 1.75)), "red is near you, blue is behind her", alt="Beni coloured by depth") + fig(pic(story.wires(S, 3, box, 760)), f"{sum(S.j['verts']):,} points that move", alt="Beni as a net of triangles") + "</div>")
    L = story.layers(c, S, 860); small = {story.nice(k) for k in FEATURES} | {"mouth", "shadow of the fringe"}; sec("Pull the layers apart", f"{len(L)} of them, as they lie in the finished file.", f'<div class="apart"><label>together <input id="gap" type="range" min="0" max="100" value="62"> apart</label><label>front <input id="yaw" type="range" min="0" max="70" value="48"> side</label><div class="scene"><div class="stack" id="stack" style="aspect-ratio:{(S.full[2] - S.full[0]) / (S.full[3] - S.full[1]):.4f}">' + "".join(f'<img loading="lazy" alt="{esc(k)}" data-w="{.28 if k in small else 1}" style="left:{100 * q[0]:.3f}%;top:{100 * q[1]:.3f}%;width:{100 * q[2]:.3f}%;height:{100 * q[3]:.3f}%" src="{pic(a, q=80)}">' for k, a, q in L) + "</div></div></div>")
    rep = json.loads((c.run / "report.json").read_text()); ok = sum(x["ok"] for x in rep); sh = c.run / "sheets"
    sec("The finished file is put to the test", f"It is loaded again and bent into the poses that break such models: full turns, shut eyes, swinging hair, a lean from the hips. {ok} of {len(rep)} checks pass; most of the rest say that a strand was drawn a little differently than in the drawing. Then she moves.", f'<div class="films"><video loop muted playsinline preload="none" poster="{pic(Image.open(sh / "rest.jpg").crop((Image.open(sh / "rest.jpg").width // 2, 0, Image.open(sh / "rest.jpg").width, Image.open(sh / "rest.jpg").height)), 760)}" src="{story.clip(sh / "film.mp4", 720)}"></video><video loop muted playsinline preload="none" src="{story.clip(sh / "figure.mp4", 860)}"></video></div>')
    return "\n".join(B)


def work(what, n):
    c = Cast(n); story.BESIDE = OUT / "assets"; return story.make(c, web=OUT) if what == "story" else figure(c, OUT) if what == "figure" else steps(c)


def main():
    shutil.rmtree(OUT, ignore_errors=True); OUT.mkdir(parents=True); C = {n: Cast(n) for n in WHO}
    for f in ("site.css", "fonts.css", "live.js"): shutil.copy(HERE / f, OUT / f)
    shutil.copytree(HERE / "fonts", OUT / "fonts"); shutil.copy(ROOT / "web/track.js", OUT / "track.js"); (OUT / "lib").mkdir(); shutil.copy(LIB / "mochi2d.min.js", OUT / "lib/mochi2d.min.js"); shutil.copy(LIB.parent.parent / "LICENSE", OUT / "lib/LICENSE-mochi2d.txt"); (OUT / ".nojekyll").write_text("")
    N = {n: len(story.Run(c).all) for n, c in C.items()}
    with ProcessPoolExecutor(4) as ex: a = [ex.submit(work, "story", n) for n in WHO]; b = {n: ex.submit(work, "figure", n) for n in WHO}; s = ex.submit(work, "steps", "beni"); [f.result() for f in a]; info = {n: f.result() for n, f in b.items()}; short = s.result()
    story.BESIDE = OUT / "assets"; page = (HERE / "index.html").read_text()
    for n, c in C.items():
        st = OUT / info[n]["still"]; straight(Image.open(st)).save(st, quality=88, method=6); info[n]["ref"] = story.pic(Image.open(c.run / "ref.png").convert("RGB"), 480)
        page = page.replace(f"<!--REF_{n}-->", info[n]["ref"]).replace(f"<!--CARD_{n}-->", card(c)).replace(f"<!--N_{n}-->", str(N[n]))
    page = page.replace("<!--CUT-->", paper()).replace("<!--STEPS-->", short).replace("<!--INFO-->", json.dumps(info)); story.BESIDE = None; (OUT / "index.html").write_text(page); share(info)
    print(f"  {OUT}  {sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file()) / 1e6:.0f} MB in {sum(1 for f in OUT.rglob('*') if f.is_file())} files")


def card(c):
    """every picture of a run, small, as the cover of its page"""
    F = [p["file"] for p in story.Run(c).all][:40]; o = Image.new("RGB", (1000, 660), (230, 221, 228))
    for i, f in enumerate(F[:40]): im = Image.open(f).convert("RGBA"); im.thumbnail((118, 126)); x, y = (i % 8) * 125 + (125 - im.width) // 2, (i // 8) * 132 + (132 - im.height) // 2; o.paste(im, (x, y), im)
    return story.pic(o, w=1000)


def share(info):
    """the picture other sites show for a link, and the tab's icon"""
    import cv2
    o = Image.new("RGB", (1200, 630), (200, 163, 230)); o.paste(Image.new("RGB", (600, 630), (226, 64, 31)), (600, 0))
    for n, x in (("suzu", 300), ("beni", 900)):
        im = Image.open(OUT / info[n]["still"]); s = 1150 / im.height; im = im.resize((round(im.width * s), 1150), Image.LANCZOS); w = im.crop((im.width // 2 - 300, 0, im.width // 2 + 300, 600)); o.paste(w, (x - 300, 30), w)
    o.save(OUT / "og.jpg", quality=88); im = Image.open(OUT / info["suzu"]["still"]); b = im.width; f = im.crop((int(b * .36), int(im.height * .05), int(b * .64), int(im.height * .05) + int(b * .28))).resize((128, 128), Image.LANCZOS); p = Image.new("RGB", (128, 128), (200, 163, 230)); p.paste(f, (0, 0), f); p.save(OUT / "icon.png")


if __name__ == "__main__": main()
