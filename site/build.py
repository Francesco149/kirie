"""The web page, from finished runs: `python site/build.py OUT` -> a folder to publish. Every picture on it comes out of runs/beni and runs/suzu, the moving figures are the exported models.
The second page, local.html, sets runs/suzu and runs/toba beside runs/suzu_local and runs/toba_local, and runs/suzu_own, where the first drawing is from home as well (`--local` makes only that one)."""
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
OUT = Path(sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else ROOT / "runs/_site").resolve()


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


# local.html: the places to look at, up close: pose, middle and width in master pixels (3:2), a name and what is to be seen there
TURN, LIDS = {"ParamAngleX": 30}, {"ParamEyeLOpen": .3, "ParamEyeROpen": .3}
PLACES = dict(
    suzu=[("Face", {}, 1760, 1560, 1560, "The same eyes in the same place. At home the blush is paler, and the brows end in stray hairlines."),
          ("Bow", {}, 800, 800, 1500, "Nothing to choose between them."),
          ("Lock by the ear", {}, 1250, 2050, 1250, "The cloud kept the second thin loop behind the ear. At home it is gone, and the ink of the hair has turned a little green."),
          ("Sweater", {}, 950, 3300, 1600, "Every rib and every stitch is where it was. The thin lines are softer at home."),
          ("Hand", {}, 480, 5600, 1250, "The hand is the same down to the nail. Behind it, the skirt no longer reaches as far."),
          ("Skirt", {}, 1760, 5350, 2900, "The weakest part. At home the pleats are faint and the skirt came out too narrow, so the shorts underneath show at both sides."),
          ("Shoe", {}, 1350, 9420, 1500, "Here home is cleaner: the flat colours really are flat."),
          ("Half a blink", LIDS, 1760, 1500, 1500, "Took the most work. The first tries from home left a black frame standing above the lid."),
          ("Turned", TURN, 1760, 1300, 2900, "Both heads turn like a solid. Look at the ear: at home a lock cuts it in two.")],
    toba=[("Face", {}, 1760, 1330, 1560, "The eyes came out half closed, and the locks over the face have frayed edges."),
          ("Braid", {}, 2350, 2750, 1600, "Further down all is well: the braid, the knit and the jacket match.")])
# the same places on two drawings that do not lie on each other: pose, then middle and width in master pixels of the cloud's and of her own (3:4), a name and what is to be seen there
OWN = [("Figure", {}, (1772, 5060, 7500), (1757, 4730, 7100), "The same girl by two hands. From home she is heavier in the bust and wider in the hip, closer to the picture she was drawn from."),
       ("Face", {}, (1772, 1500, 1900), (1757, 1390, 1800), "The cloud gave her open eyes. At home the lashes are heavy and the stare is harder."),
       ("Turned", {"ParamAngleX": 30, "ParamAngleY": 12}, (1772, 1500, 3100), (1757, 1380, 3000), "Both heads turn like a solid. The twin tails, the bows and the bell come along."),
       ("Tilted", {"ParamAngleX": -30, "ParamAngleY": 20, "ParamAngleZ": -25, "ParamBodyAngleX": -10}, (1772, 1600, 3600), (1757, 1480, 3500), "The hardest pose there is. Behind her neck hangs a curtain of hair that code drew."),
       ("Wink", {"ParamEyeLOpen": 0, "ParamEyeLSmile": 1, "ParamMouthForm": 1}, (1772, 1500, 1900), (1757, 1390, 1800), "The closed eye is a drawing of its own, in both."),
       ("Hands", {}, (700, 5450, 1900), (640, 4980, 1900), "Hands were the hardest part at home. They were drawn again in an enlarged window, and her nails got lost on the way."),
       ("Shoes", {}, (1772, 9000, 2300), (1757, 8400, 2300), "Nothing to choose between them.")]
PEEL = [(None, "the drawing"), ("hairless", "hair off"), ("bald", "face off"), ("body", "head off: the body"), ("short", "tails and bows off"), ("front", "girl off: the front hair"), ("hair", "only the hair"), ("hair_bare", "bows off"), ("tails", "front off: the tails")]


def close_up(n):
    """the viewer and its list for one character: the same window of the two finished models, the cloud's and the one from home"""
    story.BESIDE = OUT / "assets"; esc = story.esc; M = [Shot(next((ROOT / "runs" / r / "model/export").glob("*.model3.json")), [p[1] for p in PLACES[n]]) for r in (n, f"{n}_local")]; L = []
    for i, (name, _, x, y, w, say) in enumerate(PLACES[n]): L.append((name, say, *(story.pic(S.draw(i, (x - w / 2, y - w / 3, x + w / 2, y + w / 3), 1560, bg=(230, 221, 228), smooth=1), q=84) for S in M)))
    a = L[0]; who = n.title(); return f'<div class="versus" style="--v:.5"><div class="side cloud"><img loading="lazy" alt="{who}, {esc(a[0])}, painted in the cloud" src="{a[2]}"></div><div class="side home"><img loading="lazy" alt="{who}, {esc(a[0])}, painted at home" src="{a[3]}"></div><div class="line">{GRIP}</div><input type="range" min="0" max="1000" value="500" aria-label="How much is shown as painted in the cloud"><div class="names"><b>Cloud</b><b>At home</b></div></div><div><div class="places" role="group" aria-label="Places to look at">' + "".join(f'<button aria-pressed="{str(i == 0).lower()}" data-name="{esc(m)}" data-say="{esc(t)}" data-cloud="{c}" data-home="{h}">{esc(m)}</button>' for i, (m, t, c, h) in enumerate(L)) + f'</div><p class="what" aria-live="polite">{esc(a[1])}</p></div>'


def beside():
    """the viewer for two drawings of one girl: the cloud's, and the one from home down to the first drawing"""
    story.BESIDE = OUT / "assets"; esc = story.esc; M = [Shot(next((ROOT / "runs" / r / "model/export").glob("*.model3.json")), [p[1] for p in OWN]) for r in ("suzu", "suzu_own")]; L = []
    for i, (name, _, *at, say) in enumerate(OWN): L.append((name, say, *(story.pic(S.draw(i, (x - w / 2, y - w * 2 / 3, x + w / 2, y + w * 2 / 3), 900, bg=(230, 221, 228), smooth=1), q=84) for S, (x, y, w) in zip(M, at))))
    a = L[0]; return f'<div class="beside"><figure class="side"><img loading="lazy" alt="Suzu, {esc(a[0])}, drawn and painted in the cloud" src="{a[2]}"><figcaption><b>Cloud</b></figcaption></figure><figure class="side"><img loading="lazy" alt="Suzu, {esc(a[0])}, drawn and painted at home" src="{a[3]}"><figcaption><b>All at home</b></figcaption></figure></div><div><div class="places" role="group" aria-label="Places to look at">' + "".join(f'<button aria-pressed="{str(i == 0).lower()}" data-name="{esc(m)}" data-say="{esc(t)}" data-cloud="{c}" data-home="{h}">{esc(m)}</button>' for i, (m, t, c, h) in enumerate(L)) + f'</div><p class="what" aria-live="polite">{esc(a[1])}</p></div>'


GRIP = '<svg viewBox="0 0 60 60" aria-hidden="true"><path d="M30 0 60 30 30 60 0 30Z"/><path d="M24 19 11 30 24 41ZM36 19 49 30 36 41Z"/></svg>'


def local():
    """the second page, local.html: the same characters painted in the cloud and at home (runs/NAME and runs/NAME_local)"""
    story.BESIDE = OUT / "assets"; page = (HERE / "local.html").read_text(); A, B = Cast("suzu"), Cast("suzu_local"); new = lambda k: max((B.run / "cache").glob(f"step_{k}-*.png"), key=lambda f: f.stat().st_mtime); fill = {}
    h = json.loads((A.run / "face.json").read_text())["head"]; r = h["R"]; top, low = h["crown"] - 1.05 * r, h["chin"] + 5.2 * r; w = (low - top) * .86; box = (h["cx"] - w / 2, top, h["cx"] + w / 2, low); two = []
    for k, c in (("cloud", A), ("home", B)): im = straight(Image.fromarray(Shot(next((c.run / "model/export").glob("*.model3.json")), [{}]).draw(0, box, 1250, bg=None, smooth=2))); two.append(im); fill[f"HERO_{k}"] = story.pic(im, q=88)
    for n in ("suzu", "suzu_local", "suzu_own", "toba", "toba_local"): rep = json.loads((ROOT / "runs" / n / "report.json").read_text()); fill[f"PASS_{n}"] = f"{sum(x['ok'] for x in rep)} of {len(rep)}"
    for n in ("suzu", "suzu_local", "suzu_own"): fill[f"FILM_{n}"] = story.clip(ROOT / "runs" / n / "sheets/figure.mp4", 860)
    fill["HEAD_suzu_own"] = story.clip(ROOT / "runs/suzu_own/sheets/film.mp4", 860); fill["OWN"] = beside()
    for n in PLACES: fill[f"PLACES_{n}"] = close_up(n)
    rgb = lambda f, w: story.pic(Image.open(f).convert("RGB"), w=w); fill |= dict(REF=rgb(A.run / "ref.png", 800), FIRST_home=rgb(ROOT / "runs/suzu_own/master.png", 800), FIRST_cloud=rgb(A.master, 800), CUT=paper(), GRIP=GRIP, PEEL="".join(f'<figure><img loading="lazy" alt="" src="{rgb(new(k) if k else B.master, 320)}"><figcaption>{t}</figcaption></figure>' for k, t in PEEL))
    for k, v in fill.items(): page = page.replace(f"<!--{k}-->", v)
    (OUT / "local.html").write_text(page); shutil.copy(HERE / "versus.js", OUT / "versus.js")
    o = Image.new("RGB", (1200, 630), (200, 163, 230)); o.paste(Image.new("RGB", (600, 630), (203, 229, 207)), (600, 0)); s = 1500 / two[0].height
    for im, x in zip(two, (0, 1)): im = im.resize((round(im.width * s), 1500), Image.LANCZOS); m = im.width // 2; c = im.crop((m - 600 if not x else m, 90, m if not x else m + 600, 720)); o.paste(c, (600 * x, 0), c)
    o.paste(Image.new("RGB", (6, 630), (24, 13, 23)), (597, 0)); o.save(OUT / "og-local.jpg", quality=88)


def main():
    if "--local" in sys.argv: return local()                                              # only the second page, into a folder that has the first
    shutil.rmtree(OUT, ignore_errors=True); OUT.mkdir(parents=True); C = {n: Cast(n) for n in WHO}
    for f in ("site.css", "fonts.css", "live.js"): shutil.copy(HERE / f, OUT / f)
    shutil.copytree(HERE / "fonts", OUT / "fonts"); shutil.copy(ROOT / "web/track.js", OUT / "track.js"); (OUT / "lib").mkdir(); shutil.copy(LIB / "mochi2d.min.js", OUT / "lib/mochi2d.min.js"); shutil.copy(LIB.parent.parent / "LICENSE", OUT / "lib/LICENSE-mochi2d.txt"); (OUT / ".nojekyll").write_text("")
    N = {n: len(story.Run(c).all) for n, c in C.items()}
    with ProcessPoolExecutor(4) as ex: a = [ex.submit(work, "story", n) for n in WHO]; b = {n: ex.submit(work, "figure", n) for n in WHO}; s = ex.submit(work, "steps", "beni"); [f.result() for f in a]; info = {n: f.result() for n, f in b.items()}; short = s.result()
    story.BESIDE = OUT / "assets"; page = (HERE / "index.html").read_text()
    for n, c in C.items():
        st = OUT / info[n]["still"]; straight(Image.open(st)).save(st, quality=88, method=6); info[n]["ref"] = story.pic(Image.open(c.run / "ref.png").convert("RGB"), 480)
        page = page.replace(f"<!--REF_{n}-->", info[n]["ref"]).replace(f"<!--CARD_{n}-->", card(c)).replace(f"<!--N_{n}-->", str(N[n]))
    page = page.replace("<!--CUT-->", paper()).replace("<!--STEPS-->", short).replace("<!--INFO-->", json.dumps(info)); story.BESIDE = None; (OUT / "index.html").write_text(page); share(info); local()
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
