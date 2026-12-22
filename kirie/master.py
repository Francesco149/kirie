"""The master: one neutral front view redrawn from the reference. Everything after it is measured against it, so this is the
one place where a person (or your agent) should look hard before going on."""
import shutil
import numpy as np
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
from .cast import ROOT
from .painter import Painter, choose

OWN = """  No image model is set up here, so your picture cannot be drawn again from the front: it is the only candidate, as master_0.png.
  That works if it already is the drawing a master is: seen from the front, head upright, both eyes open, mouth closed, arms hanging, nothing held and nothing before her face; hair to waist, cut off
  by the bottom edge (crop a whole figure down to that), room above and beside her; one flat backdrop, or a transparent one; flat colours and ink lines; the long side 2000 px or more if you can.
  A picture in another pose has to be drawn from the front first. One picture from an image model does it: a key in private/.env (docs/ADAPT.md); or by hand in a chat window,
  kirie new {name} {ref} --painter manual --takes 1; or the artist draws it. Then give kirie that picture."""


def faults(f):
    """what makes a master unusable whatever it shows: something touches an edge it must not touch, the figure does not reach the bottom, the background is not flat"""
    a = np.asarray(Image.open(f).convert("RGB").resize((600, int(600 * Image.open(f).height / Image.open(f).width)))).astype(int); bg = np.median(a[:8].reshape(-1, 3), 0); z = np.abs(a - bg).max(-1) > 14; H, W = z.shape; out = []
    if z[:6].any(): out.append("something touches the top edge")
    for n, c in (("left", z[:int(.55 * H), :4]), ("right", z[:int(.55 * H), -4:])):
        if c.mean() > .02: out.append(f"hair or headwear touches the {n} edge")
    b = z[-6:].all(0).mean(); m = z[int(.8 * H):int(.9 * H)].mean()
    if b < .5 * m: out.append("the figure does not reach the bottom edge")
    n = np.flatnonzero(z.any(1))                                                           # cut off inside the picture: the drawing begins with a wide straight edge
    if len(n) and n[0] >= 6 and n[0] < .4 * H and z[n[0]:n[0] + 5].any(0).sum() > 110 and z[n[0] + 1:n[0] + 4].mean(1).max() > .16: out.append("the top is cut off straight")
    if np.abs(a[:8] - bg).max() > 22 or np.abs(a[:int(.5 * H), :6] - bg).max(-1).mean() > 8: out.append("the background is not flat")
    h = np.flatnonzero(z.any(1)); r = h[0] / H
    if r > .2: out.append("the figure is small: more than a fifth of the picture above it is empty")
    return out


def flat(f):
    """a picture as it will be measured: what is see-through in it lies on the plain grey a master has"""
    im = Image.open(f)
    if "A" not in im.getbands() and im.info.get("transparency") is None: return im.convert("RGB")
    a = im.convert("RGBA"); o = Image.new("RGBA", a.size, (200, 200, 200, 255)); o.alpha_composite(a); return o.convert("RGB")


def own(cast, ref):
    """the start without an image model: the user's own picture is the master candidate"""
    im = flat(ref); cast.run.mkdir(parents=True, exist_ok=True); shutil.copy(ref, cast.run / "ref.png"); f = cast.run / "master_0.png"; im.save(f)
    print(OWN.format(name=cast.name, ref=ref)); fl = faults(f); print(f"  master_0: {'; '.join(fl) if fl else 'frame and background are clean'}" + (f"; only {max(im.size)} px on the long side: its lines will be soft" if max(im.size) < 2000 else ""))
    print(f"look at {f}, then: kirie master {cast.name} 0")


def draw(cast, ref, takes=2, notes="", painter=None):
    if painter is None and not choose("master"): return own(cast, ref)
    P = Painter(painter, cast.run, role="master"); cast.run.mkdir(parents=True, exist_ok=True); r = cast.run / "ref.png"      # (no painter: nothing is begun)
    if not r.exists() or r.read_bytes() != open(ref, "rb").read(): shutil.copy(ref, r)
    t = (ROOT / "prompts/master.txt").read_text().format(bg="a light neutral grey (#C8C8C8)", notes=notes).strip()
    if P.draws():                                                                          # a local model that draws from tags: who she is comes from the picture and from `notes`
        if not notes: raise SystemExit("this model draws from tags: describe the character with --notes, for example\n  --notes \"1girl, solo, adult woman, plump, large breasts, light green hair, long wavy twintails, dark purple hair bows, pink eyes, lilac off-shoulder sweater, smirk\"\n(docs/LOCAL.md \"The first drawing\")")
        t = (ROOT / "prompts/master_tags.txt").read_text().format(notes=notes.strip().rstrip(",")).strip()
    def one(i): shutil.copy(P.paint(t, [r], size="4k", aspect="3:4", take=i, label="master"), cast.run / f"master_{i}.png"); print(f"  master_{i}.png", flush=True)
    with ThreadPoolExecutor(4) as ex: list(ex.map(one, range(takes)))
    for i in range(takes): fl = faults(cast.run / f"master_{i}.png"); print(f"  master_{i}: {'; '.join(fl) if fl else 'frame and background are clean'}")
    print(f"look at {cast.run}/master_*.png, then: kirie master {cast.name} N")


SHARP = """
CANVAS LOCK. Return the same canvas as the attached picture: same size, same framing, same scale, every line at exactly the same pixel position. Do not move, rescale, recentre, crop, restyle, correct or beautify anything.

The attached picture was enlarged and is a little soft. Draw it again, stroke for stroke, at full sharpness: the same ink lines with the same swelling and thinning and the same weight, the same flat colours, the same hard-edged black shapes and shadows, the same irregular edges, the same face with the same expression. Nothing is added, nothing left out.
"""


MEND = "Keep this drawing exactly as it is: the same size and framing, every line at the same place, the same black ink, the same flat colours, the same highlights and shadows. Change only this: {what} Nothing else is touched."


def changed(a, b):
    """where two versions of one drawing really differ: a line or an edge that the other does not have within a pixel -> a soft mask"""
    import cv2
    from scipy import ndimage as nd
    g = lambda i: cv2.cvtColor(np.asarray(i.convert("RGB")), cv2.COLOR_RGB2GRAY).astype(np.float32); A, B = g(a), g(b); k = np.ones((3, 3)); z = np.zeros(A.shape, bool)
    for x, y in ((A, B), (B, A)): z |= (y < cv2.erode(x, k) - 24) | (y > cv2.dilate(x, k) + 24)
    lab, n = nd.label(nd.binary_dilation(z, iterations=5)); size = np.bincount(lab[z], minlength=n + 1); m = np.isin(lab, np.flatnonzero(size > 22)) & (lab > 0); m = nd.binary_closing(np.pad(m, 20), iterations=16)[20:-20, 20:-20] | m      # (smaller ones are the same line drawn twice; what is close together is one thing)
    return Image.fromarray((np.clip(cv2.GaussianBlur(nd.binary_dilation(m, iterations=14).astype(np.float32), (0, 0), 2.5), 0, 1) * 255).astype(np.uint8)), float(m.mean())


def mend(cast, f, what, painter=None):
    """one thing in the picked drawing put right, the rest as it is: a mouth in two strokes, a shadow across the neck. Only the places that changed are taken from the answer"""
    P = Painter(painter, cast.run, role="master"); im = Image.open(f).convert("RGB"); t = MEND.format(what=what.strip().rstrip(".") + "."); o = cast.run / "master_mended.png"; m = P.draws(); s = im.resize((1152, round(im.height * 1152 / im.width)), Image.LANCZOS)
    if m:                                                                                  # at home: small, by the model that leaves lines where they are, then enlarged again
        from . import comfy
        g = cast.run / "master_small.png"; s.save(g); F = {k: {**P.spec.get("files", {}).get(k, {}), **m.get("files", {}).get(k, {})} for k in ("klein3", "anima")}
        n = comfy.enlarge(m["url"], comfy.paint(m["url"], "klein3", t, [g], P.spec.get("mp", 1.77), 1, F["klein3"]), {**comfy.FILES["anima"], **F["anima"]}.get("up"), im.size)
    else: n = Image.open(Painter(painter, cast.run).paint(t, [f], size="4k", aspect="3:4", label="master_mend")).convert("RGB").resize(im.size, Image.LANCZOS)
    n.save(cast.run / "cache/master_answer.png")
    z, part = changed(s, n.resize(s.size, Image.LANCZOS)); Image.composite(n, im, z.resize(im.size, Image.BICUBIC)).save(o)
    print(f"  {o.name}: " + ("nothing changed; say it in other words" if not part else f"{part:.2%} of the drawing is new" + (", more than one thing would need: look closely" if part > .12 else "") + f"; compare it with {f.name} before going on")); return o


def sharpen(cast, f, painter=None):
    """A model that keeps an artist's hand best may draw small. Its picture is then drawn again, stroke for stroke, by the painter that keeps lines in place, at the size the cels are painted in."""
    im = flat(f); cast.run.mkdir(parents=True, exist_ok=True); hand = painter is None and not choose("paint")      # (hand: no image model; the picture is taken as it is)
    if not (cast.run / "ref.png").exists(): shutil.copy(f, cast.run / "ref.png")            # (a drawing of the user's own, given without `kirie new`)
    if im.width >= 3300 or hand:
        if hand and im.width < 3300: was = im.size; im = im.resize((3504, round(im.height * 3504 / im.width)), Image.LANCZOS); print(f"  no image model: {was[0]} x {was[1]} enlarged to {im.width} x {im.height} as it is, not drawn again. Its lines are softer than a painted master's; a larger original is better")
        o = Image.open(f); shutil.copy(f, cast.master) if (o.format, o.mode, o.size) == ("PNG", "RGB", im.size) else im.save(cast.master)
        if not hand and Painter(painter, cast.run).spec["kind"] == "comfy":                             # small models need a backdrop that is far from her colours
            from . import comfy
            o, c = comfy.paper(im)
            if c: o.save(cast.master); print(f"  the backdrop was too near her colours: it is {c} now")
        return
    w = 3504; h = round(im.height * w / im.width); soft = cast.run / "master_soft.png"; im.resize((w, h), Image.LANCZOS).save(soft); p = Painter(painter, cast.run).paint(SHARP.strip(), [soft], size="4k", aspect="3:4", label="master_sharp"); o = Image.open(p).convert("RGB"); (o if o.size == (w, h) else o.resize((w, h), Image.LANCZOS)).save(cast.master)
    from .cels import drift
    a, m = np.asarray(Image.open(soft)), np.asarray(Image.open(cast.master)); bg = np.median(a[:40].reshape(-1, 3), 0); d = np.array(drift(np.dstack([a, np.where(np.abs(a.astype(int) - bg).max(-1) > 10, 255, 0).astype(np.uint8)]), m)); print(f"  drawn again at {w} x {h}: lines off by {np.percentile(np.hypot(d[:, 2], d[:, 3]), 80):.1f} px" if len(d) else "  drawn again")
