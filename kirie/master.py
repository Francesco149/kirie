"""The master: one neutral front view redrawn from the reference. Everything after it is measured against it, so this is the
one place where a person (or your agent) should look hard before going on."""
import shutil
import numpy as np
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
from .cast import ROOT
from .painter import Painter


def faults(f):
    """what makes a master unusable whatever it shows: something touches an edge it must not touch, the figure does not reach the bottom, the background is not flat"""
    a = np.asarray(Image.open(f).convert("RGB").resize((600, int(600 * Image.open(f).height / Image.open(f).width)))).astype(int); bg = np.median(a[:8].reshape(-1, 3), 0); z = np.abs(a - bg).max(-1) > 14; H, W = z.shape; out = []
    if z[:6].any(): out.append("something touches the top edge")
    for n, c in (("left", z[:int(.55 * H), :4]), ("right", z[:int(.55 * H), -4:])):
        if c.mean() > .02: out.append(f"hair or headwear touches the {n} edge")
    b = z[-6:].all(0).mean(); m = z[int(.8 * H):int(.9 * H)].mean()
    if b < .5 * m: out.append("the figure does not reach the bottom edge")
    if np.abs(a[:8] - bg).max() > 22 or np.abs(a[:int(.5 * H), :6] - bg).max(-1).mean() > 8: out.append("the background is not flat")
    h = np.flatnonzero(z.any(1)); r = h[0] / H
    if r > .2: out.append("the figure is small: more than a fifth of the picture above it is empty")
    return out


def draw(cast, ref, takes=2, notes="", painter=None):
    P = Painter(painter, cast.run, role="master"); cast.run.mkdir(parents=True, exist_ok=True); r = cast.run / "ref.png"      # (no painter: nothing is begun)
    if not r.exists() or r.read_bytes() != open(ref, "rb").read(): shutil.copy(ref, r)
    t = (ROOT / "prompts/master.txt").read_text().format(bg="a light neutral grey (#C8C8C8)", notes=notes).strip()
    def one(i): shutil.copy(P.paint(t, [r], size="4k", aspect="3:4", take=i, label="master"), cast.run / f"master_{i}.png"); print(f"  master_{i}.png", flush=True)
    with ThreadPoolExecutor(4) as ex: list(ex.map(one, range(takes)))
    for i in range(takes): fl = faults(cast.run / f"master_{i}.png"); print(f"  master_{i}: {'; '.join(fl) if fl else 'frame and background are clean'}")
    print(f"look at {cast.run}/master_*.png, then: kirie master {cast.name} N")


SHARP = """
CANVAS LOCK. Return the same canvas as the attached picture: same size, same framing, same scale, every line at exactly the same pixel position. Do not move, rescale, recentre, crop, restyle, correct or beautify anything.

The attached picture was enlarged and is a little soft. Draw it again, stroke for stroke, at full sharpness: the same ink lines with the same swelling and thinning and the same weight, the same flat colours, the same hard-edged black shapes and shadows, the same irregular edges, the same face with the same expression. Nothing is added, nothing left out.
"""


def sharpen(cast, f, painter=None):
    """A model that keeps an artist's hand best may draw small. Its picture is then drawn again, stroke for stroke, by the painter that keeps lines in place, at the size the cels are painted in."""
    im = Image.open(f).convert("RGB")
    if im.width >= 3300: shutil.copy(f, cast.master); return
    w = 3504; h = round(im.height * w / im.width); soft = cast.run / "master_soft.png"; im.resize((w, h), Image.LANCZOS).save(soft); p = Painter(painter, cast.run).paint(SHARP.strip(), [soft], size="4k", aspect="3:4", label="master_sharp"); o = Image.open(p).convert("RGB"); (o if o.size == (w, h) else o.resize((w, h), Image.LANCZOS)).save(cast.master)
    from .cels import drift
    a, m = np.asarray(Image.open(soft)), np.asarray(Image.open(cast.master)); bg = np.median(a[:40].reshape(-1, 3), 0); d = np.array(drift(np.dstack([a, np.where(np.abs(a.astype(int) - bg).max(-1) > 10, 255, 0).astype(np.uint8)]), m)); print(f"  drawn again at {w} x {h}: lines off by {np.percentile(np.hypot(d[:, 2], d[:, 3]), 80):.1f} px" if len(d) else "  drawn again")
