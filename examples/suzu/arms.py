"""Stand-ins to try the arm rig on before anybody has drawn an arm: Suzu's own hanging arms, cut and laid into three poses, and a hand with a cup and a hand with a peace sign made of plain shapes.
    python examples/suzu/arms.py runs/suzu_arms       (a finished whole figure with the [arms], [hands] and [things] of arms.toml beside this file)
Drawn poses replace these files one by one: the format is the contract (docs/CAST.md "Arms in other poses")."""
import json, sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from kirie import arms, whole
from kirie.arms import _unit, rot
from kirie.cast import Cast
from kirie.pose import Arm, ss
from kirie.rig import cel

c = Cast(sys.argv[1] if "/" in sys.argv[1] else f"runs/{sys.argv[1]}"); out = c.run / "arms"; far = whole.parts(c); size = json.loads((c.run / "face.json").read_text())["size"]; cx = json.loads((c.run / "face.json").read_text())["head"]["cx"]


def save(f, a, at, px, **j):
    ys, xs = np.nonzero(a[..., 3] > 2); x0, y0 = xs.min(), ys.min(); f = out / f; f.parent.mkdir(parents=True, exist_ok=True); Image.fromarray(a[y0:ys.max() + 1, x0:xs.max() + 1]).save(f)
    f.with_suffix(".json").write_text(json.dumps(dict(at=[round(float(at[0] + x0 * px), 2), round(float(at[1] + y0 * px), 2)], px=px, **{k: np.round(v, 4).tolist() if not isinstance(v, str) else v for k, v in j.items()}), indent=1))


def lay(a, box, P0, P1, Q0, Q1, to):
    """a cel with the bone P0 > P1 laid on Q0 > Q1, on a sheet with its corner at `to`, 1 px = 1 master pixel: turned, and seen shorter as arms.pull does it: only the middle of a sleeve gives, both joints stay round"""
    p = a.astype(np.float32); p[..., :3] *= p[..., 3:] / 255; q = box[2]; L, k = np.hypot(*np.subtract(P1, P0)), np.hypot(*np.subtract(Q1, Q0)) / np.hypot(*np.subtract(P1, P0)); u, v = _unit(np.subtract(P1, P0)), _unit(np.subtract(Q1, Q0)); yy, xx = np.mgrid[:to[3], :to[2]].astype(float); X, Y = xx + to[0] - Q0[0], yy + to[1] - Q0[1]; t, n = X * v[0] + Y * v[1], -X * v[1] + Y * v[0]
    s = np.linspace(-2 * L, 3 * L, 5000); t = np.interp(t, s + (k - 1) * L * np.clip((s / L - .12) / .66, 0, 1), s); x, y = ((P0[0] + t * u[0] - n * u[1] - box[0]) / q).astype(np.float32), ((P0[1] + t * u[1] + n * u[0] - box[1]) / q).astype(np.float32)
    o = cv2.remap(p, x, y, cv2.INTER_CUBIC).clip(0, 255); al = o[..., 3:]; return np.dstack([np.where(al > .5, o[..., :3] * 255 / np.maximum(al, .5), 0), al]).round().clip(0, 255).astype(np.uint8)


def own(q):
    """a hanging arm without its hand, and that hand going on under the cuff"""
    s, box = far[q]; a = cel(s, q); A = Arm(a[..., 3], box, -1 if q == "arm_r" else 1, cx, {k: np.array(v) * size for k, v in s.parts[q].get("joints", {}).items()}); r = box[2]; W = (A.Wr - box[:2]) / r; u = _unit(A.Wr - A.E); yy, xx = np.mgrid[:a.shape[0], :a.shape[1]]; t = (xx - W[0]) * u[0] + (yy - W[1]) * u[1]; rgb = a[..., :3].astype(int)
    skin = (a[..., 3] > 200) & (rgb[..., 0] > 200) & (rgb[..., 0] - rgb[..., 2] > 30) & (rgb[..., 1] > 90) & (np.abs(t) < 900); lab, n = nd.label(nd.binary_opening(skin, iterations=3)); skin = lab == 1 + np.argmax(nd.sum(skin, lab, range(1, n + 1))); cols = np.flatnonzero(skin.any(0)); top = skin.argmax(0); k = cols[len(cols) // 5: -len(cols) // 5]; k = k[top[k] < np.percentile(top[k], 60)]; line = np.polyval(np.polyfit(k, top[k], 1), np.arange(a.shape[1]))      # where the skin comes out of the cuff
    y = yy - line[None]; sleeve = a.copy(); sleeve[y > 0] = 0; hand = a.copy(); hand[y < 14] = 0; i = np.arange(a.shape[1])
    for d in range(120): j, src = (np.clip(np.round(line + v).astype(int), 0, len(a) - 1) for v in (14 - d, 16)); hand[j, i] = a[src, i]       # its skin and its two lines go on
    return A, box, sleeve, hand, np.array([W[0], line[int(W[0])]]) * r + box[:2]


def pose(name, q, S, E, W):
    A, box, sleeve, hand, Wr = own(q); up, fo, e, r = arms.cut(sleeve, box, A.S, A.E, Wr); lo = np.min([S, E, W], 0) - 750; hi = np.max([S, E, W], 0) + 750; to = (*lo, *(hi - lo).astype(int)); save(f"{name}/upper.png", lay(up, box, A.S, e, S, E, to), lo, 1.0, S=S, E=E); save(f"{name}/fore.png", lay(fo, box, e, Wr, E, W, to), lo, 1.0, E=E, W=W); print(name, "elbow", round(r), "bones", round(np.hypot(*np.subtract(E, S))), round(np.hypot(*np.subtract(W, E))), "hanging", round(np.hypot(*(e - A.S))), round(np.hypot(*(Wr - e))))


class Ink:
    """plain shapes with her line round them, on a sheet of its own; places are master pixels from its middle, y down"""
    def __init__(self, w, h, lw): self.w, self.h, self.lw = w, h, lw; self.a = np.zeros((h, w, 4), np.float32)
    def mask(self, *strokes):
        """each stroke: points and a radius for each: a chain of round pieces"""
        yy, xx = np.mgrid[:self.h, :self.w]; X, Y = xx - self.w / 2 + .5, yy - self.h / 2 + .5; d = np.full((self.h, self.w), 1e9)
        for P, r in strokes:
            for (a, b), (r0, r1) in zip(zip(P, P[1:]), zip(r, r[1:])): a, b = np.array(a, float), np.array(b, float); v = b - a; t = np.clip(((X - a[0]) * v[0] + (Y - a[1]) * v[1]) / max(v @ v, 1e-9), 0, 1); d = np.minimum(d, np.hypot(X - a[0] - t * v[0], Y - a[1] - t * v[1]) - (r0 + (r1 - r0) * t))
        return d                                                                         # below 0 inside
    def poly(self, P):
        m = np.zeros((self.h, self.w), np.uint8); cv2.fillPoly(m, [np.round((np.array(P) + [self.w / 2, self.h / 2]) * 16).astype(np.int32)], 1, shift=4); return nd.distance_transform_edt(m == 0) - nd.distance_transform_edt(m)
    def lay(self, cov, rgb): cov = np.clip(cov, 0, 1)[..., None]; self.a = np.dstack([np.broadcast_to(np.array(rgb, np.float32), (self.h, self.w, 3)) * cov, 255 * cov]) + self.a * (1 - cov)
    def shape(self, d, fill, shade=None, opacity=1.0, lw=None):
        lw = lw or self.lw; self.lay(np.clip(.5 - d, 0, 1), (4, 4, 6)) if opacity == 1 else self.lay(np.clip(.5 - d, 0, 1) * np.clip(.5 + d + lw, 0, 1), (4, 4, 6)); i = np.clip(.5 - d - lw, 0, 1); self.lay(i * opacity, fill)
        if shade: rgb, (dx, dy) = shade; self.lay(i * np.clip(.5 + nd.shift(d, (dy, dx), order=1, mode="nearest"), 0, 1), rgb)
    def out(self): al = self.a[..., 3:]; return np.dstack([np.where(al > .5, self.a[..., :3] * 255 / np.maximum(al, .5), 0), al]).round().clip(0, 255).astype(np.uint8)


def make():
    A, box, _, hand, Wr = own("arm_r"); sk = arms.skin(hand); dark = sk * [.93, .70, .68]; lw = arms.ink_width(cel(far["arm_r"][0], "arm_r")) * box[2]; nail = (38, 33, 40); print("skin", sk, "line", round(lw, 1))
    S, L = A.S, np.hypot(*(A.E - A.S)); pose("hold", "arm_r", S, S + rot([0, .97 * L], 16), S + rot([0, .97 * L], 16) + rot([0, -1090], 37))
    pose("hip", "arm_r", S, S + rot([0, .92 * L], 40), S + rot([0, .92 * L], 40) + rot([0, 1040], -39))
    B = own("arm_l")[0]; e = B.S + rot([0, .97 * L], -50); pose("raised", "arm_l", B.S, e, e + rot([0, -1190], -6))
    save("hands/rest/palm.png", hand, box[:2], box[2], W=Wr, dir=_unit(Wr - A.E), width=370., side="r")
    fine = .55 * lw
    def finger(I, P, r, end=True):
        I.shape(I.mask((P, r)), sk, (dark, (0, -.45 * r[0])), lw=fine if end else lw)
        if end: a, b = np.array(P[-2], float), np.array(P[-1], float); u = (b - a) / np.hypot(*(b - a)); I.shape(I.mask(([b - 14 * u, b + 16 * u], [.55 * r[-1], .5 * r[-1]])), nail, lw=1)
    # a fist round a cup, the forearm coming from below. The thumb is behind the cup
    I = Ink(1200, 1400, lw); I.shape(I.mask(([(0, 40), (0, 0), (-8, -150), (0, -300)], [140, 140, 165, 150]), ([(60, -330), (150, -430)], [62, 48])), sk, (dark, (60, 0))); G = dict(W=[0., 0.], dir=[0., -1.], width=330., side="r", grip=[190., -255.], axis=[0., -1.]); save("hands/grip/palm.png", I.out(), (-600, -700), 1.0, **G)
    I = Ink(1200, 1400, lw)
    F = [([(-70, y + 8), (40, y - 14), (170, y - 12), (250 + (0, 26, 34, 14)[k], y + 8)], [50, 56, 53, 46]) for k, y in enumerate((-118, -204, -292, -378))]; I.shape(I.mask(*[(P, [v + .4 * lw for v in r]) for P, r in F]), sk)
    for P, r in F: finger(I, P, r)
    I.lay(np.clip(.5 - I.mask(([(-84, -104), (-92, -392)], [32, 30])), 0, 1), sk); save("hands/grip/fingers.png", I.out(), (-600, -700), 1.0)
    # a peace sign, the back of the hand to us
    I = Ink(1200, 1600, lw); finger(I, [(-50, -290), (-92, -480), (-128, -690)], [54, 52, 43], False); finger(I, [(45, -290), (75, -480), (112, -700)], [54, 53, 43], False); I.shape(I.mask(([(0, 40), (0, 0), (0, -140), (0, -250)], [138, 138, 160, 158])), sk, (dark, (45, 0)))
    for P in ([(92, -300), (120, -215)], [(160, -265), (165, -190)]): I.shape(I.mask((P, [50, 46])), sk, (dark, (0, -16)), lw=fine)
    I.lay(np.clip(.5 - I.mask(([(-50, -330), (-40, -260)], [36, 60]), ([(45, -330), (40, -260)], [36, 60])), 0, 1), sk); I.shape(I.mask(([(-120, -110), (-60, -205), (50, -250)], [56, 52, 44])), sk, (dark, (0, -16)), lw=fine); save("hands/peace/palm.png", I.out(), (-600, -800), 1.0, W=[0., 0.], dir=[0., -1.], width=320., side="r")
    # a cup of bubble tea
    I = Ink(900, 1500, lw); wall = lambda t: 175 - 42 * t; body = [(-wall(0), -260), (wall(0), -260), (wall(1), 300), (-wall(1), 300)]; round_ = lambda P, r: I.poly(P) - r
    I.shape(I.mask(([(40, -240), (118, -690)], [27, 27])), (184, 88, 170), ((140, 60, 130), (-16, 0))); I.shape(round_(body, 14), (236, 240, 240)); tea = [(-wall(.18) + 16, -160), (wall(.18) - 16, -160), (wall(1) - 14, 290), (-wall(1) + 14, 290)]; I.lay(np.clip(.5 - round_(tea, 6), 0, 1), (222, 178, 138)); I.lay(np.clip(.5 - round_([(60, -160), (wall(.18) - 16, -160), (wall(1) - 14, 290), (70, 290)], 6), 0, 1), (200, 150, 112)); rng = np.random.default_rng(5)
    for y in (262, 214, 168):
        for x in np.arange(-105, 106, 52) + rng.uniform(-9, 9): I.lay(np.clip(.5 - I.mask(([(x, y), (x, y + 1)], [21, 21])), 0, 1), (52, 30, 34)); I.lay(np.clip(.5 - I.mask(([(x - 6, y - 7), (x - 5, y - 7)], [5, 5])), 0, 1), (150, 110, 110))
    I.lay(np.clip(.5 - I.mask(([(-118, -130), (-98, 120)], [10, 8])), 0, 1), (255, 246, 236)); I.shape(I.mask(([(-172, -268), (172, -268)], [30, 30])), (246, 246, 250), ((206, 200, 218), (0, -26))); save("things/cup.png", I.out(), (-450, -750), 1.0, grip=[0., 20.], axis=[0., -1.])


make()
