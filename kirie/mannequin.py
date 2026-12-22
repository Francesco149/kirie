"""How she goes on below the picture's lower edge: a mannequin, worked out from what is measured on the master and from three things the character file says ([whole] `heads`,
`build`, `wear`). It is what an artist pencils in before the clothes: where soles, knees, crotch, wrists and fingertips are, and the outline of hips, legs, feet, arms and hands. The easel lays it on the empty paper
(easel_whole.py), so a language model never has to invent a proportion, and the gates hold what it drew against the same lines.

The shares come from adult figures (how high the crotch is, how wide a thigh) and from the finished figures of our own runs. [whole] `legs`, `girth`, `hand` in the character file change them.

All places are master pixels."""
import re
import numpy as np
from scipy import ndimage as nd
from .cast import ROOT
from .draw import Layer, Shape, parse

BUILD = [(r"chubby|plump|thick|heavy|soft|full round|broad|voluptuous", 1.22), (r"slim|slender|thin|petite|delicate|lean", .9)]      # words of `build` -> how full she is
# one leg from the crotch (0) to the sole (1): how far its outer and its inner contour lie from the middle of her, in shares of her height. A full thigh that narrows to the knee, the knees a little inward, a calf that swells higher
# outside than inside, an ankle a little over half as wide as the calf. Neither contour is straight anywhere: that is what makes a leg of it and not a pipe
CONTOUR = np.array([[0, .0960, .0040], [.10, .0970, .0045], [.20, .0905, .0075], [.32, .0765, .0125], [.42, .0665, .0165], [.48, .0690, .0170], [.54, .0725, .0150], [.60, .0720, .0135], [.66, .0690, .0145], [.74, .0640, .0200], [.82, .0605, .0265], [.90, .0595, .0285]])
LEG = np.c_[CONTOUR[:, 0], CONTOUR[:, 1] - CONTOUR[:, 2], CONTOUR[:, 1:].mean(1)]             # as width and middle


def runs(row, least=6): e = np.flatnonzero(np.diff(np.r_[0, row.astype(np.int8), 0])); return [(int(a), int(b)) for a, b in zip(e[::2], e[1::2]) if b - a > least]


class Mannequin:
    """marks: {name: (x, y)}; layer: its outlines as shapes; what the gates need as numbers"""
    def __init__(self, head, top, size, body, opts):
        """head: face.json's; top: the highest place of her hair; size: of the master; body: alpha > .5 of what she wears on the master, arms included, no hair"""
        W, H = size; self.cx = cx = float(head["cx"]); R = self.R = float(head["R"]); o = opts; words = f"{o.get('build', '')}".lower(); heads = float(o.get("heads", 6.5)); self.floor = floor = top + heads * (head["chin"] - top); self.tall = T = floor - head["crown"]
        self.girth = g = float(o.get("girth", next((v for w, v in BUILD if re.search(w, words)), 1.0))); share = float(o.get("legs", np.clip(.46 + .055 * (heads - 5.6), .44, .55))); self.crotch = floor - share * T; self.inseam = L = floor - self.crotch
        self.chunky = bool(re.search(r"platform|chunky|boot", o.get("wear", "").lower())); self.lift = (.055 if re.search(r"platform|high heel", o.get("wear", "").lower()) else .012) * L      # a sole's thickness
        s = lambda t: self.crotch + t * L; self.leg = LEG * [1, T * g ** 1, T * g ** .55]; self.knee, self.ankle = s(.44), s(.90) - self.lift; self.foot = (.037 if self.chunky else .029) * T * g ** .3; self.collar = floor - (.72 if self.chunky else .42) * (head["chin"] - head["crown"]); self.hip = float(1.02 * (self.leg[0, 2] + self.leg[0, 1] / 2)); self.hip_y = self.crotch - .10 * L
        # what leaves the picture at its lower edge: an arm on each side, the body between them
        row = runs(body[H - 12]) or [(int(cx - 1.6 * R), int(cx + 1.6 * R))]; gap = lambda x: x; mid = [r for r in row if r[0] < cx < r[1]]; a, b = mid[0] if mid else (cx - R, cx + R); left, right = [r for r in row if r[1] <= a], [r for r in row if r[0] >= b]; self.open = bool(left and right)
        if self.open: aw = (left[0][1] - left[0][0] + right[-1][1] - right[-1][0]) / 2; self.arms = [(left[0][0] + left[0][1]) / 2, (right[-1][0] + right[-1][1]) / 2]; self.waist = (float(a), float(b))
        else: aw = .62 * R * g ** .5; self.arms = [a + aw / 2, b - aw / 2]; self.waist = (float(max(a + aw, cx - self.hip)), float(min(b - aw, cx + self.hip)))      # arm and body are one patch there: an arm's width from its edge
        self.arm_w = float(aw); self.hand = float(o.get("hand", .47)) * (head["chin"] - head["crown"]); self.tips = self.crotch + .11 * L; self.wrist = self.tips - .97 * self.hand; self.wrist_w = .27 * self.hand
        w = np.array([np.ptp(q) if len(q := np.flatnonzero(r)) else 0 for r in body[::8]], float) / 2; ys = np.arange(len(w)) * 8.0; k = (ys > head["chin"] + .25 * R) & (ys < min(head["chin"] + 1.9 * R, H - 20)); d = np.gradient(nd.gaussian_filter1d(w, 6)) / 8; y0 = ys[k][np.argmax(d[k])] if k.any() else head["chin"] + .6 * R; near = (ys > y0) & (d < .35 * max(d[k].max(), 1e-3)) if k.any() else k
        ysh = float(ys[near][0]) if near.any() else y0 + .4 * R; self.shoulder_y = min(ysh, H - .1 * R) + .12 * R; half = float(np.interp(self.shoulder_y, ys, w)); self.shoulders = [cx - half + .30 * R, cx + half - .30 * R]
        out = lambda i: (-1, 1)[i]; self.wrists = [cx + out(i) * max(abs(self.arms[i] - cx), self.width_at(self.wrist) + .16 * self.hand) for i in (0, 1)]
        self.marks = dict(crotch=(cx, self.crotch), hip_r=(cx - self.hip, self.hip_y), hip_l=(cx + self.hip, self.hip_y))
        for i, q in enumerate("rl"):
            f = lambda y: cx + out(i) * float(np.interp((y - self.crotch) / L, self.leg[:, 0], self.leg[:, 2])); self.marks |= {f"shoulder_{q}": (self.shoulders[i], self.shoulder_y), f"elbow_{q}": ((self.shoulders[i] + self.arms[i]) / 2 * .4 + self.arms[i] * .6, (self.shoulder_y + self.wrist) / 2), f"wrist_{q}": (self.wrists[i], self.wrist), f"fingertips_{q}": (self.wrists[i], self.tips), f"knee_{q}": (f(self.knee), self.knee), f"ankle_{q}": (f(self.ankle), self.ankle), f"sole_{q}": (f(self.ankle), floor)}
        self.layer = self._shapes()

    def width_at(self, y): return self.hip * float(np.interp((y - self.hip_y) / (self.crotch - self.hip_y), [-3.2, -1.6, 0, 1], [.74, .86, 1, .99]))

    def _shapes(self):
        L = Layer("guide"); cx, inch = self.cx, self.inseam; w = max(3.0, .010 * self.R); add = lambda id, P, corner=(), col=(150, 175, 215): L.shapes.extend([Shape(id, "fill", P, [i in corner for i in range(len(P))], col), Shape(id + "_e", "edge", [], [], None, (id,), [w])])
        t = self.leg[:, 0]; y = self.crotch + t * inch; y[-1] = self.ankle; W, C = self.leg[:, 1], self.leg[:, 2]
        for i, q in enumerate("rl"):
            s = (-1, 1)[i]; out, inn = np.c_[cx + s * (C + W / 2), y], np.c_[cx + s * np.maximum(C - W / 2, .004 * self.tall), y]; up = [[cx + s * self.hip * .995, self.hip_y], [cx + s * self.hip * .93, self.hip_y - .09 * inch]]
            P = np.vstack([[[cx + s * .02 * self.R, self.hip_y - .05 * inch]], up[::-1], out[1:], inn[::-1]]); add(f"leg_{q}", P, (0, len(up) + len(out) - 1, len(up) + len(out)))
            f, b, k = cx + s * C[-1], self.foot, self.floor - self.lift; c = self.collar; h = k - c; a = .5 * float(np.interp((c - self.crotch) / inch, t, W)) * (1.12 if self.chunky else 1.0); o = s * .16 * b      # a wedge seen from the front: narrow at the collar, broad at the toes, turned out a little
            add(f"foot_{q}", [[f - a, c], [f + a, c], [f + .3 * o + a * 1.10, c + .38 * h], [f + o + b * .93, k - .30 * h], [f + o + b, k], [f + o - b, k], [f + o - b * .93, k - .30 * h], [f + .3 * o - a * 1.10, c + .38 * h]], (0, 1, 4, 5)); add(f"sole_{q}", [[f + o - b, k], [f + o + b, k], [f + o + b, self.floor], [f + o - b, self.floor]], (0, 1, 2, 3))
        hw = [self.width_at(v) for v in np.linspace(self.hip_y - .30 * inch, self.crotch, 6)]; yy = np.linspace(self.hip_y - .30 * inch, self.crotch, 6); add("hips", [*[[cx + a, v] for a, v in zip(hw, yy)], [cx, self.crotch + .01 * inch], *[[cx - a, v] for a, v in zip(hw[::-1], yy[::-1])]], (0, 6, 12))
        T = [parse(l) for l in (ROOT / "prompts/hand.txt").read_text().splitlines() if l.strip()]; k = self.hand / 1000
        for i, q in enumerate("rl"):                                                       # the arm under its sleeve, and the hand as it hangs: thumb to the front, fingers a little bent towards the thigh
            s = (-1, 1)[i]; S, E, Wr = (np.array(self.marks[f"{n}_{q}"]) for n in ("shoulder", "elbow", "wrist")); ta, tb = .30 * self.R * self.girth ** .7, .22 * self.R * self.girth ** .5; ww = self.wrist_w / 2; add(f"arm_{q}", [S + [-ta * .8, -ta * .5], S + [0, -ta], S + [ta * .8, -ta * .5], [E[0] + tb, E[1]], [E[0] + tb * .95, E[1] + .3 * (Wr[1] - E[1])], Wr + [ww, 0], Wr + [-ww, 0], [E[0] - tb * .95, E[1] + .3 * (Wr[1] - E[1])], [E[0] - tb, E[1]]], (5, 6))
            for h in T:
                P = h.P * [-s, 1] * k + Wr if len(h.P) else h.P; L.shapes.append(Shape(f"{h.id}_{q}", h.kind, P, h.corner, h.color, tuple(f"{o}_{q}" for o in h.on), h.width and [v * k * 1.2 for v in h.width], span=h.span))
        return L

    def words(self): return "\n".join(f"  {k} {x:.0f},{y:.0f}" for k, (x, y) in self.marks.items())
