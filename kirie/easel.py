"""The easel: what a language model draws a cel on. An MCP server with three tools, and nothing else is given to the model: it sees the master only
as pictures, so it cannot trace it with a script.

    look(frame)                  a window of the master as 1000 x 1000 pixels: a pixel in it is a unit of the drawing language
    draw(part, frame, lines)     shapes added, replaced or deleted (draw.py), moved onto the master's own lines, rendered, checked: words first, then one picture
    done(part)                   every gate over the whole part; not done until they pass, or until the model says what it leaves and why

    python -m kirie.easel RUN [--raw] [--order front,..,back] [--log FILE]           serve on stdin and stdout
    python -m kirie.easel RUN --check [PART]                                         the same gates, by hand

Parts are drawn from the front to the back. So all that covers a part is there when its turn comes, and what of it must show is known exactly."""
import argparse, base64, io, json, re, sys, time
import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as nd
from .cast import FEATURES, Cast
from .draw import INK, Layer, Shape, Snap, hexa, lab, parse, reink, rgb
from .ground import ground

cv2.setNumThreads(3)
LIM = dict(found=90.0, false=8.0, colour=98.5, blob=350, miss=30, bare=60, feature=93.0, speck=150, step=12.0, near=.4, border=88.0, stray=5.5, hole=6, skull=1.18)      # shares in percent, lengths and areas in units of the frame


_far = lambda m: cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5)               # how far every pixel is from the marked ones


class Board:
    beside = 5                                                                             # how far beside a part a line of the drawing still counts as one of its own, in units
    def __init__(self, run, order=None, raw=False, dir="draw"):
        self.cast = Cast(run); self.M = np.asarray(Image.open(self.cast.master).convert("RGB")); self.H, self.W = self.M.shape[:2]; self.L = lab(self.M); self.bg = ground(self.M); self.raw = raw; self.dir = self.cast.run / dir; self.dir.mkdir(exist_ok=True)
        self.new = [k for k in self.cast.order if self.cast.parts.get(k, {}).get("new")]; self.order = order or self._order(); self.layers = {}; self.undo = {}; self.refs = {}; self.tops = {}; self.count = dict(draw=0, look=0, done=0)
        g = cv2.cvtColor(self.M, cv2.COLOR_RGB2GRAY); self.empty = self._empty(); self.line, self.ink = self._line(g); self.snap = Snap(self.L, self.ink, self.line)
        for k in self.order:
            if (f := self.dir / f"{k}.txt").exists(): self.layers[k] = Layer(k); self.layers[k].shapes = [parse(l) for l in f.read_text().splitlines() if l.strip()]

    def _order(self):
        """back to front. Brows and lashes that the artist drew over the fringe (kirie found it, or the character file says `over`) are in front of it here"""
        o = [k for k in self.cast.order if not k.endswith("_over")]; up = [k for k in ("lash_up", "lash_shut", "brow") if k in o and "hair_front" in o and (f"{k.replace('shut', 'up')}_over" in self.cast.order or self.cast.parts[k].get("over") == "hair_front")]; o = [k for k in o if k not in up]; i = o.index("hair_front") + 1 if up else 0; return o[:i] + up + o[i:]

    def _empty(self):
        f = 4; m = cv2.resize(self.M, (self.W // f, self.H // f), interpolation=cv2.INTER_AREA); e = np.abs(m.astype(int) - self.bg).max(-1) < 10; l, _ = nd.label(e); t = np.unique(np.r_[l[0], l[:, 0], l[:, -1]]); return cv2.resize(np.isin(l, t[t > 0]).astype(np.uint8), (self.W, self.H), interpolation=cv2.INTER_NEAREST) > 0

    def _line(self, g):
        """how wide the artist's line is, in master pixels, and its colour: what a small closing fills"""
        f = cv2.morphologyEx(g, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))).astype(int) - g > 60; d = cv2.distanceTransform(f.astype(np.uint8), cv2.DIST_L2, 5); r = d[(d > 1) & (d == cv2.dilate(d, np.ones((3, 3))))]; return (float(np.clip(2 * np.median(r), 3, 24)) if len(r) else 9.0), (tuple(np.median(self.M[d > max(1.5, .7 * np.median(r))], 0).astype(float)) if len(r) else INK)

    # -- what the whole figure's easel does otherwise (easel_whole.py)
    def known(self, frame): return None                                                    # where the master shows something, as a mask of the frame. None: everywhere
    def faint(self, frame): return self.ref(frame)                                         # what lies pale under the drawing
    def take(self, line, frame, part): return None                                         # a line that is no shape of its own -> the shapes it stands for

    # -- pictures
    def window(self, frame): x, y, s = frame; return (x, y), s / 1000.0

    def ref(self, frame, n=1000):
        k = (*frame, n)
        if k not in self.refs:
            if len(self.refs) > 40: self.refs.clear()
            self.refs[k] = self._ref(frame, n)
        return self.refs[k]

    def _ref(self, frame, n):
        (x, y), k = self.window(frame); f = n / 1000; T = np.array([[k / f, 0, x + .5 * k / f - .5], [0, k / f, y + .5 * k / f - .5]], np.float32); src = self.M if k <= 1.2 * f else cv2.GaussianBlur(self.M, (0, 0), .42 * k / f); return cv2.warpAffine(src, T, (n, n), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=tuple(float(v) for v in self.bg))

    def mine(self, frame, parts=None, n=1000, back=None, ss=1):
        """what is drawn, laid on each other -> (picture, how much of each pixel is drawn)"""
        at, k = self.window(frame); f = n / 1000; C = np.empty((n, n, 3), np.float32); C[:] = self.bg if back is None else back; A = np.zeros((n, n), np.float32)
        for p in self.order:
            if p in self.layers and (p not in self.new if parts is None else p in parts):
                c, a = self.layers[p].render(at, k / f, (n, n), ss)
                if p == "iris" and "eye_white" in self.layers: e = self.layers["eye_white"].render(at, k / f, (n, n), 1)[1]; c, a = c * e[..., None], a * e      # the rig shows it only inside the white
                C = C * (1 - a[..., None]) + c; A = A + a * (1 - A)
        return C, A

    def alpha(self, part, frame, n=1000):
        if part not in self.layers: return np.zeros((n, n), np.float32)
        key = (part, *frame, n, hash(self.layers[part].text() + (self.layers["eye_white"].text() if part == "iris" and "eye_white" in self.layers else "")))
        if key not in self.tops:
            if len(self.tops) > 60: self.tops.clear()
            at, k = self.window(frame); a = self.layers[part].render(at, k * 1000 / n, (n, n), 1)[1]
            if part == "iris" and "eye_white" in self.layers: a = a * self.layers["eye_white"].render(at, k * 1000 / n, (n, n), 1)[1]      # it shows only inside the white
            self.tops[key] = a
        return self.tops[key]

    def above(self, part): i = self.order.index(part); return [p for p in self.order[i + 1:] if p in self.layers and p not in self.new]

    def hidden(self, part):
        """-> fn(points of the master) -> bool: under something that is drawn already"""
        up = self.above(part)
        if not up: return None
        f = 4; w, h = self.W // f, self.H // f; A = np.zeros((h, w), np.float32)
        for p in up: a = self.layers[p].render((0, 0), f, (w, h), 1)[1]; A = np.maximum(A, a)
        A = nd.binary_erosion(A > .5, iterations=2); return lambda S: A[np.clip((S[:, 1] / f).astype(int), 0, h - 1), np.clip((S[:, 0] / f).astype(int), 0, w - 1)]

    # -- judging, in a frame, in its own units
    @staticmethod
    def thin(a, w):
        """drawn lines: what is darker or lighter than both its sides"""
        g = np.clip(a.astype(np.float32) @ np.array([.3, .59, .11], np.float32), 0, 255).astype(np.uint8); n = int(2 * round(1.6 * w) + 3); e = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n)); return (cv2.subtract(cv2.morphologyEx(g, cv2.MORPH_CLOSE, e), g) > 16) | (cv2.subtract(g, cv2.morphologyEx(g, cv2.MORPH_OPEN, e)) > 16)

    @staticmethod
    def steps(a, t):
        """where two colours meet, as lines one pixel wide: t is how far apart they are (Lab)"""
        q = cv2.GaussianBlur(lab(a.astype(np.float32)).astype(np.float32), (0, 0), 1.6); e = np.zeros(q.shape[:2], bool)
        for i in range(3): e |= cv2.Canny((cv2.Sobel(q[..., i], cv2.CV_32F, 1, 0) * 8).clip(-32000, 32000).astype(np.int16), (cv2.Sobel(q[..., i], cv2.CV_32F, 0, 1) * 8).clip(-32000, 32000).astype(np.int16), t * 5, t * 10, L2gradient=True) > 0
        return e

    def sides(self, part, margin=.08):
        """the frames a small feature is judged in: her left one and her right one, each up close"""
        B = sorted([(s.P[:, 0].min(), s.P[:, 0].max(), s) for s in self.layers[part].shapes if len(s.P)], key=lambda b: b[0]); a, b = B[0][0], max(q[1] for q in B); G = [[B[0]]]
        for q in B[1:]: G[-1].append(q) if q[0] < max(x[1] for x in G[-1]) + .08 * (b - a) else G.append([q])
        o = []
        for g in G[:4]: P = np.vstack([q[2].P for q in g]); u, v = np.maximum(P.min(0), 0), np.minimum(P.max(0), [self.W, self.H]); s = max(float((v - u).max()) * (1 + 2 * margin), 60.0); c = (u + v) / 2; o.append((float(c[0] - s / 2), float(c[1] - s / 2), s))
        return o

    def mouth(self, frame):
        """where her mouth is, from her two irises: kirie makes the mouth itself, so nobody draws it and nobody is asked for it"""
        z = np.zeros((1000, 1000), bool)
        if "iris" not in self.layers or not self.layers["iris"].shapes: return z
        S = self.sides("iris")
        if len(S) != 2: return z
        (ax, ay), (bx, by) = [(x + s / 2, y + s / 2) for x, y, s in S]; d = np.hypot(bx - ax, by - ay); at, k = self.window(frame); yy, xx = np.mgrid[:1000, :1000] * k; X, Y = xx + at[0] - (ax + bx) / 2, yy + at[1] - (ay + by) / 2; c, s = (bx - ax) / d, (by - ay) / d; u, v = X * c + Y * s, -X * s + Y * c
        return (np.abs(u) < .4 * d) & (v > .42 * d) & (v < 1.08 * d) & (v < 1.22 * d - .55 * np.abs(u))

    def judge(self, frame, part=None):
        """-> numbers, and what is wrong with its places. Only where something is drawn (part: only where that part shows)"""
        if (K := self.known(frame)) is not None and not K.any(): return dict(found=0.0, false=0.0, colour=0.0, area=0), []
        R = self.ref(frame).astype(np.float32); C, A = self.mine(frame); k = frame[2] / 1000; w = max(self.line / k, 1.5); z = A > .5
        if part:
            z = self.alpha(part, frame) > .5
            for p in self.above(part): z &= self.alpha(p, frame) < .5
        near = nd.binary_dilation(z, iterations=self.beside) if self.beside else z.copy(); bad = []
        if K is not None: z &= K; near &= K                                                # (a whole figure: below the picture's edge there is nothing to compare with)
        if z.sum() < 50: return dict(found=0.0, false=0.0, colour=0.0, area=0), []
        t = 3.0; r_, m_ = self.thin(R, w), self.thin(C, w); dr, dm = _far(r_), _far(m_); zi = nd.binary_erosion(z, iterations=2) if part else near; miss, extra = r_ & zi & (dm > t), m_ & near & (dr > t)
        if not self.beside: extra &= ~((R.max(-1) < 70) & (C.max(-1) < 70))                 # an outline that runs into something black behind it is no line there, and not wrong
        LR, LC = lab(R), lab(C); d = np.full(z.shape, 1e9, np.float32); sR = cv2.blur(LR, (3, 3)); sC = cv2.blur(LC, (3, 3))
        for dy in (-3, 0, 3):
            for dx in (-3, 0, 3): q = np.roll(sR, (dy, dx), (0, 1)); d = np.minimum(d, np.sqrt(((q - sC) ** 2).sum(-1)))
        off = (d > 9) & z; flat = _far(r_ | m_) > 2.0                                     # between the lines: these have judges of their own, and their soft edges are nobody's colour
        blob = nd.binary_opening(off & (_far(r_ | m_) > 1.0), iterations=2)
        if part in (None, "head") and (lips := self.mouth(frame)).any(): miss &= ~lips; off &= ~lips; blob &= ~lips; r_ = r_ & ~lips
        S = dict(found=round(100 * (1 - miss.sum() / max((r_ & zi).sum(), 1)), 1), false=round(100 * extra.sum() / max((m_ & near).sum(), 1), 1), colour=round(100 * (1 - (off & flat).sum() / max((z & flat).sum(), 1)), 1), area=int(z.sum()))
        for name, m in (("a line is missing", miss), ("your line has none there in the drawing", extra)):
            l, n = nd.label(nd.binary_dilation(m, iterations=2))
            for i, s in enumerate(nd.find_objects(l)):
                q = np.argwhere(m[s] & (l[s] == i + 1))[:, ::-1] + [s[1].start, s[0].start]
                if len(q) < 25: continue
                c = q - q.mean(0); u = np.linalg.svd(c[:: max(1, len(c) // 800)], full_matrices=False)[2][0]; v = c @ u; L = float(np.ptp(v))
                if L < LIM["miss"] * .6: continue
                pts = [q[np.abs(v - np.percentile(v, p)) < max(2, L * .04)].mean(0) for p in ((2, 50, 98) if L < 160 else (2, 26, 50, 74, 98))]; bad.append((L * 6, f"{name}: " + " ".join(f"{x:.0f},{y:.0f}" for x, y in pts) + f" (about {max(1, len(q) / max(L, 1)):.0f} wide)"))
        l, n = nd.label(blob)
        for i, s in enumerate(nd.find_objects(l)):
            q = l[s] == i + 1; a = int(q.sum())
            if a < 60: continue
            yy, xx = np.nonzero(q); w_ = nd.distance_transform_edt(np.pad(q, 1)).max()
            if w_ < 2.2: continue
            cr, cm = np.median(R[s][q], 0), np.median(C[s][q], 0); j = np.argmax(nd.distance_transform_edt(np.pad(q, 1))[1:-1, 1:-1]); y, x = np.unravel_index(j, q.shape); bad.append((a, f"colour: at {x + s[1].start},{y + s[0].start} (x {s[1].start}-{s[1].stop}, y {s[0].start}-{s[0].stop}) the drawing has {hexa(cr)}, yours {hexa(cm)}"))
        if part and self.tile(part):                                                       # small solid shapes: their paint, a step in from its soft edge, and the places where colours meet instead of lines (a lash is thin here and thick there)
            q = nd.binary_erosion(z, iterations=max(2, round(1.6 / k))); q = z if q.sum() < 50 else q; S["colour"] = round(100 * (1 - (off & q).sum() / max(q.sum(), 1)), 1)
            er, em = self.steps(R, LIM["step"]), self.steps(C, LIM["step"]); er_, em_ = self.steps(R, LIM["step"] * .4), self.steps(C, LIM["step"] * .4); tol = max(4.0, LIM["near"] * w); miss, extra = er & zi & (_far(em_) > tol), em & near & (_far(er_) > tol)
            S["found"], S["false"] = round(100 * (1 - miss.sum() / max((er & zi).sum(), 1)), 1), round(100 * extra.sum() / max((em & near).sum(), 1), 1); bad = [b for b in bad if b[1].startswith("colour")]
            for name, m in (("a border of the drawing is not where yours is", miss), ("yours has a border where the drawing has none", extra)):
                l, n = nd.label(nd.binary_dilation(m, iterations=4))
                for i, s in enumerate(nd.find_objects(l)):
                    q = np.argwhere(m[s] & (l[s] == i + 1))[:, ::-1] + [s[1].start, s[0].start]
                    if len(q) > 24: j = int(np.ptp(q[:, 1]) > np.ptp(q[:, 0])); q = q[q[:, j].argsort()]; bad.append((len(q) * 6, f"{name}: " + " ".join(f"{x},{y}" for x, y in q[[0, len(q) // 2, -1]])))
        S["blob"] = max([a for a, t_ in bad if t_.startswith("colour")], default=0); return S, sorted(bad, reverse=True)

    def frame_of(self, part, margin=.04):
        """the square that holds what is drawn of a part"""
        P = np.vstack([s.P for s in self.layers[part].shapes if len(s.P)]); a, b = P.min(0), P.max(0); a, b = np.maximum(a, 0), np.minimum(b, [self.W, self.H]); s = float((b - a).max()) * (1 + 2 * margin); c = (a + b) / 2; return (float(c[0] - s / 2), float(c[1] - s / 2), s)

    def tile(self, part): return bool(self.cast.parts.get(part, {}).get("tile"))

    def passes(self, part, S):
        """the gates' word on a part's numbers"""
        if self.tile(part): return bool(S["colour"] >= LIM["feature"] and S["blob"] <= LIM["speck"] and S["found"] >= LIM["border"] and S["false"] <= LIM["stray"])
        return bool(S["found"] >= LIM["found"] and S["false"] <= LIM["false"] and S["colour"] >= LIM["colour"] and S["blob"] <= LIM["blob"] and S["bare"] <= LIM["bare"])

    def edges(self, part, frame):
        """gate: where the part's outline shows, and where it stops exactly at the edge of what lies on it"""
        if part == "iris": return []                                                       # it is cut by its white, never by what lies on it
        a = self.alpha(part, frame) > .5; e = a & ~nd.binary_erosion(a); up = np.zeros_like(a)
        for p in self.above(part): up |= self.alpha(p, frame) > .5
        rim = nd.binary_dilation(up, iterations=3) & ~nd.binary_erosion(up, iterations=4); m = e & rim; l, n = nd.label(nd.binary_dilation(m, iterations=2)); out = []
        for i, s in enumerate(nd.find_objects(l)):
            q = np.argwhere(m[s] & (l[s] == i + 1))[:, ::-1] + [s[1].start, s[0].start]
            if len(q) > LIM["bare"]: v = np.ptp(q, 0); j = 0 if v[0] > v[1] else 1; q = q[q[:, j].argsort()]; out.append((len(q), f"its edge stops where something else covers it, {q[0][0]},{q[0][1]} to {q[-1][0]},{q[-1][1]}: let it go on underneath by 30 to 80 units, or it opens a gap when she moves"))
        return sorted(out, reverse=True) + (self.skull(frame) if part == "head" else []) + self.ink_gate(part, frame)

    def skull(self, frame):
        """gate: under hair and hat nobody sees how high the head is drawn, but everything on it turns about it. Above the eyes it is taller than from the eyes to the chin"""
        if "iris" not in self.layers or not self.layers["iris"].shapes: return []
        S = self.sides("iris"); e, x, w = np.mean([y + s / 2 for _, y, s in S]), np.mean([x + s / 2 for x, _, s in S]), max(s for *_, s in S); P = np.vstack([s.curve(6.0)[0] for s in self.layers["head"].shapes if s.kind == "fill"]); P = P[np.abs(P[:, 0] - x) < 1.2 * w]
        if not len(P): return []
        top, chin = P[:, 1].min(), P[:, 1].max(); need = e - LIM["skull"] * (chin - e); (_, y0), k = self.window(frame)
        return [] if top <= need + .02 * (chin - e) else [(int((top - need) / k) + 100, f"the skull is too flat: it ends at y {(top - y0) / k:.0f}, and as a round dome it goes on up to about y {(e - 1.3 * (chin - e) - y0) / k:.0f}, wider in step (the hair and the hat lie on it)")]

    def ink_gate(self, part, frame):
        """gate: a cel is closed by its own ink all round, also where it is hidden, for hidden edges come out when she moves; and no line hangs in the air beside the paint"""
        L = self.layers[part]; F = [q for q in L.shapes if q.kind in ("fill", "edge", "ink")]
        if not any(q.kind == "edge" or q.kind == "ink" for q in F) or self.tile(part): return []      # (the parts of an eye have no outline)
        at, k = self.window(frame); w = max(self.line / k, 1.5); ink, paint = Layer("i"), Layer("p"); paint.shapes = [q for q in L.shapes if q.kind == "fill" and not q.blur]; ink.shapes = [*[Shape(q.id, q.kind, q.P, q.corner, q.color, alpha=0.0) for q in paint.shapes], *[q for q in L.shapes if q.kind in ("edge", "ink")]]
        for a, b in zip(ink.shapes, paint.shapes): a.rimw = b.rimw
        P, I = paint.render(at, k, (1000, 1000), 1)[1] > .5, ink.render(at, k, (1000, 1000), 1)[1] > .5; dark = np.zeros_like(P)
        for q in L.shapes:                                                                 # black paint is its own ink
            if q.closed and q.color is not None and np.dot(q.color, (.3, .59, .11)) < 45: one = Layer("d"); one.shapes = [Shape(q.id, "fill", q.P, q.corner, q.color)]; dark |= one.render(at, k, (1000, 1000), 1)[1] > .5
        x, y = np.mgrid[:1000, :1000][::-1] * k; inside = (x + at[0] > 3 * k) & (x + at[0] < self.W - 3 * k) & (y + at[1] > 3 * k) & (y + at[1] < self.H - 3 * k)      # the picture's own edge needs no line
        rim = P & ~nd.binary_erosion(P) & inside; bare = rim & (_far(I | dark) > .5 * w + 3); air = I & (_far(P) > 1.2 * w + 3); out = []
        for name, m, n0 in (("the outline has no ink", bare, 26), ("a line hangs in the air, with no paint under it or beside it", air, 40)):
            l, n = nd.label(nd.binary_dilation(m, iterations=3))
            for i, s in enumerate(nd.find_objects(l)):
                q = np.argwhere(m[s] & (l[s] == i + 1))[:, ::-1] + [s[1].start, s[0].start]
                if len(q) < n0: continue
                j = int(np.ptp(q[:, 1]) > np.ptp(q[:, 0])); q = q[q[:, j].argsort()]; h = q[len(q) // 2]; out.append((len(q), f"{name}: {q[0][0]},{q[0][1]} {h[0]},{h[1]} {q[-1][0]},{q[-1][1]}"))
        return sorted(out, reverse=True)

    def left(self, n=900):
        """what of her nobody has drawn yet: places in master pixels"""
        f = max(self.W, self.H) / n; w, h = int(self.W / f), int(self.H / f); A = np.zeros((h, w), np.float32)
        for p in self.layers: A = np.maximum(A, self.layers[p].render((0, 0), f, (w, h), 1)[1])
        her = cv2.resize((~self.empty).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0; m = nd.binary_opening(her & (A < .5), iterations=1); l, k = nd.label(m); o = []
        for i, s in enumerate(nd.find_objects(l)): a = int((l[s] == i + 1).sum()); a > 12 and o.append((a, [int(v * f) for v in (s[1].start, s[0].start, s[1].stop, s[0].stop)]))
        return round(100 * (1 - m.sum() / max(her.sum(), 1)), 1), sorted(o, reverse=True)[:6]

    # -- the tools
    def alone(self, part, frame):
        """one part with nothing on it, and a blue line where what covers it ends: the hidden places are seen nowhere else"""
        C, _ = self.mine(frame, [part], ss=2); up = np.zeros(C.shape[:2], bool)
        for p in self.above(part): up |= self.alpha(p, frame) > .5
        C[nd.binary_dilation(up) & ~nd.binary_erosion(up)] = (40, 120, 255); return Image.fromarray(C.clip(0, 255).astype(np.uint8))

    def look(self, frame, part=None):
        self.count["look"] += 1
        if part: return f"Your `{part}` alone, frame {self._f(frame)}. Inside the blue line something else lies on it.", self.alone(part, frame)
        im = Image.fromarray(self.ref(frame)); txt = f"The drawing, frame {self._f(frame)}. Its line is about {self.line / (frame[2] / 1000):.1f} units wide here."
        q = np.asarray(im.resize((250, 250), Image.BOX)).reshape(-1, 3).astype(np.float32); keep = np.abs(q - self.bg).max(-1) > 10; pal = self._palette(q[keep]) if keep.sum() > 50 else []; txt += " Its flat colours: " + ", ".join(f"{hexa(c)} {100 * s:.0f}%" for c, s in pal); return txt, im

    @staticmethod
    def _palette(q, n=10):
        k = (q // 12).astype(int) @ [4096, 64, 1]; v, i, c = np.unique(k, return_inverse=True, return_counts=True); o, out = np.argsort(-c), []
        for j in o[:80]:
            m = np.median(q[i == j], 0)
            if all(np.abs(m - p).max() > 14 for p, _ in out): out.append((m, c[j] / len(q)))
            if len(out) >= n: break
        return out

    _f = staticmethod(lambda f: ",".join(f"{v:.0f}" for v in f))

    def draw(self, part, frame, lines, look=True):
        self.count["draw"] += 1; k = frame[2] / 1000; L = self.layers.setdefault(part, Layer(part)); self.undo.setdefault(part, []).append(L.text()); said, moved, new = [], [], []; hid = None if self.raw else self.hidden(part)
        for n, line in enumerate(l.strip() for l in lines.splitlines()):
            if not line or line.startswith(("//", "```")): continue
            try:
                if (got := self.take(line, frame, part)) is not None:
                    for s in got: old = L[s.id]; L.shapes = [s if q is old else q for q in L.shapes] if old is not None else [*L.shapes, s]; new.append(s)
                    continue
                s = parse(line, (frame[0], frame[1], k))
            except (ValueError, IndexError) as e: said.append(f"line {n + 1} not drawn: {e}"); continue
            if isinstance(s, tuple):
                o = L[s[1]]; L.shapes = [q for q in L.shapes if q.id != s[1]]; o is None and said.append(f"there is no `{s[1]}`"); continue
            lost = [i for i in s.on if L[i] is None and i not in [q.id for q in new]]
            if lost: said.append(f"`{s.id}` lies on `{lost[0]}`, which is not drawn: left out"); continue
            if s.color is None: s.color = self._under(s, hid) if s.closed else self.ink
            if not self.raw and part not in self.new and s.kind != "edge" and not s.blur and s.alpha == 1:
                ok, d = self.snap(s, 9 * k, hid); moved.append((s.id, ok, d / k))
            old = L[s.id]; L.shapes = [s if q is old else q for q in L.shapes] if old is not None else [*L.shapes, s]; new.append(s)
        (self.dir / f"{part}.txt").write_text(L.text())
        if part in self.new: return "\n".join([f"{len(new)} drawn, {len(L.shapes)} shapes in `{part}`. The drawing does not show this part: look for yourself.", *said[:8]]), self.picture(frame, part)
        S, bad = self.judge(frame, part); lost = [f"{i} ({100 * o:.0f}%)" for i, o, _ in moved if o < .5]; out = [f"{len(new)} drawn, {len(L.shapes)} shapes in `{part}`."]
        if moved: out.append(f"Moved onto the drawing's own lines: {len(moved) - len(lost)} of {len(moved)}, by {np.mean([d for *_, d in moved]):.1f} units on average." + (f" Found little of these there, so they stay as you put them (right if they are hidden, else look again): {', '.join(lost[:12])}." if lost else ""))
        out += said[:8]; out.append(f"In this frame: {S['found']}% of the drawing's lines found, {S['false']}% of yours are not in it, colour right on {S['colour']}%."); out += [f"- {t}" for _, t in bad[:14]]; len(bad) > 14 and out.append(f"- and {len(bad) - 14} smaller ones"); return "\n".join(out), self.picture(frame, part) if look else None

    def _under(self, s, hid):
        P = s.curve()[0]; a, b = P.min(0), P.max(0); f = max(1.0, float((b - a).max()) / 300); w, h = max(2, int((b[0] - a[0]) / f)), max(2, int((b[1] - a[1]) / f)); m = np.zeros((h, w), np.uint8); cv2.fillPoly(m, [np.round((P - a) / f).astype(np.int32)], 1); yy, xx = np.nonzero(cv2.erode(m, np.ones((3, 3))) if m.sum() > 60 else m); X = np.c_[xx, yy] * f + a; X = X[(X[:, 0] >= 0) & (X[:, 1] >= 0) & (X[:, 0] < self.W - 1) & (X[:, 1] < self.H - 1)]
        if hid is not None and len(X) and (~hid(X)).sum() > 20: X = X[~hid(X)]
        if not len(X): return (200, 200, 200)
        q = self.M[X[:, 1].astype(int), X[:, 0].astype(int)].astype(np.float32); return tuple(self._palette(q, 1)[0][0])

    def picture(self, frame, part=None):
        """what is drawn, the rest of her pale; the drawing's lines that are still missing in magenta"""
        C, A = self.mine(frame, None if part not in self.new else [p for p in self.order if p not in FEATURES or p in ("eye_white", part)], ss=2); R = self.ref(frame).astype(np.float32); o = C * A[..., None] + (255 - (255 - self.faint(frame).astype(np.float32)) * .22) * (1 - A[..., None]); w = max(self.line / (frame[2] / 1000), 1.5); r_, m_ = self.thin(R, w), self.thin(C, w); z = nd.binary_dilation(A > .5, iterations=5); miss = r_ & z & (_far(m_) > 3.0); K = self.known(frame); miss = miss if K is None else miss & K; l, n = nd.label(nd.binary_dilation(miss, iterations=1)); sz = np.bincount(l.ravel()); sz[0] = 0; miss &= sz[l] > 40; o[miss] = (255, 0, 200); return Image.fromarray(o.clip(0, 255).astype(np.uint8))

    def gate(self, part):
        """the part as a whole: tiles, so nothing small is lost in a large one -> (numbers, faults with the frame they are in). A part of which nothing shows has only its edges judged"""
        f = self.frame_of(part); n = max(1, round(f[2] / 1100)); s = f[2] / n; T, B = [], []
        for t in self.sides(part) if self.tile(part) else [(f[0] + i * s, f[1] + j * s, s) for j in range(n) for i in range(n)]:
            S, bad = self.judge(t, part)
            if S["area"] > 200: T.append(S); B += [(a, t, w) for a, w in bad]
        T = T or [dict(found=100.0, false=0.0, colour=100.0, blob=0, area=1)]; a = sum(t["area"] for t in T); S = {k: round(sum(t[k] * t["area"] for t in T) / a, 1) for k in ("found", "false", "colour")}; S["blob"] = max([t["blob"] for t in T], default=0); E = self.raw_edges = self.edges(part, f); S["bare"] = int(sum(n for n, _ in E)); return S, sorted(B, key=lambda b: -b[0]), [(f, w) for _, w in E]

    def done(self, part, leave=""):
        self.count["done"] += 1
        if part not in self.layers or not self.layers[part].shapes: return f"nothing is drawn of `{part}`", None
        i = self.order.index(part)
        if part in self.new: return f"`{part}`: PASSED." + (f" Next: `{self.order[i - 1]}`." if i else ""), None
        if part == "iris" and "eye_white" not in self.layers: return f"`iris` shows only inside `eye_white`: both are judged when the white is there. Next: `{self.order[i - 1]}`.", None
        S, B, E = self.gate(part); ok = self.passes(part, S); also = []
        if part == "eye_white" and "iris" in self.layers: s, b, _ = self.gate("iris"); also = [] if self.passes("iris", s) else [f"`iris`, inside this white: its paint is right on {s['colour']}%, largest wrong patch {s['blob']}.", *[f"- frame {self._f(t)}: {w}" for _, t, w in b[:6]]]; ok = ok and not also
        out = [f"`{part}`: its paint is right on {S['colour']}% (at least {LIM['feature']:.0f}), largest wrong patch {S['blob']} (at most {LIM['speck']}), its borders lie on the drawing's own for {S['found']}% (at least {LIM['border']:.0f}), borders the drawing does not have {S['false']}% (at most {LIM['stray']}).", *also] if self.tile(part) else [f"`{part}`: lines found {S['found']}% (at least {LIM['found']:.0f}), lines that are not in the drawing {S['false']}% (at most {LIM['false']:.0f}), colour right {S['colour']}% (at least {LIM['colour']:.0f}), largest wrong patch {S['blob']} (at most {LIM['blob']}), faulty edge {S['bare']} units (at most {LIM['bare']})."]; out += [f"- frame {self._f(f)}: {w}" for f, w in E[:8]] + [f"- frame {self._f(t)}: {w}" for _, t, w in B[:12 if not ok else 4]]
        nx = self.order[i - 1] if i else None; out.append(("PASSED. " if ok else f"LEFT AS IT IS: {leave} " if leave else "NOT DONE. Mend these, the largest first, then call done again; or call it with `leave` and say why it stays. ") + ((f"Next: `{nx}`." if nx else "That was the last part.") if ok or leave else ""))
        if (ok or leave) and not nx: c, o = self.left(); out.append(f"Drawn by now: {c}% of her." + (" Nobody has drawn: " + "; ".join(f"x {b[0]}-{b[2]} y {b[1]}-{b[3]}" for _, b in o) if o else ""))
        (self.dir / "scores.json").write_text(json.dumps({**(json.loads((self.dir / "scores.json").read_text()) if (self.dir / "scores.json").exists() else {}), part: dict({k: float(v) for k, v in S.items()}, ok=bool(ok), leave=leave)}, indent=1)); return "\n".join(out), self.picture(self.frame_of(part), part)

    def ink_all(self, part):
        """the finished part once more along the master's own ink (`Snap.follow`), so its lines swell and taper as the artist's do. A shape that this makes worse keeps the line it had"""
        import copy
        if part in self.new or part not in self.layers: return
        old = self.layers[part]; S0, B0, _ = self.gate(part); held = set(); hid = self.hidden(part)
        for _ in range(4):
            L = Layer(part); L.shapes = copy.deepcopy(old.shapes); reink(L, self.snap, hid, held); self.layers[part] = L; S, B, _ = self.gate(part); worse = [(a, f, w) for a, f, w in B if w.startswith("colour") and a > max(120, S0["blob"] * .6) and not any(w[:14] == w0[:14] and abs(a - a0) < 60 for a0, _, w0 in B0)]
            if not worse and (self.passes(part, S) or not self.passes(part, S0)): return
            for a, f, w in worse:
                x, y = (float(v) for v in re.search(r"at (\d+),(\d+)", w).groups()); at, k = self.window(f); p = np.array([x * k + at[0], y * k + at[1]])
                for s in old.shapes:
                    if s.kind in ("fill", "ink") and len(s.P) and np.hypot(*(s.curve(6.0)[0] - p).T).min() < max(24 * k, 2.5 * self.line): held.add(s.id)
            if not worse: break
        self.layers[part] = old

    def _whose(self, part, frame, words):
        """a place where a part shows in the wrong colour: if something in front of it has the right one and ends close by, that is what is too short"""
        x, y = (int(v) for v in re.search(r"at (\d+),(\d+)", words).groups()); c = lab(np.array([[rgb(re.search(r"has (#\w+)", words)[1])]], np.float32))[0, 0]
        for p in self.above(part):
            if self.tile(p) or not any(s.color is not None and np.linalg.norm(lab(np.array([[s.color]], np.float32))[0, 0] - c) < 9 for s in self.layers[p].shapes): continue
            if _far(self.alpha(p, frame) > .5)[y, x] < 90: return p                       # of two the one further back: the front one is judged by its own outline
        return part

    def whole(self):
        """gate on the finished figure: what no part is asked for. -> [(size, part, words)]: places of her that nobody drew, and paint where the drawing is empty, each with the part it most likely belongs to"""
        s = float(max(self.W, self.H)); n = 1600; f = ((self.W - s) / 2, (self.H - s) / 2, s); C, A = self.mine(f, None, n); k = s / n; e = np.abs(self._ref(f, n).astype(np.float32) - self.bg).max(-1); w = max(2, int(round(.45 * self.line / k))); out = []; back = [p for p in self.order if p in self.layers and p not in self.new and not self.tile(p)]
        near = {p: _far(cv2.resize(self.alpha(p, f), (n, n)) > .5) for p in back}; K = self.known(f); K = np.ones((n, n), bool) if K is None else cv2.resize(K.astype(np.uint8), (n, n), interpolation=cv2.INTER_NEAREST) > 0
        for name, m in (("nobody has drawn this place of her", (e > 24) & (A < .5) & K), ("there is paint where the drawing is empty", (e < 6) & (A > .5) & K)):
            l, c = nd.label(nd.binary_opening(m, iterations=w))
            for i, z in enumerate(nd.find_objects(l)):
                q = l[z] == i + 1; a = int(q.sum() * k * k / self.line ** 2)
                if a < LIM["hole"]: continue
                touch = [(float(np.percentile(near[p][z][q], 20)), p) for p in back]; best = min(t for t, _ in touch); p = next(p for p in back if near[p][z][q].min() <= max(best, 2) + 5 * self.line / k); b = [(z[1].start) * k + f[0], z[0].start * k + f[1], z[1].stop * k + f[0], z[0].stop * k + f[1]]; m_ = max(b[2] - b[0], b[3] - b[1]); r = max(2.2 * m_, 300.0); fr = ((b[0] + b[2] - r) / 2, (b[1] + b[3] - r) / 2, r); u = [int((b[j] - fr[j % 2]) * 1000 / r) for j in range(4)]
                out.append((a, p, f"frame {self._f(fr)}: {name}: x {u[0]}-{u[2]}, y {u[1]}-{u[3]}"))
        for p in back:                                                                     # patches it passed with that an eye still finds
            for a, f, w in self.gate(p)[1]:
                if w.startswith("colour") and a > LIM["blob"] * .4: q = self._whose(p, f, w); out.append((int(a), q, f"frame {self._f(f)}: {w}" + (f" (that is `{p}` showing: `{q}` should cover it)" if q != p else "")))
        return sorted(out, reverse=True)

    def export(self, cels):
        """the parts as cels where kirie looks for them, and each as an SVG"""
        from .cels import drift, face_box, tile
        [self.ink_all(p) for p in self.order[::-1]]
        cels.mkdir(parents=True, exist_ok=True); headed = lambda: bool(self.cast.opt("face_box")) or (self.cast.run / "face_box.json").exists() or (self.cast.cels / "head.png").exists()      # the face tile is cut by the head
        for p, L in sorted(self.layers.items(), key=lambda q: bool(self.cast.parts.get(q[0], {}).get("tile"))):      # the face tile is found from the head
            if self.cast.parts.get(p, {}).get("tile") and not headed(): print(f"  {p}: no cel yet: the face tile is cut by the head, which is not drawn"); continue
            if self.cast.parts.get(p, {}).get("tile"): b = face_box(self.cast); at, k, size = b[:2], (b[2] - b[0]) / 2048, (2048, 2048)
            else: at, k, size = (0, 0), 1.0, (self.W, self.H)
            c, a = L.render(at, k, size, 2); o = np.dstack([np.where(a[..., None] > 1e-3, c / np.maximum(a[..., None], 1e-3), 0), a * 255]).round().clip(0, 255).astype(np.uint8); Image.fromarray(o, "RGBA").save(cels / f"{p}.png"); (self.dir / f"{p}.svg").write_text(L.svg((self.W, self.H)))
            d = np.array([]) if self.tile(p) else np.array(drift(o, self.M)).reshape(-1, 5); (cels / f"{p}.json").write_text(json.dumps(dict(source=f"{self.dir.name}/{p}.txt", drawn=True, place=dict(regions=len(d), drift=round(float(np.percentile(np.hypot(d[:, 2], d[:, 3]), 80)), 2) if len(d) else None, fitted=False))))      # where it lies on the master is measured, as with a painted cel
        headed() and tile(self.cast)


FRAME = dict(type="array", items=dict(type="number"), minItems=3, maxItems=3, description="x, y, size: a square window, its corner and side in pixels of the drawing")
TOOLS = [dict(name="look", description="See a square window of the drawing as 1000 x 1000 pixels. A pixel in that picture is one unit in `draw` with the same frame. Several looks can be asked for at once. With `part`: your own drawing of that part, with nothing lying on it.", inputSchema=dict(type="object", properties=dict(frame=FRAME, part=dict(type="string")), required=["frame"])),
         dict(name="draw", description="Write shapes of one part, many at a time, in units of the frame (0 to 1000; beyond is allowed). An id used before is replaced. Answers with what is wrong and where, and a picture of the frame: yours in full colour, what is not drawn yet pale, missing lines magenta.",
              inputSchema=dict(type="object", properties=dict(part=dict(type="string"), frame=FRAME, lines=dict(type="string", description="one shape a line"), picture=dict(type="boolean", description="false: words only, for small mends")), required=["part", "frame", "lines"])),
         dict(name="done", description="Judge a part as a whole. It is finished when this says PASSED, or when you call it with `leave`.", inputSchema=dict(type="object", properties=dict(part=dict(type="string"), leave=dict(type="string", description="why the faults that are left should stay")), required=["part"]))]


def sabotage(B, part):
    """break a finished part in the ways a drawer does, one at a time, and see that `done` no longer passes. A gate that was never seen to fail proves nothing"""
    import copy
    keep = B.layers[part]; F0 = B.sides(part) if B.tile(part) else [B.frame_of(part)]; u = max(F0[0][2] / 1000, B.line / 9); pics = lambda: [B.mine(f)[0] for f in F0]; P0 = pics(); W = []
    for s in sorted(keep.shapes, key=lambda s: -np.prod(np.ptp(s.P, 0) + 1) if len(s.P) else 0)[:14]:      # which of the larger shapes show, and how much
        if s.kind == "edge": continue
        L = copy.deepcopy(keep); L.shapes = [q for q in L.shapes if q.id != s.id and s.id not in q.on]; B.layers[part] = L; W.append((int(sum((np.abs(a - b).max(-1) > 12).sum() for a, b in zip(P0, pics()))), s.id))
    B.layers[part] = keep; W = [w for w in sorted(W, reverse=True) if w[0] > 400]; big = keep[max(W, key=lambda w: w[0] * (keep[w[1]].closed + .01))[1]]; rest = [i for a, i in W if i != big.id and a < W[0][0] * .6]; dark = rest[0] if rest else None; edged = any(s.kind == "edge" and s.on[0] == big.id for s in keep.shapes); lines = [s.id for s in keep.shapes if s.kind in ("edge", "ink")]
    def moved(L): L[big.id].P = L[big.id].P + [9 * u, 0]
    def grown(L): q = L[big.id]; c = q.P.mean(0); q.P = c + (q.P - c) * 1.05
    def gone(L): L.shapes = [q for q in L.shapes if q.id != dark and dark not in q.on]
    def tinted(L): L[big.id].color = tuple(np.clip(np.array(big.color) + [26, 26, -6], 0, 255))
    def bare(L): L.shapes = [s for s in L.shapes if not (s.kind == "edge" and s.on[0] == big.id)]
    def thick(L): [setattr(s, "width", [v * 2.2 for v in s.width]) or (s.on and setattr(L[s.on[0]], "rimw", None)) for s in L.shapes if s.id in lines]
    def stray(L): a, b = big.P.min(0), big.P.max(0); L.shapes.append(Shape("x", "ink", [a + (b - a) * .3, a + (b - a) * .7], [False, False], (235, 235, 235) if np.mean(big.color or B.ink) < 60 else B.ink, (), [B.line]))
    def rough(L): r = np.random.default_rng(3); q = L[big.id]; q.P = q.P + r.normal(0, 7 * u, q.P.shape)
    S0, _, E0 = B.gate(part); say = lambda S: " ".join(f"{k} {v:g}" for k, v in S.items()); print(f"{part} as it is: {say(S0)}  {'passes' if B.passes(part, S0) else 'FAILS'}"); n = m = 0
    for f, able in ((moved, 1), (grown, big.closed), (gone, dark), (tinted, 1), (bare, edged), (thick, lines), (stray, 1), (rough, 1)):
        if not able: print(f"  {f.__name__:8} -"); continue
        B.layers[part] = copy.deepcopy(keep); f(B.layers[part]); S, _, E = B.gate(part); ok = not B.passes(part, S); n += ok; m += 1; print(f"  {f.__name__:8} {'caught' if ok else 'MISSED'}  {say(S)}")
    B.layers[part] = keep; print(f"{n} of {m} caught"); return n == m


def serve(make, log=None, tools=TOOLS):
    """MCP over stdin and stdout, by hand: three methods are all it takes. It answers at once and reads the drawing at the first call: a client that has to wait goes on without its tools"""
    B = None
    def pic(im): b = io.BytesIO(); im.save(b, "PNG", optimize=False); return dict(type="image", data=base64.b64encode(b.getvalue()).decode(), mimeType="image/png")
    def call(n, a):
        nonlocal B; B = B or make()
        fr = a.get("frame")
        if hasattr(B, "call") and (r := B.call(n, a)) is not None: return r
        if fr is not None and (len(fr) != 3 or fr[2] < 40): raise ValueError("frame is [x, y, size], size at least 40")
        if (n in ("draw", "done") or a.get("part")) and a["part"] not in B.order: raise ValueError(f"there is no part `{a['part']}`. The parts, front to back: {', '.join(B.order[::-1])}")
        return B.look(fr, a.get("part")) if n == "look" else B.draw(a["part"], fr, a["lines"], a.get("picture", True)) if n == "draw" else B.done(a["part"], a.get("leave", ""))
    for line in sys.stdin:
        try: m = json.loads(line)
        except ValueError: continue
        i, q = m.get("id"), m.get("method")
        if q == "initialize": r = dict(protocolVersion=m["params"].get("protocolVersion", "2025-06-18"), capabilities=dict(tools={}), serverInfo=dict(name="easel", version="1"))
        elif q == "tools/list": r = dict(tools=tools)
        elif q == "tools/call":
            t = time.time(); p = m["params"]
            try: x, im = call(p["name"], p.get("arguments") or {}); r = dict(content=[dict(type="text", text=x), *([pic(im)] if im is not None else [])])
            except Exception as e: x, im = f"{type(e).__name__}: {e}", None; r = dict(content=[dict(type="text", text=x)], isError=True)      # noqa: BLE001
            if log: open(log, "a").write(json.dumps(dict(t=round(t, 1), s=round(time.time() - t, 2), tool=p["name"], args=p.get("arguments"), says=x)) + "\n"); im is not None and im.save(f"{log}.{sum(B.count.values()):03d}.jpg", quality=88)
        elif i is None: continue
        else: r = {}
        print(json.dumps(dict(jsonrpc="2.0", id=i, result=r)), flush=True)


def main():
    ap = argparse.ArgumentParser(prog="kirie.easel", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("run"); ap.add_argument("--raw", action="store_true", help="shapes stay where the model puts them"); ap.add_argument("--order"); ap.add_argument("--log"); ap.add_argument("--dir", default="draw"); ap.add_argument("--check", nargs="?", const="*"); ap.add_argument("--export", action="store_true"); ap.add_argument("--sabotage", metavar="PART"); ap.add_argument("--whole", action="store_true", help="the tall paper of the whole figure (easel_whole.py)"); ap.add_argument("--arms", metavar="SCENE", help="an arm in another pose with its hand (easel_arms.py)")
    a = ap.parse_args(); whole = a.whole and __import__("kirie.easel_whole", fromlist=["Tall"]); mod = __import__("kirie.easel_arms", fromlist=["Raised"]) if a.arms else whole; make = lambda: mod.board(a.run, a.arms, a.dir) if a.arms else whole.Tall(a.run, a.raw, a.dir) if whole else Board(a.run, a.order.split(",")[::-1] if a.order else None, a.raw, a.dir)
    if not (a.sabotage or a.export or a.check): return serve(make, a.log, mod.tools(a.run, a.arms) if a.arms else mod.TOOLS if mod else TOOLS)
    B = make()
    if a.sabotage: sys.exit(0 if (getattr(sys.modules[type(B).__module__], "sabotage", None) if type(B).__module__ != "__main__" and type(B) is not Board else sabotage)(B, a.sabotage) else 1)
    if a.export: B.export(B.cast.cels)
    elif a.check:
        for p in [p for p in B.order[::-1] if p in B.layers] if a.check == "*" else [a.check]: print(B.done(p, "looked at by hand")[0])
    else: raise SystemExit("nothing to do")


if __name__ == "__main__": main()
