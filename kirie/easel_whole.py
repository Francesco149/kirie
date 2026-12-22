"""The whole figure drawn by a language model: the easel with tall paper. The master lies at its top; below its lower edge the paper is empty, but for a mannequin worked out from her measures
(mannequin.py). Torso, arms, legs and what else the character file has under [body] and [legs] are parts of their own here, drawn from the front to the back like the rest.

What the master shows of them is judged as ever. What nobody has drawn before cannot be compared with anything, so it has gates of its own (`Tall.extra`):

    join         every line and every border of colour that leaves the master's lower edge goes on below it: same place, same direction, same colours on both sides
    proportion   soles, fingertips, crotch and the width of the limbs are where the mannequin has them, both sides are alike, and what lies under something reaches far enough up under it
    ink          the outline is as heavy as the master's; no large place without any form in it, no scribble
    palette      the colours are the master's own, or named in the character file ([whole] colours)
    hand         a palm, a thumb and four fingers, each a shape of its own, slim, none twice, and the hand of the right size

    python -m kirie.easel_whole RUN [--by ..] [--by2 ..] [--only PART,..]            all of it (`kirie draw NAME --whole`)
    python -m kirie.easel RUN --whole --dir draw/whole --check [PART]                these gates, by hand (--sabotage PART breaks a finished part)

Places are pixels of the paper: the master's, moved right by a margin (`Tall.ox`), for a figure may be wider than its picture."""
import argparse, copy, fnmatch, json, re, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from . import easel
from .cast import ROOT, Cast
from .draw import Layer, Shape, Snap, hexa, lab, parse, rgb
from .easel import Board, _far
from .ground import ground
from .mannequin import Mannequin, runs

LIM = dict(join=88.0, seam=4.0, sole=.022, level=.012, crotch=.07, tips=.17, pair=.12, wide=(.78, 1.40), foot=(.70, 1.75), under=.12, line=(.70, 1.45), inner=(.45, 1.35), swell=1.75, plain=1.7, dense=1.7, strokes=1.25, colour=15.0, foreign=1.0, hand=(.80, 1.25), slim=2.0, knee=(.45, .74), calf=1.03, ankle=.74, swell_in=.0020, light=14.0, broad=.24, marks=3, taper=.92, knuckles=2)
DIGITS = ("thumb", "index", "middle", "ring", "pinky")


def shifted(s, d):
    s.P = s.P + d if len(s.P) else s.P
    if s.to: s.to = (s.to[0], tuple(np.add(s.to[1], d)), tuple(np.add(s.to[2], d)))
    return s


class Painted(Layer):
    """a part that an image model painted, on the easel as something that covers and shows: it has no shapes, only its picture"""
    def __init__(self, name, f, at, px):
        super().__init__(name); a = np.asarray(Image.open(f).convert("RGBA")).astype(np.float32); a[..., :3] *= a[..., 3:] / 255; self.a, self.at, self.px, self.key = a, np.array(at, float), px, f"{f} {f.stat().st_mtime_ns}"
    def text(self): return self.key
    def _render(self, at, scale, size, ss):
        k = scale / self.px; T = np.float32([[k, 0, (at[0] - self.at[0]) / self.px + .5 * k - .5], [0, k, (at[1] - self.at[1]) / self.px + .5 * k - .5]]); o = cv2.warpAffine(self.a if k < 1.2 else cv2.GaussianBlur(self.a, (0, 0), .42 * k), T, tuple(size), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP); return o[..., :3], o[..., 3] / 255


def sheets(cast):
    """the parts of the whole figure as the character file has them, back to front: {part: its sheet}"""
    B, L = Cast(cast.run, "body"), Cast(cast.run, "legs"); o = {**{k: L for k in L.first}, **{k: B for k in B.first}}; return dict(sorted(o.items(), key=lambda q: q[1].parts[q[0]].get("behind") != "legs"))


class Tall(Board):
    def __init__(self, run, raw=False, dir="draw/whole"):
        self.cast = c = Cast(run); M = np.asarray(Image.open(c.master).convert("RGB")); self.H0, self.W0 = M.shape[:2]; self.bg = bg = ground(M); self.raw = raw; self.dir = c.run / dir; self.dir.mkdir(exist_ok=True, parents=True)
        self.layers, self.undo, self.refs, self.tops, self.count, self.new = {}, {}, {}, {}, dict(draw=0, look=0, done=0), []; self.mine_ = sheets(c); self.ox = ox = round(.1 * self.W0); front = Board._order(self)
        read = lambda f, d=(0, 0): [shifted(parse(l), np.array(d, float)) for l in f.read_text().splitlines() if l.strip()]
        self.new = [k for k in c.order if c.parts.get(k, {}).get("new")]; self.upper = Layer("upper"); self.drawn = (c.run / "draw/body.txt").exists(); self.upper.shapes = read(c.run / "draw/body.txt", (ox, 0)) if self.drawn else []; c.parts = {**{k: p for k, p in c.parts.items() if k != "body"}, **{k: s.parts[k] for k, s in self.mine_.items()}}; i = front.index("body"); self.order = front[:i] + list(self.mine_) + front[i + 1:]
        h = json.loads((c.run / "face.json").read_text())["head"]; col = np.abs(M[:, int(h["cx"] - .5 * h["R"]):int(h["cx"] + .5 * h["R"])].astype(int) - bg).max(-1) > 24; top = int(np.flatnonzero(col.mean(1) > .5)[0]); up = self.upper if self.drawn else Painted("upper", c.cels / "body.png", (ox, 0), 1.0)
        a = up.render((ox, 0), 4, (self.W0 // 4, self.H0 // 4), 1)[1] > .5; self.man = Mannequin(h, top, (self.W0, self.H0), cv2.resize(a.astype(np.uint8), (self.W0, self.H0), interpolation=cv2.INTER_NEAREST) > 0, c.opt("whole", {})); self.guide = Layer("guide"); self.guide.shapes = [shifted(copy.deepcopy(s), (ox, 0)) for s in self.man.layer.shapes]
        self.W, self.H = self.W0 + 2 * ox, int(self.man.floor + .02 * self.man.tall); self.M = M; self.line, self.ink = self._line(cv2.cvtColor(M, cv2.COLOR_RGB2GRAY)); self.M = np.empty((self.H, self.W, 3), np.uint8); self.M[:] = np.round(bg).astype(np.uint8); self.M[:self.H0, ox:ox + self.W0] = M; self.empty = self._empty(); self.snap = Snap(lab(self.M[:self.H0]), self.ink, self.line)
        q = M[::6, ::6].reshape(-1, 3).astype(np.float32); self.colours = [c_ for c_, s in self._palette(q[np.abs(q - bg).max(-1) > 10], 40) if s > 3e-4]; self.named = [np.array(rgb(v), float) for v in c.opt("whole", {}).get("colours", [])]
        self.inner = float(np.median(W)) if len(W := self._rims(self.upper, .5 * self.H0, self.H0 - 60, inner=True)) else self.line; self.outline = float(np.median(W)) if len(W := self._rims(self.upper, 0, self.H0 - 60)) else 1.5 * self.line      # the ink round a form is heavier than the lines on it
        self.design = Layer("design"); f = self.dir / "design.txt"; self.design.shapes = read(f) if f.exists() else []
        for k in self.order:
            f, d = (self.dir / f"{k}.txt", (0, 0)) if k in self.mine_ else (c.run / f"draw/{k}.txt", (ox, 0))
            if f.exists(): self.layers[k] = Layer(k); self.layers[k].shapes = read(f, d)
            elif k not in self.mine_ and (f := c.cels / f"{k}.png").exists():              # an upper body that was painted
                if c.parts[k].get("tile"): from .cels import face_box; b = face_box(c); self.layers[k] = Painted(k, f, (b[0] + ox, b[1]), (b[2] - b[0]) / Image.open(f).width)
                else: self.layers[k] = Painted(k, f, (ox, 0), 1.0)

    def _rims(self, L, y0, y1, k=4, inner=False):
        """how wide the ink is round the whole of a drawing between two heights, one number every six pixels: its outline alone, not the lines and the rims inside it. inner: those alone"""
        a = np.pad(L.render((0, 0), k, (self.W // k, self.H // k), 1)[1] > .5, 1); d = nd.distance_transform_edt(a)[1:-1, 1:-1] * k; W = [np.zeros(0)]
        for s in L.shapes:
            if s.kind == "edge" and s.on and (b := L[s.on[0]]) is not None: P, w = L.rim(s, b, 6.0)
            elif s.kind == "ink" and len(s.P) > 1: P, u = s.curve(6.0); w = s.widths(u)
            else: continue
            z = (P[:, 1] > y0) & (P[:, 1] < y1) & (P[:, 0] > 0) & (P[:, 0] < self.W - k); P, w = P[z], w[z]; near = d[np.minimum(P[:, 1] / k, d.shape[0] - 1).astype(int), (P[:, 0] / k).astype(int)] < .75 * w + k; W.append(w[~near] if inner else w[near])
        return np.concatenate(W)

    # -- the paper
    def known(self, frame):
        (x, y), k = self.window(frame); m = 2.5 * self.line; v, u = np.arange(1000) * k + y, np.arange(1000) * k + x; return (v < self.H0 - m)[:, None] & (v >= 0)[:, None] & ((u > self.ox + (m if self.ox else 0)) & (u < self.ox + self.W0 - m))[None]

    def hidden(self, part):
        up = super().hidden(part); e = self.H0 - 1.2 * self.line; f = lambda S: (S[:, 1] > e) | (S[:, 0] < self.ox + 2) | (S[:, 0] > self.ox + self.W0 - 2); return (lambda S: f(S) | up(S)) if up else f

    def paper(self, frame, n=1000, guide=True, parts=None):
        """the master, and below its edge what is drawn by now, else the design, else the empty paper with the mannequin"""
        at, k = self.window(frame); k = k * 1000 / n; o = self._ref(frame, n).astype(np.float32); y = np.arange(n) * k + at[1]; x = np.arange(n) * k + at[0]; low = (y >= self.H0 - k)[:, None] | ((x < self.ox) | (x >= self.ox + self.W0))[None]
        if low.any():
            c, a = self.design.render(at, k, (n, n), 2) if self.design.shapes and any(p not in self.layers for p in self.mine_) else (0, np.zeros((n, n), np.float32)); q = o * (1 - a[..., None]) + c; d, A = self.mine(frame, parts, n, q, 2); o = np.where(low[..., None], d, o)
            if guide: g = Layer("g"); g.shapes = [Shape(s.id, s.kind, s.P, s.corner, (40, 120, 255), s.on, s.width and [max(1.6 * k, .5 * v) for v in s.width], alpha=0.0 if s.closed else 1.0, span=s.span) for s in self.guide.shapes]; c, a = g.render(at, k, (n, n), 1); a = a * np.where(low, 1.0, 0.0) * (1 - .55 * (A > .5)); o = o * (1 - a[..., None]) + np.array((40, 120, 255)) * a[..., None]
        return o.clip(0, 255).astype(np.uint8)

    def faint(self, frame): return self.paper(frame)

    def marks(self, frame):
        (x, y), k = self.window(frame); m = {n: ((p[0] + self.ox - x) / k, (p[1] - y) / k) for n, p in self.man.marks.items()}; t = [f"{n} {u:.0f},{v:.0f}" for n, (u, v) in m.items() if -20 < u < 1020 and -20 < v < 1020]; e = (self.H0 - y) / k; return (f" The drawing's lower edge is at y {e:.0f}." if 0 < e < 1000 else "") + (" Mannequin: " + ", ".join(t) + "." if t else "")

    def list_(self, L, frame, most=90):
        (x, y), k = self.window(frame); o = []
        for s in L.shapes:
            q = L[s.on[0]] if s.kind == "edge" else s
            if q is None or not len(q.P): continue
            a, b = (q.P.min(0) - (x, y)) / k, (q.P.max(0) - (x, y)) / k
            if (b < 0).any() or (a > 1000).any(): continue
            o.append((float(np.prod(b - a + 1)), f"{s.id} {s.kind}" + (f" on {','.join(s.on)}" if s.on else "") + (f" {hexa(s.color)}" if s.color is not None and s.closed else "") + ("" if s.kind == "edge" else f" x {a[0]:.0f}-{b[0]:.0f} y {a[1]:.0f}-{b[1]:.0f}")))
        n = len(o); keep = {t for _, t in sorted(o, reverse=True)[:most]}; return f" Its shapes here, back to front{f' (the {most} largest of {n})' if n > most else ''}: " + "; ".join(t for _, t in o if t in keep)

    def look(self, frame, part=None, guide=True):
        self.count["look"] += 1
        if part == "reference": im = Image.open(self.cast.run / "ref.png").convert("RGB"); x, y, s = frame; return f"The artist's own picture of her, frame {self._f(frame)} of {im.width} x {im.height}: how hands, cloth and shadows are drawn. Not its pose.", im.transform((1000, 1000), Image.AFFINE, (s / 1000, 0, x, 0, s / 1000, y), Image.BICUBIC)
        if part in ("upper", "design", "guide"):
            L = getattr(self, part); at, k = self.window(frame); c, a = L.render(at, k, (1000, 1000), 2); return f"`{part}`, frame {self._f(frame)}.{self.marks(frame)}{self.list_(L, frame)}", Image.fromarray((np.array(self.bg, np.float32) * (1 - a[..., None]) + c).clip(0, 255).astype(np.uint8))
        if part: t, im = super().look(frame, part); return t + self.marks(frame) + (self.list_(self.layers[part], frame) if part in self.layers else ""), im
        return f"Frame {self._f(frame)}. The drawing's lines are about {self.line / (frame[2] / 1000):.1f} units wide here, its outlines {self.outline / (frame[2] / 1000):.1f}.{self.marks(frame)}", Image.fromarray(self.paper(frame, guide=guide))

    # -- lines that stand for shapes
    def _named(self, L, pat): return [s for s in L.shapes if any(fnmatch.fnmatchcase(s.id, p) for p in pat.split(","))]

    def take(self, line, frame, part):
        t = line.split(); L = self.layers[part] if part != "design" else self.design; (x0, _), k = self.window(frame)
        if t[0] == "del" and len(t) == 2 and re.search(r"[*,]", t[1]):
            ids = [s.id for s in self._named(L, t[1])]
            if not ids: raise ValueError(f"nothing here is called {t[1]}")
            L.shapes = [s for s in L.shapes if s.id not in ids and not (s.on and set(s.on) <= set(ids))]; return []
        if t[0] == "move":
            S = self._named(L, t[1]) if len(t) > 3 else []; ids = {s.id for s in S}; S = [s for s in S if len(s.P)]
            if not S or t[2] != "by": raise ValueError("`move IDS by dx,dy [size S] [turn DEG]`, of shapes that are there")
            d = np.array([float(v) for v in t[3].split(",")]) * k; o = dict(zip(t[4::2], t[5::2])); z, a = float(o.get("size", 1)), np.radians(float(o.get("turn", 0))); P = np.vstack([s.P for s in S]); c = (P.min(0) + P.max(0)) / 2; R = z * np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]); out = []
            for s in S: s = copy.deepcopy(s); s.P = (s.P - c) @ R + c + d; s.rimw = None if s.rimw is None else s.rimw * z; s.to = s.to and (s.to[0], *[tuple((np.array(q) - c) @ R + c + d) for q in s.to[1:]]); out.append(s)
            return out
        if t[0] != "take": return None
        src = self.sources().get(t[1] if len(t) > 1 else "") or (L if len(t) > 1 and t[1] == part else self.layers.get(t[1] if len(t) > 1 else ""))
        if src is None or len(t) < 3: raise ValueError("`take FROM IDS [#RRGGBB] [mirror X]`: FROM is `upper`, `guide` or a part that is drawn")
        S = self._named(src, t[2]); ids = {s.id for s in S}
        if not S: raise ValueError(f"`{t[1]}` has nothing called {t[2]}: {', '.join(s.id for s in src.shapes[:60])}")
        col = next((rgb(w) for w in t[3:] if re.fullmatch(r"#[0-9A-Fa-f]{6}", w)), None); X = float(t[t.index("mirror") + 1]) * k + x0 if "mirror" in t else None; swap = lambda i: i if X is None else re.sub(r"_([rl])$", lambda m: "_" + "lr"["rl".index(m[1])], i) if re.search(r"_[rl]$", i) else (i + "_m" if src is L else i); out = []
        for s in S:
            if s.on and s.kind != "ink" and not set(s.on) & ids and not any(L[i] for i in s.on): continue      # (what it lies on is not here)
            s = copy.deepcopy(s); s.id = swap(s.id); s.on = tuple(swap(i) if i in ids else i for i in s.on); s.color = col if col and s.closed else s.color
            if t[1] == "guide" and s.kind == "edge": s.width = [self.outline * (1 if re.match("leg|foot|sole|hips|arm", s.id) else .8)]
            if X is not None: s.P = s.P * [-1, 1] + [2 * X, 0] if len(s.P) else s.P; s.to = s.to and (s.to[0], *[(2 * X - q[0], q[1]) for q in s.to[1:]])
            out.append(s)
        return out

    def sources(self): return dict(upper=self.upper, guide=self.guide, design=self.design)

    def _under(self, s, hid):
        P = s.curve()[0]
        if (~(self.hidden_ or self.hidden(None))(P)).mean() > .35: return super()._under(s, hid)
        a, b = P.min(0), P.max(0); f = max(1.0, float((b - a).max()) / 200); w, h = max(2, int((b[0] - a[0]) / f)), max(2, int((b[1] - a[1]) / f)); m = np.zeros((h, w), np.uint8); cv2.fillPoly(m, [np.round((P - a) / f).astype(np.int32)], 1); c, al = self.design.render(a, f, (w, h), 1) if self.design.shapes else (np.zeros((h, w, 3)), np.zeros((h, w))); q = c[(m > 0) & (al > .9)]
        if len(q) > .3 * m.sum(): return tuple(self._palette(q.astype(np.float32), 1)[0][0])
        self.blank.append(s.id); return (200, 200, 200)

    def draw(self, part, frame, lines, look=True):
        if part not in self.mine_ and part != "design": raise ValueError(f"`{part}` is finished. Yours are: {', '.join(self.mine_)}")
        self.blank = []; self.hidden_ = Tall.hidden(self, self.order[-1]) if part == "design" else self.hidden(part)
        if part == "design": return self._sketch(frame, lines)
        t, im = super().draw(part, frame, lines, look); t = t if self.known(frame).any() else re.sub(r"In this frame: .*?%\.", "Below the edge of the drawing: look for yourself.", t); X = self.extra(part, frame) if self.layers[part].shapes else []
        return "\n".join([t, *([f"No colour was said, and nothing lies there to read one from: {', '.join(self.blank)} (grey now)."] if self.blank else []), *[f"- {w}" for _, _, w in X[:6]]]), im

    def _sketch(self, frame, lines):
        """the rough design: flat shapes, not judged line by line"""
        self.layers["design"] = self.design; self.order.append("design"); self.mine_["design"] = None; raw, self.raw = self.raw, True
        try: t = Board.draw(self, "design", frame, lines, False)[0]
        finally: self.raw = raw; self.order.remove("design"); self.mine_.pop("design"); self.design = self.layers.pop("design"); self.refs.clear()
        return "\n".join([t.split("\n")[0], *[l for l in t.split("\n")[1:] if l.startswith(("line ", "`"))], *([f"No colour was said for {', '.join(self.blank)} (grey now)."] if self.blank else []), "This is how it looks with the drawing above it."]), Image.fromarray(self.paper(frame))

    # -- the gates for what nobody has drawn before. Each -> [(size, frame, words)], and its numbers in self.said
    def shows(self, part, frame, n=1000):
        z = self.alpha(part, frame, n) > .5
        for p in self.above(part): z &= self.alpha(p, frame, n) < .5
        return z

    def join(self, part=None):
        H, w0 = self.H0, self.line; g = int(max(10, 1.2 * w0)); x0, W = self.ox, self.W0; up = cv2.GaussianBlur(self.M[H - 90:H, x0:x0 + W], (0, 0), 1.2).astype(np.float32); C, A = self._strip(H - 40, 80); own = np.ones(W, bool)
        if part: a = self.layers[part].render((x0, H - 40), 1.0, (W, 80), 1)[1]; [np.minimum(a, 1 - self.layers[p].render((x0, H - 40), 1.0, (W, 80), 1)[1], out=a) for p in self.above(part)]; own = (a[34:46] > .5).any(0)
        if own.sum() < 20: self.said["join"] = 100.0; return []
        U, D = lab(up), lab(cv2.GaussianBlur(C, (0, 0), 1.2)); prof = lambda I, y: I[max(y - 2, 0):y + 3].mean(0)
        n = int(2 * round(1.6 * w0) + 3)
        def ink(p): dip = nd.grey_closing(p[:, 0], n) - p[:, 0]; l, c = nd.label(dip > 9); return [(float(np.average(np.arange(q[0].start, q[0].stop), weights=dip[q[0]])), int(q[0].stop - q[0].start)) for q in nd.find_objects(l)], dip > 9
        def flats(p, dark): calm = nd.gaussian_gradient_magnitude(p, (1.5, 0)).max(1) < 2.5; l, c = nd.label(calm & ~dark); return [(q[0].start, q[0].stop) for q in nd.find_objects(l) if q[0].stop - q[0].start > 8]
        a, b = prof(U, 90 - g), prof(D, 40 + g); (E, da), (F, _) = ink(a), ink(b); rows = [ink(prof(U, y))[0] for y in range(90 - g - 5, 20, -5)]; lost, tot, got = [], 0.0, 0.0
        for x, wide in E:                                                                  # the lines: each followed upwards for its direction
            if not own[int(max(x - 10, 0)):int(x + 10)].any(): continue
            xs = [x]
            for r in rows:
                c = min((q for q, _ in r), key=lambda q: abs(q - xs[-1]), default=1e9)
                if abs(c - xs[-1]) > 7: break
                xs.append(c)
            m = np.polyfit(np.arange(len(xs)) * -5.0, xs, 1)[0] if len(xs) > 5 else 0.0; at = x + m * 2 * g; N = [w_ for q, w_ in F if abs(q - at) < 1.1 * w0 + .5 * abs(m) * 2 * g + 5]; ok = bool(N); fat = ok and min(max(w_ / wide, wide / w_) for w_ in N) > LIM["swell"] and max(abs(w_ - wide) for w_ in N) > 5; tot += 1; got += ok * (.5 if fat else 1)
            if fat: w_ = min(N, key=lambda v: abs(v - wide)); lost.append((x, f"join: a line of the drawing crosses its lower edge near x {{x}}, {wide} pixels wide, and goes on below it {w_} wide"))
            if not ok: lost.append((x, f"join: a line of the drawing ends at its lower edge near x {{x}}, going {'straight down' if abs(m) < .12 else 'down to the ' + ('right' if m > 0 else 'left')}: yours does not go on there"))
        for u, v in flats(a, da):                                                          # and the colours between them
            if own[u:v].mean() < .5: continue
            c, z = np.median(a[u:v], 0), max(int((v - u) * .25), 1); d = np.linalg.norm(b[max(u + z - 6, 0):v - z + 6] - c, axis=1); ok = np.median(d) < 12; t = np.clip((v - u) / 60, .3, 3); tot += t; got += t * ok
            if not ok: lost.append(((u + v) / 2, f"join: round x {{x}} the drawing leaves its lower edge in {self._hex(c)}, and below it yours is {self._hex(np.median(b[u + z:max(v - z, u + z + 1)], 0))}"))
        R = [(0, self._at(x0 + x, H), w, x0 + x) for x, w in lost]; E, F = [(int(x), 0) for x, _ in E], [(int(x), 0) for x, _ in F]; edge = np.linalg.norm(np.gradient(a, axis=0), axis=1) > 2.5; E += [(int(i), 0) for i in np.flatnonzero(edge)]
        jump = (np.linalg.norm(lab(self.M[H - 5:H - 3, x0:x0 + W].astype(np.float32)).mean(0) - D[44:47].mean(0), axis=1) > 16) & own; bs = np.zeros(W, bool); bs[[i for i, _ in E]] = True; bs[[i for i, _ in F]] = True; jump &= ~nd.binary_dilation(bs, iterations=int(1.6 * w0)); seam = 100 * jump.sum() / max(own.sum(), 1); v = 100 * got / tot if tot else 100.0; self.said.update(join=round(v, 1), seam=round(float(seam), 1)); out = []
        if v < LIM["join"]: out += [(100, f, w.replace("{x}", f"{(x - f[0]) / f[2] * 1000:.0f}")) for _, f, w, x in R[:6]]
        if seam > LIM["seam"]: l, n = nd.label(jump); s = max(nd.find_objects(l), key=lambda s: s[0].stop - s[0].start)[0]; f = self._at(x0 + (s.start + s.stop) / 2, H); out.append((100, f, f"join: the colour changes at the drawing's lower edge from x {(x0 + s.start - f[0]) / f[2] * 1000:.0f} to {(x0 + s.stop - f[0]) / f[2] * 1000:.0f}, in a straight cut: go on in the colour above it"))
        return out

    def _strip(self, y, h):
        C = np.empty((h, self.W0, 3), np.float32); C[:] = self.bg; A = np.zeros((h, self.W0), np.float32)
        for p in self.order:
            if p in self.layers and p not in self.new and not self.tile(p): c, a = self.layers[p].render((self.ox, y), 1.0, (self.W0, h), 1); C = C * (1 - a[..., None]) + c; A = A + a * (1 - A)
        return C, A

    _at = staticmethod(lambda x, y, s=600.0: (float(x - s / 2), float(y - s / 2), s))
    _hex = staticmethod(lambda L: hexa(np.clip(cv2.cvtColor(np.float32([[L]]), cv2.COLOR_LAB2RGB)[0, 0] * 255, 0, 255)))

    def small(self, part, k=6): return self.layers[part].render((0, 0), k, (self.W // k, self.H // k), 1)[1] > .5

    def proportion(self, part):
        m, k, ox = self.man, 6, self.ox; a = self.small(part); sh = self.mine_[part].sheet; pt = self.cast.parts[part]; out = []; loose = pt.get("loose") or pt.get("floor_length"); ys = np.flatnonzero(a.any(1)); cx = int((m.cx + ox) / k); say = lambda x, y, s, w: out.append((100, self._at(x, y, s), f"proportion: {w}"))
        if not len(ys): return out
        if part == "legs":
            low = [np.flatnonzero(h.any(1))[-1] * k if h.any() else 0 for h in (a[:, :cx], a[:, cx:])]
            for i, q in enumerate("rl"):
                d = (low[i] - m.floor) / m.inseam; s = m.marks[f"sole_{q}"]; self.said[f"sole_{q}"] = round(d, 3)
                if abs(d) > LIM["sole"]: say(s[0] + ox, s[1], 900., f"her {'right' if q == 'r' else 'left'} sole ends {abs(low[i] - m.floor) / .9:.0f} units {'below' if d > 0 else 'above'} the mannequin's")
            if abs(low[0] - low[1]) > LIM["level"] * m.inseam: say(m.cx + ox, m.floor, 2400., "one leg is longer than the other: both soles stand on one line")
            if not loose:
                gap = np.flatnonzero((~a[:, cx - 3:cx + 3]).any(1) & a.any(1)); gap = gap[gap * k > m.hip_y - .1 * m.inseam]; c = gap[0] * k if len(gap) else m.floor; self.said["crotch"] = round((c - m.crotch) / m.inseam, 3)
                if abs(c - m.crotch) > LIM["crotch"] * m.inseam: say(m.cx + ox, m.crotch, 1400., f"the legs part {abs(c - m.crotch) / 1.4:.0f} units {'below' if c > m.crotch else 'above'} the mannequin's crotch")
                for t, n, lim in ((.2, "thigh", LIM["wide"]), (.42, "knee", LIM["wide"]), (.6, "calf", LIM["wide"]), (.955, "shoe", LIM["foot"])):
                    y = m.crotch + t * m.inseam; r = a[int(y / k)]; w = [np.ptp(np.flatnonzero(h)) * k if h.any() else 0 for h in (r[:cx], r[cx:])]; g = float(np.interp(t, m.leg[:, 0], m.leg[:, 1])) if t < .9 else 2 * m.foot; self.said[n] = round(np.mean(w) / g, 2)
                    for i, q in enumerate("rl"):
                        if not lim[0] <= w[i] / g <= lim[1]: say(m.marks[f"knee_{q}"][0] + ox, y, 1000., f"the {n} on the {'left' if q == 'r' else 'right'} of the picture is {w[i] / 1:.0f} wide at y 500, the mannequin's {g:.0f}")
                    if abs(w[0] - w[1]) > LIM["pair"] * g * (1 if t < .9 else 1.6): say(m.cx + ox, y, 2400., f"the two {'calves' if n == 'calf' else n + 's'} are not of one width: {w[0] / 2.4:.0f} on the left, {w[1] / 2.4:.0f} on the right, at y 500")
                out += self.shape(a, k)
        if part in ("arm_r", "arm_l"):
            q = part[-1]; tip, w = ys[-1] * k, m.marks[f"fingertips_{q}"]; d = (tip - m.tips) / m.hand; self.said["tips"] = round(d, 2); top = ys[0] * k; cover = [self.small(p) for p in self.above(part)]
            if abs(d) > LIM["tips"] and not pt.get("drape"): say(w[0] + ox, w[1], 1200., f"this arm ends {abs(tip - m.tips) / 1.2:.0f} units {'below' if d > 0 else 'above'} the mannequin's fingertips")
            if top > m.shoulder_y + 1.6 * m.R: say(m.marks[f'shoulder_{q}'][0] + ox, m.shoulder_y, 1600., "the arm does not reach up to the shoulder: it hangs from the joint there, in a round cap under the clothes of the torso")
            z = a & ~np.any(cover, 0) if cover else a; r = z[ys[0]:ys[0] + 4]; self.said["cap"] = int(r.sum())
            if r.sum() > 6: say(np.flatnonzero(r.any(0)).mean() * k, top, 700., "the round cap at the top of the arm shows: it lies under the clothes of the torso, or the joint opens when the arm moves")
        up = [p for p in self.above(part) if p in self.mine_] if part not in ("arm_r", "arm_l", "body") else []
        if up:                                                                             # what hangs below something begins under it
            c = np.any([self.small(p) for p in up if p not in ("arm_r", "arm_l")] or [np.zeros_like(a)], 0); z = np.arange(a.shape[1]); mid = np.abs(z - cx) < .5 * m.hip / k; ok = mid & a.any(0) & c.any(0)
            if ok.any():
                first = np.where(a.any(0), a.argmax(0), 0); last = np.where(c.any(0), c.shape[0] - 1 - c[::-1].argmax(0), 0); d = float(np.median(((last - first) * k)[ok])) / m.R; self.said["under"] = round(d, 2)
                side = np.where(c.any(1)[:, None], a & ~nd.binary_dilation(c, iterations=2), False); rows = np.flatnonzero(c[:, mid].any(1)); xs = np.flatnonzero(c[max(np.flatnonzero(c.any(1))[-1] - int(.5 * m.R / k), 0):].any(0)); edge = max(min(last[xs[0]:xs[0] + 8].max(), last[xs[-1] - 7:xs[-1] + 1].max()) - 6, rows[0]); side[int(edge):] = False; side = nd.binary_opening(side, iterations=1); self.said["corner"] = int(side.sum())
                if side.sum() > 12: y_, x_ = np.argwhere(side).mean(0) * k; say(x_, y_, 700., "a corner of it stands out beside the hem of what covers it, above that hem's lower edge. Only the arm hides it, and it comes out when the arm lifts: up there it is narrower than the hem")
                if d < LIM["under"]: say(m.cx + ox, float(np.median(first[ok])) * k, 1200., "it begins too low: its top goes on under what covers it, by a good hand's width more, closed with a line, or a gap opens at the waist when she leans")
        return out

    def shape(self, a, k):
        """is it a leg or a pipe: knee, calf and ankle as shares of the thigh, and an inner contour that swells at the calf"""
        m = self.man; cx = m.cx + self.ox; out = []; end = min(.82, (m.collar - m.crotch) / m.inseam - .02); T = np.arange(.12, end, .01); N = dict(knee=[], calf=[], ankle=[], inner=[])
        for i, q in enumerate("rl"):
            s = (-1, 1)[i]; w, n = [], []
            for t in T: x = (np.flatnonzero(a[int((m.crotch + t * m.inseam) / k)]) * k - cx) * s; x = x[x > 0]; w.append(np.ptp(x) if len(x) else 0.0); n.append(x.min() if len(x) else 0.0)
            w, n = nd.gaussian_filter1d(np.array(w, float), 1.5), nd.gaussian_filter1d(np.array(n, float), 1.5); at = lambda u, v: (T >= u) & (T <= v); knee, calf = w[at(.38, .50)].min(), w[at(.50, .68)].max(); thigh = max(w[at(.12, .22)].max(), 1.0); u, v = np.flatnonzero(at(.40, .50)), len(T) - 1; j = u[n[u].argmax()]; line = n[j] + (n[v] - n[j]) * (T - T[j]) / max(T[v] - T[j], 1e-6); swell = float((line - n)[j:].max()) / m.tall; high = end > .78; f = self._at(cx + s * .045 * m.tall, m.crotch + .55 * m.inseam, 2200.0); N["knee"].append(knee / thigh); N["calf"].append(calf / knee); N["ankle"].append(w[-1] / calf); N["inner"].append(swell); side = "left" if q == "r" else "right"; add = lambda x: out.append((100, f, f"proportion: the leg on the {side} of the picture: {x}"))
            if not LIM["knee"][0] <= knee / thigh <= LIM["knee"][1]: add(f"its knee is {knee / thigh:.2f} of the thigh's width, about .57 is right: a full thigh narrows clearly to the knee, or it is a pipe")
            if calf / knee < LIM["calf"]: add(f"its calf is {calf / knee:.2f} of the knee's width, 1.1 to 1.2 is right: it swells below the knee, outside a little higher than inside")
            if w[-1] / calf > LIM["ankle"] + (0 if high else .16): add(f"it is still {w[-1] / calf:.2f} of the calf's width where the shoe begins: it narrows to a slim ankle")
            if swell < LIM["swell_in"]: add("its inner contour is a straight line from the knee down: the calf swells inwards too, lower than outside, and draws back to the ankle")
        self.said.update({f"{n}/": round(float(np.mean(v)), 4 if n == "inner" else 2) for n, v in N.items()}); return out

    def sheen(self, part):
        """light on dark cloth round a limb: broad and quiet, or it is vinyl; and a knee is two short lines, not a scribble"""
        if part != "legs" or self.cast.parts[part].get("loose") or self.cast.parts[part].get("floor_length"): return []
        L, m = self.layers[part], self.man; f = (m.cx + self.ox - .55 * m.inseam, m.crotch, 1.1 * m.inseam); lum = lambda c: lab(np.float32([[c]]))[0, 0]; out = []; big = {s.id: s for s in L.shapes if s.kind == "fill" and np.ptp(s.P[:, 1]) > .25 * m.inseam and s.color is not None and lum(s.color)[0] < 40}; worst, thin, n = 0.0, 0, {}
        for s in L.shapes:
            if s.kind != "shade" or s.color is None or not any(i in big for i in s.on): continue
            b = big[next(i for i in s.on if i in big)]; d = lum(s.color) - lum(b.color)
            if d[0] < 2 or np.ptp(s.P[:, 1]) < .04 * m.inseam: continue
            n[b.id] = n.get(b.id, 0) + 1; worst = max(worst, float(np.linalg.norm(d)) * s.alpha); z = np.zeros((400, 400), np.uint8); q = np.ptp(s.P, 0).max() / 380; cv2.fillPoly(z, [np.round((s.curve()[0] - s.P.min(0)) / q + 8).astype(np.int32)], 1); wide = 2 * cv2.distanceTransform(z, cv2.DIST_L2, 5).max() * q; y = float(s.P[:, 1].mean()); leg = float(np.interp((y - m.crotch) / m.inseam, m.leg[:, 0], m.leg[:, 1])); thin += not s.blur and wide < LIM["broad"] * leg
        self.said["light"] = round(worst, 1); knee = [s for s in L.shapes if s.kind == "ink" and abs(float(s.P[:, 1].mean()) - m.knee) < .08 * m.inseam and np.ptp(s.P, 0).max() < 1.2 * m.leg[4, 1]]; left = sum(float(s.P[:, 0].mean()) < m.cx + self.ox for s in knee); marks = max(left, len(knee) - left)
        if worst > LIM["light"] or thin or any(v > 2 for v in n.values()): out.append((90, f, f"ink: the light on the dark cloth of her legs looks like vinyl: {f'{thin} thin streaks with hard edges' if thin else 'too bright' if worst > LIM['light'] else 'too many pieces'}. One broad, quiet plane a leg, a third of its width, hardly lighter than the cloth (or with `blur`), as on her other clothes"))
        if marks > LIM["marks"]: out.append((90, f, f"ink: {marks} lines on one knee: two short ones are enough"))
        return out

    def ink_(self, part):
        """how heavy its lines are; the largest place with nothing in it; the thickest scribble: against the same three of the master"""
        L = self.layers[part]; out = []; f = self.frame_of(part); W = self._rims(L, self.H0 + 40, 1e9); W = W[W > .3 * self.line]
        if len(W) > 20:
            v = float(np.median(W)) / self.outline; self.said["line"] = round(v, 2)
            if not LIM["line"][0] <= v <= LIM["line"][1]: out.append((100, f, f"ink: your outlines below the edge are {v:.1f} times as heavy as the drawing's (its outlines are {self.outline:.0f} pixels: {self.outline / f[2] * 1000:.1f} units in this frame)"))
        W = self._rims(L, self.H0 + 30, 1e9, inner=True)
        if len(W) > 60:
            v = float(np.median(W)) / self.inner; self.said["inner"] = round(v, 2)
            if not LIM["inner"][0] <= v <= LIM["inner"][1] * (1 if part in ("body", "arm_r", "arm_l") else 1.5): out.append((95, f, f"ink: below the edge the lines inside your forms are {v:.1f} times as heavy as the drawing's. Its folds, ribs and braids are drawn {self.inner:.0f} pixels wide, {self.inner / f[2] * 1000:.1f} units in this frame, only the outline round the whole is {self.outline:.0f}"))
        self.measure()
        if self.drawn:
            v, (x, y) = self._strokes(L, self.H0); self.said["strokes"] = round(v / self.most, 2)
            if v > LIM["strokes"] * self.most: out.append((90, self._at(x, y, 700.), f"ink: a scribble: {v / self.most:.1f} times as much line in one place here as anywhere in the drawing. Fewer and clearer shapes"))
        k = 5; w, h = self.W // k, self.H // k
        C, A = np.empty((h, w, 3), np.float32), np.zeros((h, w), np.float32); C[:] = self.bg; c, a = L.render((0, 0), k, (w, h), 2); C = C * (1 - a[..., None]) + c; z = a > .5; z[:self.H0 // k] = False
        for p in self.above(part):
            if p in self.mine_: z &= self.layers[p].render((0, 0), k, (w, h), 1)[1] < .5
        if z.sum() < 200: return out
        E = self._forms(C); d = _far(E | ~z) * k; j = np.unravel_index(int(d.argmax()), d.shape); v = float(d[j]) / self.still; self.said["plain"] = round(v, 2)
        if v > LIM["plain"]: s = 5.0 * d[j]; out.append((90, self._at(j[1] * k, j[0] * k, s), f"ink: round 500,500 there is a place {d[j] / s * 2000:.0f} units wide with nothing in it, {v:.1f} times the largest one in the drawing: a fold, a shadow, a light or a seam belongs there"))
        b = cv2.blur((E & z).astype(np.float32), (101, 101)) / np.maximum(cv2.blur(z.astype(np.float32), (101, 101)), .3); b = np.where(z, b, 0); j = np.unravel_index(int(b.argmax()), b.shape); v = float(np.percentile(b[z], 99)) / self.busy; self.said["dense"] = round(v, 2)
        if v > LIM["dense"]: out.append((90, self._at(j[1] * k, j[0] * k, 700.), "ink: too many lines in one place here, a scribble: fewer and clearer shapes"))
        return out

    def measure(self, k=5):
        """the master's own: how much line there is in its busiest place, how large its largest plain place is, how dense its densest lines"""
        if self.drawn and not hasattr(self, "most"): self.most = max(self._strokes(q, 0)[0] for q in (self.upper, *[q for p, q in self.layers.items() if p not in self.mine_ and not self.tile(p)]))
        if not hasattr(self, "still"):
            g = cv2.resize(self.M[:self.H0, self.ox:self.ox + self.W0], (self.W0 // k, self.H0 // k), interpolation=cv2.INTER_AREA); her = np.abs(g.astype(int) - self.bg).max(-1) > 10; E = self._forms(g); self.still = float(np.percentile(_far(E | ~her)[nd.binary_erosion(her, iterations=3)], 99.95)) * k; d = cv2.blur(E.astype(np.float32), (101, 101)) / np.maximum(cv2.blur(her.astype(np.float32), (101, 101)), .3); self.busy = float(np.percentile(d[her], 99))

    def _strokes(self, L, y0):
        """how much line there is in the busiest square of 500 pixels, in pixels, and where"""
        P = [np.zeros((0, 2))] + [s.curve(8.0)[0] for s in L.shapes if s.kind == "ink" and len(s.P) > 1]; P = np.vstack(P); P = P[P[:, 1] > y0]
        if len(P) < 9: return 0.0, (0.0, 0.0)
        h, _, _ = np.histogram2d(P[:, 1], P[:, 0], bins=(np.arange(0, self.H + 126, 125), np.arange(-250, self.W + 376, 125))); q = nd.uniform_filter(h, 4, mode="constant") * 16 * 8; i, j = np.unravel_index(int(q.argmax()), q.shape); return float(q.max()), (j * 125.0 - 250, i * 125.0)

    def _forms(self, a): return self.thin(a, max(1.5, self.line / 5)) | self.steps(a, 9.0)

    def palette(self, part):
        L = self.layers[part]; ok = lab(np.float32([[*self.colours, *self.named]]))[0]; bad = {}; area = lambda P: abs(float((P[:, 0] * np.roll(P[:, 1], -1) - P[:, 1] * np.roll(P[:, 0], -1)).sum())) / 2; tot = 1.0
        for s in L.shapes:
            if not s.closed or s.color is None or s.blur or s.alpha < 1 or s.P[:, 1].max() < self.H0: continue
            a = area(s.P); tot += a * (s.kind == "fill")
            for c in [s.color, *([s.to[0]] if s.to else [])]:
                if (d := float(np.linalg.norm(ok - lab(np.float32([[c]]))[0, 0], axis=1).min())) > LIM["colour"]: b = bad.setdefault(hexa(c), [0, d, s.id]); b[0] += a
        v = 100 * sum(b[0] for b in bad.values()) / tot; self.said["foreign"] = round(v, 1); near = lambda h: hexa(self.colours[int(np.linalg.norm(lab(np.float32([[*self.colours]]))[0] - lab(np.float32([[rgb(h)]]))[0, 0], axis=1).argmin())])
        return [(80, self.frame_of(part), f"palette: {h} (`{i}`) is no colour of this drawing; the nearest one is {near(h)}") for h, (a, d, i) in sorted(bad.items(), key=lambda b: -b[1][0])[:4]] if v > LIM["foreign"] else []

    def hand(self, part):
        if part not in ("arm_r", "arm_l") or self.cast.parts[part].get("hand") == "hidden": return []
        L = self.layers[part]; q = part[-1]; m = self.man; f = self._at(m.wrists[q == "l"] + self.ox, m.wrist + .5 * m.hand, 1.5 * m.hand); G = {n: next((s for s in L.shapes if s.kind == "fill" and s.id.startswith(n)), None) for n in ("palm", *DIGITS)}; none = [n for n, s in G.items() if s is None]
        if none: self.said["digits"] = 6 - len(none) - (G["palm"] is not None); return [(100, f, f"hand: there is no {', no '.join(none)}. A hand is a palm, a thumb, index, middle, ring and pinky, each a fill of its own with that name (`take guide thumb_{q},..`)")]
        k = f[2] / 1000; mask = {}; out = []
        for n, s in G.items(): z = np.zeros((1000, 1000), np.uint8); cv2.fillPoly(z, [np.round((s.curve()[0] - f[:2]) / k).astype(np.int32)], 1); mask[n] = z > 0
        P = np.vstack([s.curve()[0] for s in G.values()]); size = float(P[:, 1].max() - G["palm"].P[:, 1].min()) / (1.06 * m.hand); self.said["hand"] = round(size, 2)
        if not LIM["hand"][0] <= size <= LIM["hand"][1]: out.append((100, f, f"hand: it is {size:.2f} times as long as it should be beside her face"))
        show = {}; top = np.zeros((1000, 1000), bool)
        for s in L.shapes[::-1]:                                                           # what lies on it covers it: a cuff, another finger
            if s.kind != "fill": continue
            z = np.zeros((1000, 1000), np.uint8); cv2.fillPoly(z, [np.round((s.curve()[0] - f[:2]) / k).astype(np.int32)], 1); n = next((n for n, g in G.items() if g is s), None)
            if n: show[n] = int(((z > 0) & ~top).sum())
            top |= z > 0
        n = 0
        for d in DIGITS:
            z = mask[d]; r = float(nd.distance_transform_edt(np.pad(z, 1)).max()); c = np.argwhere(z); long = float(np.ptp((c - c.mean(0)) @ np.linalg.svd((c - c.mean(0))[::max(1, len(c) // 500)], full_matrices=False)[2][0])) if len(c) > 50 else 0.0; thin = long / max(2 * r, 1); twin = max((float((z & mask[e]).sum() / max(min(z.sum(), mask[e].sum()), 1)) for e in DIGITS if e != d), default=0); good = thin >= LIM["slim"] and twin < .7 and show.get(d, 0) > (900 if d != "pinky" else 250); n += good
            if not good: out.append((100, f, f"hand: `{d}` " + ("lies on another finger, the same shape twice" if twin >= .7 else f"is a stump: {long:.0f} long and {2 * r:.0f} thick" if thin < LIM["slim"] else "is nearly all covered: nobody sees that it is there")))
            ax = np.linalg.svd((c - c.mean(0))[::max(1, len(c) // 500)], full_matrices=False)[2][0]; u = (c - c.mean(0)) @ ax; u = u if ax[0] > 0 else -u; o = (u - u.min()) / max(np.ptp(u), 1); w = lambda a, b: ((o > a) & (o < b)).sum(); r = w(.78, .90) / max(w(.40, .52), 1)
            if d != "pinky" and r > LIM["taper"]: out.append((100, f, f"hand: `{d}` does not taper: near its tip it is {r:.2f} times as wide as in its middle; .75 is right"))
        self.said["digits"] = n; box = np.vstack([G[d].P for d in DIGITS]); lo, hi = box.min(0), box.max(0); small = [s for s in L.shapes if s.kind == "ink" and np.ptp(s.P, 0).max() < .16 * m.hand and (s.P >= lo - .1 * m.hand).all() and (s.P <= hi).all()]
        if len(small) > LIM["knuckles"]: out.append((100, f, f"hand: {len(small)} small lines on it ({', '.join(s.id for s in small[:6])}): knuckles are not drawn on a hand of this size, take them away"))
        t = G["palm"].curve()[0]; t = t[t[:, 1] < t[:, 1].min() + .03 * m.hand]; over = [s for s in L.shapes[L.shapes.index(G["palm"]) + 1:] if s.kind == "fill" and s not in G.values()]; hid = np.zeros(len(t), bool)
        for s in over: P = np.float32(s.curve()[0]); hid |= np.array([cv2.pointPolygonTest(P, (float(x), float(y)), False) >= 0 for x, y in t])
        self.said["wrist"] = round(float(hid.mean()), 2)
        if hid.mean() < .9: out.append((100, f, "hand: the wrist ends in the open: it goes up into the sleeve or the cuff, which lies over it, and its two sides run on into it without a step"))
        return out

    def extra(self, part, frame=None):
        """all of them on one part. In a frame: only what lies in it"""
        self.said = {}; X = []
        for g in (self.join, self.proportion, self.ink_, self.sheen, self.palette, self.hand): X += g(part)
        if frame is None: return X
        x, y, s = frame; return [q for q in X if x < q[1][0] + q[1][2] / 2 < x + s and y < q[1][1] + q[1][2] / 2 < y + s] if s < 3000 else X

    def gate(self, part):
        if isinstance(self.layers.get(part), Painted): return dict(found=100.0, false=0.0, colour=100.0, blob=0, bare=0), [], []      # (it was judged where it was painted)
        S, B, E = super().gate(part)
        if part not in self.mine_: return S, B, E
        X = self.extra(part); S.update(self.said, new=len(X)); return S, B, [(f, w) for _, f, w in X] + E

    def passes(self, part, S): return super().passes(part, S) and not S.get("new")

    def edges(self, part, frame):
        """(the sheets' parts have their own closed edges; that an arm ends where the clothes begin is what `cap` asks for)"""
        return super().edges(part, frame)

    def done(self, part, leave=""):
        if part == "design":
            self.count["done"] += 1
            if not self.design.shapes: return "nothing is drawn of `design`", None
            low = max(s.P[:, 1].max() for s in self.design.shapes if len(s.P)); ok = low > self.man.floor - .05 * self.man.inseam; f = self.full(); return ("PASSED. Design finished." if ok or leave else f"NOT DONE: it ends at y {low:.0f}, her soles are at {self.man.floor:.0f}."), Image.fromarray(self.paper(f, 1600))
        t, im = super().done(part, leave); return t.replace("- frame", f"  below the edge: {', '.join(f'{k} {v}' for k, v in self.said.items())}\n- frame", 1) if "- frame" in t else t, im

    def full(self): s = float(self.H); return ((self.W - s) / 2, 0.0, s)

    def left(self, n=900): return Board.left(self, n)

    # -- what the rig reads
    def joints(self, part, k=6):
        """elbow and wrist of an arm: the mannequin's heights, in the middle of what is drawn there; and how wide the arm is between them, sleeve and all, so that a bend takes all of it along"""
        a, m, q = self.small(part, k), self.man, part[-1]; s = -1 if q == "r" else 1; o = {}
        mid = lambda y: (lambda x: float((x[0] + x[-1]) / 2 * k - self.ox) if len(x) else m.marks[f"wrist_{q}"][0])(np.flatnonzero(a[int(y / k)])); E, W = np.array([mid(m.marks[f"elbow_{q}"][1]), m.marks[f"elbow_{q}"][1]]), np.array([mid(m.wrist), m.wrist]); ext = 0.0
        for y in np.arange(E[1], W[1], 60.0):
            x = np.flatnonzero(a[int(y / k)]) * k - self.ox; c = E[0] + (W[0] - E[0]) * (y - E[1]) / (W[1] - E[1]); ext = max(ext, float(np.abs(x - c).max()) if len(x) else 0)
        r = [round(float(v), 5) for v in (*E / [self.W0, self.H0], *W / [self.W0, self.H0], 2 * ext / 1.5 / self.W0)]; return dict(elbow=r[:2], wrist=r[2:4], wide=[r[4], 0])

    def export(self, cels=None):
        """the parts as the cels of two sheets, at the master's own scale or a little smaller, with the pictures and the numbers the rest of kirie asks of a sheet (whole.py)"""
        run, m, ox = self.cast.run, self.man, self.ox; old = {p: copy.deepcopy(self.layers[p]) for p in self.mine_ if p in self.layers}
        for p in list(self.mine_)[::-1]:
            if p in self.layers and any(len(s.P) and s.P[:, 1].min() < self.H0 - 200 for s in self.layers[p].shapes): self.ink_all(p)
        S = {}; face = json.loads((run / "face.json").read_text()); mouth = face["mouth"]["line"][24][1] if face.get("mouth") else face["head"]["chin"] - .4 * m.R
        for sh in ("body", "legs"):
            P = [p for p, c in self.mine_.items() if c.sheet == sh and p in self.layers and self.layers[p].shapes]
            if not P: continue
            Q = np.vstack([s.curve(8.0)[0] for p in P for s in self.layers[p].shapes if len(s.P)]); pad = 6 * self.line; x0, x1 = np.floor(Q[:, 0].min() - pad), np.ceil(Q[:, 0].max() + pad); y0, y1 = np.floor(max(mouth - .12 * m.R, Q[:, 1].min() - pad) if sh == "body" else Q[:, 1].min() - pad), np.ceil(Q[:, 1].max() + pad); px = round(max(1.0, (y1 - y0) / 5300 / (self.cast.opt("texture_scale", .75) / .75)), 5); w, h = int((x1 - x0) / px), int((y1 - y0) / px)      # (a cel goes on one page of the atlas)
            d = run / sh; (d / "cels").mkdir(parents=True, exist_ok=True); (d / "order.json").unlink(missing_ok=True); [f.unlink() for f in (d / "cels").glob("*.*") if f.is_file()]; C = np.empty((h, w, 3), np.float32); C[:] = self.bg
            if sh == "body":                                                               # (this sheet's picture shows the legs behind too)
                for p in [p for p, c in self.mine_.items() if c.sheet == "legs" and p in self.layers]: c, a = self.layers[p].render((x0, y0), px, (w, h), 1); C = C * (1 - a[..., None]) + c
            for p in P:
                c, a = self.layers[p].render((x0, y0), px, (w, h), 2); C = C * (1 - a[..., None]) + c; o = np.dstack([np.where(a[..., None] > 1e-3, c / np.maximum(a[..., None], 1e-3), 0), a * 255]).round().clip(0, 255).astype(np.uint8); Image.fromarray(o, "RGBA").save(d / f"cels/{p}.png"); (d / f"cels/{p}.json").write_text(json.dumps(dict(source=f"{self.dir.relative_to(run)}/{p}.txt", drawn=True, place=dict(regions=0, drift=None, fitted=False)))); (self.dir / f"{p}.svg").write_text(self.layers[p].svg((self.W, self.H)))
            for p in [p for p in self.order if sh == "body" and self.cast.parts[p].get("on") == "body" and p in self.layers]: c, a = self.layers[p].render((x0, y0), px, (w, h), 1); C = C * (1 - a[..., None]) + c      # and what hangs on her
            Image.fromarray(C.round().clip(0, 255).astype(np.uint8)).save(d / "master.png"); S[sh] = dict(at=[float(x0 - ox), float(y0)], px=px, size=[w, h], aspect="3:4" if sh == "body" else "9:16"); (d / "sheet.json").write_text(json.dumps(S[sh]))
        k = 2.0; w, h = int(self.W / k), int(self.H / k); C = np.empty((h, w, 3), np.float32); C[:] = self.bg
        for p in self.order:
            if p in self.layers and p not in self.new:
                c, a = self.layers[p].render((0, 0), k, (w, h), 2)
                if p == "iris" and "eye_white" in self.layers: e = self.layers["eye_white"].render((0, 0), k, (w, h), 2)[1]; c, a = c * e[..., None], a * e
                C = C * (1 - a[..., None]) + c
        Image.fromarray(C.round().clip(0, 255).astype(np.uint8)).save(run / "whole.png"); (run / "whole.json").write_text(json.dumps(dict(x=[k, -ox], y=[k, 0.0], feet=m.floor / self.H, note="drawn (kirie draw --whole): one drawing with the master, nothing to fit", drawn=True, tips=float(m.tips), soles=float(m.floor), joints={p: self.joints(p) for p in ("arm_r", "arm_l") if p in self.layers}, marks={n: [round(float(v), 1) for v in p] for n, p in m.marks.items()}, sheets=S), indent=1)); self.layers.update(old)
        print(f"  {', '.join(f'{s}: {v}' for s, v in S.items())} -> whole.png, whole.json, body/cels, legs/cels", flush=True)


# -- a fresh pair of eyes -----------------------------------------------------------------------------------------------
class Review:
    """what the reviewer has: looks at the finished figure, and a list to write faults on. It is not told who drew what, nor how"""
    def __init__(self, B, out): self.B, self.out, self.F = B, out, []; self.count, self.order = B.count, B.order
    def call(self, n, a):
        if n == "look": self.count["look"] += 1; f = a["frame"]; return f"Frame {Board._f(f)}.", Image.fromarray(self.B.finished(f))
        if n == "fault":
            p = next((p for p in sorted(self.B.mine_, key=len, reverse=True) if re.match(rf"{p}\b", str(a["part"]))), None)      # (a name with a remark behind it is still that part)
            if p is None: raise ValueError(f"the parts are {', '.join(self.B.mine_)}")
            self.F.append(dict(part=p, frame=a["frame"], words=a["words"], weight=a.get("weight") or 1)); self.out.write_text(json.dumps(self.F, indent=1)); self.count["done"] += 1; return f"written down: {len(self.F)}", None
        self.out.write_text(json.dumps(self.F, indent=1)); self.count["done"] += 1; return "Thank you.", None


def finished(B, f, n=1000):
    C, _ = B.mine(f, None, n, None, 2); return C.clip(0, 255).astype(np.uint8)


Tall.finished = finished
TOOLS = copy.deepcopy(easel.TOOLS); TOOLS[0]["description"] += " `part` may also be `upper`, `guide`, `design` or `reference` (the artist's own picture of her; the frame is then in its pixels)."; TOOLS[0]["inputSchema"]["properties"]["guide"] = dict(type="boolean", description="false: without the mannequin's lines")
Tall.call = lambda self, n, a: self.look(a["frame"], a.get("part"), a.get("guide", True)) if n == "look" and a.get("part") in (None, "upper", "guide", "design", "reference") else self.draw("design", a["frame"], a["lines"]) if n == "draw" and a["part"] == "design" else self.done("design", a.get("leave", "")) if n == "done" and a["part"] == "design" else None


def words(p): p = {q: str(p.get(q, "")).lstrip("+, ") if isinstance(p.get(q), str) else p.get(q) for q in p}; return "\n".join([f"{p['part']}.", f"  Hidden places: {p.get('hidden', '')}", f"  Not on it: {p.get('without', '')}.", *([f"  {p['note']}"] if p.get("note") else [])])


def brief(c, parts, d, mend, say, base):
    """-> (the instructions, the task, the tools)"""
    B = Tall(str(c.run), dir=d); t = c.opt("whole", {}); T = base + (ROOT / "prompts/easel_whole.txt").read_text(); ref = f" The artist's own picture of her is there too: look(frame, \"reference\"), {' x '.join(map(str, Image.open(c.run / 'ref.png').size))} pixels." if t.get("ref") and (c.run / "ref.png").exists() else ""; q = B.M[:B.H0:6, ::6].reshape(-1, 3).astype(np.float32); pal = B._palette(q[np.abs(q - B.bg).max(-1) > 10], 26); m = B.man
    head = f"""The paper is {B.W} x {B.H} pixels. The drawing covers it from the top down to y {B.H0}; her soles stand at y {m.floor:.0f}. Its outlines are about {B.outline:.0f} pixels wide, the lines inside a form {B.inner:.0f}.{ref}
Who she is: {t.get('build', 'an adult')}.
What she wears below the edge: {t.get('wear', '')}
The drawing's flat colours: {', '.join(f'{hexa(v)} {100 * s:.1f}%' for v, s in pal)}{'; and ' + ', '.join(t['colours']) if t.get('colours') else ''}. Its ink: {hexa(B.ink)}.
The mannequin, in pixels of the paper:
""" + "\n".join(f"  {k} {x + B.ox:.0f},{y:.0f}" for k, (x, y) in m.marks.items()) + "\n\n"
    if parts == ["design"]:
        return T, head + f"""Make the rough design of all that lies below the edge: draw(part="design"). Flat closed shapes with an edge, thirty to sixty of them, no small folds yet: the clothes of the upper picture going on over its edge, sleeves and cuffs, hands, {', '.join(k for k in B.mine_)}, bands, seams, shoes with their large pieces. It settles sizes, places, silhouettes and colours for the hands that draw each part after you, and stands where they have not drawn yet. So the silhouette counts most: where cloth stands off and where it presses, what overlaps what. Begin with looks: the whole paper, the drawing's lower edge up close{', the reference' if ref else ''}. Draw, look at the whole once, mend what is wrong with it, then done("design").""" + (f"\n\nIt is drawn already. {say}" if say else ""), ["look", "draw", "done"]
    front = [p for p in B.order if p in B.layers and p in B.mine_ and p not in parts]; t = ["Draw, in this order:" if len(parts) > 1 else "Draw:", *[f"`{k}`: {words(B.cast.parts[k])}\n" for k in parts], f"Order of the parts on the paper, back to front: {', '.join(B.mine_)}; head, hair and what is worn on them lie in front of all. {'Drawn already: ' + ', '.join(front) + '.' if front else ''}", "The upper drawing has the body and its clothes, arms and all, as one part, `upper`. Take from it what is yours, all of it (look at it with its list first), delete what belongs to another part, and complete what was covered." if B.drawn and ("body" in parts or any(p.startswith("arm") for p in parts)) else "Above the drawing's lower edge you trace the drawing, line by line; what is not yours there is another part." if not B.drawn else "", "An arm hangs from the mannequin's shoulder joint and ends at its top in one smooth round cap, closed with ink, under the clothes of the torso. Forearm, cuff and hand follow the mannequin." if any(p.startswith("arm") for p in parts) else "", "The arm on the other side is drawn already: `take arm_r ... mirror` gives you cuff, hand and lower sleeve; what the drawing shows is this side's own, so there you " + ("take from `upper`." if B.drawn else "trace the drawing.") if parts[0] == "arm_l" and "arm_r" in B.layers else ""]
    if say: t += ["This is drawn already. Somebody who saw the finished figure for the first time found these faults:", say, "Look at each place. If it belongs to this part, put it right: replace, move, add, take away. If it does not, leave it. Change nothing else. End with done."]
    elif mend: t += ["Another hand has drawn this already and it did not pass. Begin with `done` on each: it says what is wrong and shows it. Put that right, a whole window at a time. Keep what is good."]
    else: t += ["Begin with looks."]
    return T, head + "\n".join(x for x in t if x), ["look", "draw", "done"]


REVIEW = """You are an art director with a hard eye for drawing. Before you is a finished character drawing for an animation studio, in flat colours with ink lines. Judge only the figure below the shoulders: arms, hands, clothes, legs, shoes, and how they fit the face and the hair in hand, line and finish. You see it for the first time. Look at the whole, then at windows close enough to judge lines: hands, cuffs, hems, the waist, knees, shoes, the outlines on both sides. A window is a square [x, y, size] shown as 1000 x 1000.

Write down each fault that a viewer would notice with the tool `fault`: the part it belongs to, a window that holds it, and in one or two sentences what is wrong and what it should be instead, with places in units of that window. weight 3: ruins the figure (broken anatomy, a gap, a shape that nobody can read, a part in another style), 2: a viewer sees it at once, 1: only a draughtsman sees it. The worst first, no more than ten, no praise, nothing about taste, pose or the design of the clothes. Hands that hang are seen from the thumb's side: the index finger lies in front, the others behind it and in shade, and that is right. If the figure is good, write few. Then call `end`."""


def review(run, dir, by, minutes=12):
    """-> the faults, heaviest first"""
    B = Tall(run, dir=dir); D = B.dir / "_review"; D.mkdir(exist_ok=True); return ask_review(D, REVIEW, f"The picture is {B.W} x {B.H} pixels. Its parts, back to front: {', '.join(p for p in B.mine_ if p in B.layers)}. Her: {B.cast.opt('whole', {}).get('build', 'an adult')}. She wears: {B.cast.opt('whole', {}).get('wear', '')} What lies above y {B.H0} is approved and stays as it is, folds and shadows too: look at it to know the hand, and write down only what is wrong below that height, or where a line does not go on well across it.", [str(B.cast.run), "--dir", dir], by, minutes)


def ask_review(D, rules, ask, args, by, minutes=12):
    """a session that sees the finished picture and nothing else -> (its faults, dollars)"""
    import os
    from .easel_run import claude
    out = D / "faults.json"; out.write_text("[]"); kind, model, effort = by.split(":"); srv = [sys.executable, "-m", "kirie.easel_whole", *args, "--serve-review", str(out)]; cfg = D / "mcp.json"; cfg.write_text(json.dumps(dict(mcpServers=dict(easel=dict(command=srv[0], args=srv[1:], env=dict(PYTHONPATH=str(ROOT)))))))
    if kind != "claude": print("  (the review needs a claude drawer: left out)"); return [], 0.0
    r = subprocess.run([claude(), "-p", ask, "--system-prompt", rules, "--model", model, "--effort", effort, "--tools", "", "--mcp-config", str(cfg), "--strict-mcp-config", "--allowedTools", "mcp__easel__look,mcp__easel__fault,mcp__easel__end", "--setting-sources", "", "--disable-slash-commands", "--output-format", "json", "--no-session-persistence"], cwd=D, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=minutes * 60, env={**{k: v for k, v in os.environ.items() if not k.startswith(("CLAUDE", "ANTHROPIC"))}, "MCP_TOOL_TIMEOUT": "120000"})
    try: cost = json.loads(r.stdout).get("total_cost_usd") or 0.0
    except ValueError: cost = 0.0; print(f"  review: {r.stderr[-300:]}")
    return sorted(json.loads(out.read_text()), key=lambda f: -(f.get("weight") or 1)), cost


# -- a gate that was never seen to fail proves nothing ---------------------------------------------------------------------
def sabotage(B, part):
    """break a finished part below the edge in the ways a drawer does, and see that the gate that is meant for it notices"""
    keep = B.layers[part]; H, m, W = B.H0, B.man, B.W; n = c = 0; low = lambda s: len(s.P) and s.P[:, 1].min() > H - 20; arm = part in ("arm_r", "arm_l"); legs = part == "legs"; mid = m.cx + B.ox
    def slipped(L): [setattr(s, "P", np.where(s.P[:, 1:] > H - 2, s.P + [3.2 * B.line, 0], s.P)) for s in L.shapes if len(s.P)]
    def stops(L): L.shapes.append(Shape("x", "fill", [[0, H + 2], [W, H + 2], [W, H + 200], [0, H + 200]], [True] * 4, B.ink))
    def short(L): [setattr(s, "P", np.c_[s.P[:, 0], np.where(s.P[:, 1] > H, H + (s.P[:, 1] - H) * .90, s.P[:, 1])]) for s in L.shapes if len(s.P)]
    def one(L): [setattr(s, "P", np.c_[s.P[:, 0], np.where((s.P[:, 1] > m.crotch) & (s.P[:, 0] > mid), m.crotch + (s.P[:, 1] - m.crotch) * .97, s.P[:, 1])]) for s in L.shapes if len(s.P)]
    def fat(L): [setattr(s, "P", np.c_[np.where((s.P[:, 1] > m.crotch) & (s.P[:, 0] > mid), mid + (s.P[:, 0] - mid) * 1.35, s.P[:, 0]), s.P[:, 1]]) for s in L.shapes if len(s.P)]
    def heavy(L): [setattr(s, "width", [v * 1.9 for v in s.width]) or (s.on and L[s.on[0]] is not None and setattr(L[s.on[0]], "rimw", None)) for s in L.shapes if s.kind in ("edge", "ink")]
    def flat(L): L.shapes = [s for s in L.shapes if s.kind in ("fill", "edge") and (s.kind == "edge" or np.ptp(s.P, 0).max() > .16 * m.inseam)]; [setattr(s, "color", L.shapes[0].color) for s in L.shapes if s.kind == "fill"]; L.shapes = [s for s in L.shapes if s.kind == "fill"]
    def scribble(L): r = np.random.default_rng(1); q = max((s for s in L.shapes if s.kind == "fill"), key=lambda s: np.prod(np.clip(s.P.max(0) - np.maximum(s.P.min(0), [0, H]), 0, None))); a, b = np.maximum(q.P.min(0), [0, H + 60]), q.P.max(0); a, b = np.maximum(a, (a + b) / 2 - 300), np.minimum(b, (a + b) / 2 + 300); L.shapes += [Shape(f"x{i}", "ink", r.uniform(a, b, (4, 2)), [False] * 4, B.ink, (), [B.line * .6]) for i in range(90)]
    def gaudy(L): max((s for s in L.shapes if s.kind == "fill"), key=lambda s: np.prod(np.ptp(np.maximum(s.P, [0, H]), 0))).color = (30, 200, 60)
    def low_(L): [setattr(s, "P", np.c_[s.P[:, 0], np.maximum(s.P[:, 1], bottom + 4)]) for s in L.shapes if len(s.P)]
    def corner(L): b = max((s.P for p in up for s in B.layers[p].shapes if s.kind == "fill"), key=lambda P: P[:, 1].max()); x, y = b[:, 0].max(), b[:, 1].max(); L.shapes.append(Shape("x", "fill", [[x - 60, y - 330], [x + 130, y - 330], [x + 130, y - 20], [x - 60, y - 20]], [True] * 4, B.ink))
    def pipe(L): B_ = np.interp; [setattr(s, "P", np.c_[np.where(s.P[:, 1] > m.crotch + .2 * m.inseam, mid + np.sign(s.P[:, 0] - mid) * (.05 * m.tall * m.girth ** .55 + (np.abs(s.P[:, 0] - mid) - .05 * m.tall * m.girth ** .55) * B_(s.P[:, 1], [m.crotch + .2 * m.inseam, m.knee, m.crotch + .8 * m.inseam], [1, 1.45, 1.9])), s.P[:, 0]), s.P[:, 1]]) for s in L.shapes if len(s.P)]
    def vinyl(L):
        big = [s for s in L.shapes if s.kind == "fill" and np.ptp(s.P[:, 1]) > .25 * m.inseam and np.mean(s.color) < 90]
        for i, s in enumerate(big): x, y = s.P.mean(0); L.shapes.append(Shape(f"x{i}", "shade", [[x - 20, y - 500], [x + 20, y - 500], [x + 30, y + 500], [x, y + 520]], [True] * 4, (170, 150, 175), (s.id,)))
    def knuckly(L): x, y = m.wrists[part == "arm_l"] + B.ox, m.wrist + .4 * m.hand; L.shapes += [Shape(f"x{i}", "ink", [[x - 60 + 30 * i, y], [x - 50 + 30 * i, y - 8], [x - 40 + 30 * i, y]], [False] * 3, B.ink, (), [2, 5, 2]) for i in range(5)]
    def bare_wrist(L): i = max(k for k, s in enumerate(L.shapes) if s.kind == "fill" and s.id.startswith("palm")); p = L.shapes[i]; p.P = np.where(p.P[:, 1:] < m.wrist + .3 * m.hand, p.P - [0, 0], p.P); L.shapes = [s for s in L.shapes if s is not p] + [p]
    def fused(L): L.shapes = [s for s in L.shapes if not s.id.startswith("ring") and not (s.on and s.on[0].startswith("ring"))]
    def mitten(L): a, b = (next(s for s in L.shapes if s.id.startswith(n) and s.kind == "fill") for n in ("middle", "index")); a.P, a.corner = b.P + 6, b.corner.copy()
    def paw(L): S = [s for s in L.shapes if len(s.P) and s.P[:, 1].min() > m.wrist - .1 * m.hand]; [setattr(s, "P", (s.P - [m.wrists[part == "arm_l"] + B.ox, m.wrist]) * 1.4 + [m.wrists[part == "arm_l"] + B.ox, m.wrist]) for s in S]
    up = [p for p in B.above(part) if p in B.mine_ and not p.startswith("arm")]; bottom = max([s.P[:, 1].max() for p in up for s in B.layers[p].shapes if len(s.P)], default=0); shows = any(s.P[:, 1].min() < H - 60 < H + 60 < s.P[:, 1].max() for s in keep.shapes if len(s.P)) and part in ("body", "arm_r", "arm_l"); fine = [s for s in keep.shapes if s.kind in ("shade", "ink") and low(s)]
    S0, _, _ = B.gate(part); print(f"{part} as it is: {'passes' if B.passes(part, S0) else 'FAILS'}  " + " ".join(f"{k} {v:g}" for k, v in S0.items())); base = [re.sub(r"[\d.]+", "", w) for _, _, w in B.extra(part)]
    for f, gate, able in ((slipped, "join", shows), (stops, "join", shows), (short, "proportion", legs or arm), (one, "proportion", legs), (fat, "proportion", legs), (heavy, "ink", True), (flat, "ink", legs and fine), (scribble, "ink", part != "body"), (gaudy, "palette", True), (low_, "proportion", bool(up) and not arm), (corner, "proportion", bool(up) and not arm and not legs), (pipe, "proportion", legs), (vinyl, "ink", legs), (knuckly, "hand", arm), (bare_wrist, "hand", arm), (fused, "hand", arm), (mitten, "hand", arm), (paw, "hand", arm)):
        if not able: print(f"  {f.__name__.strip('_'):9} -"); continue
        B.layers[part] = copy.deepcopy(keep); f(B.layers[part]); X = B.extra(part); got = [w for _, _, w in X if w.startswith(gate) and re.sub(r"[\d.]+", "", w) not in base]; ok = bool(got); n += ok; c += 1; print(f"  {f.__name__.strip('_'):9} {'caught' if ok else 'MISSED'} by {gate:11} {got[0][:110] if got else ''}")
    B.layers[part] = keep; print(f"{n} of {c} caught"); return n == c


# -- the whole of it ----------------------------------------------------------------------------------------------------
def waves(parts, only=None):
    """back to front -> what is drawn at the same time, front to back: the torso first, for everything goes on under it; one arm, for the other takes its hand from it; then the rest"""
    P = [p for p in parts[::-1] if only is None or p in only]; W = [[["body"]], [["arm_r"]], [["arm_l"]]]; rest = [p for p in P if p not in ("body", "arm_r", "arm_l")]; W = [w for w in W if w[0][0] in P]
    for p in rest: (W[-1] if W and W[-1][0] == ["arm_l"] and len(W[-1]) == 1 else W.append([]) or W[-1]).append([p])
    return W


def score(S): return S["found"] + S["colour"] - S["false"] - .01 * min(S["blob"], 2000) - .02 * min(S.get("bare", 0), 2000) - 4 * S.get("new", 0)


def main(a):
    c = Cast(a.run); d = f"{a.dir}/whole"; D = c.run / d; D.mkdir(parents=True, exist_ok=True); t0 = time.time(); total = []; only = a.only and a.only.split(",")
    if not c.opt("whole"): sys.exit(f"kirie: runs/{c.name}/cast.toml has no [whole]: say there how tall she is, how she is built and what she wears below the picture's edge (docs/CAST.md)")
    if not (c.run / "face.json").exists(): from . import face; face.measure(c)
    clock = lambda: f"{(time.time() - t0) / 60:5.1f} min"; names = list(sheets(c)); say_ = lambda s: "  ".join(f"{k} {s[k]:g}" for k in ("found", "false", "colour", "blob", "bare", "new", "shapes") if k in s)
    def session(parts, by, mend=False, say="", tag=""):
        z = f"{d}/_{parts[0]}{tag}"; (c.run / z).mkdir(parents=True, exist_ok=True); q = [sys.executable, "-m", "kirie.easel_run", str(c.run), ",".join(parts), "--whole", "--by", by, "--dir", z, "--seed", d, "--minutes", str(a.minutes), *(["--mend"] if mend or say else []), *(["--say", say] if say else [])]; r = subprocess.run(q, capture_output=True, text=True, cwd=ROOT)
        if r.returncode: print(f"  {parts}: {r.stderr[-600:]}", flush=True); return None
        R = json.loads(r.stdout.strip().splitlines()[-1]); total.append(dict(R, what=f"{parts[0]}{tag}")); return R, c.run / z
    def keep(p, z, force=False):
        """the new drawing of a part takes the old one's place, unless it is worse"""
        f, n = D / f"{p}.txt", z / f"{p}.txt"
        if not n.exists() or not n.read_text().strip(): return False
        old = f.read_text() if f.exists() else ""; s0 = Tall(str(c.run), dir=d).gate(p)[0] if old.strip() and not force else None; f.write_text(n.read_text()); B = Tall(str(c.run), dir=d); s = B.gate(p)[0]
        if s0 and score(s) < score(s0) - 6: f.write_text(old); print(f"            {p}: no better, the old one stays: {say_(s)}", flush=True); return False
        if old: (D / f"{p}.before.old").write_text(old)
        print(f"{clock()}  {p:12} {say_(s)}{'' if B.passes(p, s) else '   does not pass'}", flush=True); return True
    def end():
        T = dict(minutes=round((time.time() - t0) / 60, 1), dollars=round(sum(r["dollars"] or 0 for r in total), 2), sessions=len(total)); f = D / "total.json"; H = json.loads(f.read_text()) if f.exists() else []; f.write_text(json.dumps([*H, dict(T, sessions_=total)], indent=1)); print(json.dumps(T), flush=True)
        if not a.no_export: Tall(str(c.run), dir=d).export()
    asked = {a.ask[0]: f"- {a.ask[1]}"} if a.ask else {}
    if a.fix:                                                                              # what `kirie check` found on the sheets, with its places
        B = Tall(str(c.run), dir=d)
        for x in json.loads((c.run / "report.json").read_text()):
            sh, _, p = x["part"].partition("/")
            if x["ok"] or not x["ticket"] or p not in B.mine_ or x["gate"] in ("place", "veil", "backdrop", "restack"): continue
            s = json.loads((c.run / sh / "sheet.json").read_text())
            for q in x["where"][:3] or [None]: b = q and [q[i] / 100 * s["size"][i % 2] + s["at"][i % 2] + (0 if i % 2 else B.ox) for i in range(4)]; z = q and max(1.8 * max(b[2] - b[0], b[3] - b[1]), 320); asked[p] = asked.get(p, "") + "- " + (f"frame {(b[0] + b[2] - z) / 2:.0f},{(b[1] + b[3] - z) / 2:.0f},{z:.0f}: " if q else "") + x["ticket"] + "\n"
    if asked:
        for p, w in asked.items(): (r := session([p], a.by2, say=w, tag="_3")) and (keep(p, r[1], True) if p != "design" else (D / "design.txt").write_text((r[1] / "design.txt").read_text()))
        end(); return
    if not a.finish:
        if (only is None or "design" in only) and (only or not (D / "design.txt").exists()):
            r = session(["design"], a.by2)
            if r is None or not (r[1] / "design.txt").exists(): sys.exit("  no design came back")
            (D / "design.txt").write_text((r[1] / "design.txt").read_text()); print(f"{clock()}  design       ${r[0]['dollars'] or 0:.2f}", flush=True)
        for w in waves(names, only):
            with ThreadPoolExecutor(3) as ex: res = list(ex.map(lambda p: session(p, a.by), w))
            bad = []
            for ps, r in zip(w, res):
                for p in ps:
                    if r is None or not keep(p, r[1], True): r2 = session([p], a.by); r2 and keep(p, r2[1], True)
                    if (D / f"{p}.txt").exists(): B = Tall(str(c.run), dir=d); B.passes(p, B.gate(p)[0]) or bad.append(p)
            if bad and a.by2:
                with ThreadPoolExecutor(3) as ex: res = list(ex.map(lambda p: session([p], a.by2, True, tag="_2"), bad))
                for p, r in zip(bad, res): r and keep(p, r[1])
    if only: end(); return
    B = Tall(str(c.run), dir=d)
    if a.finish and (bad := [p for p in names if p in B.layers and not B.passes(p, B.gate(p)[0])]):
        with ThreadPoolExecutor(3) as ex: res = list(ex.map(lambda p: session([p], a.by2, True, tag="_2"), bad))
        for p, r in zip(bad, res): r and keep(p, r[1])
    for n in range(a.reviews):                                                             # the finished figure before somebody who has never seen it
        F, cost = review(str(c.run), d, a.by2); total.append(dict(dollars=cost, what=f"review {n + 1}")); B = Tall(str(c.run), dir=d); W = [(p, w) for _, p, w in B.whole() if p in B.mine_]; (D / f"faults_{n + 1}.json").write_text(json.dumps(F, indent=1)); print(f"{clock()}  review {n + 1}: {len(F)} faults, ${cost:.2f}", flush=True); [print(f"      {f['weight']} {f['part']}: {f['words']}", flush=True) for f in F]; by_part = {}
        for f in F:
            if f["part"] in B.mine_ and (f.get("weight") or 1) >= 2: by_part.setdefault(f["part"], []).append(f"- frame {Board._f(f['frame'])}: {f['words']}")
        for p, w in W: by_part.setdefault(p, []).append(f"- {w}")
        if not by_part: break
        with ThreadPoolExecutor(3) as ex: res = list(ex.map(lambda q: (q[0], session([q[0]], a.by2, say="\n".join(q[1][:8]), tag=f"_r{n + 1}")), by_part.items()))
        for p, r in res: r and keep(p, r[1])
    end()


if __name__ == "__main__":
    if "--serve-review" in sys.argv:
        ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("--dir"); ap.add_argument("--serve-review"); ap.add_argument("--arms"); a = ap.parse_args(); import pathlib; from . import easel_arms
        fr = easel.FRAME; easel.serve(lambda: Review(easel_arms.Raised(a.run, a.arms, dir=a.dir) if a.arms else Tall(a.run, dir=a.dir), pathlib.Path(a.serve_review)), f"{a.serve_review}.log", [dict(name="look", description="See a square window of the picture as 1000 x 1000 pixels. Several at once are fine.", inputSchema=dict(type="object", properties=dict(frame=fr), required=["frame"])),
            dict(name="fault", description="Write one fault down.", inputSchema=dict(type="object", properties=dict(part=dict(type="string", description="its name alone, as in the list of parts"), frame=fr, words=dict(type="string"), weight=dict(type="integer", minimum=1, maximum=3)), required=["part", "frame", "words", "weight"])), dict(name="end", description="You are finished.", inputSchema=dict(type="object", properties={}))])
    else: from .easel_all import main as all_; all_([*sys.argv[1:], "--whole"])
