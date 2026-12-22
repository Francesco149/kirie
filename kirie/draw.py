"""Drawing instead of painting: a cel as shapes that a language model writes down, point by point, and code renders.

A part is a list of shapes, back to front, one line each (docs/DRAW.md):

    hair   fill #D9E8DA : 120,400 180,260! 300,210 ...        a closed shape; `!` after a point: a corner, else the curve runs through it smoothly
    s1     shade hair #A9BFAE : 200,300 240,380 ...           closed, seen only on `hair`
    l1     ink 2-7-1 : 210,220 260,300 280,420                an open stroke: its width at its start, middle and end
    o1     edge hair 7 2-9                                    ink along the outline of `hair`, here from its 2nd point to its 9th
    del l1

A colour left out is read off the master under the shape. Points are written in a frame: a square window of the master, 1000 units wide, shown to
the model as a picture of 1000 x 1000 pixels, so a place it sees is a place it can write. Kept is the place in the master.

The model says what a line is and where it runs; `snap` moves a line that is nearly on the master's own line onto it, to a fraction of a pixel, and
reads its width there. What the master does not show (what lies under something else) stays as the model drew it."""
import json, re
from collections import OrderedDict
import cv2
import numpy as np
from scipy import ndimage as nd
from PIL import Image

INK = (20, 20, 26)
lab = lambda a: cv2.cvtColor(np.asarray(a, np.float32) / 255, cv2.COLOR_RGB2LAB)
rgb = lambda s: tuple(int(s.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4))
hexa = lambda c: "#%02X%02X%02X" % tuple(int(round(float(v))) for v in c[:3])


# -- curves ------------------------------------------------------------------------------------------------------------
def _span(P, closed):
    """a smooth curve through points -> cubic pieces (n, 4, 2). Centripetal: no loops, no overshoot where points lie close together"""
    n = len(P)
    if n == 2 and not closed: a, b = P; return np.array([[a, a + (b - a) / 3, b - (b - a) / 3, b]])
    Q = np.vstack([P[-1], P, P[0], P[1]]) if closed else np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]]); out = []
    for i in range(n if closed else n - 1):
        p0, p1, p2, p3 = Q[i:i + 4]; d1, d2, d3 = (max(np.hypot(*v) ** .5, 1e-3) for v in (p1 - p0, p2 - p1, p3 - p2))
        a = (d1 * d1 * p2 - d2 * d2 * p0 + (2 * d1 * d1 + 3 * d1 * d2 + d2 * d2) * p1) / (3 * d1 * (d1 + d2)); b = (d3 * d3 * p1 - d2 * d2 * p3 + (2 * d3 * d3 + 3 * d3 * d2 + d2 * d2) * p2) / (3 * d3 * (d3 + d2)); out.append([p1, a, b, p2])
    return np.array(out)


def pieces(P, corner, closed):
    """-> cubic pieces, one from each point to the next"""
    P = np.asarray(P, float); c = np.flatnonzero(corner)
    if closed and len(c): P = np.roll(P, -c[0], 0); k = np.roll(corner, -c[0]); P = np.vstack([P, P[0]]); k = np.r_[k, True]; r = c[0]
    elif closed: return _span(P, True)
    else: k = np.array(corner, bool).copy(); r = 0
    k[[0, -1]] = True; at = np.flatnonzero(k); B = np.vstack([_span(P[a:b + 1], False) for a, b in zip(at[:-1], at[1:])]); return np.roll(B, r, 0)


def sample(B, step=2.0):
    """-> points along the curve, and where each lies: piece + fraction"""
    B = np.asarray(B); n = np.maximum(2, np.ceil(np.sqrt((np.diff(B, axis=1) ** 2).sum(-1)).sum(1) / step)).astype(int); i = np.repeat(np.arange(len(B)), n); u = (np.arange(n.sum()) - np.r_[0, np.cumsum(n)[:-1]][i]) / n[i]; t = u[:, None]; a, b, c, d = B[i].transpose(1, 0, 2)
    return np.vstack([(1 - t) ** 3 * a + 3 * (1 - t) ** 2 * t * b + 3 * (1 - t) * t * t * c + t ** 3 * d, B[-1][3][None]]), np.r_[i + u, len(B)]


_ways, _views = OrderedDict(), OrderedDict()                                                # what was worked out a moment ago: a judge asks for the same curve and the same view many times


def _kept(d, k, make, most):
    if k in d: d.move_to_end(k); return d[k]
    d[k] = v = make()
    if len(d) > most: d.popitem(last=False)
    return v


class Shape:
    def __init__(self, id, kind, P, corner, color=None, on=(), width=None, part=None, alpha=1.0, blur=0.0, to=None, span=None):
        self.id, self.kind, self.P, self.corner, self.color, self.on, self.width, self.alpha, self.blur, self.to, self.span = id, kind, np.asarray(P, float).reshape(-1, 2), np.asarray(corner, bool), color, tuple(on), width, alpha, blur, to, span
        self.rimw = None                                                                  # of a closed shape: how wide the master's ink is along its outline, a number a point (0: not found)
    closed = property(lambda s: s.kind in ("fill", "shade"))
    def curve(self, step=2.0): return _kept(_ways, (self.P.tobytes(), self.corner.tobytes(), self.closed, step), lambda: sample(pieces(self.P, self.corner, self.closed), step), 6000)
    def widths(self, u):
        """the stroke's width at places along it: given at its points (one a point) or as start-middle-end"""
        w = np.asarray(self.width, float); x = np.linspace(0, len(self.P) - 1, len(w)); return np.interp(u, x, w)


def _stroke(P, W, scale):
    """the area of a stroke of changing width -> polygons that overlap (drawn into one mask)"""
    T = np.gradient(P, axis=0) if len(P) > 2 else np.repeat((P[-1] - P[0])[None], len(P), 0); N = np.c_[-T[:, 1], T[:, 0]]; N /= np.maximum(np.hypot(*N.T), 1e-9)[:, None]; h = W[:, None] / 2 * scale; return P + N * h, P - N * h


class Layer:
    """one part: its shapes, back to front"""
    def __init__(self, name): self.name, self.shapes = name, []
    def __getitem__(self, id): return next((s for s in self.shapes if s.id == id), None)

    def render(self, at, scale, size, ss=2):
        """a window of the part: (premultiplied colour, alpha). Not to be written into: the next one who asks gets the same"""
        return _kept(_views, (self.text(), tuple(map(float, at)), float(scale), tuple(size), ss), lambda: self._render(at, scale, size, ss), 16)

    def _render(self, at, scale, size, ss):
        """-> RGBA float, not premultiplied-free: (premultiplied colour, alpha) of a window. at: its corner in the master, scale: master pixels to one of its pixels, size: (w, h)"""
        w, h = size[0] * ss, size[1] * ss; k = ss / scale; C, A = np.zeros((h, w, 3), np.float32), np.zeros((h, w), np.float32); at = np.asarray(at, float); masks = {}; go = lambda P: (np.asarray(P) - at) * k; st = max(1.2, 1.2 * scale)
        for s in self.shapes:
            q = self[s.on[0]] if s.kind == "edge" and s.on else s
            if q is not None and len(q.P): a, b = q.P.min(0), q.P.max(0); far = .3 * float((b - a).max()) + 40 + 3 * s.blur + float(np.max(s.width if s.width is not None else 0)); lo, hi = at - far, at + np.array(size) * scale + far
            if q is not None and len(q.P) and ((b < lo).any() or (a > hi).any()): continue  # nowhere near this window
            W = None
            if s.kind == "edge":
                b = self[s.on[0]] if s.on else None
                if b is None: continue
                P, W = self.rim(s, b, st)
            else:
                P, u = s.curve(st)
                if s.kind == "ink": W = s.widths(u)
            if len(P) < 2 or s.closed and len(s.P) < 3: continue
            G = go(P); m0 = (0 if W is None else float(np.max(W)) * k / 2) + 3 * s.blur * k + 3; x0, y0 = np.floor(G.min(0) - m0).astype(int); x1, y1 = np.ceil(G.max(0) + m0).astype(int) + 1; x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
            if x1 <= x0 or y1 <= y0: continue
            z = (slice(y0, y1), slice(x0, x1)); m = np.zeros((y1 - y0, x1 - x0), np.uint8); G = G - [x0, y0]
            if s.closed: cv2.fillPoly(m, [np.round(G * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
            else:
                L, R = _stroke(G, np.maximum(W * k, .6), 1.0); q = np.round(np.stack([L[:-1], L[1:], R[1:], R[:-1]], 1) * 16).astype(np.int32); inside = (G[:, 0] > -60) & (G[:, 0] < x1 - x0 + 60) & (G[:, 1] > -60) & (G[:, 1] < y1 - y0 + 60); g16 = np.round(G * 16).astype(int).tolist(); r16 = np.round(W * k * 8).astype(int).tolist()
                for i in np.flatnonzero(inside[:-1] | inside[1:]).tolist(): cv2.fillConvexPoly(m, q[i], 255, cv2.LINE_AA, 4); r16[i] > 17 and cv2.circle(m, g16[i], r16[i], 255, -1, cv2.LINE_AA, 4)
            m = m.astype(np.float32) / 255; m = (cv2.GaussianBlur(m, (0, 0), s.blur * k) if s.blur else m) * s.alpha
            if s.on and s.kind != "edge": b = [masks[i][z] for i in s.on if i in masks]; m = m * np.maximum.reduce(b) if b else m * 0
            if s.kind == "fill": masks[s.id] = np.zeros((h, w), np.float32); masks[s.id][z] = m
            col = np.array(s.color if s.color is not None else INK, np.float32)
            if s.to is not None: c2, p, q_ = s.to; p, q_ = go([p, q_]); d = q_ - p; yy, xx = np.mgrid[y0:y1, x0:x1]; t = np.clip(((xx - p[0]) * d[0] + (yy - p[1]) * d[1]) / max(d @ d, 1e-6), 0, 1)[..., None]; col = col * (1 - t) + np.array(c2, np.float32) * t
            C[z] = C[z] * (1 - m[..., None]) + col * m[..., None]; A[z] = A[z] * (1 - m) + m
        return (cv2.resize(C, size, interpolation=cv2.INTER_AREA), cv2.resize(A, size, interpolation=cv2.INTER_AREA)) if ss > 1 else (C, A)

    def rim(self, s, b, step=2.0):
        """the way of an `edge` along its shape, and its width: as the master has it where that was found, else as said"""
        P, u = b.curve(step); n = len(b.P); given = np.asarray(s.width, float)
        if s.span:
            a, z = s.span
            if a < z: k = (u >= a) & (u <= z); P, u = P[k], u[k]
            else: P, u = np.vstack([P[u >= a], P[u <= z]]), np.r_[u[u >= a], u[u <= z] + n]
        W = np.interp(np.linspace(0, 1, len(P)), np.linspace(0, 1, len(given)), given) if len(given) > 1 else np.full(len(P), given[0])
        if b.rimw is not None and len(P): m = np.interp(u % n, np.arange(n + 1), np.r_[b.rimw, b.rimw[0]]); W = np.where(m > 0, m, W); W = nd.gaussian_filter1d(W, 6 / step, mode="nearest")
        for c in np.flatnonzero(b.corner):                                                 # at a sharp tip two lines run into one: each gives half
            i = int(np.argmin(np.abs(u % n - c))) if len(P) else 0
            if 6 < i < len(P) - 7: v, w = P[i - 6] - P[i], P[i + 6] - P[i]; a = np.degrees(np.arccos(np.clip(v @ w / max(np.hypot(*v) * np.hypot(*w), 1e-6), -1, 1))); t = np.hypot(*(P - P[i]).T) / max(1.6 * W[i], 1e-6) if a < 70 else None; W = W if t is None else W * (1 - (.62 - .62 * a / 70) * np.exp(-t * t))
        return P, W

    # -- on disk: the same language, in master pixels
    def text(self):
        out = []
        for s in self.shapes:
            pts = " ".join(f"{x:.1f},{y:.1f}{'!' if c else ''}" for (x, y), c in zip(s.P, s.corner)); w = "-".join(f"{v:.1f}" for v in s.width) if s.width is not None else ""
            opt = "".join([f" a {s.alpha:g}" if s.alpha != 1 else "", f" blur {s.blur:.1f}" if s.blur else "", f" to {hexa(s.to[0])} {s.to[1][0]:.1f},{s.to[1][1]:.1f} {s.to[2][0]:.1f},{s.to[2][1]:.1f}" if s.to else "", " rim " + "-".join(f"{v:.1f}" for v in s.rimw) if s.rimw is not None else ""]); col = hexa(s.color) if s.color is not None else ""
            out.append(f"{s.id} edge {s.on[0]} {w}{f' {s.span[0] + 1:g}-{s.span[1] + 1:g}' if s.span else ''} {col}{opt}" if s.kind == "edge" else f"{s.id} {s.kind} {','.join(s.on) + ' ' if s.kind == 'shade' else ''}{w + ' ' if w else ''}{col}{' in ' + ','.join(s.on) if s.kind == 'ink' and s.on else ''}{opt} : {pts}")
        return "\n".join(out) + "\n"

    def svg(self, size):
        """for any vector program: fills and clipped shades as curves, strokes as their outlines"""
        W, H = size; d = lambda B: f"M{B[0][0][0]:.1f} {B[0][0][1]:.1f}" + "".join(f"C{b[0]:.1f} {b[1]:.1f} {c[0]:.1f} {c[1]:.1f} {e[0]:.1f} {e[1]:.1f}" for _, b, c, e in B); out, defs = [], []
        for s in self.shapes:
            if s.kind == "fill" and len(s.P) > 2: defs.append(f'<clipPath id="c-{s.id}"><path d="{d(pieces(s.P, s.corner, True))}Z"/></clipPath>')
        for s in self.shapes:
            fill = hexa(s.color if s.color is not None else INK); op = f' opacity="{s.alpha:g}"' if s.alpha != 1 else ""
            if s.closed: body = f'<path id="{s.id}" d="{d(pieces(s.P, s.corner, True))}Z" fill="{fill}"{op}/>' if len(s.P) > 2 else ""
            else:
                b = self[s.on[0]] if s.kind == "edge" and s.on else s
                if b is None: continue
                if s.kind == "edge": P, W_ = self.rim(s, b, 3.0)
                else: P, u = b.curve(3.0); W_ = s.widths(u)
                if len(P) < 2: continue
                L, R = _stroke(P, W_, 1.0); body = f'<path id="{s.id}" d="M' + "L".join(f"{x:.1f} {y:.1f}" for x, y in np.vstack([L, R[::-1]])) + f'Z" fill="{fill}"{op}/>'
            clip = s.on[0] if s.on and s.kind != "edge" else None; out.append(f'<g clip-path="url(#c-{clip})">{body}</g>' if clip else body)
        return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}"><defs>{"".join(defs)}</defs>\n' + "\n".join(out) + "\n</svg>\n"


# -- reading the language ----------------------------------------------------------------------------------------------
NUM = r"-?\d+(?:\.\d+)?"
PT = re.compile(rf"^({NUM}),({NUM})(!?)$")


def parse(line, frame=(0, 0, 1.0)):
    """one line -> Shape, or ("del", id). frame: corner and scale of the window its points are written in. Raises ValueError with words the writer can use"""
    x0, y0, k = frame; head, _, tail = line.partition(":"); t = head.split()
    if len(t) == 2 and t[0] == "del": return "del", t[1]
    if len(t) < 2 or t[1] not in ("fill", "shade", "ink", "edge"): raise ValueError("a line is `ID fill|shade|ink|edge ... : x,y x,y ...` or `del ID`")
    id, kind, t = t[0], t[1], t[2:]; pt = lambda s: (float(s[0]) * k + x0, float(s[1]) * k + y0); o = {}; on, width, color, span, rim = (), None, None, None, None
    if kind in ("shade", "edge"):
        if not t: raise ValueError(f"`{kind}` needs the shape it lies on: `{id} {kind} SHAPE ...`")
        on = tuple(t.pop(0).split(","))
    while t:
        w = t.pop(0)
        if re.fullmatch(r"#[0-9A-Fa-f]{6}", w): color = rgb(w)
        elif w == "in" and t: on = tuple(t.pop(0).split(","))
        elif w == "a" and t: o["alpha"] = float(t.pop(0))
        elif w == "blur" and t: o["blur"] = float(t.pop(0)) * k
        elif w == "rim" and t: rim = [float(q) for q in t.pop(0).split("-")]
        elif w == "to" and len(t) >= 3: c, p, q = t.pop(0), PT.match(t.pop(0)), PT.match(t.pop(0)); o["to"] = (rgb(c), pt(p.groups()), pt(q.groups()))
        elif re.fullmatch(rf"{NUM}(-{NUM})*", w) and kind in ("ink", "edge"):
            v = [float(q) for q in w.split("-")]
            if width is None: width = [q * k for q in v]
            elif kind == "edge" and len(v) == 2: span = (v[0] - 1, v[1] - 1)
            else: raise ValueError(f"two widths: {w}")
        else: raise ValueError(f"cannot read `{w}`")
    P, C = [], []
    for w in tail.replace(";", " ").split():
        m = PT.match(w)
        if not m: raise ValueError(f"`{w}` is not a point: x,y (or x,y! for a corner)")
        P.append(pt(m.groups())); C.append(bool(m[3]))
    if len(P) > 2 and kind in ("fill", "shade") and np.hypot(*(np.subtract(P[0], P[-1]))) < .5 * k: P.pop(); C.pop()
    if kind != "edge" and len(P) < (3 if kind in ("fill", "shade") else 2): raise ValueError(f"`{id}` has too few points")
    if kind in ("ink", "edge") and width is None: width = [6 * k] if kind == "edge" else [2 * k, 6 * k, 2 * k]
    S = Shape(id, kind, P, C, color, on, width, span=span, **o); S.rimw = np.array(rim) if rim and len(rim) == len(P) else None; return S


# -- onto the master's own lines ----------------------------------------------------------------------------------------
def _snake(cost, stiff):
    """the smoothest cheap way through a table of costs (samples x offsets)"""
    n, m = cost.shape; D = cost[0].copy(); back = np.zeros((n, m), np.int16); j = np.arange(m); reach = 3; pad = 1e6
    for i in range(1, n):
        c = np.stack([np.r_[np.full(max(0, s), pad), D[max(0, -s):m - max(0, s)], np.full(max(0, -s), pad)] + stiff * s * s for s in range(-reach, reach + 1)]); b = c.argmin(0); back[i] = np.clip(j - (b - reach), 0, m - 1); D = c[b, j] + cost[i]
    o = np.empty(n, int); o[-1] = D.argmin()
    for i in range(n - 1, 0, -1): o[i - 1] = back[i, o[i]]
    return o


class Snap:
    def __init__(self, master_lab, ink=INK, line=9.0):
        self.M = master_lab; self.H, self.W = master_lab.shape[:2]; self.ink = lab(np.array([[ink]], np.float32))[0, 0]; self.line = line

    def _look(self, S, N, off):
        X, Y = S[:, 0, None] + N[:, 0, None] * off, S[:, 1, None] + N[:, 1, None] * off; return cv2.remap(self.M, X.astype(np.float32), Y.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def __call__(self, s, r, hidden=None):
        """moves a shape onto the master where the master shows it. r: how far at most. hidden(points) -> bool: covered by what is drawn already. -> (share that found something, how far it moved)"""
        B = pieces(s.P, s.corner, s.closed); step = 2.0; S, u = sample(B, step); S, u = (S[:-1], u[:-1]) if s.closed else (S, u)
        if len(S) < 4: return 0.0, 0.0
        T = (np.roll(S, -1, 0) - np.roll(S, 1, 0)) if s.closed else np.gradient(S, axis=0); N = np.c_[-T[:, 1], T[:, 0]] / np.maximum(np.hypot(*T.T), 1e-9)[:, None]
        if s.closed and ((S[:, 0] * np.roll(S[:, 1], -1) - S[:, 1] * np.roll(S[:, 0], -1)).sum() > 0): N = -N      # outwards
        q = .5; off = np.arange(-r, r + q / 2, q); m = len(off); pad = 24; wide = np.arange(-r - pad, r + pad + q / 2, q); L = self._look(S, N, wide); i0 = int(round(pad / q)); de = lambda c: np.sqrt(((L - c) ** 2).sum(-1))
        def box(D, a, b): c = np.c_[np.zeros(len(D)), np.cumsum(D, 1)]; a, b = int(round(a / q)), int(round(b / q)); i = np.arange(m) + i0; return (c[:, i + b + 1] - c[:, i + a]) / (b - a + 1)
        def ridge(D, w): out = np.minimum(box(D, w / 2 + 1.5, w / 2 + 5), box(D, -w / 2 - 5, -w / 2 - 1.5)); inn = box(D, -w / 2 + 1, w / 2 - 1) if w > 3 else box(D, -.5, .5); return inn - .8 * np.minimum(out, 34), inn, out
        ink = lab(np.array([[s.color if s.color is not None else INK]], np.float32))[0, 0]
        if s.kind == "ink": W = np.clip(s.widths(u), 2.0, 40); D = de(ink); R_ = [ridge(D, w) for w in (np.unique(np.round(np.percentile(W, (30, 70)))))]; cost = np.minimum.reduce([a for a, _, _ in R_]); inn = np.minimum.reduce([a for _, a, _ in R_]); out = np.maximum.reduce([a for *_, a in R_]); found = lambda k: (inn[k] < 24) & (out[k] > 10)
        else:
            # its outline lies in the middle of an inked line of any width (dark, and outside of it not; if the inside is dark too, that is a shadow), or where its colour ends
            c = lab(np.array([[s.color]], np.float32))[0, 0]; Df = de(c); i_, o_ = box(Df, -6, -1.5), box(Df, 1.5, 6); cost = i_ - .8 * np.minimum(o_, 34); ok_ = (i_ < 14) & (o_ > 8); D = de(self.ink); inn = out = np.zeros_like(cost); rimw = np.zeros_like(cost)
            if s.kind == "fill":
                for w in self.line * np.array([.6, .85, 1.2, 1.7, 2.4]):
                    a_, b_, i2 = box(D, w / 2 + 1.5, w / 2 + 5), box(D, -w / 2 - 5, -w / 2 - 1.5), box(D, -w / 2 + .5, w / 2 - .5); rc = i2 - .55 * np.minimum(a_, 34) - .45 * np.minimum(b_, 34); hit = (i2 < 20) & (a_ > 12); better = rc < cost; cost = np.where(better, rc, cost); ok_ = np.where(better, hit, ok_); rimw = np.where(better & hit & (b_ > 12), w, np.where(better, 0, rimw))
            found = lambda k: ok_[k]
        cost = cost + .10 * np.abs(off)[None] * (8 / r)                                    # of two lines the nearer
        cov = hidden(S) if hidden is not None else np.zeros(len(S), bool); cost = np.where(cov[:, None], .02 * off[None] ** 2, cost)
        o = _snake(np.vstack([cost, cost]) if s.closed else cost, 2.2); o = o[len(S) // 2:len(S) // 2 + len(S)] if s.closed else o; o = np.roll(o, len(S) // 2) if s.closed else o; k = (np.arange(len(S)), o); ok = found(k) & ~cov; ok = nd.binary_opening(ok, iterations=2) if len(ok) > 8 else ok
        x = np.arange(len(S)); d = off[o]; md = nd.median_filter(d, 41, mode="wrap" if s.closed else "nearest"); bend = np.zeros(len(S), bool); at_ = np.searchsorted(u, np.flatnonzero(s.corner)); bend[at_[at_ < len(S)]] = True; bend = nd.binary_dilation(bend, iterations=12) if bend.any() else bend; ok &= bend | (np.abs(d - md) < max(2.0, .22 * r))      # where another line crosses, the way must not jump onto it for a moment; at corners it may
        if ok.mean() < .12: return float(ok.mean()), 0.0
        if s.closed: z = np.flatnonzero(ok); d = np.interp(x, np.r_[z - len(S), z, z + len(S)], np.tile(d[z], 3)); near = nd.distance_transform_edt(~np.tile(ok, 3))[len(S):2 * len(S)] if not ok.all() else np.zeros(len(S))
        else: z = np.flatnonzero(ok); d = np.interp(x, z, d[z]); near = nd.distance_transform_edt(~ok) if not ok.all() else np.zeros(len(S))
        d = d * np.exp(-np.maximum(near * step - 5 * r, 0) / (6 * r));     # over a gap it goes on as its neighbours do; far from anything found the model's own place holds
        d = nd.gaussian_filter1d(d, 6.0, mode="wrap" if s.closed else "nearest"); Q = S + N * d[:, None]
        if s.kind == "ink" and s.width is not None:                                        # its width, where the master shows it
            th = np.maximum(.5 * np.minimum(out[k], 60), 9); c0 = o + i0; w = np.zeros(len(S)); alive = np.ones((2, len(S)), bool)
            for t in range(1, int(20 / q)):
                for a, sg in enumerate((1, -1)): j = np.clip(c0 + sg * t, 0, L.shape[1] - 1); alive[a] &= D[np.arange(len(S)), j] < th; w += alive[a] * q
            w = np.where(ok, w + q, s.widths(u)); w = nd.gaussian_filter1d(nd.median_filter(w, 15, mode="nearest"), 5, mode="nearest")
        # its own points on the new way, and more where it bends between them
        at = np.arange(len(s.P), dtype=float) if not s.closed else np.arange(len(s.P), dtype=float); U = np.r_[u, len(s.P)] if s.closed else u; QQ = np.vstack([Q, Q[:1]]) if s.closed else Q; f = lambda v: np.c_[np.interp(v, U, QQ[:, 0]), np.interp(v, U, QQ[:, 1])]; keep, cn = list(at), list(s.corner)
        for _ in range(4):
            P = f(np.array(keep)); C, cu = sample(pieces(P, cn, s.closed), step); kk = np.array(keep + [len(s.P)]) if s.closed else np.array(keep); w_ = f(np.interp(cu, np.arange(len(kk)), kk)); e = np.hypot(*(C - w_).T); new = []
            for a in range(len(kk) - 1):
                z = (cu >= a) & (cu < a + 1)
                if z.sum() > 9 and e[z].max() > 1.6: new.append(float(np.interp(a + .5, np.arange(len(kk)), kk)))
            if not new or len(keep) > 4 * len(s.P) + 8: break
            a = sorted([(v, c) for v, c in zip(keep, cn)] + [(v, False) for v in new]); keep, cn = [v for v, _ in a], [c for _, c in a]
        s.P, s.corner = f(np.array(keep)), np.array(cn, bool)
        if s.kind == "fill":                                                              # how wide the ink is there: outwards and inwards from the middle, as far as it is dark
            dark = D < 26; c0 = o + i0; w = np.zeros((2, len(S))); alive = np.ones((2, len(S)), bool)
            for t in range(1, int(18 / q)):
                for a, sg in enumerate((1, -1)): j = np.clip(c0 + sg * t, 0, L.shape[1] - 1); alive[a] &= dark[np.arange(len(S)), j]; w[a] += alive[a] * q
            two = (rimw[k] > 0) & ok; w = w.sum(0) + q; md = float(np.percentile(w[two], 40)) if two.sum() > 5 else 0.0; w = np.where(two, np.clip(w, .5 * md, 1.3 * md), np.where(ok & dark[np.arange(len(S)), c0], md, 0)); near_ = lambda v: (lambda i: float(np.median(i)) if len(i) else 0.0)(w[(np.abs(u - v) < .35) & (w > 0)]); s.rimw = np.array([near_(v) for v in keep]); z = s.rimw > 0; s.rimw = np.where(z, np.where(z, nd.median_filter(np.where(z, s.rimw, md), 3, mode="wrap"), 0), 0)      # one point beside a junction does not make the line fat
        if s.kind == "ink": s.width = [max(1.0, float(v)) for v in np.interp(keep, u, w)]
        return float(ok.mean()), float(np.abs(d[ok]).mean())

    def follow(self, s, hidden=None):
        """the last hand on a line that lies on the master's already: its middle and its width are read off the master's two edges, all along, so it swells and tapers as the artist's does. Where the line runs
        into something dark, or something lies over it, it goes on as it did. -> share of it that was read"""
        if s.kind not in ("fill", "ink") or s.blur or s.alpha != 1 or len(s.P) < 2: return 0.0
        step = 1.5; B = pieces(s.P, s.corner, s.closed); S, u = sample(B, step); S, u = (S[:-1], u[:-1]) if s.closed else (S, u); n = len(S)
        if n < 12: return 0.0
        wrap = "wrap" if s.closed else "nearest"; T = (np.roll(S, -2, 0) - np.roll(S, 2, 0)) if s.closed else np.gradient(S, axis=0); N = np.c_[-T[:, 1], T[:, 0]] / np.maximum(np.hypot(*T.T), 1e-9)[:, None]
        q = .5; w0 = self.line; far = 3.2 * w0; off = np.arange(-far, far + q / 2, q); mid = len(off) // 2; L = self._look(S, N, off); ink = self.ink if s.kind == "fill" or s.color is None else lab(np.array([[s.color]], np.float32))[0, 0]; D = np.sqrt(((L - ink) ** 2).sum(-1)); row = np.arange(n)
        near = int(round(.7 * w0 / q)); band = D[:, mid - near:mid + near + 1] + .15 * np.abs(off[mid - near:mid + near + 1])[None]; c0 = band.argmin(1) + mid - near; ok = D[row, c0] < 16; E = np.zeros((2, n))
        for a, sg in enumerate((1, -1)):                                                    # from the darkest place outwards: where it is half as light as what lies beyond
            i = np.clip(c0[:, None] + sg * np.arange(0, int(2.6 * w0 / q)), 0, len(off) - 1); d = np.take_along_axis(D, i, 1); top = np.maximum.accumulate(d, 1)[:, -1]; th = .5 * np.minimum(top, 70) + .5 * D[row, c0]; ok &= top > 26; over = d > th[:, None]; j = np.maximum(over.argmax(1), 1); hit = over.any(1); ok &= hit; a0, a1 = d[row, j - 1], d[row, j]; E[a] = (j - 1 + np.clip((th - a0) / np.maximum(a1 - a0, 1e-6), 0, 1)) * q
        w = E.sum(0); d = off[c0] + (E[0] - E[1]) / 2; ok &= (w < 2.4 * w0) & (w > .8)
        if hidden is not None: ok &= ~hidden(S)
        k = max(9, int(3 * w0 / step) | 1); ok &= (np.abs(d - nd.median_filter(d, k, mode=wrap)) < .45 * w0) & (np.abs(w - nd.median_filter(w, k, mode=wrap)) < .7 * w0); ok = nd.binary_opening(ok, iterations=2)
        if s.closed and s.corner.any():                                                    # at a corner the cut across the line says nothing
            at = np.searchsorted(u, np.flatnonzero(s.corner)); c = np.zeros(n, bool); c[at[at < n]] = True; ok &= ~nd.binary_dilation(np.tile(c, 3), iterations=max(2, int(.8 * w0 / step)))[n:2 * n]
        if ok.mean() < .08: return float(ok.mean())
        z = np.flatnonzero(ok); x = np.arange(n); full = (lambda v: np.interp(x, np.r_[z - n, z, z + n], np.tile(v[z], 3))) if s.closed else (lambda v: np.interp(x, z, v[z])); gap = nd.distance_transform_edt(~np.tile(ok, 3))[n:2 * n] * step if s.closed else nd.distance_transform_edt(~ok) * step if not ok.all() else np.zeros(n)
        d = full(d) * np.exp(-np.maximum(gap - 4 * w0, 0) / (4 * w0)); d = nd.gaussian_filter1d(d, 3.5 / step * 1.5, mode=wrap); w = nd.gaussian_filter1d(nd.median_filter(full(w), 5, mode=wrap), 2.5, mode=wrap); w = np.where(gap > 8 * w0, 0, w) if s.kind == "fill" else np.where(gap > 4 * w0, np.minimum(w, s.widths(u)), w)
        Q = S + N * d[:, None]; m = len(s.P); U = np.r_[u, m] if s.closed else u; QQ = np.vstack([Q, Q[:1]]) if s.closed else Q; ww = np.r_[w, w[0]] if s.closed else w; f = lambda v: np.c_[np.interp(v, U, QQ[:, 0]), np.interp(v, U, QQ[:, 1])]; g = lambda v: np.interp(v, U, ww); keep, cn = list(np.arange(m, dtype=float)), list(s.corner)
        for _ in range(4):                                                                 # its own points, and more where the way or the width asks for them
            C, cu = sample(pieces(f(np.array(keep)), cn, s.closed), step); kk = np.array(keep + [m]) if s.closed else np.array(keep); v = np.interp(cu, np.arange(len(kk)), kk); e = np.maximum(np.hypot(*(C - f(v)).T), .7 * np.abs(g(v) - np.interp(v, kk, g(kk)))); new = []
            for a in range(len(kk) - 1):
                y = (cu >= a) & (cu < a + 1)
                if y.sum() > 8 and e[y].max() > .9: new.append(float(np.interp(a + .5, np.arange(len(kk)), kk)))
            if not new or len(keep) > 5 * m + 12: break
            a = sorted([(v, c) for v, c in zip(keep, cn)] + [(v, False) for v in new]); keep, cn = [v for v, _ in a], [c for _, c in a]
        # an edge of this shape that ends somewhere counts in its points
        s.remap = (np.arange(m, dtype=float), np.searchsorted(keep, np.arange(m))) ; s.P, s.corner = f(np.array(keep)), np.array(cn, bool)
        if s.kind == "fill": s.rimw = g(np.array(keep))
        else:
            v = g(np.array(keep)); given = np.asarray(s.width, float); x = np.linspace(0, 1, len(keep)); shape = np.interp(x, np.linspace(0, 1, len(given)), given) / max(given.max(), 1e-6)
            for a, r in ((0, x), (-1, 1 - x)):                                             # an end that was meant to be thin runs out
                if given[a] < .6 * given.max(): v = np.minimum(v, v.max() * np.clip(given[a] / given.max() + r / .18, 0, 1))
            s.width = [max(.8, float(q)) for q in v]
        return float(ok.mean())


def reink(layer, snap, hidden=None, held=()):
    """`Snap.follow` on every line of a part, but for those `held`"""
    for s in layer.shapes:
        if s.kind in ("fill", "ink") and s.id not in held: snap.follow(s, hidden)
    for s in layer.shapes:
        if s.kind == "edge" and s.span and (b := layer[s.on[0]]) is not None and getattr(b, "remap", None): a, i = b.remap; s.span = tuple(float(np.interp(v, a, i)) for v in s.span)
    for s in layer.shapes: s.__dict__.pop("remap", None)
