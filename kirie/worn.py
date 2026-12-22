"""What is worn on the head or grows out of it: hats, masks, clips, horns, animal ears. Each is a solid of its own, pinned to the place
where it sits. The pin goes exactly where the hair under it goes; around the pin the thing turns in space, every point at its own depth.
One depth for the whole thing, the obvious way, leaves it sliding over the head like a sticker: its near edge stays behind while the hair
under it moves on. Three shapes are enough (docs/CAST.md):

    lies     a mask, a clip, a bow: a plate that lies on the hair and is tilted the way the hair is under it
    stands   a horn, an animal ear: pinned at its root, turned outwards, as deep at its tip as at its root
    hat      a crown that is round, on a brim that is a disc: its front edge before the face, its sides beside the head
    brim     the far half of that disc, behind the head: its edge lies at the back and goes the other way"""
import numpy as np
from scipy import ndimage as nd
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from . import pose

ss = pose.ss


def inflate(mask):
    """how far a round body with this outline stands out, in cells: a disc gives a ball, a strip a cylinder, a cone a cone"""
    ij = np.full(mask.shape, -1); n = int(mask.sum()); out = np.zeros(mask.shape)
    if not n: return out
    ij[mask] = np.arange(n); p = np.pad(ij, 1, constant_values=-1); y, x = np.nonzero(mask); me = np.arange(n); R, C, V = [me], [me], [np.full(n, 4.0)]
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)): o = p[y + 1 + dy, x + 1 + dx]; k = o >= 0; R.append(me[k]); C.append(o[k]); V.append(np.full(k.sum(), -1.0))
    out[mask] = np.sqrt(np.maximum(spsolve(coo_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), shape=(n, n)).tocsc(), np.full(n, 2.6)), 0)); return out


def reach(a, box, start, length, n=60):
    """how far it is from a place to every other one if you stay on the paint, in `length`s: -> fn(points). A loose tip that hangs over a brim is near it, and yet a long way off"""
    q = length / n; b = _bounds(a, box, 3 * q); X, Y, on = _raster(a, box, q, b); d = np.full(on.shape, np.inf); j, i = int((start[1] - b[1]) / q), int((start[0] - b[0]) / q); ys, xs = np.nonzero(on); k = np.argmin((ys - j) ** 2 + (xs - i) ** 2); now = np.zeros_like(on); now[ys[k], xs[k]] = True; d[now] = 0; ball = np.ones((3, 3), bool); cross = nd.generate_binary_structure(2, 1)
    for t in range(1, 3 * n):                                                              # square and cross in turn: nearly a circle
        new = nd.binary_dilation(now, ball if t % 2 else cross) & on & ~now
        if not new.any(): break
        d[new] = t; now |= new
    d = np.where(np.isfinite(d), d, 3 * n) / n; f = nd.distance_transform_edt(~on, return_distances=False, return_indices=True); d = d[f[0], f[1]]; return lambda P: nd.map_coordinates(d, [(P[:, 1] - b[1]) / q, (P[:, 0] - b[0]) / q], order=0, mode="nearest")


class Solid:
    def __init__(self, H, at, q, Z, pins, ride="hair", gap=None, lean=.4, hold=None, girth=None):
        """at, q, Z: depths (pixels) on a raster of spacing q. pins: [(place, its depth)], one a side for a pair; gap: the half width of the empty middle between the two. hold: where it grows out of the hair, 1 along that line: there it goes with the hair itself"""
        self.hold, self.girth = hold, girth; self.H, self.at, self.q, self.Z, self.pins, self.ride, self.lean = H, np.array(at, float), q, Z, pins, ride, lean; self.mid = np.mean([p[0][0] for p in pins]); self.gap = gap or .3 * H.R

    def z(self, x, y, Z=None): return nd.map_coordinates(self.Z if Z is None else Z, [(np.asarray(y, float) - self.at[1]) / self.q, (np.asarray(x, float) - self.at[0]) / self.q], order=1, mode="nearest")

    def carried(self, A, ax, ay):
        """where the place it is pinned to goes: with the hair there, or (a hat, that sits all round) with the axis of the skull"""
        H = self.H
        if self.ride != "axis": return H.turn(np.array([A]), self.ride, ax, ay)[0]
        a, b = np.sin(pose.YAW * ax / 30), np.sin(pose.PITCH * ay / 30); return np.array([A[0] + pose.AXIS * H.R * a, A[1] + H.R * (.13 * b * float(ss(H.eye, H.crown - .1 * H.H, A[1])) - pose.nod(b))])

    def turn(self, P, ax, ay):
        P = np.asarray(P, float); ya, pi = pose.YAW * ax / 30, pose.PITCH * ay / 30; a, b = np.sin(ya), np.sin(pi); z = self.z(P[:, 0], P[:, 1]); out = []
        for A, zA in self.pins:
            M = self.carried(A, ax, ay); X, Y = (P - A).T; D = z - zA
            keep = np.clip(np.abs(X) / self.girth, 0, 1) ** 4 if self.girth else 0             # what is round all the way does not get narrower when it turns
            out.append(np.stack([M[0] + X * (1 - (1 - np.cos(ya)) * (1 - keep)) + D * a, M[1] + Y * np.cos(pi) - D * b + self.lean * a * b * X], 1))
        Q = out[0]
        if len(out) == 2: h = ss(-self.gap, self.gap, P[:, 0] - self.mid)[:, None]; Q = out[0] * (1 - h) + out[1] * h
        if self.hold is not None: w = self.z(P[:, 0], P[:, 1], self.hold); Q[:, 1] = Q[:, 1] * (1 - w) + self.H.turn(P, self.ride, ax, ay)[:, 1] * w      # up and down only: sideways it slides along the hair's outline, and nobody can see that
        return Q


def _raster(a, box, q, rect):
    """the part's own paint on a coarse raster over rect"""
    x0, y0, x1, y1 = rect; X, Y = np.meshgrid(np.arange(x0, x1 + q, q), np.arange(y0, y1 + q, q)); al = nd.uniform_filter(a[..., 3].astype(np.float32), max(1, int(q / box[2]))); return X, Y, nd.map_coordinates(al, [(Y - box[1]) / box[2], (X - box[0]) / box[2]], order=1, mode="constant") > 110


def _spread(Z, mask, soft=1.5):
    """depths hold only on the paint: the empty cells around it take the nearest one, and no step stays in it"""
    i = nd.distance_transform_edt(~mask, return_distances=False, return_indices=True); return nd.gaussian_filter(Z[i[0], i[1]], soft, mode="nearest")


def _bounds(a, box, pad):
    ys, xs = np.nonzero(a[..., 3] > 8); return xs.min() * box[2] + box[0] - pad, ys.min() * box[2] + box[1] - pad, xs.max() * box[2] + box[0] + pad, ys.max() * box[2] + box[1] + pad


def seated(H, a, box, hair, spec):
    """lies / stands. hair: (picture, box) of what it sits on"""
    R = H.R; q = R / 40; X, Y, on = _raster(a, box, q, _bounds(a, box, .15 * R)); under = nd.map_coordinates((hair[0][..., 3] > 128).astype(np.float32), [(Y - hair[1][1]) / hair[1][2], (X - hair[1][0]) / hair[1][2]], order=0, mode="constant") > .5 if hair else np.zeros_like(on)
    lab, n = nd.label(nd.binary_dilation(on, iterations=2)); size = nd.sum(on, lab, range(1, n + 1)); big = [i + 1 for i in np.argsort(size)[::-1][:2] if size[i] > .3 * size.max()]; pair = len(big) == 2 and np.prod([np.median(X[(lab == i) & on]) - H.cx for i in big]) < 0
    sides = sorted(((lab == i) & on for i in big), key=lambda m: X[m].mean()) if pair else [on]; Z = np.zeros(X.shape); pins = []; own = np.zeros(X.shape, bool); kind = spec.get("shape")
    line = np.where(under, nd.distance_transform_edt(under), nd.distance_transform_edt(~under)) * q if under.any() else None; hold = np.zeros(X.shape)      # how far from the hair's outline
    for m in sides:
        touch = m & under; share = touch.sum() / max(m.sum(), 1); k = kind or ("lies" if share > .42 else "stands"); d = np.hypot(X - H.cx, Y - H.axis)
        edge = m & (line < .05 * R) if under.any() else touch
        c = touch if k == "lies" and share > .1 else edge if edge.sum() > 8 else m & (d <= np.percentile(d[m], 16)); x, y = X[c], Y[c]; A = np.array([x.mean(), y.mean()]); g = lambda u, v: H.hair(u, v) * R      # where it touches; what stands is pinned where it leaves the hair's outline, or a gap opens there when she looks up
        G = np.linalg.lstsq(np.c_[x - A[0], y - A[1], np.ones(len(x))], g(x, y), rcond=None)[0]; zA = float(G[2])
        w = .30 * R; slope = lambda dx, dy: float((g(A[0] + dx, A[1] + dy) - g(A[0] - dx, A[1] - dy)) / (2 * np.hypot(dx, dy)))
        if k == "lies": gx, gy = (np.clip(G[0], -.75, .75), np.clip(G[1], -.35, .35)) if share > .3 else (np.clip(slope(w, 0), -.6, .6), np.clip(slope(0, w), -.25, .25))      # the plane the hair has there; under a small knot: the hair around it
        else: gx = np.clip(slope(w, 0), -.55, .55); gy = float(spec.get("leans", 0.0))
        if k == "stands" and edge is not touch and edge.sum() > 8: hold = np.maximum(hold, np.exp(-(line / (.28 * R)) ** 2) * (nd.distance_transform_edt(~edge) * q < .5 * R))
        if "faces" in spec: gx = -np.tan(np.radians(spec["faces"]))
        up = inflate(m) * q; up = up / max(up.max(), 1e-6) * min(up.max(), .6 * R) * spec.get("round", .45 if k == "lies" else .2); Z[m] = (zA + gx * (X - A[0]) + gy * (Y - A[1]) + up)[m]; i = nd.distance_transform_edt(~m, return_distances=False, return_indices=True); own |= m; pins.append((A, zA + float(np.median(up[c]))))
    gap = None if not pair else .45 * max(X[sides[1]].min() - X[sides[0]].max(), .1 * R); return Solid(H, (X[0, 0], Y[0, 0]), q, _spread(Z, own), pins, gap=gap, hold=nd.gaussian_filter(hold, 1.5) if hold.any() else None)


class Hat:
    """the one solid behind the two cels of a hat. band: where the crown meets the brim, its left and its right end (pixels)"""
    ROOM = 2.4                                                                             # how much deeper one edge of a strip may lie than the other, per width of the strip: past that the strip would turn inside out in a nod

    def __init__(self, H, a, box, band, under=None, depth=None):
        R = H.R; self.H = H; q = self.q = R / 40; b = _bounds(a, box, .2 * R)
        if under: u = _bounds(*under, .2 * R); b = tuple(f(i, j) for f, i, j in zip((min, min, max, max), b, u))
        self.X, self.Y, self.on = _raster(a, box, q, b); self.under = _raster(*under, q, b)[2] if under else None; L, Rt = np.array(band, float); self.C = (L + Rt) / 2; self.rb = np.hypot(*(Rt - L)) / 2; self.e = (Rt - L) / (2 * self.rb); self.zf = min(self.rb, 1.12 * R); self.ze = self.zf + (depth if depth is not None else .35) * R
        x, y = self.X[0], self.Y[:, 0]; both = self.on | self.under if under else self.on; c = np.flatnonzero(both.any(0)); xl, xr = x[c[0]], x[c[-1]]; line = self.C[1] + (x - self.C[0]) * self.e[1] / self.e[0]; n = len(y); ok = self.on.any(0); top, low = np.full(len(x), np.nan), np.full(len(x), np.nan)
        for i in np.flatnonzero(ok):                                                       # the brim, column by column: the lowest run of paint, under the crown from the band on
            r = np.flatnonzero(self.on[:, i]); j = r[-1]
            while j > 0 and self.on[j - 1, i]: j -= 1
            low[i] = y[r[-1]]; top[i] = max(y[j], line[i]) if abs(x[i] - self.C[0]) < self.rb * 1.04 else y[j]
        i = np.arange(len(x)); ok = np.isfinite(low); f = lambda v, s=3: nd.gaussian_filter1d(np.interp(i, i[ok], v[ok]), s, mode="nearest"); self.top, self.low = f(top), f(low)
        self.s = np.where(x < self.C[0], (x - self.C[0]) / (self.C[0] - xl), (x - self.C[0]) / (xr - self.C[0])); self.E = self.ze * np.clip(1 - np.abs(self.s) ** 2.2, 0, 1)      # depth of the brim's front edge: before the face in the middle, beside the head at its ends

    def solid(self, Z, mask, soft=3.0): return Solid(self.H, (self.X[0, 0], self.Y[0, 0]), self.q, _spread(Z, mask, soft), [(np.array([self.C[0], self.C[1]]), 0.0)], ride="axis", girth=self.rb)

    def front(self):
        """crown and upper side of the brim"""
        X, Y, e, q = self.X, self.Y, self.e, self.q; s, t = ((X - self.C[0]) * e[0] + (Y - self.C[1]) * e[1]) / self.rb, ((X - self.C[0]) * e[1] - (Y - self.C[1]) * e[0]) / self.rb; brim = Y > self.top[None]
        k = int(1.6 * self.rb / q); big = np.pad(self.on & ~brim, ((0, k), (0, 0))); yy = np.arange(big.shape[0])[:, None] * q + Y[0, 0]; s_, t_ = ((X[:1] - self.C[0]) * e[0] + (yy - self.C[1]) * e[1]) / self.rb, ((X[:1] - self.C[0]) * e[1] - (yy - self.C[1]) * e[0]) / self.rb; big |= (np.abs(s_) < 1) & (t_ < .04)      # the crown goes on downwards: it is open at the band, not closed
        I = inflate(big)[:len(Y)]; mid = (np.abs(t) < .06) & (np.abs(s) < .2); I = I / max(float(I[mid].mean()), 1e-6) * self.zf; I = I * np.clip(I / (.35 * self.zf), 0, 1) ** .35      # (and leaves its outline with no jump)
        d = (self.low - self.top) / self.H.R; ring = self.zf * np.sqrt(np.clip(1 - (np.abs(X[0] - self.C[0]) / self.rb) ** 2, 0, 1)); band = nd.gaussian_filter1d(np.maximum(ring, self.E - self.ROOM * ss(.06, .40, d) * np.clip(d, 0, None) * self.H.R), 4, mode="nearest")
        w = np.clip((Y - self.top[None]) / np.maximum(self.low - self.top, q)[None], 0, 1); up = (self.top[None] - Y) / self.H.R; near = np.where(np.abs(s) < 1, 1 - ss(0, .8, t), 1 - ss(.12, .40, up)); base = np.maximum(band - ring, 0)[None] * near; return self.solid(np.where(brim, band[None] + (self.E - band)[None] * w, I + base), self.on)

    def back(self):
        """the underside, seen behind the head: from the front edge, where the two cels meet, to the far edge"""
        Y = self.Y; y = Y[:, 0]; ok = self.under.any(0); i = np.arange(len(ok)); bot = nd.gaussian_filter1d(np.interp(i, i[ok], y[len(y) - 1 - self.under[::-1].argmax(0)][ok]), 5, mode="nearest"); d = np.clip(bot - self.low, 0, None); fall = nd.gaussian_filter1d(np.minimum(1.9 * self.E, .62 * self.ROOM * ss(.06, .40, d / self.H.R) * d), 8, mode="nearest"); k = np.clip((Y - self.low[None]) / np.maximum(d, self.q)[None], 0, 1.1); return self.solid(self.E[None] - fall[None] * k, np.ones(Y.shape, bool))

    def cover(self):
        """what lies under the hat goes with the hat, or the top of the head looks out over the brim when she nods: -> fn(points, kind) -> (share, where the hat takes them)"""
        x, solid, R = self.X[0], self.front(), self.H.R
        def share(P, kind): h = (np.interp(P[:, 0], x, self.low) - P[:, 1]) / R; return ss(-.1, .3, h) if kind in ("hair", "tucked", "back") else ss(.15, .6, h)
        return share, solid
