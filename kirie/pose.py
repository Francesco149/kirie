"""The one pose function. Where a point of the drawing goes when she turns, tilts, breathes, blinks or speaks: every warp,
mesh and keyform of the model is this function sampled at the model's keys, so nothing can disagree with anything else.

A turn is a turn of a solid: every point has a depth (in half face widths, from the axis of the neck: +1 about the tip of
the nose, below 0 behind the ears), it is rotated and looked at from the front again. Shifting flat layers against each
other, the usual shortcut, is what makes a head slide instead of turn."""
import numpy as np
from scipy import ndimage as nd
from scipy.interpolate import PchipInterpolator

ss = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((np.asarray(x, float) - a) / (b - a), 0, 1))
YAW, PITCH, ROLL = np.radians(19.0), np.radians(14.5), 19.0                            # what ParamAngleX / Y / Z = 30 look like



def curve(y, ys, vs):
    """through these values, with no corner anywhere: a corner in a depth is a bend in every line that crosses it as soon as she turns"""
    return PchipInterpolator(ys, vs)(np.clip(y, ys[0], ys[-1]))


AXIS = .48                                                                              # the head turns about the neck, which stands behind its middle: all of it travels, the face most
NOD = [.15, .60]                                                                        # and it nods on that neck as a solid, all of it by one and the same step. The joint lies behind and below the middle of the head: looking up the head tips back over it and hardly rises, looking down it comes forward and sinks


def nod(b): return b * NOD[0 if b > 0 else 1]                                             # b: the sine of the nod, + is up
EAR = .17                                                                              # an ear's depth on the near side; on the far side it slips back behind the cheek (turn)


class Head:
    def __init__(self, f, look=None):
        h = f["head"]; self.cx, self.crown, self.chin, self.R = h["cx"], float(h["crown"]), float(h["chin"]), h["R"]; self.w = np.array(h["width"]); self.H = self.chin - self.crown
        E = f["eyes"].values(); self.eye = float(np.mean([(min(p[1] for p in e["upper"]) + max(p[1] for p in e["lower"])) / 2 for e in E]))
        self.nose = f["nose"]; self.mouth = float(np.mean([p[1] for p in f["mouth"]["line"]])) if f.get("mouth") else self.chin - .28 * (self.chin - self.eye)
        self.axis = self.eye + .25 * (self.chin - self.eye)                              # the height the nod turns about
        self.pivot = (self.cx, self.chin - .16 * (self.chin - self.eye))                 # where the skull sits on the neck: the roll turns about it
        self.ear, self.ears = float(h["jaw_from"]), h["ears"]; self.look = look or {}; self._near = None; self.cover = None

    def half(self, y):
        return np.interp(np.asarray(y, float) - self.crown, np.arange(len(self.w)), self.w, left=self.R, right=max(self.w[-1], .06 * self.R))

    # -- depths ------------------------------------------------------------------------------------------------------
    def mid(self, y):
        """depth of the face's middle line"""
        e = self.chin - self.eye
        return curve(y, [self.crown - .1 * self.H, self.crown + .02 * self.H, self.crown + .2 * self.H, self.eye - .55 * e, self.eye, self.nose[1], self.mouth, self.chin, self.chin + .25 * e], [0, .12, .72, .96, .93, 1.0, .97, .84, .6])

    def rim(self, y):
        """depth of the face's outline: the cheek is near the axis, the jaw comes forward to the chin"""
        e = self.chin - self.eye
        return curve(y, [self.crown, self.eye - .6 * e, self.eye, self.mouth, self.chin], [.0, .3, .36, .52, .80])

    def _outside(self, x, y):
        """a point off the face -> (the nearest point of the face, how far it is), so ink and margin keep the depth of the outline they belong to"""
        if self._near is None:
            q = self.R / 60; m = 1.0 * self.R; gx, gy = np.arange(self.cx - 2.2 * self.R, self.cx + 2.2 * self.R, q), np.arange(self.crown - m, self.chin + m, q); X, Y = np.meshgrid(gx, gy)
            inside = (np.abs(X - self.cx) <= self.half(Y)) & (Y >= self.crown) & (Y <= self.chin); d, (j, i) = nd.distance_transform_edt(~inside, return_indices=True); self._near = (gx[0], gy[0], q, nd.gaussian_filter(d * q, 1), nd.gaussian_filter(gx[i], 1.5), nd.gaussian_filter(gy[j], 1.5))
        x0, y0, q, d, nx, ny = self._near; c = [(np.asarray(y, float) - y0) / q, (np.asarray(x, float) - x0) / q]; f = lambda a: nd.map_coordinates(a, c, order=1, mode="nearest"); return f(nx), f(ny), f(d)

    def face(self, x, y, lift=0.0):
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float)); nx, ny, d = self._outside(x, y); out = d > 0; X, Y = np.where(out, nx, x), np.where(out, ny, y)
        u = np.abs(X - self.cx) / self.half(Y); m, r = self.mid(Y), self.rim(Y); z = r + (m - r) * (1 - np.clip(u, 0, 1) ** 2.2)
        if self.ears:
            free = .02 + .10 * ss(self.ear - .10 * self.R, self.ear + .06 * self.R, y); z = z + (EAR - z) * ss(0, 1, (d / self.R - free) / .24)      # past the outline: the ear, beside the axis
        n = np.exp(-(((x - self.nose[0]) / (.13 * self.R)) ** 2 + ((y - self.nose[1]) / (.17 * self.R)) ** 2)); return z + .16 * n + lift

    def hair(self, x, y, lift=.1):
        """front hair: a shell over the skull; what hangs below the jaw keeps the depth of the temple it hangs from"""
        e = self.chin - self.eye; R = 1.12 * self.R; u = np.clip(np.abs(np.asarray(x, float) - self.cx) / R, 0, 1.25); y0 = y; y = np.minimum(y, self.mouth)
        top, full = self.crown - .06 * self.H, self.eye - .25 * e; t = np.clip((y - top) / (full - top), 0, 1); m = 1 - 1.02 * (1 - t) ** 2.3      # the skull's own arc: a strand from the crown to the brow bends evenly all the way, and nowhere at once
        r = curve(y, [self.crown, self.eye, self.mouth], [.0, .30, .34])
        f = ss(self.mouth, self.chin + .3 * self.R, y0); m = m + (r + .08 - m) * f            # what hangs free below the jaw is a curtain, not a dome
        return r + (m - r) * (1 - np.clip(u, 0, 1) ** 2.4) - .5 * np.clip(u - 1, 0, .25) + lift * t

    def back(self, x, y):
        u = np.clip(np.abs(np.asarray(x, float) - self.cx) / (1.5 * self.R), 0, 1); e = self.chin - self.eye
        m = curve(y, [self.crown - .1 * self.H, self.crown + .25 * self.H, self.chin, self.chin + 2 * e], [.0, -.12, -.26, -.2]); return -.06 + (m + .06) * (1 - u ** 2)

    def depth(self, kind, x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        if isinstance(kind, (int, float)): return np.full(np.broadcast(x, y).shape, float(kind))
        if kind == "tucked":
            # Leave the dome at the temple; the loop below the ear hangs
            # nearly flat rather than wrapping around the narrowing jaw.
            q = ss(self.eye - .28 * self.R, self.chin, y)
            return (1 - q) * self.hair(x, y) + q * .54
        return dict(face=self.face, hair=self.hair, back=self.back, brow=lambda a, b: self.face(a, b, .04), lash=lambda a, b: self.face(a, b, .015), glasses=lambda a, b: np.maximum(self.face(a, b, .0), .25) * .55 + .55)[kind](x, y)

    # -- the turn ----------------------------------------------------------------------------------------------------
    def turn(self, P, kind, ax, ay, slip=True):
        """points P (n, 2) of a part with that kind of depth, at ParamAngleX = ax, ParamAngleY = ay (+ : to the picture's right, up)"""
        if hasattr(kind, "turn"): return kind.turn(P, ax, ay)                                  # a solid of its own (worn.py)
        P = np.asarray(P, float); x, y = P[:, 0], P[:, 1]; a, b = np.sin(YAW * ax / 30), np.sin(PITCH * ay / 30); ca, cb = 1 - np.cos(YAW * ax / 30), 1 - np.cos(PITCH * ay / 30)
        z = self.depth(kind, x, y) * self.R; X, Y = x - self.cx, y - self.axis
        if kind == "face" and self.ears and slip: z = z - .34 * self.R * ss(0, 1, (self._outside(x, y)[2] / self.R - .02) / .24) * ss(0, .34, np.sign(X) * a)      # the far ear goes in behind the cheek, all of it
        elif kind == EAR: z = z - .34 * self.R * ss(0, .34, np.sign(X) * a)                  # hangs from the ear, under the cheek
        u = np.clip(np.abs(X) / (1.15 * self.R), 0, 1); v = np.clip(np.abs(Y) / (.62 * self.H), 0, 1)
        dx = z * a - X * ca * (1 - u ** 4); dy = -z * b - Y * cb * (1 - v ** 4)              # the outline of a solid does not shrink when it turns: other parts of it come round
        if isinstance(kind, float) and kind != EAR:                                         # stiff things at the sides (horns, animal ears): the far one tucks in behind the head and narrows, the near one opens
            far = ss(0, .30, np.sign(X) * a) * ss(.35, 1.0, np.abs(X) / self.R); near = ss(0, .30, -np.sign(X) * a) * ss(.35, 1.0, np.abs(X) / self.R); dx = dx - X * .055 * far + X * .03 * near
        dx = dx + AXIS * self.R * a; e = ss(self.eye, self.crown - .1 * self.H, y); dy = dy + (b * e * .13 - nod(b)) * self.R      # looking up the crown sinks back, looking down it comes over
        dy = dy + .10 * a * b * X * 1.0                                                      # a turned and lifted head leans its eye line a little
        k = 1 + .05 * (-X / self.R * a) * np.clip(z / self.R, 0, 1)                          # near side a touch larger, far side smaller
        Q = np.stack([x + dx + X * (k - 1), y + dy + Y * (k - 1)], 1)
        if kind == "face" and self.ears and slip and abs(a) > 1e-6:                          # the far ear folds in behind the cheek, all of it: no drawing of an ear from the front can show one from behind
            nx, ny, d = self._outside(x, y); w = (ss(.02, .13, d / self.R) * ss(.06, .30, np.sign(X) * a))[:, None]
            if w.max() > 0: E = self.turn(np.c_[nx, ny], kind, ax, ay, slip=False); E = np.c_[E[:, 0] - np.sign(X) * .05 * self.R, Q[:, 1]]; Q = Q * (1 - w) + E * w
        if self.cover is not None and isinstance(kind, str): w = self.cover[0](P, kind)[:, None]; Q = Q * (1 - w) + self.cover[1].turn(P, ax, ay) * w if w.max() > 0 else Q      # under a hat
        return Q

    def plumb(self, P, az, roots, length, share, pin=.06):
        """what hangs from the head keeps hanging down when the head tilts: below its root it turns back against the roll, the more the further down. It lives in the skull's space, so this is a turn the other way. `share`: 1 hangs like a plumb line"""
        P = np.asarray(P, float); roots = np.asarray(roots, float); length = np.asarray(length, float)
        if len(roots) == 2:                                                               # two tails, or the two sides of one mane: behind the head the one passes into the other
            i = np.argsort(roots[:, 0]); l, r = (self.plumb(P, az, roots[j:j + 1], length[j:j + 1], share, pin) for j in i); return l + (r - l) * ss(-.4 * self.R, .4 * self.R, P[:, 0] - roots[:, 0].mean())[:, None]
        r, L = roots[0], length[0]; d = P - r; q = np.hypot(*d.T) / L; a = -np.radians(ROLL * az / 30) * share * ss(pin, pin + .55, q) * ss(-.1, .15, d[:, 1] / L)
        return r + np.stack([d[:, 0] * np.cos(a) - d[:, 1] * np.sin(a), d[:, 0] * np.sin(a) + d[:, 1] * np.cos(a)], 1)

    def drape(self, P, ax, ay, az, root, contact, kind):
        """A lock over a shoulder, in body space. Carry the gathered hair as a
        bundle at its root depth. Below the tie gravity straightens the fall;
        head motion dies away toward contact, leaving a little slip on cloth.
        The parent warp supplies breathing, torso turn and local chest motion.
        """
        delta = self.turn(root[None], kind, ax, ay)[0] - root
        reach = contact - root[1]
        down = np.maximum(P[:, 1] - root[1], 0)
        follow = 1 - .86 * ss(.16 * reach, reach, down)
        a = np.radians(ROLL * az / 30)
        x, y = (P + delta - self.pivot).T
        # Limit the lever arm, not the angle at the root. A long lock must
        # not sweep through a whole head-width on even a modest tilt.
        span = .34 * reach
        y = y - down + span * np.tanh(down / span)
        c, s = np.cos(a) - 1, np.sin(a)
        return P + follow[:, None] * (delta + np.c_[c * x - s * y, s * x + c * y])

    def hang(self, P, ax, ay, az, keep=.22, inset=0.):
        """long hair behind the shoulders. At the skull it is the back of the head; further down it lies on the back and goes with that, and only `keep` of the head's movement still reaches it"""
        P = np.asarray(P, float); Q = self.turn(P, "back", ax, ay)
        if inset:
            # Keep the emerging edge of the curtain under the temple lock.
            # Turn it in toward the skull on the side exposed by yaw.
            side = (P[:, 0] - self.cx) / self.R
            root = ss(self.chin, self.eye - .18 * self.R, P[:, 1])
            Q[:, 0] += inset * self.R * (ax / 30) * root * ss(0, .9, -side * np.sign(ax))
        a = np.radians(ROLL * az / 30); X, Y = (Q - self.pivot).T; Q = self.pivot + np.stack([X * np.cos(a) - Y * np.sin(a), X * np.sin(a) + Y * np.cos(a)], 1)
        w = 1 - (1 - keep) * ss(self.chin - .1 * self.R, self.chin + 2.4 * self.R, P[:, 1]); return P + w[:, None] * (Q - P)


class Chest:
    """two soft bodies on the ribs, over whatever she wears there. What sits on the ribs stays, what stands out travels: that parallax is what makes them round.
    A patch of the drawing that is pushed about as one takes the breastbone along (ours did, by 85 %) and looks like a sticker, however good its springs are"""
    def __init__(self, bust, size):
        W, H = size; self.at = np.array(bust["at"], float) * [W, H]; self.at = self.at[np.argsort(self.at[:, 0])]; self.rx, self.ry = bust["r"][0] * W, bust["r"][1] * H; self.give = float(bust.get("give", 1.0))

    def height(self, P, solid=False):
        """-> (n, 2): how far a point stands out on each breast, 0 on the ribs, 1 at the tip; (n,): how far down it lies. A long slope down from the collarbone, round underneath. Between two that touch the skin lies lower than either tip, and both share it.
        solid: (n,) of both together, as it stands out before her: the crease between two that touch lies well before the breastbone, though it hardly swings"""
        P = np.asarray(P, float); h = np.zeros((len(P), 2)); low = np.zeros(len(P))
        for i, (x, y) in enumerate(self.at):
            v = (P[:, 1] - y) / self.ry; q = ((P[:, 0] - x) / (1.25 * self.rx)) ** 2 + (v / np.where(v < 0, 1.75, 1.22)) ** 2; h[:, i] = np.clip(1 - q, 0, 1) ** 1.35; low = np.maximum(low, ss(-.55, .65, v))
        if solid: return np.minimum(h.sum(1), 1)
        return h * (h.max(1) / np.maximum(h.sum(1), 1e-9))[:, None], low

    def move(self, P, i, x, y, tip):
        """the swing of breast i (0 is on the picture's left): x and y from -1 to 1 (+: right, down), and how far its tip is ahead of it or behind. Drawn out it narrows, lifted it spreads: it keeps its volume"""
        P = np.asarray(P, float); h, low = self.height(P); h = h[:, i]; t = h * (.55 + .45 * low); A = .30 * self.ry * self.give; dx = A * .8 * x; dy = A * y - .4 * dx * dx / self.ry; e = (A * y + .5 * A * tip) / self.ry
        return P + h[:, None] * np.c_[dx + t * .25 * A * tip * x - (P[:, 0] - self.at[i, 0]) * .28 * e, dy + t * .5 * A * tip + (P[:, 1] - self.at[i, 1]) * .46 * e]


class Body:
    chest_ = None                                                                         # a Chest, if the character file has a bust
    def out(self, P):
        """how far her chest stands out before her ribs: in a turn it leads, one side closes and the other opens"""
        return .90 * self.chest_.rx * self.chest_.height(P, solid=True) if self.chest_ else 0.0

    def __init__(self, f, body_alpha, opts, box=(0, 0, 1.0)):
        self.W, self.H = f["size"]; h = f["head"]; self.cx = opts.get("body_cx", h["cx"]); self.chin = h["chin"]; self.R = h["R"]; q = box[2]; y = lambda i: i * q + box[1]
        al = body_alpha > 128; w = al.sum(1).astype(float) * q; top = int(np.flatnonzero(w)[0]); self.top = y(top)
        n = float(np.median(w[top:top + int(.12 * self.R / q)])); j = top                    # the neck: rows as wide as its top; the shoulders begin where it spreads
        while j < len(w) - 1 and w[j] < 1.7 * n: j += 1
        self.neck, self.base = n / 2, float(min(y(j), self.chin + 1.4 * self.R)); self.foot = float(self.H); self.nape = max(self.base, self.chin + .25 * self.R)      # nape: below it the neck stands still. A hood may reach far above `base`

    def up(self, y):
        """0 at the bottom edge of the picture, 1 from the shoulders up"""
        return ss(self.foot + .05 * self.H, self.base + .12 * self.H, y)

    def sway(self, P, bx, by, bz):
        """ParamBodyAngleX / Y / Z (+-10)"""
        P = np.asarray(P, float); x, y = P[:, 0], P[:, 1]; k = self.up(y); bx, by, bz = bx / 10, by / 10, bz / 10
        half = .40 * self.W; u = (x - self.cx) / half; c = np.clip(u, -1.25, 1.25); below = ss(self.chin, self.base + .05 * self.H, y); an = np.radians(15) * bx
        z = (.17 + .20 * (1 - np.minimum(np.abs(c), 1) ** 2) * below) * self.W + self.out(P)                # the chest stands before the spine and travels most, the shoulders' ends least
        dx = np.sin(an) * z * .62 * k; dx = dx - (x - self.cx) * (1 - np.cos(an)) * 1.2 * k - np.sign(an) * np.abs(np.sin(an)) * .16 * (x - self.cx) * c * np.sign(c) * below * k * np.sign(c) * 1.0      # the far shoulder comes in, the near one goes out
        dy1 = -np.sin(an) * .10 * (x - self.cx) * below * k * .5
        t = np.radians(5.0) * bz * ss(self.foot, self.base, y); dy0 = self.foot - y; X = x - self.cx
        dx = dx + np.sin(t) * dy0 * .72 ; dy = X * np.sin(t) * 1.35 + dy1                            # a lean bends the spine: more the higher up
        dy = dy - by * (.012 if by > 0 else .016) * self.H * k
        return np.stack([x + dx, y + dy], 1)

    def breath(self, P, t):
        P = np.asarray(P, float); x, y = P[:, 0], P[:, 1]; k = ss(self.foot, self.base + .1 * self.H, y); c = np.exp(-((y - (self.base + .16 * self.H)) / (.12 * self.H)) ** 2)
        return np.stack([x + t * .010 * (x - self.cx) * c, y - t * .0048 * self.H * k], 1)

    def neck_follow(self, P, head, ax, ay, az):
        """the neck's top goes with the skull (it must never show its end under a lifted chin), its foot stays with the shoulders"""
        P = np.asarray(P, float); x, y = P[:, 0], P[:, 1]; k = (1 - ss(head.chin - .70 * self.R, self.nape, y)) * (1 - ss(1.15 * self.neck, 1.9 * self.neck, np.abs(x - self.cx)))
        a = np.radians(ROLL * az / 30) * k; px, py = head.pivot; X, Y = x - px, y - py
        b = np.sin(PITCH * ay / 30); lift = (b * (.22 if ay > 0 else .12) + nod(b)) * self.R * k; side = np.sin(YAW * ax / 30) * self.R * .30 * k
        return np.stack([px + X * np.cos(a) - Y * np.sin(a) + side, py + X * np.sin(a) + Y * np.cos(a) - lift], 1)


class Figure(Body):
    """the whole figure. It stands on its soles, leans from the hips, and turns as one solid, the chest all the way, the hips half, the feet not at all: torso, skirt and legs are one function of the place, so nothing slips at a waist or a hem"""
    def __init__(self, f, body_alpha, opts, box, outline, crotch, floor):
        """outline: (heights, half widths) of torso and legs without the arms, in master pixels"""
        super().__init__(f, body_alpha, opts, box); self.floor = float(floor); self.hip = float(crotch - .10 * (floor - crotch)); self.foot = self.floor; self.ys, self.ws = outline; self.chest = self.base + .22 * (self.hip - self.base)

    def half(self, y): return np.interp(np.asarray(y, float), self.ys, self.ws)

    def twist(self, y):
        """how much of the turn a height takes part in"""
        return .6 * ss(self.floor, self.hip, y) + .4 * ss(self.hip, self.chest, y)

    def turn(self, P, bx):
        P = np.asarray(P, float); x, y = P[:, 0], P[:, 1]; a = np.sin(np.radians(21) * bx / 10); c = 1 - np.cos(np.radians(21) * bx / 10); k = self.twist(y); X = x - self.cx; w = self.half(y); u = np.clip(X / w, -1.15, 1.15); on = ss(self.chin - .1 * self.R, self.chest + .2 * self.R, y)
        z = .40 * np.minimum(w, 2.0 * self.R) * np.clip(1 - np.abs(u) ** 2.3, 0, 1) * on + .10 * self.R * (1 - on) + self.out(P)
        dx = z * a - np.clip(X, -w, w) * c * on - .10 * a * np.abs(u) * np.minimum(np.abs(X), w) * on      # the near side opens a little, the far one closes
        return np.stack([x + dx * k, y - .03 * a * X * k * on * ss(self.hip, self.chest, y)], 1)

    def lean(self, y):
        """-> how far over a height is when she leans (the length of the bent spine below it), and how much of the angle it has"""
        D = self.hip - self.chest; s = np.clip(self.hip - np.asarray(y, float), 0, None); u = np.clip(s / D, 0, 1); return D * (u ** 3 - u ** 4 / 2) + np.clip(s - D, 0, None), ss(0, D, s)

    def sway(self, P, bx, by, bz):
        P = self.turn(P, bx); x, y = P[:, 0], P[:, 1]; legs = ss(self.floor, self.hip, y); up = ss(self.hip, self.chest, y); s, k = self.lean(y); t = np.radians(7.0) * bz / 10; b = by / 10
        dx = np.sin(t) * s - .17 * self.R * bz / 10 * legs + self.R * bx / 10 * (.10 * legs + .13 * up)      # the hips go the other way and carry her; in a turn the weight goes along
        tip = np.radians(2.6) * bz / 10 * ss(self.floor, self.hip, y) * (1 - ss(self.hip, .5 * (self.hip + self.chest), y))      # and they tip against the shoulders: one leg carries, the other one rests
        dy = (x - self.cx) * (np.sin(t * k) - np.sin(tip)) - b * (.085 if b > 0 else .115) * self.R * (.55 * legs + .45 * up); return np.stack([x + dx, y + dy], 1)

    def breath(self, P, t):
        P = np.asarray(P, float); x, y = P[:, 0], P[:, 1]; k = ss(self.hip, self.chest, y); c = np.exp(-((y - self.chest) / (.5 * self.R)) ** 2); return np.stack([x + t * .010 * (x - self.cx) * c, y - t * .034 * self.R * k], 1)


class Arm:
    """an arm that hangs from its shoulder. The joints are measured on its cel: the round cap at the top, the elbow, the wrist where the sleeve or the skin narrows to the hand"""
    def __init__(self, alpha, box, side, cx, spec=None):
        q = box[2]; al = alpha > 128; rows = np.flatnonzero(al.sum(1) > 4); i0, i1 = rows[0], rows[-1]; n = i1 - i0; self.side = side; E = np.full(al.shape[0], np.nan); Wd = E.copy()      # side: -1 on the picture's left, 1 on its right
        for i in rows:                                                                    # the outer edge, and the run of paint that begins there: an open jacket's front hangs further in
            c = np.flatnonzero(al[i]); c = c if side < 0 else c[::-1]; g = np.flatnonzero(np.abs(np.diff(c)) > 1); r = c[: g[0] + 1] if len(g) and g[0] > 12 else c; E[i] = r[0]; Wd[i] = abs(r[-1] - r[0]) + 1
        cuff = float(np.nanpercentile(Wd[i0 + int(.60 * n):i0 + int(.80 * n)], 60)); r = np.minimum(Wd / 2, .75 * cuff); C = nd.gaussian_filter1d(np.interp(np.arange(al.shape[0]), rows, (E - side * r)[rows]), .03 * n); at = lambda t: np.array([C[int(i0 + t * n)] * q + box[0], (i0 + t * n) * q + box[1]])
        top = float(np.nanmedian(r[i0 + int(.05 * n):i0 + int(.15 * n)])) / n; s = spec or {}; self.r = float(s["wide"][0]) / 2 if "wide" in s else cuff / 2 * q; self.S = np.array(s.get("shoulder", at(max(top, .06))), float); self.E = np.array(s.get("elbow", at(.47)), float); self.Wr = np.array(s.get("wrist", at(.80)), float); self.tip = at(.99)

    def bend(self, P, elbow, wrist):
        """degrees, + is outwards and up"""
        P = np.asarray(P, float)
        for J, from_, ang, soft in ((self.Wr, self.E, wrist, .4), (self.E, self.S, elbow, .65)):
            d = J - from_; d = d / np.hypot(*d); e = (P - J) @ d; n = (P - J) @ [-d[1], d[0]]; inner = np.abs(n) * (np.sign(n) == np.sign(np.array([-self.side, 0]) @ [-d[1], d[0]])); a = np.radians(-self.side * ang) * ss(-soft * self.r, soft * self.r, e) * (1 - ss(1.5 * self.r, 2.3 * self.r, inner)); X, Y = (P - J).T; P = J + np.stack([X * np.cos(a) - Y * np.sin(a), X * np.sin(a) + Y * np.cos(a)], 1)
        return P

    def drape(self, P, elbow, wrist, swing):
        """Wide sleeve with a free panel below the cuff. Work in the rest
        frame, so the wrist mask cannot wander as the elbow straightens."""
        length = self.Wr[1] - self.E[1]
        x, y = (P - self.Wr).T
        hand = ss(-.36, .12, y / length) * ss(-.65, .05, self.side * x / length)
        hand *= 1 - ss(.44, .98, y / length)
        cloth = ss(.08, 1.05, y / length) * (1 - hand)
        # Undo most of the forearm angle in the hanging panel, then let
        # the delayed weight pull on its point. No hinge across the gold.
        a = np.radians(-self.side * (wrist * hand + (swing - .88 * elbow) * cloth))
        u = self.Wr + np.c_[x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a)]
        # The sleeve spans the inside of the elbow: bend across the whole
        # width rather than ending the joint's influence inside the cloth.
        a = np.radians(-self.side * elbow) * ss(-.68, .84, (P[:, 1] - self.E[1]) / length)
        x, y = (u - self.E).T
        return self.E + np.c_[x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a)]

    def carry(self, P, B, bx, by, bz, t):
        """the arm as a whole goes where its shoulder goes; what hangs does not lean as far as the chest does"""
        J = B.sway(B.breath(self.S[None], t), bx, by, bz)[0]; a = np.radians(7.0) * bz / 10 * .45; near = 1 - .035 * self.side * np.sin(np.radians(21) * bx / 10); X, Y = ((np.asarray(P, float) - self.S) * near).T; return J + np.stack([X * np.cos(a) - Y * np.sin(a), X * np.sin(a) + Y * np.cos(a)], 1)
