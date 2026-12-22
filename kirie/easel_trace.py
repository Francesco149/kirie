"""Arms in other poses, traced from a design picture: runs/NAME/arms/design/POSE.png, one picture of the whole figure in the pose, whoever made it. Where there is one, `kirie draw NAME --arms` draws the pose here; a pose without one is
drawn on the blue guide as before (easel_arms.py).

The design is laid into the paper's pixels, its colours are turned into hers, and then the easel works as it does for a face: the drawer looks at the design, lines are moved onto the design's own, and every part is measured against it. The
finished figure is there already, before and behind the arm. Parts, front to back (`_l`: her left arm, where a pose has one of its own):

    HAND_fingers   what of the hand lies over the thing it holds
    THING          what is held, whole
    POSE_fore      forearm and cuff, down to the near rim of its opening, with the elbow's outline
    HAND_palm      the hand, else its other half; the wrist goes on under the cuff
    POSE_cuff      what is seen of the inside of the cuff, behind the hand
    POSE_upper     the upper arm, behind all that, under the clothes of the torso

`hang.png` is a design for the arms that hang: they become arm_r and arm_l of the body sheet.

Where the design shows something, `lines found`, `false lines` and `colour` judge it (easel.py). What it hides has gates of its own (`Traced.extra`): cover, elbow, wrist, inside, behind, seam; `palette` is that of the whole figure."""
import copy, json, re, shutil, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from . import arms, easel_whole as tall, whole
from .arms import _unit, ang, rot
from .cast import ROOT, Cast
from .design import lay
from .draw import Layer, Shape, Snap, hexa, lab
from .easel import TOOLS, Board, _far
from .easel_whole import Tall
from .pose import Arm
from .rig import cel

LIM = dict(same=11.0, slip=45, hole=2600, turn=(-20, 20), gap=.015, tuck=.25, inside=.05, behind=.02, thin=(.55, .95), pair=14.0)
HAND = "palm|thumb|index|middle|ring|pinky|nail|wrist|hand|web|mid_|g[0-9]"


def design(cast, pose): f = cast.run / "arms/design" / f"{pose}.png"; return f if f.exists() else None


def poses(cast): return [p for p in cast.t.get("arms", {}) if design(cast, p)] + (["hang"] if design(cast, "hang") and "hang" not in cast.t.get("arms", {}) else [])


# -- the design on the paper ---------------------------------------------------------------------------------------------
def register(D, F, f):
    """where a design without a json lies, by what did not change (design.py): D the design, F the finished figure with one of its pixels f of the paper's -> (corner, size of a pixel), in the paper's pixels"""
    A, share, off = lay(Image.fromarray(D), Image.fromarray(F)); turn = 0.0 if A is None else float(np.degrees(np.arctan2(A[1, 0], A[0, 0])))
    if A is None or share < .4 or off > .004 or abs(turn) > .6: raise SystemExit(f"kirie: this design cannot be laid on her: {share:.0%} of the places agree, {off:.2%} of the width off, turned by {turn:.1f} degrees. It shows the finished figure, unchanged but for the arm (docs/DRAW.md)")
    return A[:, 2] * f, float(np.hypot(*A[0, :2])) * f


def palette(D, F):
    """the design's flat colours, each with hers: read where the two pictures show the same, well away from the arm. -> [(the design's, hers)]; a colour that only the design has stays"""
    a, b = D.astype(np.float32), F.astype(np.float32); flat = lambda x: np.abs(x - cv2.blur(x, (7, 7))).max(-1) < 5; z = flat(a) & flat(b) & (cv2.blur((np.linalg.norm(lab(a) - lab(b), axis=-1) < LIM["pair"]).astype(np.float32), (45, 45)) > .9); q = a[z]; h = b[z]; out = []
    for e, _ in Board._palette(a[flat(a)], 48):
        k = np.abs(q - e).max(-1) < 9; m, s = Board._palette(h[k], 1)[0] if k.sum() > 40 else (e, 0); out.append((e, m if s > .35 and np.linalg.norm(lab([[m]])[0, 0] - lab([[e]])[0, 0]) < LIM["pair"] else e))
    return out


def recolour(M, pairs, sigma=6.0):
    """every pixel drawn to the flat colour it belongs to, in her palette: so paint that is a little cloudy lies still"""
    v = np.arange(64) * 4 + 2.0; G = np.stack(np.meshgrid(v, v, v, indexing="ij"), -1).reshape(1, -1, 3).astype(np.float32); L = lab(G)[0]; D = ((L[:, None] - lab(np.float32([[e for e, _ in pairs]]))[0][None]) ** 2).sum(-1); m = D.min(1, keepdims=True); W = np.exp(-(D - m) / 8); W *= np.exp(-m / 2 / sigma ** 2) / W.sum(1, keepdims=True); C = np.float32([m for _, m in pairs]); d = ((W @ C + .04 * G[0]) / (W.sum(1, keepdims=True) + .04) - G[0]).astype(np.float32); q = (M >> 2).astype(int); return (M + d[(q[..., 0] << 12) | (q[..., 1] << 6) | q[..., 2]]).round().clip(0, 255).astype(np.uint8)


class Traced(Tall):
    beside = 0                                                                             # (beside a hand lies the finished figure, which the design has a little otherwise)
    def __init__(self, run, scene, dir="draw/arms"):
        super().__init__(run, raw=False, dir="draw/whole"); c = self.cast; self.scene = self.pose = P = scene; self.dir = c.run / dir; self.dir.mkdir(exist_ok=True, parents=True); T = c.t; self.hang = P == "hang"; a = self.arm = T.get("arms", {}).get(P, {}) if not self.hang else {"side": "both"}; H = T.get("hands", {}); self.both = a.get("side") == "both"; self.side = "l" if a.get("side") == "l" else "r"
        self.sides_ = ("r", "l") if self.both and (self.hang or a.get("hand_l")) else (self.side,); own = lambda s, k: a.get(f"{k}_l") if self.both and s == "l" else a.get(k); tag = lambda s: "_l" if self.both and s == "l" else ""; self.hand = {s: own(s, "hand") for s in self.sides_}; self.held = None if self.hang else H[self.hand[self.sides_[0]]].get("holds"); size = np.array([self.W0, self.H0], float); o = np.array([self.ox, 0.0])
        self.J = {}
        for s in self.sides_:                                                              # shoulder of the arm that hangs; elbow and wrist read off the design
            sh, box = whole.parts(c)[f"arm_{s}"]; A = Arm(cel(sh, f"arm_{s}")[..., 3], box, -1 if s == "r" else 1, self.man.cx, {k: np.array(v) * size for k, v in sh.parts[f"arm_{s}"].get("joints", {}).items()}); self.J[s] = dict(S=A.S + o, E=(A.E if self.hang else np.array(own(s, "elbow"), float) * size) + o, W=(A.Wr if self.hang else np.array(own(s, "wrist"), float) * size) + o)
        # its parts, front to back, and which session draws which
        self.names, self.of, G = {}, {}, []; what = "her {} arm" if self.both else "the arm"; where = lambda s: what.format("right" if s == "r" else "left") + (f" (on the {'left' if s == 'r' else 'right'} of the picture)" if self.both else ""); at = lambda p: f"{p[0]:.0f},{p[1]:.0f}"
        def add(p, s, part, hidden="", without="", note=""): self.names[p] = s; self.of[p] = p; c.parts[p] = dict(part=part, hidden=hidden, without=without, note=note); return p
        if self.hang:
            for s in self.sides_:
                G.append([[add(f"arm_{s}", s, f"{where(s)} as it hangs, all of it: sleeve, cuff, hand", "The sleeve goes up under the collar band and is there already. Behind the hand the inside of the cuff is complete, and the wrist goes on up under the cuff's near rim by a fourth of its width", "no skirt, no legs", f"The arm that was here before is drawn already, with its old narrow cuff and thin hand. Above y {self.H0} the sleeve stays as it is, to the pixel. Below that take away the old hand and the old cuff (and what of the old sleeve does not agree), and draw what the design shows. Names, for the arm is taken apart by them: the hand is palm.., thumb.., index.., middle.., ring.., pinky.., nail..; what is seen of the INSIDE of the cuff, behind the hand, is cuff_in.. and comes before the hand; the cuff itself, down to its near rim, is cuff.. and comes after the hand, so that the hand comes out of it")]])
            G = [[g[0] for g in G]]
        else:
            t = T.get("things", {}).get(self.held, {}); f = [add(f"{self.hand[s]}_fingers", s, f"what of the hand lies OVER the {self.held}: {H[self.hand[s]]['part']}. The fingers (or the thumb) that are before it, with their nails, and the piece of the hand they grow out of, as far as it covers the {self.held}'s edge and all lines between the fingers are on it", "", f"no wrist, no cuff, nothing of the hand that lies behind the {self.held}", "Where this part ends on the hand itself there is no line in the design: it ends there without ink, skin on skin, in a calm bow; the rest of the hand, which is the next part, goes on beneath it") for s in self.sides_] if self.held else []; g0 = f + ([add(self.held, None, f"{t['part']}. All of it, a complete drawing", "Behind the fingers it is complete: its wall, what is in it, its lights go on there as if nobody held it", "no fingers, no shadow that a finger throws on it unless it is a small one close beside the finger")] if self.held else []); g1 = []; g2 = []; g3 = []
            for s in self.sides_:
                j, q, h = self.J[s], tag(s), self.hand[s]; g1.append([add(f"{P}_fore{q}", s, f"the FOREARM of {where(s)} in its sleeve, with the cuff: {a['part']}. From the elbow up to the near rim of the cuff's opening", "", "nothing of the upper arm, no hand, nothing of the inside of the cuff that is seen behind the hand (its far rim and the dark opening are a part of their own)", f"It turns about the elbow at {at(j['E'])} (inside the cloth). It has the whole outline of the elbow that is seen, both its long sides, all of the braid. Where it lies on the upper arm the line between them is its edge. Where the design has no line between forearm and upper arm, your fill ends without ink, cloth on cloth: the upper arm goes on beneath it. A fold or shadow that lies on both is drawn on both")])
                g2.append([add(f"{h}_palm", s, f"the HAND: {H[h]['part']}" + (f". Here: all of it that is not on `{h}_fingers` yet: back of the hand or palm, heel, wrist, what looks out behind the {self.held}" if self.held else ". All of it"), (f"Under `{h}_fingers` the hand goes on by a finger's width or more, plain skin. " if self.held else "") + f"Under the cuff the wrist goes on by {60 + int(.25 * 270)} pixels or more, as wide as it is, towards {at(j['E'])}", "no sleeve, no cuff"), add(f"{P}_cuff{q}", s, "what is seen of the INSIDE of the cuff, behind the hand: the far rim of its opening and the dark cloth inside it, often only a small dark corner on both sides of the wrist", "It is one piece, the whole opening: it goes on behind the wrist from the one side to the other, and under the near rim of the forearm's cuff by 40 pixels", "no hand, nothing of the outside of the cuff but its far rim")])
                g3.append([add(f"{P}_upper{q}", s, f"the UPPER ARM of {where(s)} in its sleeve: what is seen of it behind and beside the forearm", f"Under the forearm it goes on as the cloth of a bent arm would: past the elbow at {at(j['E'])} by nearly half its width, ending there in a full soft bow, closed with ink, which nowhere looks out from behind the forearm. At its top it goes on under the collar band of the sweater, up to its shoulder at {at(j['S'])} and a little beyond, closed there in a smooth round cap", "no forearm, no collar band", "It is a whole sleeve, wide enough to belong to the forearm, also where little of it is seen")])
            G = [[g0]] if g0 else []; G += [g1, g2 + g3]
        self.waves = G; gone = {f"arm_{s}" for s in self.sides_} | ({"arm_l"} if self.both else set()); self.was = {p: self.layers.get(p) for p in ("arm_r", "arm_l")}
        # the design, in the paper's pixels and her colours
        D = np.asarray(Image.open(design(c, P)).convert("RGB")); f = 3; q = (self.W // f, self.H // f); C = np.empty((q[1], q[0], 3), np.float32); C[:] = self.bg
        for p in self.order:
            if p in self.layers and p not in self.new: x, al = self.layers[p].render((0, 0), f, q, 1); C = C * (1 - al[..., None]) + x
        F = C.clip(0, 255).astype(np.uint8); j = design(c, P).with_suffix(".json")
        if not j.exists(): z, px = register(D, F, f); j.write_text(json.dumps(dict(at=[round(float(v), 2) for v in z - o], px=round(float(px), 6), found="by what did not change (kirie)"), indent=1))
        w = json.loads(j.read_text()); z, px = np.array(w["at"], float) + o, float(w["px"]); self.H = int(min(self.H, z[1] + px * D.shape[0])); keep = self.dir / f"design_{P}.png"; src = max(design(c, P).stat().st_mtime, j.stat().st_mtime, (c.run / "draw/body.txt").stat().st_mtime if (c.run / "draw/body.txt").exists() else 0)
        warp = lambda k, size: cv2.warpAffine(D if k <= 1.2 * px else cv2.GaussianBlur(D, (0, 0), .42 * k / px), np.float32([[k / px, 0, -z[0] / px + .5 * k / px - .5], [0, k / px, -z[1] / px + .5 * k / px - .5]]), size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        if not keep.exists() or keep.stat().st_mtime < src: small = warp(f, q); self.pairs = palette(small, F); tmp = keep.with_suffix(".part"); Image.fromarray(recolour(warp(1.0, (self.W, self.H)), self.pairs)).save(tmp, "PNG", compress_level=1); tmp.replace(keep)
        self.M = np.asarray(Image.open(keep)); self.empty = self._empty(); x0, y0, s = self.frame_all(); part = self.M[int(max(y0, 0)):int(y0 + s), int(max(x0, 0)):int(x0 + s)]; self.wide = self.line; M, self.M = self.M, part; self.line = self._line(cv2.cvtColor(part, cv2.COLOR_RGB2GRAY))[0]; self.M = M; self.snap = Snap(lab(self.M), self.ink, self.line); self.refs.clear(); m = part[::4, ::4].reshape(-1, 3).astype(np.float32); self.hers = [np.array(s.color, float) for p, L in self.layers.items() for s in L.shapes if s.closed and s.color is not None]; self.named = [*self.named, *[v for v, sh in self._palette(m[np.abs(m - self.bg).max(-1) > 10], 80) if sh > 5e-5]]
        # what lies on the paper
        i = min(self.order.index(p) for p in gone); up = [p for p in self.names if "_upper" in p or self.hang][::-1]; self.order = [p for p in self.order if p not in gone]; self.order[i:i] = up; self.figure = [p for p in self.order if p in self.layers and p not in gone]; self.order += [p for p in self.names if p not in up][::-1]; self.layers = {p: L for p, L in self.layers.items() if p in self.figure}; self.mine_ = {p: None for p in self.names}
        for p in self.names:
            if (g := self.dir / f"{p}.txt").exists(): self.layers[p] = Layer(p); self.layers[p].shapes = [tall.parse(l) for l in g.read_text().splitlines() if l.strip()]
        self.said = {}

    # -- the paper
    def known(self, frame):
        if not self.hang: return None
        (_, y), k = self.window(frame); return np.repeat((np.arange(1000) * k + y > self.H0 - 60)[:, None], 1000, 1)      # (above the picture's edge the sleeve is the master's)
    def hidden(self, part):
        up = Board.hidden(self, part); return (lambda S: (S[:, 1] < self.H0 - 60) | (up(S) if up else False)) if self.hang else up
    def faint(self, frame): return self.ref(frame)
    def sources(self): return {}
    def frame_all(self): P = np.vstack([v for j in self.J.values() for v in (*j.values(), j["W"] + 1.1 * self.man.hand * _unit(j["W"] - j["E"]))]); a, b = P.min(0) - 600, P.max(0) + 600; s = float((b - a).max()); c = (a + b) / 2; return (float(c[0] - s / 2), float(c[1] - s / 2), s)

    def _under(self, s, hid):
        c = np.array(Board._under(self, s, hid), float); d = np.linalg.norm(lab(np.float32([self.hers]))[0] - lab(np.float32([[c]]))[0, 0], axis=1); return tuple(self.hers[int(d.argmin())]) if d.min() < 5 else tuple(c)

    def newer(self, frame, n=1000):
        """how much of each pixel is one of the new parts, seen from the front"""
        N = np.zeros((n, n), np.float32)
        for p in self.order:
            if p in self.layers and p not in self.new: a = self.alpha(p, frame, n); N = N * (1 - a) + a * (p in self.names)
        return N

    def picture(self, frame, part=None):
        """the new parts in full colour, the design pale where nothing is drawn yet, its lines that are missing in magenta"""
        C, _ = self.mine(frame, ss=2); N = self.newer(frame)[..., None]; R = self.ref(frame).astype(np.float32); o = C * N + (255 - (255 - R) * .22) * (1 - N); w = max(self.line / (frame[2] / 1000), 1.5); r_, m_ = self.thin(R, w), self.thin(C, w); K = self.known(frame); miss = r_ & (N[..., 0] > .5) & (_far(m_) > 3.0); miss = miss if K is None else miss & K; l, _ = nd.label(nd.binary_dilation(miss)); z = np.bincount(l.ravel()); z[0] = 0; o[miss & (z[l] > 40)] = (255, 0, 200); return Image.fromarray(o.clip(0, 255).astype(np.uint8))

    def look(self, frame, part=None, guide=True):
        if part == "reference": return Tall.look(self, frame, part)
        t, im = Board.look(self, frame, part or None); L = self.layers.get(part) if part else None; return t.replace("The drawing, frame", "The design, frame") + (self.list_(L, frame) if L else ""), im

    def draw(self, part, frame, lines, look=True):
        t, im = Board.draw(self, part, frame, lines, look); X = self.extra(part, frame) if self.layers[part].shapes and frame[2] > 700 else []; return "\n".join([t, *[f"- {w}" for _, _, w in X[:4]]]), im

    def call(self, n, a):
        if n in ("draw", "done") and a["part"] not in self.names: raise ValueError(f"yours are: {', '.join(self.names)}")
        return self.look(a["frame"], a.get("part") or None) if n == "look" else None

    # -- the gates
    def mask(self, parts, box, k):
        """where any of these parts is painted: box x0,y0,x1,y1 in the paper's pixels, k of them to one here"""
        w, h = round((box[2] - box[0]) / k), round((box[3] - box[1]) / k); m = np.zeros((h, w), bool)
        for p in parts:
            if p in self.layers and self.layers[p].shapes: m |= self.layers[p].render(box[:2], k, (w, h), 1)[1] > .5
        return m

    def mate(self, part, kind):
        """the part of the same arm that is its forearm, its upper arm .."""
        s = self.names.get(part); return next((p for p, q in self.names.items() if q == s and re.search(rf"_{kind}(_l)?$", p)), None)

    def uncovered(self):
        """gate `cover`: where the design is not the finished figure, and nobody has drawn anything. -> [(size, part it most likely belongs to, frame, words)]"""
        f = self.frame_all(); n = 1100; k = f[2] / n; C = self.mine(f, None, n)[0]; N = self.newer(f, n); R = self._ref(f, n).astype(np.float32); a, b = cv2.blur(lab(R), (3, 3)), cv2.blur(lab(C), (3, 3)); r = max(1, round(LIM["slip"] / 3 / k)); d = np.full((n, n), 1e9, np.float32)      # (a collar band that the design has a little higher is no hole: the same colour close by counts)
        for dy in range(-3 * r, 3 * r + 1, r):
            for dx in range(-3 * r, 3 * r + 1, r): d = np.minimum(d, np.linalg.norm(np.roll(a, (dy, dx), (0, 1)) - b, axis=-1))
        m = (d > LIM["same"]) & (N < .5); low = self.H0 / k - f[1] / k
        if self.hang: m[:max(int(low), 0)] = False
        m = nd.binary_opening(m, iterations=max(2, round(.7 * self.line / k))); l, _ = nd.label(m); near = {p: _far(self.alpha(p, f, n) > .5) for p in self.names if p in self.layers and self.layers[p].shapes}; out = []
        for i, z in enumerate(nd.find_objects(l)):
            q = l[z] == i + 1; area = float(q.sum() * k * k)
            if area < LIM["hole"] or not near: continue
            p = min(near, key=lambda p: (round(float(np.percentile(near[p][z][q], 10)) / 6), list(self.names).index(p)))
            if near[p][z][q].min() * k > 60: continue                                      # (it touches no part of the arm: the design changed something else, and that stays as it is)
            c = np.array([(z[1].start + z[1].stop) / 2, (z[0].start + z[0].stop) / 2]) * k + f[:2]; s = max(2.4 * k * max(z[0].stop - z[0].start, z[1].stop - z[1].start), 420.0); fr = (float(c[0] - s / 2), float(c[1] - s / 2), s); u = [((z[1].start * k + f[0]) - fr[0]) / s * 1000, ((z[1].stop * k + f[0]) - fr[0]) / s * 1000, ((z[0].start * k + f[1]) - fr[1]) / s * 1000, ((z[0].stop * k + f[1]) - fr[1]) / s * 1000]; out.append((int(area), p, fr, f"cover: at x {u[0]:.0f}-{u[1]:.0f}, y {u[2]:.0f}-{u[3]:.0f} the design has something that no part has yet: if it is yours, draw it"))
        return sorted(out, key=lambda q: -q[0])

    def extra(self, part, frame=None):
        self.said = {}; X = []; s = self.names[part]; L = self.layers[part]; F = self.frame_of(part); say = lambda p, z, w, n=100: X.append((n, self._at(float(p[0]), float(p[1]), float(z)), w))
        if self.held and part == self.held:
            fr = [p for p in self.names if p.endswith("_fingers") and p in self.layers]; b = (F[0], F[1], F[0] + F[2], F[1] + F[2]); k = F[2] / 500; big = max((q for q in L.shapes if q.kind == "fill"), key=lambda q: float(np.prod(np.ptp(q.P, 0)))); h = np.zeros((500, 500), np.uint8); cv2.fillPoly(h, [cv2.convexHull(np.round((big.curve(6.0)[0] - b[:2]) / k).astype(np.int32))], 1); z = (h > 0) & self.mask(fr, b, k) if fr else np.zeros((500, 500), bool); v = float((z & ~self.mask([part], b, k)).sum() / max(z.sum(), 1)); self.said["behind"] = round(v, 3)
            if v > LIM["behind"]: c = np.argwhere(z & ~self.mask([part], b, k)).mean(0)[::-1] * k + b[:2]; say(c, 700, f"behind: under the fingers {100 * v:.0f}% of the {part} is missing: it is whole there, the hand is another part")
        if s is None: return X + self.palette(part)
        j = self.J[s]; E, W, S = j["E"], j["W"], j["S"]; fore, upper, palm = self.mate(part, "fore"), self.mate(part, "upper"), next((p for p, q in self.names.items() if q == s and p.endswith("_palm")), None); have = lambda p: p in self.layers and bool(self.layers[p].shapes)
        if part == upper and have(fore):                                                   # turn the forearm: does a gap open at the elbow
            v = _unit(E - S); R = 520.0; k = 4; b = (*(E - R), *(E + R)); u, g = self.mask([upper], b, k), self.mask([fore], b, k); n = len(g); c = R / k; yy, xx = np.mgrid[:n, :n]; d = np.hypot(xx - c, yy - c) * k; r = float(min(_far(~g)[n // 2, n // 2] * k, .5 * R)) if g[n // 2, n // 2] else 0.0; worst = 0.0
            for t in LIM["turn"]: q = cv2.warpAffine(g.astype(np.uint8), cv2.getRotationMatrix2D((c, c), -t, 1), (n, n)) > 0; worst = max(worst, float(((d < .85 * r) & ~(u | q)).sum() / max((d < .85 * r).sum(), 1)))
            on = float(u[d < .7 * r].mean()) if r else 0.0; self.said.update(elbow=round(on, 2), gap=round(worst, 3))
            if on < .9 or worst > LIM["gap"]: say(E, 1000, f"elbow: round the elbow (500,500) the upper arm covers {100 * on:.0f}% of a circle of {.7 * r:.0f} units: it goes on under the forearm past the joint, or a gap opens when the arm bends")
            z = self.mask([upper], (*(S - 30), *(S + 30)), 4).mean(); self.said["top"] = round(float(z), 2)
            if z < .9: say(S, 900, "elbow: the sleeve does not reach up to its shoulder joint (500,500), under the collar band")
        if part == palm:
            v = _unit(E - W); w = self.across(part, W + .2 * 270 * -v, v); t = np.linspace(0, LIM["tuck"] * max(w, 150), 9); P = W + t[:, None] * v; z = float(self.on(part, P).mean()); self.said["wrist"] = round(z, 2); self.said["wide"] = round(w)
            if z < .99: say(W, 800, f"wrist: it goes on under the cuff by a fourth of its width at least, from 500,500 towards {500 + v[0] * 90:.0f},{500 + v[1] * 90:.0f} and beyond, or it ends in the open when the hand turns")
            f_ = f"{self.hand[s]}_fingers"
            if self.held and have(f_):                                                     # the open rim of the fingers' part lies on this one
                a = self.frame_of(f_); k = a[2] / 700; b = (a[0], a[1], a[0] + a[2], a[1] + a[2]); m, p, t_ = self.mask([f_], b, k), self.mask([part], b, k), self.mask([self.held], b, k); q = Layer("i"); g = self.layers[f_]; q.shapes = [*[Shape(x.id, x.kind, x.P, x.corner, x.color, alpha=0.0) for x in g.shapes if x.kind == "fill"], *[x for x in g.shapes if x.kind in ("edge", "ink")]]; i = q.render(b[:2], k, m.shape[::-1], 1)[1] > .4; rim = m & ~nd.binary_erosion(m) & (_far(i) > 5) & ~t_; v_ = float((rim & ~nd.binary_erosion(p, iterations=3)).sum() / max(rim.sum(), 1)) if rim.sum() > 10 else 0.0; self.said["seam"] = round(v_, 2)
                if v_ > .06: c = np.argwhere(rim & ~nd.binary_erosion(p, iterations=3)).mean(0)[::-1] * k + b[:2]; say(c, 600, f"seam: where `{f_}` ends on the hand (round 500,500) this part does not lie beneath it: go on under it by a finger's width")
        if re.search(r"_cuff(_l)?$", part) and have(fore):                                 # one piece behind the wrist
            b = (F[0], F[1], F[0] + F[2], F[1] + F[2]); k = F[2] / 400; m, g = self.mask([part], b, k), self.mask([fore], b, k); h = np.zeros((400, 400), np.uint8); P = np.argwhere(m)[:, ::-1].astype(np.int32); cv2.fillPoly(h, [cv2.convexHull(P)], 1); v = float(((h[:g.shape[0], :g.shape[1]] > 0) & ~m & ~g).sum() / max(h.sum(), 1)); self.said["inside"] = round(v, 3)
            if v > LIM["inside"] and have(palm): z = (h > 0) & ~m & ~g & self.mask([palm], b, k); v = float(z.sum() / h.sum()); self.said["inside"] = round(v, 3)
            if v > LIM["inside"]: say((F[0] + F[2] / 2, F[1] + F[2] / 2), 1.3 * F[2], "inside: the inside of the cuff is one piece that goes on behind the wrist from the one side to the other: when the hand turns one looks into it")
        if self.hang:
            A = self.arm_of(L); n = [n for n, S_ in zip(("the hand (palm, thumb, index ..)", "the inside of the cuff (cuff_in..)"), (A[1], A[2])) if not S_]; ids = [q.id for q in L.shapes if q.kind == "fill"]; first = next((i for i, q in enumerate(ids) if re.match(HAND, q)), None); self.said["pieces"] = 3 - len(n)
            if n: say(W, 1400, f"names: there is no {' and no '.join(n)}: the arm is taken apart by these names")
            elif not (max(i for i, q in enumerate(ids) if q.startswith("cuff_in")) < first < max([i for i, q in enumerate(ids) if q.startswith("cuff") and not q.startswith("cuff_in")], default=-1)): say(W, 1400, "names: back to front they are cuff_in.., the hand, cuff..: the hand comes out of the cuff")
        if all(have(p) for p in self.names):
            U = [u for u in self.uncovered() if u[1] == part]; self.said["cover"] = sum(u[0] for u in U); X += [(u[0], u[2], u[3]) for u in U[:4]]
        X += self.palette(part)
        if frame is None: return X
        x, y, z = frame; return [q for q in X if x < q[1][0] + q[1][2] / 2 < x + z and y < q[1][1] + q[1][2] / 2 < y + z]

    def palette(self, part):
        H0, self.H0 = self.H0, 0                                                           # (every place of it is new)
        try: return Tall.palette(self, part)
        finally: self.H0 = H0

    def on(self, part, P):
        P = np.asarray(P, float); lo, hi = P.min(0) - 8, P.max(0) + 8; k = max(1.0, float((hi - lo).max()) / 900); a = self.layers[part].render(lo, k, tuple(int(v) for v in np.ceil((hi - lo) / k) + 1), 1)[1] > .5; q = ((P - lo) / k).astype(int); return a[q[:, 1], q[:, 0]]

    def across(self, part, p, v, far=600): u = np.arange(-far, far); g = self.on(part, p + u[:, None] * np.array([-v[1], v[0]])); l, _ = nd.label(g); i = np.flatnonzero(g); return 0.0 if not len(i) else float((l == l[i[np.abs(i - far).argmin()]]).sum())

    def edges(self, part, frame):
        """an outline without ink is a fault only where it is covered: where it shows, the design says whether there is a line. And a wrist has none under its cuff"""
        up = np.zeros((1000, 1000), bool); (x, y), k = self.window(frame); keep = []; s = self.names[part]
        for p in self.above(part): up |= self.alpha(p, frame) > .5
        near = _far(up)
        for n, w in Board.edges(self, part, frame):
            if w.startswith("the outline has no ink"):
                P = np.array([[float(v) for v in p] for p in re.findall(r"(-?\d+),(-?\d+)", w)]); q = P.clip(0, 999).astype(int); seen = near[q[:, 1], q[:, 0]] > 6
                if seen.mean() > .5 or self.hang: continue
                if part.endswith("_palm") and (np.hypot(*(P * k + [x, y] - self.J[s]["W"]).T) < 420).any(): continue
                if part.endswith("_palm") and self.held and (nd.binary_dilation(self.alpha(f"{self.hand[s]}_fingers", frame) > .5, iterations=8)[q[:, 1], q[:, 0]]).any(): continue
                if part.endswith("_cuff") or part.endswith("_cuff_l"): continue
            if self.hang and "its edge stops where" in w: continue
            keep.append((n, w))
        return keep

    def gate(self, part):
        S, B, E = Board.gate(self, part); X = self.extra(part) if part in self.names else []; S.update(self.said, new=len(X)); return S, B, [(f, w) for _, f, w in X] + E

    def passes(self, part, S):
        if re.search(r"_cuff(_l)?$", part): S = dict(S, found=S["found"] + 15, false=S["false"] - 12)      # (of the inside of a cuff only two corners show: a few pixels of line are many percent)
        return super().passes(part, S)

    def done(self, part, leave=""):
        self.count["done"] += 1
        if part not in self.layers or not self.layers[part].shapes: return (f"`{part}`: LEFT AWAY: {leave}" if leave else f"nothing is drawn of `{part}`"), None
        S, B, E = self.gate(part); ok = self.passes(part, S); L = tall.easel.LIM; out = [f"`{part}`: lines found {S['found']}% (at least {L['found']:.0f}), lines that are not in the design {S['false']}% (at most {L['false']:.0f}), colour right {S['colour']}% (at least {L['colour']:.0f}), largest wrong patch {S['blob']} (at most {L['blob']}), faulty edge {S['bare']} units (at most {L['bare']})." + (" " + ", ".join(f"{k} {v}" for k, v in self.said.items()) + "." if self.said else "")] + [f"- frame {self._f(f)}: {w}" for f, w in E[:8]] + [f"- frame {self._f(t)}: {w}" for _, t, w in B[:12 if not ok else 4]]; out.append("PASSED." if ok else f"LEFT AS IT IS: {leave}" if leave else "NOT DONE. Mend these, the largest first, then call done again; or call it with `leave` and say why it stays."); return "\n".join(out), self.picture(self.frame_of(part), part)

    def finished(self, f, n=1000): return self.mine(f, None, n, None, 2)[0].clip(0, 255).astype(np.uint8)

    # -- the ink, and what the rig reads
    def arm_of(self, L):
        """a hanging arm, taken apart by its names -> (sleeve and cuff, hand, inside of the cuff)"""
        hand = {s.id for s in L.shapes if re.match(HAND, s.id)}; inn = {s.id for s in L.shapes if s.id.startswith("cuff_in")}
        for _ in range(2): hand |= {s.id for s in L.shapes if s.on and s.on[0] in hand}; inn |= {s.id for s in L.shapes if s.on and s.on[0] in inn}
        return [s for s in L.shapes if s.id not in hand | inn], [s for s in L.shapes if s.id in hand], [s for s in L.shapes if s.id in inn]

    def her(self, c, near=8.0):
        """a colour that was read a little off -> the one of hers that it is"""
        if not hasattr(self, "main"):                                                      # her colours, those that differ by a hair taken together, the most used first
            k, n = np.unique(np.round(self.hers).astype(int), axis=0, return_counts=True); self.main = []
            for q in k[np.argsort(-n)]:
                if all(np.linalg.norm(lab(np.float32([[q]]))[0, 0] - l) > 5 for _, l in self.main): self.main.append((tuple(float(v) for v in q), lab(np.float32([[q]]))[0, 0]))
        l = lab(np.float32([[c]]))[0, 0]; q, d = min(((q, float(np.linalg.norm(l - m))) for q, m in self.main), key=lambda z: z[1]); return q if d < near else c

    def settle(self):
        """the last hand on the ink: every line once more along the design's own, and a hand's outline as thin beside the sleeve's as an artist has it (an enlarged picture has it too thick): .7 of it, the lines inside half of that"""
        self.inked = {}
        for p in self.names:
            for s in self.layers[p].shapes if p in self.layers and p != self.held else []:
                if s.closed and s.color is not None: s.color = self.her(s.color)
        for p in [p for p in self.names if p in self.layers and self.layers[p].shapes]:
            if not self.hang: self.ink_all(p)
        for p in [p for p in self.names if p in self.layers and self.layers[p].shapes]:
            L = self.layers[p]; S = self.arm_of(L)[1] if self.hang else L.shapes if re.search("_(palm|fingers)$", p) else []
            if not S: continue
            q = Layer("h"); q.shapes = S; W = [w for s in S if s.kind == "edge" and (b := q[s.on[0]]) is not None for w in q.rim(s, b, 6.0)[1]]
            if not W: continue
            k = min(1.0, .7 * self.outline / float(np.median(W))); I = [float(np.max(s.width)) for s in S if s.kind == "ink"]; i = min(1.0, .42 * self.outline / float(np.median(I))) if I else 1.0; self.inked[p] = (round(float(np.median(W)), 1), round(k, 2), round(i, 2))
            for s in S:
                if s.kind == "fill" and s.rimw is not None: s.rimw = np.asarray(s.rimw) * k
                elif s.kind == "edge" and s.width is not None: s.width = [v * k for v in s.width]
                elif s.kind == "ink": s.width = [max(1.0, v * (i if max(s.width) < .75 * float(np.median(W)) else k)) for v in s.width]

    def holds(self):
        """where the thing is held and which way it stands: the character file ([arms.POSE] grip, axis), else read off what is drawn"""
        L = self.layers[self.held]; big = max((q for q in L.shapes if q.kind == "fill"), key=lambda q: float(np.prod(np.ptp(q.P, 0)))); P = big.curve(4.0)[0]; y0, y1 = P[:, 1].min(), P[:, 1].max(); Y = np.linspace(y0 + .2 * (y1 - y0), y1 - .2 * (y1 - y0), 9); X = [(lambda x: (x.min() + x.max()) / 2)(P[np.abs(P[:, 1] - y) < 12][:, 0]) for y in Y]; m, b = np.polyfit(Y, X, 1); f = self.layers.get(f"{self.hand[self.sides_[0]]}_fingers"); y = float(np.mean([f.shapes[0].P[:, 1].min() if not f else np.vstack([s.P for s in f.shapes if len(s.P)])[:, 1].min(), np.vstack([s.P for s in f.shapes if len(s.P)])[:, 1].max()])) if f else (y0 + y1) / 2; o = np.array([self.ox, 0.0]); size = np.array([self.W0, self.H0], float)
        return np.array(self.arm["grip"], float) * size + o if "grip" in self.arm else np.array([m * y + b, y]), _unit(np.array(self.arm["axis"], float) if "axis" in self.arm else np.array([-m, -1.0]))

    def _raster(self, L, pad=14):
        Q = np.vstack([s.curve(8.0)[0] for s in L.shapes if len(s.P)]); x0, y0 = np.floor(Q.min(0) - pad); x1, y1 = np.ceil(Q.max(0) + pad); c, a = L.render((x0, y0), 1.0, (int(x1 - x0), int(y1 - y0)), 2); return np.dstack([np.where(a[..., None] > 1e-3, c / np.maximum(a[..., None], 1e-3), 0), a * 255]).round().clip(0, 255).astype(np.uint8), np.array([x0, y0], float)

    def export(self, only=None):
        """this pose's parts as the files the rig reads (docs/CAST.md), as the design shows them"""
        self.settle(); d = self.cast.run / "arms"; o = np.array([self.ox, 0.0]); P = self.pose; made = []; have = lambda p: p in self.layers and self.layers[p].shapes
        def save(f, L, **j):
            a, at = self._raster(L) if isinstance(L, Layer) else L; ys, xs = np.nonzero(a[..., 3] > 2); f = d / f; f.parent.mkdir(parents=True, exist_ok=True); Image.fromarray(a[ys.min():ys.max() + 1, xs.min():xs.max() + 1], "RGBA").save(f); f.with_suffix(".json").write_text(json.dumps(dict(at=[round(float(at[0] + xs.min() - o[0]), 2), round(float(at[1] + ys.min()), 2)], px=1.0, **{k: np.round(v, 4).tolist() if not isinstance(v, (str, bool)) else v for k, v in j.items()}, drawn=True), indent=1)); made.append(str(f.relative_to(d)))
        for p in self.names:
            if have(p): (self.dir / f"{p}.svg").write_text(self.layers[p].svg((self.W, self.H)))
        if self.hang: return self._hang(save, made)
        held = {}
        if self.held and have(self.held): g, x = self.holds(); held = dict(grip=g - o, axis=x); save(f"things/{self.held}.png", self.layers[self.held], **held)
        for s in self.sides_:
            q = "_l" if self.both and s == "l" else ""; j = {k: v - o for k, v in self.J[s].items()}; h = self.hand[s]; v = _unit(j["W"] - j["E"])
            if have(p := f"{P}_upper{q}"): save(f"{P}/upper{q}.png", self.layers[p], S=j["S"], E=j["E"], free=True)
            if have(p := f"{P}_fore{q}"): save(f"{P}/fore{q}.png", self.layers[p], E=j["E"], W=j["W"], free=True)
            if have(p := f"{P}_cuff{q}"): save(f"{P}/cuff{q}.png", self.layers[p], E=j["E"], W=j["W"])
            if have(p := f"{h}_palm"): wide = max(self.across(p, self.J[s]["W"] + t * v, v) for t in range(40, 520, 40)); save(f"hands/{h}/palm.png", self.layers[p], W=j["W"], dir=v, width=wide, side=s, **held)
            if have(p := f"{h}_fingers"): save(f"hands/{h}/fingers.png", self.layers[p])
            else: (d / f"hands/{h}/fingers.png").unlink(missing_ok=True)
        return made

    def _hang(self, save, made):
        """the hanging arms: the body sheet's own (easel_whole.py draws them from its folder and writes the sheet), and, for a hand that can change there, the arm in pieces"""
        W = self.cast.run / "draw/whole"
        for p in self.names:
            if p not in self.layers: continue
            f = W / f"{p}.txt"; (W / f"{p}.before_hang.old").exists() or shutil.copy(f, W / f"{p}.before_hang.old"); f.write_text(self.layers[p].text()); made.append(f"draw/whole/{p}.txt")
        Tall(str(self.cast.run)).export()
        for s in self.sides_:
            if not (self.cast.t.get("body", {}).get(f"arm_{s}") or {}).get("hands") or f"arm_{s}" not in self.layers: continue
            A, B, C = Layer("a"), Layer("b"), Layer("c"); A.shapes, B.shapes, C.shapes = self.arm_of(self.layers[f"arm_{s}"]); a, at = self._raster(A); j = self.J[s]; up, fo, e, _ = arms.cut(a, (*at, 1.0), j["S"], j["E"], j["W"], flat=True); o = np.array([self.ox, 0.0]); w = dict(E=e - o, W=j["W"] - o); save(f"hang_{s}/upper.png", (up, at), S=j["S"] - o, E=e - o); save(f"hang_{s}/fore.png", (fo, at), **w); C.shapes and save(f"hang_{s}/cuff.png", C, **w); v = _unit(j["W"] - j["E"]); L = Layer("b"); L.shapes = B.shapes; self.layers["b"] = L; save(f"hands/own_{s}/palm.png", L, W=j["W"] - o, dir=v, width=max(self.across("b", j["W"] + t * v, v) for t in range(40, 400, 40)), side=s); self.layers.pop("b")
        return made


def tools():
    T = copy.deepcopy(TOOLS); T[0]["description"] = "See a square window of the design as 1000 x 1000 pixels. A pixel in that picture is one unit in `draw` with the same frame. Several looks can be asked for at once. With `part`: that part of the drawing alone, with nothing lying on it, and a list of its shapes; or `reference`: the artist's own picture of her (the frame is then in its pixels)."; return T


def brief(c, scene, parts, d, mend, say, base):
    """-> (the instructions, the task, the tools)"""
    B = Traced(str(c.run), scene, dir=d); p = lambda k: {q: str(v) for q, v in B.cast.parts[k].items()}; f = B.frame_all(); m = B.M[::6, ::6].reshape(-1, 3).astype(np.float32); pal = B._palette(m[np.abs(m - B.bg).max(-1) > 10], 22); front = [q for q in B.names if q in B.layers and q not in parts]
    t = [f"The design is {B.W} x {B.H} pixels; the arm lies in the frame {B._f(f)}. Everything else in it (face, hair, torso, skirt) is finished and lies on the easel already: it is not yours. Outlines are about {B.outline:.0f} pixels wide, lines inside a form {B.inner:.0f}.", f"Her flat colours: {', '.join(hexa(v) for v, _ in pal)}. The ink: {hexa(B.ink)}.", f"The parts of this arm, front to back: {', '.join(B.names)}." + (f" Drawn already: {', '.join(front)}." if front else ""), "", "Draw, in this order (from the front to the back):" if len(parts) > 1 else "Draw:", ""]
    for k in parts: q = p(k); t += [f"`{k}`: {q['part']}.", *([f"  Hidden places: {q['hidden']}."] if q["hidden"] else []), f"  Not on it: {q['without']}.", *([f"  {q['note']}."] if q["note"] else []), ""]
    if say: t += ["This is drawn already. But something is still wrong here:", say, "Look at each place in the design and at yours (`look` with `part`). Put it right: replace, move, add, take away. Change nothing else. End with done."]
    elif mend: t += ["Another hand has drawn these already and they did not pass. Begin with `done` on each: it says what is wrong and shows it. Put that right, a whole window at a time. Keep what is good."]
    else: t += ["Begin with looks: the whole arm, then the part up close." + (" The old arm's shapes are listed by look with its name." if B.hang else "")]
    return base + (ROOT / "prompts/easel_trace.txt").read_text(), "\n".join(t), ["look", "draw", "done"]


# -- a gate that was never seen to fail proves nothing ---------------------------------------------------------------------
def sabotage(B, part):
    """first what is wrong where the design shows something (easel.py), then what a drawer does wrong where it is hidden: the gate that is meant for it has to notice"""
    from .easel import sabotage as shown
    ok = shown(B, part); keep = B.layers[part]; s = B.names[part]; n = c = 0; each = lambda L, f: [setattr(q, "P", f(q.P)) for q in L.shapes if len(q.P)]; j = B.J.get(s, {}); fr = B.mate(part, "fingers") or (s and f"{B.hand[s]}_fingers"); back = lambda P, a, v, d: P - np.outer(np.clip((P - a) @ v - d, 0, None), v)      # what goes beyond d from a in direction v is pushed back
    def stops(L): each(L, lambda P: back(P, j["E"], _unit(j["E"] - j["S"]), -160))
    def low(L): each(L, lambda P: back(P, j["S"], _unit(j["S"] - j["E"]), -170))
    def bare_wrist(L): each(L, lambda P: back(P, j["W"], _unit(j["E"] - j["W"]), 15))
    def ends_short(L): m = B.layers[fr]; Q = np.vstack([q.P for q in m.shapes if len(q.P)]); x = Q[:, 0].min() if s == "r" else Q[:, 0].max(); each(L, lambda P: np.c_[np.minimum(P[:, 0], x + 30) if s == "r" else np.maximum(P[:, 0], x - 30), P[:, 1]])
    def eaten(L): Q = np.vstack([q.P for q in L.shapes if len(q.P)]); a, b = Q[:, 0].min(), Q[:, 0].max(); each(L, lambda P: np.c_[b - (b - P[:, 0]) * .72, P[:, 1]])
    def corner(L): q = max((q for q in L.shapes if q.kind == "fill"), key=lambda q: float(np.prod(np.ptp(q.P, 0)))); a, b = q.P.min(0), q.P.max(0); m = (a + b) / 2; k = lambda x0, x1, y0, y1: [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]; L.shapes = [Shape("x1", "fill", k(a[0], a[0] + 40, a[1], a[1] + 40), [True] * 4, q.color), Shape("x2", "fill", k(b[0] - 40, b[0], b[1] - 40, b[1]), [True] * 4, q.color)]
    def stunted(L): a = j["W"]; each(L, lambda P: a + (P - a) * .7)
    def gaudy(L): max((q for q in L.shapes if q.kind == "fill"), key=lambda q: float(np.prod(np.ptp(q.P, 0)))).color = (30, 200, 60)
    def nameless(L): L.shapes = [q for q in L.shapes if not q.id.startswith("cuff_in") and not (q.on and q.on[0].startswith("cuff_in"))]
    up, palm, cuff, th = "_upper" in part, part.endswith("_palm"), re.search("_cuff(_l)?$", part), part == B.held; norm = lambda w: re.sub(r"[-\d.]+", "", w); base = {norm(w) for _, _, w in B.extra(part)}
    for f, gate, able in ((stops, "elbow", up), (low, "elbow", up), (bare_wrist, "wrist", palm), (ends_short, "seam", palm and B.held), (eaten, "behind", th), (corner, "inside", cuff), (stunted, "cover", palm and not B.held), (gaudy, "palette", True), (nameless, "names", B.hang)):
        if not able: continue
        B.layers[part] = copy.deepcopy(keep); f(B.layers[part]); got = [w for _, _, w in B.extra(part) if w.startswith(gate) and norm(w) not in base]; n += bool(got); c += 1; print(f"  {f.__name__:10} {'caught' if got else 'MISSED'} by {gate:8} {got[0][:110] if got else B.said}")
    B.layers[part] = keep; print(f"{n} of {c} caught"); return ok and n == c


# -- all of it ------------------------------------------------------------------------------------------------------------
def score(S): return S["found"] + S["colour"] - S["false"] - .01 * min(S["blob"], 2000) - .02 * min(S["bare"], 2000) - 4 * S.get("new", 0)


def run(a, c, S):
    """draw these poses, each from its design -> what it cost, a list"""
    d = f"{a.dir}/arms"; D = c.run / d; D.mkdir(parents=True, exist_ok=True); t0 = time.time(); total = []; three = threading.Semaphore(3); only = a.only and a.only.split(","); clock = lambda: f"{(time.time() - t0) / 60:5.1f} min"; board = lambda s: Traced(str(c.run), s, dir=d); say_ = lambda s: "  ".join(f"{k} {v}" for k, v in s.items())
    def session(scene, parts, by, mend=False, say="", tag=""):
        z = f"{d}/_{parts[0]}{tag}"; (c.run / z).mkdir(parents=True, exist_ok=True); q = [sys.executable, "-m", "kirie.easel_run", str(c.run), ",".join(parts), "--arms", scene, "--by", by, "--dir", z, "--seed", d, "--minutes", str(a.minutes), *(["--mend"] if mend or say else []), *(["--say", say] if say else [])]
        with three: r = subprocess.run(q, capture_output=True, text=True, cwd=ROOT)
        if r.returncode: print(f"  {parts}: {r.stderr[-600:]}", flush=True); return None
        R = json.loads(r.stdout.strip().splitlines()[-1]); total.append(dict(R, what=f"{parts[0]}{tag}")); print(f"{clock()}  {parts[0]}{tag}: {R['minutes']} min, ${R['dollars'] or 0:.2f}", flush=True); return c.run / z
    def keep(scene, parts, z, force=False):
        """the new drawing takes the old one's place, unless it is worse -> what does not pass"""
        bad = []
        for p in parts:
            f, n = D / f"{p}.txt", z / f"{p}.txt"
            if not n.exists() or not n.read_text().strip(): (p.endswith(("_cuff", "_cuff_l")) and not f.exists()) or bad.append(p); continue
            old = f.read_text() if f.exists() else ""; s0 = board(scene).gate(p)[0] if old and not force else None; f.write_text(n.read_text()); B = board(scene); s = B.gate(p)[0]
            if s0 and score(s) < score(s0) - .5: f.write_text(old); print(f"            {p}: no better, the old one stays: {say_(s)}", flush=True); s = s0; B = board(scene)
            elif old: (D / f"{p}.before.old").write_text(old)
            ok = B.passes(p, s); print(f"{clock()}  {p:14} {say_(s)}{'' if ok else '   does not pass'}", flush=True); ok or bad.append(p)
        return bad
    def draw(scene, parts):
        if scene != "hang": [(D / f"{p}.txt").rename(D / f"{p}.before.old") for p in parts if (D / f"{p}.txt").exists()]
        z = session(scene, parts, a.by); bad = keep(scene, parts, z) if z else parts
        if bad and a.by2 and (z := session(scene, bad, a.by2, mend=all((D / f"{p}.txt").exists() for p in bad), tag="_2")): keep(scene, bad, z)
    def pose(scene):
        B = board(scene); W = [[[p for p in g if only is None or {p, scene} & set(only)] for g in w] for w in B.waves]
        if B.hang:
            for p in B.names: (D / f"{p}.txt").exists() or shutil.copy(c.run / f"draw/whole/{p}.txt", D / f"{p}.txt")
        for w in W:
            with ThreadPoolExecutor(3) as ex: list(ex.map(lambda g: draw(scene, g), [g for g in w if g]))
        for n in range(1):                                                                 # the finished arm: what no part was asked for goes to the part it lies next to
            todo = {}
            for _, p, f, w in board(scene).uncovered(): todo.setdefault(p, []).append(f"- frame {Board._f(f)}: {w}")
            if not todo: break
            for p, w in todo.items(): print(f"            the whole: {p}: {'; '.join(w[:3])}", flush=True); z = session(scene, [p], a.by2 or a.by, say="\n".join(w[:6]), tag=f"_w{n + 1}"); z and keep(scene, [p], z)
    try:
        if a.ask: p = a.ask[0]; s = next(s for s in S if p in board(s).names); z = session(s, [p], a.by2, say=f"- {a.ask[1]}", tag="_3"); z and keep(s, [p], z, True); S = [s]
        else: S = [s for s in S if only is None or set(only) & {s, *board(s).names}]
        if not a.ask and not a.export:
            with ThreadPoolExecutor(3) as ex: list(ex.map(pose, S))
    finally:
        T = dict(minutes=round((time.time() - t0) / 60, 1), dollars=round(sum(r["dollars"] or 0 for r in total), 2), sessions=len(total)); f = D / "total.json"; L = json.loads(f.read_text()) if f.exists() else []; total and f.write_text(json.dumps([*L, dict(T, sessions_=total)], indent=1)); print(json.dumps(T), flush=True)
    if not a.no_export:
        for s in S: B = board(s); m = B.export(); print(f"  {s}: {', '.join(m)}  ink of the hand {B.inked}", flush=True)
