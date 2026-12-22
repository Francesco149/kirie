"""Arms that go through a drawing of their own between hanging and posed ([arms.mid], `via`; docs/CAST.md "Through the middle").

One picture of a sleeve can be bent by so much; further, its pattern tangles and its cuff tears off its hand. So three drawings share the way: the hanging arm up to FIRST, a drawing with the forearm level before her belly up to SECOND, then the pose's own. Where one takes over from another both are bent towards each other, neither by more than BEND degrees
from what it was drawn for; the places are looked for (`match`, `pair`), as in arms_free.py. The angles of shoulder and elbow run through all of it on one curve, so the arm is fast where the drawing changes.

In the middle of every switch the drawing between is just as it was drawn. So whoever goes straight from one pose to another (the one parameter falls as the other rises) comes through that drawing as well, with nothing to be done for it: no hand turns from its back to its palm in one frame. Two poses that hold one thing are the exception: they go straight.
For a thing in both hands the drawing between leads to the place where the hands meet; from there on the thing is there. Her left arm goes through the mirror image."""
import cv2
import numpy as np
from scipy import ndimage as nd
from scipy.interpolate import PchipInterpolator, RBFInterpolator
from . import arms, arms_braid, arms_free, arms_steps as steps
from .arms import WAKE, _unit, ang, pull, rot, wrap
from .arms_comes import Comes
from .arms_free import SIZE, bent, cover, onto, rim, share
from .pose import ss

FIRST, SECOND, BOTH = .34, .64, .27                                                     # where on the switch the drawing between comes, where it goes; where it comes for a thing in both hands
COMES, HANDS, LAST, HOLDS = (.22, .34), .51, .91, .70                                              # with the hanging arm's twin: from where to where the drawing between fades in over it; where the first of several hands takes over (past the middle: there every way shows the one relaxed hand), where the pose's own does, and one that holds something
BEND = 57.0                                                                             # so far a drawing may be bent from what it was drawn for
WRIST = 12.0, 40.0                                                                      # degrees the hanging hand turns in its wrist (it is one picture with its cuff), degrees the hand of the drawing between does
SINK = .42                                                                              # how far below its place, in half face widths, a thing for two hands is taken up
FORE = .30                                                                              # how much of the way to the length of the drawing between the forearms of such a pose are seen there (0: as in the pose, 1: as in that drawing)


FINE, CALM, EVEN = 54, .10, .25                                                                    # master pixels between two points of a sleeve that is seen in many poses; along how much of its outline, in half face widths, a dent in it is smoothed away; how far apart two places still give alike


def unpull(V, A, B, k, lo=.12, wide=.66):
    """back from what `pull` did"""
    L = np.hypot(*(B - A)); u = (B - A) / L; x = np.linspace(-1, 3, 401); t = (V - A) @ u / L; return V + np.outer(L * (np.interp(t, x + (k - 1) * np.clip((x - lo) / wide, 0, 1), x) - t), u)


class Via(Comes):
    level = 60.0                                                                        # (a drawing is not bent further than BEND, so a cup can be kept upright nearly all the way)
    drop, most = SINK, .38
    def one(self, p): return bool(p.via and not p.both and p.sleeve != "own")               # the sleeve of the drawing between stays on, all the way into this pose
    def whole(self, p): return bool(p.both and p.via and p.via.braid and p.line is not None and p.sleeve != "own")      # .. and into one of both arms (arms_both.py)
    def chained(self, p): return bool(self.one(p) and p.through and all(self.hands[h].marks for h in (p.via.hand, *p.through, p.hand)))      # hands in steps
    def twin(self, p): return bool(p.via and p.via.twins)                                  # the drawing between is the hanging arm's own, stroke by stroke
    def start(self, p): return .5 if not p.via or p.both else SECOND if not self.chained(p) else HOLDS if self.hands[p.hand].holds else LAST
    def end(self, p): return .5 if not p.via else BOTH if p.both else COMES[1] if self.twin(p) else FIRST
    def first(self, p): return self.end(p) - (COMES[1] - COMES[0]) * self.twin(p)        # from here on the drawing between is there; it is whole at `end`
    def swing(self, p): a, b = self.first(p), self.end(p); return super().swing(p) if not p.via else (0, WAKE - .001, WAKE, *(WAKE + (a - WAKE) * v for v in (.25, .5, .75)), a, *([(a + b) / 2, b] if b > a else []), b + .001, 1)
    def onto_(self, p): return super().onto_(p) if not p.via else ((self.even(p), 1.0), p.via)
    def keys(self, p): return super().keys(p) if not p.via else self.grid(p)[0] if self.one(p) else (lambda b: (0, b - .001, b, *(b + (1 - b) * v for v in (.25, .5, .75)), 1))(self.start(p))
    def grid(self, p):
        if not p.via: return super().grid(p)
        b = self.start(p)
        if self.one(p): K = tuple(round(v, 6) for v in ((.5, (.5 + b) / 2, b, *(b + (1 - b) * v for v in (.25, .5, .75)), 1) if b < .8 else (.5, *(.5 + (b - .5) * v for v in (.25, .5, .75)), b, (1 + b) / 2, 1))); return (0, *K), (0, *(round(1 - v, 6) for v in K[-2:0:-1]), .5, 1)
        return (0, .5, b, *(b + (1 - b) * v for v in (.25, .5, .75)), 1), (0, *((1 - b) * v for v in (.25, .5, .75, 1)), .5, 1)
    def said(self, p): return {} if not p.via else dict(at=self.start(p), via=self.between[p.key])

    def path(self, p, M, P, A): return [(WAKE, 0), (.5, M), (1, P)]                          # shoulder and elbow on the way up with hands in steps, against the arm A as it hangs. What arms_fetch.py has otherwise
    def short(self, p, q, i): return 1.0                                                    # how much shorter the upper arm (0) and the forearm (1) are seen on it, for pointing at us
    def low_keys(self, p, K, turns=True): return K                                                      # the keys the sleeve needs for that

    # -- where the drawings change -----------------------------------------------------------------------------------
    def far(self, p):
        if p is self.__dict__.get("seen", (None,))[0]: return self.seen[1], 1.0
        if not (p.both and p.via): return super().far(p)
        return self._up(p, 1.0)[2:]

    def even(self, p):
        """how long the upper arm of the drawing between is seen where it comes, as a share of what is drawn: for a pose of both arms, whose elbows may lie lower, on the even way from the hanging arm's length to the pose's"""
        if not (p.both and p.via): return 1.0
        A = self.arm[p.side][0]; L = lambda v: float(np.hypot(*v)); return float(np.clip((L(A.E - A.S) * L(p.E - p.S)) ** .5 / L(p.via.E - p.via.S), .8, 1.25))

    def _up(self, p, w):
        """a thing for both hands comes from below: the upper arms keep their length (between that of the drawing before and the pose's own), the forearms are seen a little longer, and the elbows go where that puts them, outwards"""
        if not p.via: return super()._up(p, w)
        m = p.via; L = lambda v: float(np.hypot(*v)); l1, l2 = (self.even(p) * L(m.E - m.S) / L(p.E - p.S)) ** (.5 * w), float(np.clip(L(m.W - m.E) / L(p.W - p.E), .6, 2.2)) ** (FORE * w); a, b = l1 * L(p.E - p.S), l2 * L(p.W - p.E); D = p.W + [self.aside(p, w), self.drop * self.R * w] - p.S; d = float(np.clip(L(D), abs(a - b) + 1, a + b - 1)); u = np.sign(D[0] * (p.E - p.S)[1] - D[1] * (p.E - p.S)[0]) or 1.0
        E = p.S + a * rot(D / L(D), u * np.degrees(np.arccos(np.clip((a * a + d * d - b * b) / (2 * a * d), -1, 1)))); s = wrap(ang(E - p.S) - ang(p.E - p.S)); return s, wrap(ang(p.S + D - E) - ang(p.W - p.E)) - s, l1, l2

    def coarse(self, p):
        """a drawn arm in few points: sleeve and hand, as they lie at rest"""
        memo = self.__dict__.setdefault("rough", {})
        if p.name + p.side in memo: return memo[p.name + p.side]
        from .model import grid
        low = lambda pic: (lambda g: (g[0], g[2]))(grid(np.where(pic.a[..., 3:] > 128, pic.a, 0), 60 / pic.box[2], pic.box, 0)); h = self.hands[p.turn or p.hand]; flip = -1.0 if h.side != p.side else 1.0; b = wrap(ang(p.W - p.E) - ang(h.dir * [flip, 1])); put = lambda V: p.W + rot((V - h.W) * [flip, 1], b)
        U, TU = low(p.upper); F, TF = low(p.fore); K, TK = low(h.palm); K = put(K); r = self.r1(p)
        if h.fingers: K2, T2 = low(h.fingers); TK = np.r_[TK, T2 + len(K)]; K = np.r_[K, put(K2)]
        U0 = p.lay(U) if p.lay else U; q = 14.0; memo[p.name + p.side] = o = dict(U=U, U0=U0, TU=TU, F=F, TF=TF, K=K, TK=TK, wu=share(U, p.S, p.E, p.W, r, "upper"), wf=share(F, p.S, p.E, p.W, r, "fore"), hand=wrap(ang(K.mean(0) - p.W) - ang(p.W - p.E)), size=float(np.sqrt(cover(K, TK, (*(K.min(0) - q), *(K.max(0) + 2 * q)), q).sum())) * q); return o

    def posed(self, p, a, l=(1.0, 1.0), turn=0.0, z=1.0):
        """the same, its shoulder and its elbow turned by a, its halves seen l times as long, its hand turned in the wrist"""
        c = self.coarse(p); S, E = p.S, p.S + l[0] * (p.E - p.S); W = E + l[1] * (p.W - p.E); at = lambda Q, w: S + rot(bent(Q, E, w, a[1]) - S, a[0]); return at(pull(c["U0"], p.S, p.E, l[0], wide=p.wide), c["wu"]), at(pull(c["F"], p.E, p.W, l[1]) + E - p.E, c["wf"]), at(W + z * rot(c["K"] - p.W, turn), np.ones(len(c["K"])))

    def pair(self, p, M, P):
        """where the pose's drawing takes over from the one between: how far shoulder and elbow have come from M to P, where the two lie best upon each other -> the angles, how the hands turn towards each other, how long each is seen, how large its hand"""
        m = p.via; c, d = self.coarse(m), self.coarse(p); L = lambda v: float(np.hypot(*v)); g = [(L(u) / L(v)) ** .5 for u, v in ((p.E - p.S, m.E - m.S), (p.W - p.E, m.W - m.E))]; lm = tuple(v ** (4 * self.start(p) - 2 if self.one(p) else 1) for v in g); lp = tuple(u / v ** 2 for u, v in zip(lm, g)); h = self.hands[p.hand]; up = self.things[h.holds].upright if h.holds else 0.0; z = float(np.clip(d["size"] / c["size"], *SIZE)) ** .5; q = 14.0; best = None; one = self.one(p); iou = lambda a, b: (a & b).sum() / max((a | b).sum(), 1)
        for x in np.arange(.2, .81, .1):
            for y in np.arange(.12, .25, .04) if h.holds else np.arange(.65, .81, .05):      # (what she holds comes to be there low, before the arm is up; a gesture opens where it is meant to be, not across her chest)
                H = M[0] + x * (P[0] - M[0]), M[1] + y * (P[1] - M[1]); am, ap = [H[i] - M[i] for i in (0, 1)], [H[i] - P[i] for i in (0, 1)]; level = -up * float(np.clip(sum(ap), -self.level, self.level)); D = wrap(d["hand"] + level - c["hand"]); tm = float(np.clip(D * ((.75 if one else .55) if up else .2), -WRIST[1], WRIST[1])); tp = float(np.clip(tm - D, *((-11, 11) if up and one else (-6, 6) if up else (-42, 42)))); u, f, k = self.posed(m, am, lm, tm, z); u2, f2, k2 = self.posed(p, ap, lp, level + tp, 1 / z); V = np.r_[u, f, k, u2, f2, k2]; B = (*(V.min(0) - q), *(V.max(0) + 2 * q)); s1 = cover(u, c["TU"], B, q) | cover(f, c["TF"], B, q); s2 = cover(u2, d["TU"], B, q) | cover(f2, d["TF"], B, q); left = abs(D - tm + tp); v = iou(s1, s2) + .5 * iou(cover(k, c["TK"], B, q), cover(k2, d["TK"], B, q)) - (.02 * max(0, abs(am[1]) - BEND) + .02 * max(0, abs(ap[1]) - BEND) if not one else .03 * max(0, left - 12)) - .1 * abs(x - y)      # (one sleeve is not two that have to lie on each other: there it is the hands that have to point one way)
                if best is None or v > best[0]: best = v, H, tm, tp, x, y
        v, H, tm, tp, x, y = best; return dict(at=H, turn=(tm, tp), long=(lm, lp), size=(z, 1 / z), level=-up * float(np.clip(H[0] + H[1] - P[0] - P[1], -self.level, self.level)), found=[round(float(k), 2) for k in (v, x, y)])

    def give(self, p, a, l, Q, even=0.0):
        """how the sleeve of p has to give, posed so, for its outline to be that of another's Q (upper arm, forearm, their triangles) -> one fn for its upper arm, one for its forearm: shifts, each on its own chain. even: neighbours within so many half face widths go together, or a braid gets jagged where the one side of a sleeve gives and the other does not"""
        c = self.coarse(p); u, f, _ = self.posed(p, a, l); q = 14.0; V = np.r_[u, f, Q[0], Q[1]]; B = (*(V.min(0) - 3 * q), *(V.max(0) + 3 * q)); e = float(np.hypot(*(p.W - p.E))); v = (p.W - p.E) / e; cuff = 1 - ss(.62, .84, np.r_[np.zeros(len(u)), (c["F"] - p.E) @ v / e]); d = onto(rim(cover(u, c["TU"], B, q) | cover(f, c["TF"], B, q), B, q), rim(cover(Q[0], Q[2], B, q) | cover(Q[1], Q[3], B, q), B, q), np.r_[u, f], self.R, .35) * cuff[:, None]
        if even:
            P = np.r_[c["U0"], c["F"]]; K = np.exp(-((P[:, None] - P[None]) ** 2).sum(-1) / (2 * (even * self.R) ** 2)); K /= K.sum(1)[:, None]; d = K @ d
            X = np.r_[u, f] + d; d = d + K @ (onto(rim(cover(X[:len(u)], c["TU"], B, q) | cover(X[len(u):], c["TF"], B, q), B, q), rim(cover(Q[0], Q[2], B, q) | cover(Q[1], Q[3], B, q), B, q), X, self.R, .2) * cuff[:, None])      # (what that took off the outline is asked for once more; to the last pixel it would crush the braid)
        def fn(V, d): g = RBFInterpolator(V, d, neighbors=24, smoothing=1.0, kernel="linear"); k = lambda X: np.hypot(*(X[:, None] - V[None]).transpose(2, 0, 1)).min(1); return lambda X: g(X) * (1 - ss(150, 500, k(X)))[:, None]
        return fn(c["U"], rot(d[:len(u)], -a[0])), fn(c["F"], rot(d[len(u):], -(a[0] + a[1])))

    def hang(self, s, A, parent, shoulder, elbow, a, box):
        o = super().hang(s, A, parent, shoulder, elbow, a, box)
        for p in self.of(s): p.via and self.way(p, A, a, box)
        return o

    def turns(self, p, A):
        """how far shoulder and elbow of a drawing are turned from those of the hanging arm"""
        d1, d2 = wrap(ang(p.E - p.S) - ang(A.E - A.S)), wrap(ang(p.W - p.E) - ang(A.Wr - A.E)); return d1, d2

    def way(self, p, A, a, box):
        m = p.via
        if (d := A.S - m.S) @ d > 9: S0, u = m.S, (m.E - m.S) / ((m.E - m.S) @ (m.E - m.S)); m.lay = lambda V, S0=S0, u=u, d=d: V + np.outer(1 - np.clip((V - S0) @ u, 0, 1), d); m.S = np.array(A.S, float)
        m1, m2 = self.turns(m, A); d1, d2 = self.turns(p, A); d2 = m2 + wrap(d2 - m2); M, P = (m1, m2 - m1), (d1, d2 - d1); G = self.go[p.key]; self.seen = m, self.even(p); X = self.sleeves(m, A, a, box, *M); keep = arms_free.TURN; arms_free.TURN = WRIST; x, y = self.match(m, X, *M)
        if abs(y * M[1]) > BEND: y = BEND / abs(M[1])
        H1 = x * M[0], y * M[1]; w = X[0](*H1); G["morph"] = self.morph(X, *H1); arms_free.TURN = keep; G["wrist"], G["hub"], a_, b_ = w, H1, self.end(p), self.start(p); found = self.info_match.pop(m.key); self.seen = None,
        if p.both: u = self._up(p, 1.0); H2 = P[0] + u[0], P[1] + u[1]; K = [(WAKE, 0), (a_, H1), (.5, H2), *(self.further(p, P) if self.whole(p) else ()), (1, P)]; G["leave"] = None
        elif self.chained(p): K = self.path(p, M, P, A); G["leave"] = B = dict(turn=(0.0, 0.0), size=(1.0, 1.0), long=((1.0, 1.0), (1.0, 1.0)), found=[]); H2 = None; self.info_match[p.key] = found      # (hands that follow each other ask for no place of their own: the arm goes evenly)
        else: B = self.pair(p, M, P); H2 = B["at"]; K = [(WAKE, 0), (a_, H1), (.5, M), (b_, H2), (1, P)]; G["leave"] = B; self.info_match[p.key] = found + B["found"]
        if self.one(p) or self.whole(p):                                                    # (where the forearm's picture begins, the upper arm under it has to have done all its giving: or their outlines part there)
            y, x = np.nonzero(m.fore.a[::4, ::4, 3] > 128); V = np.c_[x, y] * 4 * m.fore.box[2] + m.fore.box[:2]; on = (V - m.E) @ (m.W - m.E) < .12 * ((m.W - m.E) @ (m.W - m.E)); m.wide = float(np.clip(((V[on] - m.S) @ (m.E - m.S) / ((m.E - m.S) @ (m.E - m.S))).min() - .14, .3, .66)) if on.any() else .66
        if not p.both or self.whole(p): L = lambda v: float(np.hypot(*v)); l = L(p.E - p.S) / L(m.E - m.S), L(p.W - p.E) / L(m.W - m.E); u, f, _ = self.posed(p, (0.0, 0.0)); q = self.coarse(p); turned = [v - w for v, w in zip(P, M)]; G["fit"] = l, self.calmed(m, turned, l, self.give(m, turned, l, (u, f, q["TU"], q["TF"]), EVEN))
        if (self.one(p) or self.whole(p)) and m.braid and p.line is not None: G["braid"] = p.line, self.shown(p, l, G["fit"][1], turned[1])
        P = tuple(v if abs(v) > .5 else .5 for v in P); c = [PchipInterpolator([k for k, _ in K], [v[j] if k > WAKE else 0.0 for k, v in [(k, v if k > WAKE else (0, 0)) for k, v in K]]) for j in (0, 1)]; G["d"] = P; G["f"] = [lambda v, j=j: float(c[j](np.clip(v, WAKE, 1))) / P[j] for j in (0, 1)]; G["mid"] = M; G["low"] = H2; G["curve"] = c
        if self.chained(p): G["low"] = tuple(float(f(b_)) for f in c)
        if self.twin(p): self.carried(p, A, G, c)
        if self.one(p): B = G["leave"]; G["arrive"] = (0.0, B["turn"][1], 1.0, B["size"][1], 0.0)
        elif not p.both: B = G["leave"]; G["arrive"] = (0.0, B["turn"][1], 1.0, B["size"][1], 0.0); am, ap = [H2[i] - M[i] for i in (0, 1)], [H2[i] - P[i] for i in (0, 1)]; u, f, _ = self.posed(m, am, B["long"][0]); u2, f2, _ = self.posed(p, ap, B["long"][1]); cm, cp = self.coarse(m), self.coarse(p); G["give"] = self.give(m, am, B["long"][0], (u2, f2, cp["TU"], cp["TF"])), self.give(p, ap, B["long"][1], (u, f, cm["TU"], cm["TF"]))
        else: G["grip"] = 0.0, 0.0, 1.0, 1.0                                               # (the thing is there at once: its hands hold it as they will)

    def further(self, p, P):
        """a pose of both arms: where shoulder and elbow are on the way from where the hands meet to the pose"""
        return [(1 - w / 2, (P[0] + u[0], P[1] + u[1])) for w in (.75, .5, .25) for u in (self._up(p, w),)]

    def long_at(self, p, w):
        """how long the halves of the drawing between are seen there, w of the way back"""
        m = p.via; L = lambda v: float(np.hypot(*v)); return tuple(k * L(a) / L(b) for k, a, b in zip(self._up(p, w)[2:], (p.E - p.S, p.W - p.E), (m.E - m.S, m.W - m.E)))

    def gives(self, p, v, e, i, V):
        """how the upper arm (i 0) or the forearm (1) of the one sleeve gives on its way into a pose of both arms, v on the switch, its elbow turned by e: what gives turns with the cloth it is on"""
        a = self.end(p); k = float(ss(0, 1, (v - a) / (1 - a)))
        if k <= 0: return 0 * V
        m = p.via; X = self.fit(p)[1][i](V); a_ = np.radians((share(V, m.S, m.E, m.W, self.r1(m), ("upper", "fore")[i]) - i) * (e - self.turn_of(p))); return k * np.stack([X[:, 0] * np.cos(a_) - X[:, 1] * np.sin(a_), X[:, 0] * np.sin(a_) + X[:, 1] * np.cos(a_)], 1)

    def meeting(self, p, o):
        """the drawing between, of p or of o itself, where it hands over to the arms of a pose for both: lengths, the hand's turn and size, how the sleeve gives"""
        m = p.via; H = self.go[o.key]["low"]; M = self.go[p.key]["mid"]; a = H[0] - M[0], H[1] - M[1]; u = self._up(o, 1.0); L = lambda v: float(np.hypot(*v)); l = tuple(k * L(v) / L(w) for k, v, w in zip(u[2:], (o.E - o.S, o.W - o.E), (m.E - m.S, m.W - m.E))); c, d = self.coarse(m), self.coarse(o); D = wrap(d["hand"] - u[0] - u[1] - c["hand"]); up = u[:2]
        if self.whole(o): return a, l, float(np.clip(D, -WRIST[1], WRIST[1])), float(np.clip(d["size"] / c["size"], *SIZE)), [lambda V, i=i: 2 * self.gives(o, .5, a[1], i, V) for i in (0, 1)]      # (the same sleeve in both)
        u2, f2, _ = self.posed(o, up, u[2:]); return a, l, float(np.clip(D, -WRIST[1], WRIST[1])), float(np.clip(d["size"] / c["size"], *SIZE)), self.give(m, a, l, (u2, f2, d["TU"], d["TF"]))

    # -- the hanging arm's twin ------------------------------------------------------------------------------------------
    def carried(self, p, A, G, c):
        """from where the hanging arm wakes to where the drawing between comes its cloth goes to where the other's is, at whatever angle both are; from there to the end it stays on it, under it"""
        m = p.via; a, b = self.first(p), self.end(p); M = G["mid"]; T = steps.Twin(m.twins, m, A, share, bent); r = self.r1(m); r0 = self.r0[p.side]; l = lambda q: (self.even(p), self.short(p, {self.param(p): q}, 1)); G["hub"] = tuple(float(f(b)) for f in c); G["wrist"] = 0.0, 0.0, 1.0, 1.0, 0.0; S, E, W = A.S, A.E, A.Wr; w = lambda q: float(ss(WAKE, a, min(q, a))) if q < a else 1.0; memo = {}
        def moved(V, q, h):
            """the shift that carries each place there, on a chain that has turned by h of the elbow's angle"""
            if q <= WAKE: return 0.0
            s, e = (float(f(min(q, b))) for f in c); k = V.shape, V.tobytes()
            if k not in memo: memo[k] = T.to(V), share(V, S, E, W, r0)
            X, v = memo[k]; return w(q) * rot(T.there(X, (s - M[0], e - M[1]), l(min(q, b)), r) - S - rot(bent(V, E, v, e) - S, s), -(s + h * e))
        def wrist(q):
            """the hand is one stiff piece on either drawing: where its wrist goes, and how it turns there"""
            s, e = (float(f(min(max(q, WAKE), b))) for f in c); u = w(q) if q > WAKE else 0.0; P = T.there(T.here[None], (s - M[0], e - M[1]), l(min(max(q, WAKE), b)), r)[0]; X = E + rot(rot(P - S, -s) + S - E, -e); d = wrap(T.off - M[0] - M[1]); Z = T.hang - W; return W + u * (X - Z - W) + (Z - rot(Z, u * d)), u * d
        moved.past = lambda V: ss(.10 * self.R, .24 * self.R, (V - T.hang) @ _unit(np.array(m.twins["hang"]["dir"])))      # (every place of the cuff has its own way: only what lies beyond its rim is the hand's)
        G["twin"], G["wrist_at"], G["trace"] = moved, wrist, T

    def lining(self, k, a, move):
        """a cuff's inside comes with the hand when the sleeve is whole: before that it would shine through"""
        ax, fn = move; return {**ax, k: tuple(sorted({*ax[k], 0, a - .001, a}))}, lambda q, V: (fn(q, V), float(q[k] >= a - 1e-6))

    # -- hands in steps ---------------------------------------------------------------------------------------------------
    def chain(self, p):
        """the hands of a pose one after the other, from that of the drawing between to its own -> names; how each lies on the first (a complex number: turned and sized); where each comes on the way up; and for what lies between two that follow each other (fn, fn)"""
        G = self.go[p.key]
        if "chain" in G: return G["chain"]
        N = [p.via.hand, *p.through, p.hand]; L = [steps.local(self.hands[h]) for h in N]; Z = [1 + 0j]
        for a, b in zip(L, L[1:]): Z.append(Z[-1] * steps.onto(a, b))
        C = steps.spread(HANDS, self.start(p), len(N) - 1); F = [steps.between(L[i], L[i + 1], Z[i], Z[i + 1], 0.0 if i == 0 else .5) for i in range(len(N) - 1)]      # (the first stays as it is, or it would be another one on the way to each pose, and they meet with it)
        G["chain"] = N, L, Z, C, F; return G["chain"]

    def back(self, p, o):
        """straight from p to another pose o: at which values of that one's parameter p's hands change, from its own back to the first after the drawing between's"""
        n = len(self.chain(p)[0]) - 1; d = min(.08, .26 / max(n - 1, len(self.chain(o)[0]) - 2, 1)); return [round(steps.value(.5 - i * d), 4) for i in range(n - 1, 0, -1)]

    def on_wrist(self, p, others):
        """which hand of the chain is seen: -> (the poses p goes to straight, by hands in steps; those with the same thing), shown(i, params), axes(i) for it"""
        k = self.param(p); N, _, _, C, _ = self.chain(p); last = len(N) - 1; far = [o for o in others if not self.same(p, o)]; same = [self.param(o) for o in others if self.same(p, o)]; B = {self.param(o): self.back(p, o) for o in far}; a = self.end(p); e = .001; soon = .03      # (a model's keys have three decimals)
       
        def shown(i, q):
            if any(q[x] > .2 for x in same): return i == last
            for x, c in B.items():
                if q[x] > soon: return last - sum(v <= q[x] + 1e-9 for v in c) <= i <= last - sum(v < q[x] - 1e-9 for v in c)
            return sum(v < q[k] - 1e-9 for v in C) <= i <= sum(v <= q[k] + 1e-9 for v in C) and (i > 0 or q[k] >= a - 1e-6)
        def axes(i):
            near = [v for v in (C[i - 1] if i else a, C[i] if i < last else 1) if v < 1]; o = {k: tuple(sorted({0, 1, *(round(v + d, 6) for v in near for d in (-e, 0, e))})), **{x: (0, .2, .201, 1) for x in same}}
            for x, c in B.items(): o[x] = tuple(sorted({0, 1, soon, soon + e, *(round(v + d, 6) for j, v in enumerate(c) if last - j - 1 in (i, i - 1) for d in (-e, 0, e))}))
            return o
        return far, shown, axes

    def drift(self, p, near, way, back, far, beta):
        """what all hands of a chain do together in the wrist, from lying as the drawing between's does to lying as the pose's own is drawn -> fn(params) -> degrees, size. beta: how the own one is turned against its forearm"""
        k = self.param(p); N, _, Z, *_ = self.chain(p); own, size = steps.turned(Z[-1]) - beta, abs(Z[-1]); g = lambda q: float(ss(.5, 1, q[k])); M = {}
        for o in far: Zo = self.chain(o)[2][-1]; M[self.param(o)] = (-(own + steps.turned(Zo)) / 2, (size * abs(Zo)) ** -.5)
        def fn(q):
            a, z = -g(q) * own, size ** -g(q)
            for o in far: x = self.param(o); n = near(q, o); on = n / max(way(q), 1e-9); t, s = M[x]; a += on * ((1 - n) * -own + n * t - a); z = z ** (1 - on) * (size ** -(1 - n) * s ** n) ** on
            return a, z
        return fn, own, size

    def giving(self, p, i, far, put_u):
        """how a hand of the chain gives towards the one before it and the one after it -> (axes, fn(params, points)). put_u: (its wrist, which way it points, 1 or -1: turned over)"""
        k = self.param(p); N, L, Z, C, F = self.chain(p); last = len(N) - 1; W, u, flip = put_u; v = np.array([-u[1], u[0]]) * flip; before = F[i - 1][1] if i else None; after = F[i][0] if i < last else None; lo, hi = C[i - 1] if i else self.end(p), C[i] if i < last else 1.0 if not self.hands[p.hand].holds else C[-1] + .1;      # (round a thing it has closed soon)
        memo = {}
        def f(g, V):
            if g is None: return 0 * V
            q = id(g), V.shape, V.tobytes()
            if q not in memo: d = g((V - W) @ v + 1j * ((V - W) @ u)); memo[q] = np.outer(d.real, v) + np.outer(d.imag, u)
            return memo[q]
        ax = {k: tuple(sorted({0, 1, round(lo, 4), round((lo + hi) / 2, 4), round(hi, 4)}))}; B = {}
        for o in far:
            c = [0.0, *self.back(p, o), .5]; j = last - i                                 # (on that way it is there from c[j] to c[j + 1], and the one before it comes after it)
            if i: no, lo_, zo = self.chain(o)[:3]; B[self.param(o)] = c[j], c[j + 1], steps.between(L[1], lo_[1], Z[1], zo[1])[0] if i == 1 else before; ax[self.param(o)] = tuple(sorted({0, 1, round(c[j], 4), round(c[j + 1], 4)}))
        def fn(q, V):
            for x, (a, b, g) in B.items():
                if q[x] > 1e-6: t = float(np.clip((q[x] - a) / (b - a), 0, 1)); return V + (1 - t) * f(after, V) + t * f(g, V)
            t = float(np.clip((q[k] - lo) / (hi - lo), 0, 1)); return V + (1 - t) * f(before, V) + t * f(after, V)
        return ax, fn

    def _lay(self, h, q):
        if q in ("palm", "fingers") and h.get("give") and q in h["L"]: pic, put = h["L"][q]; self.mesh(h["ids"][q], pic.a, pic.box, h["own"].get(q, h["parent"]), h["tex"][q], put, h["give"], 56)
        else: super()._lay(h, q)

    def wrists(self, p, h, back, by, near, both_, others, twin):
        if not self.chained(p): return super().wrists(p, h, back, by, near, both_, others, twin)
        k = self.param(p); far = [o for o in others if o not in twin]; way = lambda q: float(np.clip((1 - q[k]) / .5, 0, 1)); fn, own, size = self.drift(p, near, way, back, far, self.leant(p)); K, O_ = self.grid(p); T = [self.param(o) for o in twin]; still = lambda q: float(np.prod([1 - min(1, 4 * q[x]) for x in T])); return [("chain", {k: K, **{self.param(o): O_ for o in far}, **{x: (0, .25, 1) for x in T}}, lambda q: (lambda a, z, w: dict(angle=w * (own + a), scale=(size * z) ** w))(*fn(q), still(q)))]      # (with the same thing in the other pose's hand the two meet by that thing)

    def leant(self, p):
        """how far a pose's own hand is turned against its forearm, for what it holds to stand as it should"""
        h = self.hands[p.hand]
        if not h.holds: return 0.0
        flip = -1.0 if h.side != p.side else 1.0; base = wrap(ang(p.W - p.E) - ang(h.dir * [flip, 1])); return -self.things[h.holds].upright * float(np.clip(self.lean(wrap(ang(rot(h.axis * [flip, 1], base)) + 90)), -50, 50))

    def over(self, p, H, others): return None if self.chained(p) else super().over(p, H, others)

    def follow(self, p, wrist, others, low, near, way, back, ox, ramp):
        """the hands on their way to the pose's own, each on a node of its own on the wrist of the one sleeve"""
        from dataclasses import replace
        m = p.via; C_ = p.side.upper(); n = f"{C_}_{p.name}"; k = self.param(p); W = m.W; N, _, Z, C, _ = self.chain(p); far, shown, axes = self.on_wrist(p, others); fn, *_ = self.drift(p, near, way, back, far, self.leant(p)); K, O_ = self.grid(p); up = self.things[self.hands[p.hand].holds].upright if self.hands[p.hand].holds else 0.0; a, b = self.first(p), self.start(p); first = self.go[p.key]["wrist"]; out = []
        comes = lambda q: 0.0 if self.twin(p) else float(np.clip((.5 - q[k]) / (.5 - a), 0, 1)); level = lambda q: -up * float(np.clip(back(q, 0) + back(q, 1), -self.level, self.level)) * float(ss(.5, b, q[k])) if up else 0.0
        for i, h in enumerate(N[:-1]):
            z = Z[i]; ax = {k: tuple(sorted({0, a, HANDS, *K}))} if i == 0 else {k: K, **{self.param(o): O_ for o in far}}
            j = self._turn(f"Wrist{n}_{h}_on", wrist, W, axes(i), lambda q, i=i: dict(angle=0.0, opacity=float(shown(i, q))))
            j = self._turn(f"Wrist{n}_{h}_lies", j, W, ax, lambda q, i=i, z=z: (lambda a, s: dict(angle=steps.turned(z) + a + level(q) + (first[1] * comes(q) if i == 0 else 0), scale=abs(z) * s * (first[3] ** comes(q) if i == 0 else 1)))(*fn({**{self.param(o): 0.0 for o in far}, **q})))
            for o, x, d, l, t, s, g in low: j = self._turn(f"Wrist{n}_{h}_to_{o.name}", j, W, {x: ox}, lambda q, x=x, t=t, s=s: dict(angle=t * ramp(q[x]), scale=s ** ramp(q[x])))
            hand = self.hands[h]; H = arms.Rig._hand(self, replace(m, hand=h, hands=[h]), hand, j, {}, False); H["give"] = self.giving(p, i, far, (W, _unit(m.W - m.E), -1.0 if hand.side != p.side else 1.0)); out.append(H)
        return out, shown, axes

    # -- one sleeve ----------------------------------------------------------------------------------------------------
    def fit(self, p):
        """what the sleeve of the drawing between has to become in a pose -> how long its halves are seen, how each gives (shifts on its own chain)"""
        return self.go[p.key]["fit"]

    def calmed(self, m, a, l, give):
        """a sleeve that is bent so has dents and little spikes where the drawing had a fold: what is drawn as its outline becomes a smooth line. give: how it gives already -> the same, with that"""
        S, E, W = m.S, m.E, m.W; r = self.r1(m); E1 = S + l[0] * (E - S); turn = a[0], a[0] + a[1]; pics = m.upper, m.fore; q = pics[1].box[2]; u_, f_ = (np.array([*p.box[:2], p.box[0] + p.a.shape[1] * p.box[2], p.box[1] + p.a.shape[0] * p.box[2]]) for p in pics); lo = np.minimum(u_[:2], f_[:2]) - 9 * q; w, h = np.ceil((np.maximum(u_[2:], f_[2:]) - lo) / q + 9).astype(int)
        def sheet(p): c = np.zeros((h, w, 4), np.uint8); a = p.a if p.box[2] == q else cv2.resize(p.a, None, fx=p.box[2] / q, fy=p.box[2] / q, interpolation=cv2.INTER_AREA); x, y = np.round((np.array(p.box[:2]) - lo) / q).astype(int); c[y:y + a.shape[0], x:x + a.shape[1]] = a; return c
        U, F = map(sheet, pics); on = F[..., 3] > 128; both = np.where(on[..., None], F, U); line = lambda c: max(cv2.findContours((c[..., 3] > 128).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)[:, 0][::max(1, round(6 / q))]; inked = lambda c, C: nd.minimum_filter(np.where(c[..., 3] > 0, c[..., :3].max(-1), 255), 9)[C[:, 1], C[:, 0]] < 60; near_f = nd.binary_dilation(on, iterations=2)
        def calm(C, of, keep):
            """where the points C of an outline go when it is smooth, seen from the chain of the part each belongs to (of: 0 upper arm, 1 forearm)"""
            V = C * q + lo; P = np.zeros_like(V); R_ = np.zeros(len(V))
            for i, (A_, B_, part) in enumerate(((S, E, "upper"), (E, W, "fore"))):
                k = of == i
                if not k.any(): continue
                X = m.lay(V[k]) if m.lay and i == 0 else V[k]; V[k] = X; P[k] = S + rot(bent(pull(X, A_, B_, l[i], wide=(m.wide, .66)[i]) + (E1 - E if i else 0), E1, share(X, S, E, W, r, part), a[1]) - S, a[0]) + rot(give[i](X), turn[i])
            step = max(np.hypot(*np.diff(P, axis=0).T).mean(), 1e-6); g = lambda X: nd.gaussian_filter1d(X, CALM * self.R / step, axis=0, mode="wrap"); G = g(P); t = (V - E) @ (W - E) / ((W - E) @ (W - E)); k = np.clip(2 * nd.gaussian_filter1d(keep.astype(float), 3, mode="wrap") - 1, 0, 1) * np.where(of == 1, 1 - ss(.50, .68, t), 1); return V, (G + g(P - G) - P) * k[:, None]      # (smoothed twice, or what is round would shrink)
        C = line(both); of = near_f[C[:, 1], C[:, 0]].astype(int); n = _unit(_unit(W - E) + _unit(S - E)); change = np.flatnonzero(of != np.roll(of, 1)); fold = [c for c in change if (C[c] * q + lo - E) @ n > 0]; arc = np.arange(len(C)); keep = inked(both, C) & ~np.any([np.minimum((arc - c) % len(C), (c - arc) % len(C)) * 6 < .28 * self.R for c in fold] or [np.zeros(len(C), bool)], 0); V, D = calm(C, of, keep)      # (where the upper arm goes in behind the forearm there is a corner, and it stays)
        K = line(F); out = nd.distance_transform_edt(~cv2.polylines(np.zeros((h, w), np.uint8), [C.astype(np.int32).copy()], True, 1).astype(bool))[K[:, 1], K[:, 0]] * q > 14; V2, D2 = calm(K, np.ones(len(K), int), inked(F, K) & out)
        def more(i):
            X_, D_ = (V, D) if i == 0 else (np.r_[V, V2[out]], np.r_[D, D2[out]]); D_ = rot(D_, -turn[i]); f = give[i]
            def fn(X): d = np.hypot(*(X[:, None] - X_[None]).transpose(2, 0, 1)); near = d.min(1); K = np.exp(-(d ** 2 - near[:, None] ** 2) / (2 * 22.0 ** 2)); return f(X) + (K @ D_) / K.sum(1)[:, None] * (1 - ss(.05 * self.R, .30 * self.R, near))[:, None]
            return fn
        return more(0), more(1)

    def turn_of(self, p): return self.go[p.key]["d"][1] - self.go[p.key]["mid"][1]          # how far the elbow of the drawing between turns until it is in this pose

    def hands_on(self, p):
        """the hands that follow each other on one wrist before the pose's own comes: (name, from, to) on the switch"""
        return [(p.via.hand, self.end(p), self.start(p))]

    def _pose(self, p, A, shoulder, elbow, later, others, long):
        """the sleeve of the drawing between from where it comes to the pose itself, and on the way from pose to pose: one set of meshes, in that drawing's own places. What the pose adds is how it is turned, how long it is seen, which outline it has (`fit`), and its hand.
        Every cause has a node of its own: the way up, the way to each pose she goes to straight, the way to a thing for both hands, the lead. In the middle between two poses all of them say the same for the one as for the other, so there the two sleeves are one picture"""
        if not self.one(p): return super()._pose(p, A, shoulder, elbow, later, others, long)
        C = p.side.upper(); n = f"{C}_{p.name}"; k = self.param(p); m = p.via; G = self.go[p.key]; S, E, W = m.S, m.E, m.W; r = self.r1(m); a, b = self.end(p), self.start(p); M = G["mid"]; c = G["curve"]; bone = (S, E), (E, W); a1 = self.first(p); wide = m.wide, .66; seen = lambda V, i, l: pull(V, *bone[i], l, wide=wide[i]); before = [o for o in self.of(p.side)[:self.of(p.side).index(p)]]
        at = lambda q, i: float(c[i](np.clip(q[k], a1, 1))) - M[i]; back = lambda q, i: float(c[i](max(q[k], .5)) - c[i](1)); s = lambda q: float(np.clip((q[k] - .5) / .5, 0, 1)); K, O_ = self.grid(p); K1 = self.low_keys(p, K, False); K2 = self.low_keys(p, K); K3 = self.low_keys(p, K, None); ax = {k: tuple(sorted({0, a1 - .001, a1, (a1 + a) / 2, a, (a + .5) / 2, *K2}))}; there = lambda v: float(v >= a) if a1 == a else float(np.clip((v - a1) / (a - a1), 0, 1)); lens, give = self.fit(p)
        way = lambda q: float(np.clip((1 - q[k]) / .5, 0, 1)); near = lambda q, o: min(way(q), min(1.0, 2 * q[self.param(o)])); on = lambda q, o: near(q, o) / max(way(q), 1e-9); both_ = lambda o: {k: K, self.param(o): O_}; mean = lambda u, v, w: u ** (1 - w / 2) * v ** (w / 2)
        by = {o.name: [lambda q, o=o, i=i: near(q, o) * self.mid(p, o)[i] - on(q, o) * back(q, i) for i in (0, 1)] for o in others}
        # the causes of what the cloth does: (name, axes, how much longer upper arm (0) and forearm (1) are seen, as a share of what is drawn, how points of them give)
        size = lambda q, i: lens[i] ** s(q) * self.short(p, {k: max(q[k], a1)}, i); soft = lambda q: ss(0, 1, s(q)); end = lambda o: self.turn_of(o)
        def given(f, e1, e, i, V):
            """what gives turns with the cloth it is on: by its share of the elbow's turn, on either part. (Else the outlines of the two would part where they meet, half way up.) f: its shifts where the elbow has turned by e1; e: as it is"""
            w = share(V, S, E, W, r, ("upper", "fore")[i]); a_, X = np.radians((w - i) * (e - e1)), f(V); return np.stack([X[:, 0] * np.cos(a_) - X[:, 1] * np.sin(a_), X[:, 0] * np.sin(a_) + X[:, 1] * np.cos(a_)], 1)
        gave = lambda q, i, V: soft(q) * given(give[i], end(p), at(q, 1), i, V) if soft(q) else 0 * V; up = lambda q, i, V: seen(V, i, size(q, i)) + gave(q, i, V); does = [("up", {k: K1}, lambda q, i: size(q, i) - 1, gave)]
        for o in others: l2, g2 = self.fit(o); does.append((f"by_{o.name}", both_(o), lambda q, i, o=o, l2=l2: on(q, o) * (mean(lens[i], l2[i], near(q, o)) - size(q, i)), lambda q, i, V, o=o, g2=g2: on(q, o) * ((1 - near(q, o) / 2) * given(give[i], end(p), at(q, 1) + by[o.name][1](q), i, V) + near(q, o) / 2 * given(g2[i], end(o), at(q, 1) + by[o.name][1](q), i, V) - gave(q, i, V)) if on(q, o) else 0 * V))
        low = [(o, self.param(o), *self.meeting(p, o)) for o in later if o.both]; b1 = round(1 - b, 6); ramp = lambda x: float(np.clip((x - b1) / (.5 - b1), 0, 1)); ox = (0, b1, round((b1 + .5) / 2, 6), .5, 1)      # (straight to a thing for both hands: down to where they meet)
        for o, x, d, l, t, z, g in low: does.append((f"to_{o.name}", {x: ox}, lambda q, i, x=x, l=l: (l[i] - 1) * ramp(q[x]), lambda q, i, V, x=x, g=g: .5 * ramp(q[x]) ** 2 * g[i](V)))
        # the lead: as far as she is in the pose, and in the middle between two of them half of either's
        XY, led = self.leading(p, long); own = {k: (0, .5, 1), **XY}; leads = {"lead": (own, lambda q, i: s(q) * led(q)[i])}
        for o in others: x, led2 = self.param(o), self.leading(o, long)[1]; leads[f"lead_{o.name}"] = ({k: (0, .5, 1), x: (0, .5, 1), **XY}, lambda q, i, x=x, led2=led2: (led(q)[i] + led2(q)[i]) / 2 if q[x] == .5 and q[k] >= .5 or q[x] == 1 and q[k] == .5 else 0.0)
        longer = lambda q, i: s(q) * (led(q)[2 + i] - 1) * lens[i]
        # the chain
        j = self._root(f"Arm{n}", A, S); j = self._turn(f"Arm{n}_S", j, S, ax, lambda q: dict(angle=at(q, 0), opacity=there(q[k])))
        for o in before: j = self._turn(f"Arm{n}_{o.name}", j, S, {self.param(o): arms.ON}, lambda q, x=self.param(o): dict(angle=0.0, opacity=float(q[x] <= .5)))
        for o in later: j = self._turn(f"Arm{n}_{o.name}", j, S, {k: (0, .499, .5, 1), self.param(o): (0, WAKE - .001, WAKE, .499, .5, 1)}, lambda q, x=self.param(o): dict(angle=0.0, opacity=float(q[x] < (.5 if q[k] >= .5 else WAKE))))
        turns = [*[(f"by_{o.name}", both_(o), lambda q, i, o=o: by[o.name][i](q)) for o in others], *[(f"to_{o.name}", {x: ox}, lambda q, i, x=x, d=d: d[i] * ramp(q[x])) for o, x, d, *_ in low], *[(w, *v) for w, v in leads.items()]]
        for w, axes, fn in turns: j = self._turn(f"Arm{n}_{w}", j, S, axes, lambda q, fn=fn: fn(q, 0))
        u = self._turn(f"Arm{n}_A", j, S, *shoulder); N = self.joint(f"Fore{n}", u, E, [("E", ax, lambda q: at(q, 1)), *[(w, axes, lambda q, fn=fn: fn(q, 1)) for w, axes, fn in turns], ("B", *elbow)], [*[(f"off_{w}", axes, lambda q, fn=fn: E + fn(q, 0) * (E - S)) for w, axes, fn, _ in does], ("led", own, lambda q: E + longer(q, 0) * (E - S))])
        def warped(id, j, pic, i):
            """the way up is in the mesh itself, which is fine; what comes on top of it is laid over that, coarser, there where the way up has put the cloth"""
            q_ = pic.box; g = .2 * max(pic.a.shape) * q_[2]; rect = (q_[0] - g, q_[1] - g, q_[0] + pic.a.shape[1] * q_[2] + g, q_[1] + pic.a.shape[0] * q_[2] + g); A_, B_ = bone[i]; flat = abs((B_ - A_)[0]) > abs((B_ - A_)[1])
            self.m.warp(f"{id}_cloth_led", j, rect, *((1, 18) if flat else (18, 2)), own, lambda q, V: pull(V, A_, B_, 1 + longer(q, i), .12 * size(q, i), wide[i] * size(q, i))); j = f"{id}_cloth_led"
            for w, axes, l, g in does[1:]: self.m.warp(f"{id}_cloth_{w}", j, rect, 16, 16, axes, lambda q, V, l=l, g=g: (lambda U: V + seen(U, i, 1 + l(q, i)) - U + g(q, i, U))(unpull(V, A_, B_, size(q, i), wide=wide[i]) if k in q else V)); j = f"{id}_cloth_{w}"
            return j
        few = [{k: K_, **{self.param(o): (0, round(1 - b, 6), .5, 1) for o in others}, **({x: (0, b1, .5, 1) for _, x, *_ in low})} for K_ in (K, K1)]; bent_ = lambda q: at(q, 1) + sum(f[1](q) for f in by.values()) + sum(d[1] * ramp(q[x]) for _, x, d, *_ in low)
        def twin(i, h):
            """the same for a copy on another chain: it is as long, and what gives is the same shift on the picture. h: how much of the elbow's turn lies between the two chains"""
            def fn(q, V): l = sum(f(q, i) for _, _, f, _ in does); X = seen(V, i, 1 + l) - (l * (E - S) if i == 0 else 0); return X + rot(sum(f(q, i, V) for *_, f in does), h * bent_(q))
            return few[i], fn
        mv = [({k: (K, K1)[i]}, lambda q, V, i=i: up(q, i, V)) for i in (0, 1)]; u_, f_ = warped(f"Arm{n}", u, m.upper, 0), warped(f"Fore{n}", N[2], m.fore, 1); tex = f"Via{C}_{m.hand}"; braid = self.braided(p, does, bent_, seen, {k: K3, **{self.param(o): O_ for o in others}, **({x: (0, b1, .5, 1) for _, x, *_ in low})}, on, near, others) if m.braid and p.line is not None else None; cut = m.braid or m; tex = f"{tex}_plain" if m.braid else tex; made = lambda i: arms_braid.skin(self, f"Braid{n}_{'uf'[i]}", braid[0], *braid[1 + i], {0: ((f"Arm{n}_cloth_led", None), (N[1], .5), (N[2], 1)), 1: ((N[0], 0), (N[1], .5), (f"Fore{n}_cloth_led", 1))}[i], 2 * i, *braid[3:], f"Via{C}_{m.hand}_braid", [(f"Arm{n}_upper", f"Fore{n}")[i]])
        self.skin(f"Arm{n}_upper", cut.upper.a, cut.upper.box, (u_, N[1], N[2]), lambda V: share(V, S, E, W, r, "upper"), f"{tex}_upper", 0, (mv[0], twin(0, -.5), twin(0, -1)), put=m.lay, step=FINE)
        away = {k: K1, **{self.param(o): (0, *O_[2:-2:2], .5, 1) for o in others}}; most = lambda q: max([(on(q, o), near(q, o)) for o in others], default=(0.0, 0.0)); more = []
        def left(q): w, _ = most(q); return 1 - min(1.0, max((q[k] - .5) / .32, 0.0) + 1.6 * w)      # (what goes on the way up is not there from pose to pose either)
        def come(q): w, h = most(q); return (1 - w) * float(ss(.66, 1, q[k])) + w * max(0.0, 1 - 1.6 * h)      # (and in the middle between two poses there is neither's)
        def folds(i):
            """the folds of the drawing between that go, and the pose's own that come: on the upper arm where that one's drawing has them"""
            masks = [f"Arm{n}_upper", f"Fore{n}"][:1 + i]
            if g := m.braid.leaves[i]: id = self.skin(f"Leaves{n}_{'uf'[i]}", g.a, g.box, ((u_, N[1], N[2]), (N[0], N[1], f_))[i], lambda V: share(V, S, E, W, r, ("upper", "fore")[i]), f"{tex}_leaves_{'uf'[i]}", 2 * i, ((lambda own: (own, twin(0, -.5), twin(0, -1)) if i == 0 else (twin(1, 1), twin(1, .5), own))((away, lambda q, V: (up(q, i, V), left(q))))), put=m.lay if i == 0 else None, step=FINE); self.m.clip(id, masks[i:]); more.append(id)
            if g := p.shade[i]: id = f"Shade{n}_{'uf'[i]}"; self.mesh(id, g.a, g.box, f"Arm{n}_cloth_led", put=lambda V: S + rot(V - S, -(G["d"][0] - M[0])), move=(away, lambda q, V: (V, come(q)))); self.m.clip(id, masks); self.m.cmd("mesh.update", target=f"@mesh:{id}", legacyBlend="multiplicative"); more.append(id)
        if braid: folds(0); made(0)
        # the wrist, and one hand after the other on it
        j = N[2]
        for w, axes, l, _ in does: j = self._turn(f"Wrist{n}_off_{w}", j, W, axes, lambda q, l=l: dict(angle=0.0, at=W + l(q, 1) * (W - E)))
        j = self._turn(f"Wrist{n}_at", j, W, own, lambda q: dict(angle=0.0, at=W + longer(q, 1) * (W - E))); wrist = self._turn(f"Wrist{n}", j, W, {f"ParamHand{C}": (-10, 0, 10)}, lambda q: 16.0 * (1 if C == "R" else -1) * q[f"ParamHand{C}"] / 10); B, first = G["leave"], G["wrist"]; T = [self.param(o) for o in others]; Z = []
        if self.chained(p): Z, shown, axes = self.follow(p, wrist, others, low, near, way, back, ox, ramp)
        for name, t0, t1 in self.hands_on(p) if not self.chained(p) else ():
            comes = lambda q: float(np.clip((.5 - q[k]) / (.5 - a), 0, 1)); goes = lambda q: float(np.clip((q[k] - .5) / (b - .5), 0, 1)); j = self._turn(f"Wrist{n}_meets_{name}", wrist, W, {k: tuple(sorted({0, t0 - .001, t0, (a + .5) / 2, .499, .5, round((.5 + b) / 2, 6), t1, t1 + .001, 1})), **{x: (0, .2, .201, 1) for x in T}}, lambda q, t0=t0, t1=t1: dict(angle=first[1] * comes(q) + B["turn"][0] * goes(q), scale=first[3] ** comes(q) * B["size"][0] ** goes(q), opacity=float(t0 <= q[k] <= t1 and not (q[k] >= .5 and any(q[x] > .2 for x in T)))))
            for o, x, d, l, t, z, g in low: j = self._turn(f"Wrist{n}_{name}_to_{o.name}", j, W, {x: ox}, lambda q, x=x, t=t, z=z: dict(angle=t * ramp(q[x]), scale=z ** ramp(q[x])))
            Z.append(arms.Rig._hand(self, m, self.hands[name], j, {}, False))
        j = self._shows(p, f"Wrist{n}", wrist, others) if not self.chained(p) else self._turn(f"Wrist{n}_shows", wrist, W, axes(len(Z)), lambda q: dict(angle=0.0, opacity=float(shown(len(Z), q))))
        j = self._turn(f"Wrist{n}_own", j, p.W, {}, lambda q: dict(angle=wrap(ang(W - E) - ang(p.W - p.E)), at=W))      # (from here on the places are those of the pose's own files)
        H = self._ends(p, j, {k: K}, K, O_, {w: (axes, lambda q, fn=fn: fn(q, 0) + fn(q, 1)) for w, (axes, fn) in leads.items()}, shoulder, elbow, back, by, near, both_, others); fore, cuff = f"Fore{n}", f"Cuff{n}" if m.cuff else None
        if self.chained(p):
            far = [o for o in others if not self.same(p, o)]; h = H[p.hand]; put = h["L"]["palm"][1]; own_ = self.hands[p.hand]; h["give"] = self.giving(p, len(Z), far, (p.W, _unit((put(np.array([own_.W + own_.dir])) - put(np.array([own_.W])))[0]), -1.0 if own_.side != p.side else 1.0)); edge = next((z for z, x in zip(Z, p.through and self.chain(p)[0]) if self.hands[x].palm.j.get("view") == "edge"), None)
            if edge: h["ids"]["turn"] = edge["ids"]["palm"]
        def draw():
            """from the cuff's inside to the fingers, back to front"""
            if cuff: self.mesh(cuff, m.cuff.a, m.cuff.box, f_, f"Via{C}_{m.hand}_cuff", move=mv[1] if a1 == a else self.lining(k, a, mv[1]))
            for h in (*Z, *H.values()): self._lay(h, "palm"); self._lay(h, "turn")
            self.skin(fore, cut.fore.a, cut.fore.box, (N[0], N[1], f_), lambda V: share(V, S, E, W, r, "fore"), f"{tex}_fore", 2, (twin(1, 1), twin(1, .5), mv[1]), step=FINE); braid and (folds(1), made(1))
            for h in Z: self._lay(h, "fingers")
            for h in H.values(): self._held(h); self._lay(h, "fingers")
            self.between[p.key]["joints"] = {x: arms_free.hold(*self.rest[i], v) for x, i, v in (("S", f"Arm{n}_upper", S), ("E", fore, E), ("W", fore, W)) if i in self.rest}
        self.late.append((p.over, 1, draw)); self.__dict__.setdefault("between", {})[p.key] = dict(name=p.via_name, at=[a, b], S=S.tolist(), E=E.tolist(), W=W.tolist(), upper=f"Arm{n}_upper", fore=fore, cuff=cuff, **Z[0]["ids"], **({"fade": [a1, a]} if a1 < a else {}), **({"steps": dict(hands=[z["ids"]["palm"] for z in Z], at=self.chain(p)[3], by={o.name: self.back(p, o) for o in others if not self.same(p, o)})} if self.chained(p) else {})); self._tell(p, A, A.E, self.r0[p.side], long, H, n, free=True, soft=r, **{**self.told(p, n, others), "cuff": cuff, "one": True, **({"braid": dict(upper=f"Braid{n}_u", fore=f"Braid{n}_f", across=arms_braid.COLS + 1, step=braid[0].step, loop=m.braid.pic.j.get("loop", 1.0), half=m.braid.half, folds=more)} if braid else {})})

    def shown(self, p, l, give, e):
        """how much of the braid, from the cuff on, is seen on the forearm of a pose"""
        m = p.via; S, E, W = m.S, m.E, m.W; r = self.r1(m); o, at, g = steps._over(m); over = lambda V: nd.map_coordinates(o, [(V[:, 1] - at[1]) / g, (V[:, 0] - at[0]) / g], order=1, mode="nearest"); E1 = E + l[0] * (E - S) - (E - S); bone = (S, E), (E, W); wide = m.wide, .66
        cloth = lambda q, V, i: (bent(pull(V, *bone[i], l[i], wide=wide[i]) + i * (E1 - E), E1, share(V, S, E, W, r, ("upper", "fore")[i]), e) + rot(give[i](V), i * e), E1, e); B = self.go[p.key]["band"] = arms_braid.Band(m.braid, m, over, cloth); return arms_braid.seen(self, B, {}, p.line)

    def braided(self, p, does, turned, seen, axes, on, near, others):
        """the braid of the one sleeve (arms_braid.py): the band; its rows and shares for the upper arm and for the forearm; the axes it needs, and where it is"""
        m = p.via; S, E, W = m.S, m.E, m.W; r = self.r1(m); B = self.go[p.key]["band"]; k = self.param(p); mine, far = self.go[p.key]["braid"]
        def cloth(q, V, i): e = turned(q); l = [sum(f(q, j) for _, _, f, _ in does) for j in (0, 1)]; E1 = E + l[0] * (E - S); return bent(seen(V, i, 1 + l[i]) + i * (E1 - E), E1, share(V, S, E, W, r, ("upper", "fore")[i]), e) + rot(sum(f(q, i, V) for *_, f in does), i * e), E1, e
        B.cloth = cloth; axes = {x: B.keys(K) if x == k else tuple(sorted({0, *sorted(K)[2:-2:2], .5, 1})) if len(K) > 5 else tuple(v for v in K if v in (0, .5, 1)) for x, K in axes.items()}
        def where(q):
            up = float(ss(0, 1, (q[k] - .5) / .5)); w = max([0.0, *[on(q, o) for o in others]]); L, D = mine, far
            for o in others:
                if on(q, o) and "braid" in self.go[o.key]: h = near(q, o) / 2; L, D = L + h * (self.go[o.key]["braid"][0] - L), D + h * (self.go[o.key]["braid"][1] - D)
            return B.at(q, up + w * (1 - up), (L, D))
        w = [share(m.lay(B.V) if i == 0 and m.lay else B.V, S, E, W, r, x) for i, x in enumerate(("upper", "fore"))]; w = (1 - B.k) * w[0] + B.k * w[1]; up, low = B.rows_of(far); return B, (up, w), (low, w), axes, where

    # -- the drawing between ------------------------------------------------------------------------------------------
    def _shows(self, p, n, j, others):
        """the pose's drawing is there from SECOND on; between two poses with one thing in the hand it stays"""
        if not p.via: return j
        k, b = self.param(p), self.start(p); T = [self.param(o) for o in others]; return self._turn(f"{n}_shows", j, p.S, {k: (0, .499, .5, b - .001, b, 1), **{x: (0, .2, .201, 1) for x in T}}, lambda q: dict(angle=0.0, opacity=float(q[k] >= b or q[k] >= .5 and any(q[x] > .2 for x in T))))

    def leg(self, p, others, near, way):
        if not p.via: return []
        k, b, B = self.param(p), self.start(p), self.go[p.key]["leave"]; K, O_ = self.grid(p); T = {self.param(o): O_ for o in others}; left = lambda q: float(np.clip((1 - q[k]) / (1 - b), 0, 1)) * (1 - max([0.0, *[near(q, o) / max(way(q), 1e-9) for o in others]])); return [("via", {k: K, **T}, left, B["long"][1], self.go[p.key]["give"][1], .5, ())]

    def _between(self, p, before, after, A, shoulder, elbow, long):
        if self.one(p) or self.whole(p): return
        C = p.side.upper(); n = f"{C}_{p.name}_via"; k = self.param(p); m = p.via; G = self.go[p.key]; S, E, W = m.S, m.E, m.W; r = self.r1(m); a, b = self.end(p), (.5 if p.both else self.start(p)); M = G["mid"]; c = G["curve"]; a1 = self.first(p); there = lambda v: float(v >= a) if a1 == a else float(np.clip((v - a1) / (a - a1), 0, 1)); at = lambda q, j: float(c[j](np.clip(q[k], a1, b))) - M[j]; twins = [self.param(o) for o in (*before, *after) if self.straight(p, o) and not p.both and not o.both]; first = G["wrist"]
        first_ = self.even(p)
        if p.both: _, L, turn, z, M_ = self.meeting(p, p); out = lambda q: float(np.clip((q[k] - a) / (b - a), 0, 1)); much = .5; come = lambda q: 1 - out(q); ks = (0, a - .001, a, a + (b - a) / 3, a + 2 * (b - a) / 3, b, b + .001, 1)
        else: B = G["leave"]; L, turn, z, M_ = B["long"][0], B["turn"][0], B["size"][0], G["give"][0]; out = lambda q: float(np.clip((q[k] - .5) / (b - .5), 0, 1)); much = .5; come = lambda q: float(np.clip((.5 - q[k]) / (.5 - a), 0, 1)); ks = (0, a - .001, a, (a + .5) / 2, .5, (b + .5) / 2, b, b + .001, 1)
        ks = tuple(sorted({*ks, a1, (a1 + a) / 2} - ({a - .001} if a1 < a else set()))); ax = {k: ks}; j = self._root(f"Arm{n}", A, S); j = self._turn(f"Arm{n}_S", j, S, ax, lambda q: dict(angle=at(q, 0), opacity=there(q[k]) * float(q[k] <= b)))
        for x in twins: j = self._turn(f"Arm{n}_not_{x[5:]}", j, S, {k: (0, .499, .5, 1), x: (0, .2, .201, 1)}, lambda q, x=x: dict(angle=0.0, opacity=float(not (q[k] >= .5 and q[x] > .2))))
        for o in before: j = self._turn(f"Arm{n}_{o.name}", j, S, {self.param(o): arms.ON}, lambda q, x=self.param(o): dict(angle=0.0, opacity=float(q[x] <= .5)))
        for o in after: j = self._turn(f"Arm{n}_{o.name}", j, S, {k: (0, .499, .5, 1), self.param(o): (0, WAKE - .001, WAKE, .499, .5, 1)}, lambda q, x=self.param(o): dict(angle=0.0, opacity=float(q[x] < (.5 if q[k] >= .5 else WAKE))))
        low = [(o, self.param(o), *self.meeting(p, o)) for o in after if o.both and not p.both]; b1 = 1 - self.start(p); ramp = lambda x: float(np.clip((x - b1) / (.5 - b1), 0, 1)) if b1 < .5 else 0.0; ox = (0, b1, (b1 + .5) / 2, .5, 1)      # (straight to a thing for both hands: down to where they meet)
        for o, x, d, *_ in low: j = self._turn(f"Arm{n}_to_{o.name}", j, S, {x: ox}, lambda q, x=x, d=d: d[0] * ramp(q[x]))
        u = self._turn(f"Arm{n}_A", j, S, *shoulder); ln = lambda q, i: (first_ if i == 0 else 1.0) ** (1 - out(q)) * L[i] ** out(q) + sum((l[i] - 1) * ramp(q[x]) for _, x, _, l, *_ in low)
        N = self.joint(f"Fore{n}", u, E, [("E", ax, lambda q: at(q, 1)), *[(f"to_{o.name}", {x: ox}, lambda q, x=x, d=d: d[1] * ramp(q[x])) for o, x, d, *_ in low], ("B", *elbow)], [("long", {**ax, **{x: ox for _, x, *_ in low}}, lambda q: S + ln(q, 0) * (E - S))]); few = {k: tuple(sorted({0, a, .5, (b + .5) / 2, b, 1})) if not p.both else (0, a, (a + b) / 2, b, 1), **{x: ox for _, x, *_ in low}}
        moved = lambda V, q, i: much * out(q) ** 2 * M_[i](V) + sum(.5 * ramp(q[x]) ** 2 * g[i](V) for _, x, _, _, _, _, g in low)
        mu = (few, lambda q, V: pull(V, S, E, ln(q, 0)) + moved(V, q, 0)); mf = (few, lambda q, V: pull(V, E, W, ln(q, 1)) + moved(V, q, 1))
        tex = f"{C}_{m.hand}"; self.skin(f"Arm{n}_upper", m.upper.a, m.upper.box, (u, N[1], N[2]), lambda V: share(V, S, E, W, r, "upper"), f"Via{tex}_upper", 0, (mu, None, None), put=m.lay)
        j = self._turn(f"Wrist{n}_at", N[2], W, {**ax, **{x: ox for _, x, *_ in low}}, lambda q: dict(angle=0.0, at=E + ln(q, 1) * (W - E))); j = self._turn(f"Wrist{n}", j, W, {f"ParamHand{C}": (-10, 0, 10)}, lambda q: 16.0 * (1 if C == "R" else -1) * q[f"ParamHand{C}"] / 10); wrist, walks = j, self.hands_in_steps(p); j = wrist if walks else self._turn(f"Wrist{n}_meets", j, W, ax, lambda q: dict(angle=first[1] * come(q) + turn * out(q), scale=first[3] ** come(q) * z ** out(q)))
        for o, x, d, l, t, z_, g in low: j = self._turn(f"Wrist{n}_to_{o.name}", j, W, {x: ox}, lambda q, x=x, t=t, z_=z_: dict(angle=t * ramp(q[x]), scale=z_ ** ramp(q[x])))
        if a1 < a and not walks: j = self._turn(f"Wrist{n}_on", j, W, {k: (0, a - .001, a, 1)}, lambda q: dict(angle=0.0, opacity=float(q[k] >= a - 1e-6)))
        Hs = self.steps_to(p, n, wrist, ax, come, out) if walks else [arms.Rig._hand(self, m, self.hands[m.hand], j, {}, False)]; H = Hs[0]; fore, cuff = f"Fore{n}", f"Cuff{n}" if m.cuff else None
        def draw():
            if m.cuff: self.mesh(cuff, m.cuff.a, m.cuff.box, N[2], f"Via{tex}_cuff", move=mf if a1 == a else self.lining(k, a, mf))
            for h in Hs: self._lay(h, "palm")
            self.skin(fore, m.fore.a, m.fore.box, N, lambda V: share(V, S, E, W, r, "fore"), f"Via{tex}_fore", 2, (None, None, mf))
            for h in Hs: self._lay(h, "fingers")
            self.between[p.key]["joints"] = {x: arms_free.hold(*self.rest[i], v) for x, i, v in (("S", f"Arm{n}_upper", S), ("E", fore, E), ("W", fore, W)) if i in self.rest}
        self.late.append((p.over, 0, draw)); self.__dict__.setdefault("between", {})[p.key] = dict(name=p.via_name, at=[a, b], S=S.tolist(), E=E.tolist(), W=W.tolist(), upper=f"Arm{n}_upper", fore=fore, cuff=cuff, **{q: v for q, v in H["ids"].items()}, **({"fade": [a1, a]} if a1 < a else {}), **({"steps": dict(hands=[h["ids"]["palm"] for h in Hs], at=self.chain_both(p)[3], by={})} if len(Hs) > 1 else {}))

