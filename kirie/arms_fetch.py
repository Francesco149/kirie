"""She fetches what she holds from behind her (docs/CAST.md "What she holds"): `comes = "behind"`.

Nothing is seen to appear. The hanging arm swings a little out, its hand goes behind her hip; there, unseen, the drawing between takes over the sleeve and the hand that holds the thing takes over the hand. The elbow goes out, the forearm points at us and is seen shorter, and the hand comes out beside her waist with the thing, whole, leaning; from there it goes up the inner way before her like any other.
Behind her or before her is a matter of draw order, which changes in one frame. As it does, a part of the thing still lies behind her waist. So hand and thing are clipped at that moment by a shape that ends where she begins (`curtain`): the picture is the same on either side of the change. Then its edge runs on across her, faster than the hand, and lets go of what it hid within a few frames.
Straight to a pose that holds something else, or nothing, there is no time to go behind her: there it is as with "grow" (arms_comes.py), on hands in steps."""
import numpy as np
from PIL import Image
from . import arms_steps as steps
from .arms import WAKE, Bad, ang, wrap
from .arms_both import Both
from .pose import ss

#      where on the switch, which way her right upper arm points (90 down, 180 out to the side), which way the forearm does, how long that is seen, degrees the thing leans
WAY = ((.055, 121, 101, .95, 80), (.095, None, None, .80, 79), (.14, 110, 50, .80, 78), (.19, 111, 50, .80, 78), (.31, 152, 74, .56, 64), (.5, None, None, 1.0, 34), (.62, None, None, 1.0, 21), (.78, None, None, 1.0, 7), (.92, None, None, 1.0, 0), (1, None, None, 1.0, 0))
GOES, FADE, OUT, FREE = .055, (.095, .185), .31, .38                                       # where the arm goes behind her; where the drawing between comes in over it, the hand last, unseen; where the arm comes before her; where the curtain has let go of all of it
CROSS = .05                                                                             # so far on another pose has to be for the thing to go the short way
FRONT = ("Legs", "Skirt", "Body")                                                       # what hides it


class Fetch(Both):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        for p in self.poses:
            if self.fetched(p) and not (self.chained(p) and self.twin(p)): raise Bad(f"[things.{self.hands[p.hand].holds}] comes = \"behind\": [arms.{p.name}] has to be a pose of one arm that has the sleeve of the drawing between (`via`, its twins.json) and hands in steps (`through`, with marks)")
        self.sunk = {}; self.m.sunk = self._order

    def fetched(self, p): return (h := self.hands[p.hand].holds) is not None and self.things[h].comes == "behind"
    def grows(self, h): return super().grows(h) or self.things[h.holds].comes == "behind"
    def elsewhere(self, p): return [self.param(o) for o in self.of(p.side) if o is not p and not self.same(p, o)]
    def cross(self, p, q): return min(1.0, max([0.0, *[q[x] for x in self.elsewhere(p) if x in q]]) / CROSS)
    def crossing(self, p): return {x: (0, CROSS, 1) for x in self.elsewhere(p)}

    # -- the way ---------------------------------------------------------------------------------------------------------
    def end(self, p): return FADE[1] if self.fetched(p) else super().end(p)
    def first(self, p): return FADE[0] if self.fetched(p) else super().first(p)
    def swing(self, p): return super().swing(p) if not self.fetched(p) else (0, WAKE - .001, WAKE, .03, .042, GOES, .075, .11, .125, .14, *FADE, FADE[1] + .001, 1)
    def low_keys(self, p, K, turns=True): return K if not self.fetched(p) else tuple(sorted({*K, .19, OUT, *(() if turns is False else (.14, .25, .40) if turns is None else (*FADE, .11, .125, .14, .23, .27, .355, .40, .45))}))      # (what only gets shorter is straight between these few; None: the braid, which can do with some)
    def short(self, p, q, i): return 1.0 if i == 0 or not self.fetched(p) else float(np.interp(q[self.param(p)], (WAKE, *(w[0] for w in WAY)), (1.0, *(w[3] for w in WAY))))
    def path(self, p, M, P, A):
        if not self.fetched(p): return super().path(p, M, P, A)
        out = lambda a: a if p.side == "r" else 180 - a; a1, a2 = ang(A.E - A.S), ang(A.Wr - A.E); return [(WAKE, 0), *((v, (s := wrap(out(u) - a1), wrap(out(f) - a2) - s)) for v, u, f, *_ in WAY if u is not None), (.5, M), (1, P)]

    # -- its hand ----------------------------------------------------------------------------------------------------------
    def on_wrist(self, p, others):
        far, shown, axes = super().on_wrist(p, others)
        if not self.fetched(p): return far, shown, axes
        k = self.param(p); last = len(self.chain(p)[0]) - 1; a = self.end(p); X = self.crossing(p)
        return far, lambda i, q: shown(i, q) if any(q[x] >= CROSS for x in X) else i == last and q[k] >= a - 1e-6, lambda i: {**(ax := axes(i)), k: tuple(sorted({*ax[k], a - .001, a})), **X}

    def wrists(self, p, h, back, by, near, both_, others, twin):
        L = super().wrists(p, h, back, by, near, both_, others, twin)
        if not self.fetched(p): return L
        k = self.param(p); c = self.go[p.key]["curve"]; Z = self.chain(p)[2]; own, size = steps.turned(Z[-1]) - self.leant(p), abs(Z[-1]); g = lambda v: float(ss(.5, 1, v)); T = [self.param(o) for o in twin]; side = 1 if p.side == "r" else -1; lean = lambda v: side * float(np.interp(v, [w[0] for w in WAY], [w[4] for w in WAY])); up = self.things[self.hands[p.hand].holds].upright
        def fetch(q):
            """from where everything else puts it to where it should lean: the wrist does what is missing"""
            v = max(q[k], FADE[0]); w = max(v, .5); far = lambda x: sum(float(f(x)) - float(f(1)) for f in c); on = (1 - self.cross(p, q)) * float(np.prod([1 - min(1, 4 * q[x]) for x in T])); return dict(angle=on * (lean(v) - (far(v) - up * float(np.clip(far(w), -self.level, self.level)) + own * (1 - g(w)))), scale=size ** (-(1 - g(w)) * on))
        return [*L, ("fetch", {k: tuple(sorted({*self.low_keys(p, self.grid(p)[0]), .62})), **self.crossing(p), **{x: (0, .25, 1) for x in T}}, fetch)]

    def giving(self, p, i, far, put_u):
        ax, fn = super().giving(p, i, far, put_u)
        if not self.fetched(p) or i < len(self.chain(p)[0]) - 1: return ax, fn
        X = {self.param(o): (0, CROSS, 1) for o in self.of(p.side) if o is not p and not o.both and not self.same(p, o)}; return {**ax, **X}, lambda q, V: V + min(1.0, max([0.0, *[q[x] for x in X]]) / CROSS) * (fn(q, V) - V)      # (it comes whole: there is no hand before it that it has to be like)

    def grown(self, p, h):
        ax, fn = super().grown(p, h)
        if self.things[h.holds].comes != "behind": return ax, fn
        whole = np.array([1.0, 1.0, 0.0, 1.0]); return {**ax, **self.crossing(p)}, lambda q: whole + self.cross(p, q) * (fn(q) - whole)

    # -- behind her and before her -------------------------------------------------------------------------------------------
    def _order(self, id):
        """for the mesh id: (parameter, keys, fn(value) -> its draw order or None: its own)"""
        if id[-2:] in ("_M", "_O", "_H"): return None                                      # (never seen)
        return next((v for k, v in self.sunk.items() if k and id.startswith(k)), None) or self.sunk.get(None)

    def under(self):
        """right behind her: the draw order of what lies before the first of FRONT (of two with one order the later mesh is seen)"""
        return min([self.m.meshes[x]["order"] for x in FRONT if x in self.m.meshes] or [self.m.order]) - 1

    def uppers(self, s):
        low = self.under()
        for p in self.of(s):
            if self.fetched(p): self.sunk[f"Go{p.side.upper()}_{p.name}_"] = self.param(p), (0, GOES, GOES + .001, 1), lambda v, low=low: low if v > GOES else None
        super().uppers(s)

    def _pose(self, p, A, shoulder, elbow, later, others, long):
        if not self.fetched(p): return super()._pose(p, A, shoulder, elbow, later, others, long)
        low = self.under(); rule = self.param(p), (0, OUT, OUT + .001, 1), lambda v: low if v <= OUT else None; n = len(self.late); self.sunk[None] = rule; super()._pose(p, A, shoulder, elbow, later, others, long); del self.sunk[None]
        def under(fn):
            def draw():
                self.sunk[None] = rule; fn(); del self.sunk[None]; H = self.info[p.key]["hands"][p.hand]; id = self.curtain(p)
                for x in {H[q] for q in ("palm", "thing", "straw", "front", "swing", "shade", "fingers") if q in H and H[q] in self.m.meshes}: self.m.clip(x, [id])
            return draw
        self.late[n:] = [(o, i, under(fn)) for o, i, fn in self.late[n:]]; self.info[p.key]["behind"] = dict(goes=GOES, fade=list(FADE), out=OUT, free=FREE, curtain=f"Curtain{p.side.upper()}_{p.name}")

    def outline(self, side, y):
        """how far she reaches to that side at the heights y, from what the model has of her: at rest"""
        z = -1 if side == "r" else 1; o = np.full(len(y), np.nan)
        for c in [c["args"] for c in self.m.cmds if c["name"] == "mesh.create" and c["args"]["exportId"] in FRONT]:
            d = self.m.def_.get(c["deformer"].split(":")[1]) if "deformer" in c else None; V = np.array(c["positions"], float); V = V * d["size"] + d["at"] if d else V + self.m.at; Q = np.array(c["uv"], float); M = np.linalg.lstsq(np.c_[Q, np.ones(len(Q))], V, rcond=None)[0]; a = np.asarray(Image.open(self.m.out / "tex" / f"{c['layer'].split(chr(34))[1]}.png"))[..., 3] > 128
            for i, v in enumerate(y):
                r = int(round((v - M[2, 1]) / M[1, 1]))
                if 0 <= r < len(a) and a[r].any(): x = np.flatnonzero(a[r]); x = float((x[0] if z < 0 else x[-1]) * M[0, 0] + M[2, 0]); o[i] = x if np.isnan(o[i]) else (min if z < 0 else max)(o[i], x)
        on = ~np.isnan(o); return np.interp(y, y[on], o[on])

    def curtain(self, p):
        """what hand and thing are seen through: all of the picture; but as they come before her only what lies beside her, and from there on quickly more. It turns and leans with her body"""
        id = f"Curtain{p.side.upper()}_{p.name}"; k = self.param(p); z = -1 if p.side == "r" else 1; d = self.m.def_["BodyTurn"]; x0, y0 = d["at"]; x1, y1 = d["at"] + d["size"]; far, near = (x0, x1) if z < 0 else (x1, x0); y = np.linspace(y0, y1, 61); edge = self.outline(p.side, y) - z * .02 * self.R
        if all(n != "Curtain" for n, *_ in self.m.tex): self.m.texture("Curtain", np.full((16, 16, 4), 255, np.uint8))
        V = np.r_[np.c_[np.full(61, far), y], np.c_[np.full(61, near), y]]; T = np.array([t for i in range(60) for t in ([i, i + 61, i + 1], [i + 1, i + 61, i + 62])])
        def fn(q): e = V.copy(); w = (max(q[k] - OUT, 0) / (FREE - OUT)) ** 1.6; e[61:, 0] = np.clip(edge - z * 1.9 * self.R * w, x0, x1) if OUT < q[k] <= FREE else near; return e, 0.0
        self.m.mesh(id, "BodyTurn", "Curtain", V, np.tile([[8.0, 8.0]], (122, 1)) + np.c_[np.r_[np.zeros(61), np.full(61, 2.0)], np.tile(np.linspace(-2, 2, 61), 2)], T, {k: (0, OUT, OUT + .001, *(OUT + (FREE - OUT) * v for v in (.25, .5, .75)), FREE, FREE + .001, 1)}, fn); return id      # (slow at first, where the thing is thickest)
