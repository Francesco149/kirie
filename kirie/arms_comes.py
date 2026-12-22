"""How what she holds gets into her hands (docs/CAST.md "What she holds"): `comes = "grow"`.

Nothing is there from one frame to the next, and nothing is seen half transparent. As the hand closes, the thing grows out of it, from so small that the fingers hide it, about the place where it is held: so it is between palm and fingers at any size. It shoots up a little longer than it is, gets a little too large, is pressed flat, and settles.
Its size is that of one rotation, its squash that of a small warp beneath it, both with keys of their own on the pose's one parameter, as far apart in time as they should look (`steps.moment`)."""
import numpy as np
from scipy import ndimage as nd
from . import arms, arms_steps as steps
from .arms import Pic, _unit, ang, rot, wrap
from .arms_free import Free

#      when, how large, how long along its axis against how wide, degrees it leans, how high what stands on it (`rises`)
GROW = ((0, .06, 1.0, -14, .12), (.12, .17, 1.06, -12, .12), (.24, .37, 1.13, -8, .12), (.36, .66, 1.15, -3, .12), (.48, .94, 1.08, 2, .20), (.60, 1.09, .99, 5, .60), (.72, 1.07, .93, 3, 1.02), (.84, .99, .98, -2, 1.16), (.93, .99, 1.01, -.5, .96), (1, 1, 1, 0, 1))
CLOSER = {"r": .30, "l": -.13}                                                          # so much nearer to each other are two hands, in half face widths, before what they hold has pushed them apart
APART = ((0, 0), (.25, -.05), (.5, .02), (.75, .62), (1, 1))                            # how much of that is left, w of the way back from the pose to where they meet
TAKES = .34                                                                             # how much of the whole movement that takes


def curve(b):
    """the table on the switch, from b on -> values of the parameter, one list for each column"""
    a = steps.moment(b); T = np.array(GROW, float); K = [round(steps.value(min(1.0, a + t * TAKES)), 4) for t in T[:, 0]]; K[0] = round(b, 4); return K, T[:, 1:]


def thrown(h):
    """the shadow the fingers throw on what they hold is drawn with them. A thing that is still small has none of it: that colour is taken out of the fingers -> (fingers, shadow), or None where there is none"""
    if not h.fingers: return None
    def flats(a, share): p = a[a[..., 3] > 250][:, :3].astype(int); u, i, n = np.unique(p // 4, axis=0, return_inverse=True, return_counts=True); i = i.ravel(); return [np.median(p[i == k], 0) for k in np.flatnonzero(n > share * len(p))]
    a = h.fingers.a; own = flats(h.palm.a, .01); F = flats(a, .008); L = [c for c in F if np.ptp(c) > 30 and all(np.abs(c - o).max() > 20 for o in own)]
    if not L or not own: return None
    rgb = a[..., :3].astype(float); far = lambda C: np.min([np.abs(rgb - c).sum(-1) for c in C], 0); m = nd.binary_opening((far(L) < 30) & (a[..., 3] > 0), iterations=2)
    if not m.any(): return None
    f, s = a.copy(), np.zeros_like(a); out = nd.binary_dilation(m, iterations=2) & (far(L) < 90) & (far(own) > 40); f[out] = 0; under = nd.binary_dilation(m, iterations=4) & (a[..., 3] > 128); s[under] = [*L[0], 255]; return Pic(f, h.fingers.box, h.fingers.j), Pic(s, h.fingers.box, h.fingers.j)


class Comes(Free):
    def grows(self, h): return self.things[h.holds].comes == "grow"
    def pops(self, h): return super().pops(h) or self.grows(h)
    def grown(self, p, h):
        """how a thing comes on the way into the pose p -> axes, fn(params) -> size, squash, lean, how high what stands on it"""
        k = self.param(p); K, T = curve(self.start(p)); twin = [self.param(o) for o in self.of(p.side) if o is not p and not p.both and not o.both and self.same(p, o)]; end = np.array([1.0, 1.0, 0.0, 1.0])
        def fn(q): w = max([0.0, *[min(1.0, q[o] / .06) for o in twin]]); return (1 - w) * np.array([np.interp(q[k], K, T[:, i]) for i in range(4)]) + w * end      # (one thing in two poses: from the one to the other it is there)
        return {k: tuple(sorted({0, *K, 1})), **{o: (0, .06, 1) for o in twin}}, fn

    def held(self, p, h):
        if not self.grows(h): return super().held(p, h)
        ax, fn = self.grown(p, h); return ax, lambda q: (lambda v: dict(angle=float(v[2]) * (.4 if p.both else 1), scale=float(v[0])))(fn(q))

    def root(self, t, put, grip):
        """what both hands hold grows out of the lower one: its foot stays where it is"""
        if t.comes != "grow": return super().root(t, put, grip)
        x, y, q = t.pic.box; on = np.flatnonzero((t.pic.a[-max(3, t.pic.a.shape[0] // 40):, :, 3] > 128).any(0)); return put(np.array([[x + q * on.mean(), y + q * .985 * t.pic.a.shape[0]]], float))[0]

    def _hand(self, p, h, j, turns, first, *a, **k):
        H = super()._hand(p, h, j, turns, first, *a, **k); self.springs(p, h, H); return H

    def springs(self, p, h, H):
        """a small warp round what the hand holds: longer, flatter, what stands on it later; and the shadow of the fingers goes with it"""
        t = self.things.get(h.holds)
        if not t or not self.grows(h): return
        ax, fn = self.grown(p, h); H["ids"]["grown"] = curve(self.start(p))[0][-1]; at = H["L"]["thing"][1]; V = np.concatenate([put(np.array([[x, y], [x + pic.a.shape[1] * q, y], [x, y + pic.a.shape[0] * q], [x + pic.a.shape[1] * q, y + pic.a.shape[0] * q]], float)) for pic, put in (H["L"][n] for n in ("thing", "straw", "front") if n in H["L"]) for x, y, q in (pic.box,)]); g = 60.0; u = H["axis"]; n = np.array([-u[1], u[0]]); c = H["grip"]
        if p.both: c = self.root(t, at, c)
        up = None if t.rises is None else float((at(np.array([[t.pic.box[0] + t.pic.a.shape[1] * t.pic.box[2] / 2, t.rises]]))[0] - c) @ u)
        def squash(q, P):
            _, s, _, high = fn(q); X = P - c; y = X @ u; y = y if up is None else np.where(y > up, up + (y - up) * high, y); return c + np.outer(y * s, u) + np.outer(X @ n * s ** -.8, n)
        id = f"Grown{p.side.upper()}_{p.name}_{h.name}"; self.m.warp(id, H["own"]["thing"], (*(V.min(0) - g), *(V.max(0) + g)), 2 if up is None else 18, 2, ax, squash); H["own"].update({q: id for q in ("thing", "straw", "front") if q in H["own"]})
        if z := self.__dict__.setdefault("thrown", {}).setdefault(h.name, thrown(h)): put = H["L"]["fingers"][1]; H["L"].update(fingers=(z[0], put), shade=(z[1], put)); H["own"]["shade"] = id; H["ids"]["shade"] = H["ids"]["fingers"].replace("_fingers", "_shade"); H["tex"]["shade"] = f"Hand_{h.name}_shade"

    def _held(self, h): super()._held(h); self._lay(h, "shade")

    def _lay(self, h, q):
        if q == "thing" and "straw" not in h and q in h["L"] and str(h["own"].get(q)).startswith("Grown"): pic, put = h["L"][q]; self.mesh(h["ids"][q], pic.a, pic.box, h["own"][q], h["tex"][q], put, step=46)
        else: super()._lay(h, q)

    # -- both hands round one thing ---------------------------------------------------------------------------------
    def hands_in_steps(self, p): return bool(p.both and p.via and p.through and all(self.hands[h].marks for h in (p.via.hand, *p.through, p.hand)))
    def aside(self, p, w):
        """how far to the side of its place a hand is, w of the way back to where the two meet"""
        return CLOSER[p.side] * self.R * float(np.interp(w, *zip(*APART))) if p.both and p.via and self.grows(self.hands[p.hand]) else 0.0

    def chain_both(self, p):
        """as arms_via.Via.chain, up to the middle of the switch, where the arms of the pose come: names, marks, how each lies on the first, where each comes, what lies between two"""
        G = self.go[p.key]
        if "chain" in G: return G["chain"]
        def local(h): L = steps.local(h); return L if h.side == p.side else {k: complex(-v.real, v.imag) for k, v in L.items()}      # (a hand turned over: its marks as they are seen)
        N = [p.via.hand, *p.through, p.hand]; L = [local(self.hands[h]) for h in N]; Z = [1 + 0j]
        for a, b in zip(L, L[1:]): Z.append(Z[-1] * steps.onto(a, b))
        a, b = steps.moment(self.end(p)), steps.moment(self.start(p)); C = [round(steps.value(x), 4) for x in np.linspace(a, b, len(N))[1:]]; C[-1] = self.start(p); G["chain"] = N, L, Z, C, [steps.between(L[i], L[i + 1], Z[i], Z[i + 1]) for i in range(len(N) - 1)]; return G["chain"]

    def gives_both(self, p, i, W, u):
        """how the hand i of such a chain, which lies at the wrist W and points along u, gives towards its neighbours -> (axes, fn)"""
        k = self.param(p); N, _, _, C, F = self.chain_both(p); last = len(N) - 1; v = np.array([-u[1], u[0]]); lo, hi = C[i - 1] if i else self.end(p), C[i] if i < last else C[-1] + .12; memo = {}
        def f(g, V):
            if g is None: return 0 * V
            q = id(g), V.shape, V.tobytes()
            if q not in memo: d = g((V - W) @ v + 1j * ((V - W) @ u)); memo[q] = np.outer(d.real, v) + np.outer(d.imag, u)
            return memo[q]
        def fn(q, V): t = float(np.clip((q[k] - lo) / (hi - lo), 0, 1)); return V + (1 - t) * f(F[i - 1][1] if i else None, V) + t * f(F[i][0] if i < last else None, V)
        return {k: tuple(sorted({0, 1, round(lo, 4), round((lo + hi) / 2, 4), round(hi, 4)}))}, fn

    def steps_to(self, p, n, wrist, ax, come, out):
        """the hands on the wrist of the drawing between, one after the other: from lying as that drawing's does to lying as the pose's own is drawn"""
        from dataclasses import replace
        m = p.via; k = self.param(p); W = m.W; G = self.go[p.key]; N, _, Z, C, _ = self.chain_both(p); first = G["wrist"]; fore = ang(m.W - m.E) + sum(G["low"]) - sum(G["mid"]); turn = wrap(ang(p.W - p.E) + self.leant(p) - fore - steps.turned(Z[-1])); size = 1 / abs(Z[-1]); e = .001; o = []; a = self.end(p)
        for i, h in enumerate(N[:-1]):
            lo, hi = C[i - 1] if i else a, C[i]; j = self._turn(f"Wrist{n}_{h}_on", wrist, W, {k: tuple(sorted({0, 1, *(round(c + d, 6) for c in (lo, hi) for d in (-e, 0, e))}))}, lambda q, lo=lo, hi=hi: dict(angle=0.0, opacity=float(lo - 1e-6 <= q[k] <= hi + 1e-6)))
            j = self._turn(f"Wrist{n}_{h}_lies", j, W, ax, lambda q, i=i, z=Z[i]: dict(angle=steps.turned(z) + turn * out(q) + (first[1] * come(q) if i == 0 else 0), scale=abs(z) * size ** out(q) * (first[3] ** come(q) if i == 0 else 1)))
            H = arms.Rig._hand(self, replace(m, name=f"{p.name}_via", hand=h, hands=[h]), self.hands[h], j, {}, False); H["give"] = self.gives_both(p, i, W, _unit(m.W - m.E)); o.append(H)
        return o

    def meets(self, p, h, axes, step):
        """a hand round the thing for both: it comes from nearer to the other one, and gives towards the hand that was there before it"""
        self.springs(p, self.hands[p.hand], h)
        if not self.hands_in_steps(p): return
        own = self.hands[p.hand]; put = h["L"]["palm"][1]; W = put(np.array([own.W]))[0]; u = _unit(put(np.array([own.W + own.dir]))[0] - W); h["give"] = self.gives_both(p, len(p.through) + 1, W, u)
        j = self._turn(f"Aside{p.side.upper()}_{p.name}", h["parent"], p.W, axes, lambda q: dict(angle=0.0, at=p.W + [self.aside(p, step(q)), 0.0])); h["parent"] = j
