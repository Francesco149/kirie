"""The one sleeve in a pose of both arms (docs/CAST.md "Through the middle"): the drawing between stays on all the way there too, on her left arm turned over. The pose's own sleeves are the shape it is given, and are not seen.

What both hands hold goes with her chest, and the hands with it (arms_free.Free._both). So here the sleeve follows them: its wrists lie where `_up` and `aside` have the hands, from where these meet to the end, and what leads the thing leads shoulder and elbow until the wrist is at its hand again. That lead comes in between the place where the drawing between comes and the one where the thing does.
A forearm that points at us is seen short. Its cloth takes that in; its braid is laid on it by itself, its loops pushed together a little (`PRESSED`), and straight. The upper arm stays before her and keeps its own, which ends in a point above the elbow, as braids do on this sweater. It needs the files of arms_braid.py, for the left arm as well (easel_twins.py --left); without them, or with `sleeve = "own"`, the pose's own sleeves come at the middle of the switch."""
import numpy as np
from . import arms, arms_braid, arms_free
from .arms import WAKE, _unit, ang, lead, pull, rot, wrap
from .arms_free import bent, share
from .arms_via import Via
from .pose import ss

STEP = 54                                                                               # master pixels between two points of the sleeve
PRESSED = .78                                                                           # how long the braid's loops are seen on such a forearm, against those of the drawing between


class Both(Via):
    def _over_(self, p, A, long, X, XY, main, rest, chest, by, close, C0):
        """one arm -> (what lies below the thing, drawn; more for the gates). X, XY: what moves her body and the thing, the rest is arms_free's"""
        C = p.side.upper(); n = f"{C}_{p.name}"; k = self.param(p); m = p.via; G = self.go[p.key]; S, E, W = m.S, m.E, m.W; r = self.r1(m); a, a1 = self.end(p), self.first(p); M, c, P = G["mid"], G["curve"], G["d"]; bone = (S, E), (E, W); wide = m.wide, .66; shoulder, elbow = self.arm[p.side][-2:]; P_ = self.of(p.side); before, after = P_[:P_.index(p)], P_[P_.index(p) + 1:]; memo = {}
        lens = [(a, (self.even(p), 1.0)), *((1 - w / 2, self.long_at(p, w)) for w in (1, .75, .5, .25, 0))]; ln = lambda q, i: float(np.interp(q[k], [v for v, _ in lens], [l[i] for _, l in lens])); at = lambda q, i: float(c[i](np.clip(q[k], a1, 1))) - M[i]; there = lambda v: float(v >= a) if a1 == a else float(np.clip((v - a1) / (a - a1), 0, 1)); w_ = lambda q: float(np.clip((q[k] - a) / (.5 - a), 0, 1)); seen = lambda V, i, l: pull(V, *bone[i], l, wide=wide[i])
        way = (.5, .625, .75, .875, 1); ax = {k: tuple(sorted({0, a1 - .001 if a1 == a else a1, a1, (a1 + a) / 2, a, a + (.5 - a) / 3, a + 2 * (.5 - a) / 3, *way}))}; K = tuple(sorted({0, a, (a + .5) / 2, *way})); on = (0, a, .5, 1)
        def led(q):
            """where the hand is, seen from her shoulder -> as arms.lead"""
            v = tuple(q.get(x, 0) for x in (*XY, *X))
            if v not in memo:
                T, turn = chest(q); T = T + rot(close(q) * (p.W - C0) + by(q), turn); s, e = A.carry(np.array([S, S + [100, 0]]), self.B, *(q.get(x, 0) for x in X)); d = e - s; memo[v] = lead(p.S, p.E, p.W, p.S + rot(T - s, -ang(d)) * 100 / np.hypot(*d), long, 20.0) if any(v) else (0.0, 0.0, 1.0, 1.0)
            return memo[v]
        own, lean, short = {k: on, **main}, {k: on, **rest}, {k: (0, .5, 1), **main}; longer = lambda q, i: w_(q) * (led(q)[2 + i] - 1) * ln(q, i); off = lambda s: {**s[0], k: on}
        j = self._root(f"Arm{n}", A, S); j = self._turn(f"Arm{n}_S", j, S, ax, lambda q: dict(angle=at(q, 0), opacity=there(q[k])))
        for o in before: j = self._turn(f"Arm{n}_{o.name}", j, S, {self.param(o): arms.ON}, lambda q, x=self.param(o): dict(angle=0.0, opacity=float(q[x] <= .5)))
        for o in after: j = self._turn(f"Arm{n}_{o.name}", j, S, {k: (0, .499, .5, 1), self.param(o): (0, WAKE - .001, WAKE, .499, .5, 1)}, lambda q, x=self.param(o): dict(angle=0.0, opacity=float(q[x] < (.5 if q[k] >= .5 else WAKE))))
        for x, axes in (("lead", own), ("lean", lean)): j = self._turn(f"Arm{n}_{x}", j, S, axes, lambda q: w_(q) * led(q)[0])
        u = self._turn(f"Arm{n}_A", j, S, off(shoulder), lambda q: (1 - w_(q)) * shoulder[1](q)); N = self.joint(f"Fore{n}", u, E, [("E", ax, lambda q: at(q, 1)), *((x, axes, lambda q: w_(q) * led(q)[1]) for x, axes in (("lead", own), ("lean", lean))), ("B", off(elbow), lambda q: (1 - w_(q)) * elbow[1](q))], [("long", ax, lambda q: S + ln(q, 0) * (E - S)), ("led", own, lambda q: E + longer(q, 0) * (E - S))])
        def warped(id, j, pic, i):
            q_ = pic.box; g = .2 * max(pic.a.shape) * q_[2]; A_, B_ = bone[i]; flat = abs((B_ - A_)[0]) > abs((B_ - A_)[1]); self.m.warp(f"{id}_cloth_led", j, (q_[0] - g, q_[1] - g, q_[0] + pic.a.shape[1] * q_[2] + g, q_[1] + pic.a.shape[0] * q_[2] + g), *((1, 18) if flat else (18, 2)), short, lambda q, V: pull(V, A_, B_, 1 + longer(q, i), .12 * ln(q, i), wide[i] * ln(q, i))); return f"{id}_cloth_led"
        gave = lambda q, i, V: self.gives(p, q[k], at(q, 1), i, V); up = lambda q, i, V: seen(V, i, ln(q, i)) + gave(q, i, V); axes = {k: K}; mv = [(axes, lambda q, V, i=i: up(q, i, V)) for i in (0, 1)]
        def twin(i, h):
            """for a copy on another chain, h of the elbow's turn away: as long, and what gives is the same shift on the picture"""
            return axes, lambda q, V: seen(V, i, ln(q, i)) - ((ln(q, 0) - 1) * (E - S) if i == 0 else 0) + rot(gave(q, i, V), h * at(q, 1))
        B = G["band"]; mine, far = G["braid"]; B.size = PRESSED
        def cloth(q, V, i): e = at(q, 1); E1 = E + (ln(q, 0) - 1) * (E - S); return bent(seen(V, i, ln(q, i)) + i * (E1 - E), E1, share(V, S, E, W, r, ("upper", "fore")[i]), e) + rot(gave(q, i, V), i * e), E1, e
        B.cloth = cloth; B.memo = {}; w = [share(m.lay(B.V) if i == 0 and m.lay else B.V, S, E, W, r, x) for i, x in enumerate(("upper", "fore"))]; w = (1 - B.k) * w[0] + B.k * w[1]; rows = B.rows_of(far); u_, f_ = warped(f"Arm{n}", u, m.upper, 0), warped(f"Fore{n}", N[2], m.fore, 1); tex = f"Via{C}_{m.hand}"; cut = m.braid; more = []
        made = lambda i: arms_braid.skin(self, f"Braid{n}_{'uf'[i]}", B, rows[i], w, {0: ((u_, None), (N[1], .5), (N[2], 1)), 1: ((N[0], 0), (N[1], .5), (f_, 1))}[i], 2 * i, {k: B.keys(K)}, lambda q: (lambda t: B.at(q, t, (mine, far)) if i else B.ends(q, t))(float(ss(0, 1, (q[k] - .5) / .5))), f"{tex}_braid", [(f"Arm{n}_upper", f"Fore{n}")[i]])
        away = {k: K}
        def folds(i):
            masks = [f"Arm{n}_upper", f"Fore{n}"][:1 + i]
            if g := cut.leaves[i]: id = self.skin(f"Leaves{n}_{'uf'[i]}", g.a, g.box, ((u_, N[1], N[2]), (N[0], N[1], f_))[i], lambda V: share(V, S, E, W, r, ("upper", "fore")[i]), f"{tex}_leaves_{'uf'[i]}", 2 * i, (lambda o: (o, twin(0, -.5), twin(0, -1)) if i == 0 else (twin(1, 1), twin(1, .5), o))((away, lambda q, V: (up(q, i, V), 1 - min(1.0, max((q[k] - .5) / .32, 0.0))))), put=m.lay if i == 0 else None, step=STEP); self.m.clip(id, masks[i:]); more.append(id)
            if g := p.shade[i]: t = P[0] - M[0] + i * (P[1] - M[1]); X_, Y_ = (S, S) if i == 0 else (E, p.E); id = f"Shade{n}_{'uf'[i]}"; self.mesh(id, g.a, g.box, (u_, f_)[i], put=lambda V: X_ + rot(V - Y_, -t), move=(away, lambda q, V: (V, float(ss(.66, 1, q[k]))))); self.m.clip(id, masks[i:]); self.m.cmd("mesh.update", target=f"@mesh:{id}", legacyBlend="multiplicative"); more.append(id)
        self.skin(f"Arm{n}_upper", cut.upper.a, cut.upper.box, (u_, N[1], N[2]), lambda V: share(V, S, E, W, r, "upper"), f"{tex}_plain_upper", 0, (mv[0], twin(0, -.5), twin(0, -1)), put=m.lay, step=STEP); folds(0); made(0)
        # the hands that lead to the one round the thing
        out = lambda q: float(np.clip((q[k] - a) / (.5 - a), 0, 1)); come = lambda q: 1 - out(q); first = G["wrist"]; j = self._turn(f"Wrist{n}_at", N[2], W, ax, lambda q: dict(angle=0.0, at=W + (ln(q, 1) - 1) * (W - E))); j = self._turn(f"Wrist{n}_led", j, W, own, lambda q: dict(angle=0.0, at=W + longer(q, 1) * (W - E))); j = self._turn(f"Wrist{n}", j, W, {f"ParamHand{C}": (-10, 0, 10), k: on}, lambda q: 16.0 * (1 if C == "R" else -1) * q[f"ParamHand{C}"] / 10 * (1 - w_(q)))
        if self.hands_in_steps(p): Hs = self.steps_to(p, n, j, ax, come, out)
        else: _, _, turn, z, _ = self.meeting(p, p); j = self._turn(f"Wrist{n}_meets", j, W, {k: tuple(sorted({*ax[k], a - .001, .501}))}, lambda q: dict(angle=first[1] * come(q) + turn * out(q), scale=first[3] ** come(q) * z ** out(q), opacity=float(a - 1e-6 <= q[k] <= .5))); Hs = [arms.Rig._hand(self, m, self.hands[m.hand], j, {}, False)]
        fore, cuff = f"Fore{n}", f"Cuff{n}" if m.cuff else None; self.__dict__.setdefault("between", {})[p.key] = v = dict(name=p.via_name, at=[a, .5], S=S.tolist(), E=E.tolist(), W=W.tolist(), upper=f"Arm{n}_upper", fore=fore, cuff=cuff, **Hs[0]["ids"], **({"fade": [a1, a]} if a1 < a else {}), **({"steps": dict(hands=[h["ids"]["palm"] for h in Hs], at=self.chain_both(p)[3], by={})} if len(Hs) > 1 else {}))
        def draw(h):
            """from the cuff's inside to the sleeve, back to front; the fingers of a hand round the thing come after it"""
            if cuff: self.mesh(cuff, m.cuff.a, m.cuff.box, f_, f"{tex}_cuff", move=mv[1] if a1 == a else self.lining(k, a, mv[1]))
            for x in (*Hs, h): self._lay(x, "palm")
            self.skin(fore, cut.fore.a, cut.fore.box, (N[0], N[1], f_), lambda V: share(V, S, E, W, r, "fore"), f"{tex}_plain_fore", 2, (twin(1, 1), twin(1, .5), mv[1]), step=STEP); folds(1); made(1); [self._lay(x, "fingers") for x in Hs]; v["joints"] = {x: arms_free.hold(*self.rest[i], z) for x, i, z in (("S", f"Arm{n}_upper", S), ("E", fore, E), ("W", fore, W)) if i in self.rest}
        return draw, dict(cuff=cuff, one=True, braid=dict(upper=f"Braid{n}_u", fore=f"Braid{n}_f", across=arms_braid.COLS + 1, step=B.step, loop=m.braid.pic.j.get("loop", 1.0), size=PRESSED, stays=True, lean=round(float(wrap(ang(mine[1] - mine[0]) - 180)), 1), half=m.braid.half, folds=more))
