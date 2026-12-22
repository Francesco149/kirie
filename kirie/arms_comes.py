"""How what she holds gets into her hands (docs/CAST.md "What she holds"): `comes = "grow"`.

Nothing is there from one frame to the next, and nothing is seen half transparent. As the hand closes, the thing grows out of it, from so small that the fingers hide it, about the place where it is held: so it is between palm and fingers at any size. It shoots up a little longer than it is, gets a little too large, is pressed flat, and settles.
Its size is that of one rotation, its squash that of a small warp beneath it, both with keys of their own on the pose's one parameter, as far apart in time as they should look (`steps.moment`)."""
import numpy as np
from . import arms_steps as steps
from .arms import rot
from .arms_free import Free

#      when, how large, how long along its axis against how wide, degrees it leans
GROW = ((0, .10, 1.0, -14), (.12, .30, 1.10, -11), (.26, .60, 1.14, -6), (.40, .90, 1.09, 0), (.54, 1.08, 1.0, 5), (.68, 1.07, .93, 3), (.82, .99, .98, -2), (.92, .99, 1.01, -.5), (1, 1, 1, 0))
TAKES = .30                                                                             # how much of the whole movement that takes


def curve(b, takes=TAKES, table=GROW):
    """the table on the switch, from b on -> values of the parameter, one list for each column"""
    a = steps.moment(b); T = np.array(table, float); K = [round(steps.value(min(1.0, a + t * takes)), 4) for t in T[:, 0]]; K[0] = round(b, 4); return K, T[:, 1:]


class Comes(Free):
    def grows(self, h): return self.things[h.holds].comes == "grow"
    def pops(self, h): return super().pops(h) or self.grows(h)
    def grown(self, p, h):
        """how a thing comes on the way into the pose p -> axes, fn(params) -> size, squash, lean"""
        k = self.param(p); K, T = curve(self.start(p)); twin = [self.param(o) for o in self.of(p.side) if o is not p and not p.both and not o.both and self.same(p, o)]; end = np.array([1.0, 1.0, 0.0])
        def fn(q): w = max([0.0, *[min(1.0, q[o] / .06) for o in twin]]); return (1 - w) * np.array([np.interp(q[k], K, T[:, i]) for i in range(3)]) + w * end      # (one thing in two poses: from the one to the other it is there)
        return {k: tuple(sorted({0, *K, 1})), **{o: (0, .06, 1) for o in twin}}, fn

    def held(self, p, h):
        if not self.grows(h): return super().held(p, h)
        ax, fn = self.grown(p, h); return ax, lambda q: (lambda v: dict(angle=float(v[2]), scale=float(v[0])))(fn(q))

    def _hand(self, p, h, j, turns, first, *a, **k):
        H = super()._hand(p, h, j, turns, first, *a, **k); t = self.things.get(h.holds)
        if not t or not self.grows(h): return H
        ax, fn = self.grown(p, h); at = H["L"]["thing"][1]; V = np.concatenate([put(np.array([[x, y], [x + pic.a.shape[1] * q, y], [x, y + pic.a.shape[0] * q], [x + pic.a.shape[1] * q, y + pic.a.shape[0] * q]], float)) for pic, put in (H["L"][n] for n in ("thing", "straw", "front") if n in H["L"]) for x, y, q in (pic.box,)]); g = 60.0; u = H["axis"]; n = np.array([-u[1], u[0]]); c = H["grip"]
        def squash(q, P): s = float(fn(q)[1]); X = P - c; return c + np.outer(X @ u * s, u) + np.outer(X @ n * s ** -.8, n)
        id = f"Grown{p.side.upper()}_{p.name}_{h.name}"; self.m.warp(id, H["own"]["thing"], (*(V.min(0) - g), *(V.max(0) + g)), 2, 2, ax, squash); H["own"].update({q: id for q in ("thing", "straw", "front") if q in H["own"]}); return H
