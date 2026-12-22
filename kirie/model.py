"""A thin builder over Mochi Maker's command file. Every object is described by a function from parameter values to where
its rest points go, in master pixels; this turns that into keyforms in each deformer's own space. Because all rest spaces
are straight rectangles, a point's place in a deformer is arithmetic."""
import itertools, json, os, pathlib, shutil, subprocess
import numpy as np
from PIL import Image

TOOL = pathlib.Path.home() / ".cache/kirie/mochi-maker"
PIN = "3974fe221d6fcbd8036bf67a31a929ef62e05431"


def mochi(*a, **k):
    r = subprocess.run(["node", "--max-old-space-size=6144", str(TOOL / "packages/cli/bin/mochi-maker.js") if (TOOL / "packages/cli/bin/mochi-maker.js").exists() else str(TOOL / "packages/cli/dist/main.js"), *map(str, a)], capture_output=True, text=True, env={**os.environ, "MOCHI_MAKER_FEATURES": "glue"}, **k)
    if r.returncode: raise SystemExit(f"mochi-maker {a[0]}: {(r.stderr or r.stdout).strip()[-1800:]}")
    return r.stdout


class Model:
    def __init__(self, out, size, at=(0, 0)):
        """at: where the canvas' corner lies in master pixels (a whole figure is wider and taller than the master)"""
        self.out = pathlib.Path(out); self.W, self.H = size; self.at = np.array(at, float); self.cmds, self.params, self.def_, self.tex, self.meshes = [], {}, {}, [], {}; self.order = 0; self.sunk = None      # (sunk: id -> (parameter, keys, fn(value) -> draw order) for a mesh that changes its place in the order, or None: arms_fetch.py)
        shutil.rmtree(self.out, ignore_errors=True); (self.out / "tex").mkdir(parents=True)

    def cmd(self, name, /, **args): self.cmds.append(dict(name=name, args=args))

    def param(self, id, lo, hi, default=0, keys=None, name=None):
        self.params[id] = dict(lo=lo, hi=hi, default=default, keys={round(float(v), 6) for v in (*(keys or (lo, default, hi)), default)})

    # -- spaces: a deformer's inner space <- master pixels -----------------------------------------------------------
    def local(self, parent, P):
        P = np.asarray(P, float)
        if parent is None: return P - self.at
        d = self.def_[parent]; return (P - d["at"]) / d["size"]

    def _keyforms(self, ref, axes, fn):
        axes = {n: {round(float(v), 6) for v in K} for n, K in axes.items()}; names = list(axes)      # (.36 and 1 - .64 are one key)
        for n in names:
            self.params[n]["keys"] |= set(axes[n]); self.cmd("rig.addBinding", target=ref, parameter=f"@param:{n}", keys=sorted(axes[n]))
        for v in itertools.product(*[sorted(axes[n]) for n in names]):
            p = dict(zip(names, v)); a = dict(target=ref, values=fn(p))
            if names: a["cell"] = {f"@param:{n}": x for n, x in p.items()}
            self.cmd("keyform.set", **a)

    def warp(self, id, parent, rect, rows, cols, axes, fn):
        """fn(param values, points) -> points, all in master pixels"""
        x0, y0, x1, y1 = rect; self.def_[id] = dict(at=np.array([x0, y0], float), size=np.array([x1 - x0, y1 - y0], float), parent=parent)
        a, b = self.local(parent, [[x0, y0], [x1, y1]]); g = np.stack(np.meshgrid(np.linspace(x0, x1, cols + 1), np.linspace(y0, y1, rows + 1)), -1).reshape(-1, 2)
        args = dict(exportId=id, rows=rows, cols=cols, rect=dict(x=float(a[0]), y=float(a[1]), width=float(b[0] - a[0]), height=float(b[1] - a[1])), part="@part:PartModel")
        if parent: args["parent"] = self.ref(parent)
        self.cmd("deformer.createWarp", **args)
        self._keyforms(f"@warp:{id}", axes, lambda p: dict(grid=self._r(self.local(parent, fn(p, g)), parent)))

    def rotation(self, id, parent, origin, axes, fn):
        """fn(param values) -> degrees, or a dict: angle, and any of scale, opacity (both go down the chain) and at (the origin, in master pixels)"""
        self.def_[id] = dict(at=np.array(origin, float), size=np.ones(2), parent=parent, rot=True); o = self.local(parent, [origin])[0]
        args = dict(exportId=id, origin=dict(x=float(o[0]), y=float(o[1])), part="@part:PartModel")
        if parent: args["parent"] = self.ref(parent)
        self.cmd("deformer.createRotation", **args)
        def form(p):
            q = fn(p)
            if not isinstance(q, dict): return dict(angle=float(q))
            f = {k: round(float(v), 6) for k, v in q.items() if k != "at"}
            if "at" in q: x, y = self.local(parent, [q["at"]])[0]; f |= dict(originX=float(x), originY=float(y))
            return f
        self._keyforms(f"@rotation:{id}", axes, form)

    def ref(self, id): return f"@{'rotation' if self.def_[id].get('rot') else 'warp'}:{id}"

    def _r(self, P, parent):
        d = 6 if parent and not self.def_[parent].get("rot") else 3
        return [[round(float(x), d), round(float(y), d)] for x, y in P]

    def texture(self, name, a):
        """an RGBA picture, cropped tight -> (layer name, crop offset)"""
        ys, xs = np.nonzero(a[..., 3]); x0, y0, x1, y1 = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1) if len(xs) else (0, 0, 1, 1)
        Image.fromarray(a[y0:y1, x0:x1], "RGBA").save(self.out / "tex" / f"{name}.png"); self.tex.append((name, int(x1 - x0), int(y1 - y0))); return int(x0), int(y0)

    def mesh(self, id, parent, tex, V, uv, tri, axes, fn, clip=None, opacity=None, blend=None):
        """V: rest points (master px); uv: the same points in the texture's own pixels; fn(params) -> points or (points, opacity)"""
        self.order += 1; tri = np.asarray(tri); own = 300 + self.order; low = self.sunk(id) if self.sunk else None
        if low: axes = {**axes, low[0]: tuple(sorted({*axes.get(low[0], ()), *low[1]}))}
        args = dict(exportId=id, name=id, part="@part:PartModel", layer=f"@layer~\"{tex}\"", uv=[[round(float(x), 2), round(float(y), 2)] for x, y in uv], positions=self._r(self.local(parent, V), parent), triangles=tri.tolist(), drawOrder=300 + self.order)
        if parent: args["deformer"] = self.ref(parent)
        self.cmd("mesh.create", **args)
        def form(p):
            q = fn(p); q, o = q if isinstance(q, tuple) else (q, 1.0); return dict(positions=self._r(self.local(parent, q), parent), opacity=round(float(o), 4), drawOrder=own if not low or (r := low[2](p[low[0]])) is None else r)
        self._keyforms(f"@mesh:{id}", axes, form); self.meshes[id] = dict(tex=tex, clip=clip, verts=len(V), order=own)
        if blend: self.cmd("mesh.update", target=f"@mesh:{id}", legacyBlend=blend)
        if clip: self.cmd("mesh.setClip", target=f"@mesh:{id}", masks=[f"@mesh:{c}" for c in clip])

    def clip(self, id, masks): self.meshes[id]["clip"] = masks; self.cmd("mesh.setClip", target=f"@mesh:{id}", masks=[f"@mesh:{c}" for c in masks])

    def write(self, name, extra=(), atlas=4096, version="4"):
        (self.out / "tex" / "order.txt").write_text("\n".join(f"{n}.png" for n, *_ in self.tex))
        head = [dict(name="param.create", args=dict(exportId=k, min=p["lo"], max=p["hi"], default=p["default"], keys=sorted(p["keys"]))) for k, p in self.params.items()]
        head += [dict(name="part.create", args=dict(exportId="PartModel", name=name)), dict(name="art.import", args=dict(path=str((self.out / "tex").resolve()), format="folder", meshes=False, setCanvas="never"))]
        proj = self.out / f"{name}.mochi"; f = self.out / "commands.json"; f.write_text(json.dumps([*head, *self.cmds, *extra]))
        mochi("new", proj, "--canvas", f"{self.W}x{self.H}"); log = mochi("run", proj, f, "--label", "kirie rig", "--author", "agent:kirie")
        ex = self.out / "export"; log += mochi("export", proj, "--out", ex, "--moc-version", version, "--atlas", atlas, "--stem", name, "--force"); return log


def grid(a, step, box=(0, 0, 1.0), pad=3):
    """a mesh over a picture's own pixels: every cell of a grid that holds any. -> V (master px), P (picture px), triangles"""
    al = a[..., 3] > 0; ys, xs = np.nonzero(al); x0, y0, x1, y1 = xs.min() - pad, ys.min() - pad, xs.max() + 1 + pad, ys.max() + 1 + pad
    nx, ny = max(1, round((x1 - x0) / step)), max(1, round((y1 - y0) / step)); gx, gy = np.linspace(x0, x1, nx + 1), np.linspace(y0, y1, ny + 1)
    I = np.cumsum(np.cumsum(np.pad(al, ((1, 0), (1, 0))).astype(np.int64), 0), 1); cl = lambda v, m: np.clip(np.round(v).astype(int), 0, m)
    X0, X1, Y0, Y1 = cl(gx[:-1] - 2, al.shape[1]), cl(gx[1:] + 2, al.shape[1]), cl(gy[:-1] - 2, al.shape[0]), cl(gy[1:] + 2, al.shape[0])
    full = (I[np.ix_(Y1, X1)] - I[np.ix_(Y0, X1)] - I[np.ix_(Y1, X0)] + I[np.ix_(Y0, X0)]) > 0; ids, P, T = {}, [], []
    def v(i, j):
        if (i, j) not in ids: ids[i, j] = len(P); P.append((gx[i], gy[j]))
        return ids[i, j]
    for j, i in zip(*np.nonzero(full)):
        q = [v(i, j), v(i + 1, j), v(i, j + 1), v(i + 1, j + 1)]; T += [[q[0], q[1], q[2]], [q[1], q[3], q[2]]] if (i + j) % 2 else [[q[0], q[1], q[3]], [q[0], q[3], q[2]]]
    P = np.array(P, float); return P * box[2] + [box[0], box[1]], P, np.array(T)


def strip(cols, rows):
    """triangles of a (rows + 1) x (cols + 1) lattice, row by row"""
    T = []
    for j in range(rows):
        for i in range(cols):
            a = j * (cols + 1) + i; b, c, d = a + 1, a + cols + 1, a + cols + 2; T += [[a, b, d], [a, d, c]]
    return np.array(T)
