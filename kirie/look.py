"""Seeing the exported model: its own evaluated points, drawn by a small rasteriser that also knows which part every pixel
belongs to. The gates and the sheets use only this, so what they judge is the .moc3, not the plan for it."""
import json, pathlib, shutil, subprocess, tempfile
import cv2
import numpy as np
from numba import njit
from PIL import Image
from .cast import ROOT


@njit(cache=True, fastmath=True, nogil=True)
def _tri(buf, cov, P, U, T, tex, w, h):
    """one mesh: premultiplied, bilinear; a pixel takes the last triangle that covers it"""
    th, tw = tex.shape[0], tex.shape[1]
    for k in range(T.shape[0]):
        a, b, c = T[k, 0], T[k, 1], T[k, 2]; ax, ay, bx, by, cx, cy = P[a, 0], P[a, 1], P[b, 0], P[b, 1], P[c, 0], P[c, 1]; D = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
        if abs(D) < 1e-9: continue
        x0, x1 = max(int(np.floor(min(ax, bx, cx) - .5)), 0), min(int(np.ceil(max(ax, bx, cx) + .5)), w); y0, y1 = max(int(np.floor(min(ay, by, cy) - .5)), 0), min(int(np.ceil(max(ay, by, cy) + .5)), h)
        for y in range(y0, y1):
            for x in range(x0, x1):
                px, py = x + .5, y + .5; v = ((px - ax) * (cy - ay) - (cx - ax) * (py - ay)) / D; q = ((bx - ax) * (py - ay) - (px - ax) * (by - ay)) / D; u = 1 - v - q
                if u < -1e-5 or v < -1e-5 or q < -1e-5: continue
                s, t = u * U[a, 0] + v * U[b, 0] + q * U[c, 0] - .5, u * U[a, 1] + v * U[b, 1] + q * U[c, 1] - .5; i, j = int(np.floor(s)), int(np.floor(t)); fs, ft = s - i, t - j; cov[y, x] = 1
                for ch in range(4):
                    g = 0.0
                    for dj in range(2):
                        for di in range(2):
                            ii, jj = min(max(i + di, 0), tw - 1), min(max(j + dj, 0), th - 1); g += tex[jj, ii, ch] * (fs if di else 1 - fs) * (ft if dj else 1 - ft)
                    buf[y, x, ch] = g * (1.0 / 255.0)


_PAGES = {}


def _pages(path):
    """one set of texture pages in memory, for the model looked at last"""
    k = (str(path), path.stat().st_mtime_ns)
    if k not in _PAGES: _PAGES.clear(); _PAGES[k] = {}
    return _PAGES[k]


class Shot:
    """a model's poses: .points(pose, part), .draw(pose, ...), .own(pose, ...)"""
    def __init__(self, model3, poses):
        self.path = pathlib.Path(model3); t = tempfile.mkdtemp(); p = pathlib.Path(t) / "p.json"; p.write_text(json.dumps(poses)); o = pathlib.Path(t) / "o"
        r = subprocess.run(["node", str(ROOT / "rig/eval.mjs"), str(model3), str(p), str(o)], capture_output=True, text=True)
        if r.returncode: shutil.rmtree(t, ignore_errors=True); raise SystemExit("eval: " + r.stderr[-1500:])
        self.j = json.loads((o.parent / "o.json").read_text()); n = len(self.j["ids"]); self.ids = self.j["ids"]; tot = sum(self.j["verts"]); A = np.fromfile(str(o) + ".bin", np.float32).reshape(-1, tot * 2 + n * 2); shutil.rmtree(t, ignore_errors=True)      # read whole into memory: 20-60 MB a look, 157 GB in three days when they stayed
        self.P = A[:, :tot * 2].reshape(len(A), tot, 2); self.op = A[:, tot * 2:tot * 2 + n]; self.rank = A[:, -n:]; self.at = np.r_[0, np.cumsum(self.j["verts"])]; self.W, self.H = self.j["canvas"]; self.n = len(A); self.read = self.j["read"]; self.full = (0, 0, self.W, self.H)
        f = self.path.parent.parent / "parts.json"; at = json.loads(f.read_text()).get("at") if f.exists() else None
        if at and (at[0] or at[1] or self.H > 1.2 * self.W * 4 / 3): self.P = self.P + np.array(at, np.float32); self.full = (at[0], at[1], at[0] + self.W, at[1] + self.H); m = Image.open(self.path.parent.parent.parent / "master.png").size; self.W, self.H = m      # a whole figure: places are master pixels all the same, and unless asked otherwise the window is the master's
        self.U = [np.array(u, float).reshape(-1, 2) for u in self.j["uvs"]]; self.T = [np.array(t, np.int64).reshape(-1, 3) for t in self.j["tris"]]; self._tex = _pages(self.path)

    def tex(self, i, f):
        """texture i, premultiplied, at about the size it is drawn at (f: drawn pixels per canvas pixel)"""
        lv = 0
        while f * 2 ** (lv + 1) < .75 and lv < 5: lv += 1
        if (i, lv) not in self._tex:
            if (i, 0) not in self._tex:                                                   # bytes, premultiplied: a 4096 page is 64 MB this way and 270 as floats
                a = np.array(Image.open(self.path.parent / self.j["textures"][i]).convert("RGBA")); al = a[..., 3].astype(np.uint16)
                for c in range(3): a[..., c] = (a[..., c] * al + 127) // 255
                self._tex[i, 0] = a
            a = self._tex[i, 0]; self._tex[i, lv] = cv2.resize(a, (a.shape[1] >> lv, a.shape[0] >> lv), interpolation=cv2.INTER_AREA) if lv else a
        return self._tex[i, lv]

    def points(self, k, part): d = self.ids.index(part); return self.P[k, self.at[d]:self.at[d + 1]].astype(np.float64)

    def layers(self, k, box=None, width=700, only=None, hide=()):
        """-> every drawn part of pose k, back to front: (id, premultiplied RGBA). A shade that only darkens what is there (multiply) hides nothing and is left out"""
        x0, y0, x1, y1 = box or (0, 0, self.W, self.H); f = width / (x1 - x0); w, h = width, int(round((y1 - y0) * f)); out, raw = [], {}
        def one(d):
            if d not in raw:
                t = self.tex(self.j["texture"][d], f); b, c = np.zeros((h, w, 4), np.float32), np.zeros((h, w), np.uint8); _tri(b, c, (self.P[k, self.at[d]:self.at[d + 1]].astype(np.float64) - [x0, y0]) * f, self.U[d] * [t.shape[1], t.shape[0]], self.T[d], t, w, h); raw[d] = b
            return raw[d]
        for d in np.argsort(self.rank[k], kind="stable"):
            if self.op[k, d] <= 0 or (only and self.ids[d] not in only) or self.ids[d] in hide or self.j["flags"][d] & 2: continue
            a = one(d) * self.op[k, d]; M = [m for m in self.j["masks"][d] if m >= 0]
            if M: mk = np.max([one(m)[..., 3] for m in M], 0); a = a * mk[..., None]
            out.append((self.ids[d], a))
        return out

    def draw(self, k, box=None, width=700, bg=(201, 201, 201), smooth=1, **o):
        if smooth > 1: a = self.draw(k, box, width * smooth, bg, **o); return cv2.resize(a, (width, int(round(a.shape[0] / smooth))), interpolation=cv2.INTER_AREA)
        x0, y0, x1, y1 = box or (0, 0, self.W, self.H); f = width / (x1 - x0); w, h = width, int(round((y1 - y0) * f)); c = np.zeros((h, w, 4), np.float32); only, hide = o.get("only"), o.get("hide", ())
        def part(d, win=None):
            """one mesh in the smallest window that holds it, so a frame needs the memory of a frame, not of forty"""
            P = (self.P[k, self.at[d]:self.at[d + 1]].astype(np.float64) - [x0, y0]) * f; u0, v0 = np.floor(P.min(0)).astype(int) - 1; u1, v1 = np.ceil(P.max(0)).astype(int) + 1; X0, Y0, X1, Y1 = win or (max(u0, 0), max(v0, 0), min(u1, w), min(v1, h))
            if X1 <= X0 or Y1 <= Y0: return None, None
            t = self.tex(self.j["texture"][d], f); a, z = np.zeros((Y1 - Y0, X1 - X0, 4), np.float32), np.zeros((Y1 - Y0, X1 - X0), np.uint8); _tri(a, z, P - [X0, Y0], self.U[d] * [t.shape[1], t.shape[0]], self.T[d], t, X1 - X0, Y1 - Y0); return a, (X0, Y0, X1, Y1)
        for d in np.argsort(self.rank[k], kind="stable"):
            if self.op[k, d] <= 0 or (only and self.ids[d] not in only) or self.ids[d] in hide: continue
            a, q = part(d)
            if a is None: continue
            a *= self.op[k, d]; M = [m for m in self.j["masks"][d] if m >= 0]
            if M: a *= np.max([part(m, q)[0][..., 3] for m in M], 0)[..., None]
            v = c[q[1]:q[3], q[0]:q[2]]; 
            if self.j["flags"][d] & 2: v[..., :3] *= a[..., :3] + 1 - a[..., 3:]; continue      # multiply, as Cubism does it
            v *= 1 - a[..., 3:]; v += a
        return (c * 255).clip(0, 255).astype(np.uint8) if bg is None else ((c[..., :3] + (1 - c[..., 3:]) * np.array(bg, np.float32) / 255) * 255).clip(0, 255).astype(np.uint8)


def sheet(cells, cols, out, gap=6, labels=None):
    h, w = cells[0].shape[:2]; r = -(-len(cells) // cols); o = np.full((r * (h + gap) - gap, cols * (w + gap) - gap, 3), 30, np.uint8)
    for i, c in enumerate(cells):
        y, x = (i // cols) * (h + gap), (i % cols) * (w + gap); o[y:y + h, x:x + w] = c
        if labels: (tw, th), _ = cv2.getTextSize(labels[i], cv2.FONT_HERSHEY_SIMPLEX, .55, 1); o[y:y + th + 14, x:x + tw + 16] = 30; cv2.putText(o, labels[i], (x + 8, y + th + 6), cv2.FONT_HERSHEY_SIMPLEX, .55, (235, 235, 235), 1, cv2.LINE_AA)
    Image.fromarray(o).save(out, quality=91); return o.shape
