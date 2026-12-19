"""kirie psd: the finished cels as a layered Photoshop file (every cel whole, in its place), for an artist to touch up or a rigger to use elsewhere."""
import struct
import cv2
import numpy as np
from PIL import Image
from .cels import premul
from .face import load


def packbits(row):
    """PackBits, Photoshop's run-length code, for one row"""
    out = bytearray(); n = len(row); i = 0; edges = np.flatnonzero(np.diff(row)) + 1; starts = np.r_[0, edges]; ends = np.r_[edges, n]; lit = bytearray()
    def flush():
        for k in range(0, len(lit), 128): c = lit[k:k + 128]; out.append(len(c) - 1); out.extend(c)
        lit.clear()
    for s, e in zip(starts.tolist(), ends.tolist()):
        l = e - s
        if l < 3: lit.extend(row[s:e].tobytes()); continue
        flush(); v = int(row[s])
        while l > 0: k = min(l, 128); out.extend((257 - k & 255, v) if k > 1 else (0, v)); l -= k
    flush(); return bytes(out)


def channel(a): rows = [packbits(r) for r in a]; return struct.pack(">H", 1) + b"".join(struct.pack(">H", len(r)) for r in rows) + b"".join(rows)


def write(path, size, layers):
    """layers: [(name, x, y, rgba)], back to front"""
    W, H = size; rec, dat = b"", b""
    for name, x, y, a in layers:
        h, w = a.shape[:2]; ch = [channel(a[..., i]) for i in (3, 0, 1, 2)]; nm = name.encode("ascii", "replace")[:255]; ps = bytes([len(nm)]) + nm; ps += b"\0" * (-len(ps) % 4); un = name.encode("utf-16-be"); luni = struct.pack(">I", len(name)) + un; luni += b"\0" * (-len(luni) % 4); extra = struct.pack(">II", 0, 0) + ps + b"8BIMluni" + struct.pack(">I", len(luni)) + luni
        rec += struct.pack(">iiiiH", y, x, y + h, x + w, 4) + b"".join(struct.pack(">hI", i, len(c)) for i, c in zip((-1, 0, 1, 2), ch)) + b"8BIMnorm" + bytes([255, 0, 8, 0]) + struct.pack(">I", len(extra)) + extra; dat += b"".join(ch)
    info = struct.pack(">h", -len(layers)) + rec + dat; info += b"\0" * (len(info) % 2); lm = struct.pack(">I", len(info)) + info + struct.pack(">I", 0); flat = np.zeros((H, W, 4), np.float32)
    for _, x, y, a in layers: p = premul(a); h, w = a.shape[:2]; s = flat[y:y + h, x:x + w]; s[:] = p + s * (1 - p[..., 3:] / 255)
    al = flat[..., 3:]; flat = np.dstack([np.where(al > 0, flat[..., :3] * 255 / np.maximum(al, 1e-3), 255), al]).clip(0, 255).astype(np.uint8); rows = [[packbits(r) for r in flat[..., i]] for i in range(4)]
    with open(path, "wb") as f: f.write(b"8BPS" + struct.pack(">H6xHIIHH", 1, 4, H, W, 8, 3) + struct.pack(">II", 0, 0) + struct.pack(">I", len(lm)) + lm + struct.pack(">H", 1) + b"".join(struct.pack(">H", len(r)) for c in rows for r in c) + b"".join(r for c in rows for r in c))


def export(cast, out=None):
    """features come at canvas size here; the rig itself uses them at the tile's"""
    W, H = Image.open(cast.master).size; L = []
    for k in cast.order:
        if not (cast.cels / f"{k}.png").exists(): continue
        a, (x0, y0, s) = load(cast, k)
        if s != 1: p = premul(a); n = int(round(a.shape[1] * s)); p = cv2.resize(p, (n, n), interpolation=cv2.INTER_AREA); al = p[..., 3:]; a = np.dstack([np.where(al > .5, p[..., :3] * 255 / np.maximum(al, .5), 0), al]).round().clip(0, 255).astype(np.uint8)
        ys, xs = np.nonzero(a[..., 3])
        if not len(xs): continue
        l, t, r, b = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1; x, y = int(x0) + l, int(y0) + t; c = a[t:b, l:r]; cx, cy = max(-x, 0), max(-y, 0); c = c[cy:max(H - y, 0), cx:max(W - x, 0)]; L.append((k, x + cx, y + cy, c))
    out = out or cast.run / f"{cast.t.get('name', cast.name)}.psd"; write(out, (W, H), L); print(f"  {len(L)} layers -> {out} ({out.stat().st_size / 1e6:.0f} MB)"); return out
