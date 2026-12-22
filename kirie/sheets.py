"""kirie sheet: pictures of the exported model for a pair of eyes: rest against the master, the turn, eyes, mouth, body, expressions, and a film."""
import json, subprocess
import cv2
import numpy as np
from PIL import Image
from .look import Shot, sheet

A, B = "ParamAngle", "ParamBodyAngle"


def both(**k): return {a.replace("_", s): v for a, v in k.items() for s in "LR"}


def lab(p): return " ".join(f"{k.replace('Param', '')}={v:g}" for k, v in p.items() if "R" not in k[-5:] or "Eye" not in k) or "rest"


def film_frames(n=60, secs=14):
    """a performance: looks round, speaks, blinks, laughs, shakes her head; physics comes from the model itself"""
    F = []; S = lambda t, f, a, p=0: a * np.sin(2 * np.pi * f * t + p); rng = np.random.default_rng(4); blinks = [1.1, 3.4, 5.9, 6.2, 9.3, 12.2]
    for i in range(n * secs):
        t = i / n; e = lambda a, b: float(np.clip((t - a) / .6, 0, 1) * np.clip((b - t) / .6, 0, 1)); talk = e(1.5, 5) + e(10.6, 13.4); lau = e(7.2, 9.0); shake = e(5.2, 7.0); o = min([1.0] + [abs(t - b) / .09 for b in blinks if abs(t - b) < .09])
        x = 24 * np.sin(2 * np.pi * .16 * t) * (1 - shake) + shake * 27 * np.sin(2 * np.pi * 1.5 * t); y = S(t, .23, 13, 1) + 8 * lau; z = S(t, .13, 13, .5) + 8 * lau; m = talk * (.5 + .5 * np.sin(2 * np.pi * 3.1 * t) * np.sin(2 * np.pi * 1.27 * t + 1)) * .95 + lau * (.75 + .2 * np.sin(2 * np.pi * 5 * t))
        F.append({A + "X": x, A + "Y": y, A + "Z": z, B + "X": x * .3, B + "Z": z * .32, B + "Y": y * .25, "ParamBreath": .5 + .5 * np.sin(2 * np.pi * .27 * t), **both(ParamEye_Open=max(0., o - .9 * lau), ParamEye_Smile=float(max(lau, .0))), "ParamEyeBallX": float(np.clip(x / 26 + S(t, .4, .2), -1, 1)), "ParamEyeBallY": float(np.clip(y / 22, -1, 1)), "ParamMouthOpenY": float(np.clip(m, 0, 1)), "ParamMouthForm": float(np.clip(.2 + lau + S(t, .3, .25), -1, 1)), **both(ParamBrow_Y=.35 * lau + S(t, .21, .25)), "ParamCheek": lau, **{f"ParamArm{c}A": float(np.clip(2 + 4 * np.sin(2 * np.pi * .19 * t + q) + 8 * lau, -30, 30)) for c, q in (("L", 0), ("R", 1.1))}, **{f"ParamArm{c}B": float(np.clip(1 + 3 * np.sin(2 * np.pi * .23 * t + q) + 3 * lau, -30, 30)) for c, q in (("L", .6), ("R", 2.0))}, **{f"ParamHand{c}": 4 * float(np.sin(2 * np.pi * .31 * t + q)) for c, q in (("L", 0), ("R", 2.4))}})
    return [{k: float(v) for k, v in f.items()} for f in F]


def film(m3, out, box=None, h=800, fps=30, bg=(203, 197, 188)):
    F = film_frames(60); known = {p["id"] for p in Shot(m3, [{}]).j["params"]}; own = {p["id"]: p["def"] for p in Shot(m3, [{}]).j["params"] if p["def"] and not p["id"].endswith("Open")}; F = [{k: v + own.get(k, 0) * (1 - min(abs(v), 1)) for k, v in x.items() if k in known} for x in F]; S = Shot(m3, dict(clip=dict(fps=60, frames=F))); box = box or (0, 0, S.W, S.H); w = int(h * (box[2] - box[0]) / (box[3] - box[1])) // 2 * 2; p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
    from concurrent.futures import ThreadPoolExecutor
    idx = list(range(0, S.n, 60 // fps))
    with ThreadPoolExecutor(4) as ex:
        for k in range(0, len(idx), 8):                                                   # a few frames at a time: they must not pile up before the encoder
            for f in ex.map(lambda i: cv2.resize(S.draw(i, box, w, bg=bg, smooth=2), (w, h)), idx[k:k + 8]): p.stdin.write(f.tobytes())
    p.stdin.close(); p.wait()


def make(cast, with_film=True):
    ex = cast.run / "model/export"; m3 = next(ex.glob("*.model3.json")); f = json.loads((cast.run / "face.json").read_text()); d = cast.run / "sheets"; d.mkdir(exist_ok=True); h = f["head"]; R, cx = h["R"], h["cx"]; ey = np.mean([e["bot"][1] for e in f["eyes"].values()]); my = np.mean([p[1] for p in f["mouth"]["line"]]) if f["mouth"] else h["chin"] - .3 * R
    def S(poses, box, w, cols, name): s = Shot(m3, poses); sheet([s.draw(i, box, w, smooth=2) for i in range(s.n)], cols, d / f"{name}.jpg", labels=[lab(p) for p in poses]); return s
    W, H = f["size"]; head = (cx - 1.95 * R, h["crown"] - .95 * R, cx + 1.95 * R, h["chin"] + .9 * R)
    drawn = json.loads((cast.run / "model/parts.json").read_text()).get("drawn") or {}; s = Shot(m3, [drawn, {}]); M = np.asarray(Image.open(cast.master).convert("RGB")); k = 1000 / H; bg = tuple(int(v) for v in np.median(M[:40].reshape(-1, 3), 0)); Image.fromarray(np.hstack([cv2.resize(M, (int(W * k), 1000), interpolation=cv2.INTER_AREA), *[cv2.resize(s.draw(i, None, int(W * k), bg=bg, smooth=2), (int(W * k), 1000)) for i in range(2 if drawn else 1)]])).save(d / "rest.jpg", quality=92)
    S([{A + "X": x, A + "Y": y} for y in (30, 0, -30) for x in (-30, 0, 30)], head, 620, 3, "turn"); S([{A + "Z": -30}, {A + "Z": 30}, {A + "X": -30, A + "Y": 20, A + "Z": -25, B + "X": -10, B + "Z": -8}], head, 620, 3, "tilt")
    e = lambda o, s, **q: {**both(ParamEye_Open=o, ParamEye_Smile=s), **q}; S([e(1, 0), e(.7, 0), e(.45, 0), e(.2, 0), e(0, 0), e(0, 1), e(1, 1), e(1, 0, ParamEyeBallX=1), e(1, 0, ParamEyeBallX=-1, ParamEyeBallY=1), e(1, 0, ParamEyeBallY=-1), {**e(1, 0), **both(ParamBrow_Angle=-1, ParamBrow_Y=-.6)}, {**e(1, 0), **both(ParamBrow_Angle=1)}], (cx - R, ey - .8 * R, cx + R, ey + .35 * R), 620, 3, "eyes")
    S([{"ParamMouthOpenY": o, "ParamMouthForm": m} for m in (-1, 0, 1) for o in (0, .2, .55, 1)], (cx - .65 * R, my - .5 * R, cx + .65 * R, h["chin"] + .2 * R), 440, 4, "mouth")
    S([{}, {B + "X": 10}, {B + "X": -10}, {B + "Z": 10, A + "Z": 20}, {B + "Y": 10, "ParamBreath": 1}, {p["id"]: 1 for p in s.j["params"] if p["id"].startswith(("ParamHair", "ParamSwing", "ParamBust"))}], None, 560, 3, "body")
    X = []
    for q in sorted((ex / "expressions").glob("*.json")): X.append((q.name.split(".")[0], {p["Id"]: p["Value"] + next((z["def"] for z in s.j["params"] if z["id"] == p["Id"]), 0) for p in json.loads(q.read_text())["Parameters"]}))
    s2 = Shot(m3, [p for _, p in X]); sheet([s2.draw(i, head, 460, smooth=2) for i in range(s2.n)], 4, d / "expressions.jpg", labels=[n for n, _ in X])
    if s.full[3] > 1.2 * H:                                                               # a whole figure: how it stands, leans, turns, and what its arms and clothes do
        P_ = {p["id"] for p in s.j["params"]}; sw = {p: 1 for p in P_ if p.startswith("ParamSwing") and not p.startswith("ParamSwingTail")}; S([{}, {B + "X": 10, A + "X": 30}, {B + "X": -10, A + "X": -30}, {B + "Z": 10, A + "Z": 12}, {B + "Z": -10, A + "Z": -12}, {B + "Y": -10, A + "Y": -20}, {"ParamArmLA": 30, "ParamArmRA": 30}, {"ParamArmLA": 12, "ParamArmRA": 20, "ParamArmLB": 30, "ParamArmRB": 15, "ParamHandL": 10}, sw, {k: -v for k, v in sw.items()}], s.full, 420, 5, "figure")
        if with_film: film(m3, d / "figure.mp4", (s.full[0] - .12 * W, s.full[1], s.full[2] + .12 * W, s.full[3]), 1000)
    if with_film: film(m3, d / "film.mp4")
    print(f"  {d}")
