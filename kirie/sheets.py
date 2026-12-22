"""kirie sheet: pictures of the exported model for a pair of eyes: rest against the master, the turn, eyes, mouth, body, expressions, and a film.
The turn, the tilt and the whole figure are shown in the poses the gates judge (gates_model.py); `failed.jpg` holds those the last check failed in."""
import json, re, shutil, subprocess
import cv2
import numpy as np
from PIL import Image
from .arms import PIECES
from .gates_model import body_poses, poses
from .look import Shot, sheet

A, B = "ParamAngle", "ParamBodyAngle"


def both(**k): return {a.replace("_", s): v for a, v in k.items() for s in "LR"}


def lab(p):
    """a pose in few words: a left and a right of one value said once, the swings of all that hangs as `sway`"""
    G = {}
    for k, v in p.items(): k = k.removeprefix("Param").replace("BodyAngle", "Body"); G.setdefault("sway" if k.startswith(("Hair", "Swing", "Bust")) else re.sub(r"(Eye|Brow|Arm|Hand)[LR]", r"\1", k), []).append((k, v))
    return " ".join(f"{a}={b:g}" for g, q in G.items() for a, b in ([(g, q[0][1])] if len({v for _, v in q}) == 1 else q)) or "rest"


def fit(S, ids=None, pad=.02):
    """the window that holds all that is drawn of these parts in every pose of the Shot, hands and ears too, with room above for a label"""
    z = []
    for d, id in enumerate(S.ids):
        on = S.op[:, d] > 0
        if (ids is None or id in ids) and on.any(): q = S.P[on, S.at[d]:S.at[d + 1]]; z += [q.min((0, 1)), q.max((0, 1))]
    (x0, y0), (x1, y1) = np.min(z, 0), np.max(z, 0); m = pad * (y1 - y0); return float(x0 - m), float(y0 - 3 * m), float(x1 + m), float(y1 + m)


def stale(cast):
    """are there pictures in sheets/ of an older model than the one there is now?"""
    m = list((cast.run / "model/export").glob("*.moc3")); return bool(m) and any(f.stat().st_mtime < m[0].stat().st_mtime for f in (cast.run / "sheets").glob("*"))


def retire(cast):
    """the pictures of an older model are put aside under a name that says so"""
    if not stale(cast): return
    o = cast.run / "sheets_old"; shutil.rmtree(o, ignore_errors=True); (cast.run / "sheets").rename(o); print(f"  {o}: the pictures there show an older model; `kirie sheet {cast.name}` makes new ones")


def current(cast):
    """sheets and films of the model as it is now, made if they are not there"""
    if stale(cast) or not all((cast.run / "sheets" / n).exists() for n in ("rest.jpg", "film.mp4")): make(cast)


def failed(rows, info, P, Q):
    """the poses the gates' report failed in -> {(sheet, eyes?, pose): [labels, places]}. P: the head's gate poses, Q: the body's. sheet: of whose window the places are percent (None: the master's)"""
    far = info.get("sheets") or {}; own = {*info["cels"], *info["cels"].values()}; of = {k: s for i, (s, q) in far.items() for k in (i, q, s)}; out = {}
    for r in rows:
        if r["ok"]: continue
        part, n, eyes = r["part"], r.get("note", ""), False; sheet_ = None if part.endswith(" (head)") or part in own else of.get(part.split("+")[0])
        if m := re.search(r"pose (\d+)", n): L = Q if sheet_ else P; p = L[int(m[1])] if int(m[1]) < len(L) else None
        elif m := re.search(r"open ([\d.]+) smile ([\d.]+)", n): p, eyes = both(ParamEye_Open=float(m[1]), ParamEye_Smile=float(m[2])), True
        elif m := re.search(r"\{.*\}", n): p = {k if k.startswith("Param") else "Param" + "Angle" * (len(k) == 1) + k: float(v) for k, v in re.findall(r'(\w+)"?: (-?[\d.]+)', m[0])}
        else: p = P[0] if r["gate"] == "rest" else None                                  # (a gate of the cels, or one that names no pose)
        if p is None: continue
        q = out.setdefault((sheet_, eyes, tuple(sorted(p.items()))), [[], []]); q[0].append(f"{r['gate']} {part}"); q[1] += r.get("where") or []
    return out


def broken(cast, m3, info, out, heads, eyes, W, H, size=(620, 820)):
    """failed.jpg: every pose the last check failed in, the places it named framed in red -> how many"""
    rep = cast.run / "report.json"
    if not rep.exists(): print("  no report.json: `kirie check` names the poses that fail, and `kirie sheet` then shows them"); return 0
    s = Shot(m3, [{}]); params = [p["id"] for p in s.j["params"]]; drawn = info.get("drawn") or {}; F = failed(json.loads(rep.read_text()), info, poses(params, drawn), body_poses(params, drawn))
    old = rep.stat().st_mtime < next((cast.run / "model/export").glob("*.moc3")).stat().st_mtime
    if old: print("  report.json is older than this model: run `kirie check` and then `kirie sheet` again")
    if not F: return 0
    s = Shot(m3, [dict(p) for _, _, p in F]); whole = fit(s) if s.full[3] > 1.2 * H else (0, 0, W, H); cells, labels = [], []
    for k, ((sheet_, eye, p), (who, where)) in enumerate(F.items()):
        if sheet_: j = json.loads((cast.run / sheet_ / "sheet.json").read_text()); at, wh = j["at"], (j["px"] * j["size"][0], j["px"] * j["size"][1])
        else: at, wh = (0, 0), (W, H)
        where = [[at[i % 2] + v * wh[i % 2] / 100 for i, v in enumerate(b)] for b in where]; inside = lambda b: heads[0] <= b[0] and heads[1] <= b[1] and b[2] <= heads[2] and b[3] <= heads[3]
        box = eyes if eye else whole if sheet_ or not all(map(inside, where)) else heads; w = int(min(size[0], size[1] * (box[2] - box[0]) / (box[3] - box[1]))); a = s.draw(k, box, w, smooth=2)[:size[1]]; f = w / (box[2] - box[0]); a = np.ascontiguousarray(a)
        for b in where: cv2.rectangle(a, *[(int((b[i] - box[0]) * f), int((b[i + 1] - box[1]) * f)) for i in (0, 2)], (230, 20, 40), 2)
        c = np.full((size[1], size[0], 3), 30, np.uint8); c[:a.shape[0], :w] = a; cells.append(c); labels.append(("old check: " if old else "") + who[0] + (f" +{len(who) - 1}" if len(who) > 1 else "") + " | " + ("rest" if dict(p) == drawn else lab(dict(p))))
    sheet(cells, min(4, len(cells)), out, labels=labels); return len(cells)


def film_frames(n=60, secs=14):
    """a performance: looks round, speaks, blinks, laughs, shakes her head; physics comes from the model itself"""
    F = []; S = lambda t, f, a, p=0: a * np.sin(2 * np.pi * f * t + p); rng = np.random.default_rng(4); blinks = [1.1, 3.4, 5.9, 6.2, 9.3, 12.2]
    for i in range(n * secs):
        t = i / n; e = lambda a, b: float(np.clip((t - a) / .6, 0, 1) * np.clip((b - t) / .6, 0, 1)); talk = e(1.5, 5) + e(10.6, 13.4); lau = e(7.2, 9.0); shake = e(5.2, 7.0); o = min([1.0] + [abs(t - b) / .09 for b in blinks if abs(t - b) < .09])
        x = 24 * np.sin(2 * np.pi * .16 * t) * (1 - shake) + shake * 27 * np.sin(2 * np.pi * 1.5 * t); y = S(t, .23, 13, 1) + 8 * lau; z = S(t, .13, 13, .5) + 8 * lau; m = talk * (.5 + .5 * np.sin(2 * np.pi * 3.1 * t) * np.sin(2 * np.pi * 1.27 * t + 1)) * .95 + lau * (.75 + .2 * np.sin(2 * np.pi * 5 * t))
        F.append({A + "X": x, A + "Y": y, A + "Z": z, B + "X": x * .3, B + "Z": z * .32, B + "Y": y * .25, "ParamBreath": .5 + .5 * np.sin(2 * np.pi * .27 * t), **both(ParamEye_Open=max(0., o - .9 * lau), ParamEye_Smile=float(max(lau, .0))), "ParamEyeBallX": float(np.clip(x / 26 + S(t, .4, .2), -1, 1)), "ParamEyeBallY": float(np.clip(y / 22, -1, 1)), "ParamMouthOpenY": float(np.clip(m, 0, 1)), "ParamMouthForm": float(np.clip(.2 + lau + S(t, .3, .25), -1, 1)), **both(ParamBrow_Y=.35 * lau + S(t, .21, .25)), "ParamCheek": lau, **{f"ParamArm{c}A": float(np.clip(2 + 4 * np.sin(2 * np.pi * .19 * t + q) + 8 * lau, -30, 30)) for c, q in (("L", 0), ("R", 1.1))}, **{f"ParamArm{c}B": float(np.clip(1 + 3 * np.sin(2 * np.pi * .23 * t + q) + 3 * lau, -30, 30)) for c, q in (("L", .6), ("R", 2.0))}, **{f"ParamHand{c}": 4 * float(np.sin(2 * np.pi * .31 * t + q)) for c, q in (("L", 0), ("R", 2.4))}})
    return [{k: float(v) for k, v in f.items()} for f in F]


def film(m3, out, box=None, h=800, fps=30, bg=(203, 197, 188)):
    """box "fit": all of her in every frame"""
    F = film_frames(60); known = {p["id"] for p in Shot(m3, [{}]).j["params"]}; own = {p["id"]: p["def"] for p in Shot(m3, [{}]).j["params"] if p["def"] and not p["id"].endswith("Open")}; F = [{k: v + own.get(k, 0) * (1 - min(abs(v), 1)) for k, v in x.items() if k in known} for x in F]; S = Shot(m3, dict(clip=dict(fps=60, frames=F))); box = fit(S) if box == "fit" else box or (0, 0, S.W, S.H); w = int(h * (box[2] - box[0]) / (box[3] - box[1])) // 2 * 2; p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
    from concurrent.futures import ThreadPoolExecutor
    idx = list(range(0, S.n, 60 // fps))
    with ThreadPoolExecutor(4) as ex:
        for k in range(0, len(idx), 8):                                                   # a few frames at a time: they must not pile up before the encoder
            for f in ex.map(lambda i: cv2.resize(S.draw(i, box, w, bg=bg, smooth=2), (w, h)), idx[k:k + 8]): p.stdin.write(f.tobytes())
    p.stdin.close(); p.wait()


def _arms(S, info, params):
    """arms.jpg: a row for each pose: how it comes (the two pictures at the change side by side), and where its hand can be led; then its other hands, and the body turned and leaning"""
    P = []
    for q in info.values():
        if q.get("both") and q["side"] == "l": continue
        C, k = q["side"].upper(), q["param"]; up = {k: 1}; a, b = q["via"]["at"] if q.get("via") else (.25, .5); P += ([{k: a}, {k: b - .001}, {k: b + .001}, {k: .75}] if not q.get("via") else [{k: a - .002}, {k: a + .002}, {k: b - .002}, {k: b + .002}]) + [up, {**up, f"ParamArm{C}X": 1, f"ParamArm{C}Y": 1}, {**up, f"ParamArm{C}X": -1, f"ParamArm{C}Y": -1}, {**up, f"ParamArm{C}Y": 1}, {**up, B + "X": 10}, {**up, B + "X": -10, B + "Z": -10}]; more = [{**up, o["param"]: 1} for h, o in q["hands"].items() if h != q["hand"]]; P += more[:5] + [up] * (-len(more[:5]) % 5 if more else 0)
    S(P, "fit", 480, 5, "arms", {i for q in info.values() for i in (q["own"], q["upper"], q["fore"], *q["go"], *(q["via"][x] for x in ("upper", "fore", "palm") if q.get("via")), *(v for o in q["hands"].values() for n, v in o.items() if n in PIECES))} | {"Head", "HairFront"})


def make(cast, with_film=True):
    ex = cast.run / "model/export"; m3 = next(ex.glob("*.model3.json")); f = json.loads((cast.run / "face.json").read_text()); d = cast.run / "sheets"; shutil.rmtree(d, ignore_errors=True); d.mkdir(); h = f["head"]; R, cx = h["R"], h["cx"]; ey = np.mean([e["bot"][1] for e in f["eyes"].values()]); my = np.mean([p[1] for p in f["mouth"]["line"]]) if f["mouth"] else h["chin"] - .3 * R
    def S(P, box, w, cols, name, ids=None): s = Shot(m3, P); box = fit(s, ids) if box == "fit" else box; sheet([s.draw(i, box, w, smooth=2) for i in range(s.n)], cols, d / f"{name}.jpg", labels=["rest" if p == drawn else lab(p) for p in P]); return s
    W, H = f["size"]; head = (cx - 1.95 * R, h["crown"] - .95 * R, cx + 1.95 * R, h["chin"] + .9 * R)
    info = json.loads((cast.run / "model/parts.json").read_text()); drawn = info.get("drawn") or {}; far = info.get("sheets") or {}; s = Shot(m3, [drawn, {}]); params = [p["id"] for p in s.j["params"]]; P = poses(params, drawn); whole = s.full[3] > 1.2 * H; M = np.asarray(Image.open(cast.master).convert("RGB")); k = 1000 / H; bg = tuple(int(v) for v in np.median(M[:40].reshape(-1, 3), 0)); Image.fromarray(np.hstack([cv2.resize(M, (int(W * k), 1000), interpolation=cv2.INTER_AREA), *[cv2.resize(s.draw(i, None, int(W * k), bg=bg, smooth=2), (int(W * k), 1000)) for i in range(2 if drawn else 1)]])).save(d / "rest.jpg", quality=92)
    S([{A + "X": x, A + "Y": y} for y in (30, 0, -30) for x in (-30, 0, 30)], head, 620, 3, "turn"); S([p for p in P[1:] if not set(p) <= {A + "X", A + "Y"}], head, 620, 4, "tilt")                  # the gates' other poses: tilts, the head against the body, all that hangs swung
    eyebox = (cx - R, ey - .8 * R, cx + R, ey + .35 * R); e = lambda o, s, **q: {**both(ParamEye_Open=o, ParamEye_Smile=s), **q}; S([e(1, 0), e(.7, 0), e(.45, 0), e(.2, 0), e(0, 0), e(0, 1), e(1, 1), e(1, 0, ParamEyeBallX=1), e(1, 0, ParamEyeBallX=-1, ParamEyeBallY=1), e(1, 0, ParamEyeBallY=-1), {**e(1, 0), **both(ParamBrow_Angle=-1, ParamBrow_Y=-.6)}, {**e(1, 0), **both(ParamBrow_Angle=1)}], eyebox, 620, 3, "eyes")
    S([{"ParamMouthOpenY": o, "ParamMouthForm": m} for m in (-1, 0, 1) for o in (0, .2, .55, 1)], (cx - .65 * R, my - .5 * R, cx + .65 * R, h["chin"] + .2 * R), 440, 4, "mouth")
    S([{}, {B + "X": 10}, {B + "X": -10}, {B + "Z": 10, A + "Z": 20}, {B + "Y": 10, "ParamBreath": 1}, {p: 1 for p in params if p.startswith(("ParamHair", "ParamSwing", "ParamBust"))}], "fit" if whole else None, 560, 3, "body", {*info["cels"], *(i for i, (q, _) in far.items() if q == "body")})      # a whole figure: down to the fingertips
    X = []
    for q in sorted((ex / "expressions").glob("*.json")): X.append((q.name.split(".")[0], {p["Id"]: p["Value"] + next((z["def"] for z in s.j["params"] if z["id"] == p["Id"]), 0) for p in json.loads(q.read_text())["Parameters"]}))
    X = [x for x in X if not x[0].startswith(("pose_", "hand_"))]; s2 = Shot(m3, [p for _, p in X]); sheet([s2.draw(i, head, 460, smooth=2) for i in range(s2.n)], 4, d / "expressions.jpg", labels=[n for n, _ in X])
    if P_ := info.get("arms"): _arms(S, P_, params)
    if whole:                                                                             # how it stands, leans, turns, and what its arms and clothes do: the body's gate poses, then head against body
        S(body_poses(params, drawn) + [p for p in P[1:] if any(k.startswith(B) for k in p)], "fit", 480, 5, "figure")
        if with_film: film(m3, d / "figure.mp4", "fit", 1000)
    if with_film: film(m3, d / "film.mp4")
    if n := broken(cast, m3, info, d / "failed.jpg", head, eyebox, W, H): print(f"  failed.jpg: {n} poses the last check failed in")
    print(f"  {d}")
