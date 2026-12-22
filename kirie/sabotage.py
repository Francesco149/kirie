"""kirie sabotage NAME: break a good character on purpose, one fault at a time, and see whether the gate meant for it fails.
A gate that has not been seen to fail proves nothing; one that fails on the healthy character is noise. -> runs/<name>/sabotage.json"""
import json, shutil, tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from . import arms, face, finish, gates, gates_arms, gates_model, pose, rig, worn
from .cast import Cast
from .cels import rgba


def save(c, k, a): Image.fromarray(a, "RGBA").save(c.cels / f"{k}.png")


def moved(c): k = "hair_front"; save(c, k, np.roll(rgba(c.cels / f"{k}.png"), (14, 22), (0, 1))); _place(c, k)
def grown(c):
    k = "head"; im = Image.open(c.cels / f"{k}.png"); W, H = im.size; z = im.resize((int(W * 1.12), int(H * 1.12)), Image.LANCZOS); d = (z.width - W) // 2, int(.12 * H * .4); save(c, k, np.asarray(z.crop((d[0], d[1], d[0] + W, d[1] + H)))); _place(c, k)
def boxed(c): a = rgba(c.cels / "hair_front.png").copy(); z = a[..., 3] == 0; a[z] = (190, 200, 195, 255); save(c, "hair_front", a)
def veiled(c): a = rgba(c.cels / "body.png").copy(); a[..., 3] = (a[..., 3] * .8).astype(np.uint8); save(c, "body", a)
def cut(c):
    k = next((q for q in c.order if c.parts[q].get("from") in ("nobody", "behind") and not c.parts[q].get("code") and c.parts[q].get("rides") == "hair_back"), next((q for q in ("tail", "braid", "hair_long", "hair_back") if q in c.parts))); over = "body" if c.order.index("body") > c.order.index(k) else "head"; a = rgba(c.cels / f"{k}.png").copy(); a[rgba(c.cels / f"{over}.png")[..., 3] > 100] = 0; save(c, k, a)
def hole(c): a = rgba(c.cels / "head.png").copy(); h = rgba(c.cels / "hair_front.png")[..., 3] > 128; z = (a[..., 3] > 128) & h; y = np.flatnonzero(z.any(1)); z[int(np.percentile(y, 45)):] = False; a[nd.binary_erosion(z, iterations=45)] = 0; save(c, "head", a)      # the skull under the fringe is missing
def doubled(c):
    k = next((q for q in ("tail", "braid", "hair_long", "head") if q in c.parts)); a, f = rgba(c.cels / f"{k}.png").copy(), rgba(c.cels / "hair_front.png"); z = (f[..., 3] > 200) & nd.binary_dilation(a[..., 3] > 128, iterations=120); a[z] = f[z]; save(c, k, a)
def spilled(c): a = rgba(c.cels / "body.png").copy(); W = a.shape[1]; y = int(a.shape[0] * .45); a[y:y + 200, int(W * .02):int(W * .07)] = (200, 40, 40, 255); save(c, "body", a)
def one_eyed(c): a = rgba(c.cels / "iris.png").copy(); a[:, :a.shape[1] // 2] = 0; save(c, "iris", a)
def ringed(c): a = rgba(c.cels / "eye_white.png").copy(); z = a[..., 3] > 128; a[nd.binary_dilation(z, iterations=14) & ~z] = (12, 10, 14, 255); save(c, "eye_white", a)
def framed(c): a, w = rgba(c.cels / "lash_low.png").copy(), rgba(c.cels / "eye_white.png")[..., 3] > 128; a[nd.binary_dilation(w, iterations=12) & ~w] = (12, 10, 14, 255); save(c, "lash_low", a)
def _marks(c, up):
    """the marks of the bust, so many head lengths higher"""
    import re
    f = json.loads((c.run / "face.json").read_text()); h = f["head"]; d = up * (h["chin"] - h["crown"]) / f["size"][1]; C = pose.Chest(c.opt("bust"), (1, 1)); p = c.run / "cast.toml"; w = lambda q: "[" + ", ".join(f"[{x:.4f}, {y - d:.4f}]" for x, y in q) + "]"; b = c.opt("bust")
    p.write_text(re.sub(r"^bust = \{.*$", f"bust = {{side = {w(C.side)}, under = {w(C.under)}, give = {b.get('give', 1.0)}, hang = {b.get('hang', .8)}}}", p.read_text(), count=1, flags=re.M))
def collar(c): _marks(c, .75)                                                              # the bust on the collar, as on a character made before the gate
def neckline(c): _marks(c, .24)                                                           # the bust a quarter head too high, its lower edge on the neckline: the first Suzu
def long_nape(c):
    """the inner hair hangs down over the shoulders"""
    k = "hair_back"; a = rgba(c.cels / f"{k}.png").copy(); h = json.loads((c.run / "face.json").read_text())["head"]; z = a[..., 3] > 128; y = np.flatnonzero(z.any(1)); x = np.abs(np.arange(a.shape[1]) - h["cx"]) < .9 * h["R"]; t = np.median(a[z], 0).astype(np.uint8); w = np.zeros_like(z); w[int(h["chin"]):int(h["chin"] + 1.5 * h["R"]), x] = True; a[w & ~z] = t; save(c, k, a)
def _one_side(c, k, A):
    """the paint of one part on the picture's right, sent through a 2 x 3 matrix that is given its middle, its inner end and half a face's width, in the cel's own pixels"""
    f = json.loads((c.run / "face.json").read_text()); b = json.loads((c.run / "face_box.json").read_text()); a = rgba(c.cels / f"{k}.png").copy(); q = (b[2] - b[0]) / a.shape[1]; m = nd.binary_dilation(face.sides(a, (b[0], b[1], q), f["head"]["cx"])["R"], iterations=3); one = np.where(m[..., None], a, 0).astype(np.float32); one[..., :3] *= one[..., 3:] / 255; a[m] = 0; ys, xs = np.nonzero(m)
    o = cv2.warpAffine(one, np.float32(A(xs.mean(), ys.mean(), xs.min(), f["head"]["R"] / q)), a.shape[1::-1], flags=cv2.INTER_AREA); al = o[..., 3:]; o[..., :3] *= 255 / np.maximum(al, 1); z = al[..., 0] > a[..., 3]; a[z] = o[z].clip(0, 255).astype(np.uint8); save(c, k, a)
def long_brow(c): _one_side(c, "brow", lambda x, y, x0, R: [[1.5, 0, -.5 * x0], [0, 1.0, 0]])                                 # one brow half as long again
def turned_brow(c): s, k = np.sin(np.radians(16)), np.cos(np.radians(16)); _one_side(c, "brow", lambda x, y, x0, R: [[k, s, x - k * x - s * y], [-s, k, y + s * x - k * y]])
def raised_eye(c): [_one_side(c, k, lambda x, y, x0, R: [[1, 0, 0], [0, 1, -.06 * R]]) for k in ("eye_white", "iris", "lash_low", "lash_up", "lash_shut", "crease") if k in c.parts]
def lost(c): a = rgba(c.cels / "hair_front.png").copy(); ys, xs = np.nonzero(a[..., 3] > 128); y = int(np.percentile(ys, 55)); x = int(np.median(xs)); a[y:, :x] = 0; save(c, "hair_front", a)


def _place(c, k):
    from .cels import place                                                             # measured again, but not put right: this is the painter that missed and a fit that failed
    a = rgba(c.cels / f"{k}.png"); info = dict(json.loads((c.cels / f"{k}.json").read_text())); d = np.array(__import__("kirie.cels", fromlist=["drift"]).drift(a, np.asarray(Image.open(c.master).convert("RGB")))).reshape(-1, 5)
    info["place"] = dict(regions=len(d), drift=round(float(np.percentile(np.hypot(d[:, 2], d[:, 3]), 80)), 2) if len(d) else None); (c.cels / f"{k}.json").write_text(json.dumps(info))


# faults of the rig: a constant or a function of the recipe is spoiled before the model is built
def flat(): pose.YAW = np.radians(1.5)
def wild(): pose.YAW = np.radians(48)
def loose_back(): pose.Head.back = lambda s, x, y: np.full(np.broadcast(np.asarray(x, float), np.asarray(y, float)).shape, 1.05)      # the hair behind the head as deep as the tip of the nose
def corner():
    def hair(s, x, y, lift=.1): e = s.chin - s.eye; u = np.clip(np.abs(np.asarray(x, float) - s.cx) / (1.12 * s.R), 0, 1); m = np.interp(y, [s.crown - .12 * s.H, s.crown + .04 * s.H, s.crown + .22 * s.H, s.eye - .4 * e], [-.06, .10, .85, 1.1]); return .3 + (m - .3) * (1 - u ** 2.4)
    pose.Head.hair = hair                                                                  # the hair's depth in straight pieces, as it once was: a bend in every strand at one height
def sticker(): worn.Solid.z = lambda s, x, y, Z=None: np.full(np.broadcast(np.asarray(x, float), np.asarray(y, float)).shape, .15 * s.H.R if Z is None else 0.0); worn.Solid.carried = lambda s, A, ax, ay: s.H.turn(np.array([A]), .15, ax, ay)[0]      # one depth for all of a hat, a mask, an ear
def hook(): pose.Arm.hang = lambda s, P, e, w, sw, sh=0: s.bend(P, e, w)                       # the cloth of a wide sleeve goes with the hand
def sliding():
    t = pose.Figure.sway; pose.Figure.sway = lambda s, P, x, y, z: t(s, P, x, y, z) + [.08 * s.R * x / 10, 0]                          # she skates instead of turning
def rubber():
    for way in ("bend", "hang", "drape"): setattr(pose.Arm, way, (lambda t: lambda s, P, e, *a: s.S + (t(s, P, e, *a) - s.S) * [1, 1 + .16 * min(abs(e) / 5, 1)])(getattr(pose.Arm, way)))      # the arm grows when it swings
def short_neck(): finish._neck_on = rig._neck_on = _short
def _short(a, box, H): a = a.copy(); a[:int((H.chin - .02 * H.R - box[1]) / box[2])] = 0; return a
def floating_lid(): t = rig.Eye.lid; rig.Eye.lid = lambda s, x: t(s, x) + .22 * s.h                  # the lash alone sits too high; lid and white together would open no gap
def _meshes(start, change):
    """every mesh whose name begins like this gets other keyforms: change(points, opacity, params, rest points) -> points, opacity"""
    t = rig.Model.mesh
    def mesh(self, id, parent, tex, V, uv, tri, axes, fn, *a, **k):
        def g(p): q = fn(p); q, o = q if isinstance(q, tuple) else (q, 1.0); return change(q, o, p, V)
        return t(self, id, parent, tex, V, uv, tri, axes, g if id.startswith(start) else fn, *a, **k)
    rig.Model.mesh = mesh
def open_shut():
    l = rig.Eye.low; rig.Eye.low = lambda s, x, o, m: l(s, x, o, m) + .3 * s.h * (1 - o); _meshes(("EyeWhite", "Iris"), lambda q, o, p, V: (q, 1.0))                  # the lids do not meet
def two_lashes(): rig.LASH[:] = .06, .09, .12                                             # the open lash fades out while the shut one fades in, as it once was
def iris_stays(): _meshes("Iris", lambda q, o, p, V: (q, 1.0))                            # the white goes and the iris, which it only masks, does not
def crooked(): _meshes("BrowL", lambda q, o, p, V: (q.mean(0) + (q - q.mean(0)) @ np.array([[np.cos(.05), -np.sin(.05)], [np.sin(.05), np.cos(.05)]]) if p.get("ParamBrowLAngle") else q, o))      # one brow aims three degrees past the other, only in a face
def longer(): _meshes("BrowL", lambda q, o, p, V: (q.min(0) + (q - q.min(0)) * [1.08, 1], o))                                   # one brow on screen a twelfth longer
def lifted(): _meshes(("EyeWhiteL", "IrisL", "LashUpL", "LashLowL", "LashShutL"), lambda q, o, p, V: (q - [0, 40], o))      # one eye sits higher
def crossed(): _meshes("Iris", lambda q, o, p, V: (V + 2.4 * (q - V), o))                 # the iris travels too far: under the lid
def parted(): _meshes("Neck", lambda q, o, p, V: (q + [.4 * p.get("ParamAngleX", 0), 0], o))                                  # the neck slides on the shoulders it is one drawing with
def wide_inside(): _meshes("HairBack", lambda q, o, p, V: (V.mean(0) + 1.3 * (q - V.mean(0)), o))                             # the inner hair as wide as the long hair on it
def shifted(): _meshes("HairFront", lambda q, o, p, V: (q + [.06 * np.ptp(V[:, 0]) / 2, 0], o))                               # the hair is not where the artist drew it
def stops_short(): finish._spread = lambda cast, a, H: a                                  # the inner hair ends behind the ear, where the tails begin
def stone():
    """the swing comes to rest at the breasts' own outline: her neckline moves, the undersides do not"""
    t = pose.Chest.shape
    def shape(s, P): w, a = t(s, P); q = np.stack([np.hypot((P[:, 0] - x) / rx, (P[:, 1] - y) / ry) for (x, y), rx, ry in zip(s.at, s.rx, s.ry)], 1); return w * pose.ss(1.0, .4, q), a
    pose.Chest.shape = shape
def wet_box():
    """a half figure held fast at the lower edge of the picture"""
    t = pose.Body.sway; pose.Body.sway = lambda s, P, x, y, z: np.asarray(P, float) + (t(s, P, x, y, z) - P) * (pose.ss(s.floor if s.edge is None else s.edge, s.base, np.asarray(P, float)[:, 1]) ** 1.5)[:, None] * [1.6, 1]
def giraffe(): pose.NOD[:] = .6, .6                                                       # the head goes up as far as it goes down, on a neck that grows
def heavy(): t = rig.grid; rig.grid = lambda a, step, *b, **k: t(a, .5 * step, *b, **k)
def stiff(): rig.HAIR[:] = [("ParamBreath", 1, "X")]
def torn():
    h = rig._hang
    def bad(*a): g = h(*a); w = lambda V, f, s, t: g(V, f, s, t) + np.c_[np.where((V[:, 1] // 130) % 2 == 0, 1, -1) * 60 * abs(s), 0 * V[:, 0]]; w.sag, w.long = g.sag, g.long; return w
    rig._hang = bad


def sliced(c):
    from . import finish
    good = finish._neck_on
    def bad(a, box, H): a = good(a, box, H).copy(); a[:int(H.chin + .45 * H.R), :int(H.cx - .45 * H.R)] = 0; return a
    finish._neck_on = bad


# faults of an arm in another pose, of a hand, of what it holds: of their files (c: the copy of the run) or of their rig
def _json(c, f, **new): p = c.run / "arms" / f; j = json.loads(p.read_text()); p.write_text(json.dumps({**j, **{k: v(j) for k, v in new.items()}}))
def _first(c, held=False): return next(p for p in arms.load(c)[0] if not held or arms.load(c)[1][p.hand].holds)
def _kind(c):
    """the rig these arms get: a fault has to be put where it will be used"""
    from .arms_free import Free; return Free if arms.load(c)[0][0].free else arms.Rig
def _all(name, fn):
    """a function of arms.py, spoiled wherever it was imported to"""
    from . import arms_free, arms_via
    for m in (arms, arms_free, arms_via): hasattr(m, name) and setattr(m, name, fn)
def ape(c): p = _first(c); f = c.run / "arms" / p.name / "fore.png"; k = 1.4; im = Image.open(f); im.resize((im.width, int(im.height * k))).save(f); _json(c, f"{p.name}/fore.json", W=lambda j: [j["W"][0], j["at"][1] + k * (j["W"][1] - j["at"][1])], E=lambda j: [j["E"][0], j["at"][1] + k * (j["E"][1] - j["at"][1])]); _json(c, f"{p.name}/upper.json", E=lambda j: json.loads((c.run / "arms" / p.name / "fore.json").read_text())["E"])      # the forearm drawn half as long again
def giant(c): h = _first(c).hand; _json(c, f"hands/{h}/palm.json", px=lambda j: 1.7 * j["px"], width=lambda j: 1.7 * j["width"], W=lambda j: [a + 1.7 * (w - a) for a, w in zip(j["at"], j["W"])])      # a hand from another drawing
def pale(c): f = c.run / "arms/hands" / _first(c).hand / "palm.png"; a = rgba(f).copy(); z = a[..., :3].min(-1) > 100; a[z, :3] = (232, 236, 240); Image.fromarray(a, "RGBA").save(f)
def stumps(c):
    """upper arm and forearm end in a straight cut at the elbow, without the round joint"""
    p = _first(c)
    for q, way in (("upper", 1), ("fore", -1)): f = c.run / "arms" / p.name / f"{q}.png"; P = getattr(p, q); a = rgba(f).copy(); m = arms._unit(arms._unit(p.E - p.S) + arms._unit(p.W - p.E)); m = arms._unit(p.E - p.S) if q == "upper" else arms._unit(p.W - p.E); yy, xx = np.mgrid[:a.shape[0], :a.shape[1]]; t = ((xx * P.box[2] + P.box[0] - p.E[0]) * m[0] + (yy * P.box[2] + P.box[1] - p.E[1]) * m[1]) * way; a[t > 0] = 0; Image.fromarray(a, "RGBA").save(f)
def two_arms(c): K = _kind(c); t = K.hang; K.hang = lambda s, side, A, parent, *a: (t(s, side, A, parent, *a), parent)[1]      # the hanging arm stays when the pose comes
def fading(c): arms.ON = (0, .3, .5, .7, 1); t = arms.Rig._turn; arms.Rig._turn = lambda s, id, parent, at, ax, fn: t(s, id, parent, at, ax, (lambda q: (lambda v: {**v, "opacity": float(np.clip((next(q[k] for k in ax) - .3) / .4, 0, 1))} if isinstance(v, dict) and "opacity" in v else v)(fn(q))) if id.startswith("Arm") and id.endswith(("_S", "_shows")) and not "_via" in id else fn)      # the drawn arm fades in slowly
def jumping(c):
    if _kind(c) is not arms.Rig:
        K = _kind(c); u = K._pose
        def there(s, p, *a): g = s.go[p.key]; d, g["d"] = g["d"], (0.0, 0.0); u(s, p, *a); g["d"] = d
        K._pose = there; from .arms_via import Via; v = Via._pose
        def drawn(s, p, *a):                                                               # (and the one sleeve is there as it was drawn, wherever the hanging arm has come)
            g = s.go[p.key]
            if s.one(p): c = g["curve"]; g["curve"] = [lambda x, f=f: f(max(x, .5)) for f in c]; v(s, p, *a); g["curve"] = c
            else: v(s, p, *a)
        Via._pose = drawn; return
    t = arms.Rig._pose; arms.Rig._pose = lambda s, p, A, mid, sh, el, hub, *a: t(s, p, A, mid, sh, el, (0.0, 0.0), *a)      # the drawn arm is there at once, at its place
def unled(c): _all("lead", lambda *a: (0.0, 0.0, 1.0, 1.0))                    # the hand neither goes where it is led nor travels in a turn
def taffy(c): t = arms.pull; _all("pull", lambda V, A, B, k, *a, **w: t(V, A, B, k ** 3, *a, **w))
def buried(c): t = arms.Rig.lowers; arms.Rig.lowers = lambda s, over: [t(s, o) for o in arms.OVER] if over == "body" else None      # every raised arm goes behind her hair
def sliding_cup(c): t = arms.Rig.mesh; arms.Rig.mesh = lambda s, id, a, box, parent, tex=None, put=None, move=None, step=None: t(s, id, a, box, parent, tex, put, ({"ParamBodyAngleX": (-10, 0, 10)}, lambda q, V: V + [6 * q["ParamBodyAngleX"], 0]) if "_thing" in id else move)
def spilling(c): t = arms.Rig._turn; arms.Rig._turn = lambda s, id, parent, at, ax, fn: t(s, id, parent, at, ax, (lambda q: 0.0) if id.startswith("Level") else fn)      # the wrist does not give way: the cup tips with the arm
def loose_cup(c):
    """it lies on the fingers instead of in them"""
    K = _kind(c)
    if any(p.via for p in arms.load(c)[0]): from .arms_via import Via as K
    t = K._lay; K._lay = lambda s, h, q: None if q == "thing" else (t(s, h, q), t(s, h, "thing") if q == "fingers" else None)[0]
def popping(c): _all("FADE", .02); _all("SHOW", .01); _all("POP", ((0, .1), (.3, .6), (.5, 1.06), (1, 1))); from . import arms_comes; arms_comes.TAKES = .06                                                              # what she holds is gone from one frame to the next
def unpaired(c): K = _kind(c); t = K._both; n = arms.lead; K._both = lambda s, *a: (_all("lead", lambda *b: (0.0, 0.0, 1.0, 1.0)), t(s, *a), _all("lead", n))[1]      # the arms do not reach for what both hands hold. (Restored as soon as the rotations are made)
def pinned(c):
    """upper arm and forearm each turn stiffly about the elbow, as if it were a pin: what met there comes apart"""
    _all("share", lambda V, S, E, W, r, part=None, soft=None: np.full(len(V), 0.0 if part == "upper" else 1.0) if part else ((V - E) @ (arms._unit(W - E) - arms._unit(S - E)) > 0).astype(float))
def kinked(c):
    """the bend is so short that the cloth inside it lies over itself"""
    from . import arms_free; t = arms_free.share; _all("share", lambda V, S, E, W, r, part=None, soft=None: t(V, S, E, W, .12 * r, part))
def cut_off(c):
    """the upper arms end where their forearms begin: nothing was drawn underneath"""
    L = arms.load(c)[0]
    for n, p in [(p.name, p) for p in L] + [(p.via_name, p.via) for p in L if p.via and p.side == c.t["arms"][p.via_name].get("side", "r")][:1]:
        u, o = p.upper, p.fore; q = "_l" if p.both and p.side == "l" else ""; a = u.a.copy(); M = np.float32([[o.box[2] / u.box[2], 0, (o.box[0] - u.box[0]) / u.box[2]], [0, o.box[2] / u.box[2], (o.box[1] - u.box[1]) / u.box[2]]]); m = cv2.warpAffine((o.a[..., 3] > 128).astype(np.uint8), M, a.shape[1::-1], flags=cv2.INTER_NEAREST) > 0; a[nd.binary_erosion(m, iterations=6)] = 0
        if (a[..., 3] > 128).any(): Image.fromarray(a, "RGBA").save(c.run / "arms" / n / f"upper{q}.png")
def overbent(c):
    """the hanging arm goes nearly all of the way before the drawn one takes over: bent double, its cloth lies on its face"""
    from .arms_free import Free; t = Free.match; Free.match = lambda s, *a: (t(s, *a), (.98, .98))[1]
    from . import arms_via; arms_via.BEND = 200.0
def straight_on(c):
    """no drawing between: the hanging arm is bent all the way up to where the pose's own takes over"""
    t = arms.load
    def load(cast):
        P, *o = t(cast)
        for p in P: p.via = None
        return P, *o
    arms.load = load
def elastic(c):
    """the elbow of the drawing between lies far lower than that of the arm before and after it: her sleeve grows on the way up and snaps back"""
    n = next(p.via_name for p in arms.load(c)[0] if p.via); k = 1.6; d = c.run / "arms" / n; j = json.loads((d / "upper.json").read_text()); y, low = j["S"][1], (k - 1) * (j["E"][1] - j["S"][1]); im = Image.open(d / "upper.png"); im.resize((im.width, int(im.height * k))).save(d / "upper.png"); down = lambda v: [v[0], v[1] + low]; _json(c, f"{n}/upper.json", at=lambda j: [j["at"][0], y + k * (j["at"][1] - y)], E=lambda j: down(j["E"]))
    for q in ("fore", "cuff"): (d / f"{q}.json").exists() and _json(c, f"{n}/{q}.json", at=lambda j: down(j["at"]), E=lambda j: down(j["E"]), W=lambda j: down(j["W"]))
def spiky(c):
    """the wrist goes on straight and wide into the cuff: its corner looks out as soon as the hand turns"""
    arms._tuck = lambda h: h
    for p in arms.load(c)[0]:
        h = p.hand; f = c.run / f"arms/hands/{h}/palm.png"; a = rgba(f).copy(); j = json.loads(f.with_suffix(".json").read_text()); d, n = np.array(j["dir"]), np.array([-j["dir"][1], j["dir"][0]]); m = 260; b = np.zeros((a.shape[0] + 2 * m, a.shape[1] + 2 * m, 4), np.uint8); b[m:-m, m:-m] = a; w = j.get("wrist", 300) * .72; W = (np.array(j["W"]) - j["at"]) / j["px"] + m; q = np.array([W + s * n * w + t * d for s, t in ((-1, 20), (1, 20), (1, -190), (-1, -190))]); e = b.copy(); cv2.fillConvexPoly(e, np.round(q).astype(np.int32), (253, 201, 188, 255)); e[b[..., 3] > 128] = b[b[..., 3] > 128]; Image.fromarray(e, "RGBA").save(f); _json(c, f"hands/{h}/palm.json", at=lambda j: [v - m * j["px"] for v in j["at"]])
def misplaced(c):
    """the forearm does not lie where the picture has it (nor that of its files that is painted: without its braid)"""
    p = _first(c); d = p.via_name if p.via and not p.both and p.sleeve != "own" else p.name
    for f in ("fore", "fore_plain"): (c.run / f"arms/{d}/{f}.json").exists() and _json(c, f"{d}/{f}.json", at=lambda j: [j["at"][0] + 60, j["at"][1]])
def stalk(c):
    """a small hand on a thin wrist in the same sleeve"""
    h = next(p.hand for p in arms.load(c)[0] if json.loads((c.run / f"arms/hands/{p.hand}/palm.json").read_text()).get("view") in ("palm", "back"))      # (of a hand round a cup nobody can say how long it is)
    for q in ("palm", "fingers"):
        if (c.run / f"arms/hands/{h}/{q}.json").exists(): W = json.loads((c.run / f"arms/hands/{h}/palm.json").read_text())["W"]; _json(c, f"hands/{h}/{q}.json", px=lambda j: .6 * j["px"], at=lambda j: [w + .6 * (a - w) for a, w in zip(j["at"], W)])
    _json(c, f"hands/{h}/palm.json", width=lambda j: .6 * j["width"], wrist=lambda j: .4 * j.get("wrist", .62 * j["width"]))
def blinking(c):
    """the cup two poses share fades out of the one hand and into the other"""
    from .arms_free import Free; Free.held = arms.Rig.held
def stuck_straw(c):
    """each hand keeps the straw as it leans there: when the hands change it stands otherwise from one frame to the next"""
    from .arms_free import Free; t = Free._lay
    def lay(s, h, q):
        if q == "straw" and h["lean"]: v = h["lean"][1](dict.fromkeys(h["lean"][0], 0.0)); h["lean"] = ({}, lambda p: v)
        t(s, h, q)
    Free._lay = lay
def flipped(c):
    """nobody sees the drawing of the hand that turns over"""
    from . import arms_free, arms_steps; arms_free.TURNS = .004; t = arms_steps.spread; arms_steps.spread = lambda a, b, n: (lambda L: L if n < 3 else [*L[:2], round(L[1] + .004, 4), *L[3:]])(t(a, b, n))
def conjured(c): from . import arms_comes as z; z.GROW = ((0, .95, 1, 0, 1), (.5, 1.06, 1, 0, 1), (1, 1, 1, 0, 1))      # what should grow out of her hand is there from one frame to the next, nearly whole
def in_the_open(c): from . import arms_fetch as z; z.FADE = (.31, .33)                    # the empty hand has come out from behind her when it turns into the one with the thing
def unveiled(c): from . import arms_fetch as z; z.FREE = z.OUT + .002                    # what still lies behind her when the arm comes before her is there in one frame
def ghostly(c): from .arms_comes import Comes; _kind(c).pops = Comes.pops = Comes.grows = lambda s, h: False                             # what should pop out of her hand fades in: half transparent for some frames
def limp(c):
    """no hand turns in its wrist to meet the other one: where the drawing changes it points elsewhere from one frame to the next"""
    from .arms_free import Free; t = Free._turn; Free._turn = lambda s, id, parent, at, ax, fn: t(s, id, parent, at, ax, (lambda q: {"angle": 0.0, **({"opacity": v["opacity"]} if isinstance(v := fn(q), dict) and "opacity" in v else {})}) if id.startswith("Wrist") and ("_comes" in id or "_to_" in id or "_meets" in id or "_lies" in id or id.endswith("_chain") or id.startswith("Wrist_go") and not id.endswith(("_at", "_hand"))) else fn)
def swapped(c):
    """every pose keeps the sleeve it was drawn with, as it was before: one braid follows another on the way up"""
    for p in arms.load(c)[0]:
        if p.via and not p.both: t = c.t["arms"][p.name]; t.pop("move", None); t["sleeve"] = "own"
    for t in c.t.get("things", {}).values():
        if t.get("comes") == "behind": t["comes"] = "grow"      # (only the one sleeve can fetch a thing from behind her)
def stiff_hands(c):
    """hands in steps that do not give towards each other: each is a drawing of its own, and one counts them"""
    from . import arms_steps; arms_steps.between = lambda *a: (None, None)
def two_sleeves(c):
    """the hanging sleeve does not go where the one that fades in lies: for some frames there are two"""
    from .arms_steps import Twin; t = Twin.there; Twin.there = lambda s, X, *a: t(s, X, *a) + [40.0, 0.0]
def hose(c):
    """the braid goes with the cloth wherever that is bent, round the elbow and up again"""
    from .arms_braid import Band; at = Band.at; Band.at = lambda s, q, turn, *a: at(s, q, 0.0, *a)
def horned(c): arms._behind = lambda p, R=0: None      # the cuff's side corners stay on the forearm, before the hand
def third_arm(c): t = arms.Rig._turn; arms.Rig._turn = lambda s, id, parent, at, ax, fn: t(s, id, parent, at, ax, (lambda q: 0.0) if id.startswith("Hangs") and id.endswith("_hands") else fn)      # the hanging arm stays when another hand takes over
def _lies_on(c):
    """does her arm hang on a skirt or a torso for more than a corner? Only then a cut along it can be seen"""
    if not c.t.get("arms"): return False
    q = next(s for s in c.sheets() if s.sheet == "body"); k = next(x for x in q.order if x in ("skirt", "body")); z = (rgba(q.cels / f"{k}.png")[..., 3] > 128) & (rgba(q.cels / f"arm_{_first(c).side}.png")[..., 3] > 128); px = json.loads((c.run / "body/sheet.json").read_text())["px"]; return bool(z.any()) and np.ptp(np.flatnonzero(z.any(1))) * px > .8 * json.loads((c.run / "face.json").read_text())["head"]["R"]
def arm_shaped(c):
    """what the arm hung over was never drawn under it: seen as soon as the arm goes up"""
    q = next(s for s in c.sheets() if s.sheet == "body"); k = next(x for x in q.order if x in ("skirt", "body")); a = rgba(q.cels / f"{k}.png").copy(); a[nd.binary_erosion(rgba(q.cels / f"arm_{_first(c).side}.png")[..., 3] > 128, iterations=6)] = 0; Image.fromarray(a, "RGBA").save(q.cels / f"{k}.png"); shutil.rmtree(q.cels / ".final", ignore_errors=True); finish._under = lambda cast, k, a, R: a      # (our code would draw something over such a cut; here the gate is on trial, not the code)


CELS = [(moved, ("place", "restack")), (grown, ("place", "restack")), (veiled, ("veil",)), (boxed, ("backdrop",)), (cut, ("cut",)), (hole, ("hole",)), (doubled, ("double",)), (spilled, ("spill",)), (one_eyed, ("pair",)), (ringed, ("ring",)), (framed, ("frame",)), (lost, ("restack",)), (long_nape, ("nape",)), (collar, ("chest",)), (neckline, ("chest",)), (sliced, ("finish",)), (long_brow, ("even",)), (turned_brow, ("even",)), (raised_eye, ("even",))]
RIGS = [(flat, ("turn",)), (wild, ("turn", "stretch", "fold")), (loose_back, ("travel",)), (corner, ("bend",)), (sticker, ("seat",)), (sliding, ("stand",)), (rubber, ("stand",)), (hook, ("cloth",)), (short_neck, ("bare", "gap")), (giraffe, ("neck",)), (stone, ("chest",)), (wet_box, ("aslant",)), (floating_lid, ("lid",)), (stiff, ("physics",)), (torn, ("stretch", "fold")), (open_shut, ("shut",)), (two_lashes, ("ghost lash",)), (iris_stays, ("leak",)), (crossed, ("gaze",)), (parted, ("seam",)), (wide_inside, ("ghost",)), (shifted, ("rest",)), (heavy, ("size",)), (stops_short, ("window",)), (crooked, ("even",)), (longer, ("even",)), (lifted, ("even",))]
ARMS = [(ape, ("joint",)), (giant, ("hand", "joint", "size")), (pale, ("hand",)), (stumps, ("elbow",)), (two_arms, ("switch",)), (fading, ("switch",)), (jumping, ("switch",)), (unled, ("lead",)), (taffy, ("stretch",)), (buried, ("through",)), (sliding_cup, ("grip",)), (spilling, ("grip",)), (loose_cup, ("grip",)), (popping, ("switch",)), (unpaired, ("lead",)), (third_arm, ("switch",)), (pinned, ("hole", "switch")), (kinked, ("hole", "elbow", "switch")), (cut_off, ("hole",)), (overbent, ("elbow", "bend")), (misplaced, ("rest", "switch")), (stalk, ("size",)), (blinking, ("switch",)), (stuck_straw, ("switch",)), (flipped, ("switch",)), (ghostly, ("switch",)), (straight_on, ("bend",)), (elastic, ("length",)), (spiky, ("cuff",)), (limp, ("switch",)), (swapped, ("seamless",)), (horned, ("cuff",)), (stiff_hands, ("switch",)), (two_sleeves, ("switch",)), (hose, ("fold",)), (arm_shaped, ("through",)), (conjured, ("switch",)), (in_the_open, ("switch",)), (unveiled, ("switch",))]
# what a fault needs to be one: a whole figure, something worn on the head, long hair, tails, an inside of the hair drawn in code
_holds = lambda c: any(arms.load(c)[1][p.hand].holds for p in arms.load(c)[0])
_free = lambda c: bool(c.t.get("arms")) and arms.load(c)[0][0].free
NEED = {**{f: (lambda c: bool(c.t.get("arms"))) for f, _ in ARMS}, **dict.fromkeys((sliding_cup, spilling, loose_cup, popping), _holds), **dict.fromkeys((pinned, kinked, cut_off, overbent, misplaced, stalk, limp), _free), spiky: lambda c: _free(c), horned: lambda c: any(p.cuff for p in arms.load(c)[0]), **dict.fromkeys((straight_on, elastic, swapped), lambda c: any(p.via for p in arms.load(c)[0])), **dict.fromkeys((in_the_open, unveiled), lambda c: any(t.comes == "behind" for t in arms.load(c)[2].values())), conjured: lambda c: any(t.comes == "grow" for t in arms.load(c)[2].values()), ghostly: lambda c: any(t.comes in ("pop", "grow", "behind") for t in arms.load(c)[2].values()), stumps: lambda c: bool(c.t.get("arms")) and not _free(c), blinking: lambda c: _free(c) and any(t.get("same") or t.get("is") for t in c.t.get("things", {}).values()), stuck_straw: lambda c: any(t.lean for t in arms.load(c)[2].values()) or any(p.lean for p in arms.load(c)[0]), flipped: lambda c: any(p.turn for p in arms.load(c)[0]), stiff_hands: lambda c: any(len(p.through) > 1 for p in arms.load(c)[0]), two_sleeves: lambda c: any(p.via and p.via.twins for p in arms.load(c)[0]), hose: lambda c: any(p.via and p.via.braid and p.line is not None for p in arms.load(c)[0]), unpaired: lambda c: any(p.both for p in arms.load(c)[0]), arm_shaped: _lies_on, third_arm: lambda c: bool(arms.hanging(c, arms.load(c)[1])), **dict.fromkeys((collar, neckline, stone), lambda c: bool(c.opt("bust"))), wet_box: lambda c: not c.sheets(), stops_short: lambda c: "hair_back" in c.parts and "hair_long" not in c.parts and any(p.get("rides") == "hair_back" for p in c.parts.values()), sliding: lambda c: bool(c.sheets()), rubber: lambda c: bool(c.sheets()), hook: lambda c: any(r["gate"] == "cloth" for r in json.loads((c.run / "report.json").read_text())), sticker: lambda c: any(_worn(p, k) for k, p in c.parts.items()), wide_inside: lambda c: {"hair_long", "hair_back"} <= c.parts.keys(), long_nape: lambda c: c.parts.get("hair_back", {}).get("code") and "hair_long" not in c.parts, shifted: lambda c: "hair_front" in c.parts}


def _copy(run, d):
    d = Path(d) / run.name; d.mkdir()
    for f in ("cast.toml", "master.png", "face_box.json", "tile_face.png", "order.json", "mouth_up.png", "mouth_low.png", "mouth_line.png", "tint.png"):
        if (run / f).exists(): shutil.copy(run / f, d / f)
    for f in ("whole.json", "whole.png", "face.json"):
        if (run / f).exists(): shutil.copy(run / f, d / f)
    if (run / "arms").exists(): shutil.copytree(run / "arms", d / "arms")
    for f in ("body", "legs", "back"):
        if (run / f / "cels").exists(): shutil.copytree(run / f, d / f, ignore=shutil.ignore_patterns("cache", "tries"))
    shutil.copytree(run / "cels", d / "cels", ignore=shutil.ignore_patterns(".final")); return Cast(d)      # the finished ones are made again, by the code under test


def _worn(p, k): return k not in gates.STANDARD and k != "glasses" and not p.get("derived") and p.get("on") != "body" and (p.get("shape") or not (p.get("rides") or "depth" in p))


def _num(v): return float(max(v)) if isinstance(v, (list, tuple)) and v else float(v) if isinstance(v, (int, float)) else 0.0


def _one(job):
    run, kind, i = job; fn, want = dict(cel=CELS, rig=RIGS, arm=ARMS)[kind][i]
    with tempfile.TemporaryDirectory() as t:
        c = _copy(Path(run), t); R = gates.Report(); f0 = json.loads((Path(run) / "face.json").read_text())
        if kind == "cel":
            fn(c)
            if fn is cut: finish._under = lambda cast, k, a, R: a                       # (our code mends such a cut; here the gate is on trial, not the code)
            try: f = face.measure(c)
            except BaseException: f = None                                              # noqa: BLE001
            gates.check_cels(c, R, f)
            gates.check_chest(Cast(c.run), R, f or f0)
        elif kind == "arm":
            fn(c); rig.build(c, f0, c.run / "model")
            gates_arms.check(c, next((c.run / "model/export").glob("*.model3.json")), json.loads((c.run / "model/parts.json").read_text()), f0, R)
        else: fn(); rig.build(c, f0, c.run / "model"); gates_model.check_model(c, f0, R)
        return fn.__name__, want, [(r["gate"], r["part"], _num(r["value"])) for r in R.bad()]


def run(cast, workers=5, only=()):
    base = gates.Report(); f = face.measure(cast); C = gates.check_cels(cast, base, f); gates.check_chest(cast, base, f); gates_model.check_model(cast, f, base, C); healthy = {(r["gate"], r["part"]): _num(r["value"]) for r in base.bad()}; jobs = [(str(cast.run), kind, i) for kind, L in (("cel", CELS), ("rig", RIGS), ("arm", ARMS)) for i, (fault, _) in enumerate(L) if NEED.get(fault, lambda c: True)(cast) and (not only or fault.__name__ in only)]; out = []
    with ProcessPoolExecutor(workers, max_tasks_per_child=1) as ex:                        # a fresh process for each: a fault of the rig is a patch to the code, and it must not live on in the next one
        for name, want, bad in ex.map(_one, jobs):
            new = [(g, k) for g, k, v in bad if (g, k) not in healthy or v > 1.4 * healthy[g, k]]      # or fails far worse than it did
            hit = sorted({g for g, _ in new if g in want}); out.append(dict(fault=name, meant=list(want), caught_by=hit, also=sorted({g for g, _ in new} - set(want)), ok=bool(hit))); print(f"  {'caught' if hit else 'MISSED'}  {name:13} by {', '.join(hit) or '-':18} (meant: {', '.join(want)}; also: {', '.join(out[-1]['also']) or '-'})", flush=True)
    n = sum(o["ok"] for o in out); (cast.run / "sabotage.json").write_text(json.dumps(dict(healthy_failures=sorted(healthy), faults=out), indent=1)); print(f"  {n}/{len(out)} faults caught; on the healthy character {len(healthy)} gates fail"); return n == len(out)
