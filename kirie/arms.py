"""Arms in other poses, hands to change, things to hold: their files and their rig.

The files are a contract between whoever draws them (an image model, a language model, a hand) and the rig, which reads nothing else (docs/CAST.md "Arms in other poses"):
    runs/NAME/arms/POSE/{upper,fore}.png      upper.json: S, E    fore.json: E, W
    runs/NAME/arms/hands/HAND/{palm,fingers}.png      palm.json: W, dir, width, side, and for a hand that holds something grip, axis
    runs/NAME/arms/things/THING.png      THING.json: grip, axis      THING_swing.png, .json: root, what hangs from it
    runs/NAME/arms/hang_r/{upper,fore}.png, hands/own_r/palm.png      the arm as it hangs without its hand, and that hand: only if the hanging hand can change
A pose for both arms has the files of her right arm; the left one is their mirror image, unless POSE/upper_l.png and fore_l.png are there.
Every json has `at` and `px`: where its picture's corner lies, how large one of its pixels is, in master pixels. Joints are master pixels too. A hand and a thing may lie anywhere: they are laid on by their joints.

The rig is a chain of rotations, nothing in it bends (upper arm and forearm can be seen shorter or longer, `pull`):  root (where the shoulder goes) > at S > upper arm > at E > forearm > at W > one branch for each hand > palm, thing, fingers.
Angles about one joint add up, so each cause has a small rotation of its own: the switch, the hand that is led, the angles by hand, the swing. An opacity on a rotation goes down the chain (moc3 4.2, Cubism Core agrees): switching is a matter of those too.

A switch. The arm as it hangs lies behind the torso and is one soft mesh: it can not carry its hand up before her. So a copy of it, cut at the elbow, takes its place as soon as a pose begins to come (WAKE; at that moment the two are one picture) and turns
a good half of the way (HUB); in the middle the drawn pose takes over from the copy and does the rest. When she goes from one pose straight to another, both come to the place half way between their hubs: no jump there either.

What both hands hold hangs on none of them: it goes with her chest, the hands are one piece with it, and both arms reach for their hand (`_both`). So nothing can slide.

A hand that holds something and changes: the arm dips towards its hub and comes back (DIP), and what it held fades on the way down, so nothing disappears from one frame to the next."""
import json
from dataclasses import dataclass, field, replace
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from scipy.optimize import minimize
from .pose import ss

WAKE = .02                                                                              # from here on the copy stands for the hanging arm. Not at 0: what a program leaves behind of a faded expression is no pose
ON = (0, .499, .5, .501, 1)                                                             # the step. At .5 both are there, whole: two half transparent arms would let the torso shine through in that one frame
HUB = .6                                                                                # how far of the way the copy carries the arm: with more the hand that comes, and what it holds, appears nearly upright; with less the arm that goes has less to do
DIP, FADE, DROP = .55, .34, 1.15                                                           # a hand with something in it changes: how far the arm dips on its way to the hub; over how much of the way the thing goes; how far below its place, in half face widths, a thing for two hands is taken up
FLICK = 15.0                                                                            # degrees the wrist turns while a hand changes
OVER = ("body", "hair", "head")
PIECES = ("palm", "turn", "thing", "straw", "front", "swing", "fingers")                  # what a hand and what it holds are made of, back to front
POP = ((0, .9), (.18, 1.03), (.34, 1.06), (.55, 1.02), (.8, 1), (1, 1))                  # how large a thing is that pops into the hand, from the moment the pose's own drawing is there to the end of the switch: nearly whole at once, a little too large, settled


class Bad(ValueError): pass


@dataclass
class Pic:
    a: np.ndarray; box: tuple; j: dict


@dataclass
class Hand:
    name: str; palm: Pic; fingers: Pic | None; W: np.ndarray; dir: np.ndarray; width: float; side: str; grip: np.ndarray | None; axis: np.ndarray | None; holds: str | None; marks: dict = field(default_factory=dict)


@dataclass
class Thing:
    name: str; pic: Pic; grip: np.ndarray; axis: np.ndarray; upright: float; swing: Pic | None = None; hang: dict = field(default_factory=dict); same: str | None = None; comes: str | None = None; straw: Pic | None = None; front: Pic | None = None; lean: float = 0.0; picture: str = ""; rises: float | None = None


@dataclass
class Pose:
    name: str; side: str; upper: Pic; fore: Pic; S: np.ndarray; E: np.ndarray; W: np.ndarray; hand: str; over: str; depth: tuple; reach: tuple; way: str | None; hands: list = field(default_factory=list); both: bool = False; lay: object = None; cuff: Pic | None = None; free: bool = False; via: object = None; via_name: str | None = None; turn: str | None = None; sleeve: str | None = None; through: list = field(default_factory=list); twins: dict | None = None; lean: float | None = None; move: tuple | None = None; braid: object = None; line: object = None; shade: tuple = (None, None); wide: float = .66      # (wide: over how much of the bone the upper arm gives when it is seen longer or shorter)
    key = property(lambda s: s.name + "_l" if s.both and s.side == "l" else s.name)


def _pic(f, need=()):
    f = Path(f)
    for q in (f, f.with_suffix(".json")):
        if not q.exists(): raise Bad(f"arms: {q} is missing")
    j = json.loads(f.with_suffix(".json").read_text())
    if miss := [k for k in ("at", "px", *need) if k not in j]: raise Bad(f"arms: {f.with_suffix('.json')} does not say {', '.join(miss)}")
    a = np.asarray(Image.open(f).convert("RGBA")).copy(); a[a[..., 3] < 3] = 0
    if not (a[..., 3] > 128).any(): raise Bad(f"arms: {f} is empty")
    return Pic(a, (float(j["at"][0]), float(j["at"][1]), float(j["px"])), j)


def _reach(r, n):
    """[sideways, up and down] or [out, in, up, down]"""
    if len(r) not in (2, 4): raise Bad(f"[arms.{n}] reach: two numbers or four")
    return tuple(float(v) for v in (r if len(r) == 4 else (r[0], r[0], r[1], r[1])))


def _unit(v): v = np.array(v, float); return v / np.hypot(*v)


def load(cast):
    """-> (poses in the order of the character file, hands, things), all empty without [arms]"""
    T = cast.t; d = cast.run / "arms"; poses, hands, things = [], {}, {}
    if not T.get("arms"): return poses, hands, things
    for n, t in T.get("things", {}).items():
        m = t.get("is") or n; f = lambda k, need=(): _pic(d / "things" / f"{m}_{k}.png", need) if (d / "things" / f"{m}_{k}.png").exists() else None
        if m not in T["things"] or T["things"][m].get("is"): raise Bad(f"[things.{n}] is = {m!r}: that is no thing with a picture of its own")
        p = _pic(d / "things" / f"{m}.png", ("grip", "axis")); things[n] = Thing(n, p, np.array(p.j["grip"], float), _unit(p.j["axis"]), float(t.get("upright", 0)), _pic(d / "things" / f"{m}_swing.png", ("root",)) if t.get("swing") else None, t.get("swing") or {}, t.get("is") or t.get("same"), t.get("comes") or T["things"][m].get("comes"), f("straw", ("foot", "tip")), f("front"), picture=m, rises=t.get("rises", T["things"][m].get("rises")))
        if things[n].straw: things[n].lean = float(t["lean"]) if "lean" in t else _leans(things[n], d / "things" / f"{n}.json") if m != n else 0.0
    for n, t in things.items():
        if t.comes not in (None, "pop", "fade", "grow", "behind"): raise Bad(f"[things.{n}] comes = {t.comes!r}: \"grow\", \"behind\", \"pop\" or \"fade\"")
    for n, t in T.get("hands", {}).items():
        q = d / "hands" / n; holds = t.get("holds"); p = _pic(q / "palm.png", ("W", "dir", "width", *(("grip", "axis") if holds else ())))
        if holds and holds not in things: raise Bad(f"[hands.{n}] holds {holds!r}, and there is no [things.{holds}]")
        hands[n] = Hand(n, p, _pic(q / "fingers.png") if (q / "fingers.png").exists() else None, np.array(p.j["W"], float), _unit(p.j["dir"]), float(p.j["width"]), p.j.get("side", t.get("side", "r")), np.array(p.j["grip"], float) if holds else None, _unit(p.j["axis"]) if holds else None, holds, json.loads(f.read_text()) if (f := q / "marks.json").exists() else {})
    turns = {h for t in T["arms"].values() for h in steps(t)}
    for n, t in T["arms"].items():
        s = t.get("side", "r")
        if (h := t.get("turn")) and (h not in hands or hands[h].holds or s == "both" or T["hands"].get(t.get("hand"), {}).get("holds")): raise Bad(f"[arms.{n}] turn = {h!r}: a hand of [hands] that holds nothing, for a pose of one arm that holds nothing")
        for q, k in (("through", "l" if s == "l" else "r"), ("through_l", "l")):           # (a pose of both arms has a list for each hand)
            for h in t.get(q, []):
                if h not in hands or hands[h].holds or hands[h].side != k or q == "through_l" and s != "both": raise Bad(f"[arms.{n}] {q}: {h!r} has to be a hand of [hands] that holds nothing, side = {k!r}" + (", and the pose one of both arms" if q == "through_l" else ""))
        if s not in ("r", "l", "both"): raise Bad(f"[arms.{n}] side = {s!r}: \"r\", \"l\" or \"both\"")
        if "move" in t and (s == "both" or t.get("sleeve") == "own" or t.get("via", "mid" if "mid" in T["arms"] else None) in (None, "") or len(t["move"]) != 2): raise Bad(f"[arms.{n}] move = [right, up] in half face widths: only for a pose of one arm that has the sleeve of the drawing between")
        if (h := t.get("hand")) not in hands: raise Bad(f"[arms.{n}] hand = {h!r}, and there is no [hands.{h}]")
        if (o := t.get("over", "hair")) not in OVER: raise Bad(f"[arms.{n}] over = {o!r}: one of {', '.join(OVER)}")
        if t.get("way") not in (None, "in", "out"): raise Bad(f"[arms.{n}] way: \"in\" or \"out\"")
        if t.get("sleeve") not in (None, "own"): raise Bad(f"[arms.{n}] sleeve = {t['sleeve']!r}: \"own\", or leave it out")
        u, f = _pic(d / n / "upper.png", ("S", "E")), _pic(d / n / "fore.png", ("E", "W")); rest = tuple(t.get("depth", (0.0, .35, .8))), _reach(t.get("reach", (.4, .4)), n), t.get("way")
        if s == "both" and not (hands[h].holds and things[hands[h].holds].upright): raise Bad(f"[arms.{n}] side = \"both\": its hand {h!r} has to hold a thing with upright = 1")
        if s == "both": x = float(hands[h].grip[0] + f.j["W"][0] - hands[h].W[0]); g = [_pic(d / n / f"{k}_l.png", q) if (d / n / f"{k}_l.png").exists() else _mirror(p, x) for k, p, q in (("upper", u, ("S", "E")), ("fore", f, ("E", "W")))]
        hl = t.get("hand_l", h) if s == "both" else h
        if hl not in hands: raise Bad(f"[arms.{n}] hand_l = {hl!r}, and there is no [hands.{hl}]")
        for s_, u, f in ((s, u, f),) if s != "both" else (("r", u, f), ("l", *g)):
            E = np.array(f.j["E"], float)
            if np.hypot(*(E - u.j["E"])) > 3: raise Bad(f"arms/{n}: upper arm and forearm do not name the same elbow")
            poses.append(Pose(n, s_, u, f, np.array(u.j["S"], float), E, np.array(f.j["W"], float), h if s_ == "r" or s != "both" else hl, o, *rest, [h if s_ == "r" or s != "both" else hl] + ([] if s == "both" else [k for k in t.get("hands", [k for k in hands if k != h and not _two(T, k) and k not in turns]) if k != h]), s == "both", cuff=next((_pic(c) if k else _mirror(_pic(c), x) for k, c in ((1, d / n / ("cuff_l.png" if s == "both" and s_ == "l" else "cuff.png")), *(((0, d / n / "cuff.png"),) if s == "both" and s_ == "l" and not (d / n / "fore_l.png").exists() else ())) if c.exists()), None), free=bool(f.j.get("free") and u.j.get("free")), turn=t.get("turn") or next((k for k in steps(t) if T["hands"][k].get("view") == "edge"), None), sleeve=t.get("sleeve"), through=list(t.get("through_l" if s == "both" and s_ == "l" else "through", [])), twins=json.loads(f.read_text()) if (f := d / n / "twins.json").exists() else None, lean=t.get("lean"), move=t.get("move")))
    for t in things.values(): t.comes = t.comes or ("pop" if any(p.free for p in poses) else "fade")      # (figures with a round joint were made with the fade, and stay as they are)
    names = {n: t.get("via", "mid" if "mid" in T["arms"] and n != "mid" else None) or None for n, t in T["arms"].items()}; mids = {p.name: p for p in poses if p.name in names.values()}
    for p in (poses := [p for p in poses if p.name not in mids]):
        if (v := names[p.name]) and v not in mids: raise Bad(f"[arms.{p.name}] via = {v!r}, and there is no [arms.{v}]")
        if v and not (p.free and mids[v].free): raise Bad(f"[arms.{p.name}] via = {v!r}: only for arms without a round joint")
        if v: p.via, p.via_name = _side(mids[v], p, d / v), v
        if p.turn and not p.free: raise Bad(f"[arms.{p.name}] turn: only for arms without a round joint")
    from . import arms_braid
    for p in poses:                                                                        # (its braid, where the drawing between has it apart)
        t = "_l" if p.via and p.side != mids[p.via_name].side else ""
        if p.via and (B := arms_braid.load(d / p.via_name, t)) and (not p.both or all(arms_braid.load(d / p.via_name, s) and (d / p.name / f"braid{s}.json").exists() for s in ("", "_l"))): z = replace(p.via, upper=B.upper, fore=B.fore); _inked(z); _behind(z); B.upper, B.fore = z.upper, z.fore; p.via.braid, p.line, p.shade = B, arms_braid.line(d / p.name / f"fore{t}.png"), arms_braid.pair(d / p.name, "shade", t)
    for p in [*poses, *(p.via for p in poses if p.via)]: p.free and (_inked(p), _behind(p))
    if any(p.free for p in poses): hands = {n: _tuck(h) for n, h in hands.items()}
    return sorted(poses, key=lambda p: p.both), hands, things                              # (of two poses that are on the later one is seen: one for both arms goes before all others)


def steps(t):
    """the hands on the way into a pose, in order: `through = ["a", "b"]`; `turn = "a"` is the short form for one; `through_l` those of her left hand, where the pose is one of both arms"""
    return [*(t.get("through") or ([t["turn"]] if t.get("turn") else [])), *t.get("through_l", [])]


def _leans(t, f):
    """a thing that is another one's picture: how its straw leans in its own drawing, against that picture's"""
    if not f.exists() or "straw" not in (j := json.loads(f.read_text())): return 0.0
    a = lambda foot, tip, axis: ang(np.subtract(tip, foot)) - ang(axis); return wrap(a(*j["straw"][:2], j["axis"]) - a(t.straw.j["foot"], t.straw.j["tip"], t.axis))


def _two(T, hand): return any(t.get("side") == "both" and hand in (t.get("hand"), t.get("hand_l")) for t in T.get("arms", {}).values())


def _side(m, p, d=None):
    """the drawing between hanging and posed, for the arm of p: of the other arm it is the mirror image, or what lies beside it in its folder d as `.._l` (easel_twins.py --left)"""
    if m.side == p.side: return replace(m, name=f"{p.name}_via", hands=[m.hand], over=p.over)
    if d and p.side == "l" and all((d / f"{k}_l.png").exists() for k in ("upper", "fore", "cuff")): u, f, c = _pic(d / "upper_l.png", ("S", "E")), _pic(d / "fore_l.png", ("E", "W")), _pic(d / "cuff_l.png"); return replace(m, name=f"{p.name}_via", side="l", upper=u, fore=f, cuff=c, twins=json.loads((d / "twins_l.json").read_text()) if (d / "twins_l.json").exists() else None, S=np.array(u.j["S"], float), E=np.array(f.j["E"], float), W=np.array(f.j["W"], float), hands=[m.hand], over=p.over)
    x = float(m.S[0] + p.S[0]) / 2; u, f, c = (_mirror(q, x) if q else None for q in (m.upper, m.fore, m.cuff)); return replace(m, name=f"{p.name}_via", side=p.side, upper=u, fore=f, cuff=c, twins=None, S=np.array(u.j["S"], float), E=np.array(f.j["E"], float), W=np.array(f.j["W"], float), hands=[m.hand], over=p.over)


def _inked(p):
    """the upper arm goes on under the forearm, where the drawing had no edge to show: when the arm opens that edge is seen, and wants its ink like every other"""
    p.upper = Pic(_edge_ink(p.upper.a.copy(), .8 * ink_width(p.fore.a) * p.fore.box[2] / p.upper.box[2]), p.upper.box, p.upper.j)


def _edge_ink(a, w, where=None):
    """a line of this width along every edge of a cel that has none (where: only there)"""
    al = a[..., 3] > 128; d = nd.distance_transform_edt(np.pad(al, 1))[1:-1, 1:-1]; rgb = a[..., :3].astype(float); lum = rgb @ [.3, .59, .11]; ink = np.percentile(rgb[al], 1, 0); dark = nd.binary_dilation(al & (lum < 45) & (d < 1.6 * w), iterations=2); edge = al & ~dark if where is None else al & ~dark & where; k = np.clip(w - d + .5, 0, 1)[..., None] * edge[..., None]; a[..., :3] = (rgb * (1 - k) + ink * k).round(); return a


def _tuck(h):
    """what of a wrist lies inside the cuff ends round about the joint: a hand that turns there never shows a corner beside the rim"""
    a = h.palm.a.copy(); x, y, q = h.palm.box; yy, xx = np.nonzero(a[..., 3] > 0); X = np.c_[xx, yy] * q + [x, y] - h.W; t, s = X @ h.dir, X @ np.array([-h.dir[1], h.dir[0]]); near = np.abs(t) < 12
    if near.sum() < 20: return h
    lo, hi = s[near].min(), s[near].max(); r = (hi - lo) / 2; out = (t < 0) & (np.hypot(t, s - (lo + hi) / 2) > r); a[yy[out], xx[out]] = 0
    k = np.hypot(t, s - (lo + hi) / 2) < 1.12 * r; near = np.zeros(a.shape[:2], bool); near[yy[k & (t < .35 * r)], xx[k & (t < .35 * r)]] = True; a = _edge_ink(a, ink_width(h.palm.a), near)      # (and has a line there: it may be seen against her own skin)
    return replace(h, palm=Pic(a, h.palm.box, h.palm.j))


def horns(m, W, v, steep=45.0):
    """where a cuff goes round from its near rim to the far one. m: the mask of a forearm with the near rim, W: the wrist, v: the forearm's direction, all in the mask's own pixels. The near rim runs from one end of the opening to the other; an end is where it has turned to run along the arm. What of the cloth lies past it is a horn
    -> polygons, at most one on either side: each begins with the two ends of the cut, the rim's end and the place nearest to it on the outside, no further along the arm than the rim's end"""
    L = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    if not L: return []
    C = max(L, key=cv2.contourArea)[:, 0].astype(float); side = np.array([-v[1], v[0]]); X = C - W; t, n = X @ v, X @ side; z = np.abs(n) < 4
    if len(C) < 60 or not z.any(): return []
    u = np.arange(-1500, 1500); g = np.round(W + (t[z].max() - .12 * np.ptp(n)) * v + u[:, None] * side).astype(int); ok = (g >= 0).all(1) & (g[:, 0] < m.shape[1]) & (g[:, 1] < m.shape[0]); on = np.zeros(len(u), bool); on[ok] = m[g[ok, 1], g[ok, 0]]; lab, _ = nd.label(on); r = max(8.0, (lab == lab[1500]).sum() / 2 if lab[1500] else 0.0); near = np.abs(n) < .15 * r      # (half the cuff's width, a little below its rim)
    i0 = int(np.flatnonzero(near)[t[near].argmax()]); far = int(3.2 * r); G = np.stack([nd.gaussian_filter1d(c, max(1.0, .035 * r), mode="wrap") for c in C.T], 1); o = []
    for d in (1, -1):
        I = (i0 + d * np.arange(min(far, len(C) // 2))) % len(C); g = G[I]; D = np.gradient(g, axis=0); out = np.sign(np.median((D @ np.array([-v[1], v[0]]))[:max(5, int(.3 * r))])) or 1.0; a = np.degrees(np.arctan2(np.abs(D @ v) * np.sign(D @ v), out * (D @ np.array([-v[1], v[0]])))); side = out * n[I]; up = np.flatnonzero((a > steep) & (side > .35 * r))
        if not len(up) or side[up[0]] < .35 * r: continue
        k = int(up[0]); top = k + int(t[I][k:k + int(1.3 * r)].argmax())                    # (the horn's tip)
        if t[I][top] - t[I][k] < .06 * r: continue
        J = np.arange(top + 1, min(len(I), top + int(1.6 * r))); J = J[np.abs(t[I][J] - t[I][k] + .2 * r) < .3 * r]
        if not len(J): continue
        e = int(J[np.hypot(*(C[I][J] - C[I][k]).T).argmin()]); q = C[I][k:e + 1]; o.append(np.r_[q[:1], q[::-1]])
    return o


def _behind(p, R=6):
    """the cuff's side corners belong behind the hand: they go from the forearm's picture to that of the cuff's inside, which gets a little of what lies this side of the cut as well, so that no gap shows"""
    f = p.fore; x, y, q = f.box; H = horns(f.a[..., 3] > 128, (p.W - [x, y]) / q, _unit(p.W - p.E))
    if not H: return
    m = np.zeros(f.a.shape[:2], np.uint8); [cv2.fillPoly(m, [h.round().astype(np.int32)], 1) for h in H]; m = m > 0; al = f.a[..., 3] > 0; near = nd.distance_transform_edt(~m); m |= al & (near < 3) & ~(f.a[..., 3] > 128); lap = al & (near < max(2, round(R * 3 / q))); a = f.a.copy(); a[m] = 0; b = f.a.copy(); b[~(m | lap)] = 0; c = p.cuff      # (the soft edge of the outline goes along)
    if c: x0, y0, x1, y1 = min(x, c.box[0]), min(y, c.box[1]), max(x + q * al.shape[1], c.box[0] + c.box[2] * c.a.shape[1]), max(y + q * al.shape[0], c.box[1] + c.box[2] * c.a.shape[0])
    else: x0, y0, x1, y1 = x, y, x + q * al.shape[1], y + q * al.shape[0]
    size = int(np.ceil((x1 - x0) / q)), int(np.ceil((y1 - y0) / q)); put = lambda g, bx: cv2.warpAffine(np.dstack([g[..., :3] * (g[..., 3:] / 255.), g[..., 3]]).astype(np.float32), np.float32([[bx[2] / q, 0, (bx[0] - x0) / q], [0, bx[2] / q, (bx[1] - y0) / q]]), size, flags=cv2.INTER_LINEAR); hi = put(b, f.box); lo = put(c.a, c.box) if c else np.zeros_like(hi); z = hi + lo * (1 - hi[..., 3:] / 255); z[..., :3] /= np.maximum(z[..., 3:], 1e-3) / 255; z = z.round().clip(0, 255).astype(np.uint8); ys, xs = np.nonzero(z[..., 3]); z = z[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    p.fore, p.cuff = Pic(a, f.box, f.j), Pic(z, (x0 + q * float(xs.min()), y0 + q * float(ys.min()), q), c.j if c else f.j)


def _mirror(p, x):
    """a picture and its joints, turned over at the line x"""
    X, Y, q = p.box; w = p.a.shape[1] * q; j = {k: [2 * x - v[0], v[1]] if k in ("S", "E", "W") else v for k, v in p.j.items()}; return Pic(p.a[:, ::-1].copy(), (2 * x - X - w, Y, q), j)


def hanging(cast, hands):
    """sides whose hanging hand can change ([body.arm_r] hands = [..]) -> {side: Pose}, with the joints of its files"""
    o = {}; d = cast.run / "arms"
    for s in "rl":
        L = (cast.t.get("body", {}).get(f"arm_{s}") or {}).get("hands")
        if not L: continue
        if miss := [h for h in L if h not in hands or hands[h].holds]: raise Bad(f"[body.arm_{s}] hands: {miss[0]!r} is no hand of [hands] that holds nothing")
        n = f"hang_{s}"; u, f = _pic(d / n / "upper.png", ("S", "E")), _pic(d / n / "fore.png", ("E", "W")); p = _pic(d / f"hands/own_{s}/palm.png", ("W", "dir", "width")); hands[f"own_{s}"] = Hand(f"own_{s}", p, None, np.array(p.j["W"], float), _unit(p.j["dir"]), float(p.j["width"]), s, None, None, None); o[s] = Pose(n, s, u, f, np.array(u.j["S"], float), np.array(f.j["E"], float), np.array(f.j["W"], float), f"own_{s}", "body", (0, 0, 0), (0, 0, 0, 0), None, [f"own_{s}", *L], cuff=_pic(d / n / "cuff.png") if (d / n / "cuff.png").exists() else None)
        if o[s].cuff: _behind(o[s])
    return o


# -- cutting one arm at its elbow ----------------------------------------------------------------------------------
def cut(a, box, S, E, W, lw=None, flat=False):
    """one drawn arm (S, E, W in master pixels) -> its upper arm and its forearm, with a joint that is round at every angle. Both end in the same circle about the elbow. The upper arm's end has the ink; the forearm, which lies over it, ends inside that ink, without a line and softly.
    So the ink shows just as far as the elbow opens, and is covered everywhere else -> (upper, fore, the elbow moved to where the arm is waisted and to its middle, the circle's radius in master pixels). flat: a drawing in flat colours, where a soft end would be a smudge: a clean one"""
    q = box[2]; e = (np.asarray(E, float) - box[:2]) / q; m = _unit(_unit(np.subtract(E, S)) + _unit(np.subtract(W, E))); al = a[..., 3] > 128; yy, xx = np.mgrid[:a.shape[0], :a.shape[1]]; long = np.hypot(*np.subtract(W, S)) / q; best = None
    for s in np.linspace(-.12, .12, 25) * long:                                           # a sleeve has folds: the cut goes where it is waisted, or the circle looks out beside it. No further than an eighth of the arm from the elbow that was named
        c = e + s * m; u = np.arange(-.5 * long, .5 * long); g = c + u[:, None] * [-m[1], m[0]]; on = nd.map_coordinates(al.astype(np.uint8), g[:, ::-1].T, order=0) > 0; k = len(u) // 2
        if not on[k - 4:k + 5].any(): continue
        lab, _ = nd.label(on); on = lab == lab[k - 4:k + 5].max(); lo, hi = u[on].min(), u[on].max(); c = c + (lo + hi) / 2 * np.array([-m[1], m[0]]); r = (hi - lo) / 2 + .5; x0, y0, x1, y1 = (int(v) for v in (*np.maximum(c - r - 2, 0), *(c + r + 3))); w = (slice(y0, y1), slice(x0, x1)); d = np.hypot(xx[w] - c[0], yy[w] - c[1]); bad = ((d < r) & ~al[w]).sum() / (np.pi * r * r) + .15 * (s / (.12 * long)) ** 2 * .05
        if best is None or bad < best[0]: best = bad, c, r
    if best is None: raise Bad("arms: the elbow does not lie on the arm")
    _, e, r = best; X, Y = xx - e[0], yy - e[1]; t = X * m[0] + Y * m[1]; v = -X * m[1] + Y * m[0]; d = np.hypot(X, Y); lw = (lw or ink_width(a)) if not lw else lw / q; core = nd.binary_erosion(al, iterations=max(1, int(1.7 * lw))); i = nd.distance_transform_edt(~core, return_distances=False, return_indices=True); plain = np.where(core[..., None], a, a[i[0], i[1]]); plain[..., 3] = 255      # its cloth without its outline, going on beyond it
    ink = a[al][:, :3].astype(float); ink = np.percentile(ink, 2, 0); near = np.abs(v) < 1.6 * r                                                         # (the disc is the elbow's, not that of a hem that hangs beside it)
    up = a.copy(); up[(t > 0)] = 0; disc = np.clip(r - d + .5, 0, 1) * (t > 0); ring = np.clip(d - (r - lw) + .5, 0, 1)[..., None]; c = plain[..., :3] * (1 - ring) + ink * ring; z = disc > 0; up[z] = np.dstack([c, 255 * disc]).round().clip(0, 255).astype(np.uint8)[z]
    fo = a.copy(); fo[t < 0] = 0; soft = ss(r - 1.1 * lw, (.90 if flat else .55) * r - (1.1 * lw if flat else 0), d) * (t < 0); z = (soft > 0) & near; fo[z] = np.dstack([plain[..., :3].astype(float), 255 * soft]).round().clip(0, 255).astype(np.uint8)[z]; return up, fo, e * q + box[:2], r * q


def ink_width(a):
    """the outline's width in this picture's own pixels: how far in from the edge it is dark"""
    al = np.pad(a[..., 3] > 128, 1); lum = np.pad(a[..., :3].astype(float) @ [.3, .59, .11], 1); d = nd.distance_transform_edt(al); top = np.median(lum[al]); ink = np.percentile(lum[al], 2); w = [float((lum[(d > k - 1) & (d <= k)] < ink + .15 * (top - ink)).mean()) if ((d > k - 1) & (d <= k)).any() else 0.0 for k in range(1, 61)]; return float(max(1.0, sum(w)))


def skin(a):
    """the lit skin of a hand: the commonest light colour"""
    p = a[a[..., 3] > 250][:, :3].astype(int); p = p[p.min(1) > 100]
    if len(p) < 50: return np.zeros(3)
    k = p // 8; u, n = np.unique(k, axis=0, return_counts=True); return np.median(p[np.abs(k - u[n.argmax()]).max(1) <= 1], 0)


def tones(a, share=.08):
    """the light colours that make up a hand: a palm turned up lies in its own shade for the most part, and is her skin all the same"""
    p = a[a[..., 3] > 250][:, :3].astype(int); p = p[p.min(1) > 100]
    if len(p) < 50: return np.zeros((1, 3))
    u, i, n = np.unique(p // 8, axis=0, return_inverse=True, return_counts=True); i = i.ravel(); return np.array([np.median(p[i == k], 0) for k in np.flatnonzero(n > share * len(p))] or [skin(a)])


# -- geometry ------------------------------------------------------------------------------------------------------
def ang(v): return float(np.degrees(np.arctan2(v[1], v[0])))
def wrap(a): return (a + 180) % 360 - 180
def rot(P, deg): a = np.radians(deg); P = np.asarray(P, float); return np.stack([P[..., 0] * np.cos(a) - P[..., 1] * np.sin(a), P[..., 0] * np.sin(a) + P[..., 1] * np.cos(a)], -1)      # + is clockwise on the picture, as in a rotation deformer


def lead(S, E, W, T, long, wrist=None):
    """the hand goes from W to T -> degrees at the shoulder, degrees at the elbow, and how long upper arm and forearm are then, as shares of what is drawn. An arm that comes up before her does not turn like the hands of a clock: the elbow comes forward, so its upper arm is seen shorter and
    the forearm longer. Of all elbows that reach T this is the one that turns and stretches least. long: the hanging arm's bones; nothing is ever seen longer than they are. wrist: the hand does not turn with the forearm (it is one piece with what both hold), so the forearm keeps its direction as well as it can, to so many degrees, and the elbow goes up instead"""
    a, b = np.hypot(*(E - S)), np.hypot(*(W - E)); w = np.array([25.0 if wrist is None else 60.0, .30, .16]); top = np.log([max(1.06 * long[0] / a, 1.0), max(1.06 * long[1] / b, 1.0)])
    def off(e): v, u = e - S, T - e; return np.array([wrap(ang(v) - ang(E - S)), np.log(max(np.hypot(*v), 1) / a), np.log(max(np.hypot(*u), 1) / b)])
    def cost(e): q = off(e); return ((q / w) ** 2).sum() + (0 if wrist is None else (wrap(ang(T - e) - ang(W - E)) / wrist) ** 2) + 900 * (np.clip(q[1:] - top, 0, None) ** 2).sum() + 900 * (np.clip(np.log([.62, .72]) - q[1:], 0, None) ** 2).sum()
    e = minimize(cost, E + .3 * (T - W), method="Nelder-Mead", options=dict(xatol=.05, fatol=1e-9, maxiter=900)).x; q = off(e); return q[0], wrap(ang(T - e) - ang(W - E) - q[0]), float(np.exp(q[1])), float(np.exp(q[2]))


def fold(S, E, W, T):
    """two stiff bones reach T, the elbow on the side it is on -> degrees at the shoulder, degrees at the elbow"""
    a, b = np.hypot(*(E - S)), np.hypot(*(W - E)); d = T - S; r = float(np.clip(np.hypot(*d), abs(a - b) + 1, a + b - 1)); c = np.degrees(np.arccos(np.clip((a * a + r * r - b * b) / (2 * a * r), -1, 1))); q = np.sign((W - S)[0] * (E - S)[1] - (W - S)[1] * (E - S)[0]) or 1; e = S + a * np.array([np.cos(np.radians(ang(d) + q * c)), np.sin(np.radians(ang(d) + q * c))]); s = wrap(ang(e - S) - ang(E - S)); return s, wrap(ang(S + d / np.hypot(*d) * r - e) - ang(W - E) - s)


def pull(V, A, B, k, lo=.12, wide=.66):
    """a stiff piece on the bone A > B seen longer or shorter: only its middle gives, both joints keep their shape"""
    L = np.hypot(*(B - A)); u = (B - A) / L; return V + np.outer((k - 1) * L * np.clip(((V - A) @ u / L - lo) / wide, 0, 1), u)


def sides(p, A, B, n=41):
    """how far a sleeve reaches from the bone A > B on either side of it, at n places along it, in master pixels: the run of paint the bone lies in"""
    a, (x, y, q) = p.a[..., 3] > 128, p.box; v = _unit(B - A); nrm = np.array([-v[1], v[0]]); u = np.arange(0, 900, 4.0); o = np.zeros((n, 2))
    for i, t in enumerate(np.linspace(0, 1, n)):
        for k, sg in enumerate((-1, 1)): c = ((A + t * (B - A) + sg * u[:, None] * nrm - [x, y]) / q).astype(int); ok = (c >= 0).all(1) & (c[:, 0] < a.shape[1]) & (c[:, 1] < a.shape[0]); on = np.zeros(len(u), bool); on[ok] = a[c[ok, 1], c[ok, 0]]; o[i, k] = u[np.argmin(on)] if not on.all() else u[-1]
    return nd.gaussian_filter1d(o, 2.0, axis=0, mode="nearest")


def tilt(V, foot, tip, axis, d):
    """a straw leans over by d degrees: what of it looks out of the lid turns about the hole; what stands below it, seen through the cup, goes the other way and ends at the height it did, at the drink"""
    if not d: return V
    a = tip - foot; L = np.hypot(*a); X = V - foot; n = np.array([-axis[1], axis[0]]); t0 = np.radians(wrap(ang(a) - ang(axis))); w = ss(0, .14, X @ a / L / L)[:, None]; return V + w * (rot(X, d) - X) + (1 - w) * np.outer(X @ axis * (np.tan(t0 + np.radians(d)) - np.tan(t0)), n)


def fill(V, A, B, own, other, w):
    """a sleeve on the bone A > B takes on the outline of another drawing of it, w of the way: each place moves out or in with the edge on its side. Joint and cuff stay as they are"""
    if w <= 0: return V
    L = np.hypot(*(B - A)); v = (B - A) / L; n = np.array([-v[1], v[0]]); t, u = (V - A) @ v / L, (V - A) @ n; x = np.linspace(0, 1, len(own)); g = np.clip(other / np.maximum(own, 20), .6, 1.6); g = np.where(u < 0, np.interp(t, x, g[:, 0]), np.interp(t, x, g[:, 1])); return V + np.outer(u * (g ** (w * ss(.02, .16, t) * (1 - ss(.80, .92, t))) - 1), n)


def popped(x): return float(np.interp(x, *zip(*POP)))


def rig(cast, *a):
    """the rig for the kind of arms these files are"""
    P = load(cast)[0]; free = {p.free for p in P}
    if len(free) > 1: raise Bad("arms: some poses are drawn with a round joint and some without (\"free\" in the json of upper.png and fore.png): all of a character's have to be of one kind")
    if free != {True}: return Rig(cast, *a)
    if any(p.via for p in P):
        from .arms_both import Both; from .arms_fetch import Fetch; return (Fetch if any(t.comes == "behind" for t in load(cast)[2].values()) else Both)(cast, *a)
    from .arms_free import Free; return Free(cast, *a)


class Rig:
    """the chains of all poses of a character. build() makes the hanging arm as ever and calls hang(), then uppers() at its place in the order, and lowers(over) where the forearms belong"""
    def __init__(self, cast, B, m, P, scale, phys=None):
        self.poses, self.hands, self.things = load(cast); self.down = hanging(cast, self.hands); self.pairs, self.phys, self.hands_down = {}, phys, {}; self.flat = (cast.run / "draw/whole").exists(); self.B, self.m, self.P, self.scale = B, m, P, scale; self.late = []; self.info = {}; self.R = B.R
        for p in self.poses:                                                               # (a hand that was drawn for another pose: a little to the right and up of where this one's was)
            if p.move: p.W = p.W + self.R * np.array([p.move[0], -p.move[1]], float)

    def leans(self, p, h):
        """by how many degrees the straw of what she holds leans in this pose, against its picture"""
        return float(p.lean) if p.lean is not None and h.name == p.hand else self.things[h.holds].lean

    def of(self, s): return [p for p in self.poses if p.side == s]
    def param(self, p): return f"ParamPose_{p.name}" if p.both else f"ParamPose{p.side.upper()}_{p.name}"
    def new(self, id, *a, **k): id in self.m.params or self.P(id, *a, **k)                 # (a pose for both arms comes by twice)

    def _turn(self, id, parent, at, axes, fn):
        """one rotation; fn -> degrees, or a dict of angle, scale, opacity, at"""
        self.m.rotation(id, parent, at, axes, fn); return id

    def _root(self, id, A, S):
        """where the shoulder goes in a turn, a lean, a breath: the hanging arm's own way (pose.Arm.carry), which is a turn, a scale and a shift, and so fits into one rotation"""
        X = dict(ParamBodyAngleX=(-10, 0, 10), ParamBodyAngleY=(-10, 0, 10), ParamBodyAngleZ=(-10, 0, 10), ParamBreath=(0, 1))
        def fn(p): a, b = A.carry(np.array([S, S + [100, 0]]), self.B, p["ParamBodyAngleX"], p["ParamBodyAngleY"], p["ParamBodyAngleZ"], p["ParamBreath"]); v = b - a; return dict(at=a, angle=ang(v), scale=float(np.hypot(*v)) / 100)
        return self._turn(id, None, S, X, fn)

    def hang(self, s, A, parent, shoulder, elbow, a, box):
        """for the side s: the arm as it hangs goes when a pose comes -> the parent its mesh gets. shoulder, elbow: (axes, params -> degrees), the angles by hand and the swing, which act on whatever arm shows. a: the finished cel of the hanging arm"""
        P = self.of(s); down = self.down.get(s)
        for p in P:                                                                        # a mirrored arm begins where the other shoulder is, not quite where this one is: the upper arm is laid from her own shoulder to its elbow
            if (d := A.S - p.S) @ d > 9: S0, u = p.S, (p.E - p.S) / ((p.E - p.S) @ (p.E - p.S)); p.lay = lambda V, S0=S0, u=u, d=d: V + np.outer(1 - np.clip((V - S0) @ u, 0, 1), d); p.S = np.array(A.S, float)
        if down:                                                                           # another hand on the arm that hangs: a stiff copy takes over that can change it
            for h in down.hands[1:]: self.new(f"ParamHand{s.upper()}_{h}", 0, 1, keys=ON)
            ax = {f"ParamHand{s.upper()}_{h}": (0, WAKE, WAKE + .001, 1) for h in down.hands[1:]}; parent = self._turn(f"Hangs{s.upper()}_hands", parent, A.S, ax, lambda q: dict(angle=0.0, opacity=float(all(q[k] <= WAKE for k in ax)))); self.arm = {**getattr(self, "arm", {}), s: (A, None, None, None, None, None, shoulder, elbow)}
        if not P: return parent
        for x in "XY": self.new(f"ParamArm{s.upper()}{x}", -1, 1, keys=(-1, -.5, 0, .5, 1))
        for p in P: self.new(self.param(p), 0, 1, keys=ON); parent = self._turn(f"Hangs{s.upper()}_{p.name}", parent, A.S, {self.param(p): (0, WAKE, WAKE + .001, 1)}, lambda q, k=self.param(p): dict(angle=0.0, opacity=float(q[k] <= WAKE)))
        for h in dict.fromkeys(h for p in P for h in p.hands[1:]): self.new(f"ParamHand{s.upper()}_{h}", 0, 1, keys=ON)
        up, fo, E, r = cut(a, box, A.S, A.E, A.Wr, flat=self.flat); a1, a2 = ang(E - A.S), ang(A.Wr - E); self.arm = {**getattr(self, "arm", {}), s: (A, E, r, up, fo, box, shoulder, elbow)}; W1, W2 = [], []
        for p in P:
            d1, d2 = wrap(ang(p.E - p.S) - a1), wrap(ang(p.W - p.E) - a2); inward = -1 if s == "r" else 1                             # her right forearm swings in before her against the clock
            if p.way and d2 * inward * (1 if p.way == "in" else -1) < 0: d2 -= 360 * np.sign(d2)
            W1.append(d1); W2.append(d2)
        far = lambda p, u, v: (HUB * u, HUB * v, u, v) if not p.both else (lambda a: (u + a[0], v + a[0] + a[1], u, v))(self._up(p, 1.0))
        self.hub = {**getattr(self, "hub", {}), s: {p.name: far(p, u, v) for p, u, v in zip(P, W1, W2)}}; return parent

    def _up(self, p, w): return fold(p.S, p.E, p.W, p.W + [0, DROP * self.R * w])          # both arms on their way up with one thing: the shoulder's and the elbow's degrees when it is w of the way below its place

    def _down(self, s):
        """the arm as it hangs, with a hand that can change: it lies where the hanging arm lies, and shows as soon as another hand is asked for and no pose is on"""
        p = self.down[s]; A, *_, shoulder, elbow = self.arm[s]; C = s.upper(); n = f"{C}_down"; ax = {f"ParamHand{C}_{h}": (0, WAKE, WAKE + .001, 1) for h in p.hands[1:]}; j = self._root(f"Arm{n}", A, p.S); j = self._turn(f"Arm{n}_on", j, p.S, ax, lambda q: dict(angle=0.0, opacity=float(any(q[k] > WAKE for k in ax))))
        for o in self.of(s): j = self._turn(f"Arm{n}_{o.name}", j, p.S, {self.param(o): (0, WAKE, WAKE + .001, 1)}, lambda q, k=self.param(o): dict(angle=0.0, opacity=float(q[k] <= WAKE)))
        j = self._turn(f"Arm{n}_A", j, p.S, *shoulder); up = j; j = fore = self._turn(f"Fore{n}_B", j, p.E, *elbow); out = 1 if s == "r" else -1; j = self._turn(f"Wrist{n}", j, p.W, {f"ParamHand{C}": (-10, 0, 10)}, lambda q: 16.0 * out * q[f"ParamHand{C}"] / 10); H = {h: self._hand(p, self.hands[h], j, {}, False) for h in p.hands}
        self.mesh(f"Arm{n}_upper", p.upper.a, p.upper.box, up)
        for h in H.values(): self._lay(h, "palm")
        self.mesh(f"Fore{n}", p.fore.a, p.fore.box, fore); self.hands_down[s] = dict(side=s, own="Arm" + C, upper=f"Arm{n}_upper", fore=f"Fore{n}", W=p.W.tolist(), hand=p.hand, hands={h: dict(v["ids"], param=f"ParamHand{C}_{h}") for h, v in H.items()})

    def uppers(self, s):
        """the copies' upper arms and those of the poses: where the hanging arm lies, so what covers its top covers theirs"""
        P = self.of(s)
        if s in self.down: self._down(s)
        if not P: return
        A, mid, r, up, fo, box, shoulder, elbow = self.arm[s]; C = s.upper(); a1, a2 = np.hypot(*(mid - A.S)), np.hypot(*(A.Wr - mid))
        for i, p in enumerate(P):
            k = self.param(p); n = f"{C}_{p.name}"; h1, h2, w1, w2 = self.hub[s][p.name]; g1, g2 = np.hypot(*(p.E - p.S)) / a1, np.hypot(*(p.W - p.E)) / a2      # an arm that is drawn shorter: the copy is as short by then
            # the copy of the hanging arm: from WAKE to the middle, while no earlier pose is on and no later one has begun
            j = self._root(f"Go{n}", A, A.S); half = lambda q, k=k: float(np.clip((q[k] - WAKE) / (.5 - WAKE), 0, 1)); ax = {k: (0, WAKE - .001, WAKE, .5, .501, 1)}
            j = self._turn(f"Go{n}_S", j, A.S, ax, lambda q: dict(angle=h1 * half(q), opacity=float(WAKE <= q[k] <= .5)))
            for o in P[:i]: j = self._turn(f"Go{n}_{o.name}", j, A.S, {self.param(o): ON}, lambda q, k=self.param(o): dict(angle=0.0, opacity=float(q[k] < .5)))
            for o in P[i + 1:]: j = self._turn(f"Go{n}_{o.name}", j, A.S, {self.param(o): (0, WAKE - .001, WAKE, 1)}, lambda q, k=self.param(o): dict(angle=0.0, opacity=float(q[k] < WAKE)))
            own = [sides(Pic(a, box, {}), u, v) for a, u, v in ((up, A.S, mid), (fo, mid, A.Wr))]; new = [sides(p.upper, p.S, p.E), sides(p.fore, p.E, p.W)]; j = self._turn(f"Go{n}_A", j, A.S, *shoulder); self.mesh(f"Go{n}_upper", up, box, j, f"Go{C}_upper", move=(ax, lambda q, V, own=own, new=new: pull(fill(V, A.S, mid, own[0], new[0], half(q)), A.S, mid, g1 ** half(q))))
            j = self._turn(f"Go{n}_E", j, mid, ax, lambda q: dict(angle=(h2 - h1) * half(q), at=A.S + g1 ** half(q) * (mid - A.S))); j = self._turn(f"Go{n}_B", j, mid, *elbow)
            self.late.append((p.over, 0, lambda j=j, n=n, ax=ax, half=half, g2=g2, own=own, new=new: self.mesh(f"Go{n}_fore", fo, box, j, f"Go{C}_fore", move=(ax, lambda q, V: pull(fill(V, mid, A.Wr, own[1], new[1], half(q)), mid, A.Wr, g2 ** half(q))))))
            self._pose(p, A, mid, shoulder, elbow, (h1 - w1, h2 - w2), P[i + 1:], [(self.param(o), [(self.hub[s][o.name][x] - (h1, h2)[x]) / (1 if o.both else 2) for x in (0, 1)], [(np.hypot(*u) / np.hypot(*v)) ** (1 if o.both else .5) for u, v in ((o.E - o.S, p.E - p.S), (o.W - o.E, p.W - p.E))], [new, [sides(o.upper, o.S, o.E), sides(o.fore, o.E, o.W)], 1.0 if o.both else .5]) for o in P if o is not p and not p.both], r)      # (what two hands hold does not leave its way for one of them)

    def _pose(self, p, A, mid, shoulder, elbow, hub, later, others, r):
        C = p.side.upper(); n = f"{C}_{p.name}"; k = self.param(p); R = self.R; S, E, W = p.S, p.E, p.W; way = lambda q: float(np.clip((1 - q[k]) / .5, 0, 1)); XY = {f"ParamArm{C}X": (-1, -.5, 0, .5, 1), f"ParamArm{C}Y": (-1, -.5, 0, .5, 1), "ParamBodyAngleX": (-10, 0, 10)}; long = (np.hypot(*(mid - A.S)), np.hypot(*(A.Wr - mid)))
        if p.both: return self._both(p, A, mid, hub, later, r, long)
        far = p.reach if p.side == "r" else (p.reach[1], p.reach[0], *p.reach[2:]); memo = {}
        def led(q):
            """the hand is led, and in a turn it travels by its depth: what stands out before her goes further than her shoulder does"""
            v = tuple(q[x] for x in XY)
            if v not in memo: a = np.radians(21) * v[2] / 10; memo[v] = lead(S, E, W, W + R * np.array([v[0] * far[v[0] > 0], -v[1] * p.reach[2 if v[1] > 0 else 3]]) + [(p.depth[2] - p.depth[0]) * R * np.sin(a) - (W - S)[0] * (1 - np.cos(a)), 0], long) if any(v) else (0.0, 0.0, 1.0, 1.0)
            return memo[v]
        j = self._root(f"Arm{n}", A, S); j = self._turn(f"Arm{n}_S", j, S, {k: ON}, lambda q: dict(angle=hub[0] * way(q), opacity=float(q[k] >= .5)))
        for o, (d1, d2), *_ in others: j = self._turn(f"Arm{n}_by_{o}", j, S, {k: ON, o: (0, .5, 1)}, lambda q, o=o, d1=d1: d1 * way(q) * min(1, 2 * q[o]))
        for o in later: j = self._turn(f"Arm{n}_{o.name}", j, S, {self.param(o): ON}, lambda q, k=self.param(o): dict(angle=0.0, opacity=float(q[k] < .5)))      # of two poses the later one in the file wins; at .5 both show
        dips = [f"ParamHand{C}_{h}" for h in p.hands[1:] if self.hands[h].holds or self.hands[p.hand].holds]; dip = lambda q, d: DIP * 2 * min(q[d], 1 - q[d])
        for d in dips: j = self._turn(f"Arm{n}_dip_{d[11:]}", j, S, {d: (0, .5, 1)}, lambda q, d=d: hub[0] * dip(q, d))
        turn = lambda q, o, g: g ** (way(q) * min(1, 2 * q[o]))                             # on the way to another pose both arms are as long as each other in the middle
        def long_(id, j, pic, A_, B_, x):
            if not others: return j
            q_ = pic.box; m_ = .1 * max(pic.a.shape) * q_[2]; rect = (q_[0] - m_, q_[1] - m_, q_[0] + pic.a.shape[1] * q_[2] + m_, q_[1] + pic.a.shape[0] * q_[2] + m_)
            for o, _, g, (mine, its, h_) in others: j = self.m.warp(f"{id}_long_{o}", j, rect, 14, 14, {k: (0, .5, 1), o: (0, .5, 1)}, lambda q, V, o=o, g=g, mine=mine, its=its, h_=h_: pull(fill(V, A_, B_, mine[x], its[x], h_ * way(q) * min(1, 2 * q[o])), A_, B_, turn(q, o, g[x]))) or f"{id}_long_{o}"
            return j
        j = self._turn(f"Arm{n}_lead", j, S, XY, lambda q: led(q)[0]); j = self._turn(f"Arm{n}_A", j, S, *shoulder); self.mesh(f"Arm{n}_upper", p.upper.a, p.upper.box, long_(f"Arm{n}", j, p.upper, S, E, 0), put=p.lay, move=(XY, lambda q, V: pull(V, S, E, led(q)[2])))
        for o, _, g, _ in others: j = self._turn(f"Fore{n}_off_{o}", j, E, {k: (0, .5, 1), o: (0, .5, 1)}, lambda q, o=o, g=g: dict(angle=0.0, at=S + turn(q, o, g[0]) * (E - S)))
        j = self._turn(f"Fore{n}_at", j, E, XY, lambda q: dict(angle=0.0, at=S + led(q)[2] * (E - S))); j = self._turn(f"Fore{n}_E", j, E, {k: ON}, lambda q: (hub[1] - hub[0]) * way(q)); 
        for o, (d1, d2), *_ in others: j = self._turn(f"Fore{n}_by_{o}", j, E, {k: ON, o: (0, .5, 1)}, lambda q, o=o, d=d2 - d1: d * way(q) * min(1, 2 * q[o]))
        for d in dips: j = self._turn(f"Fore{n}_dip_{d[11:]}", j, E, {d: (0, .5, 1)}, lambda q, d=d: (hub[1] - hub[0]) * dip(q, d))
        j = self._turn(f"Fore{n}_lead", j, E, XY, lambda q: led(q)[1]); fore = j = self._turn(f"Fore{n}_B", j, E, *elbow)
        w = f"ParamHand{C}"; out = 1 if p.side == "r" else -1; flesh = long_(f"Fore{n}", j, p.fore, E, W, 1)
        for o, _, g, _ in others: j = self._turn(f"Wrist{n}_off_{o}", j, W, {k: (0, .5, 1), o: (0, .5, 1)}, lambda q, o=o, g=g: dict(angle=0.0, at=E + turn(q, o, g[1]) * (W - E)))
        j = self._turn(f"Wrist{n}_at", j, W, XY, lambda q: dict(angle=0.0, at=E + led(q)[3] * (W - E))); j = self._turn(f"Wrist{n}", j, W, {w: (-10, 0, 10)}, lambda q: 16.0 * out * q[w] / 10)
        H = {}; first = p is self.poses[next(i for i, q in enumerate(self.poses) if q.side == p.side)]
        for h in p.hands:
            H[h] = self._hand(p, self.hands[h], j, dict(lead=(XY, lambda q: sum(led(q)[:2])), A=shoulder, B=elbow, bz=({"ParamBodyAngleZ": (-10, 0, 10)}, lambda q: 7.0 * .45 * q["ParamBodyAngleZ"] / 10), go=({k: ON}, lambda q: hub[1] * way(q)), **{f"dip_{d[11:]}": ({d: (0, .5, 1)}, lambda q, d=d: hub[1] * dip(q, d)) for d in dips}), first)
        def draw():
            for h in H.values(): self._lay(h, "palm")
            self.mesh(f"Fore{n}", p.fore.a, p.fore.box, flesh, move=(XY, lambda q, V: pull(V, E, W, led(q)[3])))
            for h in H.values(): self._held(h); self._lay(h, "fingers")
        self.late.append((p.over, 1, draw)); self._tell(p, A, mid, r, long, H, n)

    level = 40.0                                                                        # degrees a wrist gives way for a thing that stays upright, in a switch
    def start(self, p): return .5                                                           # where on the switch the pose's own drawing takes over
    def pops(self, h): return self.things[h.holds].comes == "pop"
    def root(self, t, put, grip): return np.array([put(np.array([[t.pic.box[0] + t.pic.a.shape[1] * t.pic.box[2] / 2, t.pic.box[1]]]))[0][0], grip[1]])      # what two hands hold comes from here, between the two
    def held(self, p, h):
        """axes and opacity, or size, of what a hand holds while its pose comes"""
        if self.pops(h): k = self.param(p); b = self.start(p); return {k: (0, *(b + x * (1 - b) for x, _ in POP))}, lambda q: dict(angle=0.0, scale=popped((q[k] - b) / (1 - b)))
        return {self.param(p): (0, .5, .5 + FADE / 2, 1)}, lambda q: dict(angle=0.0, opacity=float(np.clip((q[self.param(p)] - .5) / (FADE / 2), 0, 1)))

    def lean(self, a): return a                                                             # by how much a thing that should stand upright does not, as it is drawn
    def same(self, p, o): return False                                                      # (arms_free.py: one thing in two poses)

    def _tell(self, p, A, mid, r, long, H, n, **more):
        C = p.side.upper(); S, E, W = p.S, p.E, p.W; self.info[p.key] = dict(side=p.side, S=S.tolist(), E=E.tolist(), W=W.tolist(), hang=[A.S.tolist(), mid.tolist(), A.Wr.tolist()], radius=r, long=[float(v) for v in long], reach=list(p.reach), depth=list(p.depth), over=p.over, param=self.param(p), **({"same": t.same or t.name} if (t := self.things.get(self.hands[p.hand].holds)) else {}), upper=f"Arm{n}_upper", fore=f"Fore{n}", go=[f"Go{n}_upper", f"Go{n}_fore"], own="Arm" + C, hand=p.hand, hands={h: dict(v["ids"], param=f"ParamHand{C}_{h}", thing_name=self.hands[h].holds, upright=self.things[self.hands[h].holds].upright if self.hands[h].holds else 0, grip=v["grip"].tolist() if v["grip"] is not None else None, axis=v["axis"].tolist() if v["axis"] is not None else None, **({"straw_at": [v["stands"][0].tolist(), tilt(v["stands"][1][None], *v["stands"], v["lean"][1]({x: float(x == self.param(p)) for x in v["lean"][0]}))[0].tolist()]} if v["stands"] else {})) for h, v in H.items()}, **more)

    def _hand(self, p, h, j, turns, first, also=()):
        """one hand at the end of one forearm: laid on by its wrist and the direction it is drawn for; what it holds stands upright if it should, and the wrist gives way for it"""
        C = p.side.upper(); W = p.W; flip = -1.0 if h.side != p.side else 1.0; t = self.things.get(h.holds); f = ang(p.W - p.E); base = wrap(f - ang(h.dir * [flip, 1])); plain = first and h.name == p.hand; tag = "" if plain else f"_{p.name}_{h.name}"; n = f"{C}_{p.name}_{h.name}"; axis = grip = None
        if t:
            axis = rot(h.axis * [flip, 1], base); lean = self.lean(wrap(ang(axis) + 90)); base -= t.upright * float(np.clip(lean, -50, 50)); axis = rot(h.axis * [flip, 1], base)
            for w, (ax, fn) in turns.items():                                             # the hand turns back by what the arm turned. In a switch the forearm turns too far for any wrist: no further than 40 degrees
                if t.upright: j = self._turn(f"Level{n}_{w}", j, W, ax, lambda q, fn=fn, w=w: -t.upright * (float(np.clip(fn(q), -self.level, self.level)) if w[:2] in ("go", "di") else fn(q)))
        for w, ax, fn in also: j = self._turn(f"Wrist{n}_{w}", j, W, ax, fn)              # and whatever else its wrist does
        k = f"ParamHand{C}_"; out = 1 if p.side == "r" else -1
        if h.name != p.hand: j = self._turn(f"Has{n}", j, W, {k + h.name: ON}, lambda q: dict(angle=out * FLICK * float(np.clip((1 - q[k + h.name]) / .5, 0, 1)), opacity=float(q[k + h.name] >= .5)))
        for o in p.hands[1:] if h.name == p.hand else p.hands[p.hands.index(h.name) + 1:]: j = self._turn(f"Has{n}_not_{o}", j, W, {k + o: ON}, lambda q, o=k + o: dict(angle=out * FLICK * float(np.clip(q[o] / .5, 0, 1)), opacity=float(q[o] < .5)))
        put = lambda V: W + rot((np.asarray(V, float) - h.W) * [flip, 1], base); L = {"palm": (h.palm, put), **({"fingers": (h.fingers, put)} if h.fingers else {})}
        if t: grip = put(h.grip); turn = ang(axis) - ang(t.axis); L["thing"] = (t.pic, lambda V: grip + rot(np.asarray(V, float) - t.grip, turn)); T_ = L["thing"][1]; L.update({q: (x, T_) for q, x in (("straw", t.straw), ("front", t.front)) if x})
        if t and t.swing: L["swing"] = (t.swing, T_)
        own = {}
        if t:                                                                              # what is held does not come and go from one frame to the next
            pops = self.pops(h); at = W if not pops else grip if not p.both else self.root(t, L["thing"][1], grip); i = self._turn(f"Held{n}", j, at, *self.held(p, h))      # (out of the hand that holds it, or from between the two)
            if pops:
                for o in p.hands[1:]: x = k + o; i = self._turn(f"Held{n}_{o}", i, at, {x: (0, *sorted(.5 + s * FADE * u for s in ((-1,) if h.name == p.hand else (1,) if h.name == o else ()) for u, _ in POP), 1)}, lambda q, x=x, s=-1 if h.name == p.hand else 1 if h.name == o else 0: dict(angle=0.0, scale=popped(np.clip(s * (q[x] - .5) / FADE, 0, 1)) if s else 1.0))
            for o in () if pops else p.hands[1:]: x = k + o; i = self._turn(f"Held{n}_{o}", i, W, {x: (0, .5 - FADE, .5, .5 + FADE, 1)}, (lambda q, x=x: dict(angle=0.0, opacity=float(np.clip((.5 - q[x]) / FADE, 0, 1)))) if h.name == p.hand else (lambda q, x=x: dict(angle=0.0, opacity=float(np.clip((q[x] - .5) / FADE, 0, 1)))) if h.name == o else (lambda q: dict(angle=0.0, opacity=1.0)))
            for o in () if p.both or p.via else [self.param(o) for o in self.of(p.side) if o.name != p.name and not self.same(p, o)]:      # straight to another pose the forearm turns further than a wrist can level: it is gone before a drink would pour out
                K_ = self.param(p); far = lambda q, o=o: float(np.clip((1 - q[K_]) / .5, 0, 1)) * min(1, 2 * q[o]); i = self._turn(f"Held{n}_to_{o}", i, at, {K_: (0, .5, .6, .7, .8, .9, 1), o: (0, .1, .2, .3, .4, .5, 1)}, (lambda q, far=far: dict(angle=0.0, scale=float(ss(.5, .12, far(q))))) if pops else lambda q, far=far: dict(angle=0.0, opacity=float(np.clip((.5 - far(q)) / .35, 0, 1))))
            own["thing"] = i
            if t.swing:
                x = f"ParamSwing_{t.name}"; at = T_(np.array([t.swing.j["root"]], float))[0]
                if x not in self.m.params:
                    self.P(x, -1, 1); C_ = "R" if p.both else C
                    if self.phys is not None: self.phys.hang(f"Held_{t.name}", [(f"ParamArm{C_}X", 60, "X"), (self.param(p), 30, "X"), ("ParamBodyAngleX", 40, "X"), ("ParamBodyAngleZ", 40, "Angle")], (x,), float(t.swing.a.shape[0] * t.swing.box[2]), t.hang.get("length"))
                own["swing"] = self._turn(f"Swing{n}", i, at, {x: (-1, 0, 1)}, lambda q: float(t.hang.get("amount", 14)) * q[x])
        if t and t.straw: own.update(straw=i, front=i)
        stands = [T_(np.array(t.straw.j[k], float)) for k in ("foot", "tip")] + [axis] if t and t.straw else None      # (the straw is a piece of its own: it leans about the hole of the lid)
        return dict(parent=j, own=own, stands=stands, lean=({}, lambda q: self.leans(p, h)) if stands else None, L=L, ids={q: f"Hand{C}_{q}{tag}" for q in L}, grip=grip, axis=axis, tex={q: f"{'Thing_' + t.picture + ('' if q == 'thing' else '_' + q) if q in ('thing', 'swing', 'straw', 'front') else 'Hand_' + h.name + '_' + q}" for q in L})

    def _both(self, p, A, mid, hub, later, r, long):
        """one arm of a pose for both. What they hold goes with her chest and is led by ParamArmRX and RY; both hands are one piece with it; each arm reaches for its hand, wherever that is"""
        C = p.side.upper(); n = f"{C}_{p.name}"; k = self.param(p); R, B, S, E, W = self.R, self.B, p.S, p.E, p.W; h = self.hands[p.hand]; x0 = float(h.grip[0] - h.W[0]); mx = W[0] + (x0 if p.side == h.side else -x0); C0 = np.array([mx, W[1]]); X = dict(ParamBodyAngleX=(-10, 0, 10), ParamBodyAngleY=(-10, 0, 10), ParamBodyAngleZ=(-10, 0, 10), ParamBreath=(0, 1)); XY = dict(ParamArmRX=(-1, -.5, 0, .5, 1), ParamArmRY=(-1, -.5, 0, .5, 1)); steps = (0, .5, .625, .75, .875, 1); way = lambda q: float(np.clip((1 - q[k]) / .5, 0, 1)); memo = {}
        def chest(q):
            """where the thing goes with her, and how it leans: with the line of her shoulders, so that both arms go with it as one"""
            a, b, c, t = (q.get(x, 0) for x in X); u = [B.sway(B.breath(np.array([[2 * mx - S[0], S[1]], S])[:: 1 if S[0] > mx else -1], t), 0, 0, c) for c in (0.0, c)]; return B.sway(B.breath(C0[None], t), a, b, c)[0] + [(p.depth[2] - p.depth[0]) * R * np.sin(np.radians(21) * a / 10), 0], wrap(ang(u[1][1] - u[1][0]) - ang(u[0][1] - u[0][0]))
        def there(q): at, turn = chest(q); a = A.carry(S[None], B, *(q.get(x, 0) for x in X))[0]; return C0 + rot(a - at, -turn)      # her shoulder, seen from the thing
        def by(q): v, u = q.get("ParamArmRX", 0), q.get("ParamArmRY", 0); return R * np.array([v * p.reach[v > 0], -u * p.reach[2 if u > 0 else 3]])
        def led(q):
            v = tuple(q.get(x, 0) for x in (*XY, *X))
            if v not in memo:
                memo[v] = lead(S, E, W, W + by(q) - there(q) + S, long) if any(v) else (0.0, 0.0, 1.0, 1.0)
            return memo[v]
        main = {**XY, "ParamBodyAngleX": (-10, -5, 0, 5, 10)}; rest = {x: X[x] for x in ("ParamBodyAngleY", "ParamBodyAngleZ", "ParamBreath")}; frame = lambda id: self._turn(id, None, C0, X, lambda q: (lambda a: dict(at=a[0], angle=a[1]))(chest(q))); j = self._turn(f"Arm{n}", frame(f"Arm{n}_frame"), S, X, lambda q: dict(angle=0.0, at=there(q))); up = {w: self._up(p, w) if w else (0.0, 0.0) for w in (0, .25, .5, .75, 1)}
        j = self._turn(f"Arm{n}_S", j, S, {k: tuple(sorted({*ON, *steps}))}, lambda q: dict(angle=up[round(way(q) * 4) / 4][0], opacity=float(q[k] >= .5)))
        for o in later: j = self._turn(f"Arm{n}_{o.name}", j, S, {self.param(o): ON}, lambda q, k=self.param(o): dict(angle=0.0, opacity=float(q[k] < .5)))
        j = self._turn(f"Arm{n}_lead", j, S, main, lambda q: led(q)[0]); j = self._turn(f"Arm{n}_lean", j, S, rest, lambda q: led(q)[0]); self.mesh(f"Arm{n}_upper", p.upper.a, p.upper.box, j, put=p.lay, move=(main, lambda q, V: pull(V, S, E, led(q)[2])))
        j = self._turn(f"Fore{n}_at", j, E, main, lambda q: dict(angle=0.0, at=S + led(q)[2] * (E - S))); j = self._turn(f"Fore{n}_E", j, E, {k: steps}, lambda q: up[round(way(q) * 4) / 4][1]); j = self._turn(f"Fore{n}_lead", j, E, main, lambda q: led(q)[1]); fore = self._turn(f"Fore{n}_lean", j, E, rest, lambda q: led(q)[1])
        pair = self.pairs.setdefault(p.name, {})
        if not pair:                                                                       # the thing's own way: made once
            g = frame(f"Hold_{p.name}"); g = self._turn(f"Hold_{p.name}_up", g, C0, {k: tuple(sorted({*ON, *steps}))}, lambda q: dict(angle=0.0, at=C0 + [0, DROP * R * way(q)], opacity=float(q[k] >= .5)))
            for o in later: g = self._turn(f"Hold_{p.name}_{o.name}", g, C0, {self.param(o): ON}, lambda q, k=self.param(o): dict(angle=0.0, opacity=float(q[k] < .5)))
            pair["at"] = self._turn(f"Hold_{p.name}_lead", g, C0, XY, lambda q: dict(angle=0.0, at=C0 + by(q)))
        H = {p.hand: self._hand(p, h, pair["at"], {}, False)}; pair[p.side] = (H[p.hand], lambda: self.mesh(f"Fore{n}", p.fore.a, p.fore.box, fore, move=(main, lambda q, V: pull(V, E, W, led(q)[3]))))
        if len(pair) == 3:
            def draw():
                S_ = [pair[s] for s in "rl"]; [self._lay(h, "palm") for h, _ in S_]; [f() for _, f in S_]; self._held(S_[0][0]); [self._lay(h, "fingers") for h, _ in S_]
            self.late.append((p.over, 1, draw))
        self._tell(p, A, mid, r, long, H, n, both=p.name, lead="R")
        if p.side == "l": self.info[p.key]["hands"][p.hand] |= {q: v for q, v in self.info[p.name]["hands"][p.hand].items() if q in ("thing", "straw", "front", "swing")}      # (there is one thing: her right hand has it)

    def _lay(self, h, q):
        if q in h["L"]: pic, put = h["L"][q]; self.mesh(h["ids"][q], pic.a, pic.box, h["own"].get(q, h["parent"]), h["tex"][q], put, *(((h["lean"][0], lambda p, V: tilt(V, *h["stands"], h["lean"][1](p))), 40) if q == "straw" else (None, h["fine"]) if q == "thing" and "fine" in h else ()))

    def _held(self, h):
        """the thing: whole, its straw in it, what of its lid lies before the straw, what hangs from it"""
        for q in ("thing", "straw", "front", "swing"): self._lay(h, q)

    def mesh(self, id, a, box, parent, tex=None, put=None, move=None, step=None):
        """a stiff piece: few points, no keys (but move: (axes, fn(params, points)). One picture is packed once, however many poses show it"""
        from .model import grid
        from .rig import scaled
        tex = tex or id; memo = self.__dict__.setdefault("tex", {})
        if tex not in memo: b, bx = scaled(a, box, self.scale); memo[tex] = (b, bx, self.m.texture(tex, b))
        b, bx, off = memo[tex]; V, Q, T = grid(b, (step or (75 if id.startswith("Go") else 110)) / bx[2], bx); V = put(V) if put else V; self.m.mesh(id, parent, tex, V, Q - np.array(off), T, move[0] if move else {}, (lambda p: move[1](p, V)) if move else lambda p: V)

    def lowers(self, over):
        """forearms, hands and things that lie right on this: the copies first"""
        for o, _, fn in sorted((x for x in self.late if x[0] == over), key=lambda x: x[1]): fn()

    def expressions(self):
        """one for each pose and one for each hand that a pose can change to: what a hotkey switches. The fade is the movement"""
        E = []
        for p in self.poses: p.key == p.name and E.append(dict(name=f"pose_{p.name}", entries=[dict(parameter=f"@param:{self.param(p)}", value=1, blend="Add")]))
        for s in "rl":
            for h in dict.fromkeys(h for p in (*self.of(s), *([self.down[s]] if s in self.down else [])) for h in p.hands if h != p.hand): E.append(dict(name=f"hand_{s}_{h}", entries=[dict(parameter=f"@param:ParamHand{s.upper()}_{h}", value=1, blend="Add")]))
        return [dict(name="expression.create", args=dict(fadeIn=t, fadeOut=t, **e)) for e in E for t in [1.0 if any(e["name"] == f"pose_{p.name}" and self.hands[p.hand].holds and self.things[self.hands[p.hand].holds].comes in ("grow", "behind") for p in self.poses) else .6 if e["name"].startswith("pose") and any(p.via for p in self.poses) else .45 if e["name"].startswith("pose") or any(self.hands[p.hand].holds or self.hands[h].holds for p in self.poses for h in p.hands[1:] if e["name"] == f"hand_{p.side}_{h}") else .2]]


def words(cast):
    """what the expressions of a character's poses and hands are called on a page"""
    side = dict(r="right", l="left"); L = {p.name for p in load(cast)[0]}; W = {f"pose_{n}": f"arm: {n.replace('_', ' ')}" for n in cast.t.get("arms", {}) if n in L}; return W | {f"hand_{s}_{h}": f"her {side[s]} hand: {h.replace('_', ' ')}{'' if h in (cast.t.get('body', {}).get(f'arm_{s}') or {}).get('hands', []) else ' (with an arm up)'}" for s in "rl" for h in cast.t.get("hands", {})}
