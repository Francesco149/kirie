"""One picture of the character with an arm in another pose, to judge as a picture and then to take apart: `kirie design NAME POSE`.

An arm that is drawn piece by piece, sleeve, hand, cup, comes out right in every measure and stiff as a whole. So the pose is one drawing first: the finished figure at rest and the user's own picture (for how her hands and sleeves look) go to an image model with what
[arms.POSE] in the character file says, and everything but the arm has to stay as it is. The picture is laid on the figure by what did not change, enlarged, and kept as arms/design/POSE.png with its window in master pixels beside it. `kirie draw NAME --arms` traces it.

Hands come out too slim at first. When one is right, keep it cut out as arms/design/hand.png: it goes along as the model for all others, and they belong to one person.

Any picture in the framing of arms/design/base.png does as well (`--file`): an artist's, one from a chat window."""
import argparse, json, shutil, sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from .cast import Cast

SAY = """Picture 1 is a finished character drawing on a flat backdrop. Picture 2 is the same character by the same artist: look there at how her hands and sleeves are built, they have to look like that here: how full palm, wrist and fingers are and how the fingers taper, her nails, how loose the cuffs sit, how thin and clean the ink of a hand is, with hardly any lines inside.

Redraw picture 1 exactly: the same framing, size and place of everything, the same face looking at us with the same expression, the same hair, clothes and jewellery, the same line weight, flat colours and flat backdrop. Change ONLY this: {what}

Correct anatomy: exactly five fingers on each hand, exactly two arms; the gesture natural and relaxed, no two fingers bent alike. The hands are as full as in picture 2: not thin and bony, not swollen either; the fullness sits in the palm, the wrist and the roots of the fingers, the fingers taper gently and bend at their joints. Nothing else in the picture changes, nothing is added, no text."""
LIKE = """ Picture 3 is one of her hands as it came out best: every hand is of this kind, in size, fullness, finger, nail and line."""
WHO = dict(r="her right arm (on the LEFT side of the picture)", l="her left arm (on the RIGHT side of the picture)", both="both of her arms")


def asked(cast, pose, words=""):
    """what [arms.POSE] with its hand and what it holds says, as an instruction"""
    A, H, T = (cast.t.get(k, {}) for k in ("arms", "hands", "things"))
    if pose == "hang": return "her two hands and the cuffs above them. Both arms still hang down as they do; the hands are relaxed, seen from three quarters of the back, the thumb towards the thigh, the fingers lie against each other, gently bent, the little finger most. " + words
    if pose not in A: raise SystemExit(f"design: no [arms.{pose}] in the character file. There are: {', '.join(A) or 'none'}")
    a = A[pose]; hs = [H.get(a[k], {}) for k in ("hand", "hand_l") if k in a]; th = list(dict.fromkeys(h["holds"] for h in hs if h.get("holds"))); return ". ".join(t.strip().rstrip(".") for t in (f"{WHO[a.get('side', 'r')]}. {a['part']}", *(h.get("part", "") for h in hs), *(f"The {t}: {T[t]['part']}" for t in th), words) if t) + "."


def base(cast, width=2400):
    """the figure at rest in a window 3 : 4 that has room for an elbow -> (its file, the window in master pixels)"""
    from .look import Shot
    m = next((cast.run / "model/export").glob("*.model3.json"), None)
    if not m: raise SystemExit("design: the figure has to be rigged first (kirie rig)")
    d = cast.run / "arms/design"; d.mkdir(parents=True, exist_ok=True); f = d / "base.png"; j = f.with_suffix(".json"); S = Shot(m, [{}]); w = json.loads((cast.run / "whole.json").read_text()); W, H = Image.open(cast.master).size
    a = S.draw(0, (-W, -.2 * H, 2 * W, 3 * H), 900, bg=None)[..., 3] > 20; k = 3 * W / 900; X, Y = np.flatnonzero(a.any(0)) * k - W, np.flatnonzero(a.any(1)) * k - .2 * H; low = float(w.get("tips", Y[-1])); top = Y[0] - .01 * H; h = 1.09 * (low - top); s = max(h, 4 / 3 * 1.22 * (X[-1] - X[0])); c = (X[0] + X[-1]) / 2; box = (c - .375 * s, top, c + .375 * s, top + s)
    Image.fromarray(S.draw(0, box, width, bg=(203, 197, 188), smooth=2)[..., :3]).save(f); j.write_text(json.dumps(dict(at=[round(v, 2) for v in box[:2]], px=round((box[2] - box[0]) / width, 6)))); return f, box


def lay(pic, on):
    """a picture laid on another one by what is the same in both -> (matrix from its pixels to the other's, share of the points that agree, how far off those are in shares of the width)"""
    n = 1400; g = lambda im: cv2.resize(np.asarray(im.convert("L")), (n, round(n * im.height / im.width)), interpolation=cv2.INTER_AREA); a, b = g(pic), g(on); sift = cv2.SIFT_create(5000); (p, u), (q, v) = sift.detectAndCompute(a, None), sift.detectAndCompute(b, None)
    M = [x for x, y in cv2.BFMatcher().knnMatch(u, v, k=2) if x.distance < .7 * y.distance]
    if len(M) < 30: return None, 0.0, 1.0
    P, Q = np.float32([p[x.queryIdx].pt for x in M]), np.float32([q[x.trainIdx].pt for x in M]); A, ok = cv2.estimateAffinePartial2D(P, Q, ransacReprojThreshold=5)
    if A is None: return None, 0.0, 1.0
    ok = ok.ravel() > 0; off = np.linalg.norm(P[ok] @ A[:, :2].T + A[:, 2] - Q[ok], axis=1); A = A.copy(); A[:, :2] *= n / pic.width; A *= on.width / n; return A, float(ok.mean()), float(np.median(off) / n)


def keep(cast, pose, f, box, at):
    """laid on the figure, enlarged, with its window beside it"""
    from .painter import config
    d = cast.run / "arms/design"; im = Image.open(f).convert("RGB"); on = Image.open(at).convert("RGB"); A, share, off = lay(im, on)
    if A is None or share < .4 or off > .004: raise SystemExit(f"design: this picture does not lie on the figure ({share:.0%} of the points agree, {off:.2%} of the width off): the face, the hair or the clothes were changed. Another take: --take N")
    k = (box[2] - box[0]) / on.width; q = float(np.hypot(*A[0, :2])) * k; o = [box[0] + float(A[0, 2]) * k, box[1] + float(A[1, 2]) * k]; n = 1
    if q > 1.6:                                                                          # small: by a network that knows line art where there is one, else plainly
        from . import comfy
        spec = next((s for s in config().get("painter", {}).values() if s.get("kind") == "comfy"), {}); L = [m if isinstance(m, dict) else dict(url=m) for m in spec.get("servers", [])]; n = int(np.ceil(q / 1.1)); big = None
        for m in L:
            try: big = comfy.enlarge(m["url"], im, spec.get("upscaler", "4x-AnimeSharp.pth"), (im.width * n, im.height * n)); break
            except Exception: continue                                                     # noqa: BLE001
        im = big or im.resize((im.width * n, im.height * n), Image.LANCZOS)
    p = d / f"{pose}.png"
    if p.exists(): p.rename(d / f"{pose}.before.png")
    im.save(p); p.with_suffix(".json").write_text(json.dumps(dict(at=[round(v, 2) for v in o], px=round(q / n, 6)))); print(f"  {p}: {im.width} x {im.height}; {share:.0%} of the points agree, {off:.2%} of the width off. Look at it: gesture, five fingers, how full the hand is, whether the rest of her is unchanged"); return p


def make(cast, pose, words="", take=0, painter=None, file=None):
    from .painter import Painter, choose
    at, box = base(cast); what = asked(cast, pose, words)
    if file: return keep(cast, pose, file, box, at)
    refs = [at, cast.run / "ref.png"]; h = cast.run / "arms/design/hand.png"; say = SAY.format(what=what) + (LIKE if h.exists() else ""); refs += [h] if h.exists() else []; f = Painter(painter or choose("design"), cast.run, role="master").paint(say, refs, size="2k", aspect="3:4", take=take, label=f"design_{pose}"); return keep(cast, pose, f, box, at)
