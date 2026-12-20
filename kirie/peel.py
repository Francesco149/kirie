"""Painting the cels with local models (docs/LOCAL.md). What one large model does in one request ("this part alone, complete, in its place") is too much for a small one. So the character
is peeled: one thing is taken off, the rest stays; from that picture the next thing; until a part stands alone. prompts/peel.toml has the steps, a character file can change each of them.

Every step is laid back on the picture it came from (comfy.onto). One that does not lie there is painted again, by the other model, then with another seed: a new picture costs a minute and nothing else."""
import hashlib, json, pathlib, re, threading, time, tomllib
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from . import comfy
from .cast import FEATURES, ROOT, Cast
from .painter import awake

STEPS = tomllib.loads((ROOT / "prompts/peel.toml").read_text())
NEAR, TRIES = 3.0, 3                                                                       # pixels a step may lie off its parent, and how many pictures it gets
HAIR = re.compile(r"hair|tail|braid|curl|lock|mane|plait", re.I)


def short(p): return p["part"].split(":")[0].strip().lower()


def listed(P): s = [short(p) for p in P]; return ", ".join(s[:-1]) + (" and " if len(s) > 1 else "") + s[-1] if s else ""


def groups(cast):
    """the parts that are not in every character: hair that hangs behind, things worn on head or hair, things on the body, and more parts of a sheet"""
    std = {"hair_back", "body", "head", "hair_front", "arm_r", "arm_l", "legs", *FEATURES} if cast.sheet != "legs" else {"legs"}; G = dict(behind=[], worn=[], things=[], extras=[])
    for k, p in cast.parts.items():
        if k in std or p.get("derived") or p.get("peel") == "own": continue              # "own": it has a step of its own, and the requests for the others do not speak of it
        g = p.get("peel") or ("extras" if cast.sheet else "behind" if k == "hair_long" or p.get("from") in ("nobody", "behind") and HAIR.search(k + " " + short(p)) else "things" if p.get("on") == "body" else "worn"); G[g].append(k)
    return G


def plan(cast):
    """the steps for this character (or this sheet of it), in order -> {name: step}"""
    t = cast.t.get("peel", {}); mine = {k: v for k, v in t.items() if isinstance(v, dict)}; G = groups(cast); parts = cast.parts; her = t.get("her", "their"); top = Cast(cast.run.parent) if cast.sheet else cast; on = [p for p in top.parts.values() if p.get("on") == "body"]
    worn = listed([parts[k] for k in G["worn"]]); things = listed([parts[k] for k in G["things"]] if not cast.sheet else on); extras = listed([parts[k] for k in G["extras"]]); front = parts.get("hair_front", {}).get("part", ""); front = front.split(":", 1)[-1].strip()
    W = dict(who=t.get("who", "the character"), her=her, Her=her[:1].upper() + her[1:], worn=f", and {worn}" if worn else "", worn_list=worn, behind=listed([parts[k] for k in G["behind"]]), things=f"Remove {things}, and nothing else round it: what it hangs on or lies on stays and goes on, complete. " if things else "", things_too=f"{' and ' if extras else ''}{things}" if things else "", extras=extras, extras_too=f": {extras}" if extras else "", front=front)
    have = dict(behind=bool(G["behind"]), worn=bool(worn), things=bool(things), extras=bool(extras or cast.sheet and things)); have["no behind"] = not have["behind"]; out, gone = {}, {}
    for name, s in {**STEPS, **{k: v for k, v in mine.items() if k not in STEPS and "of" in v}}.items():
        s = {**s, **mine.get(name, {})}
        if s.get("sheet") != cast.sheet and not (name in mine and name not in STEPS and s.get("sheet", cast.sheet) == cast.sheet): continue
        if s.get("off") or not have.get(s.get("needs"), True): gone[name] = s["of"]; continue
        for k in ([None] if "each" not in s else G["behind"] if s["each"] == "behind" else [*G["worn"], *G["things"]] if s["each"] == "thing" else G["extras"]):
            q = dict(s); p = parts[k or (s.get("cel") if s.get("cel") in parts else "head" if "head" in parts else next(iter(parts)))]
            if k: q.update(cel=k, **{x: p[x] for x in ("window",) if p.get(x)}); q.update(of="tile", window=None) if p.get("tile") else q.update(by="qwen21", alpha="own", mp=1.05) if p.get("window") else None; q.update(mine.get(k, {}))
            q["say"] = " ".join(q.get("say", "").format(**W, part=p["part"], hidden=p["hidden"], without=p["without"]).split()); q.setdefault("by", "klein3"); out[k or name] = q
            if name in mine and name not in STEPS and name in parts and not q.get("cels"): q.setdefault("cel", name)      # a step of your own that is called like a part makes that part
    for s in out.values():
        while s["of"] in gone: s["of"] = gone[s["of"]]
    return out


def half(im, side):
    """one of two things that stand apart: the pieces whose middle lies on that side of the picture"""
    a = np.asarray(im).copy(); lab, n = nd.label(a[..., 3] > 0); m = nd.center_of_mass(a[..., 3] > 0, lab, range(1, n + 1)); a[np.isin(lab, [i + 1 for i, (_, x) in enumerate(m) if (x > a.shape[1] / 2) == (side == "left")])] = 0; return Image.fromarray(a, "RGBA")


def paint(cast, keys, takes, P):
    """-> {part: its picture}. P: the painter (kirie.toml, kind = "comfy"); takes: a part that is painted again gets other seeds"""
    S = plan(cast); makes = {c: k for k, s in S.items() for c in ([s["cel"]] if s.get("cel") else s.get("cels", {}))}; none = [k for k in keys if k not in makes]
    if none: raise SystemExit(f"peel: no step makes {', '.join(none)}. Say how in the character file: [peel.{none[0]}] of = ..., say = ..., cel = \"{none[0]}\"")
    src = dict(master=cast.master, tile=cast.run / "tile_face.png"); want = {makes[k] for k in keys}; again = {makes[k]: takes.get(k, 0) for k in keys}
    for k, n in list(again.items()):                                                       # a step that only this part stands on is painted again with it
        if n and S[k]["of"] in S and sum(q["of"] == S[k]["of"] for q in S.values()) == 1: again[S[k]["of"]] = n
    if any(S[k].get("top") for k in want): want |= {"hairless", "bald"} & set(S)
    if "iris" in keys and "eyes_bare" in S: want |= {"eyes_bare"}
    while (more := {S[k]["of"] for k in want if S[k]["of"] not in src} - want): want |= more
    root = lambda k: S[k]["of"] if S[k]["of"] in src else root(S[k]["of"]); M = awake(P.spec.get("servers", ["http://127.0.0.1:8188"])); done, busy, errs, lock = {}, set(), [], threading.Lock(); files = P.spec.get("files", {}); other = dict(klein3="qwen21", qwen21="klein3", qwen2511="klein3"); two = ("klein3", "qwen21"); third = any("qwen2511" in m.get("models", ()) for m in M)
    for s in S.values():
        if s.get("exact") and third: s["by"] = "qwen2511"

    def size(k): return S[k].get("mp", P.spec.get("mp", 1.77))                             # million pixels: a machine with less room gets the small steps

    def step(k, m):
        s = S[k]; ref = src.get(s["of"]) or done[s["of"]]; best = None
        if s.get("same"): return ref
        if s.get("lost"):                                                                  # what the step `of` took away, as the picture before it had it: nothing lay on it, so nobody has to draw it (gloves, when the next picture shows the bare arms)
            was = src.get(S[s["of"]]["of"]) or done[S[s["of"]]["of"]]; A, B = (np.asarray(Image.open(p_).convert("RGB")).astype(np.float32) for p_ in (was, ref)); bg = np.median(A[:24, :24].reshape(-1, 3), 0); g = lambda i: nd.gaussian_filter(i, (1.2, 1.2, 0)); z = nd.binary_opening(np.abs(g(A) - g(B)).max(-1) > 30, iterations=3); lab, n = nd.label(nd.binary_dilation(z, iterations=2)); sz = np.bincount(lab.ravel()); sz[0] = 0
            z = nd.binary_fill_holes(nd.binary_closing(np.isin(lab, np.flatnonzero(sz > .006 * z.size)), iterations=6)); z = nd.binary_dilation(z, iterations=2); f = P.cache / f"step_{k}-{hashlib.sha256(pathlib.Path(was).read_bytes() + pathlib.Path(ref).read_bytes()).hexdigest()[:16]}.png"; Image.fromarray(np.where(z[..., None], A, bg).round().astype(np.uint8)).save(f); f.with_suffix(".json").write_text(json.dumps(dict(by="code", off=0.0))); print(f"  {k}: what {s['of']} took away", flush=True); return f
        own = s.get("alpha") == "own"; face = root(k) == "tile"; whole = not s.get("alpha") and not face; mp = size(k); t0 = int(s.get("seed", 0)) + again.get(k, 0); big = Image.open(ref).size; box = [round(v * big[i % 2]) for i, v in enumerate(s["window"])] if s.get("window") else None
        if box: c = P.cache / f"step_{k}.window.png"; Image.open(ref).convert("RGB").crop(box).save(c); ref = c      # a part of the picture, enlarged: what is small in the whole is large here, and stays where it is
        first = Image.open(src[root(k)]).convert("RGB"); first = first.crop(box) if box else first
        for n in range(t0, t0 + (TRIES if whole or own else 1)):
            by = other[s["by"]] if (n - int(s.get("seed", 0))) % 2 and whole and other[s["by"]] in m.get("models", two) else s["by"]; alpha = s.get("alpha") if by in comfy.ALPHA else "key" if s.get("alpha") else None
            say = s["say"] + ("" if alpha != "own" else " Remove the background, and output a PNG image."); f_ = {**files.get(by, {}), **m.get("files", {}).get(by, {})}
            h = hashlib.sha256(json.dumps([6 if own or face else 3 if box else 2, by, f_.get("unet"), say, mp, n, s.get("window"), alpha]).encode() + pathlib.Path(ref).read_bytes()).hexdigest()[:16]; f = P.cache / f"step_{k}-{h}.png"; j = f.with_suffix(".json")
            if not f.exists():
                t = time.time(); f.with_suffix(".txt").write_text(say); im = comfy.paint(m["url"], by, say, [ref], mp, n, f_, alpha=alpha); info = dict(by=by, server=m["url"])
                if own: info["haze"] = round(comfy.haze(im), 4); im = comfy.tint(im, first)
                elif face: im = comfy.tint(im, first) if not box else im
                else: im, i = comfy.onto(im, Image.open(ref)); info |= i
                if box: w = im if im.mode == "RGBA" else comfy.key(comfy.unshade(im)); im = Image.new("RGBA", big, (0, 0, 0, 0)); im.paste(w, box[:2])
                im.save(f); info["seconds"] = round(time.time() - t); j.write_text(json.dumps(info)); P.note(f"step_{k}", h)
            info = json.loads(j.read_text()); bad = 1000 * info["haze"] if own else 0 if not whole else info["off"] if info.get("off") is not None else 2 if info.get("misfit", 1) < .3 else 60; best = min(best or (bad, n, f), (bad, n, f))
            print(f"  {k}: {by}, {info['seconds']} s" + (f", {info.get('off')} px off" if whole else "") + ("" if bad <= NEAR else ": a veil over it" if own else ": does not lie on its picture"), flush=True)
            if bad <= NEAR or s.get("trust"): break
        return best[2]

    def work(m):
        last = None
        while True:
            with lock:
                todo = [k for k in S if k in want and k not in done and k not in busy and (S[k].get("same") or S[k]["by"] in m.get("models", two) and size(k) <= m.get("mp", 99))]
                if errs or not todo: return
                free = [k for k in todo if S[k]["of"] in src or S[k]["of"] in done]; k = next((k for k in free if S[k]["by"] == last), None) or next(iter(free), None)      # what is loaded already goes first
                if k: busy.add(k); last = S[k]["by"]
            if not k: time.sleep(.5); continue
            try: f = step(k, m)
            except Exception as e: errs.append(f"{k} on {m['url']}: {e}"); return             # noqa: BLE001
            with lock: done[k] = f; busy.discard(k)
    T = [threading.Thread(target=work, args=(m,)) for m in M]; [t.start() for t in T]; [t.join() for t in T]
    if errs: raise SystemExit("peel: " + "; ".join(errs))
    if want - set(done): raise SystemExit(f"peel: nobody could paint {', '.join(sorted(want - set(done)))}: is there a server for both models? ([painter.{P.name}] servers)")
    def way(k): j = pathlib.Path(done[k]).with_suffix(".json") if not S[k].get("same") else None; o = (json.loads(j.read_text()).get("off", 0) if j and j.exists() else 0) or 0; return o + (way(S[k]["of"]) if S[k]["of"] not in src else 0)      # what all steps down to this one were off, together
    out = {}
    for c in sorted(keys, key=lambda c: c in ("lash_low", "crease")):                                  # (the lower lash is measured by the white)
        s = S[makes[c]]; f = pathlib.Path(done[makes[c]]); im = Image.open(f)
        if im.mode != "RGBA": im = comfy.key(comfy.unshade(im))
        if s.get("within"):                                                                # only this part of the answer counts: a braid that was given more of a beginning than anybody will see
            a = np.asarray(im).copy(); z = np.zeros(a.shape[:2], bool)
            for r in s["within"] if isinstance(s["within"][0], list) else [s["within"]]: x0, y0, x1, y1 = (round(v * a.shape[1 - i % 2]) for i, v in enumerate(r)); z[y0:y1, x0:x1] = True
            a[~z] = 0; im = Image.fromarray(a, "RGBA")
        if s.get("keep") or s.get("holes"):                                                # shapes of points, fractions of the picture. keep: what nothing lies on and the model lost all the same (an edge of a slit): as the picture it was all taken from has it. holes: an opening the model closed: there is nothing
            import cv2
            a = np.asarray(im).astype(np.float32).copy(); shape = lambda P_: (lambda z: cv2.GaussianBlur(cv2.fillPoly(z, [np.round(np.array(p, float) * [a.shape[1], a.shape[0]]).astype(np.int32) for p in P_], 255), (0, 0), 1.2)[..., None] / 255.0)(np.zeros(a.shape[:2], np.uint8))
            if s.get("keep"): k_ = shape(s["keep"]); m_ = np.asarray(Image.open(src[root(makes[c])]).convert("RGB").resize(im.size)).astype(np.float32); q_ = k_ + a[..., 3:] / 255 * (1 - k_); a[..., :3] = np.where(q_ > 0, (m_ * k_ + a[..., :3] * a[..., 3:] / 255 * (1 - k_)) / np.maximum(q_, 1e-3), 0); a[..., 3:] = q_ * 255
            if s.get("holes"): a[..., 3:] *= 1 - shape(s["holes"])
            a = a.round().clip(0, 255).astype(np.uint8); a[a[..., 3] == 0] = 0; im = Image.fromarray(a, "RGBA")
        if s.get("sheer"):                                                                 # lace, a net: what is lighter than this between its threads is backdrop that was closed in, not cloth
            a = np.asarray(im).copy(); a[..., 3] = (a[..., 3] * (1 - np.clip((a[..., :3] @ [.3, .59, .11] - (s["sheer"] - 14)) / 28, 0, 1))).astype(np.uint8); a[a[..., 3] < 12] = 0; im = Image.fromarray(a, "RGBA")
        if s.get("top"):                                                                   # the hair in front: what the picture before did not show of it, or shows without any hair as well, is not it
            up = makes[c]
            while S[up].get("same") or S[up]["of"] in ("hair", "hair_bare"): up = S[up]["of"]
            before = src.get(S[up]["of"]) or done[S[up]["of"]]; im = comfy.seen(im, Image.open(before), Image.open(done["hairless"]), Image.open(done["bald"]) if "bald" in done else None)
        if cast.parts[c].get("solid"): im = comfy.threads(im)
        if c == "head" and S[makes[c]]["of"] == "bald" and "bald" in done: im, _ = comfy.jaw(im, Image.open(done["bald"]))
        if c == "eye_white": im = comfy.noink(im)
        if c == "crease" and s.get("alpha") == "own": im = comfy.apart(im, [Image.open(f_).convert("RGBA") for k_ in ("lash_up", "eye_white", "iris", "brow") if (f_ := out.get(k_) or cast.cels / f"{k_}.png").exists()])
        if c == "iris" and "eyes_bare" in done and S[makes[c]]["of"] in done:                # (where she looks: the model puts an iris in the middle of the eye)
            im, i = comfy.gaze(im, Image.open(done["face"]), Image.open(done["eyes_bare"])); im = comfy.tint(im, Image.open(done["face"])) if i else im
            if i: print(f"  iris: laid back by {', '.join(f'{x:+d} {y:+d} px, size {z}' for x, y, z in i)}", flush=True)
        if c == "lash_low" and (w := out.get("eye_white") or cast.cels / "eye_white.png").exists(): im = comfy.lowlid(im, Image.open(w))
        if c in s.get("cels", {}): im = half(im, s["cels"][c])
        o = P.cache / f"{c}-{f.stem.rsplit('-', 1)[-1]}.png"; im.save(o); o.with_suffix(".json").write_text(json.dumps(dict(off=round(way(makes[c]), 2)))); t = f.with_suffix(".txt"); o.with_suffix(".txt").write_text(t.read_text() if t.exists() else s["say"]); out[c] = o
    return out
