"""kirie story NAME: how this one character was made, as a page. Nothing in it is staged: a run keeps every picture the painter ever returned,
with the request it answered and the minute it came (cache/, spend.jsonl), and the page only lays them out. -> runs/NAME/story.html, one file"""
import base64, collections, hashlib, html, io, json, re, subprocess, tempfile
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from . import cels, face, gates
from .cast import FEATURES, ROOT, Cast
from .look import Shot, _tri
from .pose import YAW

NICE = dict(hair_back="inner hair", hair_long="back hair", hair_front="front hair", body="body", head="head", arm_l="left arm", arm_r="right arm", eye_white="eye whites", lash_up="upper lashes", lash_low="lower lashes", lash_shut="closed lashes", iris="irises", crease="lid lines", brow="brows",
            master="master", master_sharp="master, drawn again sharp", whole="whole figure", sheet_body="sheet: body", sheet_legs="sheet: legs", view_nobody="view: without the body", view_behind="view: hair from behind")
PAINTER = {"nano_banana_3": "Nano Banana 3", "google/gemini-nano-banana-3": "Nano Banana 3", "gemini-nano-banana-3": "Nano Banana 3", "gpt_image_2_6": "GPT Image 2.6", "openai/gpt-image-2.6-sunburst": "GPT Image 2.6", "gpt-image-2.6-sunburst": "GPT Image 2.6", "seedream_5_5": "Seedream 5.5"}
GATES = dict(place="Is every part where it belongs?", veil="Is the paint solid?", cut="Was a part sliced off where something covered it?", hole="Is there a hole where something lay on it?", double="Is anything drawn twice?", spill="Did a part grow past its outline?", nape="Does the inner hair hang too low?", pair="Are both eyes there?",
             restack="Do all parts together give the master back?", finish="Did our own code damage good paint?", rest="Does the finished model look like the master?", bare="Does an unfinished edge come into view?", fold="Does anything turn inside out?", stretch="Does anything stretch like rubber?", seam="Do joined pieces stay joined?",
             ghost="Does the inner hair look out behind?", travel="Does back hair stay behind the head?", gap="Is there a hole under the chin?", bend="Do strands curve evenly?", seat="Does what she wears sit on her head?", stand="Do the feet stay put, do arms keep their length?", turn="Does the face turn like a solid?", gaze="Do both pupils stay visible?",
             shut="Do the eyes close fully?", leak="Is all of the eye gone when it is shut?", **{"ghost lash": "Is there one lash at a time in a blink?"}, window="Does the wall show through the head in a turn?", shade="Are all tones the master's? (A note, not a fault.)", backdrop="Did every part leave its backdrop behind?", ring="Are the eye whites free of ink?", frame="Is the lower lash only that?", chest="Does the chest lie where a chest is?", lid="Is there skin between lash and eye?", physics="Does everything that swings swing, and stop?", size="Is the file small enough?")
nice = lambda k: NICE.get(k) or (f"view repaired for the {NICE.get(k.split('@')[1], k.split('@')[1])}" if "@" in k else k.replace("_", " "))
esc = html.escape


BESIDE = None                                                                             # a folder: pictures and films are files in it, for a page on the web. None: inside the page, so it is one file


def uri(b, t):
    if BESIDE is None: return f"data:{t};base64," + base64.b64encode(b).decode()
    f = BESIDE / f"{hashlib.sha256(b).hexdigest()[:12]}.{t.split('/')[1]}"; f.parent.mkdir(parents=True, exist_ok=True); f.write_bytes(b); return f"{BESIDE.name}/{f.name}"


def pic(im, h=None, w=None, q=80):
    if not isinstance(im, Image.Image): im = Image.fromarray(im)
    s = min((h or 1e9) / im.height, (w or 1e9) / im.width, 1.0); im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS) if s < 1 else im; o = io.BytesIO(); im.save(o, "WEBP", quality=q, method=4); return uri(o.getvalue(), "image/webp")


def clip(src, h, crf=25, fps=None):
    with tempfile.TemporaryDirectory() as t: o = Path(t) / "v.mp4"; subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-vf", f"scale=-2:{h}" + (f",fps={fps}" if fps else ""), "-c:v", "libx264", "-preset", "fast", "-crf", str(crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", str(o)], check=True); return uri(o.read_bytes(), "video/mp4")


class Run:
    """what a run has kept: every paid picture in order, its request, and which of them are in the model"""
    def __init__(self, cast):
        self.c = cast; self.all = []; self.cost = 0.0; self.unit = "credits"; from .painter import config; P = config().get("painter", {})
        for sheet, d in [("", cast.run)] + [(s.sheet, s.run) for s in cast.sheets()]:
            if not (d / "spend.jsonl").exists(): continue
            src = {json.loads(f.read_text()).get("source") for f in (d / "cels").glob("*.json") if not f.name.startswith(".")}
            for l in (d / "spend.jsonl").read_text().splitlines():
                j = json.loads(l)
                if j.get("adjust"): self.cost += j["cost"]; continue                      # what the provider really charged, against the estimate
                f = d / "cache" / f"{j['label'].replace('/', '_')}-{j['key']}.png"; t = f.with_suffix(".txt"); self.cost += j.get("cost", 0); self.unit = P.get(j["painter"], {}).get("unit", self.unit)
                if not f.exists(): continue
                req = t.read_text() if t.exists() else ""; m = re.search(r"THE LAST TRY WAS REJECTED\. (.*)", req, re.S); self.all.append(dict(t=j["t"], sheet=sheet, label=j["label"], file=f, by=PAINTER.get(P.get(j["painter"], {}).get("model"), j["painter"]), req=req, ticket=m.group(1).strip() if m else "", kept=f.name in src))
        self.all.sort(key=lambda p: p["t"]); self._last = {}
        for p in self.all: self._last[p["sheet"], p["label"]] = p
        for lab, target in (("master", cast.master), ("whole", cast.run / "whole.png")):      # a candidate that was picked: the one that looks like what came of it
            z = [p for p in self.all if p["label"] == lab]
            if z and target.exists(): m = self.small(target); min(z, key=lambda p: float(np.abs(self.small(p["file"]) - m).mean()))["kept"] = True
        for (s, lab), p in self._last.items():
            if lab.startswith(("sheet_", "view_")) or lab == "master_sharp": p["kept"] = True

    @staticmethod
    def small(f): return np.asarray(Image.open(f).convert("RGB").resize((90, 120)), float)

    def of(self, *labels, sheet=None): return [p for p in self.all if p["label"] in labels and (sheet is None or p["sheet"] == sheet)]

    def minutes(self): from datetime import datetime as D; a, b = (D.fromisoformat(self.all[i]["t"]) for i in (0, -1)); return round((b - a).total_seconds() / 60)


def content(files, pad=.04):
    """one window round the paint of several pictures of the same part, as shares of the canvas"""
    B = []
    for f in files:
        a = Image.open(f).convert("RGBA").resize((300, 400)).getchannel("A").point(lambda v: 255 * (v > 40)).getbbox()
        if a: B.append(a)
    if not B: return 0, 0, 1, 1
    b = np.array(B, float) / [300, 400, 300, 400]; return max(b[:, 0].min() - pad, 0), max(b[:, 1].min() - pad, 0), min(b[:, 2].max() + pad, 1), min(b[:, 3].max() + pad, 1)


def crop(f, b): im = Image.open(f).convert("RGBA") if not isinstance(f, Image.Image) else f; return im.crop((int(b[0] * im.width), int(b[1] * im.height), int(b[2] * im.width), int(b[3] * im.height)))


def shade(S, k, box, w, value, lo, hi, cmap=cv2.COLORMAP_TURBO):
    """the exported model in pose k, every point coloured by a number of its own; the drawing's lines stay visible"""
    strip = cv2.cvtColor(cv2.applyColorMap(np.arange(256, dtype=np.uint8)[None], cmap), cv2.COLOR_BGR2RGB); tex = np.dstack([strip, np.full((1, 256), 255, np.uint8)]); x0, y0, x1, y1 = box; f = w / (x1 - x0); h = int(round((y1 - y0) * f)); c = np.zeros((h, w, 4), np.float32)
    for id, a in S.layers(k, box, w):
        d = S.ids.index(id); b, z = np.zeros((h, w, 4), np.float32), np.zeros((h, w), np.uint8); v = np.clip((value(id) - lo) / (hi - lo), 0, 1) * 255; _tri(b, z, (S.points(k, id) - [x0, y0]) * f, np.c_[v + .5, np.full(len(v), .5)], S.T[d], tex, w, h)
        al = a[..., 3:]; lum = (a[..., :3] @ [.3, .59, .11])[..., None]; col = b[..., :3] * (.18 * al + .82 * lum); c = np.dstack([col, al]) + c * (1 - al)
    return (c * 255).clip(0, 255).astype(np.uint8)


def wires(S, k, box, w):
    """the meshes of pose k over a faded drawing"""
    x0, y0, x1, y1 = box; f = w / (x1 - x0); h = int(round((y1 - y0) * f)); c = np.zeros((h, w, 4), np.float32)
    for id, a in S.layers(k, box, w):
        ln = np.zeros((h, w), np.uint8); P = ((S.points(k, id) - [x0, y0]) * f * 16).round().astype(np.int32); cv2.polylines(ln, [P[t] for t in S.T[S.ids.index(id)]], True, 255, 1, cv2.LINE_AA, 4); l = (ln / 255.)[..., None] * a[..., 3:] * .75; a = np.dstack([a[..., :3] * .35 + .62 * a[..., 3:], a[..., 3:]]); a[..., :3] = a[..., :3] * (1 - l) + np.array([.80, .16, .12]) * l; c = a + c * (1 - a[..., 3:])
    return (c * 255).clip(0, 255).astype(np.uint8)


def layers(cast, S, width):
    """the model's layers at rest, the pieces of one part together: [(name, picture, window in shares)]"""
    info = json.loads((cast.run / "model/parts.json").read_text()); who = {**{i: k.removesuffix("_over") for i, k in info["cels"].items()}, **{i: q.removesuffix("_over") for i, (s, q) in (info.get("sheets") or {}).items()}}; out = collections.OrderedDict()
    for id, a in S.layers(0, S.full, width):
        k = who.get(id) or ("mouth" if id.startswith(("Mouth", "Line", "Lip", "Teeth", "Tongue")) else "under the eyes" if id.startswith("Under") else "shadow of the fringe" if id == "HairShadow" else "cheeks")
        if k in ("cheeks", "under the eyes"): continue
        out[k] = a.copy() if k not in out else a + out[k] * (1 - a[..., 3:])
    L = []
    for k, a in out.items():
        z = a[..., 3] > .02
        if not z.any(): continue
        ys, xs = np.nonzero(z); y0, x0, y1, x1 = ys.min(), xs.min(), ys.max() + 1, xs.max() + 1; p = a[y0:y1, x0:x1]; al = p[..., 3:]; im = np.dstack([np.where(al > .003, p[..., :3] / np.maximum(al, .003), 0), al]); L.append((nice(k), (im * 255).clip(0, 255).astype(np.uint8), (x0 / a.shape[1], y0 / a.shape[0], (x1 - x0) / a.shape[1], (y1 - y0) / a.shape[0])))
    return L


def grown(c, k):
    """what our own code changed on a painted part: added paint in red -> picture, or None when nothing did"""
    a = np.asarray(Image.open(c.cels / f"{k}.png").convert("RGBA")); b = np.asarray(Image.fromarray(gates.cel(c, k) if hasattr(gates, "cel") else cels.rgba(c.cels / f"{k}.png")).resize((a.shape[1], a.shape[0]))); new = (b[..., 3] > 128) & (a[..., 3] < 60)
    if new.sum() < .02 * (a[..., 3] > 128).sum(): return None
    o = b.copy(); o[new, :3] = (.35 * o[new, :3] + .65 * np.array([226, 52, 38])).astype(np.uint8); return Image.fromarray(o), float(new.sum() / max((a[..., 3] > 128).sum(), 1))


def make(cast, web=None):
    """web: a folder for a page on the web (site/build.py): its pictures go into assets/ there"""
    global BESIDE; BESIDE = Path(web) / "assets" if web else None
    r = Run(cast); c = cast
    if not r.all: raise SystemExit(f"kirie: runs/{cast.name} has kept no pictures of its making (the demo comes without them): there is no story to tell")
    name = c.t.get("name", c.name); B = []; BOX = []                # BOX: the pictures of the lightbox
    def add(p, cls=""):                                                                    # one paid picture, whole; a click shows it large, with its request
        BOX.append(dict(src=pic(Image.open(p["file"]), 1000, q=76), t=nice(p["label"]), m=f"{p['t'][11:16]}, {p['by']}" + (", used" if p["kept"] else ", not used"), r=p["req"])); p["i"] = len(BOX) - 1
    for p in r.all: add(p)
    shot = lambda p, cap="", cls="", b=None: f'<figure class="{cls} {"kept" if p["kept"] else "out"}"><button class="cel" data-open="{p["i"]}"><img alt="{esc(nice(p["label"]))}" ' + (f'src="{pic(crop(p["file"], b), 420)}"' if b else f'data-p="{p["i"]}"') + f'></button><figcaption>{cap}</figcaption></figure>'
    ch = lambda n, title, text, body: B.append(f'<section><header><b>{n:02d}</b><div><h2>{title}</h2><p>{text}</p></div></header>{body}</section>')
    far = c.sheets(); made = {(p["sheet"], p["label"]) for p in r.all}; n = 0; sh = c.run / "sheets"; own = [k for k in c.order if k in c.parts and not c.parts[k].get("derived")]

    M = r.of("master"); sharp = r.of("master_sharp")
    n += 1; ch(n, "She is drawn once more, from the front", f"The picture may have any pose and any background. Everything later is measured against this one drawing, so this is where somebody looks hard. " + (f"{len(M)} candidates were drawn; the one that was still her was picked." if len(M) > 1 else "One was drawn, and it was still her.") + (" Then it was drawn again, line for line, at full size." if sharp else ""), f'<div class="row"><figure style="flex-grow:1.12"><img alt="the reference" src="{pic(Image.open(c.run / "ref.png").convert("RGB"), 900)}"><figcaption>what went in</figcaption></figure>' + "".join(shot(p, f'{p["by"]}<em>{"picked" if p["kept"] else "passed over"}</em>') for p in M) + "</div>" + _slide(c, sharp))
    toml = (c.run / "cast.toml").read_text(); extra = [k for k in own if k not in gates.STANDARD]; parts = own + [f"{s.sheet}: {k}" for s in far for k in s.parts if not s.parts[k].get("derived")]
    n += 1; ch(n, "Somebody says what she is made of", f"The only file written by hand. It names what moves by itself ({', '.join(nice(k) for k in extra) or 'nothing special here'}), what hangs, and what she wears below the picture's edge. {len(parts)} parts in all.", f'<pre>{esc(_excerpt(toml))}</pre><details><summary>The whole file, {len(toml.splitlines())} lines</summary><pre>{esc(toml)}</pre></details>')
    V = [p for p in r.all if p["label"].startswith("view_")]
    if V: n += 1; ch(n, "Things are taken away before parts are asked for", "A painter who sees a shoulder in front of the hair stops at the shoulder, whatever the request says. So the body is taken off first, as an ordinary picture, and the hair behind it is painted from that.", '<div class="row">' + "".join(shot(p, f'{nice(p["label"])}<em>{p["t"][11:16]}</em>') for p in V) + "</div>")
    head = [k for k in own if k not in FEATURES and ("", k) in made]; eyes = [k for k in FEATURES if ("", k) in made]; last = lambda s, k: next((p for p in reversed(r.of(k, sheet=s)) if p["kept"]), r.of(k, sheet=s)[-1])
    n += 1; ch(n, "Every part is painted whole", "Never cut out. Each part is asked for alone, at exactly its place, with the side nobody sees drawn in: the skull under the hair, the neck behind the chin, the root of every lock.", '<div class="grid">' + "".join(shot(last("", k), nice(k), b=content([last("", k)["file"]])) for k in head) + "</div>")
    if eyes: tile = c.run / "tile_face.png"; n += 1; ch(n, "The eyes come from a magnifying glass", "The face is enlarged before its small parts are painted, so a lash has more pixels than the drawing it belongs to. The closed lash appears in no picture of her: it is new.", '<div class="eyes">' + (f'<figure class="tile"><img alt="the enlarged face" src="{pic(Image.open(tile).convert("RGB"), 760)}"><figcaption>the enlarged face</figcaption></figure>' if tile.exists() else "") + '<div class="grid wide">' + "".join(shot(last("", k), nice(k), b=content([last("", k)["file"]], .05)) for k in eyes) + "</div></div>")
    G = collections.OrderedDict()
    for p in r.all:
        if not p["label"].startswith(("view_", "sheet_", "master", "whole")): G.setdefault((p["sheet"], p["label"]), []).append(p)
    back = sorted([(k, v) for k, v in G.items() if any(p["ticket"] for p in v)], key=lambda x: -len(x[1])); rej = sum(bool(p["ticket"]) for p in r.all)
    if back:
        rows = ""
        for (s, k), v in back[:4]: b = content([p["file"] for p in v]); rows += f'<h3>{nice(k).capitalize()}, {len(v)} tries</h3><div class="tries">' + "".join(shot(p, ("<q>" + esc(_short(p["ticket"])) + "</q>" if p["ticket"] else "<i>first try</i>" if j == 0 else "<i>painted again: the picture it is traced from had changed</i>") + f'<em>{p["t"][11:16]}{", kept" if p["kept"] else ""}</em>', b=b) for j, p in enumerate(v)) + "</div>"
        n += 1; ch(n, "What is wrong goes back, with an address", f"Every part is measured, not admired. A fault becomes a ticket that says where it is, in percent of the picture, and what has to be there. {rej} of the {len(r.all)} pictures were painted on such a ticket. Under each try is the ticket it answered.", rows)
    if far:
        st = c.run / "whole_start.png"; W = r.of("whole"); sheetp = [r._last["", f"sheet_{s.sheet}"] for s in far if ("", f"sheet_{s.sheet}") in r._last]
        n += 1; ch(n, "The drawing is finished down to the shoes", "Asking for a whole figure at once costs half of the face. So the painter is told that the artist stopped at the hips, and draws on in the same hand.", '<div class="row tall">' + (f'<figure><img alt="the unfinished drawing" src="{pic(Image.open(st).convert("RGB"), 900)}"><figcaption>what the painter was given</figcaption></figure>' if st.exists() else "") + "".join(shot(p, f'{p["by"]}<em>{"picked" if p["kept"] else "passed over"}</em>') for p in W) + "".join(shot(p, nice(p["label"])) for p in sheetp) + "</div>")
        n += 1; ch(n, "And taken apart the same way", "Two sheets at full size, one for torso and arms, one for the legs, each with its own parts.", '<div class="grid big">' + "".join(shot(last(s.sheet, k), nice(k), b=content([last(s.sheet, k)["file"]])) for s in far for k in s.parts if (s.sheet, k) in made) + "</div>")
    ad = [(nice(k), g) for s, K in [(c, [k for k in own if k not in FEATURES and ("", k) in made])] + [(s, [k for k in s.parts if (s.sheet, k) in made]) for s in far] for k in K if not (far and s is c and k == "body") and (g := grown(s, k))]
    m3 = next((c.run / "model/export").glob("*.model3.json")); f = json.loads((c.run / "face.json").read_text()); hd = f["head"]; R, cx = hd["R"], hd["cx"]; S = Shot(m3, [{}, {"ParamAngleX": 30}, {"ParamAngleX": -30}, {"ParamAngleX": 22, "ParamAngleY": 12}]); box = (cx - 1.75 * R, hd["crown"] - .95 * R, cx + 1.75 * R, hd["chin"] + .75 * R)
    if (sh / "mouth.jpg").exists(): n += 1; ch(n, "The mouth is drawn by code", "Two numbers, how open and which form, in the character's own ink and line width. So it goes from a pout to a laugh without ever fading from one picture into another.", f'<img class="strip" alt="twelve mouth shapes" src="{pic(Image.open(sh / "mouth.jpg"), w=1500)}">')
    if ad: n += 1; ch(n, "Code finishes the hidden edges", "Where a part still stops short under something else, code lets it grow on and closes it with the character's own ink. Added paint is red here; at rest none of it shows.", '<div class="grid">' + "".join(f'<figure><span class="cel"><img alt="{esc(k)}" src="{pic(crop(g[0], _bbox(g[0])), 460)}"></span><figcaption>{k}<em>{100 * g[1]:.0f}% more paint</em></figcaption></figure>' for k, g in ad) + "</div>")
    deep = lambda id: (S.points(1, id)[:, 0] - S.points(2, id)[:, 0]) / (2 * np.sin(YAW) * R); lo, hi = -.1, 1.75
    n += 1; ch(n, "The flat drawing gets a shape", "Eyes, lids, mouth and jaw are measured on the parts. Then every point gets a depth, and a turn of the head is the turn of that solid. This is why hair, ears and earrings go where they should.", '<div class="row three">' + f'<figure><img alt="measured landmarks" src="{pic(Image.open(c.run / "face.jpg"), 900)}"><figcaption>measured, not guessed</figcaption></figure>' + f'<figure><span class="cel"><img alt="depth" src="{pic(shade(S, 0, box, 900, deep, lo, hi))}"></span><figcaption>red is near you, blue is behind her</figcaption></figure>' + f'<figure><span class="cel"><img alt="meshes" src="{pic(wires(S, 3, box, 900))}"></span><figcaption>{len(S.ids)} meshes, {sum(S.j["verts"]):,} points, turned</figcaption></figure></div>')
    small_ = {nice(k) for k in FEATURES} | {"mouth", "glasses", "shadow of the fringe"}; L = layers(c, S, 900); asp = (S.full[2] - S.full[0]) / (S.full[3] - S.full[1]); n += 1
    ch(n, "The layers, at rest", f"{len(L)} layers as they lie in the finished file. Pull them apart.", f'<div class="stackbox"><label>together <input id="gap" type="range" min="0" max="100" value="62"> apart</label><label>from the front <input id="yaw" type="range" min="0" max="70" value="48"> from the side</label><div class="scene"><div class="stack" id="stack" style="aspect-ratio:{asp:.4f}">' + "".join(f'<img alt="{esc(k)}" title="{esc(k)}" data-w="{.28 if k in small_ else 1}" style="left:{100 * b[0]:.3f}%;top:{100 * b[1]:.3f}%;width:{100 * b[2]:.3f}%;height:{100 * b[3]:.3f}%" src="{pic(a, q=78)}">' for k, a, b in L) + "</div></div></div>")
    rep = json.loads((c.run / "report.json").read_text()) if (c.run / "report.json").exists() else []
    if rep:
        T = collections.OrderedDict((g, [0, 0]) for g in GATES)
        for x in rep: T.setdefault(x["gate"], [0, 0]); T[x["gate"]][0] += x["ok"]; T[x["gate"]][1] += 1
        ok = sum(x["ok"] for x in rep); bad = [x for x in rep if not x["ok"]]; worst = collections.Counter(x["gate"] for x in bad).most_common(1); n += 1
        ch(n, "The file itself is examined", f"The finished model is loaded again and put through the poses that break models. {ok} of {len(rep)} checks pass." + (f" Most of the rest ({worst[0][1]}) are the same remark: {GATES.get(worst[0][0], worst[0][0]).rstrip('?').lower().replace('do all parts together give', 'all parts together do not quite give')}." if worst and worst[0][1] > 2 and worst[0][0] == "restack" else ""), '<ul class="gates">' + "".join(f'<li class="{"ok" if a == b else "part"}"><span>{esc(GATES.get(g, g))}</span><b>{f"{a}/{b}" if a else f"{b} remark{chr(115) * (b > 1)}"}</b></li>' for g, (a, b) in T.items() if b) + "</ul>")
    turn = Shot(m3, [{"ParamAngleX": x, "ParamEyeBallX": x / 45} for x in (-30, -15, 0, 15, 30)]); strip = np.hstack([np.pad(turn.draw(i, box, 460, bg=(226, 218, 206), smooth=2), ((0, 0), (0, 12 * (i < 4)), (0, 0)), constant_values=22) for i in range(5)]); n += 1
    ch(n, "She moves", "Face tracking, a pointer or physics drive it. Nothing here is drawn frame by frame: it is the exported model file, played back.", '<div class="films">' + "".join(f'<video autoplay loop muted playsinline controls src="{clip(sh / v, h)}"></video>' for v, h in (("film.mp4", 720), ("figure.mp4", 900)) if (sh / v).exists()) + f'</div><img class="strip" alt="the head turning" src="{pic(strip, w=2000)}">' + (f'<img class="strip" alt="expressions" src="{pic(Image.open(sh / "expressions.jpg"), w=1600)}">' if (sh / "expressions.jpg").exists() else ""))
    n += 1; ch(n, "The whole run, minute by minute", f"All {len(r.all)} pictures in the order they came, {r.all[0]['t'][11:16]} to {r.all[-1]['t'][11:16]}. Bright ones are in the model or led to it. Click one to read its request.", '<div class="line">' + "".join(shot(p, f'<em>{p["t"][11:16]}</em>{nice(p["label"])}') for p in r.all) + "</div>")
    facts = [(str(len(r.all)), "pictures painted"), (f"{r.minutes()} min", "from the first to the last"), (f"${r.cost:.2f}" if r.unit == "$" else f"{r.cost:.0f}", "for the pictures" if r.unit == "$" else r.unit), (str(len(L)), "layers"), (f"{sum(S.j['verts']):,}", "points that move")]
    page = (ROOT / "web/story.html").read_text(); hero = f'<figure><img alt="the picture" src="{pic(Image.open(c.run / "ref.png").convert("RGB"), 900)}"><figcaption>in</figcaption></figure><figure><video autoplay loop muted playsinline src="{clip(sh / ("figure.mp4" if (sh / "figure.mp4").exists() else "film.mp4"), 900)}"></video><figcaption>out</figcaption></figure>'
    for k, v in dict(NAME=esc(name), HERO=hero, FACTS="".join(f"<div><b>{a}</b>{b}</div>" for a, b in facts), BODY="\n".join(B), PICS=json.dumps(BOX).replace("</", "<\\/")).items(): page = page.replace(f"<!--{k}-->", v)
    if web: page = page.replace("<!--HEAD-->", '<link rel="stylesheet" href="fonts.css"><meta name="description" content="Every step and every picture of the run that made ' + esc(name) + ' out of one drawing">').replace("<!--NAV-->", '<nav><a href="./">kirie</a><a href="./#yours">Make your own</a><a href="https://github.com/Francesco149/kirie">GitHub</a></nav>').replace("<img ", '<img loading="lazy" ')
    o = Path(web) / f"{c.name}.html" if web else c.run / "story.html"; BESIDE = None; o.write_text(page); print(f"  {o}  {len(page) / 1e6:.1f} MB, {len(r.all)} pictures"); return o


def _bbox(im): b = im.getchannel("A").point(lambda v: 255 * (v > 40)).getbbox(); return b[0] / im.width, b[1] / im.height, b[2] / im.width, b[3] / im.height


def _short(t, n=230):
    t = re.sub(r"\s+", " ", t)
    if len(t) <= n: return t
    cut = t[:n]; i = max(cut.rfind(". "), cut.rfind(": "), cut.rfind("; ")); return (cut[:i + 1] if i > 90 else cut[:cut.rfind(" ")]) + " ..."


def _excerpt(t, blocks=3):
    """the parts that are this character's own, long lines shortened"""
    P = [b.strip() for b in re.split(r"\n(?=\[)", t) if re.match(r"\[parts\.", b)]; own = [b for b in P if re.match(r"\[parts\.(?!hair_|head|body|lash|brow|iris|eye|crease)", b)] or P; return "\n\n".join("\n".join(l if len(l) < 150 else l[:147].rstrip() + "..." for l in b.splitlines()) for b in own[:blocks])


def _slide(c, sharp):
    """the drawing before and after it was drawn again, one over the other"""
    a = c.run / "master_soft.png"
    if not sharp or not a.exists(): return ""
    f = json.loads((c.run / "face.json").read_text()); e = next(iter(f["eyes"].values())); m = Image.open(c.master).convert("RGB"); s = Image.open(a).convert("RGB").resize(m.size, Image.LANCZOS); w = 1.15 * f["head"]["R"]; x, y = f["head"]["cx"], np.mean([q["bot"][1] for q in f["eyes"].values()]); b = tuple(int(v) for v in (x - w, y - .62 * w, x + w, y + .42 * w))
    return f'<div class="slide" style="aspect-ratio:{(b[2] - b[0]) / (b[3] - b[1]):.4f}"><img alt="drawn sharp" src="{pic(m.crop(b), w=1500, q=86)}"><img alt="as it was" class="top" src="{pic(s.crop(b), w=1500, q=86)}"><input aria-label="compare" type="range" min="0" max="100" value="50"><span>picked</span><span>drawn again</span></div>'
