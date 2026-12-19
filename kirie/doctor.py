"""kirie doctor: is everything here that a run needs? It looks at this machine, names what is missing and says what to do about it, in words an agent can
pass on to its user. It buys nothing. `--paint` buys two small pictures and measures what a run depends on: does the painter leave every line in its
place, and does it return real transparency? `--json` for a program. Exit code 0: a run can start."""
import json, os, platform, shutil, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
from PIL import Image
from . import painter
from .cast import ROOT
from .model import PIN, TOOL

INSTALL = dict(node=dict(Darwin="brew install node", Linux="your package manager, or https://nodejs.org (20 or later)", Windows="winget install OpenJS.NodeJS.LTS"), ffmpeg=dict(Darwin="brew install ffmpeg", Linux="sudo apt install ffmpeg, or your package manager", Windows="winget install Gyan.FFmpeg"), git=dict(Darwin="xcode-select --install", Linux="your package manager", Windows="winget install Git.Git"))
ASK = """No painter is set up. kirie draws through an image model, and that needs an account of the user's own. Tell the user:

  kirie needs an image model that can edit pictures. The simplest way is one OpenRouter key: it reaches both models that work best here
  (Nano Banana 3 for the parts, GPT Image 2.6 for the first drawing), and you pay per picture.
    1. Open an account at https://openrouter.ai, put 10 to 15 dollars of credit on it (a character took us 3 to 8, mistakes included), and
       make a key at https://openrouter.ai/keys with that amount as its limit.
    2. Open the file private/.env in the kirie folder (a hidden file) and write the key behind   OPENROUTER_API_KEY=
       Do not paste the key into this chat.
    3. Say "done".
  The picture and the drawings made from it are sent to that service.

  Already have something else? GEMINI_API_KEY (parts and first drawing) or OPENAI_API_KEY (first drawing) go into the same file; a signed-in
  Higgsfield CLI is found by itself; any other model, also a local one, can be called by a command of your own; and with
  default_painter = "manual" in private/kirie.local.toml every request can be pasted into a chat window by hand: docs/ADAPT.md."""


def have(cmd, *a):
    if not shutil.which(cmd): return None
    try: return (subprocess.run([shutil.which(cmd), *a], capture_output=True, text=True, timeout=30).stdout or "").strip().splitlines()[0]
    except Exception: return None                                                          # noqa: BLE001


def _env():
    """an empty private/.env, for the user to write a key into"""
    f = ROOT / "private/.env"; f.parent.mkdir(exist_ok=True)
    if not f.exists(): f.write_text("# One key per line, right after the = sign. Leave empty what you do not have. git ignores this file.\nOPENROUTER_API_KEY=\nGEMINI_API_KEY=\nOPENAI_API_KEY=\n"); f.chmod(0o600)


def look():
    """-> [(name, state, what it is, what to do)], state: ok, missing (a run cannot start) or weak (it can, without something)"""
    R = []; add = lambda n, s, w, d="": R.append(dict(name=n, state=s, what=w, do=d)); on = platform.system()
    v = sys.version_info; add("python", "ok" if v >= (3, 11) else "missing", f"{v.major}.{v.minor}", "" if v >= (3, 11) else "Python 3.11 or later: `uv venv --python 3.12`")
    n = have("node", "--version"); ok = bool(n) and int(n.lstrip("v").split(".")[0]) >= 20; add("node", "ok" if ok else "missing", n or "not found", "" if ok else INSTALL["node"].get(on, "https://nodejs.org"))
    for c, why in (("git", "fetches the rig backend"),): w = have(c, "--version"); add(c, "ok" if w else "missing", w or "not found", "" if w else f"{INSTALL[c].get(on, c)} ({why})")
    w = have("ffmpeg", "-version"); add("ffmpeg", "ok" if w else "weak", (w or "not found").split(" Copyright")[0], "" if w else f"{INSTALL['ffmpeg'].get(on, 'ffmpeg')} (without it there are no films)")
    b = (TOOL / "packages/cli/dist/main.js").exists(); at = subprocess.run(["git", "rev-parse", "HEAD"], cwd=TOOL, capture_output=True, text=True).stdout.strip() if b and shutil.which("git") else ""; add("rig backend", "ok" if b and at == PIN else "missing", f"Mochi Maker {at[:10]}" if b else "not built", "" if b and at == PIN else "kirie setup")
    c = painter.config(); P = c.get("painter", {}); can = [k for k, s in P.items() if s.get("kind") != "manual" and painter.usable(s)]
    for role, why in (("paint", "the parts"), ("master", "the first drawing")):
        k = painter.choose(role, c); s = P.get(k, {}); good = k in can; add(f"painter, {why}", "ok" if good else "missing", f"{k}: {s.get('model', s.get('kind', '?'))}" if good else "none", "" if good else "see below")
    for k, s in P.items():                                                                 # local models: is everything there that they need?
        if s.get("kind") != "comfy" or not (k in can or k == c.get("default_painter")): continue
        from . import comfy
        for m in s.get("servers", []):
            m = m if isinstance(m, dict) else dict(url=m); F = {x: {**comfy.FILES[x], **s.get("files", {}).get(x, {}), **m.get("files", {}).get(x, {})} for x in m.get("models", ("klein3", "qwen21"))}
            try: lack = comfy.missing(m["url"], F); add(f"painter {k}", "weak" if lack else "ok", f"{m['url']}: {' and '.join(F)}" if not lack else f"{m['url']} lacks {len(lack)} things", "; ".join(lack) + " (docs/LOCAL.md says where they come from)" if lack else "")
            except RuntimeError as e: add(f"painter {k}", "weak", str(e), "start ComfyUI there, or take the machine out of `servers`")
    if painter.choose("paint", c) in can and P[painter.choose("paint", c)].get("model", "").split("/")[-1].startswith("gpt"): R[-2].update(state="weak", do="GPT Image moves lines a little. It draws fine masters, but parts that do not lie on each other cost repaints: add a key for Nano Banana 3")
    r = c.get("reviewer", {}).get("cmd"); add("second pair of eyes", "ok" if r else "weak", r[0].split("/")[-1] if r else "none", "" if r else "optional: a second model that looks at the result (docs/ADAPT.md), or look at the sheets yourself")
    return R, can


def trial(name=None):
    """two small pictures: a drawing with a part to take away (does the rest stay in place?), then one part alone on nothing (is there real alpha?)"""
    from .cels import drift
    from .painter import Painter
    im = Image.open(ROOT / "examples/suzu/master.jpg").convert("RGB"); w = 1536; im = im.resize((w, round(w * 4 / 3)), Image.LANCZOS); out = {}
    with tempfile.TemporaryDirectory() as t:
        src = Path(t) / "master.png"; im.save(src); P = Painter(name, t)
        a = Image.open(P.paint("CANVAS LOCK. Return the same canvas: same size, same framing, every line at exactly the same pixel position. Take away only the golden bell on the choker; the choker goes on where it was. Nothing else changes.", [src], size="2k", aspect="3:4", label="trial_stay")).convert("RGB").resize(im.size, Image.LANCZOS)
        m = np.asarray(im); p = np.asarray(a); bg = np.median(p[:30].reshape(-1, 3), 0); d = np.array(drift(np.dstack([p, np.where(np.abs(p.astype(int) - bg).max(-1) > 10, 255, 0).astype(np.uint8)]), m)); out["drift"] = round(float(np.percentile(np.hypot(d[:, 2], d[:, 3]), 80)) * 3504 / w, 2) if len(d) else None
        b = Image.open(P.paint("CANVAS LOCK. Return the same canvas, every line at exactly the same pixel position. Return ONLY the two big dark ribbon bows in her hair, complete, with their ink outline. Everything else is gone: fully transparent, no background colour, no glow.", [src], size="2k", aspect="3:4", transparent=True, label="trial_alpha")); alpha = np.asarray(b.getchannel("A")) if "A" in b.getbands() else np.full((4, 4), 255); out["empty"] = round(float((alpha < 8).mean()), 3); out["solid"] = round(float((alpha > 247).mean()), 3); out["spent"] = P.spent(); out["unit"] = P.unit; out["painter"] = P.name
    out["ok"] = out["drift"] is not None and out["drift"] <= 3 and out["empty"] > .5 and out["solid"] > .01; return out


def run(paint=False, as_json=False, name=None):
    R, can = look(); ready = not any(r["state"] == "missing" for r in R); none = any(r["name"].startswith("painter") and r["state"] == "missing" for r in R); T = None
    if paint and not none: T = trial(name); ready &= T["ok"]
    if as_json: print(json.dumps(dict(ready=ready, checks=R, painters=can, trial=T, tell_the_user=ASK if none else None), indent=1)); return ready
    for r in R: print(f"  {dict(ok='ok', weak='--', missing='NO')[r['state']]:3} {r['name']:28} {r['what'][:60]}" + (f"\n      -> {r['do']}" if r["do"] else ""))
    if none: _env(); print("\n" + ASK)
    if T: print(f"\n  trial with {T['painter']}: lines off by {T['drift']} px on a full-size drawing (below 1 is excellent, 3 is the limit); {100 * T['empty']:.0f}% of the part's picture is really transparent; {T['unit'] if T['unit'] == '$' else ''}{T['spent']:.2f}{'' if T['unit'] == '$' else ' ' + T['unit']} spent" + ("" if T["ok"] else "\n  NOT USABLE as it is: " + ("the painter moves the drawing" if (T["drift"] or 9) > 3 else "no real transparency: see alpha in docs/ADAPT.md")))
    print("\n  " + ("ready: kirie new NAME picture.png" if ready else "not ready: do what is named above, then run `kirie doctor` again") + ("" if T or not ready else "\n  (kirie doctor --paint buys two small pictures and measures whether this painter keeps its lines in place. Worth it with a model nobody has tried here)")); return ready
