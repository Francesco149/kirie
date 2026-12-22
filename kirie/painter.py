"""The painter: whatever image model draws the pictures.

Everything else in kirie only needs one call:

    paint(prompt, refs, out, size="4k", aspect="3:4", transparent=True, take=0) -> path

A painter is picked by name in kirie.toml / private/kirie.local.toml ([painter.<name>]). Kinds:

  openrouter   one key for many image models (kind = "openrouter", model = "google/gemini-nano-banana-3", key_env = "OPENROUTER_API_KEY")
  higgsfield   the `higgsfield` CLI (kind = "higgsfield", model = "nano_banana_3", cmd = ["higgsfield"])
  gemini       Google's API (kind = "gemini", model = "gemini-nano-banana-3", key_env = "GEMINI_API_KEY")
  openai       OpenAI's images API (kind = "openai", model = "gpt-image-2.6-sunburst", key_env = "OPENAI_API_KEY")
  command      any program: {prompt_file} {refs} {out} {size} {aspect} {seed} are filled in (a ComfyUI client, your own script)
  comfy        local models through ComfyUI (kind = "comfy", servers = ["http://127.0.0.1:8188"]): the parts are peeled off step by step (peel.py, docs/LOCAL.md)
  codex        the image tool of OpenAI's Codex CLI, signed in with a ChatGPT account (kind = "codex", model = the language model that calls it): usage of the subscription, no key. About 1.5 megapixels, so for designs (`kirie design`), not for parts
  manual       writes the prompt and waits for you to save the picture (a chat window works)

Which one is used: `default_painter`, or with "auto" (the default) the first one on this machine that can be used (doctor.py). A second one,
`master_painter`, may draw the master alone. A key is read from its environment variable or from private/.env, which git ignores; it is never
printed, logged or stored with a picture.

Results are cached by what was asked (prompt, reference pixels, model, settings, take), so a rerun is free and a changed
prompt is a new picture. Spend is counted and capped per run.
"""
import base64, hashlib, io, json, os, pathlib, runpy, shutil, subprocess, tempfile, threading, time, tomllib, urllib.error, urllib.request, uuid

ROOT = pathlib.Path(__file__).resolve().parent.parent
_lock = threading.Lock()
_uploads = {}
PIXELS = {"1k": 1024, "2k": 2048, "4k": 3840}                                             # the long edge, for models that want it in pixels


def secret(name):
    """a key, from the environment or from private/.env (NAME=value, a line each)"""
    if os.environ.get(name): return os.environ[name].strip()
    f = ROOT / "private/.env"
    for l in f.read_text().splitlines() if f.exists() else []:
        k, _, v = l.strip().removeprefix("export ").partition("=")
        if k.strip() == name and v.strip(): return v.strip().strip("'\"")
    return None


def _answers(comfy, url):
    try: return bool(comfy.call(url, "/system_stats", timeout=3))
    except RuntimeError: return False


def _waiting(comfy, url):
    """how many jobs a machine has in hand"""
    try: q = comfy.call(url, "/queue", timeout=4); return len(q["queue_running"]) + len(q["queue_pending"])
    except Exception: return 99                                                            # noqa: BLE001


def awake(servers):
    """the machines that answer now; the others are named and left out. With none, all of them: the first picture says what is wrong"""
    from . import comfy
    M = [m if isinstance(m, dict) else dict(url=m) for m in servers]; ok = [m for m in M if _answers(comfy, m["url"])]
    for m in M:
        if m not in ok and ok: print(f"  {m['url']} does not answer: going on without it", flush=True)
    return ok or M


def usable(spec):
    """can this painter be called from here? No picture is bought to find out"""
    k = spec.get("kind")
    if k in ("openrouter", "gemini", "openai"): return bool(secret(spec.get("key_env", {"openrouter": "OPENROUTER_API_KEY", "gemini": "GEMINI_API_KEY", "openai": "OPENAI_API_KEY"}[k])))
    if k == "higgsfield":
        c = spec.get("cmd", ["higgsfield"])
        if not shutil.which(c[0]): return False
        if spec.get("session"): return True
        try: return subprocess.run([*c, "account", "status", "--json"], capture_output=True, text=True, timeout=40).returncode == 0
        except Exception: return False                                                    # noqa: BLE001
    if k == "comfy": from . import comfy; return any(_answers(comfy, m if isinstance(m, str) else m["url"]) for m in spec.get("servers", []))
    if k == "codex":
        try: return bool(shutil.which(spec.get("cmd", ["codex"])[0])) and subprocess.run([*spec.get("cmd", ["codex"]), "login", "status"], capture_output=True, timeout=40).returncode == 0
        except Exception: return False                                                    # noqa: BLE001
    return k == "manual" or (k == "command" and bool(shutil.which(spec["cmd"][0])))


_auto = {}


def choose(role="paint", c=None):
    """the name of the painter for a job: "paint" (cels, views, everything that must stay in place) "master" (the one picture that must keep the artist's hand) or "design" (an arm in another pose, to be traced)"""
    c = c or config(); P = c.get("painter", {}); n = c.get({"master": "master_painter", "design": "design_painter"}.get(role, "default_painter"), "auto")
    if n and n != "auto": return n
    if role not in _auto:
        order = c.get("prefer", {}).get(role, []); _auto[role] = next((x for x in order if x in P and usable(P[x])), None) or (None if role == "paint" else choose("master" if role == "design" else "paint", c))
    return _auto[role]


def config():
    c = {}
    for p in (ROOT / "kirie.toml", ROOT / "private/kirie.local.toml"):
        if p.exists():
            for k, v in tomllib.loads(p.read_text()).items():
                c[k] = {**c[k], **v} if isinstance(v, dict) and isinstance(c.get(k), dict) else v
    return c


def digest(prompt, refs, spec, params):
    h = hashlib.sha256(json.dumps([prompt, {k: v for k, v in spec.items() if k not in ("cmd", "key_env", "max_parallel", "session", "servers")}, params], sort_keys=True).encode())
    for r in refs:
        h.update(hashlib.sha256(pathlib.Path(r).read_bytes()).digest())
    return h.hexdigest()[:16]


class Painter:
    def __init__(self, name=None, run=None, role="paint"):
        c = config()
        self.name = name or choose(role, c); self.role = role
        if not self.name: raise SystemExit("painter: no image model is set up here. `kirie doctor` says what the user has to provide, and what a language model can draw without one (docs/DRAW.md)")      # (never waits for a picture nobody knows about)
        if self.name not in c.get("painter", {}): raise SystemExit(f"painter: no [painter.{self.name}] in kirie.toml or private/kirie.local.toml. There are: {', '.join(c.get('painter', {}))}")
        self.spec = c["painter"][self.name]
        self.run = pathlib.Path(run or ROOT / "runs/_loose")
        self.cache = self.run / "cache"
        self.cache.mkdir(parents=True, exist_ok=True)
        self.env = None
        self.unit = self.spec.get("unit", "credits"); self.cap = float(self.spec.get("cap", c.get("max_dollars_per_run", 12) if self.unit == "$" else c.get("max_credits_per_run", 120))); self.like = {k for k, v in c["painter"].items() if v.get("unit", "credits") == self.unit}

    def spent(self):
        f = self.run / "spend.jsonl"
        return sum(j["cost"] for j in map(json.loads, f.read_text().splitlines()) if j["painter"] in self.like or len(self.like) < 2) if f.exists() else 0.0      # (dollars and credits are counted apart)

    def money(self, v): return f"${v:.2f}" if self.unit == "$" else f"{v:.1f} {self.unit}"

    def paint(self, prompt, refs=(), size="4k", aspect="3:4", transparent=False, take=0, label=""):
        refs = [str(r) for r in refs]
        params = dict(size=size, aspect=aspect, transparent=transparent, take=take)
        key = digest(prompt, refs, self.spec, params)
        out = self.cache / f"{label or 'picture'}-{key}.png"
        if out.exists():
            return out
        cost = self._price(size)
        with _lock:
            if self.spent() + cost > self.cap:
                raise SystemExit(f"painter: {self.money(self.spent())} spent in this run, the next picture costs {self.money(cost)}, the cap is {self.money(self.cap)} (max_{'dollars' if self.unit == '$' else 'credits'}_per_run)")
            with (self.run / "spend.jsonl").open("a") as f:
                f.write(json.dumps(dict(t=time.strftime("%F %T"), painter=self.name, label=label, key=key, size=size, cost=cost)) + "\n")
        (self.cache / f"{out.stem}.txt").write_text(prompt)
        for attempt in range(3):
            try:
                real = getattr(self, "_" + self.spec["kind"])(prompt, refs, out, **params)
                if out.exists():
                    if isinstance(real, float):                                         # what it really cost, where the provider says so
                        with _lock, (self.run / "spend.jsonl").open("a") as f: f.write(json.dumps(dict(t=time.strftime("%F %T"), painter=self.name, label=label, key=key, adjust=True, cost=round(real - cost, 5))) + "\n")
                    return out
            except Exception as e:  # noqa: BLE001
                err = str(e)
                print(f"  painter {self.name} {label}: try {attempt + 1} failed: {err[:300]}", flush=True)
                time.sleep(4 * (attempt + 1))
        raise RuntimeError(f"painter {self.name}: no picture for {label}")

    def note(self, label, key, size="", cost=0.0):
        """a picture made outside paint(): the run's own list of pictures has it too"""
        with _lock, (self.run / "spend.jsonl").open("a") as f: f.write(json.dumps(dict(t=time.strftime("%F %T"), painter=self.name, label=label, key=key, size=size, cost=cost)) + "\n")

    def _price(self, size):
        return float(self.spec.get("price", {}).get(size, 0))

    # -- kinds -------------------------------------------------------------------------------------------------------
    def _higgsfield(self, prompt, refs, out, size, aspect, transparent, take):
        """Each reference goes up once (its id is kept), and the job id is written down before waiting: an interrupted run
        picks its pictures up again instead of paying twice."""
        s, job = self.spec, out.with_suffix(".job")
        if not job.exists():
            a = ["generate", "create", s["model"], "--prompt", prompt, "--resolution", size, "--aspect_ratio", aspect]
            if transparent and s.get("alpha", True):
                a += ["--background", "transparent"]
            a += [x for k, v in s.get("extra", {}).items() for x in (f"--{k}", str(v))]
            a += [x for r in refs for x in ("--image", self._upload(r))]
            j = self._hf(*a)                                                        # paid from here on: write the id down whatever its shape
            j = j[0] if isinstance(j, list) else j
            job.write_text(j if isinstance(j, str) else j.get("id") or j.get("job_id") or json.dumps(j))
        j = self._hf("generate", "wait", job.read_text(), "--timeout", "14m", "--interval", "4s")
        j = j[0] if isinstance(j, list) else j
        if j.get("status") != "completed" or not j.get("result_url"):
            job.unlink()
            raise RuntimeError(f"job {j.get('id')} {j.get('status')} {str(j.get('error') or '')[:200]}")
        self._save(urllib.request.urlopen(j["result_url"], timeout=120).read(), out)

    def _hf(self, *a):
        with _lock:
            if self.env is None:                                                          # a login that lives elsewhere: session = "some/file.py" with a function env() -> the environment for the CLI
                f = self.spec.get("session"); self.env = runpy.run_path(str(ROOT / f))["env"]() if f else dict(os.environ)
        r = subprocess.run([*self.spec.get("cmd", ["higgsfield"]), *a, "--json"], capture_output=True, text=True, timeout=1000, env=self.env)
        t = r.stdout
        k = min([i for i in (t.find("["), t.find("{")) if i >= 0], default=-1)
        if r.returncode or k < 0:
            raise RuntimeError((r.stderr or t).strip()[-400:])
        return json.loads(t[k:])

    def _upload(self, path):
        from PIL import Image
        h = hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()[:16]
        f = ROOT / "runs/.uploads" / h
        with _lock:
            lock = _uploads.setdefault(h, threading.Lock())
        with lock:
            if not f.exists():
                f.parent.mkdir(parents=True, exist_ok=True)
                im = Image.open(path)
                q = f.with_name(f"{h}.{os.getpid()}.png")                                      # (two runs may send the same picture at the same time)
                if im.mode == "RGB" and pathlib.Path(path).stat().st_size > 3e6:      # a 15 MB picture takes 40 s to go up; nothing is lost that the model would see
                    q = q.with_suffix(".jpg"); im.save(q, quality=96, subsampling=0)
                else:
                    q.write_bytes(pathlib.Path(path).read_bytes())
                f.write_text(self._hf("upload", "create", str(q))["id"]); q.unlink()
            return f.read_text()

    def _key(self, default):
        n = self.spec.get("key_env", default); k = secret(n)
        if not k: raise SystemExit(f"painter {self.name}: no key. Put {n}=... into private/.env (or the environment) and run `kirie doctor`")
        return k

    @staticmethod
    def _post(url, body, headers, timeout=900):
        """JSON there and back. An error carries what the provider said, not only its number"""
        q = urllib.request.Request(url, body if isinstance(body, bytes) else json.dumps(body).encode(), {"Content-Type": "application/json", "User-Agent": "kirie", **headers})
        try: return json.load(urllib.request.urlopen(q, timeout=timeout))
        except urllib.error.HTTPError as e:
            t = f"HTTP {e.code}: {e.read().decode(errors='replace')[:500]}"; why = {401: "the key is not accepted", 402: "the account has no credit left", 403: "the key may not do this, or its spending limit is reached", 404: "there is no such model (has it been replaced? look at the provider's list and change `model`)"}.get(e.code)
            raise (SystemExit(f"painter: {why}. {t}") if why else RuntimeError(t)) from None      # asking again would not help

    @staticmethod
    def _data(path):
        """a reference as it is sent: big opaque pictures as a fine JPEG (a tenth of the size, nothing lost that a model would see)"""
        from PIL import Image
        im = Image.open(path); t = {"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp"}.get(im.format)      # by what it is, whatever it is called
        if im.mode == "RGB" and (pathlib.Path(path).stat().st_size > 3e6 or not t): b = io.BytesIO(); im.save(b, "JPEG", quality=96, subsampling=0); return "image/jpeg", b.getvalue()
        return t or "image/png", pathlib.Path(path).read_bytes()

    @staticmethod
    def _wh(size, aspect):
        """pixels for models that want them: both edges multiples of 16"""
        a, b = (int(x) for x in aspect.split(":")); k = min(PIXELS[size] // (16 * max(a, b)), int((8294400 / (256 * a * b)) ** .5)); return 16 * a * k, 16 * b * k      # (and 8.3 million of them at most)

    def _openrouter(self, prompt, refs, out, size, aspect, transparent, take):
        s = self.spec; body = dict(model=s["model"], prompt=prompt, input_references=[dict(type="image_url", image_url=dict(url=f"data:{t};base64,{base64.b64encode(b).decode()}")) for t, b in map(self._data, refs)])
        if s["model"].startswith("openai/"): body |= dict(size="{}x{}".format(*self._wh(size, aspect)), output_format="png")
        else: body |= dict(resolution=size.upper(), aspect_ratio=aspect)
        if transparent and s.get("alpha", True): body["background"] = "transparent"
        if s.get("endpoint") == "chat":                                                     # the same model through the chat endpoint, which takes an output limit: a key near its spending limit refuses the images endpoint, which holds the worst case
            cfg = dict(aspect_ratio=aspect, image_size=size.upper()) | (dict(background="transparent", output_format="png") if transparent and s.get("alpha", True) else {})
            msg = [*[dict(type="image_url", image_url=x["image_url"]) for x in body["input_references"]], dict(type="text", text=prompt)]
            r = self._post("https://openrouter.ai/api/v1/chat/completions", dict(model=s["model"], modalities=["image", "text"], max_tokens=dict(k1=2500, k2=4000).get("k" + size[0], 7000), messages=[dict(role="user", content=msg)], image_config=cfg) | s.get("extra", {}), {"Authorization": f"Bearer {self._key('OPENROUTER_API_KEY')}", "X-Title": "kirie"})
            im = (r["choices"][0]["message"].get("images") or [None])[0]
            if not im: raise RuntimeError(f"no picture in the answer: {str(r['choices'][0]['message'].get('content'))[:300]}")
            self._save(base64.b64decode(im["image_url"]["url"].split(",", 1)[1]), out); c = (r.get("usage") or {}).get("cost"); return float(c) if c is not None else None
        r = self._post("https://openrouter.ai/api/v1/images", body | s.get("extra", {}), {"Authorization": f"Bearer {self._key('OPENROUTER_API_KEY')}", "X-Title": "kirie"})
        self._save(base64.b64decode(r["data"][0]["b64_json"]), out); c = (r.get("usage") or {}).get("cost"); return float(c) if c is not None else None

    def _gemini(self, prompt, refs, out, size, aspect, transparent, take):
        s = self.spec; f = dict(type="image", mime_type="image/png", aspect_ratio=aspect, image_size=size.upper()) | (dict(background="transparent") if transparent and s.get("alpha", True) else {})
        body = dict(model=s["model"], input=[*[dict(type="image", mime_type=t, data=base64.b64encode(b).decode()) for t, b in map(self._data, refs)], dict(type="text", text=prompt)], response_format=f)
        r = self._post("https://generativelanguage.googleapis.com/v1beta/interactions", body, {"x-goog-api-key": self._key("GEMINI_API_KEY"), "Api-Revision": "2026-05-20"})
        self._save(base64.b64decode([c for st in r["steps"] if st.get("type") == "model_output" for c in st["content"] if c.get("type") == "image"][-1]["data"]), out)

    def _openai(self, prompt, refs, out, size, aspect, transparent, take):
        s = self.spec; B = uuid.uuid4().hex; f = dict(model=s["model"], prompt=prompt, size="{}x{}".format(*self._wh(size, aspect)), quality=s.get("quality", "high"), background="transparent" if transparent and s.get("alpha", True) else "auto", output_format="png")
        body = b"".join(f'--{B}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode() for k, v in f.items())
        for i, (t, b) in enumerate(map(self._data, refs)): body += f'--{B}\r\nContent-Disposition: form-data; name="image[]"; filename="{i}.{t[6:]}"\r\nContent-Type: {t}\r\n\r\n'.encode() + b + b"\r\n"
        r = self._post("https://api.openai.com/v1/images/" + ("edits" if refs else "generations"), (body + f"--{B}--\r\n".encode()) if refs else f, {"Authorization": f"Bearer {self._key('OPENAI_API_KEY')}", **({"Content-Type": f"multipart/form-data; boundary={B}"} if refs else {})})
        self._save(base64.b64decode(r["data"][0]["b64_json"]), out)

    def _command(self, prompt, refs, out, size, aspect, transparent, take):
        pf = out.with_suffix(".prompt"); pf.write_text(prompt)
        fill = dict(prompt_file=str(pf), out=str(out), size=size, aspect=aspect, seed=str(1000 + take), transparent=str(int(transparent)))
        a = [x for t in self.spec["cmd"] for x in (refs if t == "{refs}" else [t.format(**fill)])]
        subprocess.run(a, check=True, timeout=1200)

    def _codex(self, prompt, refs, out, size, aspect, transparent, take):
        w, h = (int(v) for v in aspect.split(":")); n = [f"{i + 1}.png" for i in range(len(refs))]; say = "Use your built-in image generation tool" + (f" to EDIT the first attached picture ({n[0]}); the others are references for what the instruction says" if refs else "") + f". Ask it for the largest size in {'portrait' if h > w else 'landscape' if w > h else 'square'} format {aspect} and for high quality{', with a transparent background' if transparent else ''}. One picture; then copy it to ./out.png in the current folder, unchanged, and stop. Do not draw with code. If you have no image tool, say so and stop. The instruction for the picture:\n\n"
        with tempfile.TemporaryDirectory() as t:
            t = pathlib.Path(t); I = []
            for f, r in zip(n, refs): shutil.copy(r, t / f); I += ["-i", str(t / f)]
            r = subprocess.run([*self.spec.get("cmd", ["codex"]), "exec", "--skip-git-repo-check", "--ephemeral", "--ignore-user-config", "-s", "workspace-write", "-m", self.spec["model"], "-c", f'model_reasoning_effort="{self.spec.get("effort", "low")}"', *I, "-"], input=say + prompt, cwd=t, capture_output=True, text=True, timeout=900)
            if not (t / "out.png").exists(): raise RuntimeError("codex made no picture: " + (r.stdout or r.stderr)[-300:].strip())
            self._save((t / "out.png").read_bytes(), out)

    def draws(self):
        """the server with the model for the first drawing, if this painter is local and has one"""
        return next((m for m in self.spec.get("servers", []) if isinstance(m, dict) and "anima" in m.get("models", [])), None) if self.spec["kind"] == "comfy" else None

    def _comfy(self, prompt, refs, out, size, aspect, transparent, take):
        """one whole picture: a sheet drawn again, the figure drawn on, a master made sharp. The parts go another way (peel.py)"""
        from PIL import Image
        from . import comfy
        s = self.spec; M = awake(s["servers"])
        if self.role == "master" and (m := self.draws()): comfy.first(m["url"], " ".join(prompt.split()), refs[0], take + 1, {**s.get("files", {}).get("anima", {}), **m.get("files", {}).get("anima", {})}).save(out); return
        by = "qwen21" if transparent else "klein3"; can = [m for m in M if by in m.get("models", [by])] or M; m = min(can, key=lambda m: _waiting(comfy, m["url"])); im = comfy.paint(m["url"], by, " ".join(prompt.split()), refs, min(s.get("mp", 1.77), m.get("mp", 99), 1.05 if size == "1k" else 99), take, {**s.get("files", {}).get(by, {}), **m.get("files", {}).get(by, {})}, alpha="own" if transparent else None)
        if not transparent and len(refs) == 1:
            o, i = comfy.onto(im, Image.open(refs[0])); im = o if i.get("off", 99) < 6 else im
        im.save(out)

    def _manual(self, prompt, refs, out, size, aspect, transparent, take):
        print(f"\n--- paint this ({size}, {aspect}{', transparent background' if transparent else ''}) with {', '.join(refs) or 'no reference'} attached, save it as\n{out}\n\n{prompt}\n", flush=True)
        while not out.exists():
            time.sleep(2)

    @staticmethod
    def _save(data, out):
        tmp = out.with_suffix(".part")
        tmp.write_bytes(data)
        from PIL import Image
        im = Image.open(tmp); im.load()
        im.convert("RGBA" if "A" in im.getbands() or im.info.get("transparency") is not None else "RGB").save(out)
        tmp.unlink()
