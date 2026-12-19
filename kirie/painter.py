"""The painter: whatever image model draws the pictures.

Everything else in kirie only needs one call:

    paint(prompt, refs, out, size="4k", aspect="3:4", transparent=True, take=0) -> path

A painter is picked by name in kirie.toml / private/kirie.local.toml ([painter.<name>]). Kinds:

  higgsfield   the `higgsfield` CLI (kind = "higgsfield", model = "nano_banana_3", cmd = ["higgsfield"])
  gemini       Google's API, key in an environment variable (kind = "gemini", model = ..., key_env = "GEMINI_API_KEY")
  openai       OpenAI's images API (kind = "openai", model = ..., key_env = "OPENAI_API_KEY")
  command      any program: {prompt_file} {refs} {out} {size} {aspect} {seed} are filled in (a ComfyUI client, your own script)
  manual       writes the prompt and waits for you to save the picture (a chat window works)

Results are cached by what was asked (prompt, reference pixels, model, settings, take), so a rerun is free and a changed
prompt is a new picture. Spend is counted and capped per run.
"""
import base64, hashlib, json, os, pathlib, runpy, subprocess, threading, time, tomllib, urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
_lock = threading.Lock()
_uploads = {}


def config():
    c = {}
    for p in (ROOT / "kirie.toml", ROOT / "private/kirie.local.toml"):
        if p.exists():
            for k, v in tomllib.loads(p.read_text()).items():
                c[k] = {**c[k], **v} if isinstance(v, dict) and isinstance(c.get(k), dict) else v
    return c


def digest(prompt, refs, spec, params):
    h = hashlib.sha256(json.dumps([prompt, {k: v for k, v in spec.items() if k not in ("cmd", "key_env", "max_parallel", "session")}, params], sort_keys=True).encode())
    for r in refs:
        h.update(hashlib.sha256(pathlib.Path(r).read_bytes()).digest())
    return h.hexdigest()[:16]


class Painter:
    def __init__(self, name=None, run=None):
        c = config()
        self.name = name or c.get("default_painter", "manual")
        self.spec = c.get("painter", {}).get(self.name, {"kind": "manual"})
        self.run = pathlib.Path(run or ROOT / "runs/_loose")
        self.cache = self.run / "cache"
        self.cache.mkdir(parents=True, exist_ok=True)
        self.env = None
        self.cap = float(c.get("max_credits_per_run", 120))

    def spent(self):
        f = self.run / "spend.jsonl"
        return sum(json.loads(x)["cost"] for x in f.read_text().splitlines()) if f.exists() else 0.0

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
                raise SystemExit(f"painter: {self.spent():.1f} spent in this run, the next picture costs {cost}, the cap is {self.cap} (max_credits_per_run)")
            with (self.run / "spend.jsonl").open("a") as f:
                f.write(json.dumps(dict(t=time.strftime("%F %T"), painter=self.name, label=label, key=key, size=size, cost=cost)) + "\n")
        (self.cache / f"{out.stem}.txt").write_text(prompt)
        for attempt in range(3):
            try:
                getattr(self, "_" + self.spec["kind"])(prompt, refs, out, **params)
                if out.exists():
                    return out
            except Exception as e:  # noqa: BLE001
                err = str(e)
                print(f"  painter {self.name} {label}: try {attempt + 1} failed: {err[:300]}", flush=True)
                time.sleep(4 * (attempt + 1))
        raise RuntimeError(f"painter {self.name}: no picture for {label}")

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

    def _gemini(self, prompt, refs, out, size, aspect, transparent, take):
        s = self.spec
        parts = [{"inline_data": {"mime_type": "image/png", "data": base64.b64encode(pathlib.Path(r).read_bytes()).decode()}} for r in refs]
        body = {"contents": [{"parts": [*parts, {"text": prompt}]}],
                "generationConfig": {"responseModalities": ["IMAGE"], "imageConfig": {"aspectRatio": aspect, "imageSize": size.upper()}}}
        q = urllib.request.Request(f"https://generativelanguage.googleapis.com/v1beta/models/{s['model']}:generateContent", json.dumps(body).encode(),
                                   {"Content-Type": "application/json", "x-goog-api-key": os.environ[s.get("key_env", "GEMINI_API_KEY")]})
        r = json.load(urllib.request.urlopen(q, timeout=600))
        p = next(p for p in r["candidates"][0]["content"]["parts"] if "inlineData" in p or "inline_data" in p)
        self._save(base64.b64decode((p.get("inlineData") or p.get("inline_data"))["data"]), out)

    def _openai(self, prompt, refs, out, size, aspect, transparent, take):
        s = self.spec
        a = ["curl", "-sS", "--fail-with-body", "https://api.openai.com/v1/images/edits", "-H", f"Authorization: Bearer {os.environ[s.get('key_env', 'OPENAI_API_KEY')]}",
             "-F", f"model={s['model']}", "--form-string", f"prompt={prompt}", "-F", f"background={'transparent' if transparent else 'auto'}", "-F", f"quality={s.get('quality', 'high')}"]
        a += [x for r in refs for x in ("-F", f"image[]=@{r}")]
        self._save(base64.b64decode(json.loads(subprocess.run(a, capture_output=True, text=True, check=True).stdout)["data"][0]["b64_json"]), out)

    def _command(self, prompt, refs, out, size, aspect, transparent, take):
        pf = out.with_suffix(".prompt"); pf.write_text(prompt)
        fill = dict(prompt_file=str(pf), out=str(out), size=size, aspect=aspect, seed=str(1000 + take), transparent=str(int(transparent)))
        a = [x for t in self.spec["cmd"] for x in (refs if t == "{refs}" else [t.format(**fill)])]
        subprocess.run(a, check=True, timeout=1200)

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
