"""A picture of an arm in a new pose, made by a language model alone: first the arms that the user's own picture of her shows are traced (`Ref`), then a pose is composed of them and drawn on her whole figure (`Design`).

    python -m kirie.easel_design RUN --ref [PART,..] [--by claude:opus:medium]        trace what [traces.*] of the character file names in ref.png -> draw/ref/PART.txt

[traces.NAME]  part = "what it is", box = [x, y, size] the window of ref.png it lies in, hidden, without. Back to front in the order of the file."""
import argparse, copy, json, os, re, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from . import easel
from . import handmesh as hm
from .cast import ROOT, Cast
from .draw import Layer, Snap, lab, parse, rgb
from .easel import Board
from .easel_run import PRICE, claude
from .easel_whole import Tall


class Ref(Board):
    """the easel with the user's picture on it instead of the master"""
    def __init__(self, run, dir="draw/ref"):
        self.cast = c = Cast(run); self.M = np.asarray(Image.open(c.run / "ref.png").convert("RGB")); self.H, self.W = self.M.shape[:2]; self.L = lab(self.M); self.bg = np.array([255.0, 255, 255]); self.raw = False; self.dir = c.run / dir; self.dir.mkdir(exist_ok=True, parents=True)
        self.traces = c.t.get("traces", {}); c.parts = {k: dict(hidden="", without="") | t for k, t in self.traces.items()}; self.new = []; self.order = list(self.traces); self.layers, self.undo, self.refs, self.tops, self.count = {}, {}, {}, {}, dict(draw=0, look=0, done=0); self.empty = np.zeros((self.H, self.W), bool)
        b = np.array([t["box"] for t in self.traces.values()], float); (x0, y0), (x1, y1) = b[:, :2].min(0).clip(0), (b[:, :2] + b[:, 2:]).max(0); g = cv2.cvtColor(self.M, cv2.COLOR_RGB2GRAY); z = np.full_like(g, 255); s = np.s_[int(y0):int(y1), int(x0):int(x1)]; z[s] = g[s]; self.line, self.ink = self._line(z); self.snap = Snap(self.L, self.ink, self.line)
        for k in self.order:
            if (f := self.dir / f"{k}.txt").exists(): self.layers[k] = Layer(k); self.layers[k].shapes = [parse(l) for l in f.read_text().splitlines() if l.strip()]
    def left(self, n=900): return 100.0, []


def session(D, brief, ask, tools, srv, by, minutes=25):
    """an agent's command line with one easel in its hands and nothing else. -> dict(dollars, minutes, end)"""
    D = D.resolve(); D.mkdir(parents=True, exist_ok=True); kind, model, effort = by.split(":"); srv = [sys.executable, "-m", *srv, "--log", str(D / "log.jsonl")]; env = {"PYTHONPATH": str(ROOT)}; t0 = time.time(); work = D / "empty"; work.mkdir(exist_ok=True); (D / "log.jsonl").unlink(missing_ok=True); (D / "brief.md").write_text(brief); (D / "ask.md").write_text(ask)
    if kind == "claude":
        cfg = D / "mcp.json"; cfg.write_text(json.dumps(dict(mcpServers=dict(easel=dict(command=srv[0], args=srv[1:], env=env)))))
        cmd = [claude(), "-p", ask, "--system-prompt", brief, "--model", model, "--effort", effort, "--tools", "", "--mcp-config", str(cfg), "--strict-mcp-config", "--allowedTools", ",".join(f"mcp__easel__{t}" for t in tools), "--setting-sources", "", "--disable-slash-commands", "--output-format", "stream-json", "--verbose", "--no-session-persistence"]
    else:
        q = json.dumps; cmd = ["codex", "exec", "--json", "--skip-git-repo-check", "--ephemeral", "--ignore-user-config", "-m", model, "-c", f"model_reasoning_effort={q(effort)}", "-c", f"mcp_servers.easel.command={q(srv[0])}", "-c", f"mcp_servers.easel.args={q(srv[1:])}", "-c", f"mcp_servers.easel.env={{PYTHONPATH={q(str(ROOT))}}}", "-c", "mcp_servers.easel.startup_timeout_sec=90", "-c", "mcp_servers.easel.tool_timeout_sec=180", "-c", "mcp_servers.easel.default_tools_approval_mode=\"approve\"", "-c", f"model_instructions_file={q(str(D / 'brief.md'))}", "-c", "web_search=\"disabled\"", *[x for f in ("shell_tool", "unified_exec", "view_image", "image_generation", "apps", "plugins", "plugin_sharing", "remote_plugin", "shell_snapshot") for x in ("-c", f"features.{f}=false")], "-s", "read-only", ask]
    with open(D / "stream.jsonl", "w") as out, open(D / "stderr.txt", "w") as err:
        try: subprocess.run(cmd, cwd=work, stdout=out, stderr=err, stdin=subprocess.DEVNULL, timeout=minutes * 60, env={**{k: v for k, v in os.environ.items() if not k.startswith(("CLAUDE", "ANTHROPIC"))}, "MCP_TOOL_TIMEOUT": "120000"}); end = "ended"
        except subprocess.TimeoutExpired: end = "out of time"
    ev = [json.loads(l) for l in (D / "stream.jsonl").read_text().splitlines() if l.startswith("{")]; cost = None
    for e in ev:
        if e.get("type") == "result": cost, end = e.get("total_cost_usd"), e.get("subtype", end)
    if kind != "claude": u = [e["usage"] for e in ev if e.get("type") == "turn.completed"]; p = PRICE.get(model); cost = p and sum((x["input_tokens"] - x.get("cached_input_tokens", 0)) * p[0] + x.get("cached_input_tokens", 0) * p[1] + x["output_tokens"] * p[2] for x in u) / 1e6
    shutil.rmtree(work, ignore_errors=True); R = dict(by=by, dollars=cost and round(cost, 3), minutes=round((time.time() - t0) / 60, 1), end=end); (D / "result.json").write_text(json.dumps(R)); return R


# -- what her picture shows ------------------------------------------------------------------------------------------------
def trace(run, only, by, minutes, mend=False):
    """one session a group (the word before the first _), front to back"""
    B = Ref(run); groups = {}
    for k in B.order[::-1]:
        if not only or k in only or k.split("_")[0] in only: groups.setdefault(k.split("_")[0], []).append(k)
    def go(g):
        K = groups[g]; D = B.dir / f"_{g}"; D.mkdir(exist_ok=True); [shutil.copy(f, D / f.name) for f in B.dir.glob("*.txt") if mend or f.stem not in K]
        if not mend: [(D / f"{k}.txt").unlink(missing_ok=True) for k in K]
        t = [f"The drawing is a finished picture of {B.W} x {B.H} pixels. Of it you draw only an arm: it will be lifted off and laid into other poses. Everything else in the picture (face, hair, body, room) is not yours. Draw, in this order (from the front to the back):", ""]
        for k in K: p = B.traces[k]; t += [f"`{k}`: {p['part']}. It lies in the window {B._f(p['box'])}.", *([f"  Hidden places: {p['hidden']}"] if p.get("hidden") else []), *([f"  Not on it: {p['without']}"] if p.get("without") else []), ""]
        t.append("Another hand has drawn these already. Begin with `done` on each and mend what it names." if mend else "Begin with looks."); d = str(D.relative_to(B.cast.run)); R = session(D, (ROOT / "prompts/easel.txt").read_text(), "\n".join(t), ["look", "draw", "done"], ["kirie.easel_design", str(B.cast.run.resolve()), "--serve", "ref", "--dir", d], by, minutes)
        [shutil.copy(D / f"{k}.txt", B.dir / f"{k}.txt") for k in K if (D / f"{k}.txt").exists()]; print(g, json.dumps(R), flush=True)
    with ThreadPoolExecutor(3) as ex: list(ex.map(go, groups))


# -- the picture of a pose ---------------------------------------------------------------------------------------------------
def moved(shapes, A, t, ink=1.0, colours=None):
    """shapes under x -> A x + t, their ink with them (ink: as much wider on top)"""
    k = float(np.sqrt(abs(np.linalg.det(A)))) * ink; out = []
    for s in shapes:
        s = copy.deepcopy(s); s.P = s.P @ A.T + t if len(s.P) else s.P; s.width = None if s.width is None else [w * k for w in s.width]; s.rimw = None if s.rimw is None else s.rimw * k; s.blur *= k; s.to = s.to and (s.to[0], *[tuple(np.asarray(q) @ A.T + t) for q in s.to[1:]])
        if colours is not None and s.color is not None: s.color = near(s.color, colours)
        out.append(s)
    return out


def near(c, colours, d=13.0):
    """the figure's own flat colour, if one is close: her picture and her figure were painted a shade apart"""
    L = lab(np.array([colours], np.float32))[0]; e = np.linalg.norm(L - lab(np.array([[c]], np.float32))[0, 0], axis=1); i = int(e.argmin()); return tuple(float(v) for v in colours[i]) if e[i] < d else c


def fit(a, b, c, d, flip=False, wide=1.0):
    """the turn, size (and mirror) that takes the places a, b to c, d; wide: as much wider across that way -> A, t"""
    a, b, c, d = (np.asarray(v, float) for v in (a, b, c, d)); u, v = b - a, d - c; k = np.hypot(*v) / np.hypot(*u); F = np.diag([-1.0, 1]) if flip else np.eye(2); u = F @ u; n = lambda q: np.stack([q / np.hypot(*q), np.array([-q[1], q[0]]) / np.hypot(*q)], 1); A = n(v) @ np.diag([k, k * wide]) @ n(u).T @ F; return A, c - A @ a


class Design(Tall):
    """the finished figure in full colour without the arm (or both) that is drawn anew, and the new arm: `upper` (under the clothes of the torso), `inside` (what is seen of the cuff behind the hand), `hand`, `thing`, `fingers` (what lies before the thing), `fore` (forearm and cuff); of her left arm `upper_l` and so on"""
    ONE = ("inside", "hand", "thing", "fingers", "fore")
    def __init__(self, run, pose, dir="draw/design"):
        super().__init__(run, raw=True, dir="draw/whole"); c = self.cast; self.pose = pose; self.t = c.t.get("designs", {}).get(pose, {}); self.arms_ = self.t.get("side", "r"); self.dir = c.run / dir / pose; self.dir.mkdir(parents=True, exist_ok=True); self.traces = {k: L for k, L in Ref(run).layers.items()} if c.t.get("traces") else {}; self.H0_, self.H0 = self.H0, 0; self.drawn = True; self.hanging = {k: self.layers.get(k) for k in ("arm_r", "arm_l")}
        two = self.arms_ == "both"; self.figure = [p for p in self.order if p in self.layers and not (p == "arm_r" and self.arms_ != "l" or p == "arm_l" and self.arms_ != "r")]; o = []
        for p in self.order: o += ["upper"] if p == "arm_r" and self.arms_ != "l" else ["upper_l"] if p == "arm_l" and self.arms_ != "r" else [p]
        self.parts_ = [p for p in o if p.startswith("upper")] + [q for p in self.ONE for q in ([p, p + "_l"] if two and p != "thing" else [p] if self.arms_ != "l" or p == "thing" else [p + "_l"])]; self.order = [p for p in o if p in self.figure or p in self.parts_] + [p for p in self.parts_ if not p.startswith("upper")]; self.mine_ = {p: None for p in self.parts_}; self.design = Layer("design"); q = self.M[::6, ::6].reshape(-1, 3).astype(np.float32)
        for p in self.parts_:
            c.parts[p] = dict(part=p, hidden="", without="")
            if (f := self.dir / f"{p}.txt").exists(): self.layers[p] = Layer(p); self.layers[p].shapes = [parse(l) for l in f.read_text().splitlines() if l.strip()]
    def known(self, frame): return np.zeros((1000, 1000), bool)
    def hidden(self, part): return None
    def sources(self): return {**self.traces, **{k: v for k, v in self.hanging.items() if v}, "upper_body": self.upper}
    def put(self, part, shapes, new=True):
        L = self.layers.setdefault(part, Layer(part)); L.shapes = list(shapes) if new else [*L.shapes, *shapes]; (self.dir / f"{part}.txt").write_text(L.text())
    def paper(self, frame, n=1000, guide=True, parts=None): return self.mine(frame, None, n, None, 2)[0].clip(0, 255).astype(np.uint8)


    # -- the draft: made of what the character file says, for nothing
    def head(self): h = json.loads((self.cast.run / "face.json").read_text())["head"]; return float(h["chin"] - h["crown"])
    def at(self, p): return np.array([p[0] * self.W0 + self.ox, p[1] * self.H0_])

    def lay(self, name, A, t, tag="", ink=1.35, only=None):
        """a traced arm (`NAME_upper`, `_inside`, `_hand`, `_fore`) into the picture"""
        k = np.sqrt(abs(np.linalg.det(A)))
        for part, w in (("upper", 1.11), ("inside", .96), ("hand", .85), ("fore", 1.0)):
            if f"{name}_{part}" in self.traces and (only is None or part in only): self.put(part + tag, moved(self.traces[f"{name}_{part}"].shapes, A, t, ink * w, self.colours))

    def compose(self):
        """[designs.POSE]: hand = a trace (`raised`: hand and sleeve as they lie in her picture) or a kind of handmesh.KINDS; elbow, and wrist or, if it `holds` something, `at`: where that thing's middle is; sleeve = the traced arm whose sleeve it takes. `[designs.POSE.l]` the same for her left arm. All
        places as shares of the master"""
        info = {}; H = self.head(); T = self.cast.t.get("traces", {}); thing = None; g = None; t0 = self.t
        if t0.get("holds"): thing = self.thing(t0["holds"], self.at(t0["at"]), float(t0.get("scale", 1))); g = self.at(t0["at"])
        for tag, t in (("", t0), ("_l", t0.get("l") or {})):
            if not t.get("hand"): continue
            name = t.get("sleeve", next((k.rsplit("_", 1)[0] for k in T if k.endswith("_fore")), None)); src = T.get(f"{name}_fore", {}); own = t["hand"] == name; flip = bool(tag) != (src.get("side", "r") == "l"); E = self.at(t["elbow"]); kind = hm.KINDS.get(t["hand"]); size = float(t.get("size", kind.size if kind else .505)) * H; front = kind.front if kind else ()
            if kind:
                P, th = kind.pose, None; P = hm.Pose({**P.fingers, **t.get("fingers", {})}, tuple(t.get("thumb", P.thumb)), tuple(map(tuple, t["look"])) if isinstance(t.get("look", [0])[0], list) else tuple(t.get("look", P.look)), P.wrist)
                if kind.holds and thing is not None: r = thing[0] / 2 / size * 1000; P, c = hm.around(P, r, t.get("build", "soft")); m = c @ hm.view(P.look).T; W = g - np.array([-m[0] if tag else m[0], -m[1]]) * size / 1000 + np.array(t.get("shift", (0, 0))) * H; th = (c, r, (900, 900))
                else: W = self.at(t["wrist"])
                self.mesh(P, W, size, tag, front=front, lines=kind.lines, thing=th, build=t.get("build", "soft")); d = self.joints["middle"][0] - W
            else: W = self.at(t["wrist"]); d = None
            if name:
                A, q = fit(src["elbow"], src["wrist"], E, W, flip, float(t.get("wide", 1.0)))
                if own: self.lay(name, A, q, tag); a = A @ np.array(src["hand"], float); size, d = float(np.hypot(*a)), a
                else: self.lay(name, A, q, tag, only=("upper", "inside", "fore"))
            info["l" if tag else "r"] = dict(W=[float(v) for v in W], E=[float(v) for v in E], dir=[float(v) for v in d / np.hypot(*d)], size=float(size), hand=t["hand"], open=not (kind and (kind.holds or t["hand"] == "under")))
        (self.dir / "design.json").write_text(json.dumps(info, indent=1)); return info

    def mesh(self, P, W, size, tag="", ink=.0157, **k):
        """a hand off handmesh.py in her colours"""
        q = {c: np.array(v) for c, v in (("skin", (253, 201, 188)), ("shade", (188, 128, 125)), ("nail", (5, 5, 5)), ("glint", (185, 177, 178)))}; q |= {a: rgb(v) for a, v in self.cast.t.get("designs", {}).get("colours", {}).items()}
        S_, J = hm.hand(P, wide=ink * 1000, ink=self.ink, arm=200, **{a: tuple(float(x) for x in v) for a, v in q.items()}, **k); A = np.diag([(-1 if tag else 1) * size / 1000, size / 1000]); i = next((i for i, s in enumerate(S_) if s.id == "|"), len(S_)); self.put("hand" + tag, moved(S_[:i], A, W)); self.put("fingers" + tag, moved(S_[i + 1:], A, W)); self.joints = {d: p @ A.T + W for d, p in J.items()}

    def thing(self, name, g, scale):
        """what she holds, if it is drawn already (draw/things/NAME.txt, its grip at 0, 0, or drawn by easel_arms.py) -> (width, height)"""
        t = self.cast.t["things"][name]; size = np.array(t.get("size", (.7, 1.15)), float) * self.man.R * scale; f = self.cast.run / f"draw/things/{name}.txt"
        if f.exists(): self.put("thing", moved([parse(l) for l in f.read_text().splitlines() if l.strip()], np.eye(2) * scale, g))
        return size

    # -- for a language model: words, and what it may write besides shapes
    def take(self, line, frame, part):
        t = line.split(); (x0, y0), k = self.window(frame)
        if t[0] != "hand": return super().take(line, frame, part)
        side = "_l" if part.endswith("_l") else ""; o = {}; key = None
        for w in t[1:]:
            if re.fullmatch(r"[a-z]+", w): key = w; o.setdefault(key, [])
            else: o.setdefault(key, []).append([float(v) for v in w.split(",")])
        if t[1] not in hm.KINDS or not o.get("at"): raise ValueError(f"`hand KIND at x,y size S [look yaw,pitch,roll] [index spread,bend,bend,bend] .. [thumb x,y,z x,y,z x,y,z] [round R]`; KIND: {', '.join(hm.KINDS)}")
        K = hm.KINDS[t[1]]; P = K.pose; look = o.get("look"); P = hm.Pose({d: tuple(o[d][0]) if d in o else P.fingers[d] for d in hm.DIGITS[1:]}, tuple(map(tuple, o["thumb"])) if "thumb" in o else P.thumb, (tuple(look[0]) if len(look) == 1 else tuple(map(tuple, look))) if look else P.look); size = o["size"][0][0] * k if "size" in o else K.size * self.head(); W = np.array(o["at"][0]) * k + [x0, y0]; th = None
        if K.holds and "round" in o: r = o["round"][0][0] * k / size * 1000; P, c = hm.around(P, r); th = (c, r, (900, 900))
        self.mesh(P, W, size, side, front=K.front, lines=K.lines, thing=th); j = json.loads((self.dir / "design.json").read_text()) if (self.dir / "design.json").exists() else {}; d = self.joints["middle"][0] - W; s = "l" if side else "r"; j[s] = {**j.get(s, {}), "W": [float(v) for v in W], "dir": [float(v) for v in d / np.hypot(*d)], "size": float(size), "hand": t[1], "open": not (K.holds or t[1] == "under")}; (self.dir / "design.json").write_text(json.dumps(j, indent=1)); return []

    # -- measures: what a hand and its cuff have to be, whatever the pose
    def across(self, parts, p, v, far=900):
        """how wide these parts are at a place, across a direction"""
        L = [self.layers[q] for q in parts if q in self.layers]; o = np.asarray(p, float) - far; a = np.zeros((2 * far // 3,) * 2)
        for l in L: a = np.maximum(a, l.render(o, 3.0, (2 * far // 3,) * 2, 1)[1])
        n = np.array([-v[1], v[0]]); u = np.arange(-far + 6, far - 6, 2.0); q = (np.asarray(p) + u[:, None] * n - o) / 3; g = a[q[:, 1].astype(int).clip(0, a.shape[0] - 1), q[:, 0].astype(int).clip(0, a.shape[0] - 1)] > .5; l, _ = nd.label(g); i = np.flatnonzero(g); return float((l == l[i[np.abs(u[i]).argmin()]]).sum() * 2) if len(i) else 0.0

    def measure(self):
        """-> {arm: {name: number}}, [what is outside its limits]"""
        J = json.loads((self.dir / "design.json").read_text()); out, bad = {}, []
        for s, j in J.items():
            tag = "_l" if s == "l" else ""; W, d, z = np.array(j["W"]), np.array(j["dir"]), j["size"]; hs = [p + tag for p in ("hand", "fingers")]; S_ = [q for p in hs if p in self.layers for q in self.layers[p].shapes]; F = {}; m = dict(length=z / self.head())
            for q in S_:
                if q.kind == "fill" and (n := re.match(r"(index|middle|ring|pinky)(?![a-z_])", q.id)): F[n[1]] = q
            P = np.vstack([q.P for q in S_ if q.kind == "fill"]); reach = float(np.hypot(*(P - W).T)[(P - W) @ d > 0].max()); m["reach"] = reach / self.head(); m["wrist"] = self.across(hs, W + .06 * z * d, d) / z; m["palm"] = max(self.across(hs, W + t * z * d, d) for t in (.30, .38, .46)) / z
            f = _u(W - np.array(j["E"])); m["cuff"] = max(self.across(["fore" + tag], W + t * z * f, f) for t in (-.22, -.12, -.02)) / z; T, tp = [], []
            for q in F.values():                                                            # how thick a finger is, and how much slimmer near its tip than at its root
                a = q.P.min(0) - 6; k = 2.0; n = tuple(int(v) for v in (np.ptp(q.P, 0) + 12) / k); g = np.zeros(n[::-1], np.uint8); cv2.fillPoly(g, [np.round((q.curve(4.0)[0] - a) / k).astype(np.int32)], 1); e = cv2.distanceTransform(g, cv2.DIST_L2, 5) * k; y, x = np.nonzero(g); X = np.c_[x, y] * k + a; u = np.linalg.svd((X - X.mean(0))[::9], full_matrices=False)[2][0]; u = u if u @ (X.mean(0) - W) > 0 else -u; r = X @ u; lo, hi = r.min(), r.max(); v = e[y, x]; b = [2 * v[(r > lo + (hi - lo) * c) & (r < lo + (hi - lo) * (c + .16))].max() for c in (.28, .74)]; T.append(b[0] / z)
                if hi - lo > 2.6 * b[0]: tp.append(b[1] / b[0])
            m["finger"] = float(np.median(T)) if T else 0.0; m["taper"] = float(np.median(tp)) if tp else None; w = [float(np.max(q.width)) for q in S_ if q.kind in ("ink", "edge") and q.width and "light" not in q.id and (q.kind == "edge" or len(q.P) > 3)]
            w += [float(np.median(q.rimw[q.rimw > 0])) for q in S_ if q.rimw is not None and (q.rimw > 0).any()]; m["ink"] = float(np.percentile(w, 75)) / max(m["finger"] * z, 1) if w else 0.0; out[s] = {a: None if v is None else round(v, 3) for a, v in m.items()}
            for a, v in m.items():
                lo, hi = MEASURE[a]; lo, hi = (lo, hi) if j["open"] or a not in ("reach", "palm", "wrist") else (lo * .72, hi * 1.12)      # (a hand that comes towards us is seen shorter)
                if v is not None and not lo <= v <= hi: bad.append(f"{'left' if s == 'l' else 'right'} hand: {WORD[a]} is {v:.2f}, and should be {lo:.2f} to {hi:.2f}")
        return out, bad


_u = lambda v: np.asarray(v, float) / max(np.hypot(*v), 1e-9)
MEASURE = dict(length=(.46, .58), reach=(.42, .62), wrist=(.32, .50), palm=(.42, .64), cuff=(.56, 1.0), finger=(.108, .185), taper=(.55, .93), ink=(.05, .16))
WORD = dict(length="the hand's length as a share of the head (crown to chin)", reach="how far the fingertips are from the wrist, as a share of the head,", wrist="the wrist's breadth as a share of the hand's length", palm="the palm's breadth as a share of the hand's length", cuff="the cuff's breadth as a share of the hand's length", finger="a finger's thickness as a share of the hand's length", taper="a finger's thickness near the tip as a share of that near its root", ink="the outline's thickness as a share of a finger's")


def main():
    ap = argparse.ArgumentParser(prog="kirie.easel_design", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("run"); ap.add_argument("--ref", nargs="?", const="", metavar="PARTS"); ap.add_argument("--by", default="claude:opus:medium"); ap.add_argument("--minutes", type=float, default=25); ap.add_argument("--mend", action="store_true"); ap.add_argument("--serve"); ap.add_argument("--dir"); ap.add_argument("--log")
    a = ap.parse_args()
    if a.serve == "ref": return easel.serve(lambda: Ref(a.run, a.dir), a.log)
    if a.ref is not None: return trace(a.run, [p for p in a.ref.split(",") if p], a.by, a.minutes, a.mend)


if __name__ == "__main__": main()
