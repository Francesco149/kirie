"""One part, one drawer, one easel: runs an agent's command line with nothing but the easel in its hands, and counts what it cost.

    python -m kirie.easel_run RUN PART[,PART..] --by claude:sonnet:medium [--raw] [--dir draw_x] [--minutes 25]
    python -m kirie.easel_run RUN PART --by codex:gpt-6.3-astra:low

The parts of one call are drawn in one session, in the order given (front to back). Result: runs/RUN/DIR/PART.txt (the drawing), result.json (scores, steps, tokens,
dollars at list price, minutes), log.jsonl (every call, with what the easel said) and its pictures."""
import argparse, json, os, pathlib, shutil, subprocess, sys, time
from .cast import ROOT, Cast

PRICE = {"gpt-6.3-astra": (5.0, .5, 30.0)}                                                 # dollars a million tokens: fresh, cached, written (private/kirie.local.toml [easel.price] overrides)


def claude():
    """the claude command, or the one inside the editor's extension"""
    if (p := shutil.which("claude")): return p
    c = sorted(pathlib.Path.home().glob(".vscode/extensions/anthropic.claude-code-*/resources/native-binary/claude")); return str(c[-1]) if c else sys.exit("no claude command here")


def task(c, parts, size, mend=False, say=""):
    t = [f"The drawing is {size[0]} x {size[1]} pixels. Draw, in this order (from the front to the back):", ""]
    for k in parts: p = c.parts[k]; p = {q: str(p.get(q, "")).lstrip("+, ") if isinstance(p.get(q), str) else p.get(q) for q in p}; t += [f"`{k}`: {p['part']}.", f"  Hidden places: {p.get('hidden', '')}", f"  Not on it: {p.get('without', '')}.", *([f"  {p['note']}"] if p.get("note") else []), ""]
    if say: return "\n".join(t + ["This is drawn already and has passed. But on the finished figure something is still wrong here, and this part is the likeliest place for it:", say, "Look at each place in the drawing, and at yours (`look` with `part` shows your part alone, also where it is covered). If it belongs to this part, put it right: add what is missing, take back what is too much. If it belongs to something else, leave it. Change nothing else. End with done."])
    return "\n".join(t + ["Another hand has drawn these already and they did not pass. Begin with `done` on each: it says what is wrong and shows it. Put that right, a whole window at a time: replace shapes by id, delete what does not belong, add what is missing. Keep what is good." if mend else "Begin with looks."])


def main():
    ap = argparse.ArgumentParser(prog="kirie.easel_run", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("run"); ap.add_argument("parts"); ap.add_argument("--by", default="claude:sonnet:medium"); ap.add_argument("--raw", action="store_true"); ap.add_argument("--dir"); ap.add_argument("--minutes", type=float, default=25); ap.add_argument("--seed", help="a folder with parts that are drawn already (what lies in front)"); ap.add_argument("--say", default="", help="with --mend: what is wrong, and where"); ap.add_argument("--whole", action="store_true", help="on the tall paper of the whole figure (easel_whole.py)"); ap.add_argument("--arms", metavar="SCENE", help="an arm in another pose, a hand, a thing (easel_arms.py)"); ap.add_argument("--mend", action="store_true", help="the parts are drawn already, by somebody else, and did not pass: put them right")
    a = ap.parse_args(); kind, model, effort = a.by.split(":"); parts = a.parts.split(","); c = Cast(a.run); c = Cast(str(c.run.resolve())); d = a.dir or f"draw_{model}-{effort}{'-raw' if a.raw else ''}"; D = c.run / d; D.mkdir(exist_ok=True)
    from PIL import Image
    if a.seed: [shutil.copy(f, D / f.name) for f in (c.run / a.seed).glob("*.txt") if a.mend or f.stem not in parts]
    [(D / f"{p}.txt").unlink(missing_ok=True) for p in parts if not a.mend]                # (what an earlier session left here is not this one's beginning)
    size = Image.open(c.master).size; brief = (ROOT / "prompts/easel.txt").read_text(); ask = None if a.whole or a.arms else task(c, parts, size, a.mend, a.say)
    if a.whole: from . import easel_whole as tall; brief, ask, tools = tall.brief(c, parts, d, a.mend, a.say, brief)
    elif a.arms: from . import easel_arms; brief, ask, tools = easel_arms.brief(c, a.arms, parts, d, a.mend, a.say, brief)
    else: tools = ["look", "draw", "done"]
    srv = [sys.executable, "-m", "kirie.easel", str(c.run), "--dir", d, "--log", str(D / "log.jsonl"), *(["--raw"] if a.raw else []), *(["--whole"] if a.whole else []), *(["--arms", a.arms] if a.arms else [])]; env = {"PYTHONPATH": str(ROOT)}; t0 = time.time(); work = D / "empty"; work.mkdir(exist_ok=True); (D / "log.jsonl").unlink(missing_ok=True)
    (D / "brief.md").write_text(brief)
    if kind == "claude":
        cfg = D / "mcp.json"; cfg.write_text(json.dumps(dict(mcpServers=dict(easel=dict(command=srv[0], args=srv[1:], env=env)))))
        cmd = [claude(), "-p", ask, "--system-prompt", brief, "--model", model, "--effort", effort, "--tools", "", "--mcp-config", str(cfg), "--strict-mcp-config", "--allowedTools", ",".join(f"mcp__easel__{t}" for t in tools), "--setting-sources", "", "--disable-slash-commands", "--output-format", "stream-json", "--verbose", "--no-session-persistence"]
    else:
        q = lambda s: json.dumps(s); cmd = ["codex", "exec", "--json", "--skip-git-repo-check", "--ephemeral", "--ignore-user-config", "-m", model, "-c", f"model_reasoning_effort={q(effort)}", "-c", f"mcp_servers.easel.command={q(srv[0])}", "-c", f"mcp_servers.easel.args={q(srv[1:])}", "-c", f"mcp_servers.easel.env={{PYTHONPATH={q(str(ROOT))}}}", "-c", "mcp_servers.easel.startup_timeout_sec=90", "-c", "mcp_servers.easel.tool_timeout_sec=180", "-c", "mcp_servers.easel.default_tools_approval_mode=\"approve\"", "-c", f"model_instructions_file={q(str(D / 'brief.md'))}", "-c", "web_search=\"disabled\"", *[x for f in ("shell_tool", "unified_exec", "view_image", "image_generation", "apps", "plugins", "plugin_sharing", "remote_plugin", "shell_snapshot") for x in ("-c", f"features.{f}=false")], "-s", "read-only", ask]
    for _ in range(3):                                                                     # a session that never touched the easel had none: again
      with open(D / "stream.jsonl", "w") as out, open(D / "stderr.txt", "w") as err:
        try: subprocess.run(cmd, cwd=work, stdout=out, stderr=err, stdin=subprocess.DEVNULL, timeout=a.minutes * 60, env={**{k: v for k, v in os.environ.items() if not k.startswith(("CLAUDE", "ANTHROPIC"))}, "MCP_TOOL_TIMEOUT": "120000"}); end = "ended"
        except subprocess.TimeoutExpired: end = "out of time"
      if (D / "log.jsonl").exists(): break
    ev = [json.loads(l) for l in (D / "stream.jsonl").read_text().splitlines() if l.startswith("{")]; use = dict(fresh=0, cached=0, written=0, out=0); cost = None
    if kind == "claude":
        seen = {}
        for e in ev:
            if e.get("type") == "assistant": seen[e["message"]["id"]] = e["message"]["usage"]
            if e.get("type") == "result": cost = e.get("total_cost_usd"); u = e.get("usage") or {}; use = dict(fresh=u.get("input_tokens", 0), written=u.get("cache_creation_input_tokens", 0), cached=u.get("cache_read_input_tokens", 0), out=u.get("output_tokens", 0)); end = e.get("subtype", end)
        turns = len(seen)
    else:
        u = [e["usage"] for e in ev if e.get("type") == "turn.completed"]; turns = sum(e.get("type") == "item.completed" and e["item"].get("type") == "mcp_tool_call" for e in ev)
        for x in u: use["fresh"] += x["input_tokens"] - x.get("cached_input_tokens", 0); use["cached"] += x.get("cached_input_tokens", 0); use["out"] += x["output_tokens"]
        p = PRICE.get(model); cost = round((use["fresh"] * p[0] + use["cached"] * p[1] + use["out"] * p[2]) / 1e6, 3) if p else None
    log = [json.loads(l) for l in (D / "log.jsonl").read_text().splitlines()] if (D / "log.jsonl").exists() else []; from .easel import Board
    B = tall.Tall(str(c.run), a.raw, d) if a.whole else easel_arms.board(str(c.run), a.arms, d) if a.arms else Board(str(c.run), None, a.raw, d); S = {}
    if a.whole: parts = [p for p in parts if p in B.order]
    for p in parts:
        if p in B.layers and B.layers[p].shapes and p not in B.new: s, bad, e = B.gate(p); S[p] = dict({k: v if isinstance(v, str) else float(v) for k, v in s.items()}, shapes=len(B.layers[p].shapes), points=int(sum(len(x.P) for x in B.layers[p].shapes)), edges=len(e)); B.picture(B.frame_of(p), p).save(D / f"{p}.png"); (D / f"{p}.svg").write_text(B.layers[p].svg((B.W, B.H)))
    R = dict(by=a.by, raw=a.raw, parts=S, end=end, minutes=round((time.time() - t0) / 60, 1), turns=turns, calls={k: sum(l["tool"] == k for l in log) for k in ("look", "draw", "done")}, easel_s=round(sum(l["s"] for l in log), 1), tokens=use, dollars=cost and round(cost, 3)); (D / "result.json").write_text(json.dumps(R, indent=1)); print(json.dumps(R)); shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__": main()
