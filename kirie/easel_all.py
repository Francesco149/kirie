"""A whole character drawn by a language model: kirie draw RUN [--by claude:opus:medium] [--by2 ...] [--dir draw] [--only PART,..]

Front to back, in waves: a part is drawn when all that covers it is there. The small parts of the face are one session, every other part has one of its own. A part whose gates
do not pass is given to the second drawer (--by2) once, on top of what is there. At the end the parts are written as cels (kirie's own gates, `kirie fix` and `kirie rig` go on from there)
and as SVG.

Who draws, without --by and --by2: Claude where there is a `claude` command (Opus at medium effort draws, high mends), else Codex (GPT-6.3 Astra, medium and high). Sonnet and Haiku are not
recommended: docs/DRAW.md "Who draws"."""
import argparse, json, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from .cast import ROOT, Cast


def waves(order, parts, only=None):
    """order: back to front -> [[parts of one session, ..], ..], front to back. The small parts of an eye share a session. A wave holds sessions whose parts lie beside each other: the features and what is in front of them, head and body, what hangs on the body"""
    S = []
    for k in order[::-1]:
        if only is not None and k not in only: continue
        if S and parts[k].get("tile") and parts[S[-1][-1]].get("tile"): S[-1].append(k)
        else: S.append([k])
    W = []; kind = lambda q: "tile" if parts[q[0]].get("tile") else "body" if q[0] in ("head", "body") or parts[q[0]].get("on") == "body" else q[0]
    for q in S:
        if W and (kind(q) == "tile" and kind(W[-1][-1]) not in ("tile", "body") or kind(q) == kind(W[-1][-1]) == "body" and len(W[-1]) < 3): W[-1].append(q)
        else: W.append([q])
    return W


HANDS = dict(claude=("claude:opus:medium", "claude:opus:high"), codex=("codex:gpt-6.3-astra:medium", "codex:gpt-6.3-astra:high"))      # (first hand, second hand: docs/DRAW.md "Who draws")


def drawers():
    """the language models this machine can draw with -> {"claude": command, "codex": command}, the preferred one first"""
    from .easel_run import claude
    d = {}
    try: d["claude"] = claude()
    except SystemExit: pass
    if (c := shutil.which("codex")): d["codex"] = c
    return d


def hands():
    """first hand, second hand: Claude where there is a claude command, else Codex"""
    d = drawers()
    if not d: raise SystemExit("kirie draw: no language model here to draw with. It needs the `claude` command (Claude Code) or `codex` (Codex), signed in; `kirie doctor` says what is there")
    return HANDS[next(iter(d))]


def main(argv=None):
    v = list(sys.argv[1:] if argv is None else argv)
    if "--design" in v or "--ref" in v: from .easel_design import main as design; return design([x for x in v if x != "--arms"])      # the picture of a pose, before its parts
    ap = argparse.ArgumentParser(prog="kirie.easel_all", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("run"); ap.add_argument("--by", help="who draws, as claude:MODEL:EFFORT or codex:MODEL:EFFORT. Without it: see Who draws above"); ap.add_argument("--by2", help="who mends what did not pass: the same model, one effort higher"); ap.add_argument("--dir", default="draw"); ap.add_argument("--only"); ap.add_argument("--minutes", type=float, default=25); ap.add_argument("--no-export", action="store_true"); ap.add_argument("--ask", nargs=2, metavar=("PART", "WORDS"), help="change one thing on a part that is drawn, said in words; `frame X,Y,SIZE:` in front says where, in pixels of the master"); ap.add_argument("--fix", action="store_true", help="after `kirie check`: every failed gate that a drawer can mend goes to the second hand, with its place"); ap.add_argument("--finish", action="store_true", help="everything is drawn: only the finished figure is judged and mended"); ap.add_argument("--whole", action="store_true", help="the rest of the figure, down to the soles: torso, arms, legs and what else [body] and [legs] have (easel_whole.py). The upper body is drawn first if it is not there"); ap.add_argument("--arms", nargs="?", const="*", metavar="NAME,..", help="arms in other poses, hands and things to hold, from [arms], [hands] and [things] of the character file (easel_arms.py): all of them, or these"); ap.add_argument("--export", action="store_true", help="with --arms: only write the files the rig reads"); ap.add_argument("--reviews", type=int, default=2, help="with --whole: how often a fresh pair of eyes looks at the finished figure")
    a = ap.parse_args(argv); a.by = a.by or hands()[0]; a.by2 = a.by2 or HANDS.get(a.by.split(":")[0], (a.by, a.by))[1]; print(f"drawn by {a.by}, mended by {a.by2}", flush=True); c = Cast(a.run)
    if a.arms: from . import easel_arms; a.only = a.only or (None if a.arms == "*" else a.arms); return easel_arms.main(a)
    if a.whole and ((c.run / a.dir / "body.txt").exists() or (c.cels / "body.png").exists()): from . import easel_whole; return easel_whole.main(a)
    D = c.run / a.dir; D.mkdir(exist_ok=True); t0 = time.time(); total = []; from .easel import Board
    judge = Board(str(c.run), dir=a.dir); ok = lambda s, p: judge.passes(p, {"bare": 0, **s})
    def session(parts, by, mend=False, say=""):
        d = f"{a.dir}/_{parts[0]}{'_3' if say else '_2' if mend else ''}"; q = [sys.executable, "-m", "kirie.easel_run", str(c.run), ",".join(parts), "--by", by, "--dir", d, "--seed", a.dir, "--minutes", str(a.minutes), *(["--mend"] if mend else []), *(["--say", say] if say else [])]; (c.run / d).mkdir(parents=True, exist_ok=True); r = subprocess.run(q, capture_output=True, text=True, cwd=ROOT)
        if r.returncode: print(f"  {parts}: {r.stderr[-400:]}", flush=True); return None
        R = json.loads(r.stdout.strip().splitlines()[-1]); total.append(R); return R, c.run / d
    asked = {a.ask[0]: f"- {a.ask[1]}"} if a.ask else {}
    if a.fix:
        W, H = judge.W, judge.H
        for x in json.loads((c.run / "report.json").read_text()):
            if x["ok"] or not x["ticket"] or x["part"] not in c.parts or x["gate"] in ("place", "veil", "backdrop"): continue      # (these three are true of a drawn part by construction, or soft edges of thin strands)
            for q in x["where"][:3] or [None]:
                b = q and [q[0] * W / 100, q[1] * H / 100, q[2] * W / 100, q[3] * H / 100]; s = q and max(1.8 * max(b[2] - b[0], b[3] - b[1]), 320); asked[x["part"]] = asked.get(x["part"], "") + "- " + (f"frame {(b[0] + b[2] - s) / 2:.0f},{(b[1] + b[3] - s) / 2:.0f},{s:.0f}: " if q else "") + x["ticket"] + "\n"
    for p, words in asked.items():
        r = session([p], a.by2, True, words)
        if r is None or not (r[1] / f"{p}.txt").exists(): print(f"{p}: nothing came back"); continue
        s = r[0]["parts"].get(p, {}); (D / f"{p}.before.txt").write_text((D / f"{p}.txt").read_text()); (D / f"{p}.txt").write_text((r[1] / f"{p}.txt").read_text()); print(f"{p}: {r[0]['minutes']} min, ${r[0]['dollars'] or 0:.2f}  " + "  ".join(f"{k} {s[k]:g}" for k in ("found", "false", "colour", "blob") if k in s) + f"  (as it was: {a.dir}/{p}.before.txt)", flush=True)
    if a.ask or a.fix: a.no_export or Board(str(c.run), dir=a.dir).export(c.cels); return
    for w in waves(judge.order, c.parts, [] if a.finish else a.only and a.only.split(",")):
        with ThreadPoolExecutor(3) as ex: done = list(ex.map(lambda p: session(p, a.by), w))
        for parts, r in zip(w, done):
            if r is None: continue
            R, d = r; drawn = lambda q, z: [p for p in q if (z / f"{p}.txt").exists() and (z / f"{p}.txt").read_text().strip()]; take = lambda q, z: [(D / f"{p}.txt").write_text((z / f"{p}.txt").read_text()) for p in drawn(q, z)]; take(parts, d)
            if (none := [p for p in parts if p not in drawn(parts, d)]) and (r := session(none, a.by)): R["parts"].update(r[0]["parts"]); take(none, r[1])      # a session that stopped half way: the rest once more
            bad = [p for p in parts if p in R["parts"] and not ok(R["parts"][p], p)]
            for p in parts: s = R["parts"].get(p, {}); print(f"{(time.time() - t0) / 60:5.1f} min  {p:12} " + ("  ".join(f"{k} {s[k]:g}" for k in ("found", "false", "colour", "blob", "bare", "shapes") if k in s) or ("drawn new" if p in judge.new and (D / f"{p}.txt").exists() else "NOT DRAWN")) + ("" if p not in bad else "   does not pass"), flush=True)
            if bad and a.by2 and (r2 := session(bad, a.by2, True)):
                for p in bad:
                    s, z = r2[0]["parts"].get(p), R["parts"][p]; better = s and (ok(s, p) or s["found"] + s["colour"] - s["false"] - .01 * min(s["blob"], 2000) - .02 * s.get("bare", 0) > z["found"] + z["colour"] - z["false"] - .01 * min(z["blob"], 2000) - .02 * z.get("bare", 0)); print(f"            {p}: the second hand is {'better' if better else 'no better'}: {s}", flush=True)
                    if better: (D / f"{p}.txt").write_text((r2[1] / f"{p}.txt").read_text())
    B = Board(str(c.run), dir=a.dir); gone = [p for p in B.order if p not in B.new and p not in B.layers]; gone and a.only and print(f"not drawn yet: {', '.join(gone)}. The finished figure is judged when every part is there", flush=True); W = [] if gone and a.only else B.whole(); by_part = {}                          # the finished figure: what no part was asked for goes back to the part it is nearest to, once
    for _, p, w in W: by_part.setdefault(p, []).append(f"- {w}"); print(f"  the whole: {p}: {w}", flush=True)
    for p, w in by_part.items():
        if (r := session([p], a.by2 or a.by, True, "\n".join(w[:8]))) and (r[1] / f"{p}.txt").exists():
            old = (D / f"{p}.txt").read_text(); was = B.passes(p, B.gate(p)[0]); (D / f"{p}.txt").write_text((r[1] / f"{p}.txt").read_text()); B2 = Board(str(c.run), dir=a.dir); size = lambda Q: sum(z for z, q, _ in Q if q == p); ok2 = (B2.passes(p, B2.gate(p)[0]) or not was) and size(B2.whole()) < size(W); print(f"            {p}: {'mended' if ok2 else 'no better, the old one stays'}", flush=True)
            if not ok2: (D / f"{p}.txt").write_text(old)
    B = Board(str(c.run), dir=a.dir); share, _ = B.left(); W = [] if gone and a.only else B.whole(); print(f"{share}% of her is drawn" + ("" if gone and a.only else f", {len(W)} places left")); a.no_export or B.export(c.cels)
    T = dict(minutes=round((time.time() - t0) / 60, 1), dollars=round(sum(r["dollars"] or 0 for r in total), 2), out=sum(r["tokens"]["out"] for r in total), sessions=len(total), drawn=share, places=len(W)); (D / "total.json").write_text(json.dumps(dict(T, sessions_=total), indent=1)); print(json.dumps(T))
    if a.whole: from . import easel_whole; easel_whole.main(a)


if __name__ == "__main__": main()
