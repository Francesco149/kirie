"""A whole character drawn by a language model: python -m kirie.easel_all RUN [--by codex:gpt-6.3-astra:low] [--by2 ...] [--dir draw] [--only PART,..]

Front to back, in waves: a part is drawn when all that covers it is there. The small parts of the face are one session, every other part has one of its own. A part whose gates
do not pass is given to the second drawer (--by2) once, on top of what is there. At the end the parts are written as cels (kirie's own gates, `kirie fix` and `kirie rig` go on from there)
and as SVG."""
import argparse, json, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from .cast import ROOT, Cast


def waves(order, parts, only=None):
    """order: back to front -> [[parts of one session, ..], ..], front to back. The small parts of an eye share a session. A wave holds sessions whose parts lie beside each other: the features and what is in front of them, head and body, what hangs on the body"""
    S = []
    for k in order[::-1]:
        if only and k not in only: continue
        if S and parts[k].get("tile") and parts[S[-1][-1]].get("tile"): S[-1].append(k)
        else: S.append([k])
    W = []; kind = lambda q: "tile" if parts[q[0]].get("tile") else "body" if q[0] in ("head", "body") or parts[q[0]].get("on") == "body" else q[0]
    for q in S:
        if W and (kind(q) == "tile" and kind(W[-1][-1]) not in ("tile", "body") or kind(q) == kind(W[-1][-1]) == "body" and len(W[-1]) < 3): W[-1].append(q)
        else: W.append([q])
    return W


def hands():
    """the drawers this machine has: first hand, second hand"""
    if shutil.which("codex"): return "codex:gpt-6.3-astra:low", "codex:gpt-6.3-astra:medium"
    return "claude:opus:low", "claude:opus:medium"


def main(argv=None):
    ap = argparse.ArgumentParser(prog="kirie.easel_all", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("run"); ap.add_argument("--by", help="who draws, as claude:MODEL:EFFORT or codex:MODEL:EFFORT. Without it: Astra low where codex is, else Opus low"); ap.add_argument("--by2", help="who mends what did not pass: the same, medium"); ap.add_argument("--dir", default="draw"); ap.add_argument("--only"); ap.add_argument("--minutes", type=float, default=25); ap.add_argument("--no-export", action="store_true")
    a = ap.parse_args(argv); a.by = a.by or hands()[0]; a.by2 = a.by2 or hands()[1]; print(f"drawn by {a.by}, mended by {a.by2}", flush=True); c = Cast(a.run); D = c.run / a.dir; D.mkdir(exist_ok=True); t0 = time.time(); total = []; from .easel import Board
    judge = Board(str(c.run), dir=a.dir); ok = lambda s, p: judge.passes(p, {"bare": 0, **s})
    def session(parts, by, mend=False):
        d = f"{a.dir}/_{parts[0]}{'_2' if mend else ''}"; q = [sys.executable, "-m", "kirie.easel_run", str(c.run), ",".join(parts), "--by", by, "--dir", d, "--seed", a.dir, "--minutes", str(a.minutes), *(["--mend"] if mend else [])]; (c.run / d).mkdir(parents=True, exist_ok=True); r = subprocess.run(q, capture_output=True, text=True, cwd=ROOT)
        if r.returncode: print(f"  {parts}: {r.stderr[-400:]}", flush=True); return None
        R = json.loads(r.stdout.strip().splitlines()[-1]); total.append(R); return R, c.run / d
    for w in waves(judge.order, c.parts, a.only and a.only.split(",")):
        with ThreadPoolExecutor(3) as ex: done = list(ex.map(lambda p: session(p, a.by), w))
        for parts, r in zip(w, done):
            if r is None: continue
            R, d = r; [(D / f"{p}.txt").write_text((d / f"{p}.txt").read_text()) for p in parts if (d / f"{p}.txt").exists()]; bad = [p for p in parts if p in R["parts"] and not ok(R["parts"][p], p)]
            for p in parts: s = R["parts"].get(p, {}); print(f"{(time.time() - t0) / 60:5.1f} min  {p:12} " + ("  ".join(f"{k} {s[k]:g}" for k in ("found", "false", "colour", "blob", "bare", "shapes") if k in s) or "drawn new") + ("" if p not in bad else "   does not pass"), flush=True)
            if bad and a.by2 and (r2 := session(bad, a.by2, True)):
                for p in bad:
                    s, z = r2[0]["parts"].get(p), R["parts"][p]; better = s and (ok(s, p) or s["found"] + s["colour"] - s["false"] - .01 * min(s["blob"], 2000) - .02 * s.get("bare", 0) > z["found"] + z["colour"] - z["false"] - .01 * min(z["blob"], 2000) - .02 * z.get("bare", 0)); print(f"            {p}: the second hand is {'better' if better else 'no better'}: {s}", flush=True)
                    if better: (D / f"{p}.txt").write_text((r2[1] / f"{p}.txt").read_text())
    B = Board(str(c.run), dir=a.dir); share, o = B.left(); print(f"{share}% of her is drawn" + ("; nobody has drawn " + ", ".join(f"x {b[0]}-{b[2]} y {b[1]}-{b[3]}" for _, b in o) if o else "")); a.no_export or B.export(c.cels)
    T = dict(minutes=round((time.time() - t0) / 60, 1), dollars=round(sum(r["dollars"] or 0 for r in total), 2), out=sum(r["tokens"]["out"] for r in total), sessions=len(total), drawn=share); (D / "total.json").write_text(json.dumps(dict(T, sessions_=total), indent=1)); print(json.dumps(T))


if __name__ == "__main__": main()
