"""kirie setup: what it needs beside Python. Fetches the rig backend at its pinned commit and builds it, without running anybody's install scripts."""
import shutil, subprocess
from .model import PIN, TOOL

REPO = "https://github.com/waifucave/Mochi-Maker"


def run():
    for c, why in (("node", "20 or later: the rig backend and the evaluator"), ("npm", "to build the rig backend"), ("git", "to fetch it"), ("ffmpeg", "only for the film")): print(f"  {c:7} {shutil.which(c) or 'MISSING (' + why + ')'}")
    sh = lambda *a, d=TOOL: subprocess.run(a, cwd=d, check=True)
    if not TOOL.exists(): TOOL.parent.mkdir(parents=True, exist_ok=True); sh("git", "clone", "-q", REPO, str(TOOL), d=TOOL.parent)
    at = subprocess.run(["git", "rev-parse", "HEAD"], cwd=TOOL, capture_output=True, text=True).stdout.strip()
    if at != PIN: sh("git", "fetch", "-q", "origin"); sh("git", "checkout", "-q", PIN)
    if at != PIN or not (TOOL / "packages/cli/dist/main.js").exists(): sh("npm", "ci", "--ignore-scripts", "--no-audit", "--no-fund"); sh("npm", "run", "build")
    print(f"  rig backend ready: Mochi Maker {PIN[:10]} in {TOOL}")
