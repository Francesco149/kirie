"""kirie review: the sheets and docs/REVIEW.md in an empty folder, handed to a fresh reviewer that knows nothing of the work.
The reviewer is a command in the config ([reviewer] cmd, {dir} = the folder; what it prints is the review), or you."""
import shutil, subprocess, tempfile
from pathlib import Path
from .cast import ROOT
from .painter import config


def run(cast):
    m, s = cast.run / "model/export", cast.run / "sheets/rest.jpg"
    if not s.exists() or any(f.stat().st_mtime > s.stat().st_mtime for f in m.glob("*.moc3")): from . import sheets; sheets.make(cast)      # never a review of the pictures of an older model
    d = Path(tempfile.mkdtemp(prefix="kirie-review-")); shutil.copy(ROOT / "docs/REVIEW.md", d / "AGENTS.md")
    for f in (cast.run / "sheets").glob("*"): shutil.copy(f, d / f.name)
    c = config().get("reviewer", {}).get("cmd")
    if not c: print(f"  no [reviewer] in the config. Give {d} to somebody who has not seen the work (AGENTS.md is the brief)"); return
    r = subprocess.run([x.format(dir=d) for x in c], capture_output=True, text=True, timeout=3000); (cast.run / "review.md").write_text(r.stdout); print(r.stdout or r.stderr[-1500:])
