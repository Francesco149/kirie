"""The master: one neutral front view redrawn from the reference. Everything after it is measured against it, so this is the
one place where a person (or your agent) should look hard before going on."""
import shutil
from concurrent.futures import ThreadPoolExecutor
from .cast import ROOT
from .painter import Painter


def draw(cast, ref, takes=2, notes="", painter=None):
    cast.run.mkdir(parents=True, exist_ok=True); r = cast.run / "ref.png"
    if not r.exists() or r.read_bytes() != open(ref, "rb").read(): shutil.copy(ref, r)
    P = Painter(painter, cast.run); t = (ROOT / "prompts/master.txt").read_text().format(bg="a light neutral grey (#C8C8C8)", notes=notes).strip()
    def one(i): shutil.copy(P.paint(t, [r], size="4k", aspect="3:4", take=i, label="master"), cast.run / f"master_{i}.png"); print(f"  master_{i}.png", flush=True)
    with ThreadPoolExecutor(4) as ex: list(ex.map(one, range(takes)))
    print(f"look at {cast.run}/master_*.png, then: kirie master {cast.name} N")
