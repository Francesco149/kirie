"""kirie demo: a finished character without the pictures having to be bought: every part of Suzu as it was painted, from the release page. Rig her, look at
her, change the rig and see what it does. It also tells whether everything but the painter works here. -> runs/demo"""
import io, json, shutil, urllib.request, zipfile
from pathlib import Path
from .cast import ROOT

URL = "https://github.com/Francesco149/kirie/releases/latest/download/kirie-demo-suzu.zip"
NEEDS = ("cast.toml", "ref.png", "master.png", "face_box.json", "tile_face.png", "order.json", "tint.png", "whole.json", "whole.png", "cels/*.png", "cels/*.json", "body/master.png", "body/sheet.json", "body/order.json", "body/cels/*.png", "body/cels/*.json", "legs/master.png", "legs/sheet.json", "legs/order.json", "legs/cels/*.png", "legs/cels/*.json")


def fetch(name="demo", file=None):
    d = ROOT / "runs" / name
    if (d / "cast.toml").exists(): print(f"  runs/{name} is there already"); return d
    if file: b = Path(file).read_bytes()
    else:
        print(f"  {URL}", flush=True); r = urllib.request.urlopen(urllib.request.Request(URL, headers={"User-Agent": "kirie"}), timeout=60); n = int(r.headers.get("Content-Length") or 0); b = bytearray()
        while (c := r.read(1 << 20)): b += c; print(f"\r  {len(b) / 1e6:.0f} of {n / 1e6:.0f} MB", end="", flush=True)
        print()
    with zipfile.ZipFile(io.BytesIO(bytes(b))) as z:
        for i in z.infolist():
            p = (d / i.filename).resolve()
            if not i.is_dir() and p.is_relative_to(d.resolve()): p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(z.read(i))
    print(f"  runs/{name}: now `kirie rig {name}`, then `kirie view {name}`"); return d


def pack(cast, out):
    """what the release holds: the inputs of the rig, nothing that it makes"""
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for g in NEEDS:
            for f in sorted(cast.run.glob(g)):
                if not f.name.startswith("."): z.write(f, f.relative_to(cast.run).as_posix(), zipfile.ZIP_STORED if f.suffix == ".png" else zipfile.ZIP_DEFLATED)
    print(f"  {out}  {Path(out).stat().st_size / 1e6:.0f} MB")
