"""kirie: the command line. `kirie --help`"""
import argparse, pathlib, shutil, sys
from .cast import Cast, ROOT


def main():
    ap = argparse.ArgumentParser(prog="kirie", description=__doc__); s = ap.add_subparsers(dest="cmd", required=True)
    p = s.add_parser("new", help="a run from one picture: draws the master candidates"); p.add_argument("name"); p.add_argument("ref"); p.add_argument("--takes", type=int, default=2); p.add_argument("--notes", default=""); p.add_argument("--painter")
    p = s.add_parser("master", help="pick master candidate N (or a file of your own)"); p.add_argument("name"); p.add_argument("pick")
    p = s.add_parser("paint", help="paint the cels"); p.add_argument("name"); p.add_argument("parts", nargs="*"); p.add_argument("--take", type=int); p.add_argument("--painter"); p.add_argument("--ticket", default="")
    p = s.add_parser("rig", help="measure the face, build the model, export it"); p.add_argument("name")
    p = s.add_parser("check", help="every gate, on the cels and on the exported model"); p.add_argument("name"); p.add_argument("--cels", action="store_true")
    p = s.add_parser("fix", help="send every failing cel back to the painter with a ticket, until nothing fails"); p.add_argument("name"); p.add_argument("--rounds", type=int, default=3); p.add_argument("--painter")
    a = ap.parse_args()
    if a.cmd == "new":
        from . import master
        master.draw(Cast(a.name), a.ref, a.takes, a.notes, a.painter)
    elif a.cmd == "master":
        c = Cast(a.name); f = pathlib.Path(a.pick); shutil.copy(f if f.exists() else c.run / f"master_{a.pick}.png", c.master)
    elif a.cmd == "paint":
        from . import cels
        c = Cast(a.name); k = a.parts or list(c.parts)
        cels.paint(c, k, tickets={x: a.ticket for x in k} if a.ticket else None, takes={x: a.take for x in k} if a.take is not None else None, painter=a.painter)
    elif a.cmd == "fix":
        from . import fix
        fix.run(Cast(a.name), a.rounds, a.painter)
    elif a.cmd == "rig":
        from . import face, gates, rig
        c = Cast(a.name); gates.solve_order(c); f = face.measure(c); face.picture(c, f, c.run / "face.jpg"); m, log = rig.build(c, f, c.run / "model")
        print(f"  {len(m.meshes)} meshes, {sum(v['verts'] for v in m.meshes.values())} points, {len(m.params)} parameters -> {m.out / 'export'}")
    elif a.cmd == "check":
        import json
        from . import face, gates, gates_model
        c = Cast(a.name); gates.solve_order(c); f = face.measure(c); R = gates.Report(); C = gates.check_cels(c, R, f)
        if not a.cels and (c.run / "model/export").exists(): gates_model.check_model(c, f, R, C)
        gates.show(R); (c.run / "report.json").write_text(json.dumps(R.rows, indent=1)); sys.exit(1 if R.bad() else 0)


if __name__ == "__main__":
    main()
