"""kirie: the command line. `kirie --help`"""
import argparse, pathlib, shutil, sys
from .cast import Cast, ROOT


def main():
    ap = argparse.ArgumentParser(prog="kirie", description=__doc__); s = ap.add_subparsers(dest="cmd", required=True)
    p = s.add_parser("new", help="a run from one picture: draws the master candidates"); p.add_argument("name"); p.add_argument("ref"); p.add_argument("--takes", type=int, default=2); p.add_argument("--notes", default=""); p.add_argument("--painter")
    p = s.add_parser("master", help="pick master candidate N (or a file of your own)"); p.add_argument("name"); p.add_argument("pick"); p.add_argument("--painter"); p.add_argument("--mend", default="", help="one thing to put right in it, in words")
    p = s.add_parser("whole", help="finish the figure down to the feet: candidates to look at"); p.add_argument("name"); p.add_argument("--takes", type=int, default=2); p.add_argument("--pick", type=int); p.add_argument("--view", choices=("body", "legs", "back"), help="one sheet again; `back`, from your own drawing ([back] in the character file), buys no picture"); p.add_argument("--mend", default=""); p.add_argument("--window", type=float, nargs=4, metavar=("X0", "Y0", "X1", "Y1"), help="with --mend: only this part of the sheet, in fractions, enlarged"); p.add_argument("--take", type=int, default=0); p.add_argument("--notes", default=""); p.add_argument("--painter")
    p = s.add_parser("paint", help="paint the cels"); p.add_argument("name"); p.add_argument("parts", nargs="*"); p.add_argument("--take", type=int); p.add_argument("--painter"); p.add_argument("--ticket", default="")
    p = s.add_parser("draw", help="a language model draws the cels instead, as shapes, and no picture is bought (docs/DRAW.md)", add_help=False)
    p = s.add_parser("design", help="one picture of her with an arm in another pose, by an image model or --file: what `kirie draw NAME --arms` traces"); p.add_argument("name"); p.add_argument("pose", help="a name from [arms.*], or hang for the hanging hands"); p.add_argument("words", nargs="?", default="", help="more about it"); p.add_argument("--take", type=int, default=0); p.add_argument("--painter"); p.add_argument("--file", help="a picture of your own in the framing of arms/design/base.png")
    p = s.add_parser("rig", help="measure the face, build the model, export it"); p.add_argument("name")
    p = s.add_parser("check", help="every gate, on the cels and on the exported model"); p.add_argument("name"); p.add_argument("--cels", action="store_true")
    p = s.add_parser("fix", help="send every failing cel back to the painter with a ticket, until nothing fails"); p.add_argument("name"); p.add_argument("--rounds", type=int, default=3); p.add_argument("--painter")
    p = s.add_parser("view", help="look at the model in the browser: pointer, camera, microphone"); p.add_argument("name"); p.add_argument("--port", type=int, default=8641); p.add_argument("--no-open", action="store_true")
    p = s.add_parser("sabotage", help="break a good character on purpose and see whether the gates notice"); p.add_argument("name"); p.add_argument("--workers", type=int, default=5); p.add_argument("--only", nargs="+", default=(), help="these faults alone, by name")
    p = s.add_parser("sheet", help="pictures and a film of the exported model, to look at"); p.add_argument("name"); p.add_argument("--no-film", action="store_true")
    p = s.add_parser("review", help="a blind review of the sheets by a fresh pair of eyes"); p.add_argument("name")
    p = s.add_parser("story", help="how this character was made, every picture of the run in order, as one page"); p.add_argument("name"); p.add_argument("--no-open", action="store_true")
    p = s.add_parser("vts", help="models ready for VTube Studio, with mapping, hotkeys and instructions, as one zip"); p.add_argument("names", nargs="+"); p.add_argument("--out")
    p = s.add_parser("doctor", help="is everything here that a run needs? Says what is missing and what to do"); p.add_argument("--paint", action="store_true", help="also buy two small pictures and measure the painter"); p.add_argument("--painter"); p.add_argument("--json", action="store_true")
    p = s.add_parser("demo", help="a finished character's parts, to try everything but the painter for free"); p.add_argument("name", nargs="?", default="demo"); p.add_argument("--file", help="a pack on this machine instead of the download")
    p = s.add_parser("grid", help="the master under a grid, to read places off for the character file"); p.add_argument("name"); p.add_argument("picture", nargs="?")
    s.add_parser("setup", help="fetch and build the rig backend (once)")
    p = s.add_parser("psd", help="the cels as a layered Photoshop file"); p.add_argument("name")
    p = s.add_parser("best", help="try every picture of a part that was already painted, keep the best"); p.add_argument("name"); p.add_argument("parts", nargs="+")
    p = s.add_parser("rigdiff", help="what differs between two built models: which points, in which pose, how far"); p.add_argument("a", help="a run, a model's folder or a .model3.json"); p.add_argument("b"); p.add_argument("--px", type=float, default=.2, help="what counts as the same, in master pixels"); p.add_argument("--json", help="write it to this file as well")
    for n in ("paint", "fix", "check", "best"): s.choices[n].add_argument("--sheet", choices=("body", "legs", "back"), help="the parts of one sheet of the whole figure")
    a, rest = ap.parse_known_args()
    if rest and a.cmd != "draw": ap.error(f"unrecognized arguments: {' '.join(rest)}")
    if a.cmd == "new":
        from . import master
        master.draw(Cast(a.name), a.ref, a.takes, a.notes, a.painter)
    elif a.cmd == "master":
        from . import master, start
        c = Cast(a.name); f = pathlib.Path(a.pick); f = f if f.exists() else c.run / f"master_{a.pick}.png"; f = master.mend(c, f, a.mend, a.painter) if a.mend else f; master.sharpen(c, f, a.painter); start.starter(c); start.grid(c)
    elif a.cmd == "whole":
        from . import whole
        c = Cast(a.name)
        if a.view and a.mend: whole.mend(c, a.view, a.mend, a.painter, a.take, a.window)
        elif a.view == "back": whole.behind(c)
        elif a.view: whole.view(c, a.view, a.painter, a.take, a.notes)
        elif a.pick is None: whole.draw(c, a.takes, a.notes, a.painter)
        else:
            from concurrent.futures import ThreadPoolExecutor
            whole.pick(c, a.pick)
            with ThreadPoolExecutor(2) as ex: list(ex.map(lambda s: whole.view(c, s, a.painter), ("body", "legs")))
            if "back" in c.t: whole.behind(c)
    elif a.cmd == "paint":
        from . import cels
        c = Cast(a.name, a.sheet); k = a.parts or list(c.parts)
        cels.paint(c, k, tickets={x: a.ticket for x in k} if a.ticket else None, takes={x: a.take for x in k} if a.take is not None else None, painter=a.painter)
    elif a.cmd == "draw":
        from . import easel_all
        easel_all.main(rest)
    elif a.cmd == "design":
        from . import design
        design.make(Cast(a.name), a.pose, a.words, a.take, a.painter, a.file)
    elif a.cmd == "fix":
        from . import fix
        fix.run(Cast(a.name, a.sheet), a.rounds, a.painter)
    elif a.cmd == "view":
        from . import view
        view.serve(Cast(a.name), a.port, not a.no_open)
    elif a.cmd == "sabotage":
        from . import sabotage
        sys.exit(0 if sabotage.run(Cast(a.name), a.workers, a.only) else 1)
    elif a.cmd == "sheet":
        from . import sheets
        sheets.make(Cast(a.name), not a.no_film)
    elif a.cmd == "story":
        import webbrowser
        from . import story
        from . import sheets
        c = Cast(a.name); sheets.current(c); o = story.make(c); a.no_open or webbrowser.open(o.as_uri())
    elif a.cmd == "vts":
        from . import vts
        vts.pack(a.names, a.out)
    elif a.cmd == "doctor":
        from . import doctor
        sys.exit(0 if doctor.run(a.paint, a.json, a.painter) else 1)
    elif a.cmd == "demo":
        from . import demo
        demo.fetch(a.name, a.file)
    elif a.cmd == "grid":
        from . import start
        start.grid(Cast(a.name), a.picture)
    elif a.cmd == "rigdiff":
        from . import rigdiff
        sys.exit(0 if rigdiff.run(a.a, a.b, a.px, a.json) else 1)
    elif a.cmd == "review":
        from . import review
        review.run(Cast(a.name))
    elif a.cmd == "setup":
        from . import setup
        setup.run()
    elif a.cmd == "psd":
        from . import psd
        psd.export(Cast(a.name))
    elif a.cmd == "best":
        from . import best
        c = Cast(a.name, a.sheet)
        for k in a.parts: print(k); best.pick(c, k)
    elif a.cmd == "rig":
        from . import face, gates, rig
        c = Cast(a.name); gates.solve_order(c); f = face.measure(c); face.picture(c, f, c.run / "face.jpg"); m, log = rig.build(c, f, c.run / "model"); from . import sheets; sheets.retire(c)
        print(f"  {len(m.meshes)} meshes, {sum(v['verts'] for v in m.meshes.values())} points, {len(m.params)} parameters -> {m.out / 'export'}")
    elif a.cmd == "check":
        import json
        from . import face, gates, gates_model
        c = Cast(a.name, a.sheet); gates.solve_order(c); f = None if a.sheet else face.measure(c); R = gates.Report(); C = gates.check_cels(c, R, f); gates.check_chest(c, R, f); far = {}
        for q in c.sheets():
            gates.solve_order(q); S = gates.Report(); far[q.sheet] = gates.check_cels(q, S, None); R.rows += [{**r, "part": f"{q.sheet}/{r['part']}"} for r in S.rows]      # the cels of a whole figure's sheets
        if not a.cels and not a.sheet and (c.run / "model/export").exists(): gates_model.check_model(c, f, R, C, far)
        if not a.sheet: from . import sheets; sheets.retire(c)
        gates.show(R); (c.run / "report.json").write_text(json.dumps(R.rows, indent=1)); sys.exit(1 if R.bad() else 0)


FIRST = {"master.png": "kirie new {n} picture.png, then kirie master {n} 0", "cast.toml": "kirie master {n} 0", "face.json": "kirie rig {n}", "whole.json": "kirie whole {n}, then kirie whole {n} --pick 0", "whole.png": "kirie whole {n}, then kirie whole {n} --pick 0", "parts.json": "kirie rig {n}", "ref.png": "kirie new {n} picture.png"}


def run():
    """the command, with a step that was left out named instead of a traceback"""
    try: main()
    except FileNotFoundError as e:
        p = pathlib.Path(str(e.filename or "")); runs = ROOT / "runs"
        if not p.is_relative_to(runs) or p == runs: raise
        n = p.relative_to(runs).parts[0]
        if not (runs / n).exists(): sys.exit(f"kirie: there is no runs/{n}. A character starts with: kirie new {n} picture.png")
        of = p.relative_to(runs / n).parts[0]; first = FIRST.get(p.name) or (f"kirie paint {n}" + f" --sheet {of}" * (of in ("body", "legs", "back")) if "cels" in p.parts else f"kirie master {n} 0" if p.name.startswith("master_") else None); sys.exit(f"kirie: {p.relative_to(ROOT)} is not there yet." + (f" First: {first.format(n=n)}" if first else " The order of the steps is in AGENTS.md"))


if __name__ == "__main__":
    run()
