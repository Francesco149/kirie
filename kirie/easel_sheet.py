"""Several drawings of one part side by side, with what each cost: python -m kirie.easel_sheet RUN PART[,PART] OUT.jpg DIR...  (the first cell is the master, the second the painted cel if there is one)"""
import json, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from .cels import face_box, rgba
from .easel import Board


def table(rows):
    print(f"{'by':34} {'lines':>6} {'false':>6} {'colour':>6} {'patch':>6} {'shapes':>6} {'min':>5} {'turns':>5} {'out tok':>7} {'$':>6}  end")
    for d, R in rows:
        p = list(R["parts"].values()); a = lambda k: np.mean([q[k] for q in p]) if p else 0; print(f"{R['by'].split(':', 1)[1] + (' raw' if R['raw'] else ''):34} {a('found'):6.1f} {a('false'):6.1f} {a('colour'):6.1f} {max([q['blob'] for q in p], default=0):6.0f} {sum(q['shapes'] for q in p):6d} {R['minutes']:5.1f} {R['turns']:5d} {R['tokens']['out']:7d} {R['dollars'] or 0:6.2f}  {R['end']}")


def main():
    run, parts, out, *dirs = sys.argv[1:]; parts = parts.split(","); B = [(d, Board(run, dir=d)) for d in dirs]; b = B[0][1]; has = [(d, q) for d, q in B if any(p in q.layers and q.layers[p].shapes for p in parts)]
    P = np.vstack([s.P for _, q in has[:1] for p in parts if p in q.layers for s in q.layers[p].shapes if len(s.P)]); lo, hi = np.maximum(P.min(0) - 40, 0), np.minimum(P.max(0) + 40, [b.W, b.H]); s = float(max(hi - lo)); fr = (float((lo[0] + hi[0] - s) / 2), float((lo[1] + hi[1] - s) / 2), s)
    n = len(has) + 2; cols = min(n, 5 if n > 8 else 4); w = 2560 // cols; cells = [("the master", Image.fromarray(b.ref(fr, w)))]; c = Image.new("RGBA", (b.W, b.H), tuple(int(v) for v in b.bg) + (255,)); any_ = False
    for p in b.order:
        f = b.cast.cels / f"{p}.png"
        if p not in parts or not f.exists(): continue
        q = Image.fromarray(rgba(f), "RGBA"); any_ = True
        if b.cast.parts[p].get("tile"): x0, y0, x1, y1 = face_box(b.cast); q = q.resize((x1 - x0, y1 - y0), Image.LANCZOS); c.alpha_composite(q, (max(x0, 0), max(y0, 0)))
        else: c.alpha_composite(q.crop((0, 0, b.W, b.H)))
    if any_: cells.append(("image model", c.convert("RGB").crop(tuple(int(v) for v in (fr[0], fr[1], fr[0] + s, fr[1] + s))).resize((w, w), Image.LANCZOS)))
    rows = []
    for d, q in has:
        R = json.loads((q.dir / "result.json").read_text()) if (q.dir / "result.json").exists() else None; R and rows.append((d, R)); a = lambda k: np.mean([v[k] for v in R["parts"].values()])
        t = f"{R['by'].split(':', 1)[1]}{' raw' if R['raw'] else ''}   lines {a('found'):.0f}  false {a('false'):.0f}  colour {a('colour'):.0f}   {R['minutes']:.0f} min  ${R['dollars'] or 0:.2f}" if R else d; cells.append((t, Image.fromarray(q.mine(fr, parts, w, ss=2)[0].clip(0, 255).astype(np.uint8))))
    f = ImageFont.load_default(size=20); r = -(-len(cells) // cols); o = Image.new("RGB", (w * cols, (w + 30) * r), (255, 255, 255)); D = ImageDraw.Draw(o)
    for i, (t, im) in enumerate(cells): x, y = i % cols * w, i // cols * (w + 30); o.paste(im, (x, y + 30)); D.text((x + 6, y + 3), t, fill=(0, 0, 0), font=f)
    o.save(out, quality=92); table(sorted(rows, key=lambda r: r[1]["by"])); print(o.size, "->", out)


if __name__ == "__main__": main()
