# kirie

**One picture of a character in, a clean rigged figure out**, from the hair to the shoes or only the upper body: a Live2D-compatible `.moc3` for VTube Studio and other Cubism-based
programs, the editable project, a layered PSD, and a page in which your camera moves it.

![From one picture to a moving model](examples/strip.jpg)

The trick is not a better image model. It is never cutting the picture apart, measuring everything that can be measured, and sending
what is wrong back to the painter with an address: *"the ponytail, between 56% and 80% of the width and 43% and 62% of the height, ends
in a clean cut where the jacket was; it goes on by another 8 to 15%"*. An agent runs the whole thing; you look twice.

## What you get

- head turns in nine directions with real depth, tilt, breathing
- a body that stands on its feet, leans from the hips and turns as one solid; arms that move at shoulder, elbow and wrist, under the standard names
- eyes that shut properly, smile, wink, look around; brows with height, angle and form
- a mouth drawn in the character's own line, from two numbers (how open, which form), with teeth and tongue
- hats whose brim opens and closes, masks, bows, horns and animal ears that turn with the head they sit on
- hair, ponytails, braids, earrings, ribbons, skirts and open jackets that swing by physics and keep hanging down when the head tilts
- a shadow of the head on the neck that moves like one
- seven expressions, and the standard parameter names, so face tracking maps itself

## Start

You need Python 3.11+, [uv](https://docs.astral.sh/uv/), Node 20+, and an image model that edits pictures (Gemini, OpenAI, Higgsfield, or
anything you can call from a shell: [docs/ADAPT.md](docs/ADAPT.md)).

```sh
git clone <this repo> && cd kirie
uv venv && uv pip install -e .
.venv/bin/kirie setup                       # fetches and builds the rig backend, once
mkdir -p private && $EDITOR private/kirie.local.toml     # which painter: docs/ADAPT.md
```

Then give your agent [AGENTS.md](AGENTS.md) and a picture: *"Make a model of this character with kirie."* Or do it by hand:

```sh
kirie new ana ana.png        # draws her twice from the front; pick the one that is still her
kirie master ana 0
$EDITOR runs/ana/cast.toml   # what is special about her: a ponytail, a hat, earrings (docs/CAST.md)
kirie paint ana && kirie fix ana

kirie whole ana              # the rest of the figure, drawn on from the upper body (leave this block out for an upper body alone)
kirie whole ana --pick 0
kirie paint ana --sheet body && kirie paint ana --sheet legs && kirie fix ana --sheet body

kirie rig ana && kirie check ana
kirie sheet ana && kirie view ana
kirie story ana              # a page that shows how she was made, step by step, from the run's own files
kirie vts ana                # a zip for VTube Studio, with mapping, hotkeys and instructions
```

Using the model in VTube Studio: [docs/VTS.md](docs/VTS.md).

## How it works

1. **One master.** The reference, in whatever pose, is redrawn once from the front. Everything is measured against that picture.
2. **Each part is painted whole** by the image model, with real transparency and its hidden side. No pixel is ever cut out of the master.
3. **Gates** lay the parts back on each other, compare them with the master, look for cuts, holes, doubles and missing pieces, and write tickets.
4. **The figure is drawn on from the master.** Asking for a whole figure at once costs half of the face. So the upper body comes first, as large as possible; then the painter finishes the same drawing down to the soles.
5. **A loop** repaints only what failed, judges every new picture alone, and stops when a repaint no longer helps.
6. **One pose function** says where every point goes; the model is that function, sampled.
7. **More gates** load the exported file and look for tearing, bare edges, bad blinks, hair that moves the wrong way and feet that slide, in up to 39 poses.
8. **A reviewer who has not seen the work** looks at the result.

Why each step is like that, and what did not work: [docs/METHOD.md](docs/METHOD.md). The gates: [docs/GATES.md](docs/GATES.md). The defects they
come from: [docs/DEFECTS.md](docs/DEFECTS.md).

## Proof

Eight characters were made for this repository, each one to break the tool in a new way. The pictures above show, from left to right, what went in, the redrawn
master, two moments of the finished model, and the whole figure where there is one.

| Character | | What makes it hard | Gates passed | Pictures painted | Blind reviewer |
|---|---|---|---|---|---|
| Beni | whole figure | hair put up and falling at once, a tassel, an open fur coat, a hand at her cheek | 144 of 157 | 58 | would stream with it; 1 severe: "the master's black shadow under the chin has become a light one", which is meant |
| Kiriko | whole figure | a mane in two colours, a cord with loops, an open jacket, hoops over hair | 174 of 188 | 55 | would stream with it framed to the bust, 0 severe |
| Suzu | whole figure | winking, tongue out, a hand before her face, twin tails, bows, a skirt | 146 of 158 | 42 | would stream with it, 0 severe |
| Marisol | upper body | wild curls, headscarf, hoops, head resting on her hand | 111 of 117 | 44 | passed on an older build |
| Kasumi | upper body | seen from behind over the shoulder, fox ears, very long hair | 103 of 108 | 21 | passed on an older build |
| Toba | upper body | turtleneck, braid over the shoulder | 84 of 88 | 64 | passed on an older build |
| Momo | upper body | horns and ears between curls, glasses | 85 of 90 | 52 | passed on an older build |
| Ren | upper body | a hood standing behind the neck, shadows under the eyes | 79 of 82 | 19 | passed on an older build |

The reviewer is a vision model that gets only the sheets, the films and [docs/REVIEW.md](docs/REVIEW.md), in a new session each time. It always lists two dozen smaller things; "severe" is what it expects a viewer to
notice at once. The brief became much stricter for the three whole figures: it now asks layer by layer which way things move. The five older characters have not been looked at again since.

**What a run costs.** A whole figure took 42 to 58 pictures, 72 to 111 credits on Higgsfield, all mistakes included. An upper body takes about 20 pictures if nothing goes wrong.

**What these runs do not prove.** Beni was started cold, and she did not go through untouched: several faults in this code came to light and were repaired on the way, and three of her parts (the coat, the dress, the back hair) needed tickets written by hand.
So expect a new kind of hairstyle or coat to find something new. The gates will say where.

**Other checks.** All exports were loaded in Live2D's own Cubism Core 5.1: consistent, every point within 0.0005 px of ours. `kirie sabotage` broke a whole figure in 21 ways and an upper body in 19, and the gate meant for it caught every one.
The viewer's face tracking was driven with a test video in place of a webcam: head, mouth and gaze follow. Not tested by us: VTube Studio itself with a live face, and hand tracking.

## Limits

- Hands keep the one pose they are drawn in. Arms move at the sides of the body; they do not reach across it or up to the face.
- A thing that two parts share without a line between them (a sleeve that runs into an open jacket) needs its seam said in numbers in the character file.
- Head turns are made for about 20 degrees to each side. It is a drawing that turns, not a 3D model.
- It was tuned on inked, cel-shaded characters. Soft painterly styles without outlines weaken the gates that look for ink.
- A thing the character file does not name stays painted on whatever it lies on, and does not move by itself.
- The painter is not deterministic. Two runs give two models, and now and then one part needs another round.

## Credits and licences

The code is MIT. The rig is written by [Mochi Maker](https://github.com/waifucave/Mochi-Maker) (MIT), fetched by `kirie setup`, not bundled.
The viewer's face tracking is MediaPipe (Apache 2.0), loaded by the page. `rig/core-check.mjs` loads Live2D's own Cubism Core from their server under
their licence; nothing of it is in this repository. Live2D and Cubism are trademarks of Live2D Inc.; this project has no connection with them.

The characters in `examples/` were made for this repository and are MIT as well. Yours belong to whoever made them: use pictures you made, commissioned
or may use.
