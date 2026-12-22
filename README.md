# kirie

**One picture of a character in, a clean rigged figure out**, from the hair to the shoes or only the upper body: a Live2D-compatible `.moc3` for VTube Studio and other Cubism-based
programs, the editable project, a layered PSD, and a page in which your camera moves it.

**[See how it works, and move Suzu and Beni yourself](https://francesco149.github.io/kirie/)** · **[No image model? A language model draws her](https://francesco149.github.io/kirie/drawn.html)**

![From one picture to a moving model](examples/strip.jpg)

The trick is not a better image model. It is never cutting the picture apart, measuring everything that can be measured, and sending
what is wrong back to the painter with an address: *"the ponytail, between 56% and 80% of the width and 43% and 62% of the height, ends
in a clean cut where the jacket was; it goes on by another 8 to 15%"*. An agent runs the whole thing; you look twice.

## What you get

- head turns in nine directions with real depth, tilt, breathing
- a body that stands on its feet, leans from the hips and turns as one solid; arms that move at shoulder, elbow and wrist, under the standard names
- if you ask for them: arms in other poses (raised, before the chest, both together), hands that change, and something to hold, a cup she can bring to her lips ([docs/CAST.md](docs/CAST.md) "Arms in other poses")
- eyes that shut properly, smile, wink, look around; brows with height, angle and form
- a mouth drawn in the character's own line, from two numbers (how open, which form), with teeth and tongue
- hats whose brim opens and closes, masks, bows, horns and animal ears that turn with the head they sit on
- hair, ponytails, braids, earrings, ribbons, skirts and open jackets that swing by physics and keep hanging down when the head tilts
- a shadow of the head on the neck that moves like one
- seven expressions, and the standard parameter names, so face tracking maps itself

## Start: hand it to your agent

kirie is made to be run by a coding agent. Give yours this, with a picture:

> Clone https://github.com/Francesco149/kirie, read AGENTS.md, and make a VTuber model of the character in this picture. Tell me first what you need from me and what it will cost.

It checks your machine (`kirie doctor`), tells you what is missing, asks what it cannot see in the picture, and runs the rest. You look twice: at the first drawing and at the result.

**What you have to bring**

- A picture of a character that is yours, commissioned, or free to use.
- A coding agent with eyes for pictures. Everything here was directed by Claude Opus 5.5 in Claude Code; bring whichever you like.
- Something that makes the parts, one of these two:
  - **No image model: your agent's own model draws them** ([docs/DRAW.md](docs/DRAW.md)). Inside Claude Code or Codex it is there already. It draws the upper body as shapes in about 45 to 95 minutes, the rest of the figure down to the shoes in 40 more, and arms in other poses with their hands in about 10 a pose, on your Claude or ChatGPT
    subscription (usage, not money; at list price 7 dollars for plain hair and 25 for a mane of loose strands, 10 to 13 for the rest of the figure, about 4 for each arm pose). Good for flat colours and ink lines, with even, editable lines and changes said in words. It needs your picture to be a clean **frontal** drawing: turning
    another pose into that is an image model's job (one picture), a chat window's by hand, or the artist's. Claude Opus is what we recommend, GPT-6.3 Astra is usable.
  - **An image model** paints them. The simplest is one [OpenRouter](https://openrouter.ai/keys) key, because it reaches both models that work best here: **Nano Banana 3** for the parts and **GPT Image 2.6** for the first drawing.
    You pay per picture: 3 to 8 dollars for a character, mistakes included. It takes a picture in any pose, paints soft drawings and finishes the figure down to the shoes. Keys from Google or OpenAI, a Higgsfield account or a
    chat window work too: [docs/ADAPT.md](docs/ADAPT.md). With a graphics card of 10 GB the parts can also be painted at home, for nothing, by two open models, and a third can make the first drawing: [docs/LOCAL.md](docs/LOCAL.md).
    How close that comes, up close: [cloud or home?](https://francesco149.github.io/kirie/local.html)

These are recommendations from use. None of these companies is connected with this project.

**Try it without paying.** Suzu's finished parts are on the release page:

```sh
git clone https://github.com/Francesco149/kirie && cd kirie
uv venv && uv pip install -e .              # Python 3.11+, https://docs.astral.sh/uv/
.venv/bin/kirie setup                       # builds the rig backend, once (Node 20+)
.venv/bin/kirie demo                        # Suzu's parts, 130 MB
.venv/bin/kirie rig demo && .venv/bin/kirie view demo      # your camera moves her, in the browser
```

**Or only take the models**: Suzu and Beni for VTube Studio are on the [release page](https://github.com/Francesco149/kirie/releases/latest), with instructions.

### By hand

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

**What a run costs.** A whole figure took 42 to 58 pictures, all mistakes included: 72 to 111 credits on Higgsfield, where these were made, or 5 to 8 dollars at the prices we measured on OpenRouter. An upper body takes about 20 pictures if nothing goes wrong; ours took 19 to 64.

**What these runs do not prove.** Beni was started cold, and she did not go through untouched: several faults in this code came to light and were repaired on the way, and three of her parts (the coat, the dress, the back hair) needed tickets written by hand.
So expect a new kind of hairstyle or coat to find something new. The gates will say where.

**Other checks.** All exports were loaded in Live2D's own Cubism Core 5.1: consistent, every point within 0.0005 px of ours. `kirie sabotage` breaks a character in up to 41 ways, and the gate meant for each has to catch it ([docs/GATES.md](docs/GATES.md)).
The viewer's face tracking was driven with a test video in place of a webcam: head, mouth and gaze follow. Five models were loaded and driven by a live face in VTube Studio on Windows, with the settings `kirie vts` writes. Not tested: hand tracking, and phones.

## Limits

- A hand keeps the pose it is drawn in, and an arm at her side does not bend up to her face: every such pose is a drawing of its own, and the model changes from one to the other. Each starts from one picture of her in that pose, which you judge first (`kirie design`: an image model, an artist or the language model); a language model then takes it apart. So far for one character, and not tried in VTube Studio yet.
- A thing that two parts share without a line between them (a sleeve that runs into an open jacket) needs its seam said in numbers in the character file.
- Head turns are made for about 20 degrees to each side. It is a drawing that turns, not a 3D model.
- It was tuned on inked, cel-shaded characters. Soft painterly styles without outlines weaken the gates that look for ink.
- A thing the character file does not name stays painted on whatever it lies on, and does not move by itself.
- Neither painter nor drawer is deterministic. Two runs give two models, and now and then one part needs another round.
- Drawn without an image model: only from a frontal drawing with flat colours and ink lines. Two figures have been drawn down to the shoes so far, one of them below a painted upper body.

## Credits and licences

The code is MIT. The rig is written by [Mochi Maker](https://github.com/waifucave/Mochi-Maker) (MIT), fetched by `kirie setup`, not bundled.
The viewer's face tracking is MediaPipe (Apache 2.0), loaded by the page. `rig/core-check.mjs` loads Live2D's own Cubism Core from their server under
their licence; nothing of it is in this repository. Live2D and Cubism are trademarks of Live2D Inc.; this project has no connection with them.

The hand that a language model starts from (`kirie/data/hand.npz`) is a piece of the [MakeHuman](https://github.com/makehumancommunity/makehuman) base mesh, released as CC0 by its authors.

The characters in `examples/` were made for this repository and are MIT as well. Yours belong to whoever made them: use pictures you made, commissioned
or may use.
