# kirie: for the agent that runs it

One picture of a character in, a rigged Live2D-compatible figure out (`.moc3`, an editable Mochi Maker project, a page to try
it in). You are the director: a painter (an image model) paints the parts, or a drawer (a language model) draws them as shapes; the code measures, assembles and rigs, the gates say
what is wrong and where. You look at two things with your own eyes, the master and the final sheets, and you write one file.

## Start here

```sh
uv venv && uv pip install -e .          # once. No uv? https://docs.astral.sh/uv/
.venv/bin/kirie setup                   # once: fetches and builds the pinned rig backend (Node 20+)
.venv/bin/kirie doctor                  # what is here, what is missing, what to do about it
source .venv/bin/activate               # from here on it is just `kirie`
```

`doctor` checks this machine, the painter and the drawer without spending anything. Do what it says until it ends in "ready". What you can install yourself, install, after asking the user.

**Who makes the parts?** `doctor` says. Inside Claude Code and Codex the drawer is there already: tell the user so.

- **No image model: propose drawing first, the image model second** ([docs/DRAW.md](docs/DRAW.md)). Drawing takes about 45 to 95 minutes for the upper body (hair decides) and 40 more for the rest of the figure (`kirie draw NAME --whole`), usage on a Claude or ChatGPT subscription instead of money
  (at list price 7 dollars for plain hair, 25 for a mane of loose strands; 10 to 13 more for the rest), flat colours and ink lines. It needs a clean **frontal** drawing: a picture in another pose has to be drawn from the front first, by an image model (one picture),
  in a chat window by hand (`--painter manual`) or by the artist.
- **An image model is there:** say in one sentence what each is better at. Soft painting, any pose: the image model. Flat ink drawings, even and editable lines, later changes said in words: the language model.
- **Neither:** `doctor` prints a text for the user. Pass it on in your own words and wait. In short: an account with an image model, the simplest is one [OpenRouter](https://openrouter.ai/keys) key, which they write into
  `private/.env` themselves. Never ask for a key in the chat, never print one, never put one into a command line.

Before anything is bought or drawn, settle four things with the user:

1. **The picture.** One character, the face well visible, the long side at least 1000 px (drawn: 2000 px, from the front); larger is better. Whose is it? It should be theirs, commissioned, or free to use. It is sent to the service that paints or draws: say so.
2. **How much of her.** Upper body (19 to 64 pictures in our runs: 3 dollars when all goes well, 8 when it does not; drawn: time and usage, above) or down to the shoes (image model: 42 to 58 pictures, 5 to 8 dollars). The rest of the figure can be added later. Name the price before you start; it is their money or their usage. `max_dollars_per_run` in `kirie.toml` stops the painter.
3. **What you cannot see.** Trousers or a skirt, shoes, how tall, what hangs loose, an adult's build. Ask once, then decide the rest yourself.
4. **Where it goes.** VTube Studio (`kirie vts`), the browser (`kirie view`), or another program (`.moc3`, `.mochi`, `kirie psd`).

To see everything but the painter work, for free: `kirie demo && kirie rig demo && kirie view demo`.

**You need** a shell, eyes for pictures, and patience for a run of one to two hours. No eyes? Then the user does the two looks. Read [docs/METHOD.md](docs/METHOD.md) once for why each step is the way it is.

## The run

```sh
kirie new NAME picture.png              # two master candidates and what is wrong with them  -> LOOK
kirie master NAME 0                     # your pick
$EDITOR runs/NAME/cast.toml             # the character file (docs/CAST.md), from what you see in the master; grid.jpg beside it is for reading places off
kirie paint NAME                        # every cel
kirie fix NAME                          # gates -> tickets -> repaint, until nothing fails (--rounds 3)
kirie whole NAME                        # the rest of the figure, drawn on from the master: two candidates  -> LOOK
kirie whole NAME --pick 0               # the two sheets below the head                                     -> LOOK
kirie paint NAME --sheet body           # torso, arms, skirt ...; then --sheet legs
kirie fix NAME --sheet body
kirie whole NAME --view back            # tails, wings, from the user's own drawing ([back], docs/CAST.md); then paint NAME --sheet back
kirie rig NAME                          # landmarks, rig, export -> runs/NAME/model/export
kirie check NAME                        # all gates, the exported model included
kirie sheet NAME                        # pictures and a film  -> LOOK
kirie review NAME                       # a fresh reviewer, if one is configured
kirie view NAME                         # the model in the browser: pointer, camera, microphone
kirie story NAME                        # how she was made: every picture of the run, its request and its ticket, as one page
kirie vts NAME...                       # a zip for VTube Studio: mapping, hotkeys, instructions
```

**Drawn, not painted:** `kirie new`, `master`, the character file, then `kirie draw NAME` in place of `paint`; `rig`, `check`, `kirie draw NAME --fix` in place of `fix`, `rig` and `check` again, `sheet`. Claude Opus draws (medium, high mends);
GPT-6.3 Astra where there is no `claude`; Sonnet and Haiku are not for this. One change in words: `kirie draw NAME --ask PART WORDS`. [docs/DRAW.md](docs/DRAW.md)

Everything is cached by what was asked: running a step again costs nothing unless its prompt or its reference changed. A picture takes about a minute; six are painted at a time. `examples/*/cast.toml` are eight finished character files to learn from.

## Where you are needed

1. **The master.** Compare it with the reference: is it the same person, with the same attitude? Same marks, on the same side? Are the two brows, and the two eyes, one pair? (Small differences the rig evens out; one brow raised on purpose is `odd = true`.) Say what is
   wrong in `kirie new NAME picture.png --notes "..."` and draw again. Two more candidates cost less than one wrong character.
   If the drawing has become smoother and sweeter than the reference, another painter may keep the hand better: `--painter NAME`, the names are in `kirie.toml`.
   `kirie master` then has it drawn again sharp.
2. **The character file.** Go over the master from back to front and ask of each thing: *does it move on its own, or lie between two
   other things?* Then it is a part. What hangs (a braid, an earring, a tassel) gets `swing`; what is worn on the head (a hat, a mask, horns) gets a `shape`. docs/CAST.md has a worked example.
   Arms in other poses, other hands, a cup to hold: docs/CAST.md "Arms in other poses". First one picture of her in each pose, `kirie design NAME POSE`, and look at its hands beside the reference: too slim or stiff here stays so. Then `kirie draw NAME --arms` traces it into parts (docs/DRAW.md).
   For the whole figure say what she wears below the waist and how she is built; then describe her parts in `[body.*]` and `[legs.*]`. An upper body alone needs none of that.
3. **A request that is refused.** Image services refuse a picture now and then, mostly for bare skin. Ask once more (`--take 1`); say in `wear` or `part` plainly what she wears; or let another painter do that one part (`--painter`).
4. **What the loop could not settle.** `kirie check` prints every failure with a place. First ask whether the part is defined right:
   two failed rounds on one part nearly always mean the character file asks for the wrong thing, not that the painter is bad.
   Some failures stay: the finished examples pass 92 to 96 of 100 checks. `restack` means that something is drawn otherwise than in the master: look at the place. Lines called `shade` are notes about tone; leave them.
5. **The sheets.** Look at all of them, full size, before you call it done. Then tell the user honestly what is not perfect. `failed.jpg` is the poses the last `kirie check` failed in,
   the places framed in red. A rebuild puts the old pictures aside as `sheets_old/`: run `kirie sheet` again.

## Rules

- Never paste pixels of the master or of one cel into another, and never retouch a cel by hand. If a cel is wrong, the request was: change
  the request (`note`, `part`, `without`) or the view it is painted from. A drawn cel is changed by asking the drawer (`--ask`, `--fix`).
- A ticket names a place (percent of the picture) and an amount. "Make it better" buys another random picture.
- Never loosen a limit in `kirie/gates.json` to get a pass. If a gate is wrong, fix the gate and run `kirie sabotage` on a good character.
- Changed the code? Keep a copy of `runs/NAME/model`, build again, and `kirie rigdiff COPY NAME` says which points moved, in which pose and how far. "The two are one model" is the answer you want for everything you did not mean to change.
- `runs/` and `private/` never go into git. A character belongs to whoever made it: use art you made, commissioned or may use.

## Making it yours

**The user has a graphics card and no wish to pay?** [docs/LOCAL.md](docs/LOCAL.md): two open models through ComfyUI paint every part, a third makes the first drawing (from tags: you write them, the guide says how). If one picture is bought, it is the first drawing. One Suzu was made without any: `examples/suzu/home.toml`.

Another image model, another agent, another reviewer, another rig format: [docs/ADAPT.md](docs/ADAPT.md). The code is small and meant to be changed: `painter.py` calls the models, `cels.py` asks for the parts (`peel.py` and `comfy.py` do that with local models),
`gates.py`, `gates_model.py` and `gates_arms.py` judge, `finish.py` mends hidden edges, `pose.py` says where every point goes, `worn.py` does the same for hats, horns and masks, `arms.py` for arms in other poses, hands and what they hold, `rig.py` builds the model, `rigdiff.py` compares two, `kept.py` keeps the slow measurements until a cel, the character file or the code changes. The prompts are in `prompts/`.
