# Painting on your own graphics card

A character can be painted without any account, by two or three open models on an ordinary graphics card. It costs electricity and about a quarter of an hour for a whole figure on one RTX 3080,
repairs not counted, and the pictures stay on your machine. The first drawing can come from home too, from another model ([below](#the-first-drawing)). It decides everything after it and it is one picture, so if you buy only one, buy that one:
`kirie new`, `kirie master` with a large model, everything else with `--painter local`.

The cloud is still better and stays what kirie uses unless told otherwise. The same characters painted both ways, up close: [cloud or home?](https://francesco149.github.io/kirie/local.html)

## What you need

| | |
|---|---|
| A graphics card | 10 GB or more for both models. We used an RTX 3080 (10 GB), an RX 7800 XT (16 GB) and an RTX 5060 (8 GB, only for Qwen-Image 2.1 at 1 megapixel) |
| [ComfyUI](https://github.com/comfyanonymous/ComfyUI) 0.36 or newer, running | tested with 0.44 and 0.45; only its own nodes are used |
| FLUX 3 Image Klein, distilled ([files](https://huggingface.co/black-forest-labs/flux-3-image-klein-comfy), free after a click) | `flux3-image-klein-int8-convrot.safetensors`, `qwen3vl_4b_int8_convrot.safetensors`, `flux2-vae.safetensors`. We ran the same model as a Q8 GGUF, which needs the node pack ComfyUI-GGUF |
| Qwen-Image 2.1 ([files](https://huggingface.co/Comfy-Org/Qwen-Image-2.1)) | `qwen_image_2.1_int8_convrot.safetensors`, `qwen3vl_8b_int8_convrot.safetensors`, `qwen_image_2.1_vae_bf16.safetensors` |
| For the first drawing: Anima Aesthetic 1.1 ([files](https://huggingface.co/circlestone-labs/Anima)) with SnapRef v3 ([weights](https://huggingface.co/0ppxnhximxr/snapref-v3), [node](https://github.com/ArcAnima/SnapRef)) | `anima-aesthetic-v1.1.safetensors`, `qwen_3_06b_base.safetensors`, `qwen_image_vae.safetensors`; `snapref_v3.safetensors` goes into `models/loras`, the folder `comfyui_nodes/snapref` into `custom_nodes` |
| and to enlarge it: [4x-AnimeSharp](https://huggingface.co/Kim2091/AnimeSharp) | `4x-AnimeSharp.pth` in `models/upscale_models` |

Read the licences. Klein is free for small companies, Qwen-Image 2.1 is for research and non-commercial use. Anima's weights are for non-commercial use, and its licence lets you use the pictures for anything. All of them can change.

```toml
# private/kirie.local.toml
default_painter = "local"

[painter.local]
kind = "comfy"
servers = [{url = "http://127.0.0.1:8188", models = ["klein3", "qwen21", "anima"]}]      # more than one machine: they share the work. Without "anima" the first drawing is not made at home

[painter.local.files.klein3]                  # only if your files have other names
unet = "flux3_image_klein_sd-Q8_0.gguf"
```

A machine that can do less says so: `servers = [{url = "http://127.0.0.1:8188"}, {url = "http://10.0.0.7:8188", models = ["qwen21"], mp = 1.1, files = {qwen21 = {kv_dtype = "int8"}}}]`.
With 16 GB of memory beside an 8 GB card, `mp = 1.1` and `kv_dtype = "int8"` are needed: Qwen keeps a cache that grows with the picture.

Then everything goes as always: `kirie paint`, `kirie fix`, `kirie whole`, `kirie rig`. `kirie doctor` says what is missing.

With room for a third model (20B, 16 GB of graphics memory, or patience) add Qwen-Image-Edit-2511 (Apache 2.0: [`qwen_image_edit_2511_int8_convrot.safetensors`](https://huggingface.co/Comfy-Org/Qwen-Image-Edit_ComfyUI),
[`qwen_2.5_vl_7b_fp8_scaled.safetensors` and `qwen_image_vae.safetensors`](https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI), and the [4-step LoRA](https://huggingface.co/lightx2v/Qwen-Image-Edit-2511-Lightning); we ran the model as a Q5 GGUF) and name it: `models = ["klein3", "qwen21", "qwen2511"]`.
It takes the hair and the head off without moving anything else by more than a third of a pixel. (Not the face: it drew a nose of its own.)

## How good is it

The same master drawings, the same character files, the same gates, one painted by the large models and once at home (December 2026):

| | large models | at home | what a person sees |
|---|---|---|---|
| **Suzu**, whole figure, heavy ink | 148 of 160 gates, 42 pictures | 143 of 159 | side by side you have to look twice: the pleats of the skirt are softer, thin loose strands beside the ears are missing. The blind reviewer, who would stream with the first, would not yet stream with the second: an ear that looks doubled in a turn |
| **Toba**, upper body, a soft style with little ink | 86 of 90 gates, 64 pictures | 78 of 94 | clearly behind: the eyes came out narrower and the top of the braid is cut |
| **Suzu, all of her**, the first drawing too | 160 of 172 gates | 170 of 186 | another drawing of the same girl, as finished as the cloud's: heavier ink, heavier lashes, a harder stare. Her nails are missing. The blind reviewer would not yet stream with her: in a full turn the far edge of the cheek, where the ear folds away, is ragged. The cloud's has that too, but not against black hair |
| **Beni**'s dress, coat, legs, pin, tassel, earring, lashes | some after several tries | at the first or second try, every gate passed | no difference that we could name |

(The gates have grown since the first rows were counted: by one that looks for a backdrop that was not taken off.)

So: strong outlines and flat colours work well, soft painterly styles do not yet. Plan an evening with a new character, not a quarter of an hour: the painting is quick, finding the two or three steps that need words of their own is not.

## The first drawing

`kirie new ana ana.png --painter local --takes 4 --notes "TAGS"`, then pick one: `kirie master ana 2 --painter local`. A drawing takes a little over a minute on an RTX 3080.

The model is Anima, with SnapRef, which carries the character and the way she is drawn over from one picture. It is the one step where the model reads tags instead of sentences (Danbooru's, with commas):

```
1girl, solo, adult woman, short stack, plump, huge breasts, cleavage, light green hair, very long hair, wavy hair, twintails, blunt bangs, sidelocks,
single dark green streak, large dark purple hair bows, pink eyes, v-shaped eyebrows, blush lines, black choker, golden jingle bell, off-shoulder sweater,
lilac cable knit sweater, black camisole, open eyes, smirk
```

- **Say all of it.** The picture says who she is, the tags keep it: without them hair ends early and clothes change. Build and bust too: our first try with another model said nothing about them and got a stiff, flat figure.
- **Say colours exactly.** "Black hair bows" made black holes out of plum ones. "Cream collar" made a lace collar round the neck of a fox in a kimono.
- **`open eyes`**, always. "Half-closed eyes" gives a drawing no eye can be taken from.
- **Take four and look.** It is her nearly every time, but it adds things: a second hairpin, an earring on the other side, a choker.
- **A mouth in two strokes** is its habit. `kirie master ana 2 --painter local --mend "the mouth is one single unbroken thin line, with the same smile"` puts one thing right and leaves the rest; compare `master_mended.png` with the pick.

We tried it on five characters, one of them seen from behind in her picture, one a man. A reviewer who did not know which was which still put the large model's Suzu first and this one second: at home the heavy lashes cover too much of her eyes. We find the one from home truer to the figure and to the artist's black ink. Both are good.
What did worse: Klein, with a full description, draws her well but softer and on paper grain. Illustrious (WAI 17) with an IP-Adapter draws the prettiest girl, but another one. Anima's base version takes long sentences badly; the Aesthetic version does not mind them.

### All of her at home

Suzu exists a third time, without one picture from the cloud: [`examples/suzu/home.toml`](../examples/suzu/home.toml) is her character file. The order that worked:

```sh
kirie new suzu ref.png --painter local --takes 4 --notes "TAGS"        # -> LOOK, pick
kirie master suzu 3 --painter local --mend "Remove the brown shadow on the neck ..."      # one thing at a time, each from the file before
kirie master suzu runs/suzu/master_mended.png --painter local --mend "Remove the black shadow between the chin and the choker ..."
kirie paint suzu --painter local                                       # -> LOOK at the enlarged eyes
kirie whole suzu --takes 4 --painter local                             # -> LOOK, then --pick N
kirie whole suzu --view body --painter local --mend "Redraw only the hand as ..." --window 0 .59 .257 .845        # and 1 .59 .743 .845 for the other: x0 > x1 sends it mirrored
kirie paint suzu --sheet body --painter local; kirie paint suzu --sheet legs --painter local
```

- **Mend the drawing first.** A shadow under the chin becomes a pointed chin, a shadow on the neck stays on the neck when the head turns. "**Remove** the black shadow" works, "the shadow is gone" changed nothing.
- **The backdrop.** Anima likes a warm grey, and that was as good as the colour of her hair. `kirie master` now gives the drawing another quiet colour, as far from all of hers as there is, when the old one is too near.
- **Hands** need a window, several takes and simple words. A loosely closed hand comes out well, spread fingers do not.
- **A skirt asked for alone** comes out a third too narrow. Peel it: the body off, then the legs off (`[peel.hips]`, `[peel.skirt]`).
- **The loop is not a judge of taste.** It kept a sleeve without its folds because its lines lay a little closer. What it did not keep is in `runs/NAME/tries/`.

## How it works: the character is peeled

A large model does in one request what prompts/part.txt asks: "only this part, complete, in its place, on nothing". A small one cannot. With everything gone at once it has nothing
to hold on to, and draws the part anew, larger, somewhere else. But it changes a *whole* picture very well. So things are taken off one after the other, each time from a picture that still looks
like a picture, until a part stands alone:

```
master ─ hairless ─ bald ─┬─ head
       │                  └─ body
       ├─ short (no tails, no bows) ─ front hair
       ├─ hair ─ hair without bows ─ the two tails
       ├─ a window round the bows ─ bows
       └─ the enlarged face ─ cleared face ─ lashes, whites, irises, the closed eye
```

This is [METHOD.md](METHOD.md) "What lies behind is painted from a view", for every part. The steps are in [prompts/peel.toml](../prompts/peel.toml); `kirie` makes the tree from the character file.

What we learned, in the order in which it cost us time:

1. **Two models, two jobs.** Klein takes things off a whole picture and leaves the rest where it is (0.3 to 1 px off on a 3500 px wide drawing). Qwen lifts one thing out and returns real transparency.
   The other way round both are poor: Klein enlarges a thing that is left alone, Qwen bends the picture a little more with every step.
2. **Leave something to hold on to.** "Remove the hair, the eyes, the brows and the mouth" moved the chin by 45 px. First the hair, with the face left in place, then the face: 1 px.
3. **Ask for a picture that could exist.** "Only the fringe and the front locks" failed five times. "Cut off both twin tails" gave a girl with short hair, and then "remove the girl" gave the front hair.
4. **Small things in a window.** A bell, a pin, bows: cut the place out of the master and enlarge it. The character file says where: `window = [x0, y0, x1, y1]`, in fractions of the picture (`kirie grid NAME`).
5. **Never name what should not be there** unless you say that it goes. "Where the collar band crossed the sleeve ..." brought the collar band back.
6. **The reference goes in at the size that comes out.** Nodes that resize it silently are why people say that these models shift a picture by 8 px.
7. **Mend after every step, not at the end.** Each pass leaves a little grain, bends the colours by 5 to 20 levels and moves the drawing by a pixel or two, and the next pass makes more of it. Code puts all three right
   against the picture the step came from (`comfy.calm`, `flat`, `onto`, `tone`).
8. **The front hair is what you could see before.** Asked for the hair alone, every model also draws the inside of it, right where the face belongs. Nothing lies on the front hair, so all of it shows in the picture before: what does not, goes (`comfy.seen`).
9. **A number is not a look.** Our first Toba had no face: hair was painted over it, and 66 of 75 gates passed all the same. Look at the sheets.
10. **Compare like with like.** Colours are put right by what both pictures show. Where one shows paper and the other legs, they have nothing to say to each other; ours said it all the same, and pulled lilac towards grey.
11. **What a small model draws in the middle, code puts back.** An iris that is completed behind the lid lands in the middle of the eye and a third too large, and she looks past you. What was seen of it says where it belongs (`comfy.gaze`); the line of the jaw is taken from the picture before (`comfy.jaw`).
12. **Black paint has no outline, it is one.** Code that looks for ink by contrast finds none in black hair.
13. **A new picture is free.** A step that does not lie on its picture is painted again, by the other model, then with another seed, and the best one stays.

## Your own steps

A character file can change any step and add others. Most characters need only the first table:

```toml
[peel]
who = "the girl"                    # how the requests speak of the character
her = "her"

[peel.bald]                         # name what is special about the face: "marks on the skin" lost a blush, "dark colour" made magenta eyes brown
say = "... keep the pink hatched blush lines on both cheeks ..."

[parts.bows]
window = [0.12, 0.03, 0.88, 0.42]   # where the bows are

[peel.body_arms]                    # a standard step with other words
say = "Remove the neck, the choker, ... Only the two separate arms remain ..."

[peel.hips]                         # a step of your own
sheet = "body"
of = "master"
say = "Remove her upper body ..."

[peel.skirt]                        # the step that makes the part `skirt`, now from that picture
of = "hips"
```

One picture can make two parts. A bow lies on the hair with its knot and hangs behind it with its ends:

```toml
[parts.ribbons]
peel = "own"                        # the requests for the other parts do not speak of it
under = "hair_front"

[peel.ribbons]
of = "bows"                         # the same picture ...
same = true
within = [[0, 0.235, 1, 1], [0.255, 0.165, 0.745, 1]]      # ... below the loops and between them, and a little under the bow: the two never move quite alike

[peel.bows]
within = [[0, 0, 1, 0.20], [0, 0.20, 0.30, 0.27], [0.70, 0.20, 1, 0.27]]
```

Look at `runs/NAME/cache/step_*.png` when a part is wrong: the fault is nearly always one step earlier.
