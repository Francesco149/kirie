# The character file (`runs/NAME/cast.toml`)

The only thing written by hand. `kirie master` puts a starter there. Standard parts need nothing: `hair_back` (the inner side of the hair), `body`, `head`, `hair_front`,
the eyes and brows. `hair_long`, loose hair that hangs down behind the shoulders, is painted as soon as it has a section. You only say what is different about this character.
`"+ ..."` adds to the standard wording, which is in [prompts/parts.toml](../prompts/parts.toml).

```toml
name = "Kiriko"
mouth = "plain"                                   # plain, small, wide, cat, fang
bust = {at = [[0.405, 0.63], [0.60, 0.63]], r = [0.105, 0.075], give = 1.0}      # optional: centres, half sizes, how freely

[parts.hair_front]
part = "+, together with the silver scissors hair clip"     # "+ ..." adds to the standard wording, anything else replaces it
without = "+, no ponytail, no red and white cord"

[parts.tail]                                       # a part of her own
from = "nobody"                                    # painted from the view without her body: it lies behind the shoulders
over = "hair_back"                                 # where it starts in the stack; the final order is solved from the pictures
part = "the PONYTAIL: the big messy side ponytail, ash blonde outside and burnt orange inside, from the tie to all of its tips"
hidden = "It is complete from its root to its tips, also behind the cord and the front hair."
without = "no head, no fringe, no front locks, no cord, no body"
rides = "hair_back"                                # turns with the head at the depth of the back hair
swing = {root = [0.60, 0.16], amount = 7}          # hangs from here (fractions of the picture), swings 7 degrees; how fast follows from its length
```

All places are fractions of the master (0..1, from the top left). `kirie grid NAME` lays a grid over it to read them off.

| Key | Meaning |
|---|---|
| `part`, `hidden`, `without` | what is on the cel; how it goes on where something covers it; what must be gone. Name colours and things as a stranger would see them |
| `note` | one more sentence for the painter |
| `look` | a second picture sent along (a file in the folder of the run, or of the sheet): say in `note` what to take from it |
| `from = "nobody"` | paint it from the view with the body taken off: for everything that hangs behind shoulders or collar |
| `from = "behind"` | from the view with the front of the hairstyle taken off as well: for back hair under hair that is put up or very full |
| `ends = "body"` | on a sheet: it comes out from under that part (a skirt under the hem of a sweater). Its side then runs in one line from the end of the hem to its own corner, and nothing grows on above it |
| `tucked = true` | on the legs: above the corners of the skirt they show only between its edges (a slit), never beside it |
| `solid = true` | one closed surface (a skirt, a panel, the back of a coat): the gate `hole` then watches for gaps |
| `tile = "face"` | paint it from the magnified face: glasses, face paint |
| `over`, `under` | a first guess of its place in the stack. `kirie` then tries every place and keeps the one that gives the master back; things that lie *between* locks (horns, ears) are interleaved by themselves |
| `rides` | `hair_front`, `hair_back`, `head` or `ear`: it bends along with that when she turns. For what is soft or small and lies flat: a ribbon, a pin. What hangs from a pin rides what the pin rides. For what is stiff and has a shape of its own, `shape` |
| `shape` | what is worn on the head, as a solid of its own (next section): `lies`, `stands`, `hat`, `brim`. Left out, a stiff thing that does not `ride` gets `lies` or `stands` by how much of it touches the hair |
| `depth` | a number instead: 0 is beside the axis of the head, 1 the tip of the nose, below 0 behind the ears. Only for what floats: a halo. Anything that touches the head slides over it like a sticker with one depth |
| `on = "body"` | it belongs to the body, not to the head (a braid over the shoulder, headphones round the neck) |
| `behind_cheek = true` | On a pair of ear pendants with `rides = "ear"` and `swing.roots`: let the far one pass behind the jaw. |
| `tuck = 0.235` | On `hair_front` after `head`: put the locks below this y fraction behind the cheek (starts at next mesh row). Use where hair parts to show the ear. |
| `drape = 0.53` | For `on = "body"` with one `swing.root` and `rides`: the root follows the head at that depth, easing into the body by this y fraction. Set the root behind the ear, not down at the tie. |
| `swing` | `root` (or `roots`, one a side), `amount` in degrees (left out: from the drawn length, 12 for an earring, 7 for a tail; half as much for hair on the back), `plumb` (how far it keeps hanging straight down when the head tilts: 1 is a plumb line), `length` (longer is slower; left out it follows from the drawing, 5 for an earring, 14 for a tail as long as a forearm, 22 for a mane to the knees: write it only to overrule that, for something stiff say), `pin` (how much of it stays still at the root), `rigid = true` (an earring turns as a whole), `along` (only a loose end of something stiff swings: the fold and the tip of a hat's point, `[[x, y], [x, y]]`) |
| `window` | where it is, `[x0, y0, x1, y1]`: for painting with local models, which get small things from an enlarged window (docs/LOCAL.md) |
| `between = "tails"` | on `hair_back`: the inside of the hair hangs as one closed curtain between these two tails, in their dark shade |
| `outer = 0.7` | on `hair_back`: the inside of the hair has another colour than the outside. Beyond this share of its half width it takes the front hair's shade: that is what shows beside it in a turn |
| `off = true` | a standard part this character does not have |

`[peel]` (`who = "the girl"`, `her = "her"`, and steps of its own) is read only when local models paint: docs/LOCAL.md.

Top level: `order` (optional array of part names from back to front, as on a body sheet; fixes an ambiguous overlap, e.g. a braid that must always stay behind the face), `hair_shadow` (0 to 1, the fringe's shadow on the skin; .5), `chin_shadow` (0 to 1, the head's shadow on the neck; 1, or 0 where the painter shaded the neck of an upper body), `texture_scale` (.75), `atlas` (4096), `face_box`.

## The face she rests with

A character may look calmer in the flat drawing than she is. `[rest]` says how she looks when nobody asks anything of her: a smirk, one low brow. One line for each parameter that is not where the drawing has it.

```toml
[rest]
ParamMouthForm = 0.85
ParamBrowRY = -0.71
ParamBrowLY = -0.50
```

These become the defaults of the exported model, so sheets, gates and the browser show them. Expressions still end where they would without it. Only the gate `rest` looks at the drawing's own face. The exporter reads the same section.

## What is worn on the head

A hat, a mask, a horn turns with the head only if every point of it has its own depth, and if it is pinned where it touches. The shapes do both; you say which one it is.

```toml
[parts.mask]                     # a mask at the side of the head, a clip, a bow: lies on the hair, tilted the way the hair is under it
shape = "lies"                   # (found by itself when more than 40% of it lies on the hair)

[parts.ears]                     # animal ears, horns: pinned where they leave the hair, turned outwards
shape = "stands"

[parts.hat]                      # crown and upper side of the brim
shape = "hat"
band = [[0.368, 0.254], [0.627, 0.284]]      # where the crown meets the brim: its left and its right end
swing = {along = [[0.60, 0.125], [0.742, 0.293]], amount = 9, length = 9}      # the bent tip hangs loose: from the fold to its end

[parts.brim]                     # the underside of the brim, seen behind the head: the far half of the same disc
shape = "brim"
under = "hair_back"
```

Fine tuning, rarely needed: `faces` (which way a `lies` looks, in degrees to the picture's right), `leans` (a `stands` that tips back, 0.3 is a lot), `round` (how far it stands out, .45 for `lies`, .2 for `stands`), `brim` on a hat (how far the brim reaches
forward past the crown, in half face widths, .35), `sits` (the part it sits on when that is not the front hair), `of` on a brim (the hat's name). What goes round the head and is soft (a headscarf, a ribbon) is no solid: it `rides` the front hair. What swings can have a shape as well (bows).

## The whole figure

Two more sections ask for the rest of the body. Without them you get an upper body.

```toml
[whole]
legs_from = 0.25                 # only if the sheet of the legs has to begin higher up (a long coat behind them): its upper edge, as a fraction of the height of whole.png
heads = 5.6                      # how tall she is, in heads with the hair. 5 is short, 7 is tall
hands = 0.54                     # only if a coat or a wide skirt hangs lower than the hands: where the fingertips are in whole.png
ref = true                       # show the painter the original picture as well
build = "a 26 year old adult woman, short, soft and chubby: full round hips, thick soft thighs"
wear = "Below the sweater: a short black pleated skirt. Black thigh-high stockings ... The sleeves end in wide cuffs at the wrists."

[body]                           # the sheet from the mouth to the fingertips. Standard parts: body (the torso), arm_r, arm_l
order = ["skirt", "arm_r", "arm_l", "body"]      # back to front, if you know it; else it is solved from the pictures
keep = ", the choker, the sweater with its wide collar band, and the skirt"      # what stays when head and hair are taken off

[body.arm_r]                     # HER right arm: on the left side of the picture
hidden = "The sleeve goes on underneath the collar band and ends there in a round cap ..."
reach = 0.4                      # how far ParamArmRA spreads it (1 = 26 degrees); less for a tight or a draped shoulder

[body.skirt]                     # a part of her own on this sheet
part = "the short black pleated SKIRT"
hidden = "Its waistband goes on upwards underneath the sweater's hem ..."
swing = {root = "waist", amount = 5, length = 9}      # "waist": cloth that hangs all round; "top": hangs from its highest point

[legs]                           # the sheet from the hips to the soles. Standard part: legs
keep = ", without the skirt: instead she wears plain tight black shorts"      # never leave a hidden place to the painter's imagination
```

`behind = "legs"` on a part of the body sheet puts it behind the legs as well: the back of a jacket, a long cape. What the sheet's picture does not show cannot be traced from it: a coat that hangs down behind the legs has to stay in `keep` of the legs.

| Parameter | |
|---|---|
| `ParamArmLA`, `ParamArmRA` | the arm at the shoulder, + spreads it |
| `ParamArmLB`, `ParamArmRB` | the forearm at the elbow |
| `ParamHandL`, `ParamHandR` | the hand at the wrist |
| `ParamSwing...` | driven by physics: arms, skirt, panels, charms |

The names are those of Live2D's standard list.

The whole figure can be added at any time later: write the two sections and go on with `kirie whole NAME`.

**A skirt or kimono to the floor** hides the legs: make the cloth the part on the sheet `legs` (`[legs.legs] part = "the long skirt from the hips to its hem, and the feet below it"`) and say in `keep` that it stays.

**Tails, wings: what stands out behind all of her** (`[back]`). It is wider than any picture kirie makes, so it comes from a drawing of your own that shows the whole of her with it. Put that into the folder of the run.

```toml
[back]
picture = "ref_whole.png"                       # your drawing, a file in runs/NAME
pins = [[[0.504, 0.217], [0.5, 0.3564]],        # two places, far apart: [x, y] in the drawing, then the same place [x, y] on the master
        [[0.504, 0.990], [0.5, 1.6051]]]        # here the soles; they are below the master, so y passes 1: "soles" in whole.json over the master's height

[back.tails]                                    # its parts, written like any part of her own
part = "ALL HER FOX TAILS: ..."
hidden = "The woman is taken away completely. Where she stood, the tails go on behind her ..."
without = "no woman, no head, no hair, ..."
swing = {amount = 8, pin = 0.15, wide = 0.072, fan = [[[0.5, 0.45], [0.32, 0.30], [0.31, 0.15]], [[0.5, 0.45], [0.68, 0.30], [0.69, 0.15]]]}
                                                # fan: one line a tail, root to tip, in fractions of runs/NAME/back/master.png
```

```sh
kirie whole NAME --view back      # places the drawing -> runs/NAME/back/. Buys no picture. `whole --pick` does it too
kirie paint NAME --sheet back     # its cels, painted from the drawing
```

A drawing of a shape no painter returns gets margins of its backdrop colour first. The `restack` lines of this sheet compare a cel with a drawing that has her in front of it, so they can fail with nothing wrong: look before a `kirie fix` buys a picture for them.

## How to find the parts

Go from back to front. A thing is a part when one of these is true:

- it **hangs** and should swing by itself: ponytail, braid, ribbon ends, earrings, tassels;
- it **crosses** another part: a strap over a braid, a staff over hair. In one cel the two would move as one;
- it is **stiff** where its surroundings bend: horns, hats, masks, big clips;
- it goes with **something else** than what it lies on: headphones round the neck under the hair.

A small clip that sits flat on the hair is not a part: name it in `hair_front`. Fewer parts make a better model; every part is one more
picture that has to be right.

**Animal ears instead of human ones:** the standard head has human ears. Say `[parts.head] part = "... bald, with no facial features at all and no ears"` and `hidden = "... There are no human ears ..."`; examples/momo has the wording.

## Three things that go wrong most

- **Long loose hair.** Say which lock is front and which is back, or the painter puts the outer locks on both cels and cuts one copy off at the
  shoulder: `hair_front` is "the fringe, and on each side only the one long lock that falls in front of the shoulder", `without` "+, none of the hair further
  out that passes behind the shoulders". The rest is `hair_long`.
- **Hair under a hat, a headscarf, a hood.** The front hair ends under the band. Ask for "a closed dome" only when nothing is worn on the head: otherwise
  there are two crowns when she looks up.
- **A hat in one cel.** The underside of the brim lies behind the head, the rest before it: two parts, `hat` and `brim`. Measure the `band` on the master; a band that is off by a tenth of the hat's width makes the crown lean in a turn.
The `fang` mouth style keeps the drawn line at closure with extra stroke weight. Positive form lifts the canine side and reveals a single upper tooth as the smile opens; round vowels cover it. Set `ParamMouthOpenY = 0.0` in `[rest]` for a closed smile.

`smirk = 0.25` at top level (only for `mouth = "fang"`; default 0, range 0–0.35) lifts the canine corner of a closed smile by this much of the drawn half-width at full positive form. The other corner lifts a quarter as much. Eases away on opening; at `ParamMouthOpenY` 0.5 or greater, or non-positive form, there is no extra curl. This does not open the mouth or reveal the fang. With `smirk` enabled, the lower lip strip uses mirrored diagonals to avoid folding its margin on a deep nod with the jaw open.

On an arm with explicit joints, `drape = true` lets a wide panel below the cuff hang from the wrist independently of the hand. It follows the delayed arm weight.

A brow that the artist drew over the fringe anywhere lies over it whole; that is found. On `[parts.brow]`, `over = "hair_front"` says it by hand, where brow and bangs are both too pale to tell apart.

`hood = 0.4` on `[parts.lash_up]` (optional, 0–0.5) gives a slanted, half-lidded look under low brows. It draws the lid edges closer together, most towards the nose. Follows the lower of `ParamBrowRY` and `ParamBrowLY` with a small independent contribution per side. Full effect at −1, back to the drawing with both brows at 0 or above. Set both heights in `[rest]` for a habitual look. A smile already raises the lower lid so applies less; a closed eye is unchanged.

On `[parts.iris]`, `travel` is the maximum horizontal excursion as a fraction of each eye opening’s width (default 0.20). Reduce for narrow, strongly angled eyes.

On `parts.hair_long`, `fall = [start, end, extra]` lets the inner locks of a portrait continue behind the hands of a full figure. Heights are fractions of the master: release below `start`, add `extra` at `end`. Set `inside = [outer, inner]` (distances from centre as fractions of width) to taper the extension to zero at the outer curls. Optional `gather` brings the ends inward by that fraction of width.
`carry` is the share of the head tilt still felt at the lower end (default 0.22). With `fall`, the swing is measured along the hanging length from the average height of the roots; keep `pin` below 1. The two sides share a wave but the ends have different leverage on the second weight.

`collar_shadow = [r, g, b]` at top level: on whole figures with a high ink-bordered collar, shade the neck inside it with this multiplicative tint (0–255). `chin_shadow` controls the separate moving shadow, now cool on the cloth.

`floor_length = true` on `[legs.legs]` means a single piece all the way to the ground. Ignore pinholes in lace when placing the hips; use the whole figure’s hand-tip guide.

`overlap = 0.21` on `[body.body]`: for a single long garment, fade into the aligned legs sheet over the bottom 21% of the body sheet (or less if the overlap is shorter). Only for matching outlines and folds.

`behind_shoulders` on `[parts.hair_front]` is an alternative to `tuck` when **only the outside** falls behind the cape. `parting` rows give `[y, left x, right x]` on the master; triangulate down the ink between locks. Outside that moving window, within these heights, draw behind the body. `extend = [start, peak, release, extra]` eases the cut tips farther down under the shoulder, returning to the painted length at release (use zero extra if not needed). `hair_front` must be above the body.

`free_sides = true` on `[parts.hair_front]` uses the longer, gentler release from head rotation of tucked hair without changing layer order. For long side locks on the chest that should still fall downward when she looks around.

`span = 1.25` on `[parts.lash_shut]` makes the total closed lash 1.25 times the width of the white. The inner corner and the thickness stay put. Default 1.10. On the same part, `soft_blink = true` flattens a long upper lash without turning the wing inside out and thins it into the painted shut lash with a shorter overlap. Both `soft_blink` and `hood` keep a quarter master pixel of spacing in the eye mask at pinched corners of a partly open eye to stop its rows rounding past one another.

`temple_inset` on `[parts.hair_long]` keeps the back layers beneath the near temple lock when turning. Maximum inward travel at full yaw, as a fraction of head radius; fades away by the chin. Default zero.
