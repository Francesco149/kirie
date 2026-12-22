# The character file (`runs/NAME/cast.toml`)

The only thing written by hand. `kirie master` puts a starter there. Standard parts need nothing: `hair_back` (the inner side of the hair), `body`, `head`, `hair_front`,
the eyes and brows. `hair_long`, loose hair that hangs down behind the shoulders, is painted as soon as it has a section. You only say what is different about this character.
`"+ ..."` adds to the standard wording, which is in [prompts/parts.toml](../prompts/parts.toml).

```toml
name = "Kiriko"
mouth = "plain"                                   # plain, small, wide, cat, fang
bust = {side = [[0.31, 0.62], [0.69, 0.62]], under = [[0.39, 0.68], [0.61, 0.68]], give = 1.0, hang = 0.8}      # optional: the widest and the lowest point of each breast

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

All places are fractions of the master (0..1, from the top left), except `face_box` and `body_cx`, which are master pixels. `kirie grid NAME` lays a grid over it to read them off.

A fault you can see has its key in [By symptom](#by-symptom). Each key is told once: a part's, `swing`'s and the file's own below, the rest where its fault or its section is.

## A part's keys

For `[parts.NAME]`, and for `[body.NAME]`, `[legs.NAME]`, `[back.NAME]` of the whole figure. The standard parts come with theirs set ([prompts/parts.toml](../prompts/parts.toml)).

| Key | Meaning |
|---|---|
| `part`, `hidden`, `without` | what is on the cel; how it goes on where something covers it; what must be gone. Name colours and things as a stranger would see them |
| `note` | one more sentence for the painter |
| `look` | a second picture sent along (a file in the folder of the run, or of the sheet): say in `note` what to take from it |
| `off = true` | a standard part this character does not have |
| `from = "nobody"` | paint it from the view with the body taken off: for everything that hangs behind shoulders or collar |
| `from = "behind"` | from the view with the front of the hairstyle taken off as well: for back hair under hair that is put up or very full |
| `over`, `under` | a first guess of its place in the stack. `kirie` then tries every place and keeps the one that gives the master back; things that lie *between* locks (horns, ears) are interleaved by themselves |
| `rides` | `hair_front`, `hair_back`, `head` or `ear`: it bends along with that when she turns. For what is soft or small and lies flat: a ribbon, a pin. What hangs from a pin rides what the pin rides. For what is stiff and has a shape of its own, `shape` |
| `shape` | what is worn on the head, as a solid of its own: `lies`, `stands`, `hat`, `brim` ([below](#what-is-worn-on-the-head)). Left out, a stiff thing that does not `ride` gets `lies` or `stands` by how much of it touches the hair |
| `stiff = false` | neither `rides` nor `shape`, and still no solid: it bends with the hair |
| `depth` | a number instead: 0 is beside the axis of the head, 1 the tip of the nose, below 0 behind the ears. Only for what floats: a halo. Anything that touches the head slides over it like a sticker with one depth |
| `on = "body"` | it belongs to the body, not to the head (a braid over the shoulder, headphones round the neck) |
| `swing` | it hangs and moves by itself ([below](#swing-what-hangs)) |
| `solid = true` | one closed surface (a skirt, a panel, the back of a coat): the gate `hole` then watches for gaps |
| `tile = "face"` | paint it from the magnified face: glasses, face paint |
| `size` | the size asked of the painter: `"4k"` (default), `"2k"`, `"1k"`. A part with `tile` is always asked at 2k |
| `new = true` | drawn new, not traced from the master (the shut lash): it is not held against the master |
| `own` | the whole request in your words, in place of the standard one; `{without}` and `{notes}` are filled in |
| `code = "hair_inside"` | kirie can draw it in code from the front hair (the inner back hair): with local models it does, with a cloud painter when the gates like that drawing better |
| `window` | where it is, `[x0, y0, x1, y1]`: for painting with local models, which get small things from an enlarged window (docs/LOCAL.md) |
| `peel` | local models only: `"own"`, it has a step of its own and the other requests do not speak of it; or `"behind"`, `"worn"`, `"things"`, `"extras"`, the group they name it in (else found) |
| `odd = true` | on the brows, a lash, the iris ...: the two sides are meant to differ (one raised brow, a scar, an eye patch, hair over one eye). Gate `even` leaves the pair alone, and the rig keeps each brow as it is drawn instead of laying both half way between the two |

## `swing`: what hangs

`swing = {root = [0.60, 0.16], amount = 7}`. On a sheet of the whole figure only `root`, `amount`, `length`, `pin`, `fan` and `wide` are read.

| Key | Meaning |
|---|---|
| `root` | where it hangs from, `[x, y]`. On a sheet also `"top"` (the default there: from its highest point) or `"waist"` (cloth that hangs all round: it sways) |
| `roots` | a pair, one a side (earrings, the two halves of long hair): each swings from its own |
| `along` | only a loose end of something stiff swings: the fold and the tip of a hat's point, `[[x, y], [x, y]]` |
| `amount` | in degrees. Left out: from the drawn length, 12 for an earring, 7 for a tail; half as much for hair on the back |
| `length` | longer is slower. Left out it follows from the drawing, 5 for an earring, 14 for a tail as long as a forearm, 22 for a mane to the knees: write it only to overrule that, for something stiff say |
| `pin` | how much of it stays still at the root, a share of its length |
| `plumb` | how far it keeps hanging straight down when the head tilts: 1 is a plumb line |
| `rigid = true` | it turns as a whole (an earring) |
| `lies = true` | it lies on her back and is not free: it swings less than half as far, and `amount` is not read. (`hair_long` without a `swing` has this) |
| `fan` | several tails, wings or ribbons on one cel: one line each, `[[x, y], ...]` from root to tip, in fractions of the sheet's own picture. Each curls about its own root |
| `wide` | with `fan`: how softly one passes into the next (0.1 of the length). With `along`: how far off the line still swings (0.16) |

## The file's own keys

| Key | Meaning |
|---|---|
| `name` | what the model is called |
| `mouth` | `plain`, `small`, `wide`, `cat`, `fang`. `fang` keeps the drawn line at closure with extra stroke weight. Positive form lifts the canine side and reveals a single upper tooth as the smile opens; round vowels cover it. `ParamMouthOpenY = 0.0` in `[rest]` gives a closed smile |
| `bust` | optional: `{side = [[x, y], [x, y]], under = [[x, y], [x, y]], give = 1.0, hang = 0.8}`. `side`: the widest point of each breast, on its drawn outline at the side. `under`: its lowest point, where the underside is drawn: an outline, the edge of the shadow below it, the place where the cloth falls in. **Not the neckline and not the edge of the top.** `kirie grid NAME` shows the places, `kirie check` draws the marks into `runs/NAME/chest.jpg`: look at it. `give`: how freely they move. `hang`: how far the clothes below go along, in half heights: 0.4 over a belt or a sash, 0.6 for something tight, 1 for a loose sweater or a cape |
| `order` | array of part names from back to front, at the top or in `[body]`, `[legs]`, `[back]`: fixes an ambiguous overlap (a braid that must always stay behind the face). Left out, it is solved from the pictures |
| `texture_scale`, `atlas` | the size of the textures against the cels (.75), and of one texture page (4096) |
| `face_box` | `[x0, y0, x1, y1]`: the square the small face parts are painted from. Left out, found from the bald head |
| `body_cx` | x of the body's middle line. Left out, the middle of the head |
| `[views.nobody]`, `[views.behind]` | the pictures `from` paints from: `extra` adds a sentence to the request, `text` replaces it, `of` says what it is made from (`"master"` or a view) |
| `[peel]` | `who = "the girl"`, `her = "her"`, and steps of its own. Read only when local models paint: docs/LOCAL.md; a step's keys are told at the head of [prompts/peel.toml](../prompts/peel.toml) |

`[parts.*]` are the parts above; `[rest]`, `[whole]`, `[body]`, `[legs]`, `[back]` have their sections below.

## By symptom

### Eyes, brows, mouth

| What you see, or want | Key | What it does |
|---|---|---|
| a half-lidded, slanted look under low brows | `hood = 0.4` on `[parts.lash_up]` | 0 to 0.5, default 0. Draws the lid edges closer together, most towards the nose. Follows the lower of `ParamBrowRY` and `ParamBrowLY` with a small independent contribution per side. Full effect at −1, back to the drawing with both brows at 0 or above. Set both heights in `[rest]` for a habitual look. A smile already raises the lower lid so applies less; a closed eye is unchanged |
| the shut lash is too short, or too long, for the eye | `span = 1.25` on `[parts.lash_shut]` | the total closed lash is that many times the width of the white. The inner corner and the thickness stay put. Default 1.10 |
| the wing of a long upper lash turns inside out in a blink | `soft_blink = true` on `[parts.lash_shut]` | flattens the long upper lash and thins it into the painted shut lash with a shorter overlap. This and `hood` keep a quarter master pixel of spacing in the eye mask at pinched corners of a partly open eye, so its rows do not round past one another |
| the iris goes too far in a narrow, strongly angled eye | `travel` on `[parts.iris]` | the most it goes sideways, as a fraction of each eye opening's width (default 0.20). Reduce it |
| a brow is lost under a pale fringe, though drawn over it | `over = "hair_front"` on `[parts.brow]` | a brow the artist drew over the fringe anywhere lies over it whole, and that is found. This says it by hand, where brow and bangs are too pale to tell apart |
| a closed smile should curl up on the fang's side | `smirk = 0.25` at the top, only with `mouth = "fang"` | 0 to 0.35, default 0: lifts the canine corner by this much of the drawn half-width at full positive form; the other corner a quarter as much. Eases away on opening: none at `ParamMouthOpenY` 0.5 or more, or at a form that is not positive. It does not open the mouth or show the fang. The lower lip strip then has mirrored diagonals, so that its margin does not fold on a deep nod with the jaw open |

### Hair

| What you see, or want | Key | What it does |
|---|---|---|
| long hair stops where the portrait did, at the hands of a whole figure | `fall = [start, end, extra]` on `[parts.hair_long]` | the inner locks go on behind the hands. Heights are fractions of the master: release below `start`, add `extra` at `end`. The swing is then measured along the hanging length from the average height of the roots; keep `pin` below 1. The two sides share a wave, but their ends have different leverage on the second weight |
| with `fall`, the outer curls are stretched too | `inside = [outer, inner]` on `[parts.hair_long]` | distances from the centre as fractions of width: the extension tapers to zero at the outer curls |
| with `fall`, the long ends stand too far apart | `gather` on `[parts.hair_long]` | brings the ends inward by that fraction of width |
| the lower end of long hair goes too much, or too little, with a head tilt | `carry` on `[parts.hair_long]` | the share of the tilt still felt there (default 0.22) |
| the back layers come over the near temple lock in a turn | `temple_inset` on `[parts.hair_long]` | keeps them beneath it: the most they travel inward at full yaw, as a fraction of head radius; fades away by the chin. Default 0 |
| the hair's inside has another colour (red under white) and it shows beside the hair in a turn | `outer = 0.7` on `[parts.hair_back]` | beyond this share of its half width the inside takes the front hair's shade: that is what shows there |
| two tails, and the inside of the hair should hang between them | `between = "tails"` on `[parts.hair_back]` | it hangs as one closed curtain between these two tails, in their dark shade |
| the ear should show where the hair parts | `tuck = 0.235` on `[parts.hair_front]`, which lies after `head` | the locks below this y go behind the cheek (from the next mesh row) |
| only the outer front locks fall behind a cape or the shoulders | `behind_shoulders = {parting = [...], extend = [...]}` on `[parts.hair_front]`, which lies above `body`; instead of `tuck` | `parting` rows give `[y, left x, right x]` on the master: triangulate down the ink between the locks. Outside that moving window, within these heights, the hair is drawn behind the body. `extend = [start, peak, release, extra]` eases the cut tips farther down under the shoulder, back to the painted length at `release` (extra 0 if not needed) |
| long side locks on the chest follow the head instead of hanging | `free_sides = true` on `[parts.hair_front]` | the longer, gentler release from head rotation that tucked hair has, without changing the order of the layers |

### Turns and what hangs from the head

| What you see, or want | Key | What it does |
|---|---|---|
| the far ear pendant should pass behind the jaw | `behind_cheek = true`, on a pair with `rides = "ear"` and `swing.roots` | lets it |
| a lock over the shoulder is torn from the head in a turn | `drape = 0.53` on a part with `on = "body"`, one `swing.root` and `rides` | the root follows the head at the depth of what it rides, easing into the body by this y. Set the root behind the ear, not down at the tie |

### Body, arms, cloth, shadows

| What you see, or want | Key | What it does |
|---|---|---|
| an arm spreads too far for a tight or draped shoulder | `reach = 0.4` on `[body.arm_r]`, `[body.arm_l]` | how far `ParamArmRA`, `ParamArmLA` spread it (1 = 26 degrees) |
| elbow or wrist bend in the wrong place (a long sleeve) | `joints = {shoulder = [x, y], elbow = [x, y], wrist = [x, y]}` on an arm | where they are, when measuring goes wrong. Left out, they are measured on the cel |
| a wide panel below the cuff moves with the hand | `drape = true` on an arm with `joints` | it hangs from the wrist independently of the hand and follows the delayed arm weight. A wide sleeve whose cloth hangs on **below** the hand needs nothing: it is found by its shape and hangs wherever the arm goes (`drape = false` stops that) |
| a long sleeve, a cape or the back of a jacket should lie behind the legs | `behind = "legs"` on a part of the body sheet | it lies behind the legs as well. What the sheet's picture does not show cannot be traced from it: a coat that hangs down behind the legs has to stay in `keep` of the legs |
| a skirt grows on above the hem of the sweater | `ends = "body"` on a part of a sheet | it comes out from under that part. Its side then runs in one line from the end of the hem to its own corner, and nothing grows on above it |
| the legs show beside a skirt | `tucked = true` on `[legs.legs]` | above the corners of the skirt they show only between its edges (a slit), never beside it |
| lace at the floor puts the hips in the wrong place | `floor_length = true` on `[legs.legs]` | one piece all the way to the ground: pinholes in lace are ignored, the hips go by the hand tips of the whole figure |
| a line or a step of colour where the two sheets of one long garment meet | `overlap = 0.21` on `[body.body]` | it fades into the aligned legs sheet over the bottom 21% of the body sheet (or less if they overlap less). Only where outlines and folds match |
| the fringe's shadow on the skin is too strong, or unwanted | `hair_shadow` at the top | 0 to 1, default .5 |
| the head's shadow on the neck is wrong | `chin_shadow` at the top | 0 to 1: the moving shadow (cool on cloth, with `collar_shadow`). Default 1, or 0 where the painter shaded the neck of an upper body |
| the neck inside a high, ink-bordered collar looks flat (whole figure) | `collar_shadow = [r, g, b]` at the top | shades it with this multiplying tint (0–255) |

## The face she rests with

A character may look calmer in the flat drawing than she is. `[rest]` says how she looks when nobody asks anything of her: a smirk, one low brow. One line for each parameter that is not where the drawing has it.

```toml
[rest]
ParamMouthForm = 0.85
ParamBrowRY = -0.71
ParamBrowLY = -0.50
```

These become the defaults of the exported model, so sheets, gates and the browser show them. Expressions still end where they would without it. Only the gate `rest` looks at the drawing's own face. another program's exporter may read the same section.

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
# canvas = [3060, 5440]          # the size of the tall picture asked of the painter (9:16)
# only for `kirie draw NAME --whole` (docs/DRAW.md); all are worked out if left out:
# legs = 0.46                    # how high the crotch is, as a share of her height; girth = 1.2: how full hips and legs are (1 = slim to normal); hand = 0.47: a hand as a share of the head's height
# colours = ["#2A5C8A"]          # colours below the picture's edge that the picture itself does not have
build = "a 26 year old adult woman, short, soft and chubby: full round hips, thick soft thighs"
wear = "Below the sweater: a short black pleated skirt. Black thigh-high stockings ... The sleeves end in wide cuffs at the wrists."

[body]                           # the sheet from the mouth to the fingertips. Standard parts: body (the torso), arm_r, arm_l
order = ["skirt", "arm_r", "arm_l", "body"]      # back to front, if you know it; else it is solved from the pictures
keep = ", the choker, the sweater with its wide collar band, and the skirt"      # what stays when head and hair are taken off

[body.arm_r]                     # HER right arm: on the left side of the picture
hidden = "The sleeve goes on underneath the collar band and ends there in a round cap ..."
reach = 0.4                      # less for a tight or a draped shoulder

[body.skirt]                     # a part of her own on this sheet
part = "the short black pleated SKIRT"
hidden = "Its waistband goes on upwards underneath the sweater's hem ..."
swing = {root = "waist", amount = 5, length = 9}

[legs]                           # the sheet from the hips to the soles. Standard part: legs
keep = ", without the skirt: instead she wears plain tight black shorts"      # never leave a hidden place to the painter's imagination
```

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
```

```sh
kirie whole NAME --view back      # places the drawing -> runs/NAME/back/. Buys no picture. `whole --pick` does it too
kirie paint NAME --sheet back     # its cels, painted from the drawing
```

A drawing of a shape no painter returns gets margins of its backdrop colour first. The `restack` lines of this sheet compare a cel with a drawing that has her in front of it, so they can fail with nothing wrong: look before a `kirie fix` buys a picture for them.

## Arms in other poses, hands, things to hold

A whole figure can have more arms than the ones that hang. A **pose** is an arm drawn anew (upper arm and forearm, two cels), a **hand** a cel of its own that comes out of its cuff, a **thing** lies between palm and fingers. All are switched by parameters.

```toml
[arms.hold]                      # a pose. The arm as it hangs is always there and needs no entry
side = "r"                       # HER right, the picture's left; "l"; or "both": two hands on one thing (below)
elbow = [0.085, 0.876]           # where they come to lie on the master, for whoever draws it
wrist = [0.272, 0.690]
part = "her right arm raised in front of her chest, the forearm up"
hand = "grip"                    # the hand it comes with
hands = ["peace"]                # those it can change to. Left out: all of [hands]
over = "hair"                    # what forearm and hand lie on: "body", "hair" (the locks on her chest, and with them the face), "head" (everything)
depth = [0.0, 0.3, 0.8]          # how far shoulder, elbow, wrist stand out before her, in half face widths: in a turn what stands out travels further
reach = [0.25, 0.7, 1.0, 0.4]    # how far the hand can be led: outwards, inwards, up, down, in half face widths. Two numbers: sideways, up and down
way = "out"                      # only if it comes up on the wrong side: the forearm swings up "in" before her or "out" beside her. Left out: the shorter way

[hands.grip]
side = "r"                       # which hand is drawn; on the other arm it is mirrored
part = "her right hand closed round a cup, seen from the side of the fingers"
holds = "cup"

[things.cup]
part = "a tall clear cup with a thick straw"
upright = 1.0                    # 1: it stays upright and the wrist gives way (a drink). 0: it goes with the hand (a wand, a phone)
comes = "pop"                    # how it gets into her hand: "pop", opaque and nearly whole at once, a little too large, and settled; "grow", out of the closing hand; "behind", from behind her hip (both below); or "fade". Left out: "pop" for arms without a round joint, "fade" for the others
swing = {part = "a small star charm on a ribbon", root = [0.46, 0.33], amount = 16, length = 6}      # what hangs from it. root: from the place it is held at, to the right and up, in shares of its width and height
size = [0.66, 1.15]              # these four are only for `kirie draw --arms`: width and height in half face widths,
grip = 0.46                      # how far below its top it is held, as a share of its height,
narrow = 0.88                    # how wide it is at its foot, as a share of its top,
colours = ["#E3B98F"]            # colours it has and she has not
```

**A thing she takes from behind her.** `comes = "behind"`, for a pose of one arm that goes through a drawing between with a twin and has hands in steps. The hanging arm swings a little out and its hand goes behind her hip; there, unseen, the hand that holds the thing takes its place. The elbow goes out, the forearm points at us and is seen shorter, and hand and thing come out beside her waist, the thing whole and lying on its side; it goes up before her belly, leaning by 34 degrees, and stands when it is up. Down is the same backwards, so she puts it away behind her. The expression takes 1.0 s; 1.3 s up look best.
The arm changes from behind her to before her in one frame (its draw order). What still lies behind her waist then is let go by a clipping shape whose edge begins at her outline and runs across her in about three frames; `kirie/arms_fetch.py` finds the outline in the finished cels of body, skirt and legs. The table `WAY` there is the way: when, where upper arm and forearm point, how long the forearm is seen, how the thing leans. It is made for a figure seen from the front whose hip is wide enough to hide a hand and what it holds: look at it on yours.
Straight to another pose there is no time to go behind her: there the thing shrinks into the hand as with "grow", and the hands of `through` are seen, so keep them.
**A thing that grows out of her hand.** `comes = "grow"`, for poses that go through a drawing between (`via`), best with hands in steps. While the pose's own hand closes, the thing grows from so small that the fingers hide it, about the place where it is held, so that it is between palm and fingers at any size; it shoots up a little long, gets nine per cent too large, is pressed flat and settles, in a third of the movement; on the way down the same backwards. It never fades. The shadow the fingers throw on it, a flat colour in `fingers.png` that `palm.png` has not, grows with it. The expression of such a pose takes 1.0 s.
A thing for both hands grows out of the lower one, its foot at rest, and pushes the hands apart as it comes: before that they are nearer to each other. `rises = 3228` in `[things.NAME]`: what lies above this line of the master (cream, a flame, froth) stays low at first and comes up a little later.

**Two hands on one thing.** `side = "both"`: elbow and wrist are those of her right arm, the left one is its mirror image; the hand has to hold a thing with `upright = 1`, and cannot change in this pose. The thing goes with her chest, both hands are one piece with it, both arms reach for their hand. One switch, `ParamPose_NAME`; `ParamArmRX` and
`ParamArmRY` lead it. Such a pose goes before every pose of one arm.

**Another hand on the arm that hangs.** `hands = ["open"]` in `[body.arm_r]`: the same `ParamHandR_open` then works with the arm down. It needs `hang_r` and `own_r` (below); `kirie draw --arms` makes them from a drawn arm.

The rig reads nothing but these files, whoever made them. Each picture is an RGBA cel, cropped as you like, with a json of the same name beside it. `at` is where its corner lies and `px` how large one of its pixels is; all places are master pixels. Hands and things may lie anywhere, they are laid on by their joints.

| File in `runs/NAME/arms/` | Its json, besides `at` and `px` | |
|---|---|---|
| `POSE/upper.png` | `S`, `E` | shoulder and elbow. It ends in a half circle about the elbow, as wide as the arm there, **with** its ink line |
| `POSE/fore.png` | `E`, `W` | elbow and wrist, with the cuff. It ends in the same circle **without** a line, soft towards its edge: so the joint is round at every angle. It may be drawn shorter than the hanging arm, never longer |
| `hands/HAND/palm.png` | `W`, `dir`, `width`, `side`; `grip`, `axis` if it holds something | wrist; direction of the forearm it is drawn for, `[x, y]`; width of the palm; the place and direction of what it holds. The wrist goes on under the cuff by a quarter of its width, no further |
| `hands/HAND/fingers.png` | | only what lies over the thing |
| `things/THING.png` | `grip`, `axis` | complete, also where the hand covers it; the direction is that of its upper end |
| `things/THING_swing.png` | `root` | what hangs from it, only with `swing` |
| `POSE/cuff.png` | `E`, `W` | what is seen of the inside of the cuff, behind the hand; the near rim is part of `fore`. May be left out |
| `POSE/upper_l.png`, `fore_l.png`, `cuff_l.png` | as above | only for `side = "both"`, if the left arm is not the mirror image of the right. Its hand is `hand_l = "NAME"` in `[arms.POSE]`, a hand with `side = "l"` |
| `mid/upper.png`, `fore.png`, `cuff.png`, `hands/mid/palm.png` | as above | the drawing between hanging and posed ("Through the middle", below) |
| `design/POSE.png` | `at`, `px` | not read by the rig: the picture that `kirie draw NAME --arms` traces ([DRAW.md](DRAW.md) "From a design picture"). Traced `upper` and `fore` have `"free": true`: they end as the design shows them, without the half circle, and at rest lie over each other as in the design |
| `hang_r/upper.png`, `fore.png`, `hands/own_r/palm.png` | as above | her hanging arm without its hand, and that hand; only with `hands` in `[body.arm_r]` |

**Arms without a round joint** (`"free": true` in the json of `upper.png` and `fore.png`; all poses of a character are of one kind). They are cut from one drawing of the whole arm, or drawn after one, and nobody has to draw a joint:

- `upper.png` and `fore.png` are what that drawing shows. The forearm has the whole ink of the elbow that can be seen. Where it hides the upper arm, that goes on underneath as cloth would, well past the joint, with an ink line where it ends.
- `POSE/cuff.png` (left out: none) is what one sees of the cuff's inside: its far rim and the dark opening. It lies behind the hand and goes with the forearm. The near rim is part of `fore`; the wrist goes on under it.
- `side = "both"`: `upper_l`, `fore_l`, `cuff_l` and a hand of its own, `hand_l = "NAME"` in `[arms.POSE]` (its `side` is "l", it holds the same thing).
- `palm.json` may say `wrist` (width of the wrist) and `view` ("palm", "back" or "grip"): the gate `size` measures by them. `[arm_size]` in the character file has other proportions than the soft hand and wide cuff it expects: `length`, `palm`, `wrist`, `cuff`, each `[from, to]` (docs/GATES.md).
- One thing in two poses: a second picture of it says `same = "tea"` in its `[things.NAME]`. Straight from the one pose to the other it is then never gone, stands upright and stays at one place while the hands change. `straw = [foot, tip]` in the json of both: the one that leans stands up like the other until the hands have changed, and leans over then.
- **The same cup, one picture:** `is = "tea"` instead of `same`. Then both hands hold tea's picture, and nothing in it can jump when they change. Of the thing's own files only the json is read, and only for how the straw leans (or say it: `lean = 23`, degrees against the picture); where the cup lies in the hand is `grip`, `axis` of that hand's `palm.json`, as ever. The hand has to be drawn round a cup of that size.
- **A straw that leans:** `things/tea_straw.png` (`foot`: the hole it stands in, `tip`: the middle of its open end), whole, down to where it goes into the drink; `things/tea.png` is the cup without it, and `things/tea_front.png` what of the lid lies before it, a little transparent. It turns about the hole, its lower part goes the other way and is cut at the drink. Between two hands with one cup it goes half of its way in each. Without these files the straw is a part of the cup's picture.
- `design/POSE.png`, `POSE.json` (`at`, `px`): the picture they come from. The gate `rest` compares.
- The hanging arm needs no pieces: it bends as one picture. `joints` in `[body.arm_r]` (`shoulder`, `elbow`, `wrist`, shares of the master) says where, if measuring gets it wrong in a wide sleeve; `wide = [0.17, 0]` there is the sleeve's width at the elbow: the wider, the softer it bends. Another hand on it (`hands` in `[body.arm_r]`) needs `hang_r/upper.png`, `fore.png`, `cuff.png` and `hands/own_r/palm.png`.
- **Through the middle.** A picture of a sleeve bears to be bent by some 65 degrees; beyond that its braid tangles and its cuff tears off the hand, and from hanging to a hand at the cheek it is 180. So draw one arm more: **`[arms.mid]`, the forearm level below her bust, the hand relaxed, seen from its back** (`side = "r"`, a hand of its own that holds nothing). As soon as it is there every pose comes and goes through it (`via = "mid"` is the default; another name, or `""` for straight). It is no pose of its own and has no parameter; her left arm uses its mirror image.
  **Its elbow has to be as high as in the poses it leads to**, not at her waist where a real one would hang: an arm raised in front of us is seen foreshortened, and the eye follows the elbow. Suzu's first one had it 1.6 times as far from the shoulder as the hanging arm and the raised ones: her sleeve grew on the way up and snapped back. Now shoulder to elbow is 700 pixels hanging, 670 in the middle, 700 with the tea. `joints` of the hanging arm belong to the same measure. The gate `length` looks at it.
  On the switch: up to .34 the hanging arm, then the drawing between; at .64 the pose's own hand takes the place of the relaxed one (a thing for both hands: .27, .5, and there the pose's own arms come with it). Straight from pose to pose, one parameter falling as the other rises, she comes through the middle too: no hand turns from its back to its palm in one frame. Two poses that hold one thing (`same`, `is`) are the exception, and so are two with empty hands of which one has a `turn`.
- **One sleeve.** With `mid` a pose of one arm shows the sleeve of `mid`, cuff and all, up to the end, and from pose to pose: no braid follows another. The pose's own `upper` and `fore` are not seen; they say where shoulder, elbow and wrist are and which outline the sleeve takes on there (over the second half of the way, the elbow smoothed). They need no braid, then, only a good shape.
- **The one sleeve in both arms.** A pose of both arms keeps it too, once `mid` has its braid as a layer for either arm (`arms/mid/braid.png` and `braid_l.png`) and the pose says how its own lies (`arms/POSE/braid.json`, `braid_l.json`; DRAW.md "Her left arm"). Both wrists then follow the hands round the thing to the end (`kirie/arms_both.py`), also where these are led. A forearm that points at us is seen short: its loops are pushed together to .78, the upper arm keeps its braid, which ends in a point above the elbow. Without these files the pose's own arms come at .5, in one frame. `sleeve = "own"` asks for that.
  `sleeve = "own"` in `[arms.POSE]`: this pose keeps the sleeve it was drawn with, and one sees it come. Poses for both arms do so where there is no braid layer for both sides (below).
- **The braid that turns away.** A sleeve bent round a tight elbow carries its braid along like a hose; a real one turns there. So the braid of `mid` can be a layer of its own: `arms/mid/upper_plain.png`, `fore_plain.png` (the sleeve without it), `braid.png` (its lines alone; `braid.json`: `way`, its middle line from the shoulder to the cuff, `half`, how wide it is beside that) and `arms/POSE/braid.json` (`line`: two places of the middle of that pose's own braid on the forearm, from the cuff towards the elbow). `python -m kirie.arms_braid RUN` writes all of them from the easel's strokes: `braid` in `draw/arms/mid.twins.toml` says which are the braid's, `[along]` which of a pose's forearm are (`peace = "a\\d+"`), `beside = {tea = 70}` puts its lower end aside where the sleeve has a fold of its own.
  `[folds]` there says what else changes on the way: `leave = ["sh6", "sh6i"]`, folds of `mid` that would only be crushed to bits of line beside the crease (they fade out until .82 of the switch; `arms/mid/{upper,fore}_leaves.png`), and `wave = {under = ["fore:s4", "fore:s5"], over = ["fore:s1"]}`, soft folds of a pose's own on its upper arm (PART:SHAPE of its strokes), beneath the forearm or over it, that come over the last third (`arms/POSE/{upper,fore}_shade.png`, multiplied, so ink stays ink). Between two poses neither's are seen.
  Up to `mid` nothing differs. From there to the pose the forearm's part straightens onto that line, its loops as large as they were, and goes on past the elbow out of sight; the upper arm's goes round as on a cylinder, outwards and narrower, over the outer edge. Both are clipped by the sleeve (clipping masks), so the rig draws no edge of its own. Without these files the braid stays part of the sleeve. Only for the side the drawing was made for.
- **One hand in two poses.** `hand = "tea"` in `[arms.sip]` as well: then only place, turn and straw change between them. `move = [0.102, -0.025]` puts the wrist that much to the right and up of where the pose's own drawing had it, in half face widths, for another hand has the cup elsewhere; `lean = 23` is how far the straw leans in this pose. Both only for a pose with that one sleeve (`move`), a cup with a straw of its own (`lean`).
- **The cuff goes round the hand.** What of `fore` lies past the ends of the near rim, the two corners where it goes round to the far one, is put on the cuff's inside when the files are read, for every cuff, the hanging one's too. So draw it as it looks; a hand that turns covers it.
- **Hands in steps.** `through = ["relax", "peace_1", "peace_2"]` in `[arms.POSE]` names the hands between the hanging one and the pose's own, in order; `turn = "HAND"` is the short form for one. Each is a hand of `[hands]` that holds nothing, with a design of its own. Where the arm is not yet at its pose in that design, `elbow` and `wrist` in `[hands.HAND]` say where they are (shares of the master); without them they are the pose's. A pose of both arms has a second list for her left hand, `through_l`; there the hands follow each other from .27 to .5 of the switch, where the pose's own arms come, and both lists need `comes = "grow"` for the hands to begin near each other. Where both lists are equally long her right hand changes a little later than the left one, so that never both change in one frame. A hand on the way is not offered as another hand for a pose. `scale` and `wide` (how wide the wrist leaves the cuff, pixels of the master) bring them all to one size. On the way up the hands follow each other from just past the middle (.51; there every way shows the same relaxed hand) to .91 of the switch, or .70 for one that holds something, as far apart in time; straight from pose to pose they go back through the one's and on through the other's, all that there are.
  **Marks** make one hand of them: `arms/hands/HAND/marks.json`, `{"index": [x, y], ..}` in pixels of the master: tips (`thumb index middle ring little`), where the lines between fingers end (`ti im mr rl`), their middles, the outer edges of thumb, index and little finger (`to io lo`), the palm's and the wrist's sides (`hl hr wl wr`; these four count twice). Any names will do: what counts is that two hands that follow each other have the same names for the same places, at least five. A finger that is hidden has no mark; a palm's fingers have other names than a back's, for a hand that turns over has nothing in common but its outline (`top el er`). By these marks each hand is turned and sized onto the one before, and what is left both give half of, so that only the fingers move. The first hand (that of `mid`) does not give. All hands of a chain have to have marks; without them the rig does as before, with `turn` alone.
- **The hanging arm's twin.** `arms/mid/twins.json` (`kirie/easel_twins.py`, DRAW.md) says which place of the hanging sleeve is which of `mid`. With it the hanging arm's cloth is carried to where `mid` has it while the arm comes up; from .22 to .34 of the switch `mid` fades in over it, braid on braid (the hanging one stays whole beneath), so only shadows and folds change. Without it one outline is drawn towards the other and the braid changes in one frame. Only for the side the drawing was made for; her left arm goes the old way.
- **A hand that turns over.** The drawing between and a peace sign show the back of the hand, a wave its palm. `turn = "HAND"` in `[arms.wave]` names a hand of `[hands]` that lies between: half way through turning, seen almost from its edge, drawn for this pose's sleeve (`hands/HAND/palm.png`, `view = "edge"`). It is seen for the first two or three frames of the pose's own arm and on its way out again, while the wrist turns on. Straight from another empty hand the arm then stays up: it sinks a third of the way towards the drawing between and comes up again.
- **Where the drawing changes the two hands meet:** the hanging one turns in its wrist by up to 45 degrees and grows or shrinks towards the size of the drawn one, which comes to meet it by up to 30. The same on the way from pose to pose. Nothing has to be said for it; `wrist`, `dir` and a hand drawn in the right size do it.
- **A thing for both hands** is fetched from below: the hands meet low before her belly, and from there on both hands' drawings and the thing are there and come up together. The upper arms keep their length on that way, the elbows go out for it. `ParamArmRY` = 1 lifts it by the third number of `reach` and brings it a tenth nearer to us: make that number no larger than she needs: far up the elbows have nowhere to go (Suzu holds it close under her chin with 1.3).
- From a pose of one arm straight to one of both needs no stop between: the arm goes low to where the hands meet.
- The wrist inside the cuff is cut round about its joint when the files are read: draw it on into the cuff as wide as you like.
- What pops is there at nine tenths of its size in the moment the pose's own drawing takes over, low, where the arm is fast; it gets 6 % too large and settles in four or five frames. Never a small one between her fingers. It goes at the same place. The expressions of such a figure take .6 s.

`python -m kirie.arms_cut RUN SPEC.py` cuts all of these files out of design pictures by rough polygons; `examples/suzu/arms_cut.py` and `arms_traced.toml` are Suzu's.

`kirie/arms.py` checks them and says what is missing. Its `cut()` makes the two pieces with their joint from an arm drawn in one. `examples/suzu/arms.toml` and `arms.py` are a character with stand-ins made that way, to try all this before anything is drawn; `examples/suzu/arms_drawn.toml` is one for `kirie draw NAME --arms` ([DRAW.md](DRAW.md)), where a language model draws all of these files.

| Parameter | |
|---|---|
| `ParamPoseR_NAME`, `ParamPoseL_NAME` | 0 to 1: the arm goes to its pose. Up to the middle it is the hanging arm that moves, from there the drawn one. Of two on one side the later one in the file wins; going from one to the other needs no stop between |
| `ParamHandR_NAME`, `ParamHandL_NAME` | 0 to 1: this hand instead of the pose's own, changed in a flick of the wrist. If one of the two holds something, the arm dips on the way and the thing goes and comes as its `comes` says: give it half a second |
| `ParamPose_NAME` | 0 to 1: a pose for both arms |
| `ParamArmRX`, `ParamArmRY` (`L`) | -1 to 1: leads the hand, to the picture's right and up. Shoulder and elbow follow |
| `ParamArmRA`, `RB`, `ParamHandR` (`L`) | shoulder, elbow, wrist by hand, as on the hanging arm |

The two meshes of the first hand of a side are always called `HandR_palm` and `HandR_fingers`: in VTube Studio an item of your own can be put between them.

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