# Parts drawn by a language model

The image model paints a part; a language model can **draw** it: it writes the shapes down, point by point, and code renders them. No image model, no picture credits, every line stays editable, and the
same words give the same drawing. It suits drawings with flat colours and ink lines. What is painted softly (gradients everywhere, brushwork) stays with the image model.

```sh
kirie draw NAME                                                                           # every part of the upper body, front to back, then cels and SVGs
kirie draw NAME --fix                                                                     # after `kirie check`: what its gates found goes back to the drawer, with the place
kirie draw NAME --ask tails "frame 600,560,300: the thin lock ends in a box; it should grow out of the tail"   # one change, in words: a minute, twenty cents
kirie draw NAME --only bows,bell --by claude:opus:low --by2 claude:opus:medium            # these parts, by these hands
kirie draw NAME --whole                                                                   # the whole figure down to the soles: see below
kirie draw NAME --arms                                                                    # arms in other poses, hands, things to hold: see below
python -m kirie.easel_run NAME hair_front --by claude:opus:medium --seed draw             # one part, on top of what is in runs/NAME/draw
python -m kirie.easel NAME --check                                                        # the easel's gates, by hand
python -m kirie.easel_sheet NAME hair_front out.jpg DIR...                                # several drawings of a part side by side, with their cost
```

`--by` is `claude:MODEL:EFFORT` (the claude command or the editor's extension) or `codex:MODEL:EFFORT`: your subscription's, no key. Without it, see [Who draws](#who-draws-and-what-it-costs). Then `kirie rig`, `kirie check` and `kirie sheet` go on as ever: a drawn cel is a cel.

## With no image model at all

The whole path to a moving figure asks nothing of an image model:

```sh
kirie doctor                     # "drawer": which language model is there, and signed in
kirie new NAME picture.png       # no painter: your picture is the only candidate, and it says what it has to be -> LOOK
kirie master NAME 0              # narrower than 3300 px: enlarged as it is, not drawn again
$EDITOR runs/NAME/cast.toml      # docs/CAST.md
kirie draw NAME                  # about 45 to 95 minutes, the hair decides
kirie draw NAME --whole          # only for a whole figure, about 40 minutes more: "The whole figure" below
kirie rig NAME && kirie check NAME
kirie draw NAME --fix            # what the gates found goes back to the drawer; then rig and check again
kirie sheet NAME                 # -> LOOK
kirie view NAME
```

**What it still needs from you: a clean frontal drawing of the character**, with flat colours and ink lines. Head upright and seen from the front, both eyes open, mouth closed, arms hanging, nothing held or in front of the face, hair
to waist and cut off by the bottom edge, one flat backdrop or a transparent one, the long side 2000 px or more. A smaller picture works, with softer lines: one of 1536 px, enlarged, still passed most of the gates of a drawing made at 3500 px, and the small things (a bell, an iris) lost a few points.
Turning a picture in another pose into this one is still an image model's job. Three ways:

- **One picture from an image model**: a key in `private/.env` ([ADAPT.md](ADAPT.md)); `kirie new` then redraws her, and `kirie draw` does the rest.
- **A chat window, by hand**: `kirie new NAME picture.png --painter manual --takes 1` writes the request to the screen and waits for you to save the answer.
- **The artist** draws it. A layered file is not needed.

What this path does not give: the figure below the waist (`kirie whole` buys its pictures), and soft painting.

## Why it works

- **A pixel is a unit.** The model sees a square window of the master as exactly 1000 x 1000 pixels and writes places in the same numbers. It does no arithmetic and reads no grid. Its places are then 3 to 6 units off, not 50.
- **It says what a line is and roughly where; code puts it there exactly** (`draw.Snap`). Each line and outline is moved, at most 9 units, onto the master's own line, and takes its width from it. One rough pass of 330 tokens found 79 % of the
  lines as written and 94 % after the move. Where another part covers it, nothing is moved: there the model's own hand counts.
- **One call draws, renders and judges.** The answer is words first (what is wrong, with places in the same units), then one picture: its own drawing in colour, what is not drawn yet pale, missing lines magenta.
- **Many shapes in one call.** A whole window at a time; two mends; done.
- **From the front to the back.** What covers a part is there when its turn comes, so the easel knows exactly what of it must show and what is hidden.
- **Only the easel.** No shell, no files, no other tool: the drawing cannot be traced by a script, and every model has the same hands.

## The language

`prompts/easel.txt` is the whole of it, a page. A part is a list of shapes: `fill` (closed), `shade` (closed, seen only on a fill), `ink` (an open line with its widths), `edge` (the ink round a fill). Colours are read off the master under the shape.
Kept in `runs/NAME/draw/PART.txt` in master pixels, and as `PART.svg` for any vector program.

## The gates

`done` judges a part in windows, so nothing small is lost in a large one. Only what must show is compared.

| | Limit | Catches |
|---|---|---|
| lines found | 90 % | a missing strand, fold, crease; an outline in the wrong place |
| false lines | 8 % | lines the master does not have; an outline beside its place |
| colour | 98.5 % | between the lines: a wrong tone, a shadow or a light that is not there |
| largest wrong patch | 350 square units | one missing shadow in a part that is right otherwise |
| faulty edge | 60 units | an outline with no ink (also where it is hidden: it comes out when she moves), a line that hangs in the air, an edge that stops where something covers it |
| the skull (head) | 1.18 of eyes to chin | a head drawn too flat under hair and hat, where nobody sees it until she turns |

The parts of an eye and the brows are small and solid. They are judged up close, her left one and her right one each in a window of its own: the places where two colours meet lie on the drawing's own for at least 88 %, at most
5.5 % are not in the drawing, the paint is right on 93 %. An iris counts only inside its white: both are judged when the white is there.

When every part is done, the finished figure is judged once more (`Board.whole`): places of her that nobody drew, paint where the drawing is empty, and the larger patches a part passed with. Each goes back to the part it most
likely belongs to, with its place in words. On the first character this found two loops of hair behind the bows that no part had been asked for.

At export every part is inked once more along the master's own ink (`Snap.follow`): the middle and the width of each line are read off its two edges, so lines swell and taper as the artist's do. A shape this makes worse keeps the line
it had.

`python -m kirie.easel NAME --sabotage PART` breaks a finished part in eight ways and shows which gate notices.

## The whole figure

`kirie draw NAME --whole` draws what the picture does not show: the rest of the clothes, arms with hands, legs, shoes. No picture is bought. Say in the character file what `kirie whole` asks for too: `[whole]` (`heads`, `build`, `wear`), `[body]`, `[legs]`
([CAST.md](CAST.md)). Then `kirie rig NAME` builds the whole figure. The upper body may be drawn or painted; if there is none, it is drawn first.

```sh
kirie draw NAME --whole                                        # design, torso, arms, the rest, two reviews, the sheets' cels
kirie draw NAME --whole --only arm_r,arm_l                     # these parts again
kirie draw NAME --whole --ask legs "frame 1000,8700,1300: the sole is too thin"      # one change; places are pixels of the paper
kirie draw NAME --whole --fix                                  # after `kirie check`
kirie draw NAME --whole --finish --reviews 1                   # everything is drawn: mend what fails, one more review
python -m kirie.easel NAME --whole --dir draw/whole --check    # the gates, by hand. --sabotage PART breaks a part and shows which gate notices
```

1. **The paper is tall.** The master lies at its top in its own pixels, with a margin of a tenth of its width on both sides. Below its edge there is empty paper, and on it a **mannequin** in thin blue lines (`kirie/mannequin.py`): soles, knees, crotch, wrists,
   fingertips, the outline of hips, legs, feet, arms and hands. Code works it out from the head's height, the figure's height in heads, the words of `build` (soft, slim ..) and the arms that leave the picture. The model never has to invent a proportion.
   `[whole]` `legs` (crotch above the soles, as a share of her height), `girth` and `hand` (a share of the head's height) change it.
2. **A rough design first**, in flat shapes: sizes, silhouettes, what overlaps what. Every later session sees it where nothing is drawn yet, so a cuff and a skirt drawn by two sessions fit.
3. **Parts from the front to the back**: `body` (the torso without arms), `arm_r`, then `arm_l`, `skirt` and what else the character file has, `legs`. Each is whole, also where it is covered.
4. **Shapes can be taken instead of written** (`prompts/easel_whole.txt`): `take upper left,la*` copies the sleeve from the upper body as it was drawn, to the pixel; `take guide thumb_r,index_r` the mannequin's hand; `take arm_r * mirror 500` the other side. `move` shifts, scales and turns.
   So the hand starts as a hand (`prompts/hand.txt`, six shapes) and not as a guess.
5. **A fresh pair of eyes.** When all is there, a session that has never seen the drawing looks at the finished figure and writes down its faults with their places. What a viewer would see goes back to the part, at most twice. A mend that scores worse is not taken.

What the master shows is judged as above. What nobody has drawn before has nothing to be compared with, so it has gates of its own. They are measured against the master and the mannequin:

| | Limit | Catches |
|---|---|---|
| join | 88 % | a line or a colour that ends at the picture's lower edge, or goes on there in another place, direction or width; a straight cut in the colour |
| proportion | soles 2.2 % of the leg, both on one line; fingertips 17 % of a hand; limbs .78 to 1.4 of the mannequin's width, left and right within 12 % | legs too short or too long, one longer than the other; an arm whose cap shows; a skirt that begins too low or stands out beside the hem over it |
| the leg's shape | knee .45 to .74 of the thigh, calf 1.03 of the knee or more, ankle .74 of the calf or less, an inner contour that swells | a leg like a pipe |
| ink | outline .7 to 1.45 of the master's, lines inside .45 to 1.35 (skirt, legs: 2) | a heavier hand below the edge than above it; a large place with nothing in it; a scribble (1.25 times as much line in one place as the drawing has anywhere) |
| light on dark legs | at least a quarter of the leg wide, close to the cloth's own tone, two a leg | thin bright streaks: vinyl |
| palette | 1 % of the paint | a colour the drawing does not have and the character file does not name (`[whole] colours = ["#..."]`) |
| hand | palm and five digits, each a slim shape of its own that tapers; .8 to 1.25 of the mannequin's length; the wrist under the cuff; two small lines at most | a missing finger, one finger twice, a stump, a paw, drawn knuckles, a wrist that ends in the open |

`[body.arm_r] hand = "hidden"` for a hand that nobody sees; `loose = true` or `floor_length = true` on the legs for a robe, whose width says nothing about a leg.

The cels go to `body/cels` and `legs/cels` with the numbers the rig asks for (`sheet.json`, `whole.json`: elbows and wrists too). The two sheets' pictures are made from the parts themselves, so `restack` cannot fail there: it proves nothing for a drawn figure. The gates above do.

**What it takes.** Suzu (black skirt, stockings, laced shoes) on her drawn upper body: 38 minutes and $12.40 with Opus medium and high, both reviews included; two asked changes afterwards 25 cents each. Without the reviews all her parts were there after 30 minutes. Kasumi (a kimono with camellias) under a **painted**
upper body, traced instead of taken: 46 minutes, $10, no review. The hand and the legs are as good as the mannequin's: a better hand in `prompts/hand.txt` helps every character after it.

## Arms, hands, things to hold

`kirie draw NAME --arms` draws what [CAST.md](CAST.md) "Arms in other poses" lets the character file ask for: every pose's upper arm and forearm, every hand, every thing. **A pose with a design picture is traced from it; that is what looks good.** Without one the model draws on a guide of bones ([below](#without-a-design)): correct in its measures, stiff as a gesture. It writes the files the rig reads, joints included; then `kirie rig NAME`. It needs a finished whole figure. If that was drawn, her own sleeve can be
taken from; if it was painted, only the guide is there. `examples/suzu/arms_drawn.toml` is a character file for it.

```sh
kirie draw NAME --arms                                            # arms and things first, then the hands; then two blind reviews with their mends
kirie draw NAME --arms hold,peace,tea                             # these poses, hands and things, drawn anew, no review
kirie draw NAME --arms --ask peace_palm "frame 900,1700,700: the thumb is too long"      # one change; the parts are POSE_upper, POSE_fore, HAND_palm, HAND_fingers, THING, THING_swing
kirie draw NAME --arms --finish --reviews 1                       # one more review of what is there
kirie draw NAME --arms --export                                   # only write the files for the rig
kirie draw NAME --arms mug --finish                               # traced poses: what is there and passes stays, the rest is mended or drawn
python -m kirie.easel NAME --arms hold --dir draw/arms --check    # the gates of one scene (a pose, or POSE:HAND), by hand; --sabotage PART
```

### From a design picture

Where it comes from: `kirie design NAME POSE` asks an image model for it (the rigged figure at rest and `ref.png` go along; it takes the image tool of the Codex CLI where that is signed in, on a ChatGPT subscription, else what draws the master, or `--painter NAME`; `--take 1` another try), `--file PICTURE` takes one from an artist or a chat window, `--design` below lets the language model draw it. Hands come out too slim at first: look at them beside `ref.png`, and when one is right keep it cut out as `arms/design/hand.png`. It goes along as the model for all others.

**The design** is one picture of her whole figure in the pose, as she stands in the rig: `runs/NAME/arms/design/POSE.png`, one for each `[arms.POSE]`, and `hang.png` for the two arms that hang. Judge it as a picture, at the size at which she is seen, before anything is taken apart: gesture, proportion and line come from it. It may come from `kirie design NAME POSE` (an image model), an artist, a chat window, your own hand.

How to frame it:

- the finished figure, unchanged but for the arm: same place, same size, upright. Small differences elsewhere do no harm, they are not taken over. A sweater whose collar the design lifts with the arm stays where the figure has it;
- any size and any window. `POSE.json` beside it says where it lies: `{"at": [x, y], "px": 1.08}`, its corner and the size of its pixel in master pixels. Without the file kirie finds the place by what did not change, and writes it;
- a hand 400 pixels long or more, or enlarge it first (a network for line art; `kirie design` does). Elbow and wrist inside the picture;
- flat colours and ink. They need not be hers exactly: the design's flat colours are paired with the figure's where both show the same, and every pixel is turned into her palette.

In the character file `elbow` and `wrist` are read off the design: the joints **inside** the cloth, the wrist just under the near rim of the cuff. A pose for both arms whose arms differ has `elbow_l`, `wrist_l` and `hand_l` too. What is held in two poses differently (a straw that leans to her lips) is two things.

The easel then works as it does for a face: the drawer sees the design, lines are moved onto it, each part is measured against it. Parts, front to back: `HAND_fingers` (what lies over the thing), the thing, `POSE_fore` (with the near rim of the cuff), `HAND_palm`, `POSE_cuff` (the inside of the cuff behind the hand), `POSE_upper`; `_l` for a left arm of its own. For `hang`: `arm_r` and `arm_l` of the body sheet, of which only what lies below the master's edge is new.

At the end code goes over the ink (`Traced.settle`): an outline takes its place from its clean side, the edge between paint and ink on the part itself, and its width from where the other side is light, for black hair beside a finger runs into the line. It then goes calmly from corner to corner. A hand's outline is at most .7 of the sleeve's.

| Gate, besides lines, colour, patches and edges | Limit | Catches |
|---|---|---|
| cover | nothing larger than about 50 x 50 pixels | a place of the arm that nobody drew (asked once, of the finished arm) |
| elbow | 90 % of a circle about the joint; no gap when the forearm turns by 20 degrees either way | an upper arm that ends where the forearm covers it, or below its shoulder |
| wrist | a fourth of its width under the cuff | a hand that ends in the open when it turns |
| inside | one piece | the inside of a cuff drawn as two corners |
| behind | 2 % | a cup with holes where the fingers lie |
| seam | 6 % | a hand that does not go on under its fingers |
| bumpy | 9 degrees to and fro on 100 pixels; the width swings by 10 % | an outline pushed about by what lies beside it |
| palette | as above | a colour that neither she nor the design has |

`python -m kirie.easel NAME --arms peace --dir draw/arms --sabotage peace_palm` breaks a part in the ways these are for. On the inside of a cuff the first set catches only the large faults: a few pixels of it show.

**Two poses that belong together.** A thing with `same = "tea"` takes the colours of that other thing. `scale = 1.04` in `[hands.NAME]` makes a hand larger or smaller than its design, about its wrist and with the shadows of its fingers, so that two hands are of one size. `straw = [foot, tip]` of a thing and `view` ("back", "palm", "grip") of a hand are handed on to the rig.

**A cup whose straw leans, a hand that turns over.** Call the straw's shapes `straw..`, the lid's `lid..` (`lid_slit`: the front of the hole), the shadows of the fingers `shadow..`, and give the thing `straw = [hole, tip]` in pixels of the master: at the end cup, straw and front of the lid are three files, and the shadows go with the fingers. With `is = "tea"` the thing of this design is traced like any other, but the rig shows tea's picture; if the hand wants it a little elsewhere, `grip = [x, y]` in `[arms.POSE]` (shares of the master) moves it. `turn = "HAND"` in `[arms.POSE]` with a design `HAND.png`: only that hand is drawn, on the pose's own sleeve (`--arms HAND`; Suzu's: $0.72, three minutes).

**Hands on the way into a pose** (`through`, CAST.md): `--arms peace_1,peace_2` traces each from its own design, only the hand; the easel cuts the cuff it comes out of from the design, so nothing of a sleeve has to be drawn. They take the skin and the shadow of the hanging hand, and the width of line the other hands have: next to each other for a tenth of a second, a shade that is pinker or a line that is thinner flickers. Lay them on one sheet at one size, wrists on one line, before anything is rigged: image models draw them up to 12 % apart. `scale` and `wide` in `[hands.NAME]` mend that at export.

**The hanging arm's twin.** From the hanging arm to the drawing between nobody should see a change, and an image model never draws the same braid twice (Suzu's had nine loops instead of eight). `python -m kirie.easel_twins NAME mid` lays the hanging arm's own strokes on the design: every line of the braid by its share of the braid's length and width along the course it has in the design, the hand turned with the forearm. Outline, folds and shadows are traced from the design (`draw/arms/mid_upper.base`, `mid_fore.base`, `mid_cuff.base`); a shape that both have bears one name. `arms/mid/twins.json` says for each name which place of the one drawing is which of the other, twelve points a stroke. No session. `lines found` and `false lines` of such a sleeve mean nothing: its braid is not the design's, on purpose. The middle line round the elbow needs a radius larger than half the braid's width, or the inner strokes tangle.

**Her left arm.** In a pose of both arms the drawing between is turned over for the left one, and the arm that hangs there has strokes of its own. `[left]` in `draw/arms/mid.twins.toml` says which of them are its braid (`braid`, a pattern) and what a stroke of the right arm is called on the left (`names`, for the cuff). `python -m kirie.easel_twins NAME mid --left`, after the right one, finds the rest by laying the right arm, turned over, on the left, and writes `arms/mid/{upper,fore,cuff}_l.png` and `twins_l.json`. Then `python -m kirie.arms_braid NAME` writes the braids of both arms as layers. In its tables `[along]` and `[folds]` the left arm of a pose of both is called `POSE_l`.

**A design that changed.** Put the new picture in the old one's place, take away the drawings of what is another now (`draw/arms/HAND_*.txt`), and call it with `--finish`: the lines that still lie near the new design are moved onto it, what does not pass goes to a drawer, what is missing is drawn.

**What it takes.** Suzu, six designs (five poses, one of them with two arms, and the hanging arms): 33 parts, about $24 with Opus medium and high, 25 to 60 cents for most parts and $1 to $1.80 for fingers with a cup. About an hour. Look at every hand enlarged beside the design; what is left is a matter of `--ask`.

### Without a design

**What the drawer has.** The finished figure lies pale on the paper, without the arm that is drawn anew. On it, in blue:

- the bones and the joint at the elbow, from `elbow` and `wrist` in the character file and the shoulder of her hanging arm;
- `own`: her hanging arm as shapes, cut at the elbow and laid into the pose. So line, pattern, width and cuff are hers from the start, and what is left to draw is the bend: folds, shadows, weight;
- a **hand with the right bones** (`kirie/hands.py`): palm and digits with the lengths of a grown hand, bent at their joints in three dimensions, turned to the viewer and flattened to outlines, with the nails where they show. Seven kinds: `grip`, `cradle` (one of two hands round something wide), `peace`,
  `open`, `fist`, `point`, `pinch`. `[hands.X] kind = "..."` if the name does not say it. For something to hold the fingers are bent round its width.

A pose for both arms is drawn on her right side, the other is its mirror image. A hand is drawn in the pose that comes with it, over the thing it holds and in the cuff it comes out of.

**The gates**, besides `ink` and `palette` of the whole figure:

| | Limit | Catches |
|---|---|---|
| sleeve | .72 to 1.35 of her own sleeve's width at four places; at the elbow .82 to 1.2 of the joint; 93 % of the round end; cuff .8 to 1.25, ending within .14 of a hand of the wrist; 45 % of the pattern's lines; three folds of its own on the inner side of a bent elbow | an arm that does not meet its other half, another sleeve, a pattern left out, a bent pipe |
| hand | each digit .76 to 1.28 of the guide's length, .66 to 1.42 of its thickness, 45 % of it in the guide's place; none twice, none covered; nails where they show; the whole .86 to 1.16; the wrist goes on under the cuff | a finger missing, a stump, a sausage, a paw, a bare wrist, fingers on the wrong side of the thing |
| thing | .84 to 1.18 of the guide's width where it is held, 80 % of its height without a hole, on the axis; what swings begins at its `root` | a cup that is too thin for the hand, or ends where the hand covers it |

**What it takes.** Suzu: three poses (one for both arms), four hands, two things and a charm. 14 parts by Opus medium in 29 minutes and $7.30, the charm and one asked change $1, two reviews with their mends by Opus high 45 minutes and $12.60 (on a machine busy with other work). Hands and sleeves passed the gates at the first try; what the reviews found (23 faults a viewer would see in the first round, 17 in the second) no gate sees: a nail that sits crooked, fingers without joints, a pattern that breaks off. The gates measure, they do not see: look at every hand enlarged.

### A picture of the pose first

An arm that is drawn part by part is right in its measures and easily lifeless. Better: one picture of the pose on her whole figure, judged as a picture, then its parts traced (`arms/design/POSE.png`). It may come from an artist, from an image model, or from here (`kirie/easel_design.py`):

```
kirie draw NAME --arms --ref                      # trace the arms that ref.png shows, as [traces.*] names them: hand, cuff, sleeve
kirie draw NAME --arms --design POSE --draft      # lay them into the pose: seconds, no model
kirie draw NAME --arms --design POSE              # a session goes over the draft, a judge looks, his faults are mended (--say "WORDS": what to change; --tag X: beside what is there)
python -m kirie.easel_design NAME --sabotage POSE # does each measure notice what it is for
```

1. **Her own picture** nearly always shows a hand or two. Traced on the easel, turned, mirrored and scaled, they are the artist's own hands in a new pose. A hand that rests on a table edge is a hand that holds a cup.
2. **A real hand's surface** for every other gesture (`kirie/handmesh.py`, 25 KB, from the CC0 base mesh of MakeHuman): bent at its joints, closed round a thing of a given width, made `soft`, `average` or `slim`, and taken down as fills and swelling ink lines. Kinds: `wave`, `peace`, `point`, `fist`, `grip`, `side`, `under`, `hang`. The guide of the parts (`hands.py`) comes off it too.
3. **The session** turns the draft into a drawing: knuckles, shadows of the fingers on the thing, the cuff's opening, folds. It may write `hand KIND at x,y size S look .. index ..` and see another hand at once.

```toml
[traces.raised_fore]                # raised_upper, raised_inside, raised_hand, raised_fore: one arm, back to front; places in pixels of ref.png
part = "the forearm of the sleeve with its ribbed cuff .."
box = [0, 940, 900]                 # the window it lies in
side = "r"
elbow = [188, 1678]
wrist = [453, 1045]
hand = [383, -173]                  # from the wrist to the longest fingertip
[traces.rest_hand]                  # a hand alone can be laid too
part = "the resting hand .."
box = [1340, 2010, 400]
side = "l"
wrist = [1395, 2075]
tips = [1625, 2275]

[designs.tea]                       # places as shares of the master
say = "she holds a tall cup in front of her right collarbone, relaxed"
hand = "rest"                       # a trace, or a kind of handmesh.py
behind = ["thumb", "nail_thumb"]    # shapes of that hand which lie behind what it holds
holds = "tea"                       # [things.tea], drawn in draw/things/tea.txt
at = [0.384, 0.593]                 # its middle
elbow = [0.133, 0.795]
wrist = [0.280, 0.578]
tips = [0.428, 0.596]
cuff = 14                           # degrees the cuff is turned with the hand
wide = 1.2                          # the sleeve wider than its trace, where the forearm comes towards us
[designs.mug]
side = "both"                       # then [designs.mug.l] says the same for her left arm
```

**Measured**: hand's length to the head .46 to .58, wrist .32 to .50 of the hand, palm .42 to .64, cuff at least .56, a finger .11 to .185 thick and slimmer at its tip, ink .05 to .16 of a finger. They keep out stalks, sausages and paws; whether it is a good hand only eyes say.

## Who draws, and what it costs

Without `--by` and `--by2`: **Claude** where there is a `claude` command (Opus at medium effort draws, Opus at high mends what did not pass), else **Codex** (GPT-6.3 Astra at medium, mended at high).

- **Claude Opus** is what we recommend, at medium or high.
- **GPT-6.3 Astra** is usable. At high it is about as good as Opus at high, for twice the time and a third more money. At medium it leaves pale paint outside the outline where another part covers it. At low it is the messiest.
- **A single hand, traced** (Suzu's `peace_1`, December 2026): Opus medium passed at once, 1.5 minutes, $0.51; Astra high at its second session, 4 minutes, $0.79, with the calmer outline. Its next five hands passed at the first try, 2.1 to 2.8 minutes and $0.27 to $0.41 each. For hands Astra at high is as good.
- **Sonnet** draws simple parts and falls apart on hair.
- **Haiku** fails.

The numbers behind this: one part, one run each, the same easel, the same page of instructions; dollars at list price (on a subscription it is usage, not money). Lines found / false lines in percent, minutes. December 2026.

| | bows (simple) | front hair (hard) |
|---|---|---|
| **GPT-6.3 Astra, low** | 93 / 4, 1.6 min, $0.23 | 93 / 4, 5.6 min, $0.70 |
| Astra, medium | 90 / 4, 2.6 min, $0.41 | 94 / 3, 6.4 min, $1.01 |
| Astra, high | 96 / 2, 5.0 min, $1.05 | 95 / 3, 19 min, $3.05 |
| Opus 5.6, low | 90 / 6, 4.1 min, $0.85 | 93 / 3, 7.5 min, $1.44 |
| Opus, medium | 91 / 5, 5.5 min, $1.34 | 94 / 3, 6.1 min, $1.43 |
| Opus, high | 92 / 6, 4.7 min, $1.05 | 95 / 2, 9.3 min, $2.27 |
| Sonnet 5.6, low | 90 / 6, 5.1 min, $0.60 | not tried |
| Sonnet, medium | 92 / 7, 3.8 min, $0.44 | 60 / 15: falls apart |
| Sonnet, high | 91 / 6, 3.0 min, $0.39 | 92 / 5, 15 min, $2.09, faulty edges |
| Haiku, medium | fails | not tried |

- **The numbers count lines, not cleanliness.** Look at the drawings side by side before you trust a score: a part can find its lines and still leave paint outside them. More effort buys a little for three to four times the price; the ink pass at the end gives more for nothing.
- **The move onto the master's lines is what Claude needs**: without it (`--raw`) Opus and Sonnet medium find 86 to 87 % of the lines and fail, Astra medium finds 92 % and passes. Astra reads places off a picture almost exactly.
- A whole upper body: 14 parts, 1.25 hours, $7.10, unattended. A second one of another kind (a witch in thin lines, with much ornament), after the easel had become three times faster: 45 minutes, $4.04, and $0.40 for two mends. The picture-model path took 33 pictures for the same character's whole figure.
