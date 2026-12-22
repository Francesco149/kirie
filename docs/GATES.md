# The gates

Limits are in `kirie/gates.json`. Lengths are permille of the canvas width, areas hundredths of a percent of the canvas, unless it says otherwise.
"Where" comes with every failure, in percent of the picture: left, top, right, bottom.

## On the cels

| Gate | Measures | Catches |
|---|---|---|
| `place` | the cel is cut into a 7 x 7 grid; in each cell the pixels that carry lines are matched against the master at every small shift; covered pixels do not vote. 80th percentile of the drift, in px | a part that came back moved, scaled, or somewhere else |
| `backdrop` | share of the four corners of its sheet that a part covers | a cel that kept its backdrop |
| `veil` | share of half-transparent paint more than 3 px inside | watery cels |
| `frame` | ink of the lower lash near the top of the eye, and how far it reaches below it | a lower lash that is the frame of the whole eye, or has the blush on it: both stay in the air in a blink |
| `ring` | share of dark paint in the eye whites | ink round the white: hidden under the lash while the eye is open, a black frame that stays standing in every blink (found by a reviewer; 0.00 in ten good characters, 0.26 in the bad one) |
| `cut` | an edge that runs along the outline of another part, the same way, where the master really shows that part, and at least 30% of it has no ink | a tail sliced off along a shoulder; inner hair painted into the front hair |
| `hole` | a gap inside a solid part exactly where something lay on it | an arm-shaped hole |
| `double` | line pixels that another cel has too, at the same place, in the same colour, near enough to that cel's edge to come into view | a second fringe behind the fringe |
| `spill` | paint where the master shows empty background | shapes that grew |
| `nape` | how far the inner back hair hangs below the chin, in half face widths | a dark wedge over the shoulder in a tilt |
| `chest` | the marks of `bust`: how many half face widths the undersides lie below the chin (every character made so far: 2.9 to 4.3, whatever her build; limits 2.8 to 4.7) and the sides out from the middle (1.4 to 2.2; 1.35 to 2.35), and how much of the outline between them lies on something drawn (at least half). It draws the marks into `runs/NAME/chest.jpg`: a pair of eyes says the rest | marks on the collar or on the neckline: the collar swings, the breasts do not |
| `pair` | smaller against larger side of eyes, lashes, brows | one eye missing |
| `even` | what comes in pairs is a pair: brows, lashes, creases, whites, irises, and the ears when both show. The picture's left one is laid on the right one in a mirror (its line runs through the middle between the eyes and leans as far as everything drawn at the eyes agrees on, 1.5 degrees at most): length, slant, height, distance from the middle, thickness, bend, and the shape that is left. The number is the worst of them, 1 = as far apart as good hand-drawn pairs go. Where hair or a lid covers one side, only what shows on both counts. `eyes`: how much higher one eye sits. `odd = true` on a part: the pair is meant to differ | one brow longer, turned or higher than the other; one eye that sits higher |
| `restack` | all cels laid on each other against the master, and there the **shape**: a line, a mark or an outline that is missing, extra or somewhere else. Charged to the cel that causes it; the open middle of the face is looked at harder and counts five times (the printed number has that in it). `all` is what no part was charged for | a missing mole, a different nose, a lost strand |
| `shade` | the other half of `restack`: the same drawing in another tone, or with its shadow laid otherwise. **A note, never a failure, never a ticket**: nobody sees it who does not hold the master beside it, and a new picture has another tone again | |
| `finish` | where the painted cel agrees with the master and the finished one no longer does | our own finishing code cutting into good paint. Not a ticket: a bug |

## On the exported model

| Gate | Measures | Catches |
|---|---|---|
| `rest` | the model with the drawing's own face (a character's `[rest]` put back to zero) against the master; the mouth by itself | a mouth drawn at the wrong place; anything the rig changed at rest |
| `bare` | edges that have no ink and are covered at rest, followed through 25 poses: how much of them comes into view | every kind of unfinished edge, in the pose that shows it. The most useful gate there is |
| `fold`, `stretch` | per triangle that is really visible: turned over; largest and smallest stretch (99th and 1st percentile) | tearing, rubber |
| `seam` | meshes over one drawing: the points they share at rest, followed through all poses | a hood torn off at the neck |
| `ghost` | with long hair: how much of the inner hair shows outside the outline of everything else | a second, darker silhouette behind the curls |
| `neck` | how far the chin rises when she looks up, in half face widths | a neck that grows long |
| `travel` | how far the inner hair, the long hair and tails travel when she turns and nods, as a share of the face's way; what hangs below the shoulders, in half face widths | back hair that slides with the face, or past it |
| `bend` | strands that fall over the forehead, when she turns: how much the direction of one changes within a fifteenth of the head's height, in degrees | one hard bend in the whole fringe at the same height: a corner in the depth of the hair |
| `seat` | what is worn on the head, along its rim: how far it stays behind the hair under it, and how far it runs ahead, when she turns and nods, in half face widths | a hat or a mask that slides over the head like a sticker |
| `gap` | the place right under the chin, however she turns and nods: how much of it is neither neck nor collar nor anything worn round the neck | a neck that ends in mid-air under a lifted chin |
| `chest` | the bust at full swing: how far the drawn underside goes as a share of the tip's way (`volume`, at least 0.55), how far collarbone and ribs go along (`ribs`, at most 0.22), and whether there is a swing at all (`travel`) | only the upper part moves and the rest is stuck to the torso: the neckline buckles over breasts that stand still. The first Suzu had 0.00 |
| `aslant` | the body turned to both sides: by how many degrees the line down its middle leans over | a torso that is held fast below and pushed sideways above: it goes aslant like a wet box instead of turning |
| `stand` | a whole figure: how far the soles move in any pose, and how much an arm changes its length | feet that skate, rubber arms |
| `turn` | how far the nose travels in face widths, left against right; far eye's width against the near one's; eye white beside the face | a face that slides, a turn that is lopsided |
| `gaze` | how much of each iris still shows when she looks to a side, up or down, against looking ahead | a pupil that slips under the lid, crossed eyes |
| `shut`, `lid` | white or iris in a shut eye; skin between lash and white at five openings, plain and smiling | the classic bad blink |
| `ghost lash` | a slow blink at eleven openings: the share of the lash ink that is half transparent | the open and the shut lash fading into each other at two heights, both grey |
| `leak` | iris and white that can be seen while the painted shut lash lies there (four openings, plain to smiling), in percent of the eye | a sliver of iris colour above a shut lash: the iris is only masked by the white, and a mask does not ask how opaque it is |
| `window` | in every turn and tilt: background inside the outline of the head. Each such place is carried back to rest by every part round it; it counts when all of them say something covered it there. In percent of a square as wide as half the face | hair that ends right behind an ear or a headband: the wall shows beside the ear |
| `even` | both brows and both lids as they are drawn on screen, mirrored: at rest, in every expression but the wink, with each brow parameter at both ends. What `[rest]` gives one side only is meant, and is set alike on both for the look | a face with two different brows |
| `physics` | four seconds of head shaking, then rest: every output moves, comes to rest, is not stuck at its limit | dead or frozen hair |
| `size` | points and megabytes | |

## On arms

Only where the character file has `[arms]`. `joint` and `hand` look at the files, the rest at the exported model: led to all sides, bent, swung, with the body turned and leaning.

| Gate | Measures | Catches |
|---|---|---|
| `joint` | upper arm and forearm as shares of the hanging arm's (0.5 to 1.08; the whole arm of the kind without a round joint 0.5 to 1.1); how far its shoulder is from hers, in half face widths; how much wider one side of the elbow is than the other; `POSE+HAND`: the hand's width in that of the cuff | an arm that does not fit her |
| `hand` | the palm's width in half face widths, its ink line against that of her arm (0.6 to 1.5; arms without a round joint from 0.3: fingers want a thinner line than sleeves), its skin against hers (largest difference of a channel) | a hand from another drawing |
| `switch` | at a dozen points of every switch, right before and after every change, from the hanging arm, from pose to pose and from hand to hand: one whole arm a side with one hand, nothing half transparent. `begins`, `changes`: how far the outline of the arm jumps where one drawing takes over from the other, in half face widths, nine tenths of it, without the hand (0.12; arms without a round joint 0.15, from one whole drawing to another 0.26, `changes .64`: at that point of the switch; whole drawings of their own differ more than two halves of one sleeve do; looked at frame by frame) | two arms, no arm, an arm that fades, a jump |
| `switch` `POSE THING` | how much of what she holds comes or goes within a tenth of a change (0.65 at most) | a cup that is there in one frame and gone in the next |
| `switch` `POSE THING` that pops | its size when it comes and at its largest (.85 at least; 1.02 to 1.1), and how far below its place it comes to be there, in half face widths (0.4 at least). Never half transparent | a toy between her fingers; a ghost of a cup; a cup that appears where it stays |
| `switch` `POSE THING fetched` | a thing that comes from behind her: its smallest size on the way (whole, .97), how much of it or of its hand is seen in the first frame in which it is there (.12 at most, as the side of a square), how much of the empty hand is seen in its last (.12), the most of either that comes into sight in a quarter of a frame, the change from behind her to before her included (.2 of its area), by how many degrees it leans where a third of it is seen (85: never head down) | a hand that changes in the open, a cup that jumps out before her. Saboteurs `in_the_open`, `unveiled` |
| `switch` `WAY THING grows` | how much of the thing is seen, as the side of a square, against the pose: in the first frame in which it is there (.12 at most), the most by which it changes in a frame when the way takes eight tenths of a second (.38), its largest size (1.03 to 1.15). Never half transparent. On every way, straight from pose to pose as well | a cup that is there from one frame to the next, or gone; a small one beside her fingers. Saboteurs `conjured`, `popping`, `ghostly` |
| `bend` | arms without a round joint: on every way, up and from pose to pose, how far a drawing is bent from what it was drawn for (72 degrees; 88 for the one sleeve of `mid`, which is corrected in every pose), and the share of its cloth whose pattern is drawn out or crushed to a third (0.12) | a braid that tangles, a cuff that tears off: draw `[arms.mid]` |
| `seamless` | on every way, in 30 steps (the frames of half a second): the picture of one step carried to the next by its own meshes and, for the little they leave, by dense flow, against what is there. Per cent of the sleeve (3.5) and of the hand (36) that has another colour then. An arm that only moves has 0; another braid has 35 to 50; one hand drawn twice has 7, a hand in steps 20 to 35, a hand that is swapped for another 40 to 60. What she holds does not count | a drawing that changes before the viewer's eyes |
| `fold` | a sleeve whose braid is a layer of its own, in every pose: degrees between braid and forearm (15); degrees by which any piece of it leaves its own line (12); its smallest and largest loops against the hanging arm's (0.85 to 1.15); how much of the braid's ink that the upper arm shows in the drawing between is still seen there (0.06). In a pose of both arms the loops are measured against the length they are meant to have there, and the upper arm keeps its braid; `bend` does not ask such a forearm whether its pattern tangles, for it has none | a hose bent round a corner instead of a sleeve that turns |
| `switch` `hands in steps` | where one of several hands takes over from another: how far their outlines are apart, nineteen in twenty places of either, in half face widths (.07) | hands that do not give towards each other: one counts the drawings |
| `switch` `twins` | while the drawing between fades in over the hanging arm: how far its strokes lie beside that one's, nineteen in twenty places, and how far the painted outlines are apart up to the cuff, in half face widths (.03, .05) | two sleeves for some frames |
| `cuff` `POSE front` | the hand turned to either side, in the pose, on the way, hanging: how much of the cuff lies on its front beyond the ends of the near rim, in half face widths squared (0.001) | the back of a sleeve over the front of a hand |
| `rest` `arm POSE outline` | a pose that shows the sleeve of `mid`: how far its outline is from that of the pose's own drawing, without the cuff, in half face widths, nine tenths of it (0.2) | a sleeve that is bent, but not into this pose |
| `length` | on the same ways: her upper arm, shoulder to elbow as it is seen, against its shorter (0.85) and its longer end (1.15; the hanging arm counts as one) | a sleeve that stretches as the arm comes up and snaps back: the elbow of `[arms.mid]` was drawn too low |
| `cuff` | skin of the wrist that looks out beside the cuff's rim, further up the arm, in half face widths squared above what the drawing has (0.004) | a spike beside the cuff when the hand turns |
| `switch` `POSE hands` | arms without a round joint: where one hand takes over from the other, by how many degrees they point apart (20; from pose to pose 40), and how much larger the one is (1.25) | a hand that is swapped instead of turned |
| `switch` `hanging` | another hand on the hanging arm: one arm, one hand, no jump where the stiff copy takes over | the same |
| `elbow` | from the elbow to the nearest gap, and how far the outline stands out on its outer side, in radii of the joint (0.8 to 1.2); `going`: the hanging arm on its way | a joint that opens, a pinch, a knuckle |
| `lead` | how far the wrist is from where `ParamArmRX`, `ParamArmRY` and a turn should bring it, between the keys too, in half face widths. With both hands on one thing: how far each forearm is from its hand | a hand that misses the mouth, or sticks to the chest in a turn; a hand that comes out of its cuff |
| `through` | the share of forearm, hand and thing that is covered by something they should lie over | an arm that goes behind her hair |
| `through` `under` | the longest edge of a skirt, a torso, a leg that runs along the hanging arm's outline just inside it, in half face widths. By its shape: on black cloth ink cannot be told from paint, and `bare` sees nothing there | a cel that ends where the arm hung: a hole as soon as it goes up |
| `grip` | how far the thing moves in the palm; how much of it can be seen, how much the fingers cover; by how many degrees it tips where it should stand upright | a cup that slides, floats or spills |
| `size` | arms without a round joint: the hand's length (wrist to farthest fingertip) in her head's height, the palm's width, the wrist's and the cuff's in the hand's length. A hand round a thing: only wrist and cuff, and only whether they are too thin | thin hands, wrists like stalks, cuffs that fit like a ring |
| `rest` `arm POSE` | the posed arm on the figure against its design picture: per cent of the arm's pixels with another colour (6 at most). With the sleeve of `mid`: of hand and thing alone, still as a share of the whole arm, and not where the hand was drawn for another pose | a piece out of place, a gap, a missing part |
| `hole` `arm POSE` | arms without a round joint: how much of the sleeve is holes and clefts when it bends and on its way, in half face widths squared, above what it has at rest | upper arm and forearm that come apart |
| `elbow` on such an arm | the share of the cloth that lies on its face: in the reach of the pose, and on the way there | a bend so sharp that the cloth folds over itself |
| `switch` `POSE+POSE THING` | one thing in two poses: how little of it is there on the way (opacity times size), that it does not swell either, and how far it jumps when the hands change | a cup that blinks |
| `switch` `POSE+POSE straw` | a straw that is a piece of its own: how far its open end jumps when the hands change, and how far it gets from the hole it stands in, in half face widths (0.03 each) | a straw that stands otherwise in the next frame, or beside its hole |
| `switch` `.. turns over` | `turn`: the share of a switch for which the hand is seen from its edge, up and from every other pose (0.06 to 0.2) | a palm that was the back of the hand one frame before |
| `cloth` | on any figure with wide sleeves: how far the cloth below the hand leaves the vertical when the arm is spread and bent, in degrees (20 at most) | a sleeve that bends like a hook |
| `bare`, `stretch` | as above, with the arms up | what was never drawn under the arm; an arm like rubber |

A whole figure is judged in three windows: the master's, and one for each sheet, in fourteen poses of its own (leans, turns, arms spread and bent, cloth swung both ways) and three more for each pose of an arm. Every pose but the first shows the face she rests with (`[rest]`). `rest` then compares head and hair with the master, and the meshes of a sheet with its
cels.

`rig/core-check.mjs` loads the file in Live2D's own Cubism Core (their library, from their server, under their licence) and compares every
point with ours.

**Where the limits of `size` come from.** A reviewer measured a reference picture of a soft, chubby figure (hand .46 to .56 of the head, wrist .33 to .46 and cuff .58 to .85 of the hand). Pictures that were then approved by eye have .59 to .61, .27 to .32 and .54 to .59, measured from the wrist joint, which lies inside the cuff. The limits hold both
(.46 to .62, .26 to .46, .40 to .85; palm .45 to .80, for some drawers count the ball of the thumb in, or a thumb that is spread). A slim or a small figure needs its own: `[arm_size]`.

## Can they be trusted?

`kirie sabotage NAME` breaks a good character on purpose, one fault at a time (19 of the cels, 27 of the rig, 33 of arms in other poses; a few need long hair, a whole figure, something worn on the head or a raised arm), and looks whether the gate meant for it fails. Every gate has at least one. `--only FAULT...` tries single ones. It has been worth
its time: the first run missed three faults. Two were repaired by a later step before any gate saw them. The third was a real blind spot: a
clean cut counted as "inked" because dark strands cross it.

On a second character two more slipped through: one gate skipped differences that nobody had been blamed for, and one of the faults was no fault (it moved
lid and eye white together). Run it on more than one character.

Found by the gates before any person saw it, in our runs: horns stacked in the wrong order, a face tile that moved under already painted eyes,
glasses taken for a mouth, a mouth taken for a chin, a strip of hair ending in mid-air at one head angle.

Found by a blind reviewer and by no gate (now gated or fixed): the inner hair looking out behind a mass of curls, a head whose face slid while horns and crown stood still, hard white teeth,
missing eyelid shading, a lash tip coming off when the hair moved.

`bend` and `seat` were added after a person saw both faults and no gate had. All ten characters were measured as they had been and as they are: the fringe bent by 10 to 18 degrees before and by 4 to 6 after (limit 7.5); a hat lagged by 0.25, the mask and the
horns by 0.08, now 0.06 at most (limit 0.066).

`even` came the same way: a person saw brows of two lengths in three expressions. Twenty drawings were measured. Thirteen have brows within 10% in length, 1.3 degrees in slant and 1.3% of half the face's width in height, three more within 2.9 degrees; the four a person calls uneven begin at 17%, 5 degrees and 3.8%. The limits
(12%, 3 degrees, 2.5%) lie between. An eye may sit 3.5% higher than the other (seen: 3.1 at most); hairlines (crease, lower lash) may differ twice as far.
**Uneven brows are no failure as long as the rig can even them out** (`even_mend`: 30% in length, 12 degrees, 7% in height): it lays both half way between the two by moving points, at rest and in every key, and `check` prints a line that says so. More than that, or another shape or thickness, needs a new picture, and the ticket says what.
On screen the brows have to agree within 3%, 1 degree and 0.8%, about twice what measuring a rendered picture is off by. Before the mend five of six models failed that (up to 6.7 times over), after it none.

## What was tuned on what

The limits were set on Kiriko, Toba and Momo while the code was written, so their results prove little. Ren and Marisol came later. No limit was loosened for
them, but both exposed faults in the code, which were then repaired, so they are no strict proof either. README "Proof" says which run was the first with the code as it is now.

## False alarms worth knowing

- On nearly black hair an ink line can hardly be told from the paint: `bare` then reports long edges that look perfectly finished.
- `restack` on a cel painted from a repaired view: the painter may have drawn a hidden curl its own way. Compare the sheets, not the number.
- `shade` misses one thing: an outline that moved on dark paint over dark paint (a black sleeve before a black skirt) has no ink of its own to be found by.
- `window` leaves out what has something see-through at its edge (a veil, lace, glasses), and everything below the chin: hair and neck may part there. An open curl whose own gap grows in a tilt reaches 0.56 of the 0.6 allowed.
- `through` `under` does not see a cut that our own finishing code has drawn over (`finish._under` lets the paint grow on and inks it: 0.57 half face widths of the 0.6 allowed). Look at `arms.jpg`: a blob beside the skirt where the arm hung is this. A coat's lining that really ends along the arm fails (0.79).
- `double` on the hidden root of a ponytail that lies under the front hair: harmless as long as no head position shows it.
