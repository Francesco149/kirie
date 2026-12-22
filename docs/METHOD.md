# The method

One picture in, a rigged figure out, with as few round trips as possible. The order of the work, and why each step is the
way it is. The numbers are from our own runs (README "Proof").

## 1. One master

The reference can be any picture: a tilted head, a hand on the cheek, a whole scene. The painter (an image model that edits
pictures) first redraws the character once: from the front, upright, calm, arms down, on flat grey. Everything after this is
measured against that picture, so **this is the one place where somebody should look hard**: is it still her? Does she keep
her attitude? Nothing later can repair a wrong master, and everything later is automatic.

**The hand of the artist is lost here or nowhere.** Our first masters were the right person in a smoother, sweeter drawing: thinner ink, grey where the picture had
black, a polite face. Two things cured it. The prompt names what makes a hand (how much pure black, in which shapes, how the line swells, which irregularities) and forbids the usual
improvements. And the models differ: with the same prompt GPT Image kept ink, palette and expression where Nano Banana evened them out, but it draws smaller. So one model may draw the master
(`kirie new NAME picture.png --painter gpt`), and `kirie master` then has it drawn again, stroke for stroke, at full size by the painter that keeps every line in its place (0.2 to 0.3 px off).

The same goes for making a character in somebody's style: a style sentence alone gave generic faces, the same sentence with two pictures of the style attached did not.

## 2. Cels are painted, never cut

Each part is asked for on its own, as an edit of the master: "return only this part, complete, at exactly the same place, on
nothing". A current model returns real transparency, closed ink lines and the hidden parts drawn in, and it keeps its place to
a fraction of a pixel (0.15 to 0.4 px on a 3504 px wide master). So:

- **No pixel of the master is ever pasted into a cel, and no cel is cut out of another picture.** Cutting is where rims,
  seams, old chin lines and arm-shaped holes come from. We repaired nineteen cut figures by hand before this; see DEFECTS.md.
- Eyes, brows, lashes and glasses are painted from a **face tile**, a magnified square of the master, so they carry more
  pixels than the canvas.
- What the master does not show (the closed lash) is drawn new, and only its **shape along a line** is used. The rig puts it
  where the lids meet. A painter's placement of something it cannot see is never trusted.
- The mouth is drawn in **code**, in the character's own ink colour and line width, from two numbers (open, form). No mouth
  shape is ever cross-faded into another.

## 3. What lies behind is painted from a view

Asked for the ponytail, a painter that sees a jacket in front of it stops at the jacket's edge, whatever the prompt says.
What we tried, in order:

| Try | Result |
|---|---|
| say it must be complete | cut along the jacket |
| say the last try was cut, try again | cut along the jacket |
| blank out what covers it with flat magenta | still ends at the magenta, and invents a hair colour where nothing shows |
| **take the body off as a normal picture edit** ("a head of hair in front of an empty background"), then ask for the ponytail from that picture | right for most characters |
| if a cut is left in that view: **one repair with an address** ("between 56% and 80% of the width and 43% and 62% of the height ... grows on by another 8 to 15% of the canvas") | right |

When the painter inks such a cut, it is no longer a raw edge but a smooth **hollow in the shape of the shoulder** that stood there. "It ends in a cut" does
not reach it then: it sees a finished outline. Name what is there ("a hollow in the shape of a shoulder; fill it"), how far it goes, and **what has to stay**
("the outer side stays as it is, line for line"): without the last sentence it redrew the whole tail.

Hair that runs out of the bottom of the picture gets its tips in code (`finish.tips`): the first movement of the head would lift the straight edge into view.

Two rules came out of it: **painters understand whole, natural pictures better than masks**, and **a ticket needs a place and
an amount**, not a complaint.

**What is still cut goes on in code.** Whatever the prompt says, a part behind others now and then stops where they begin: at an edge with no ink, or at a bite in the shape of an ear. At rest
nobody sees it, in the first movement everybody does. `finish._under` lets such an edge grow on underneath its cover by a third of the head's half width, in its own shade, and closes it with its own
ink. It never changes a pixel that shows at rest. This one function cured more failures of the gate `bare` than all repaints together. The inner side of a bob gets the same (`finish._nape`): painters let it end in an arch where neck or headphones lay over it, also when a ticket tells them not to, and in a tilt the wall looks through. And where the inner hair meets a tail or a mane under an ear, it goes on behind that hair (`finish._spread`): each goes its own way in a tilt, and two edges that meet exactly behind an ear part there.

## 4. The whole figure

A model that ends at the waist falls apart as soon as it leans: the arms are pinned to the edge of the picture. Asking for a whole figure as the master costs half of the face's pixels. So:

1. **The master stays the upper body**, as large as the painter can draw it.
2. `kirie whole` lays it, smaller, at the top of a tall empty canvas, tells the painter that the artist has stopped at the hips, and lets it **finish the drawing**. Painters do this very well: they go on in the same
   hand, and what is there already stays in place (0.1 to 0.9 px after a fit that the code measures).
3. Two **sheets** are opened on that tall picture, each a picture of its own at about the master's scale: `body` (mouth to fingertips, with head and hair taken off) and `legs`. Each is drawn again sharp, and from each its parts are painted
   like any other cel, with the same gates and the same loop.

The joint is the neck, behind the chin, where two cels have always met. Everywhere else the parts of the body overlap, and **torso, skirt and legs move by one and the same function of the place**, so nothing slips at a waist or a hem.
The figure stands on its soles, leans from the hips with the hips going the other way, and turns as a solid: the chest all the way, the hips most of it, the feet not at all. A half figure is a whole one of which the picture
shows the upper part: its hips and feet are taken to lie below the edge and it moves about them all the same; only the edge itself never rises. Breasts are two volumes on the ribs (`bust`): all that lies inside the drawn outline
moves together, the underside too, the tip most; the collarbone and the ribs stay, clothes below go along a little. Each hangs on a spring of its own, and its tip comes after it. An arm hangs from its shoulder joint:
it goes where the shoulder goes, on a real rotation, and bends at elbow and wrist.

**An arm in another pose is another drawing.** Turned by more than 45 degrees a sleeve has its folds, its shade and its elbow in the wrong place. So a pose has cels of its own, and what remains is the change from one drawing to the other (`kirie/arms.py`).
It happens in the middle of a movement, in one step: a slow fade shows two arms, or the wall through both. The arm as it hangs is one soft mesh behind the torso and can not bring its hand up before her, so a copy of it, cut at the elbow, does that; it takes over at the first
moment, when the two are the same picture. Both drawings stand at the same angles and are equally long where they change, so only the folds change, and the hand. A cup comes into the hand that comes, over a few frames of the movement.
Every joint is two circles about one point: the upper one has the ink, the lower one lies on it, a little smaller and without a line. The ink shows exactly as far as the elbow opens.
A hand that is led up to the mouth does not turn its arm like the hands of a clock: the elbow comes forward, the upper arm is seen shorter and the forearm longer. The rig looks for the elbow that turns and stretches least. The wrist turns back by what the arm turned, so a drink stays level.
What two hands hold hangs on neither: two arms that each carry their hand would let it slide. The thing goes with her chest, the hands are part of it, and each arm reaches for its hand.
A hand changes in the flick of a wrist, but a cup in it can not be gone in one frame. So the arm dips towards the place where poses change and the cup fades on the way down; the new hand comes up. Nothing else on her is ever half transparent.

**A sleeve has no joint.** Upper arm and forearm that end in the same half circle turn like two sausages on a pin. Drawn from life the elbow is one sack of cloth, and most of it belongs to the forearm. So the arm is drawn whole and cut where the drawing has a line, and both pieces bend by one field about the elbow (`kirie/arms_free.py`):
each place takes part in the elbow's turn by a share that depends on where it lies, not on which piece it is on. What met at rest meets in every pose. A model file has no such thing as shares, but it has glue: every piece is there three times, on the upper arm's chain, on the forearm's, and on one that turns by half; two are never seen and glue draws the third to them,
point by point. That works at any angle and for any number of causes, where keyforms would have to be made for all of them together.
The drawing changes where the two are most alike: that angle is looked for, and just before it the sleeve that goes takes on the outline of the one that comes. Both sides of the change run through one smooth curve, so the arm is fast there. Two poses with the same cup meet half way: both hands turn in their wrists until the cup stands at one place.

**An open jacket is five parts**, not two: each sleeve with its hand, each front panel, and the inside of its back. Panel and sleeve in one picture look fine until the elbow bends.

## 5. Gates, tickets, and a loop

Every cel goes through gates (GATES.md). A gate that fails writes the ticket itself, with the place in percent of the picture,
and `kirie fix` sends it back to the painter. How the loop decides is worth as much as the gates:

- **Every new picture is judged alone**, among the cels as they were. We first judged a whole round at once: one head that came
  back wrong made the hair and the earrings look bad, good pictures were thrown away and bad ones kept, and a character that was
  nearly perfect after the first pass got worse with every round.
- **The better picture stays**, old or new. A repaint is another throw of the dice, not an improvement by itself.
- **No third picture.** In our runs the first repaint of a cel helped about two times in three; a second one on the same cel nearly
  never did. When a repaint changes next to nothing, the cel is settled. What is left over is for your eyes or for the character file.
- **Blame the right cel.** A difference from the master is charged to the cel that causes it: the one on top there, or, where
  something is missing, the neighbour whose colour is missing. A ticket to the wrong part ruins a good picture.
- **Our own code is a suspect too.** The gate `finish` compares the painted cel with the finished one. It exists because the loop once
  bought four pictures of a perfect hood which our own code had cut off.
- Surfaces nobody sees at rest (the inner back hair) are drawn in code when the painter's version fails.

`kirie best NAME PART` tries every picture of a part that was already paid for, also those of earlier rounds.

## 6. One pose function

Where a point goes when she turns, tilts, breathes, blinks or speaks is one function (`kirie/pose.py`). Every keyform of the
model is that function sampled at the model's keys. A turn is the turn of a solid: every point has a depth, is rotated, and is
looked at from the front again; the outline of the jaw has its own depth so that the far cheek comes round and the chin leads.

**A nod is the nod of a solid too.** Turning the points about the middle of the head left the crown exactly where it was: the eyes went down, the forehead grew, and the fringe slid over the eyes. A head nods on its neck, so all of it goes along by one step (`pose.NOD`). The joint lies behind and below the middle of the head: looking down the head comes forward and sinks, looking up it tips back and hardly rises. One step for both ways lifted the chin so far that the neck grew long. Hats, the hair behind the head and the top of the neck take the same step.

**Under a lifted chin there is shade.** It is the underside of the jaw; a neck in one flat tone looks long. Where the painted neck has no shade of its own the rig lays one (`rig._shaded`, `chin_shadow`).

**What is behind the axis travels less than the face.** Long back hair once had the depth of the front hair it grows out of, and slid with the nose: every viewer saw it at once, no gate and no reviewer named it. Now the hair on
her back turns with the back of the skull, and below the shoulders it lies on the body and hardly follows the head. The gate `travel` watches that.

**The far ear is a piece of its own.** From the front an ear grows out of the cheek with no line between them, so nothing in the drawing says where the cheek ends. Folding it away in one piece with the head left scraps of ear as the edge of the far cheek.
Now the code cuts the painted head along the contour of the face, lays the ears behind it (at rest that is the drawing again), lets the far one go behind the cheek, and gives the bare edge the ink line an artist would draw there, as wide as her own outline (`rig._ears`, `rig._far_cheek`).

**No depth may have a corner.** The first profile of the front hair was five numbers joined by straight lines. In a turn every strand then bent at the same height, hard, right above the forehead. A depth is drawn into every line that crosses it, so it has to be as
smooth as a skull: one arc from the crown to the brow.

**What she wears is a solid of its own, pinned where it sits.** A hat with one depth is a sticker: its band stays behind while the forehead under it moves on. Riggers solve it with a separate deformer for crown, front brim and back brim, and an ornament that travels further than the cloth.
Here that follows from the shape (`kirie/worn.py`): a crown is round, so the jewel on its front goes with the forehead while its sides stand still; a brim is a disc, so its front edge dips and its back edge rises when she nods, and it opens to its underside when she looks up;
a mask lies on the hair at the hair's own angle, so it opens towards you on the near side and narrows on the far one. The outline is enough to find the roundness (the part is blown up like a balloon), and the pin makes it stay: it goes exactly where the hair under it goes.
What is under a hat goes with the hat, or the top of the head looks out over the brim.

**What hangs keeps hanging.** When the head tilts, locks, tails, ribbons and chains turn back against the tilt, the more the further down. Without it they stick to the head like a helmet, and no physics makes up for that.

**A swing is as long as the thing is drawn.** Every hanging part has a string of its own, and its length follows from the drawing (half a face is 7.5 cm): an earring takes half a second for a swing, a tail one, a mane to the knees nearly one and a quarter. One recipe for all, as we had it, moved hair, bows and coat as one block.
No two strings are of one length. The two sides of a pair share a string, but the second is a mix of its root and its tip, and so comes a little later (up to a tenth of a second). The tip has a weight of its own and always comes after the root. A nod counts as a push to the side, and every second string answers it to the other side.
What is worn on the body hears only the body: a bell on a collar does not ring when the head turns. The physics steps at 60 a second whatever the program draws at.

**An expression is a goal, not a step.** Fifteen degrees up from brows that are drawn cross is still a frown. So the slant of each brow is measured, `ParamBrowAngle` reaches from a clear scowl to a clear worry on everybody, and "sad" asks for a slant.

**The shadow under the chin is a layer of its own.** Drawn on the neck it stays behind when the chin moves; glued to the chin it slides over the neck like a beard. So the neck is painted clean, and the rig lays a shade on it that only darkens
(multiply: it works on skin, choker and collar alike). Its upper edge is the jaw, its lower edge follows half the way, so it gets shorter when she looks down and longer when she looks up. `chin_shadow = 0` turns it off.

The landmarks are **measured on the cels**. They are separate drawings, so where the eye opening, the lid line, the iris or
the jaw is takes arithmetic, not a detector.

Two meshes over one drawing (the neck and the shoulders, locks that lie in front of a horn) share their points where they meet, and the
gate `seam` checks that they still do in every pose.

## 7. Judge the exported file

The gates on motion load the exported `.moc3` and look at that, in the poses that break models. A preview can look right while
the file is wrong; we found published models whose irises cannot follow the gaze although their web demo does it.

## 8. Then a pair of eyes

A fresh reviewer (a person, or a model with good eyes that has not seen the work) gets the sheets and REVIEW.md. What it finds
goes back as a ticket, and, if it can be measured, becomes a gate.

## What a new character teaches

We made each new character to break the tool, and each one did. Kiriko (ponytail, hoops, scissors clip) taught the views and the tickets.
Momo (horns between curls, glasses) taught that a part can lie over *and* under another one. Toba (a turtleneck, a braid over the shoulder)
taught what a collar does to a neck. Ren (a hood that stands behind the neck) broke the neck twice. Marisol (a headscarf between two masses of
curls) showed that the loop judged its pictures wrongly. If yours breaks something new: the gates say where, and the place is usually an
assumption in `finish.py` or `rig.py`, not a bad picture.
