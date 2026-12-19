# The method

One picture in, a rigged upper body out, with as few round trips as possible. The order of the work, and why each step is the
way it is. The numbers are from our own runs (README "Proof").

## 1. One master

The reference can be any picture: a tilted head, a hand on the cheek, a whole scene. The painter (an image model that edits
pictures) first redraws the character once: from the front, upright, calm, arms down, on flat grey. Everything after this is
measured against that picture, so **this is the one place where somebody should look hard**: is it still her? Does she keep
her attitude? Nothing later can repair a wrong master, and everything later is automatic.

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

Two rules came out of it: **painters understand whole, natural pictures better than masks**, and **a ticket needs a place and
an amount**, not a complaint.

## 4. Gates, tickets, and a loop

Every cel goes through gates (GATES.md). A gate that fails writes the ticket itself, with the place in percent of the picture,
and `kirie fix` sends it back to the painter, keeps the better of the two pictures, and stops when nothing fails. A surface
nobody sees at rest (the inner back hair) is drawn in code if the painter does not manage.

## 5. One pose function

Where a point goes when she turns, tilts, breathes, blinks or speaks is one function (`kirie/pose.py`). Every keyform of the
model is that function sampled at the model's keys. A turn is the turn of a solid: every point has a depth, is rotated, and is
looked at from the front again; the outline of the jaw has its own depth so that the far cheek comes round and the chin leads.

The landmarks are **measured on the cels**. They are separate drawings, so where the eye opening, the lid line, the iris or
the jaw is takes arithmetic, not a detector.

## 6. Judge the exported file

The gates on motion load the exported `.moc3` and look at that, in the poses that break models. A preview can look right while
the file is wrong; we found published models whose irises cannot follow the gaze although their web demo does it.

## 7. Then a pair of eyes

A fresh reviewer (a person, or a model with good eyes that has not seen the work) gets the sheets and REVIEW.md. What it finds
goes back as a ticket, and, if it can be measured, becomes a gate.
