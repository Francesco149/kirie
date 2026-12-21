# What goes wrong with a drawing that moves

Where this list comes from: nineteen figures of a game that were first cut out of finished drawings and rigged, then repaired
by hand over five rounds, each round starting from what a person saw while playing. Those notes, sorted by cause. Most of the
work was not rigging. It was mending pictures that had been **cut** instead of **drawn**.

| # | What people saw | Cause | What kirie does |
|---|---|---|---|
| 1 | White or coloured rim round the jaw, locks, ribbons, coat | the cel was cut out of a flat picture: its edge is mixed with the old background | no cel is cut; each is painted alone with real transparency |
| 2 | The old chin line or a bit of neck moves with the wrong part | leftovers of the neighbour in the cel | gate `double` (the same strokes in two cels) |
| 3 | A lock of hair moves a piece of the staff that crosses it | the crossing was never separated: both were in one cel | parts that cross are parts of their own (cast file); gate `double` |
| 4 | A wing has a hole shaped like the arm in front of it; a tail is notched by the record; the top of the hair is cut flat | nothing was ever painted under the cover, or the painter stopped at its edge | parts behind are painted from a *view* without the cover; gates `cut`, `hole`; `bare` sees it in motion |
| 5 | Ink outline missing where two parts meet ("the fist lost its line") | the line belonged to the other cel | every cel closes with its own ink; gates `cut`, `bare` |
| 6 | Small white patches inside bows, between locks, between fan ribs | enclosed background taken for paint | transparency comes from the painter, not from a key; gate `restack` compares every region with the master |
| 7 | Earrings slide over the cheek; a hat takes a piece of face along; hair moves with a small hat | an ornament tied to the wrong carrier, or two things in one cel | `rides` in the cast file gives an ornament the depth of what it sits on; ornaments that hang are parts of their own |
| 8 | A forearm stretches while the hand holds a hat | one end follows the head, the other the chest | keep hands off the head in the master; gate `stretch` |
| 9 | The fringe slides as one plate, the head "looks straight while moving its neck" | flat layers shifted against each other | one pose function turns every point by its depth; gate `turn` |
| 10 | A closed eye shows a sliver of white; the lid line floats; skin between lash and white | lid pictures swapped or squashed | lid line folded along measured curves, one lash at a time; gates `shut`, `lid`, `leak`, `ghost lash` |
| 11 | The neck ends in mid-air under a lifted chin | neck painted only as far as it showed | the neck runs on behind the head and follows it; gate `bare` |
| 12 | Hair stops dead, or whips like a spring | no physics, or physics at its limit | gate `physics`: moves, comes to rest, does not hang at its limit |

What no gate here sees, and a pair of eyes has to: whether the face still has the character's attitude, whether a repaint
changed a design detail that `restack` finds too small, and whether the motion is pretty. `kirie sheet` makes the pictures for
that; `docs/REVIEW.md` is the brief for a reviewer who has not seen the work.
