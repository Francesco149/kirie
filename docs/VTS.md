# Using the model

**Ready-made.** `kirie vts NAME...` packs one or more models for VTube Studio into `runs/_vts/kirie-vts.zip`: a folder each to copy, with the tracking mapped, expressions on Alt+1 to Alt+7, an icon, and a page that says where it goes and what to look at. The rest of this page is the same by hand.

`runs/NAME/model/export/` is a complete Live2D-compatible model folder: `.moc3` (version 4.2), textures, `.model3.json`, physics, seven expressions, display names.
Poses of the arms and hands to change (docs/CAST.md) are expressions too, `pose_NAME` and `hand_r_NAME`: `kirie vts` puts them on the keys after the faces, Alt+8, Alt+9, Alt+0, then Alt+Q and on. The fade of the expression is the movement, 0.45 seconds: longer looks slow, shorter hides more. One hand cannot be seen changing while its arm hangs.
VTube Studio's hand tracking is mapped to `ParamArmRX`, `ParamArmRY` (and `L`): while a pose is up the tracked hand leads hers. (Mapped by the documented names and ranges; not yet tried with a camera.)
A character with a `[rest]` in her file opens with that face. VTube Studio's tracking writes over it, so `kirie vts` packs it as an eighth expression, `rest`, on Alt+8: leave it on.

**VTube Studio.** Copy the folder into `VTube Studio_Data/StreamingAssets/Live2DModels/`, pick the model, accept *Auto Setup*. The parameters have the standard
names, so tracking is mapped by itself: head X/Y/Z, body X/Y/Z, eyes open, eye smile, gaze, brows (height, angle, form), mouth open and form, cheek, breath.
Then, in the model's settings:

- *Eyes half open when yours are open*: that is the input range, not the model. Narrow the input of EyeOpenLeft/Right until open reads 1.
- Make a hotkey for each expression (`happy`, `smile`, `angry`, `sad`, `smug`, `blush`, `wink`).
- Physics strength 50 is what it was made for. Hair that should swing more: 60 to 70.

**In the browser.** `kirie view NAME`: pointer, camera (tracking runs in the page), microphone, green background for OBS.

**By hand.** `runs/NAME/model/NAME.mochi` is the editable project: open it in [Mochi Maker](https://github.com/waifucave/Mochi-Maker). `kirie psd NAME` writes
the cels as a layered PSD for an artist or for rigging in another program.

What it does not have: hands in other poses than those that are drawn, tracked fingers, outfit switches, a tongue that comes out. An upper body has no arms of its own and no legs; a whole figure has.
