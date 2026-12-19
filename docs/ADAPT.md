# Your own painter, your own agent

**The painter** is any image model that edits a picture. One function calls it: `paint(prompt, references, size, aspect, transparent)`
(`kirie/painter.py`). Pick or add one in `private/kirie.local.toml`:

```toml
default_painter = "mine"
max_credits_per_run = 60        # a run stops before it spends more (prices below)

[painter.mine]
kind = "gemini"                 # gemini | openai | higgsfield | command | manual
model = "nano-banana-3"
key_env = "GEMINI_API_KEY"      # the name of the variable, never the key
price = { "2k" = 0.12, "4k" = 0.24 }

[painter.comfy]                 # anything that can be started from a shell
kind = "command"
cmd = ["python", "my_comfy_client.py", "--prompt-file", "{prompt_file}", "--out", "{out}", "--seed", "{seed}", "{refs}"]
```

`manual` writes each prompt to the screen and waits for you to save the picture: a chat window is enough to run the whole thing once.

What a painter must be able to do, in order of importance:

1. **Stay in place.** The kept part comes back on the same pixels. Test it first: paint `body` and read `drift` (px on a 3500 px wide
   picture): below 1 is excellent, up to 3 passes, a model that reframes cannot be used.
2. **Draw what is hidden** instead of leaving a hole.
3. **Real transparency.** If yours has none, ask for a flat background in a colour the character does not have and turn that into alpha in
   your `command`; keep the soft edge, or you are back to rims.
4. 2K or more. The eyes are painted from a magnified tile, so the model's native size decides how sharp they are.

**The agent** needs a shell, eyes for pictures, and [AGENTS.md](../AGENTS.md). It writes one file and looks at two sets of pictures. If it
has no eyes, do those two looks yourself.

**The reviewer** is a command that gets a folder and prints a review: `[reviewer] cmd = ["my-agent", "--dir", "{dir}"]`. Use a model
that did not do the work, in a fresh session; it should be your best one at looking.

**Another rig backend**: `kirie/rig.py` describes meshes and warps as functions from parameter values to points; `kirie/model.py` turns
them into keyforms. Write that one file for your target and keep the rest.
