# Your own painter, your own agent

kirie is two jobs done by models and a lot of arithmetic in between. Both models can be exchanged. This page says what we used, what else fits, and how to tell whether yours is good enough.

None of the companies named here has anything to do with this project, paid for it or asked for it. Prices and names are of December 2026; they change.

## What works

| Job | What we used | Why this one | Through |
|---|---|---|---|
| **The painter**: every part, 40 to 60 pictures | Nano Banana 3 | keeps every line in its place (0.1 to 0.5 px on a 3500 px wide drawing), returns real transparency, draws what is hidden | OpenRouter, Google, Higgsfield |
| **The first drawing**: 1 to 4 pictures | GPT Image 2.6 (Sunburst) | keeps the artist's hand: heavy ink, palette, expression. Others smooth it into something sweeter | OpenRouter, OpenAI, Higgsfield |
| **The agent** that runs it all | Claude Opus 5.5 in Claude Code | wrote the code and directed every character here. Any agent with a shell and good eyes for pictures should do; we have not tried others | yours |
| **The second pair of eyes** (optional) | GPT-6.3 Astra | it did not do the work, so it sees what the agent no longer sees | yours |

**The simplest start is one [OpenRouter](https://openrouter.ai/keys) key**: it reaches both image models and you pay per picture. We measured 0.14 dollars for a large picture and 0.06 for a small one,
so 3 to 8 dollars for a character, mistakes included.

What has been tested how: all characters here were painted through Higgsfield. The OpenRouter way was tested with real pictures of both models and measured (lines off by 0.3 px, transparency right). Google and OpenAI directly follow
their documentation of December 2026 and have not been run by us: `kirie doctor --paint` tells you in a minute whether yours works.

## Setting it up

`kirie doctor` finds what is there. Keys go into `private/.env` or the environment:

```sh
OPENROUTER_API_KEY=...      # both image models
GEMINI_API_KEY=...          # Nano Banana 3 from Google
OPENAI_API_KEY=...          # GPT Image 2.6 from OpenAI, for the first drawing
```

A signed-in [Higgsfield CLI](https://higgsfield.ai) is found by itself. With none of them the whole thing can still be run through a chat window: `default_painter = "manual"` writes each request to the screen and waits for you to save the picture.

Your own settings go into `private/kirie.local.toml`. It is laid over [kirie.toml](../kirie.toml), which has every painter we know:

```toml
default_painter = "mine"        # paints the parts. "auto" takes the first usable one from [prefer]
master_painter = "openrouter-gpt"
max_dollars_per_run = 20        # a run stops before it spends more

[painter.mine]
kind = "openrouter"             # openrouter | gemini | openai | higgsfield | command | manual
model = "bytedance-seed/seedream-5-5"
key_env = "OPENROUTER_API_KEY"  # the name of the variable, never the key
unit = "$"
price = { "2k" = 0.04, "4k" = 0.08 }
alpha = true                    # false: the model cannot return transparency

[painter.comfy]                 # anything that can be started from a shell: a local model, your own script
kind = "command"
cmd = ["python", "my_comfy_client.py", "--prompt-file", "{prompt_file}", "--out", "{out}", "--seed", "{seed}", "{refs}"]
```

## Is another image model good enough?

`kirie doctor --paint --painter mine` buys two small pictures and measures the first three of these, in the order of their importance:

1. **Stay in place.** What is kept comes back on the same pixels. A drift below 1 px (on a 3500 px wide picture) is excellent, up to 3 passes. A model that reframes cannot be used at all.
2. **Real transparency.** If yours has none, ask for a flat background in a colour the character does not have and turn that into alpha in your own `command`; keep the soft edge, or you are back to rims.
3. **Closed, solid paint.** Not watery, no glow.
4. **Draw what is hidden** instead of leaving a hole: paint a `hair_back` and look.
5. 2K or more. The eyes are painted from a magnified tile, so the model's native size decides how sharp they are.

## Another agent

It needs a shell, eyes for pictures, and [AGENTS.md](../AGENTS.md) (`CLAUDE.md` and `GEMINI.md` point there). It writes one file and looks at two sets of pictures. If it has no eyes, do those two looks yourself.
A weaker model can run it too: the gates, not the agent, decide what is wrong. What it needs taste for is the first drawing and the character file.

## Another reviewer

A command that gets a folder and prints a review: `[reviewer] cmd = ["my-agent", "--dir", "{dir}"]`. Use a model that did not do the work, in a fresh session; it should be your best one at looking.

## Another rig format

`kirie/rig.py` describes meshes and warps as functions from parameter values to points; `kirie/model.py` turns them into keyforms. Write that one file for your target and keep the rest.
