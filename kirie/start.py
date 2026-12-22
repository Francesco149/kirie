"""What a new character starts with: a character file to fill in, and the master under a grid, to read places off."""
import tomllib
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from .cast import ROOT

STARTER = """# The character file. Only what is different about {name} has to be said; docs/CAST.md explains every key, examples/*/cast.toml are finished ones.
# Places are shares of the master, 0 to 1 from the top left: read them off runs/{run}/grid.jpg (kirie grid {run}).
name = "{name}"
mouth = "plain"                      # plain, small, wide, cat, fang

# The parts that are always there, with the wording the painter gets (prompts/parts.toml): {parts}.
# Go over the master from back to front. Switch on, or add, what moves by itself or lies between two other things:

# [parts.hair_long]                  # long loose hair that hangs down behind the neck and shoulders
# without = "+, no ..."              # "+" adds to the standard wording, anything else replaces it

# [parts.earrings]                   # what hangs
# under = "head"
# part = "the two ..."
# without = "no ears, no head, no hair, no body"
# rides = "ear"
# swing = {{roots = [[0.40, 0.30], [0.60, 0.30]], amount = 14, rigid = true, length = 5}}

# [whole]                            # for a figure down to the shoes; it can be added later
# heads = 6.0
# build = "a ... year old adult, ..."
# wear = "Below the ...: ..."
"""


def starter(cast):
    f = cast.run / "cast.toml"
    if f.exists(): return
    P = tomllib.loads((ROOT / "prompts/parts.toml").read_text()); f.write_text(STARTER.format(name=cast.name.replace("_", " ").title(), run=cast.name, parts=", ".join(k for k, v in P.items() if not v.get("off")))); print(f"  {f}: the character file, to be filled in (docs/CAST.md)")


def grid(cast, picture=None):
    """a picture of the run under lines every 2 and every 10 percent -> runs/NAME/grid.jpg"""
    im = Image.open(cast.run / (picture or "master.png")).convert("RGB"); W = 1500; H = round(im.height * W / im.width); im = im.resize((W, H), Image.LANCZOS); o = Image.new("RGB", (W + 60, H + 34), (24, 18, 22)); d = ImageDraw.Draw(im, "RGBA"); font = ImageFont.load_default(20)
    for i in range(1, 50):
        big = i % 5 == 0; c = (225, 30, 60, 210) if big else (225, 30, 60, 60); d.line([(W * i / 50, 0), (W * i / 50, H)], fill=c, width=2 if big else 1); d.line([(0, H * i / 50), (W, H * i / 50)], fill=(20, 80, 230, 210) if big else (20, 80, 230, 60), width=2 if big else 1)
    o.paste(im, (60, 34)); d = ImageDraw.Draw(o)
    for i in range(0, 11): d.text((60 + W * i / 10 - (0 if i == 0 else 34 if i == 10 else 16), 6), f".{i}0" if i < 10 else "1.0", fill=(255, 130, 145), font=font); d.text((12, 34 + H * i / 10 - (0 if i == 0 else 24 if i == 10 else 12)), f".{i}0" if i < 10 else "1.0", fill=(140, 175, 255), font=font)
    f = cast.run / "grid.jpg"; o.save(f, quality=90); print(f"  {f}"); return f
