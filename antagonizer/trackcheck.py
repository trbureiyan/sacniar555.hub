#!/usr/bin/env python3
"""Silhouettes as the renderer sees them, every 8th frame: trackcheck.py CLIP SHOT out.jpg"""
import sys
import numpy as np
from PIL import Image, ImageDraw
from render2 import CLIPS, Targets, decode, half
from fx.story import interp_box

clip = CLIPS[sys.argv[1]]
sh = [s for s in clip["shots"] if s["name"] == sys.argv[2]][0]
targets, tiles = Targets(), []
for i, frame in enumerate(decode(clip["src"], sh["start"], int(round((sh["end"] - sh["start"]) * 24)), clip.get("crop"))):
    t = sh["start"] + i / 24
    small = half(frame)
    over, mask = small.copy(), None
    for which, key, colour in (("main", "keys", (255, 0, 0)), ("side", "side", (0, 255, 0))):
        box = interp_box(sh.get(key, []), t)
        m = targets.get(which, box, small, sh, exclude=mask)
        if which == "main":
            mask = m
        if m is not None:
            over[m] = (small[m] * 0.45 + np.array(colour) * 0.55).astype(np.uint8)
    if i % 8 == 0:
        im = Image.fromarray(over).resize((480, 270))
        ImageDraw.Draw(im).text((5, 5), f"{t:.2f}", fill=(255, 255, 0))
        tiles.append(im)
sheet = Image.new("RGB", (480 * 4, 270 * ((len(tiles) + 3) // 4)))
for i, im in enumerate(tiles):
    sheet.paste(im, (480 * (i % 4), 270 * (i // 4)))
sheet.save(sys.argv[3], quality=88)
