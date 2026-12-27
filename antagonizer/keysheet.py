#!/usr/bin/env python3
"""Stills with a coordinate grid (640x360 space) used to mark each shot's target by hand."""
import subprocess, sys
import numpy as np
from PIL import Image, ImageDraw


def frame(src, t, W=640, H=360):
    b = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(t), "-i", src, "-frames:v", "1", "-vf",
                        f"scale={W}:{H},format=rgb24", "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
    return Image.fromarray(np.frombuffer(b, np.uint8).reshape(H, W, 3))


if __name__ == "__main__":
    src, out, times = sys.argv[1], sys.argv[2], [float(x) for x in sys.argv[3].split(",")]
    S = Image.new("RGB", (640 * 3, 360 * -(-len(times) // 3)))
    for k, t in enumerate(times):
        im = frame(src, t); d = ImageDraw.Draw(im)
        for x in range(0, 640, 80):
            d.line([(x, 0), (x, 360)], fill=(0, 255, 255)); d.text((x + 2, 2), str(x), fill=(0, 255, 255))
        for y in range(0, 360, 60):
            d.line([(0, y), (640, y)], fill=(0, 255, 255)); d.text((2, y + 2), str(y), fill=(0, 255, 255))
        d.rectangle([250, 340, 400, 359], fill=(0, 0, 0)); d.text((256, 344), f"t={t}", fill=(255, 255, 0))
        S.paste(im, ((k % 3) * 640, (k // 3) * 360))
    S.save(out, quality=90)
