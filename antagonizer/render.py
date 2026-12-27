#!/usr/bin/env python3
"""Render one stylised clip. usage: render.py <clip> [--preview N] [--out path]"""
import argparse, subprocess, sys, time, os
import numpy as np
from fx.director import Director
from fx.pipeline import ClipState, Look, render_frame

W, H, FPS = 1280, 720, 24
SRC = {"rio": "/mnt/project-files/MVI_8774_1.mp4",
       "fuego": "/mnt/user-data/uploads/86d40641-MVI_8170_1.mp4",
       "finca": "/mnt/project-files/MVI_7872_1.mp4"}

CLIPS = {
    "rio": dict(seed=11, gains=[1.0, 1.0, 0.85, 0.6, 0.6], segments=[(0.0, 9.0), (9.0, 7.0), (16.0, 6.0), (22.0, 6.5), (28.4, 8.0)],
                look=Look(contrast=1.7, black=0.1, gain=1.1, tint=(0.9, 1.0, 1.12), vec_levels=5),
                dir=dict(mosh_rate=1.1, vec_rate=1.0, glitch_rate=1.0)),
    "fuego": dict(seed=23, crop="2700:1519:700:600", segments=[(0.0, 3.0), (14.0, 6.0), (20.0, 6.0), (26.0, 6.0), (32.0, 6.0), (38.0, 7.0)],
                  look=Look(contrast=1.45, black=0.06, gamma=1.0, gain=1.15, tint=(1.0, 0.94, 0.88), accent=0.85, box_val=240, vec_levels=6),
                  dir=dict(mosh_rate=1.0, vec_rate=1.3, glitch_rate=1.0)),
    "finca": dict(seed=37, gains=[1.0, 1.0, 1.1, 1.1, 1.0, 1.0, 1.15, 1.35, 1.05], gammas=[1.7, 1.75, 1.4, 1.4, 1.75, 1.75, 1.45, 1.15, 1.3], segments=[(78, 4.0), (90, 4.5), (129, 5.0), (143, 4.0), (158, 4.0), (222, 4.0), (266, 5.0), (296, 5.0), (326, 4.0)],
                  look=Look(contrast=1.55, black=0.1, gamma=1.75, gain=0.92, tint=(1.0, 1.0, 1.0), vec_levels=5, vignette=0.45),
                  dir=dict(mosh_rate=1.2, vec_rate=1.0, glitch_rate=1.1)),
}


def decode(src, ss, dur, crop=None):
    cmd = ["ffmpeg", "-v", "error", "-ss", str(ss), "-t", str(dur), "-i", src,
           "-vf", (f"crop={crop}," if crop else "") + f"fps={FPS},scale={W}:{H}:flags=bilinear,format=rgb24", "-f", "rawvideo", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    n = W * H * 3
    while True:
        b = p.stdout.read(n)
        if len(b) < n:
            break
        yield np.frombuffer(b, np.uint8).reshape(H, W, 3)
    p.stdout.close(); p.wait()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip"); ap.add_argument("--preview", type=int, default=0)
    ap.add_argument("--stride", type=int, default=12); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = CLIPS[a.clip]
    nfr = [int(round(d * FPS)) for _, d in cfg["segments"]]
    cuts = list(np.cumsum(nfr)[:-1]); total = sum(nfr)
    d = Director(cfg["seed"], total, FPS, cuts=cuts, **cfg["dir"])
    st = ClipState(W, H, cfg["seed"], cfg["look"])
    enc = None
    if not a.preview:
        out = a.out or f"/tmp/w/out/{a.clip}_video.mp4"
        os.makedirs(os.path.dirname(out), exist_ok=True)
        enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                                "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "16", "-preset", "medium",
                                "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    i = 0; t0 = time.time()
    limit = a.preview or total
    from dataclasses import replace
    gains = cfg.get("gains"); gammas = cfg.get("gammas")
    for si, (ss, dur) in enumerate(cfg["segments"]):
        if gains:
            st.look = replace(cfg["look"], gain=cfg["look"].gain * gains[si], gamma=gammas[si] if gammas else cfg["look"].gamma)
        for fr in decode(SRC[a.clip], ss, dur, cfg.get("crop")):
            if i >= limit:
                break
            o = render_frame(fr, st, d.at(i), i)
            if enc:
                enc.stdin.write(o.tobytes())
            elif i % a.stride == 0:
                from PIL import Image
                os.makedirs("/tmp/w/prev", exist_ok=True)
                Image.fromarray(o).save(f"/tmp/w/prev/{a.clip}_{i:05d}.png")
            i += 1
            if i % 120 == 0:
                print(f"{a.clip} {i}/{total} {time.time()-t0:.0f}s", flush=True)
        if i >= limit:
            break
    if enc:
        enc.stdin.close(); enc.wait()
    print("done", i, "frames", f"{time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
