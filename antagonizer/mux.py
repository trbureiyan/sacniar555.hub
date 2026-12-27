#!/usr/bin/env python3
"""Add the source's own ambient audio (same segments, same order) to a rendered video."""
import subprocess, sys
from render import CLIPS, SRC, FPS
clip, vid, out = sys.argv[1:4]
cfg = CLIPS[clip]
parts, labels = [], []
for k, (ss, dur) in enumerate(cfg["segments"]):
    parts.append(f"[0:a]atrim={ss}:{ss+dur},asetpts=PTS-STARTPTS,aresample=48000[a{k}]"); labels.append(f"[a{k}]")
total = sum(int(round(d * FPS)) for _, d in cfg["segments"]) / FPS
fc = ";".join(parts) + ";" + "".join(labels) + f"concat=n={len(labels)}:v=0:a=1,highpass=f=60,acompressor=threshold=-24dB:ratio=3,afade=t=in:d=0.75,afade=t=out:st={total-1.25:.2f}:d=1.25,atrim=0:{total:.3f}[aout]"
subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", SRC[clip], "-i", vid, "-filter_complex", fc,
                "-map", "1:v", "-map", "[aout]", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", out], check=True)
