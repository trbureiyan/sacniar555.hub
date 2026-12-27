#!/usr/bin/env python3
"""V2 audio: the source's own ambience for exactly the shots on screen.  usage: mux2.py CLIP video.mp4 out.mp4"""
import subprocess
import sys
from render2 import CLIPS, FPS

clip, video, out = sys.argv[1:4]
cfg = CLIPS[clip]
parts, labels, total = [], [], 0.0
for k, sh in enumerate(cfg["shots"]):
    dur = int(round((sh["end"] - sh["start"]) * FPS)) / FPS
    total += dur
    parts.append(f"[0:a]atrim={sh['start']}:{sh['start'] + dur},asetpts=PTS-STARTPTS,aresample=48000,"
                 f"afade=t=in:d=0.04,afade=t=out:st={dur - 0.04:.3f}:d=0.04[a{k}]")
    labels.append(f"[a{k}]")
graph = (";".join(parts) + ";" + "".join(labels) + f"concat=n={len(labels)}:v=0:a=1,highpass=f=60,"
         f"acompressor=threshold=-24dB:ratio=3,afade=t=in:d=0.75,afade=t=out:st={total - 1.25:.2f}:d=1.25[aout]")
subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", cfg["src"], "-i", video, "-filter_complex", graph,
                "-map", "1:v", "-map", "[aout]", "-c:v", "libx264", "-crf", "21", "-preset", "medium", "-tune", "grain",
                "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-shortest", out],
               check=True)
