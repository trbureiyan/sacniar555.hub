#!/usr/bin/env python3
"""V2: scripted, motion-bound render.  usage: render2.py finca|rio|fuego [--out F | --stills DIR --every N] [--only shot,shot]"""
import argparse, os, subprocess, time
from collections import deque
import numpy as np
from PIL import Image
from fx.grade import grade_mono, apply_vignette, add_grain, fade_to
from fx.hud import Hud, Census, Dossier
from fx.mosh import Mosh2
from fx.segment import subject_mask, bright_blob, _largest
from fx.story import interp_box, phase as shot_phase
from fx.track import global_shift
import shots

W, H, FPS = 1280, 720, 24
CLIPS = {"finca": shots.FINCA, "rio": shots.RIO, "fuego": shots.FUEGO}


def decode(src, ss, n, crop=None):
    vf = (f"crop={crop}," if crop else "") + f"fps={FPS},scale={W}:{H}:flags=bilinear,format=rgb24"
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-ss", str(ss), "-i", src, "-vf", vf, "-frames:v", str(n),
                          "-f", "rawvideo", "-"], stdout=subprocess.PIPE)
    size = W * H * 3
    for _ in range(n):
        b = p.stdout.read(size)
        if len(b) < size:
            break
        yield np.frombuffer(b, np.uint8).reshape(H, W, 3)
    p.stdout.close(); p.wait()


def half(frame):
    a = frame.astype(np.uint16)
    return ((a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2]) >> 2).astype(np.uint8)


def luma(a):
    return ((a[..., 0].astype(np.uint16) * 77 + a[..., 1].astype(np.uint16) * 150
             + a[..., 2].astype(np.uint16) * 29) >> 8).astype(np.uint8)


def flame_mask(gray, region=(0, 0, 640, 360), thresh=150):
    """Fire shot: the subject is whatever burns brightest inside the region the story points at."""
    x, y, w, h = region
    window = np.zeros(gray.shape, bool)
    window[y:y + h, x:x + w] = True
    small = (gray[::2, ::2] >= thresh) & window[::2, ::2]
    if small.sum() < 30:
        return None
    big = _largest(small)
    return np.asarray(Image.fromarray((big * 255).astype(np.uint8)).resize((640, 360), Image.NEAREST)) > 127


# seconds into the shot, what it claims to see, where it looks, how bright that thing is
ALL = (0, 0, 640, 360)
FORMS = [(0.0, "?", ALL, 150), (6.6, "FUEGO", ALL, 150), (11.0, "AVE", (150, 0, 300, 175), 170),
         (15.5, "CUERNOS", (270, 0, 180, 115), 190), (20.5, "FLOR", (100, 85, 200, 150), 130),
         (25.0, "PEZ", (240, 130, 115, 110), 175), (29.5, "FUEGO", ALL, 150)]
FOCUS = 5.6      # seconds into the fire shot at which the lens finds the flame
LOOK = 0.9       # how long it takes to settle on a new form


def not_water(subject, horizon=0):
    """What the census must not tag: the bank and sky above the waterline, and the anchor rock."""
    block = np.zeros((360, 640), bool)
    block[:horizon] = True
    if subject is not None:
        block |= subject
    return block


class Targets:
    """Silhouettes per target. Pale birds are found by their own whiteness near where they were last,
    so the drawing follows the animal rather than the interpolation of my hand-made keys."""

    def __init__(self):
        self.prior = {}

    def get(self, which, box, small, sh, exclude=None):
        if box is None:
            self.prior.pop(which, None)
            return None
        x, y, w, h = box
        if "white" in sh:
            if which in self.prior:
                px, py = self.prior[which]
                x = 0.6 * px + 0.4 * (x + w / 2) - w / 2
                y = 0.6 * py + 0.4 * (y + h / 2) - h / 2
            pale = small.min(-1)                       # whiteness: low for red soil, high for feathers
            if exclude is not None:
                pale = np.where(exclude, 0, pale).astype(np.uint8)
            mask = bright_blob(pale, (x, y, w, h), thresh=sh["white"])
            if mask is not None:
                ys, xs = np.nonzero(mask)
                self.prior[which] = (float(xs.mean()), float(ys.mean()))
                return mask
            self.prior.pop(which, None)
        return subject_mask(small, box, reach=sh.get("reach", 0.66))


class Director:
    """Decides the codec accidents from what is happening in the shot."""

    def __init__(self, clip):
        self.clip = clip
        self.bloom = 0
        self.carry = (0, 1)
        self.cool = 0

    def cut(self, index):
        self.bloom, self.cool = 0, 20
        self.carry = (30, 30) if index else (0, 1)

    def hold(self, frames):
        self.carry = (frames, frames)
        self.cool = frames + 12

    def mode(self, index, i, speed, shake, phase_name):
        """-> (mosh mode, heal progress)."""
        self.cool = max(0, self.cool - 1)
        left, total = self.carry
        if left > 0:
            self.carry = (left - 1, total)
            done = 1 - left / total
            if index % 2 == 1 and total == 30 and i < 2:
                return "dead", 0.0
            return "carry", float(np.clip((done - 0.2) / 0.8, 0, 1) ** 1.3)
        if self.bloom > 0:
            self.bloom -= 1
            return "bloom", 0.0
        if self.cool == 0 and phase_name in ("track", "break"):
            if speed > 7.0:
                self.bloom, self.cool = 14, 48
                return "bloom", 0.0
            if shake > 26:
                self.carry, self.cool = (8, 8), 40
                return "carry", 0.0
        return "off", 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip", choices=sorted(CLIPS))
    ap.add_argument("--stills", help="write PNG stills to this folder instead of a video")
    ap.add_argument("--every", type=int, default=12, help="one still every N frames")
    ap.add_argument("--out", help="video path (silent; add sound with mux2.py)"); ap.add_argument("--only", help="comma separated shot names (preview)")
    a = ap.parse_args()
    clip = CLIPS[a.clip]
    todo = [s for s in clip["shots"] if not a.only or s["name"] in a.only.split(",")]
    lengths = [int(round((s["end"] - s["start"]) * FPS)) for s in todo]
    total = sum(lengths)
    hud = Hud(7, word=todo[0]["word"], sparks=0.45 if a.clip == "fuego" else 0.0)
    census = Census(9) if a.clip == "rio" else None
    mosh, director = Mosh2(block=8, search=7), Director(a.clip)
    past, last_drawn = deque(maxlen=36), None
    rng = np.random.default_rng(3)
    enc = None
    if not a.stills:
        out_path = a.out or f"/tmp/w/out2/{a.clip}_video.mp4"
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                                "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "18", "-preset", "medium",
                                "-tune", "grain", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out_path],
                               stdin=subprocess.PIPE)
    else:
        os.makedirs(a.stills, exist_ok=True)
    targets = Targets()
    dossier = Dossier()
    n, t0 = 0, time.time()
    for si, (sh, length) in enumerate(zip(todo, lengths)):
        index = clip["shots"].index(sh)
        prev_gray = None
        targets.prior.clear()
        if census:
            census.reset()
        for i, frame in enumerate(decode(clip["src"], sh["start"], length, clip.get("crop"))):
            t = sh["start"] + i / FPS
            small = half(frame)
            gray = luma(small)
            new = i == 0 and si > 0
            if i == 0:
                director.cut(index if si else 0)
                hud.rename(sh["word"])
                if new and last_drawn is not None:
                    mosh.prev_out = last_drawn            # the old annotations melt with the old picture
            side = side_mask = None
            if a.clip == "fuego":
                rel = t - sh["start"]
                at, word, look_at, level_min = [f for f in FORMS if rel >= f[0]][-1]
                if word != hud.word:
                    hud.rename(word)
                    if rel > FOCUS + 2 and len(past) == past.maxlen:
                        mosh.prev_out, mosh.mode = past[0], "off"   # remember the previous shape
                        director.hold(22)
                mask = flame_mask(gray, look_at, level_min) if rel >= FOCUS else None
                box = (0, 0, 1, 1) if mask is not None else None
                since = rel - max(at, FOCUS)
                if rel < FOCUS:
                    ph = ("search", 0.0)
                elif mask is None:
                    ph = ("lost", 0.5)
                elif since < LOOK:
                    ph = ("acquire", since / LOOK)
                else:
                    ph = ("track", 1.0)
            else:
                box = interp_box(sh["keys"], t)
                mask = targets.get("main", box, small, sh)
                ph = shot_phase(sh["keys"], t, sh["end"])
                side = interp_box(sh["side"], t)
                side_mask = targets.get("side", side, small, sh, exclude=mask)
                if "relabel" in sh and t >= sh["relabel"][0]:
                    hud.rename(sh["relabel"][1])
            graded = grade_mono(frame, contrast=1.5, black=0.09, gamma=sh["gamma"], gain=sh["gain"],
                                tint=(0.9, 1.0, 1.12) if a.clip == "rio" else
                                (1.0, 0.94, 0.88) if a.clip == "fuego" else (1.0, 1.0, 1.0),
                                accent=0.85 if a.clip == "fuego" else 0.0)
            shake = 0.0
            if prev_gray is not None:
                gx, gy = global_shift(prev_gray, gray)
                shake = abs(gx) + abs(gy)
            prev_gray = gray
            mode, heal = director.mode(index, i, hud.speed, shake, ph[0])
            centre = None
            if box is not None and mask is not None and mask.any():
                ys, xs = np.nonzero(mask)
                centre = (float(xs.mean()) * 2, float(ys.mean()) * 2)
            region = None
            if mode == "bloom":
                if mask is None:
                    mode = "off"
                else:
                    cells = mask.reshape(45, 8, 80, 8).any((1, 3))
                    p = np.pad(cells, 2)
                    grown = np.zeros_like(cells)
                    for dy in range(5):
                        for dx in range(5):
                            grown |= p[dy:dy + 45, dx:dx + 80]
                    region = np.repeat(np.repeat(grown, 16, 0), 16, 1)
            mgray = luma(half(graded))
            img = mosh.step(graded, mgray, mode, centre=centre, progress=heal, region=region,
                            gain=1.6 if mode == "bloom" else 1.0, res_gain=0.2 if mode == "bloom" else 1.0)
            past.append(graded)
            level = {"off": 0.0, "bloom": 0.45, "dead": 1.0, "carry": 1.0 - heal}[mode]
            hud.update(gray, box=box, mask=mask, phase=ph, new_shot=new, mosh=level, side=side, side_mask=side_mask)
            out = apply_vignette(img, 0.45)
            out = add_grain(out, rng, 6)
            if census:
                block = not_water(mask, sh.get("horizon", 0))
                frac = n / max(1, total)
                census.update(gray, block, rate=0.25 + 3.0 * frac ** 1.6)
                out = census.draw(out, final=n > total - 84)
            if a.clip == "fuego":
                if mask is not None and hud.locked == 30 and hud.word != "?":
                    dossier.add((si, word, at), graded, mask, f"{len(dossier.filed) + 1:03d} {word}")
            elif a.clip == "finca":
                if mask is not None and mode == "off" and hud.locked > 30:
                    dossier.add((si, "main"), graded, mask, f"{hud.main_id:03d} {hud.word}")
                if side_mask is not None and mode == "off" and hud.side is not None and hud.side[1] > 14:
                    dossier.add((si, "side"), graded, side_mask, f"{hud.side_id:03d} {hud.word}")
            out = dossier.draw(hud.draw(out))
            last_drawn = out
            out = fade_to(out, min(1.0, n / 14, max(0.0, (total - 1 - n) / 30)))
            if enc:
                enc.stdin.write(out.tobytes())
            elif n % a.every == 0:
                Image.fromarray(out).save(f"{a.stills}/{a.clip}_{n:05d}.png")
            n += 1
            if n % 120 == 0:
                print(f"{a.clip} {n}/{total} {time.time() - t0:.0f}s", flush=True)
    if enc:
        enc.stdin.close(); enc.wait()
    print("done", n, "frames", f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
