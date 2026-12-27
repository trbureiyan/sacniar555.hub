"""Small, local corruptions: gray patches, shifted bands, stretched rows, frozen blocks."""
import numpy as np


def glitch_rects(f, rng, n=3, max_frac=(0.35, 0.18)):
    out = f.copy()
    H, W = f.shape[:2]
    rects = []
    for _ in range(n):
        w = int(rng.integers(max(8, W // 20), max(9, int(W * max_frac[0]))))
        h = int(rng.integers(max(4, H // 40), max(5, int(H * max_frac[1]))))
        x = int(rng.integers(0, W - w + 1)); y = int(rng.integers(0, H - h + 1))
        rects.append((x, y, w, h))
        reg = out[y:y + h, x:x + w]
        op = int(rng.integers(0, 5))
        if op == 0:     # flat gray slab (dead block)
            reg[:] = int(rng.integers(30, 90))
        elif op == 1:   # horizontal tear
            reg[:] = np.roll(reg, int(rng.integers(-w // 2 - 1, w // 2 + 2)) or 7, axis=1)
        elif op == 2:   # row stretch: repeat first row
            reg[:] = reg[:1].copy()
        elif op == 3:   # inverted
            reg[:] = 255 - reg
        else:           # vertical smear of a column
            reg[:] = reg[:, :1].copy() if w > 1 else reg
    return out, rects


def block_freeze(frame, prev, rng, block=16, frac=0.2):
    H, W = frame.shape[:2]
    by, bx = -(-H // block), -(-W // block)
    m = rng.random((by, bx)) < frac
    m = np.repeat(np.repeat(m, block, 0), block, 1)[:H, :W]
    out = frame.copy()
    out[m] = prev[m]
    return out
