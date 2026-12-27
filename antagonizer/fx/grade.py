"""Grading: crushed-black, high-contrast monochrome look + grain / vignette / fades."""
import numpy as np


def _curve_lut(contrast, black, gamma, gain):
    x = np.arange(256, dtype=np.float32) / 255.0
    x = np.clip(x * gain, 0, 1) ** gamma
    x = np.clip((x - black) / max(1e-3, 1 - black), 0, 1)       # crush blacks
    x = (x - 0.5) * contrast + 0.5                               # contrast around mid (unclipped)
    x = np.where(x > 0.72, 0.72 + 0.2 * np.tanh((x - 0.72) / 0.2), x)   # soft shoulder keeps highlight detail
    x = np.clip(x, 0, 0.92)
    x = np.where(np.arange(256) < black * 255 * 0.6, 0, x)       # hard floor
    return (x * 255 + 0.5).astype(np.uint8)


def grade_mono(frame, contrast=1.6, black=0.12, gamma=0.9, gain=1.0,
               tint=(1.0, 1.0, 1.0), accent=0.0):
    """RGB uint8 -> graded RGB uint8. accent keeps a fraction of the original colour."""
    lut = _curve_lut(contrast, black, gamma, gain)
    luma = ((frame[..., 0].astype(np.uint16) * 77 + frame[..., 1].astype(np.uint16) * 150
             + frame[..., 2].astype(np.uint16) * 29) >> 8).astype(np.uint8)
    g = lut[luma]
    out = np.empty(frame.shape, np.uint8)
    for c in range(3):
        t = tint[c]
        out[..., c] = g if t == 1.0 else np.clip(g.astype(np.float32) * t, 0, 255).astype(np.uint8)
    if accent > 0:
        col = np.empty(frame.shape, np.uint8)
        for c in range(3):
            col[..., c] = lut[frame[..., c]]
        a = np.uint16(int(accent * 256))
        out = ((out.astype(np.uint16) * (256 - a) + col.astype(np.uint16) * a) >> 8).astype(np.uint8)
    return out


_vig_cache = {}


def vignette_mask(h, w, strength=0.6):
    key = (h, w, round(strength, 3))
    if key not in _vig_cache:
        y = (np.linspace(-1, 1, h, dtype=np.float32))[:, None]
        x = (np.linspace(-1, 1, w, dtype=np.float32))[None, :]
        r2 = (x * x * 0.9 + y * y * 1.1) / 2.0
        _vig_cache[key] = np.clip(1.0 - strength * r2 ** 1.3 * 2.2, 0.0, 1.0).astype(np.float32)
    return _vig_cache[key]


def apply_vignette(frame, strength=0.6):
    m = (vignette_mask(frame.shape[0], frame.shape[1], strength) * 256).astype(np.uint16)
    return ((frame.astype(np.uint16) * m[..., None]) >> 8).astype(np.uint8)


def add_grain(frame, rng, amount=8):
    h, w = frame.shape[:2]
    # luma grain generated at half res, upsampled by repetition (film-like clumps)
    n = rng.integers(-amount, amount + 1, size=(h // 2 + 1, w // 2 + 1), dtype=np.int16)
    n = np.repeat(np.repeat(n, 2, 0), 2, 1)[:h, :w]
    return np.clip(frame.astype(np.int16) + n[..., None], 0, 255).astype(np.uint8)


def fade_to(frame, k):
    """k=1 identity, k=0 black."""
    if k >= 1.0:
        return frame
    if k <= 0.0:
        return np.zeros_like(frame)
    return (frame.astype(np.uint16) * int(k * 256) >> 8).astype(np.uint8)
