"""Simulated datamosh: block motion vectors from the *new* footage push the *old* picture around.

Real datamosh happens when a codec keeps predicting from a stale reference frame (no keyframe).
We reproduce the same mechanism explicitly: out[t] = warp(out[t-1], motion(src[t-1] -> src[t])).
"""
import numpy as np


def estimate_motion(prev, cur, block=8, search=6, lam=1.0):
    """Exhaustive block matching on uint8 gray images. cur[y,x] ~= prev[y+dy, x+dx].
    Returns (mvx, mvy) int16 arrays of shape (H//block, W//block)."""
    H, W = cur.shape
    by, bx = H // block, W // block
    c = cur[:by * block, :bx * block].astype(np.int16)
    P = np.pad(prev[:by * block, :bx * block].astype(np.int16), search, mode="edge")
    best = np.full((by, bx), np.inf, np.float32)
    mvx = np.zeros((by, bx), np.int16); mvy = np.zeros((by, bx), np.int16)
    for dy in range(-search, search + 1):
        for dx in range(-search, search + 1):
            sh = P[search + dy:search + dy + by * block, search + dx:search + dx + bx * block]
            sad = np.abs(c - sh).reshape(by, block, bx, block).sum((1, 3)).astype(np.float32)
            sad += lam * (abs(dx) + abs(dy)) * block   # prefer small motion on ties / flat areas
            m = sad < best
            best[m] = sad[m]; mvx[m] = dx; mvy[m] = dy
    return mvx, mvy


def warp_by_motion(img, mvx, mvy, block):
    """out[y,x] = img[y+dy, x+dx] with per-block integer vectors (edge-clamped)."""
    H, W = img.shape[:2]
    by, bx = mvx.shape
    full_x = np.repeat(np.repeat(mvx, block, 0), block, 1)
    full_y = np.repeat(np.repeat(mvy, block, 0), block, 1)
    full_x = np.pad(full_x, ((0, max(0, H - full_x.shape[0])), (0, max(0, W - full_x.shape[1]))), mode="edge")[:H, :W]
    full_y = np.pad(full_y, ((0, max(0, H - full_y.shape[0])), (0, max(0, W - full_y.shape[1]))), mode="edge")[:H, :W]
    yy = np.clip(np.arange(H)[:, None] + full_y, 0, H - 1)
    xx = np.clip(np.arange(W)[None, :] + full_x, 0, W - 1)
    return img[yy, xx]


class Datamosh:
    def __init__(self, block=8, search=6, residual=0.0, gain=1.0):
        self.block, self.search, self.residual, self.gain = block, search, residual, gain
        self.prev_out = None
        self.prev_gray = None      # previous *source* gray while in a mosh run
        self.last_mv = None

    def step(self, frame, gray_small, active, residual=None, gain=None, hold_motion=False):
        residual = self.residual if residual is None else residual
        gain = self.gain if gain is None else gain
        if not active or self.prev_out is None:
            out = frame
            self.prev_gray = None
            self.last_mv = None
        else:
            scale = max(1, frame.shape[0] // gray_small.shape[0])
            if hold_motion and self.last_mv is not None:
                mvx, mvy = self.last_mv
            elif self.prev_gray is None:
                by, bx = gray_small.shape[0] // self.block, gray_small.shape[1] // self.block
                mvx = np.zeros((by, bx), np.int16); mvy = np.zeros((by, bx), np.int16)
            else:
                mvx, mvy = estimate_motion(self.prev_gray, gray_small, self.block, self.search)
            self.last_mv = (mvx, mvy)
            k = gain * scale
            wx = np.rint(mvx * k).astype(np.int16); wy = np.rint(mvy * k).astype(np.int16)
            out = warp_by_motion(self.prev_out, wx, wy, self.block * scale)
            if residual > 0:
                r = int(residual * 256)
                out = ((out.astype(np.uint16) * (256 - r) + frame.astype(np.uint16) * r) >> 8).astype(np.uint8)
            self.prev_gray = gray_small
        if not active:
            self.prev_gray = None
        self.prev_out = out
        return out


def residual_mosh(prev_out, prev_src, cur, mvx, mvy, block, res_gain=1.0):
    """What a decoder does with a P-frame on the wrong reference: warp(wrong) + residual.
    residual = cur - warp(right reference). With prev_out == prev_src this returns cur exactly."""
    base = warp_by_motion(prev_out, mvx, mvy, block).astype(np.int16)
    if res_gain:
        res = cur.astype(np.int16) - warp_by_motion(prev_src, mvx, mvy, block)
        base += res if res_gain == 1.0 else (res * res_gain).astype(np.int16)
    return np.clip(base, 0, 255).astype(np.uint8)


def heal_mask(H, W, centre, progress, block=16, seed=5):
    """Blocks already refreshed: grows outward from centre=(x,y) with ragged macroblock edges."""
    by, bx = -(-H // block), -(-W // block)
    yy, xx = np.mgrid[:by, :bx]
    d = np.hypot((xx + 0.5) * block - centre[0], (yy + 0.5) * block - centre[1])
    d = d / d.max() * 0.75 + np.random.default_rng(seed).random((by, bx)) * 0.25
    m = d < progress * (d.max() + 1e-6) if progress < 1 else np.ones((by, bx), bool)
    return np.repeat(np.repeat(m, block, 0), block, 1)[:H, :W]


def dead_frame(cur, prev, mvx, mvy, block, base=90):
    """The grey 'lost reference' frame: flat base plus the residual only."""
    res = cur.astype(np.int16) - warp_by_motion(prev, mvx, mvy, block)
    return np.clip(base + res, 0, 255).astype(np.uint8)


class Mosh2:
    """Narrative mosh: 'carry' (dropped keyframe at a cut), 'bloom' (only where the subject moves),
    'dead' (grey residual frame), 'off'."""

    def __init__(self, block=8, search=6):
        self.block, self.search = block, search
        self.prev_out = self.prev_src = self.prev_gray = None
        self.mode = "off"

    def step(self, cur, gray, mode, centre=None, progress=0.0, region=None, gain=1.0, res_gain=1.0):
        out = cur
        if mode != "off" and self.prev_out is not None:
            scale = max(1, cur.shape[0] // gray.shape[0])
            by, bx = gray.shape[0] // self.block, gray.shape[1] // self.block
            mvx, mvy = estimate_motion(self.prev_gray, gray, self.block, self.search)
            # across a hard cut the vectors are noise; calm them so the old picture stays readable
            if np.abs(gray.astype(np.int16) - self.prev_gray).mean() > 40:
                mvx, mvy = np.zeros((by, bx), np.int16), np.zeros((by, bx), np.int16)
            wx = np.rint(mvx * gain * scale).astype(np.int16); wy = np.rint(mvy * gain * scale).astype(np.int16)
            b = self.block * scale
            if mode == "carry":
                if self.mode != "carry":      # the keyframe is "dropped": hold the old picture
                    out = self.prev_out.copy()
                else:
                    out = residual_mosh(self.prev_out, self.prev_src, cur, wx, wy, b, res_gain)
                m = heal_mask(cur.shape[0], cur.shape[1], centre or (cur.shape[1] / 2, cur.shape[0] / 2), progress, b)
                out[m] = cur[m]
            elif mode == "bloom":
                smear = residual_mosh(self.prev_out, self.prev_src, cur, wx, wy, b, res_gain)
                out = cur.copy()
                out[region] = smear[region]
            elif mode == "dead":
                out = dead_frame(cur, self.prev_src, wx, wy, b)
        self.prev_out, self.prev_src, self.prev_gray = out, cur, gray
        self.mode = mode
        return out
