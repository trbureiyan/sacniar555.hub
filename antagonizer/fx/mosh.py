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
