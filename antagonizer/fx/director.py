"""Deterministic 'spontaneous' event timeline: bursts of mosh, vector flashes, glitches, box density."""
from typing import NamedTuple
import numpy as np


class Params(NamedTuple):
    mosh: bool
    residual: float
    gain: float
    hold: bool
    vec: float
    glitch_n: int
    freeze: float
    density: int
    fade: float
    flash: bool


def _bursts(rng, n, mean_gap, len_lo, len_hi, min_gap, extra_starts=(), extra_len=(8, 28)):
    """Boolean mask + per-frame burst id. Bursts never touch closer than min_gap."""
    on = np.zeros(n, bool); bid = np.full(n, -1, int)
    spans = []

    def place(s, L):
        s, e = int(s), int(min(n, s + L))
        if s >= n or e - s < 1:
            return False
        for a, b in spans:
            if s < b + min_gap and e > a - min_gap:
                return False
        spans.append((s, e)); on[s:e] = True; bid[s:e] = len(spans) - 1
        return True

    for s in extra_starts:
        place(s, rng.integers(extra_len[0], extra_len[1] + 1))
    t = int(rng.exponential(mean_gap) * 0.5)
    while t < n:
        place(t, rng.integers(len_lo, len_hi + 1))
        t += int(rng.integers(len_lo, len_hi + 1)) + max(min_gap, int(rng.exponential(mean_gap)))
    return on, bid, len(spans)


class Director:
    def __init__(self, seed, n, fps=24, cuts=(), mosh_rate=1.0, vec_rate=1.0, glitch_rate=1.0,
                 cut_mosh_prob=0.7, fade_in=18, fade_out=30, density_base=30, density_amp=18):
        rng = np.random.default_rng(seed)
        self.n = n
        cut_starts = [c for c in cuts if rng.random() < cut_mosh_prob]
        self.mosh, mid, nm = _bursts(rng, n, fps * 3.5 / max(mosh_rate, 1e-3), 5, 36, 20, cut_starts)
        self.m_resid = rng.choice([0.0, 0.0, 0.03, 0.06, 0.1], size=nm + 1)
        self.m_gain = rng.uniform(1.0, 2.4, size=nm + 1)
        self.m_hold = rng.random(nm + 1) < 0.3
        self.mid = mid
        self.vec_on, vid, nv = _bursts(rng, n, fps * 5.0 / max(vec_rate, 1e-3), 6, 30, 16)
        self.v_amt = rng.uniform(0.55, 1.0, size=nv + 1)
        self.vid = vid
        self.glitch = np.zeros(n, int); self.freeze = np.zeros(n)
        t = int(rng.integers(10, 60))
        while t < n:
            L = int(rng.integers(1, 5))
            self.glitch[t:t + L] = rng.integers(1, 4)
            if rng.random() < 0.5:
                self.freeze[t:t + L + 3] = rng.uniform(0.05, 0.3)
            t += int(rng.exponential(fps * 1.8 / max(glitch_rate, 1e-3))) + L + 4
        # mosh starts often come with a glitch kick
        starts = np.flatnonzero(self.mosh & ~np.r_[False, self.mosh[:-1]])
        for s in starts:
            self.glitch[s:s + 2] = np.maximum(self.glitch[s:s + 2], 2)
        # box density: slow drift + spikes + dropouts
        x = np.arange(n)
        ph = rng.uniform(0, 6.28, 3)
        slow = (np.sin(x / (fps * 2.3) + ph[0]) + np.sin(x / (fps * 0.9) + ph[1]) * 0.6 + np.sin(x / (fps * 5.1) + ph[2])) / 2.6
        dens = density_base + density_amp * slow
        for _ in range(max(1, n // (fps * 6))):
            s = int(rng.integers(0, n)); dens[s:s + int(rng.integers(5, 14))] += rng.uniform(20, 50)
        for _ in range(max(1, n // (fps * 14))):
            s = int(rng.integers(0, n)); dens[s:s + int(rng.integers(8, 30))] = 0
        self.dens = np.maximum(dens, 0).astype(int)
        self.flash = np.zeros(n, bool)
        for s in rng.integers(0, n, size=max(1, n // (fps * 9))):
            self.flash[s:s + int(rng.integers(1, 3))] = True
        self.fade_in, self.fade_out = fade_in, fade_out

    def at(self, i):
        i = int(min(max(i, 0), self.n - 1))
        fade = 1.0
        if i < self.fade_in:
            fade = i / self.fade_in
        elif i > self.n - 1 - self.fade_out:
            fade = max(0.0, (self.n - 1 - i) / self.fade_out)
        k = self.mid[i]
        vamt = float(self.v_amt[self.vid[i]]) if self.vec_on[i] else 0.0
        return Params(bool(self.mosh[i]), float(self.m_resid[k]) if k >= 0 else 0.0,
                      float(self.m_gain[k]) if k >= 0 else 1.0, bool(self.m_hold[k]) if k >= 0 else False,
                      vamt, int(self.glitch[i]), float(self.freeze[i]), int(self.dens[i]), float(fade),
                      bool(self.flash[i]))
