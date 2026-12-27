"""Fake 'detection' overlay: thin boxes with tiny numeric ids and hairlines. Purely graphic."""
from dataclasses import dataclass
import numpy as np

_FONT = {
    "0": "111101101101111", "1": "010110010010111", "2": "111001111100111", "3": "111001111001111",
    "4": "101101111001001", "5": "111100111001111", "6": "111100111101111", "7": "111001001010010",
    "8": "111101111101111", "9": "111101111001111", ".": "000000000000010", "%": "101001010100101",
    "-": "000000111000000",
}
_GLYPH = {k: np.array([int(c) for c in v], np.uint8).reshape(5, 3).astype(bool) for k, v in _FONT.items()}



def draw_box(f, x, y, w, h, val):
    H, W = f.shape[:2]
    x0, y0, x1, y1 = x, y, x + w - 1, y + h - 1
    xa, xb = max(x0, 0), min(x1, W - 1)
    ya, yb = max(y0, 0), min(y1, H - 1)
    if xa > xb or ya > yb:
        return
    if 0 <= y0 < H: f[y0, xa:xb + 1] = val
    if 0 <= y1 < H: f[y1, xa:xb + 1] = val
    if 0 <= x0 < W: f[ya:yb + 1, x0] = val
    if 0 <= x1 < W: f[ya:yb + 1, x1] = val


def draw_text(f, x, y, s, val):
    H, W = f.shape[:2]
    for ch in s:
        g = _GLYPH.get(ch)
        if g is not None:
            ys, xs = np.nonzero(g)
            yy, xx = ys + y, xs + x
            ok = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
            f[yy[ok], xx[ok]] = val
        x += 4


def draw_line(f, x0, y0, x1, y1, val):
    H, W = f.shape[:2]
    n = int(max(abs(x1 - x0), abs(y1 - y0))) + 1
    xs = np.rint(np.linspace(x0, x1, n)).astype(int); ys = np.rint(np.linspace(y0, y1, n)).astype(int)
    ok = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
    f[ys[ok], xs[ok]] = val


@dataclass
class Box:
    id: int
    x: int
    y: int
    w: int
    h: int
    ttl: int
    conf: float = 0.0


class BoxField:
    """Pseudo-trackers: appear on salient spots, jitter, drift, vanish. IDs persist while alive."""

    def __init__(self, seed, W, H):
        self.rng = np.random.default_rng(seed)
        self.W, self.H = W, H
        self.boxes = []
        self.next_id = int(self.rng.integers(1, 40))

    def _spawn(self, sal):
        sh, sw = sal.shape
        p = (sal.astype(np.float64) + 1e-6) ** 2
        p = p.ravel() / p.sum()
        k = int(self.rng.choice(p.size, p=p))
        cy, cx = divmod(k, sw)
        cx = (cx + self.rng.random()) / sw * self.W
        cy = (cy + self.rng.random()) / sh * self.H
        r = self.rng.random()
        if r < 0.55:   w, h = self.rng.integers(8, 22), self.rng.integers(8, 22)
        elif r < 0.85: w, h = self.rng.integers(14, 46), self.rng.integers(10, 34)
        else:          w, h = self.rng.integers(6, 16), self.rng.integers(24, 70)
        w, h = int(w), int(h)
        x = int(np.clip(cx - w / 2, 0, self.W - w)); y = int(np.clip(cy - h / 2, 0, self.H - h))
        self.next_id += int(self.rng.integers(1, 9))
        return Box(self.next_id % 1000, x, y, w, h, int(self.rng.integers(4, 40)), float(self.rng.random()))

    def update(self, sal, density=30):
        keep = []
        for b in self.boxes:
            b.ttl -= 1
            if b.ttl <= 0:
                continue
            b.x = int(np.clip(b.x + self.rng.integers(-1, 2), 0, self.W - b.w))
            b.y = int(np.clip(b.y + self.rng.integers(-1, 2), 0, self.H - b.h))
            keep.append(b)
        if density <= 0:                       # blackout: everything vanishes quickly
            keep = keep[:max(0, len(keep) // 2)]
        else:
            if len(keep) > density * 1.15:    # over target: retire the oldest first
                keep.sort(key=lambda b: -b.ttl)
                keep = keep[:int(density * 1.15)]
            need = density - len(keep)
            for _ in range(max(0, int(min(need, max(2, density * 0.25))))):
                keep.append(self._spawn(sal))
        self.boxes = keep
        return keep


def render_boxes(f, boxes, rng, val=235, label_prob=0.8, line_prob=0.12, hair=110, max_dist=320):
    n = len(boxes)
    if n > 1:
        cx = np.array([b.x + b.w / 2 for b in boxes]); cy = np.array([b.y + b.h / 2 for b in boxes])
        for _ in range(int(rng.binomial(n, line_prob))):
            k = int(rng.integers(n))
            d = np.hypot(cx - cx[k], cy - cy[k]); d[k] = np.inf
            cand = np.argsort(d)[:3]
            cand = [c for c in cand if d[c] <= max_dist]
            if cand:
                j = int(rng.choice(cand))
                draw_line(f, int(cx[k]), int(cy[k]), int(cx[j]), int(cy[j]), hair)
    for b in boxes:
        if rng.random() < 0.03:    # flicker
            continue
        draw_box(f, b.x, b.y, b.w, b.h, val)
        if b.w >= 18 and b.h >= 11 and rng.random() < label_prob:
            draw_text(f, b.x + 2, b.y + 2, str(b.id), val)
    return f
