"""Pyramidal Lucas-Kanade point tracking in numpy (enough for a few hundred points)."""
import numpy as np


def _down(g):
    h, w = g.shape[0] // 2 * 2, g.shape[1] // 2 * 2
    return g[:h, :w].reshape(h // 2, 2, w // 2, 2).mean((1, 3)).astype(np.float32)


def _sample(img, x, y):
    H, W = img.shape
    x = np.clip(x, 0, W - 1.001); y = np.clip(y, 0, H - 1.001)
    x0 = x.astype(np.int32); y0 = y.astype(np.int32)
    fx = x - x0; fy = y - y0
    a = img[y0, x0]; b = img[y0, x0 + 1]; c = img[y0 + 1, x0]; d = img[y0 + 1, x0 + 1]
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


def global_shift(prev, cur):
    """Camera translation (dx, dy) by phase correlation: cur(x) ~= prev(x - d)."""
    a, b = _down(prev.astype(np.float32)), _down(cur.astype(np.float32))
    win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1])).astype(np.float32)
    A = np.fft.rfft2((a - a.mean()) * win); B = np.fft.rfft2((b - b.mean()) * win)
    R = B * np.conj(A)
    R /= np.abs(R) + 1e-6
    r = np.fft.irfft2(R, s=a.shape)
    iy, ix = np.unravel_index(int(np.argmax(r)), r.shape)
    H, W = a.shape
    iy = iy - H if iy > H // 2 else iy
    ix = ix - W if ix > W // 2 else ix
    return float(ix * 2), float(iy * 2)


def lk_track(prev, cur, pts, win=15, levels=3, iters=8, min_eig=4.0, max_resid=30.0):
    """Track pts (N,2 as x,y) from prev to cur gray images. Returns (new_pts, ok).
    Each point is solved twice (starting at rest and at the camera shift); the better match wins."""
    pts = np.asarray(pts, np.float32)
    if len(pts) == 0:
        return pts.reshape(0, 2).astype(float), np.zeros(0, bool)
    new, ok, res = _lk(prev, cur, pts, (0.0, 0.0), win, levels, iters, min_eig, max_resid)
    g = global_shift(prev, cur)
    if abs(g[0]) + abs(g[1]) > 2:
        n2, o2, r2 = _lk(prev, cur, pts, g, win, levels, iters, min_eig, max_resid)
        better = (r2 + np.where(o2, 0, 1e6)) < (res + np.where(ok, 0, 1e6))
        new[better] = n2[better]; ok[better] = o2[better]
    return new, ok


def _lk(prev, cur, pts, init, win, levels, iters, min_eig, max_resid):
    pa = [prev.astype(np.float32)]; pb = [cur.astype(np.float32)]
    for _ in range(levels - 1):
        pa.append(_down(pa[-1])); pb.append(_down(pb[-1]))
    r = np.arange(win) - win // 2
    ox = np.tile(r, win).astype(np.float32); oy = np.repeat(r, win).astype(np.float32)
    d = np.zeros_like(pts) + np.asarray(init, np.float32) / 2 ** (levels - 1)
    for lv in range(levels - 1, -1, -1):
        p = (pts + 0.5) / (2 ** lv) - 0.5
        A, B = pa[lv], pb[lv]
        x = p[:, :1] + ox[None]; y = p[:, 1:] + oy[None]
        I = _sample(A, x, y)
        Ix = (_sample(A, x + 1, y) - _sample(A, x - 1, y)) * 0.5
        Iy = (_sample(A, x, y + 1) - _sample(A, x, y - 1)) * 0.5
        gxx = (Ix * Ix).sum(1); gxy = (Ix * Iy).sum(1); gyy = (Iy * Iy).sum(1)
        det = gxx * gyy - gxy * gxy
        eig = ((gxx + gyy) - np.sqrt((gxx - gyy) ** 2 + 4 * gxy ** 2)) / 2 / (win * win)
        good = (eig > min_eig) & (det > 1e-6)
        inv = np.where(good, 1.0 / np.where(det == 0, 1, det), 0.0)
        for _ in range(iters):
            J = _sample(B, x + d[:, :1], y + d[:, 1:])
            e = I - J
            bx = (e * Ix).sum(1); by = (e * Iy).sum(1)
            step = np.stack([(gyy * bx - gxy * by) * inv, (gxx * by - gxy * bx) * inv], 1)
            d = d + np.clip(step, -win / 2, win / 2)
        if lv:
            d = d * 2
    new = pts + d
    J = _sample(cur.astype(np.float32), new[:, :1] + ox[None], new[:, 1:] + oy[None])
    resid = np.abs(J - I).mean(1)
    H, W = cur.shape
    inside = (new[:, 0] >= 1) & (new[:, 0] < W - 2) & (new[:, 1] >= 1) & (new[:, 1] < H - 2)
    ok = good & inside & (resid < max_resid)
    return new.astype(float), ok, resid
