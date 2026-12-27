"""Subject silhouette from a hand-marked box: colour model (inside vs ring) + largest blob."""
import numpy as np
from PIL import Image, ImageFilter


def _ellipse(H, W, cx, cy, rx, ry):
    yy, xx = np.ogrid[:H, :W]
    return ((xx - cx) / max(rx, 1)) ** 2 + ((yy - cy) / max(ry, 1)) ** 2 <= 1


def _largest(mask):
    """Largest 4-connected component (run at half resolution by the caller)."""
    seen = np.zeros(mask.shape, bool)
    best = []
    H, W = mask.shape
    for y0, x0 in zip(*np.nonzero(mask)):
        if seen[y0, x0]:
            continue
        stack = [(int(y0), int(x0))]; seen[y0, x0] = True; comp = []
        while stack:
            y, x = stack.pop(); comp.append((y, x))
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= ny < H and 0 <= nx < W and mask[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True; stack.append((ny, nx))
        if len(comp) > len(best):
            best = comp
    out = np.zeros(mask.shape, bool)
    if best:
        yy, xx = zip(*best); out[list(yy), list(xx)] = True
    return out


def subject_mask(rgb, box, thresh=0.55, reach=0.66):
    H, W = rgb.shape[:2]
    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2
    q = (rgb >> 5).astype(np.int32)
    code = q[..., 0] * 64 + q[..., 1] * 8 + q[..., 2]
    core = _ellipse(H, W, cx, cy, w * 0.30, h * 0.30)
    ring = _ellipse(H, W, cx, cy, w * 1.05, h * 1.05) & ~_ellipse(H, W, cx, cy, w * 0.68, h * 0.68)
    reach = _ellipse(H, W, cx, cy, w * reach, h * reach)
    fallback = _ellipse(H, W, cx, cy, w / 2, h / 2)
    if core.sum() < 4 or ring.sum() < 4:
        return fallback
    fg = np.bincount(code[core], minlength=512).astype(np.float64) / core.sum()
    bg = np.bincount(code[ring], minlength=512).astype(np.float64) / ring.sum()
    p = fg / (fg + bg + 1e-9)
    m = (p[code] > thresh) & reach
    im = Image.fromarray((m * 255).astype(np.uint8))
    im = im.filter(ImageFilter.MedianFilter(3)).filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.MinFilter(5))
    half = np.asarray(im.resize((W // 2, H // 2), Image.NEAREST)) > 127
    big = _largest(half)
    out = (np.asarray(Image.fromarray((big * 255).astype(np.uint8)).resize((W, H), Image.NEAREST)) > 127) & reach
    area, barea = out.sum(), max(1, fallback.sum())
    if area < 0.2 * barea or area > 1.6 * barea:
        return fallback
    return out


def _packed(win, comp):
    """A bird is solid; a sunlit gravel path is speckle. Density of raw pale pixels inside the blob."""
    raw = win[::2, ::2][:comp.shape[0], :comp.shape[1]]
    return raw[comp].mean() > 0.78


def bright_blob(gray, box, thresh=200, expand=1.1, reach=0.85):
    """Silhouette of a pale subject near a roughly right box. None if nothing pale is there.
    The box only has to be in the neighbourhood: the blob itself says where the subject is."""
    H, W = gray.shape
    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2
    x0, x1 = int(max(0, cx - w * expand)), int(min(W, cx + w * expand))
    y0, y1 = int(max(0, cy - h * expand)), int(min(H, cy + h * expand))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    if thresh is None:       # relative to the palest thing where the subject should be
        core = gray[int(max(0, y)):int(min(H, y + h)), int(max(0, x)):int(min(W, x + w))]
        thresh = max(95.0, float(np.percentile(core, 93)) * 0.65) if core.size else 255.0
    win = gray[y0:y1, x0:x1] >= thresh
    im = Image.fromarray((win * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.MinFilter(3))
    half = np.asarray(im)[::2, ::2] > 127
    best, score = None, 0.0
    rest = half.copy()
    scale = max(w, h) * 0.6
    for _ in range(6):
        comp = _largest(rest)
        n = int(comp.sum())
        if n * 4 < 0.1 * w * h:
            break
        yy, xx = np.nonzero(comp)
        d2 = (x0 + xx.mean() * 2 - cx) ** 2 + (y0 + yy.mean() * 2 - cy) ** 2
        fill = n / ((xx.max() - xx.min() + 1) * (yy.max() - yy.min() + 1))
        solid = fill > 0.33
        sc = n * np.exp(-d2 / (2 * scale ** 2))
        if solid and _packed(win, comp) and sc > score:
            best, score = comp, sc
        rest &= ~comp
    if best is None or score < 0.04 * w * h / 4:
        return None
    yy, xx = np.nonzero(best)
    bx, by = x0 + xx.mean() * 2, y0 + yy.mean() * 2
    full = np.zeros((H, W), bool)
    up = np.repeat(np.repeat(best, 2, 0), 2, 1)[:y1 - y0, :x1 - x0]
    full[y0:y0 + up.shape[0], x0:x0 + up.shape[1]] = up
    return full & _ellipse(H, W, bx, by, w * reach, h * reach)
