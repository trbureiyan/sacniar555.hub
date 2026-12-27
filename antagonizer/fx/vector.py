"""'Vectorisation': flat posterised fills + contour/edge linework, like a traced vector drawing."""
import numpy as np
from PIL import Image, ImageFilter


def _luma(frame):
    return ((frame[..., 0].astype(np.uint16) * 77 + frame[..., 1].astype(np.uint16) * 150
             + frame[..., 2].astype(np.uint16) * 29) >> 8).astype(np.uint8)


def vectorize(frame, levels=5, line=255, smooth=2.0, edge_thresh=28, fill_lo=18, fill_hi=215,
              tint=(1.0, 1.0, 1.0)):
    g = _luma(frame)
    sm = np.asarray(Image.fromarray(g).filter(ImageFilter.GaussianBlur(smooth)))
    q = np.minimum((sm.astype(np.uint16) * levels) >> 8, levels - 1).astype(np.uint8)
    fills = np.linspace(fill_lo, fill_hi, levels).astype(np.uint8)
    flat = fills[q]
    # contours: where the quantised level changes
    cont = np.zeros(q.shape, bool)
    cont[:, 1:] |= q[:, 1:] != q[:, :-1]
    cont[1:, :] |= q[1:, :] != q[:-1, :]
    # edges: gradient magnitude of the smoothed image
    s = sm.astype(np.int16)
    gx = np.zeros_like(s); gy = np.zeros_like(s)
    gx[:, 1:-1] = s[:, 2:] - s[:, :-2]; gy[1:-1, :] = s[2:, :] - s[:-2, :]
    edge = (np.abs(gx) + np.abs(gy)) > edge_thresh * 2
    lines = cont | edge
    out = flat.copy()
    out[lines] = line
    return np.stack([np.clip(out.astype(np.float32) * t, 0, 255).astype(np.uint8) if t != 1.0 else out
                     for t in tint], -1)
