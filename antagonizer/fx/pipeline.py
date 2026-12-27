"""Per-frame composition: grade -> vector mix -> datamosh -> glitch -> vignette/grain -> boxes -> fade."""
from dataclasses import dataclass
import numpy as np
from PIL import Image
from .grade import grade_mono, apply_vignette, add_grain, fade_to
from .vector import vectorize
from .mosh import Datamosh
from .glitch import glitch_rects, block_freeze
from .overlay import BoxField, render_boxes


@dataclass
class Look:
    contrast: float = 1.6
    black: float = 0.12
    gamma: float = 0.9
    gain: float = 1.0
    tint: tuple = (1.0, 1.0, 1.0)
    accent: float = 0.0
    vignette: float = 0.55
    grain: int = 7
    boxes: bool = True
    box_val: int = 235
    vec_levels: int = 5
    mosh_block: int = 8
    mosh_search: int = 7


def _gray_half(img):
    h, w = img.shape[:2]
    g = ((img[..., 0].astype(np.uint16) * 77 + img[..., 1].astype(np.uint16) * 150
          + img[..., 2].astype(np.uint16) * 29) >> 8).astype(np.uint8)
    h2, w2 = h // 2 * 2, w // 2 * 2
    return g[:h2, :w2].reshape(h2 // 2, 2, w2 // 2, 2).mean((1, 3)).astype(np.uint8)


class ClipState:
    def __init__(self, W, H, seed, look):
        self.W, self.H, self.look = W, H, look
        self.rng = np.random.default_rng(seed + 1000)
        self.dm = Datamosh(block=look.mosh_block, search=look.mosh_search)
        self.boxes = BoxField(seed, W, H)
        self.prev_final = None
        self.prev_sal_gray = None


def _saliency(gray_half, prev):
    sm = np.asarray(Image.fromarray(gray_half).resize((64, 36), Image.BILINEAR)).astype(np.float32)
    gx = np.abs(np.diff(sm, axis=1, prepend=sm[:, :1])); gy = np.abs(np.diff(sm, axis=0, prepend=sm[:1]))
    sal = gx + gy
    if prev is not None:
        sal = sal + np.abs(sm - prev) * 1.5
    sal = sal + sm * 0.05
    m = sal.max()
    sal = sal / m if m > 1e-6 else np.ones_like(sal)
    return sal + 0.02, sm


def render_frame(src, st, p, i):
    L = st.look
    img = grade_mono(src, L.contrast, L.black, L.gamma, L.gain, L.tint, L.accent)
    if p.vec > 0:
        v = vectorize(img, levels=L.vec_levels, tint=L.tint)
        a = int(min(1.0, p.vec) * 256)
        img = ((img.astype(np.uint16) * (256 - a) + v.astype(np.uint16) * a) >> 8).astype(np.uint8) if a < 256 else v
    gh = _gray_half(img)
    img = st.dm.step(img, gh, p.mosh, residual=p.residual, gain=p.gain, hold_motion=p.hold)
    if p.glitch_n:
        img, _ = glitch_rects(img, st.rng, n=p.glitch_n)
    if p.freeze > 0 and st.prev_final is not None:
        img = block_freeze(img, st.prev_final, st.rng, block=16, frac=p.freeze)
    st.prev_final = img
    out = apply_vignette(img, L.vignette) if L.vignette > 0 else img.copy()
    if L.grain:
        out = add_grain(out, st.rng, L.grain)
    if p.flash:
        out = np.clip(out.astype(np.int16) + 40, 0, 255).astype(np.uint8)
    if L.boxes:
        sal, st.prev_sal_gray = _saliency(gh, st.prev_sal_gray)
        boxes = st.boxes.update(sal, density=p.density)
        render_boxes(out, boxes, st.rng, val=L.box_val)
    return fade_to(out, p.fade)
