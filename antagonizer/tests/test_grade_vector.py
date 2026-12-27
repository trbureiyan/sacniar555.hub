import numpy as np
from fx.grade import grade_mono, vignette_mask, add_grain, fade_to
from fx.vector import vectorize


def gradient_frame(h=72, w=128):
    x = np.linspace(0, 255, w, dtype=np.float32)[None, :].repeat(h, 0)
    f = np.stack([x, x * 0.8, x * 0.6], -1)
    return f.astype(np.uint8)


def test_grade_mono_is_monochrome_without_tint():
    out = grade_mono(gradient_frame(), tint=(1, 1, 1))
    assert out.dtype == np.uint8 and out.shape == (72, 128, 3)
    assert np.array_equal(out[..., 0], out[..., 1]) and np.array_equal(out[..., 1], out[..., 2])


def test_grade_mono_crushes_blacks_and_raises_contrast():
    src = gradient_frame()
    out = grade_mono(src, contrast=1.8, black=0.2)
    assert out[:, :10].max() == 0            # darkest columns crushed to pure black
    assert out[..., 0].std() > src.mean(-1).std() * 0.9
    assert out[:, -1].max() >= 200           # highlights survive


def test_grade_mono_tint_shifts_channels():
    out = grade_mono(gradient_frame(), tint=(0.8, 1.0, 1.1))
    mid = out[:, 64]
    assert (mid[..., 2].astype(int) >= mid[..., 0]).all() and (mid[..., 2] > mid[..., 0]).any()


def test_grade_accent_keeps_some_color():
    f = np.zeros((20, 20, 3), np.uint8); f[..., 0] = 200; f[..., 1] = 60; f[..., 2] = 20
    flat = grade_mono(f, accent=0.0)
    keep = grade_mono(f, accent=0.8)
    assert int(flat[..., 0].max()) == int(flat[..., 2].max())
    assert int(keep[..., 0].max()) > int(keep[..., 2].max()) + 20


def test_vignette_darkens_corners_only():
    m = vignette_mask(72, 128, strength=0.7)
    assert m.shape == (72, 128) and m[36, 64] > 0.98 and m[0, 0] < 0.5


def test_grain_is_deterministic_and_zero_mean_ish():
    f = np.full((72, 128, 3), 120, np.uint8)
    a = add_grain(f, np.random.default_rng(1), 10); b = add_grain(f, np.random.default_rng(1), 10)
    assert np.array_equal(a, b) and a.std() > 2 and abs(a.mean() - 120) < 2


def test_fade_to_black_and_identity():
    f = gradient_frame()
    assert fade_to(f, 0.0).max() == 0 and np.array_equal(fade_to(f, 1.0), f)


def test_vectorize_flattens_regions_and_draws_lines():
    rng = np.random.default_rng(0)
    base = (rng.random((72, 128)) * 40 + 100).astype(np.uint8)
    base[:, 64:] += 90                              # a strong edge
    f = np.stack([base] * 3, -1)
    out = vectorize(f, levels=4, line=255)
    assert out.shape == f.shape and out.dtype == np.uint8
    uniq = np.unique(out[..., 0])
    assert len(uniq) <= 4 + 2                       # flat fills + line color
    assert (out[:, 62:67] == 255).any()             # contour at the edge
    assert (out[:, :40] == 255).mean() < 0.35       # noise does not become lines everywhere


def test_highlight_shoulder_keeps_separation_between_bright_values():
    f = np.zeros((4, 4, 3), np.uint8); f[:2] = 215; f[2:] = 255
    out = grade_mono(f)
    assert out[0, 0, 0] < out[3, 0, 0] <= 235
