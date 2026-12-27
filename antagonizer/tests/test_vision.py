import numpy as np
from PIL import Image
from fx.track import lk_track
from fx.segment import subject_mask
from fx.mesh import delaunay, outline


def texture(h=180, w=320, seed=0):
    rng = np.random.default_rng(seed)
    small = (rng.random((h // 6, w // 6)) * 255).astype(np.uint8)
    return np.asarray(Image.fromarray(small).resize((w, h), Image.BICUBIC))


def shift(img, dx, dy):
    return np.asarray(Image.fromarray(img).transform(img.shape[::-1], Image.AFFINE, (1, 0, -dx, 0, 1, -dy), Image.BILINEAR))


PTS = np.array([[80, 60], [160, 90], [240, 120], [100, 130], [200, 50]], float)


def test_lk_recovers_subpixel_shift():
    a = texture(); b = shift(a, 2.5, -1.5)
    new, ok = lk_track(a, b, PTS)
    assert ok.all()
    assert np.abs(new - PTS - [2.5, -1.5]).max() < 0.35


def test_lk_recovers_large_shift_through_pyramid():
    a = texture(); b = shift(a, 14, 9)
    new, ok = lk_track(a, b, PTS)
    assert ok.all() and np.abs(new - PTS - [14, 9]).max() < 0.7


def test_lk_rejects_flat_areas_and_points_leaving_frame():
    flat = np.full((180, 320), 90, np.uint8)
    _, ok = lk_track(flat, flat, PTS)
    assert not ok.any()
    a = texture(); _, ok = lk_track(a, shift(a, 30, 0), np.array([[308.0, 90]]))
    assert not ok[0]


def scene(cx=150, cy=90, rx=40, ry=28, seed=1):
    rng = np.random.default_rng(seed)
    img = np.zeros((180, 320, 3), np.uint8)
    img[...] = (60, 110, 40)
    img = np.clip(img + rng.integers(-20, 20, img.shape), 0, 255).astype(np.uint8)
    yy, xx = np.mgrid[:180, :320]
    truth = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1
    img[truth] = np.clip(225 + rng.integers(-20, 20, (truth.sum(), 3)), 0, 255)
    return img, truth


def iou(a, b):
    return (a & b).sum() / max(1, (a | b).sum())


def test_subject_mask_finds_bright_blob_with_sloppy_box():
    img, truth = scene()
    m = subject_mask(img, (100, 52, 100, 72))         # box off-centre and too big
    assert m.shape == (180, 320) and iou(m, truth) > 0.85


def test_subject_mask_stays_near_the_box_and_single_piece():
    img, truth = scene()
    img[10:40, 260:300] = (228, 228, 228)             # distractor of the same colour
    m = subject_mask(img, (105, 58, 90, 64))
    assert not m[10:40, 260:300].any() and iou(m, truth) > 0.85


def test_subject_mask_falls_back_to_ellipse_when_indistinct():
    flat = np.full((180, 320, 3), 80, np.uint8)
    m = subject_mask(flat, (100, 50, 80, 60))
    assert 0.6 * np.pi / 4 * 4800 < m.sum() < 1.2 * np.pi / 4 * 4800


def area(p, t):
    a, b, c = p[list(t)]
    return abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) / 2


def test_delaunay_square_with_centre():
    p = np.array([[0, 0], [10, 0], [10, 10], [0, 10], [5, 5]], float)
    t = delaunay(p)
    assert len(t) == 4 and all(4 in tri for tri in t)


def test_delaunay_empty_circumcircle_and_full_coverage():
    rng = np.random.default_rng(3)
    p = np.r_[rng.random((30, 2)) * 100, [[0, 0], [100, 0], [100, 100], [0, 100]]]
    tris = delaunay(p)
    for tri in tris:
        a, b, c = p[list(tri)]
        d = 2 * (a[0] * (b[1] - c[1]) + b[0] * (c[1] - a[1]) + c[0] * (a[1] - b[1]))
        ux = (a @ a * (b[1] - c[1]) + b @ b * (c[1] - a[1]) + c @ c * (a[1] - b[1])) / d
        uy = (a @ a * (c[0] - b[0]) + b @ b * (a[0] - c[0]) + c @ c * (b[0] - a[0])) / d
        r = np.hypot(*(a - [ux, uy]))
        others = np.delete(p, list(tri), 0)
        assert (np.hypot(*(others - [ux, uy]).T) > r - 1e-6).all()
    assert abs(sum(area(p, t) for t in tris) - 10000) < 1.0


def test_outline_is_ordered_and_on_the_border():
    m = np.zeros((90, 160), bool); m[20:60, 30:100] = True
    o = outline(m, n=60)
    assert len(o) == 60
    x, y = o[:, 0], o[:, 1]
    on = (np.isin(np.round(x), [30, 99]) & (y >= 19) & (y <= 60)) | (np.isin(np.round(y), [20, 59]) & (x >= 29) & (x <= 100))
    assert on.mean() > 0.9
    step = np.hypot(*(np.diff(np.r_[o, o[:1]], axis=0)).T)
    assert step.max() < 8


def test_global_shift_estimates_camera_motion():
    from fx.track import global_shift
    a = texture(); dx, dy = global_shift(a, shift(a, -22, 13))
    assert abs(dx + 22) <= 2 and abs(dy - 13) <= 2


def test_lk_handles_object_moving_against_static_background():
    a = texture(seed=2); b = a.copy()
    obj = texture(60, 60, seed=9)
    a = a.copy(); a[60:120, 100:160] = obj; b[64:124, 108:168] = obj
    new, ok = lk_track(a, b, np.array([[130.0, 90]]))
    assert ok[0] and np.abs(new[0] - [138, 94]).max() < 0.7


def test_subject_mask_reach_confines_the_silhouette_to_the_box():
    img, _ = scene(rx=80, ry=50)                      # blob much bigger than the box
    m = subject_mask(img, (120, 65, 60, 50), reach=0.5)
    ys, xs = np.nonzero(m)
    assert xs.min() >= 118 and xs.max() <= 182 and ys.min() >= 63 and ys.max() <= 117
