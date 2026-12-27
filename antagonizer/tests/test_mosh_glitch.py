import numpy as np
from fx.mosh import estimate_motion, warp_by_motion, Datamosh
from fx.glitch import glitch_rects, block_freeze


def texture(h=64, w=96, seed=0):
    rng = np.random.default_rng(seed)
    t = rng.integers(0, 256, (h // 4 + 1, w // 4 + 1)).astype(np.uint8)
    return np.repeat(np.repeat(t, 4, 0), 4, 1)[:h, :w]


def test_estimate_motion_recovers_global_shift():
    prev = texture()
    cur = np.roll(prev, (2, 3), axis=(0, 1))          # content moved down 2, right 3
    mvx, mvy = estimate_motion(prev, cur, block=8, search=5)
    inner_x, inner_y = mvx[1:-1, 1:-1], mvy[1:-1, 1:-1]
    # cur[y,x] ~= prev[y+dy, x+dx]  ->  dx=-3, dy=-2
    assert (inner_x == -3).mean() > 0.9 and (inner_y == -2).mean() > 0.9


def test_warp_by_motion_reproduces_shifted_image():
    prev = texture()
    cur = np.roll(prev, (2, 3), axis=(0, 1))
    mvx, mvy = estimate_motion(prev, cur, block=8, search=5)
    out = warp_by_motion(prev, mvx, mvy, block=8)
    assert (out[8:-8, 8:-8] == cur[8:-8, 8:-8]).mean() > 0.9


def test_warp_works_on_rgb_and_zero_motion_is_identity():
    img = np.stack([texture(seed=s) for s in range(3)], -1)
    z = np.zeros((8, 12), np.int16)
    assert np.array_equal(warp_by_motion(img, z, z, block=8), img)


def test_datamosh_inactive_passes_source_through():
    dm = Datamosh(block=8)
    a = np.stack([texture(seed=1)] * 3, -1)
    out = dm.step(a, texture(seed=1), active=False)
    assert np.array_equal(out, a)


def test_datamosh_active_keeps_old_picture_but_moves_it():
    dm = Datamosh(block=8, search=5, residual=0.0)
    scene_a = np.stack([texture(seed=1)] * 3, -1)
    scene_b0 = np.stack([texture(seed=2)] * 3, -1)
    scene_b1 = np.roll(scene_b0, (0, 4), axis=(0, 1))                 # new scene starts moving right
    dm.step(scene_a, scene_a[..., 0], active=False)
    dm.step(scene_b0, scene_b0[..., 0], active=True)                   # cut -> mosh holds scene A
    out = dm.step(scene_b1, scene_b1[..., 0], active=True)
    err_b = np.abs(out.astype(int) - scene_b1).mean()
    corr_a = np.abs(out.astype(int) - np.roll(scene_a, (0, 4), axis=(0, 1))).mean()
    assert err_b > 40                      # looks nothing like the new scene
    assert corr_a < err_b                  # ...but is scene A pushed by the new scene's motion


def test_datamosh_heals_back_to_source():
    dm = Datamosh(block=8, search=5, residual=0.0)
    a = np.stack([texture(seed=1)] * 3, -1); b = np.stack([texture(seed=2)] * 3, -1)
    dm.step(a, a[..., 0], active=False)
    dm.step(b, b[..., 0], active=True)
    out = dm.step(b, b[..., 0], active=False)
    assert np.array_equal(out, b)


def test_datamosh_residual_pulls_toward_source():
    a = np.stack([texture(seed=1)] * 3, -1); b = np.stack([texture(seed=2)] * 3, -1)
    errs = []
    for r in (0.0, 0.3):
        dm = Datamosh(block=8, search=5, residual=r)
        dm.step(a, a[..., 0], active=False)
        for _ in range(4):
            out = dm.step(b, b[..., 0], active=True)
        errs.append(np.abs(out.astype(int) - b).mean())
    assert errs[1] < errs[0]


def test_glitch_rects_changes_only_inside_rects():
    rng = np.random.default_rng(4)
    f = np.stack([texture(72, 128, 5)] * 3, -1)
    out, rects = glitch_rects(f, rng, n=3)
    assert len(rects) == 3 and not np.array_equal(out, f)
    mask = np.zeros(f.shape[:2], bool)
    for x, y, w, h in rects:
        mask[y:y + h, x:x + w] = True
    assert np.array_equal(out[~mask], f[~mask])


def test_block_freeze_copies_previous_in_some_blocks():
    rng = np.random.default_rng(2)
    a = np.zeros((64, 64, 3), np.uint8); b = np.full((64, 64, 3), 200, np.uint8)
    out = block_freeze(b, a, rng, block=16, frac=0.5)
    frozen = (out == 0).all(-1).mean()
    assert 0.25 < frozen < 0.75 and set(np.unique(out)) <= {0, 200}
