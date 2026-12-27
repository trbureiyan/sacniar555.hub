import numpy as np
from fx.story import interp_box, phase
from fx.mosh import residual_mosh, heal_mask, dead_frame, Mosh2, estimate_motion

KEYS = [(10.0, 0, 0, 100, 100), (12.0, 200, 100, 100, 50)]


def test_interp_box_interpolates_and_bounds():
    assert interp_box(KEYS, 9.9) is None
    assert interp_box(KEYS, 11.0) == (100.0, 50.0, 100.0, 75.0)
    assert interp_box(KEYS, 12.4) == (200.0, 100.0, 100.0, 50.0)   # short hold
    assert interp_box(KEYS, 13.5) is None
    assert interp_box([], 3.0) is None


def test_phase_follows_search_acquire_track_break_lost():
    end = 16.0
    assert phase(KEYS, 9.0, end)[0] == "search"
    name, k = phase(KEYS, 10.35, end)
    assert name == "acquire" and 0.3 < k < 0.7
    assert phase(KEYS, 11.5, end)[0] == "track"
    assert phase(KEYS, 14.0, end)[0] == "lost"
    assert phase([(10.0, 0, 0, 9, 9), (16.0, 0, 0, 9, 9)], 15.8, end)[0] == "break"


def tex(seed, h=64, w=96):
    rng = np.random.default_rng(seed)
    t = rng.integers(0, 256, (h // 4, w // 4)).astype(np.uint8)
    g = np.repeat(np.repeat(t, 4, 0), 4, 1)
    return np.stack([g] * 3, -1)


def test_residual_mosh_is_exact_decode_when_reference_is_right():
    a, b = tex(1), tex(2)
    mvx, mvy = estimate_motion(a[..., 0], b[..., 0], 8, 4)
    assert np.array_equal(residual_mosh(a, a, b, mvx, mvy, 8, 1.0), b)     # codec identity


def test_residual_mosh_paints_new_detail_onto_wrong_reference():
    old, a = tex(3), tex(1)
    b = np.roll(a, 3, axis=1)
    mvx, mvy = estimate_motion(a[..., 0], b[..., 0], 8, 4)
    out = residual_mosh(old, a, b, mvx, mvy, 8, 1.0)
    assert np.abs(out.astype(int) - b).mean() > 30
    assert np.abs(out.astype(int) - np.roll(old, 3, axis=1))[8:-8, 8:-8].mean() < 12


def test_heal_mask_grows_from_centre_and_completes():
    a = heal_mask(160, 320, (80, 60), 0.0, 16)
    b = heal_mask(160, 320, (80, 60), 0.3, 16)
    c = heal_mask(160, 320, (80, 60), 0.7, 16)
    d = heal_mask(160, 320, (80, 60), 1.0, 16)
    assert not a.any() and d.all() and b.sum() < c.sum() and (c | b).sum() == c.sum()
    assert b[60, 80] and not b[150, 310]


def test_dead_frame_is_grey_with_edges():
    a = tex(1); b = np.roll(a, 2, axis=1)
    z = np.zeros((8, 12), np.int16)
    out = dead_frame(a, b, z, z, 8, base=90)
    assert abs(float(np.median(out)) - 90) < 4 and out.std() > 8
    flat = dead_frame(a, a, z, z, 8, base=90)
    assert flat.std() == 0


def test_mosh2_off_passthrough_and_bloom_only_inside_region():
    m = Mosh2(block=8, search=4)
    a, b = tex(1), tex(2)
    assert np.array_equal(m.step(a, a[..., 0], "off"), a)
    region = np.zeros((64, 96), bool); region[16:48, 24:72] = True
    out = m.step(b, b[..., 0], "bloom", region=region, res_gain=0.0)
    assert np.array_equal(out[~region], b[~region]) and not np.array_equal(out[region], b[region])


def test_mosh2_carry_heals_to_source_by_end():
    m = Mosh2(block=8, search=4)
    a, b = tex(1), tex(2)
    m.step(a, a[..., 0], "off")
    first = m.step(b, b[..., 0], "carry", centre=(48, 32), progress=0.0)
    last = m.step(b, b[..., 0], "carry", centre=(48, 32), progress=1.0)
    assert np.abs(first.astype(int) - b).mean() > 30 and np.array_equal(last, b)


def test_bright_blob_snaps_to_white_subject_despite_offset_box():
    from fx.segment import bright_blob
    g = np.full((360, 640), 60, np.uint8)
    g[120:200, 200:300] = 240          # the bird
    g[20:40, 560:600] = 250            # a smaller bright rock far away
    mask = bright_blob(g, (245, 125, 100, 80), thresh=200)   # box lags 45 px to the right
    ys, xs = np.nonzero(mask)
    assert abs(xs.mean() - 249.5) < 4 and abs(ys.mean() - 159.5) < 4


def test_bright_blob_returns_none_when_nothing_bright_near():
    from fx.segment import bright_blob
    g = np.full((360, 640), 60, np.uint8)
    g[20:40, 560:600] = 250
    assert bright_blob(g, (100, 200, 100, 80), thresh=200) is None


def test_bright_blob_rejects_sparse_speckle_like_a_sunlit_path():
    from fx.segment import bright_blob
    g = np.full((360, 640), 60, np.uint8)
    rng = np.random.default_rng(1)
    patch = np.where(rng.random((120, 160)) < 0.55, 240, 60).astype(np.uint8)
    g[100:220, 200:360] = patch
    assert bright_blob(g, (220, 120, 100, 80), thresh=200) is None


def test_bright_blob_adapts_its_threshold_to_a_bird_in_shade():
    from fx.segment import bright_blob
    g = np.full((360, 640), 45, np.uint8)
    g[120:200, 200:300] = 135
    mask = bright_blob(g, (200, 120, 100, 80), thresh=None)
    assert mask is not None and abs(mask.sum() - 8000) < 1500


def test_flame_form_is_read_only_inside_the_region_the_story_points_at():
    from render2 import flame_mask
    g = np.full((360, 640), 20, np.uint8)
    g[40:80, 300:400] = 230            # upper flame
    g[150:250, 80:240] = 180           # ember
    top = flame_mask(g, (250, 0, 200, 120), 170)
    ys, xs = np.nonzero(top)
    assert ys.max() < 120 and xs.min() >= 250
    ember = flame_mask(g, (60, 120, 220, 160), 140)
    ys, xs = np.nonzero(ember)
    assert ys.min() >= 120 and xs.max() < 280
    assert flame_mask(g, (500, 250, 100, 80), 170) is None


def test_census_only_counts_below_the_bank():
    from render2 import not_water
    rock = np.zeros((360, 640), bool); rock[200:220, 300:320] = True
    block = not_water(rock, horizon=125)
    assert block[:125].all() and block[210, 310] and not block[300, 100]
    assert not_water(None, horizon=0) is None or not not_water(None, horizon=0).any()
