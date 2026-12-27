import numpy as np
from fx.director import Director
from fx.pipeline import ClipState, render_frame, Look


def test_director_is_deterministic():
    a, b = Director(5, 600, cuts=[200, 400]), Director(5, 600, cuts=[200, 400])
    assert [a.at(i) for i in range(600)] == [b.at(i) for i in range(600)]
    assert a.at(10) != Director(6, 600, cuts=[200, 400]).at(10) or a.at(300) != Director(6, 600, cuts=[200, 400]).at(300)


def test_director_fades_in_and_out():
    d = Director(1, 480)
    assert d.at(0).fade == 0.0 and d.at(479).fade < 0.1 and d.at(240).fade == 1.0


def test_director_mosh_is_bursty_not_constant():
    d = Director(2, 2400, mosh_rate=1.0)
    on = np.array([d.at(i).mosh for i in range(2400)])
    assert 0.06 < on.mean() < 0.45
    runs = np.diff(np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0])))[::2]
    assert len(runs) >= 5 and runs.min() >= 3 and runs.max() <= 60


def test_director_starts_mosh_on_cuts():
    d = Director(3, 1200, cuts=[300, 600, 900], cut_mosh_prob=1.0)
    assert all(d.at(c + 1).mosh for c in (300, 600, 900))


def test_director_density_varies_and_nonnegative():
    d = Director(4, 1200)
    dens = np.array([d.at(i).density for i in range(1200)])
    assert dens.min() >= 0 and dens.max() > dens.min() + 15


def synth(seed, h=72, w=128):
    rng = np.random.default_rng(seed)
    base = (rng.random((h // 4, w // 4, 3)) * 255).astype(np.uint8)
    return np.repeat(np.repeat(base, 4, 0), 4, 1)


def test_render_frame_shape_dtype_and_determinism():
    look = Look()
    outs = []
    for _ in range(2):
        st = ClipState(128, 72, seed=9, look=look)
        d = Director(9, 48)
        outs.append([render_frame(synth(i), st, d.at(i), i) for i in range(12, 16)])
    assert outs[0][0].shape == (72, 128, 3) and outs[0][0].dtype == np.uint8
    assert all(np.array_equal(a, b) for a, b in zip(*outs))


def test_render_frame_vector_param_flattens_image():
    look = Look(boxes=False, grain=0, vignette=0.0)
    d = Director(9, 48)
    p = d.at(24)
    plain = render_frame(synth(1), ClipState(128, 72, 1, look), p._replace(vec=0.0, mosh=False, glitch_n=0, freeze=0.0, density=0, flash=False), 24)
    vec = render_frame(synth(1), ClipState(128, 72, 1, look), p._replace(vec=1.0, mosh=False, glitch_n=0, freeze=0.0, density=0, flash=False), 24)
    assert len(np.unique(vec[..., 0])) < len(np.unique(plain[..., 0]))


def test_render_frame_overlay_adds_white_pixels_when_density_high():
    look = Look(grain=0, vignette=0.0)
    p = Director(9, 48).at(24)._replace(mosh=False, glitch_n=0, freeze=0.0, vec=0.0, flash=False, fade=1.0)
    a = render_frame(np.zeros((72, 128, 3), np.uint8), ClipState(128, 72, 3, look), p._replace(density=0), 24)
    st = ClipState(128, 72, 3, look)
    for i in range(6):
        b = render_frame(np.zeros((72, 128, 3), np.uint8), st, p._replace(density=30), 24 + i)
    assert a.max() == 0 and b.max() > 150
