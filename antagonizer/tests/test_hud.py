import numpy as np
from PIL import Image
from fx.hud import Hud, Census


def scene(x, y, seed=4):
    rng = np.random.default_rng(seed)
    bg = np.full((360, 640), 40, np.uint8)
    obj = np.asarray(Image.fromarray((rng.random((20, 20)) * 255).astype(np.uint8)).resize((100, 100), Image.BICUBIC))
    g = bg.copy(); g[y:y + 100, x:x + 100] = obj
    m = np.zeros(g.shape, bool); m[y:y + 100, x:x + 100] = True
    return g, m


def run(hud, frames, x0, y0, vx=3, phase=("track", 1.0), new_shot_at=None, mosh=0.0):
    for i in range(frames):
        x = x0 + vx * i
        g, m = scene(x, y0)
        hud.update(g, box=(x, y0, 100, 100), mask=m, phase=phase, new_shot=(i == new_shot_at), mosh=mosh)
    return x


def search(hud, frames):
    g = np.full((360, 640), 40, np.uint8)
    for _ in range(frames):
        hud.update(g, box=None, mask=None, phase=("search", 0.0))


def centre(hud):
    return np.array([hud.ret[0], hud.ret[1]])


def test_search_has_probes_but_no_anchors_and_low_confidence():
    h = Hud(1); search(h, 15)
    assert len(h.probes) >= 3 and not h.anchors and h.conf < 0.3


def test_reticle_locks_and_anchors_stick_to_the_moving_subject():
    h = Hud(1); search(h, 6)
    run(h, 10, 100, 120, phase=("acquire", 0.5))
    x = run(h, 30, 130, 120)
    assert np.abs(centre(h) - [x + 50, 170]).max() < 10
    assert len(h.anchors) >= 6 and h.conf > 0.7
    before = {a.id: (a.x, a.y) for a in h.anchors}
    g, m = scene(x + 3, 120); h.update(g, box=(x + 3, 120, 100, 100), mask=m, phase=("track", 1.0))
    moved = [(a.x - before[a.id][0], a.y - before[a.id][1]) for a in h.anchors if a.id in before]
    assert len(moved) >= 0.7 * len(before)
    assert np.abs(np.median(moved, axis=0) - [3, 0]).max() < 1.0
    assert all(x - 10 <= a.x <= x + 115 and 108 <= a.y <= 232 for a in h.anchors)


def test_cut_keeps_identity_and_reticle_travels_to_the_new_target():
    h = Hud(1); run(h, 30, 60, 60)
    main, old = h.main_id, centre(h)
    g, m = scene(450, 220)
    h.update(g, box=(450, 220, 100, 100), mask=m, phase=("acquire", 0.0), new_shot=True)
    assert h.main_id == main and np.linalg.norm(centre(h) - old) < 120   # continuity, no teleport
    assert not h.anchors or max(a.x for a in h.anchors) > 440             # old anchors are gone
    run(h, 25, 450, 220, vx=0)
    assert np.abs(centre(h) - [500, 270]).max() < 10


def test_anchor_count_grows_with_subject_speed():
    calm, fast = Hud(2), Hud(2)
    run(calm, 30, 100, 100, vx=0); run(fast, 30, 100, 100, vx=9)
    assert len(fast.anchors) > len(calm.anchors)


def test_confidence_drops_under_mosh_and_labels_can_be_renamed():
    h = Hud(3, word="SOMBRA"); run(h, 30, 100, 100, vx=0)
    hi = h.conf
    run(h, 10, 100, 100, vx=0, mosh=1.0)
    assert h.conf < hi - 0.2
    h.rename("AVE"); assert h.word == "AVE"


def test_draw_concentrates_on_the_subject():
    h = Hud(1); x = run(h, 40, 100, 120)
    img = np.zeros((720, 1280, 3), np.uint8)
    out = h.draw(img.copy())
    changed = (out != 0).any(-1)
    far = changed.copy(); far[120 * 2 - 120:220 * 2 + 120, x * 2 - 260:(x + 100) * 2 + 260] = False
    assert changed.sum() > 800 and far.sum() < 0.1 * changed.sum()


def test_census_parcels_ride_the_flow_and_the_count_grows():
    rng = np.random.default_rng(0)
    water = np.asarray(Image.fromarray((rng.random((90, 160)) * 255).astype(np.uint8)).resize((640, 360), Image.BICUBIC))
    c = Census(5, exclude=None)
    block = np.zeros((360, 640), bool); block[:, :160] = True
    for i in range(12):
        c.update(np.roll(water, 4 * i, axis=1), block, rate=2.0)
    n1 = c.count
    before = {p.id: p.x for p in c.parcels}
    c.update(np.roll(water, 48, axis=1), block, rate=2.0)
    dx = [p.x - before[p.id] for p in c.parcels if p.id in before]
    assert n1 > 15 and c.count > n1 and abs(np.median(dx) - 4) < 1.0
    assert all(not block[int(p.y), int(p.x)] or p.age > 0 for p in c.parcels)
    assert all(p.x >= 150 for p in c.parcels)


def test_dossier_files_one_card_per_specimen_along_the_bottom_edge():
    from fx.hud import Dossier
    d = Dossier()
    frame = np.full((720, 1280, 3), 90, np.uint8)
    mask = np.zeros((360, 640), bool); mask[100:180, 200:300] = True
    d.add("a", frame, mask, "001 AVE")
    d.add("a", frame, mask, "001 AVE")          # same specimen is not filed twice
    d.add("b", frame, mask, "002 AVE")
    assert len(d.cards) == 2
    canvas = np.zeros((720, 1280, 3), np.uint8)
    out = d.draw(canvas.copy())
    ys, xs = np.nonzero(out.any(-1))
    assert len(ys) > 2000 and ys.min() > 560 and xs.max() < 640


def test_dossier_keeps_only_the_latest_cards():
    from fx.hud import Dossier
    d = Dossier(limit=4)
    frame = np.full((720, 1280, 3), 90, np.uint8)
    mask = np.zeros((360, 640), bool); mask[100:180, 200:300] = True
    for i in range(7):
        d.add(i, frame, mask, str(i))
    assert [c.key for c in d.cards] == [3, 4, 5, 6]


def big_run(hud, frames):
    g = np.full((360, 640), 40, np.uint8)
    m = np.zeros(g.shape, bool); m[30:330, 100:540] = True
    g[m] = (np.random.default_rng(2).random(m.sum()) * 90).astype(np.uint8)
    for _ in range(frames):
        hud.update(g, box=(100, 30, 440, 300), mask=m, phase=("track", 1.0))


def test_mesh_on_a_huge_subject_never_paints_large_solid_faces():
    h = Hud(3)
    big_run(h, 60)                      # mesh wave is at full strength here
    assert h.mesh_amount() == 1.0
    out = h.draw(np.zeros((720, 1280, 3), np.uint8))
    painted = out[100:600, 250:1030, 0] > 100
    assert painted.mean() < 0.07


def test_no_stray_probes_while_tracking():
    h = Hud(3)
    big_run(h, 120)
    assert not h.probes


def test_label_stays_clear_of_the_specimen_strip():
    h = Hud(3)
    x, y = h.tag_position((320, 180, 640, 360), 2.0)     # reticle filling the frame
    assert 0 <= y <= 720 - 150 and 0 <= x <= 1280 - 190


def test_a_new_word_makes_the_machine_read_the_subject_again():
    h = Hud(3)
    big_run(h, 40)
    h.rename("FLOR")
    assert h.locked == 0


def test_reading_a_dark_subject_does_not_throw_white_shards():
    assert Hud.mesh_ink(18) <= 140 and Hud.mesh_ink(232) < 40


def test_small_subject_is_not_smothered_in_trackers():
    h = Hud(5)
    for i in range(60):
        g = np.full((360, 640), 40, np.uint8)
        m = np.zeros(g.shape, bool); m[150:200, 300:360] = True
        g[m] = np.random.default_rng(1).integers(0, 255, m.sum())
        h.update(g, box=(300, 150, 60, 50), mask=m, phase=("track", 1.0))
    assert len(h.anchors) <= 10


def test_census_ends_by_admitting_nothing_was_counted_twice():
    c = Census(1)
    c.count = 884
    assert c.caption(False) == "AGUA? n=00884"
    assert c.caption(True) == "AGUA? n=00884  ninguna repetida"
