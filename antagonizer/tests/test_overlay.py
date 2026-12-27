import numpy as np
from fx.overlay import draw_box, draw_text, draw_line, BoxField, render_boxes


def blank(h=60, w=100):
    return np.zeros((h, w, 3), np.uint8)


def test_draw_box_outline_only():
    f = blank(); draw_box(f, 10, 10, 20, 12, 255)
    assert f[10, 10:30].min() == 255 and f[21, 10:30].min() == 255   # top / bottom edges
    assert f[10:22, 10].min() == 255 and f[10:22, 29].min() == 255   # left / right edges
    assert f[15, 15:25].max() == 0                                    # interior untouched
    assert f.sum() == 255 * 3 * (20 * 2 + 10 * 2)


def test_draw_box_clips_at_borders():
    f = blank(); draw_box(f, -5, -5, 20, 20, 255); draw_box(f, 90, 50, 40, 40, 255)
    assert f.shape == (60, 100, 3)  # no exception, no wraparound
    assert f[0, 0:14].max() == 0 and f[0:14, 0].max() == 0   # off-screen edges not drawn
    assert f[50, 90:100].max() == 255                          # on-screen part is


def test_draw_text_renders_digits_in_bounds():
    f = blank(); draw_text(f, 5, 5, "0123", 255)
    assert f[5:10, 5:20].max() == 255 and f.sum() > 0
    assert f[:, 25:].max() == 0 and f[10:, :].max() == 0


def test_draw_text_distinguishes_digits():
    a, b = blank(), blank()
    draw_text(a, 2, 2, "1", 255); draw_text(b, 2, 2, "8", 255)
    assert not np.array_equal(a, b) and b.sum() > a.sum()


def test_draw_line_connects_endpoints():
    f = blank(); draw_line(f, 5, 5, 80, 40, 200)
    assert f[5, 5, 0] == 200 and f[40, 80, 0] == 200


def test_boxfield_is_deterministic_and_in_frame():
    sal = np.zeros((36, 64), np.float32); sal[10:20, 30:40] = 1
    a, b = BoxField(7, 1280, 720), BoxField(7, 1280, 720)
    for _ in range(10):
        ba, bb = a.update(sal, density=30), b.update(sal, density=30)
    assert [(x.id, x.x, x.y) for x in ba] == [(x.id, x.x, x.y) for x in bb]
    assert all(0 <= x.x and x.x + x.w <= 1280 and 0 <= x.y and x.y + x.h <= 720 for x in ba)


def test_boxfield_ids_persist_across_frames():
    sal = np.ones((36, 64), np.float32)
    bf = BoxField(3, 1280, 720)
    for _ in range(6): b0 = bf.update(sal, density=25)
    ids0 = {x.id for x in b0}
    b1 = bf.update(sal, density=25)
    assert len(ids0 & {x.id for x in b1}) >= 0.6 * len(ids0)


def test_boxfield_density_controls_count_and_salience_biases_placement():
    sal = np.full((36, 64), 0.001, np.float32); sal[:, :8] = 1.0   # left strip is salient
    bf = BoxField(5, 1280, 720)
    for _ in range(40): boxes = bf.update(sal, density=40)
    assert 25 <= len(boxes) <= 55
    cx = np.array([b.x + b.w / 2 for b in boxes])
    assert (cx < 1280 * 0.25).mean() > 0.6
    for _ in range(40): boxes = bf.update(sal, density=0)
    assert len(boxes) <= 3


def test_render_boxes_marks_pixels_and_keeps_frame_otherwise():
    sal = np.ones((36, 64), np.float32)
    bf = BoxField(1, 1280, 720)
    for _ in range(5): boxes = bf.update(sal, density=20)
    f = np.zeros((720, 1280, 3), np.uint8)
    out = render_boxes(f.copy(), boxes, np.random.default_rng(0))
    assert out.sum() > 0 and (out > 0).mean() < 0.05


def test_hairlines_only_join_nearby_boxes():
    from fx.overlay import Box
    near = [Box(1, 100, 100, 10, 10, 9), Box(2, 180, 120, 10, 10, 9)]
    far = [Box(1, 10, 10, 10, 10, 9), Box(2, 1200, 700, 10, 10, 9)]
    def drawn(boxes):
        f = np.zeros((720, 1280, 3), np.uint8)
        render_boxes(f, boxes, np.random.default_rng(0), label_prob=0, line_prob=1.0, hair=111)
        return (f == 111).any(-1).sum()
    assert drawn(near) > 20 and drawn(far) == 0
