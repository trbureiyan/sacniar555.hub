"""Per-shot narrative: hand-marked target keyframes -> target box and dramatic phase."""
ACQUIRE, BREAK, HOLD = 0.7, 0.35, 0.6


def interp_box(keys, t):
    """keys: [(time, x, y, w, h), ...] sorted. None before the first key and long after the last."""
    if not keys or t < keys[0][0]:
        return None
    if t >= keys[-1][0]:
        return tuple(float(v) for v in keys[-1][1:]) if t <= keys[-1][0] + HOLD else None
    for (t0, *a), (t1, *b) in zip(keys, keys[1:]):
        if t0 <= t <= t1:
            k = (t - t0) / max(t1 - t0, 1e-6)
            return tuple(float(p + (q - p) * k) for p, q in zip(a, b))
    return None


def phase(keys, t, shot_end):
    """-> (name, progress 0..1) with name in search | acquire | track | break | lost."""
    if not keys or t < keys[0][0]:
        return "search", 0.0
    if interp_box(keys, t) is None:
        return "lost", min(1.0, (t - keys[-1][0] - HOLD) / 1.0)
    if t - keys[0][0] < ACQUIRE:
        return "acquire", (t - keys[0][0]) / ACQUIRE
    if t > shot_end - BREAK:
        return "break", min(1.0, (t - (shot_end - BREAK)) / BREAK)
    return "track", 1.0
