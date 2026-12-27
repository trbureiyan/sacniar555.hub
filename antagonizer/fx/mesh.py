"""Vector geometry: Delaunay triangulation (Bowyer-Watson) and ordered silhouette outline."""
import numpy as np


def delaunay(points):
    p = np.asarray(points, float)
    n = len(p)
    if n < 3:
        return []
    mn, mx = p.min(0), p.max(0)
    c = (mn + mx) / 2; s = max((mx - mn).max(), 1.0) * 30
    pts = np.vstack([p, c + [-s, -s], c + [s, -s], c + [0, s]])

    def circ(t):
        a, b, cc = pts[list(t)]
        d = 2 * (a[0] * (b[1] - cc[1]) + b[0] * (cc[1] - a[1]) + cc[0] * (a[1] - b[1]))
        if abs(d) < 1e-12:
            return (0.0, 0.0, -1.0)
        aa, bb, c2 = a @ a, b @ b, cc @ cc
        ux = (aa * (b[1] - cc[1]) + bb * (cc[1] - a[1]) + c2 * (a[1] - b[1])) / d
        uy = (aa * (cc[0] - b[0]) + bb * (a[0] - cc[0]) + c2 * (b[0] - a[0])) / d
        return (ux, uy, (a[0] - ux) ** 2 + (a[1] - uy) ** 2)

    tris = {(n, n + 1, n + 2): circ((n, n + 1, n + 2))}
    for i in range(n):
        x, y = pts[i]
        bad = [t for t, (ux, uy, r2) in tris.items() if (x - ux) ** 2 + (y - uy) ** 2 < r2 * (1 + 1e-10)]
        edges = {}
        for t in bad:
            for e in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
                k = tuple(sorted(e)); edges[k] = edges.get(k, 0) + 1
            del tris[t]
        for (a, b), cnt in edges.items():
            if cnt == 1:
                t = (a, b, i)
                cc = circ(t)
                if cc[2] >= 0:
                    tris[t] = cc
    return [t for t in tris if max(t) < n]


def _trace(mask):
    """Moore-neighbour boundary trace of the first blob."""
    m = np.pad(mask, 1)
    ys, xs = np.nonzero(m)
    if len(ys) == 0:
        return []
    start = (int(ys[0]), int(xs[0]))
    nb = [(0, -1), (-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1)]
    cur, back, path, first_move = start, 0, [start], None
    for _ in range(8 * m.size):
        for k in range(1, 9):
            d = (back + k) % 8
            ny, nx = cur[0] + nb[d][0], cur[1] + nb[d][1]
            if m[ny, nx]:
                prev = (cur[0] + nb[(d - 1) % 8][0], cur[1] + nb[(d - 1) % 8][1])
                nxt = (ny, nx)
                break
        else:
            break
        if cur == start:
            if first_move is None:
                first_move = nxt
            elif nxt == first_move:
                break
        back = nb.index((prev[0] - nxt[0], prev[1] - nxt[1]))
        cur = nxt
        path.append(cur)
    return [(x - 1, y - 1) for y, x in path]


def outline(mask, n=80):
    """n points (x,y) evenly spaced along the silhouette."""
    path = np.array(_trace(mask), float)
    if len(path) < 3:
        return np.zeros((0, 2))
    closed = np.r_[path, path[:1]]
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(closed, axis=0).T))]
    t = np.linspace(0, d[-1], n, endpoint=False)
    return np.stack([np.interp(t, d, closed[:, 0]), np.interp(t, d, closed[:, 1])], 1)
