"""The classifier as a character: it searches, locks on, clings to the subject's own motion,
traces it as vector geometry, loses it and carries its identity into the next shot.

All state is in 640x360 analysis coordinates; draw() scales to the output frame."""
from collections import deque
from dataclasses import dataclass, field
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from .mesh import delaunay, outline
from .mosh import estimate_motion
from .track import lk_track

FONT = "/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-Regular.ttf"
_fonts = {}


def font(px):
    if px not in _fonts:
        try:
            _fonts[px] = ImageFont.truetype(FONT, px)
        except OSError:
            _fonts[px] = ImageFont.load_default(px)
    return _fonts[px]


@dataclass
class Anchor:
    id: int
    x: float
    y: float
    w: int
    h: int
    born: int


def _cells(mask, grow):
    """8px occupancy grid of a 360x640 mask, optionally dilated by `grow` cells."""
    g = mask[:360, :640].reshape(45, 8, 80, 8).any((1, 3))
    for _ in range(grow):
        p = np.pad(g, 1)
        g = p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
    return g


def _inside(cells, x, y):
    return 0 <= x < 640 and 0 <= y < 360 and bool(cells[int(y) // 8, int(x) // 8])


def _bbox(mask):
    ys, xs = np.nonzero(mask)
    if len(ys) < 20:
        return None
    return float(xs.min()), float(ys.min()), float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1)


class Hud:
    def __init__(self, seed, word="AVE", sparks=0.0):
        self.rng = np.random.default_rng(seed)
        self.word = word
        self.sparks_rate = sparks
        self.counter = 1
        self.main_id = self._nid()
        self.side_id = None
        self.ret = np.array([320.0, 180.0, 60.0, 44.0])     # cx, cy, w, h
        self.vel = np.zeros(4)
        self.anchors, self.probes, self.sparks = [], [], []
        self.side = None
        self.trail = deque(maxlen=40)
        self.conf = 0.0
        self.speed = 0.0
        self.t = 0
        self.locked = 0          # frames since lock
        self.scramble = 0
        self.phase = ("search", 0.0)
        self.poly = np.zeros((0, 2))
        self.mask = None
        self.prev_gray = None
        self._last_c = None

    def _nid(self):
        self.counter += 1
        return self.counter - 1

    def rename(self, word):
        if word != self.word:
            self.word = word
            self.scramble = 14
            self.locked = 0

    # ------------------------------------------------------------------ update
    def update(self, gray, box=None, mask=None, phase=("track", 1.0), new_shot=False, mosh=0.0,
               side=None, side_mask=None):
        self.t += 1
        name, k = phase
        self.phase, self.mask = phase, mask
        if new_shot:
            self.anchors, self.probes, self.sparks = [], [], []
            self.trail.clear()
            self.side, self.prev_gray, self._last_c, self.locked = None, None, None, 0
        target = None
        if box is not None:
            target = (_bbox(mask) if mask is not None else None) or box
        # reticle spring
        if target is not None:
            x, y, w, h = target
            goal = np.array([x + w / 2, y + h / 2, w, h])
            if name == "acquire":
                goal[2:] *= 1 + 1.3 * (1 - k) ** 2
            stiff = {"acquire": 0.12, "break": 0.22}.get(name, 0.30)
            c = goal[:2]
            if self._last_c is not None:
                self.speed = 0.7 * self.speed + 0.3 * float(np.linalg.norm(c - self._last_c))
            self._last_c = c.copy()
        elif name == "search":
            s = self.t / 24.0
            goal = np.array([320 + 200 * np.sin(s * 1.7), 185 + 100 * np.sin(s * 2.9 + 1.0), 56, 42])
            stiff = 0.05
        else:
            goal, stiff = self.ret, 0.0
        self.vel = self.vel * 0.5 + (goal - self.ret) * stiff
        self.ret = self.ret + self.vel
        if name == "track":
            self.locked += 1
        # confidence
        want = {"search": 0.12, "acquire": 0.2 + 0.7 * k, "track": 0.96, "break": 0.7, "lost": 0.25}[name]
        want -= 0.55 * mosh
        self.conf = float(np.clip(self.conf + (want - self.conf) * 0.25 + self.rng.normal(0, 0.006), 0.01, 0.99))
        self.poly = outline(mask, 44) if mask is not None and target is not None else np.zeros((0, 2))
        self._update_anchors(gray, mask if target is not None else None, name, k)
        self._update_probes(gray, name)
        self._update_side(side, side_mask)
        self._update_sparks()
        if target is not None and name in ("track", "break"):
            self.trail.append((float(self.ret[0]), float(self.ret[1])))
        self.scramble = max(0, self.scramble - 1)
        self.prev_gray = gray

    def _update_anchors(self, gray, mask, name, k):
        if self.anchors and self.prev_gray is not None:
            pts = np.array([[a.x, a.y] for a in self.anchors])
            new, ok = lk_track(self.prev_gray, gray, pts)
            near = _cells(mask, 1) if mask is not None else None
            keep = []
            for a, (x, y), good in zip(self.anchors, new, ok):
                if not good or (near is not None and not _inside(near, x, y)):
                    continue
                a.x, a.y = float(x), float(y)
                keep.append(a)
            self.anchors = keep
        if name == "search":
            want = 0
        elif name == "acquire":
            want = int(10 * k)
        elif name == "track":
            bulk = int(mask.sum()) // 2500 if mask is not None else 0
            want = 8 + int(min(12, self.speed * 1.5)) + min(14, bulk)
            if mask is not None:
                want = min(want, max(5, int(mask.sum()) // 320))
        elif name == "break":
            want = len(self.anchors)
        else:
            want = max(0, len(self.anchors) - 1)
        if len(self.anchors) > want + 3 or (mask is None and len(self.anchors) > want):
            self.anchors.sort(key=lambda a: -a.born)
            self.anchors = self.anchors[:len(self.anchors) - 1]
        if mask is None or len(self.anchors) >= want:
            return
        core = mask[:360, :640].reshape(90, 4, 160, 4).all((1, 3))
        ys, xs = np.nonzero(core)
        if len(ys) == 0:
            return
        idx = self.rng.choice(len(ys), size=min(80, len(ys)), replace=False)
        cx = xs[idx] * 4 + 2; cy = ys[idx] * 4 + 2
        g = gray.astype(np.int16)
        x1 = np.clip(cx, 3, 636); y1 = np.clip(cy, 3, 356)
        score = np.abs(g[y1, x1 + 3] - g[y1, x1 - 3]) + np.abs(g[y1 + 3, x1] - g[y1 - 3, x1])
        added = 0
        for i in np.argsort(-score):
            if added >= 2 or len(self.anchors) >= want:
                break
            x, y = float(x1[i]), float(y1[i])
            if all((x - a.x) ** 2 + (y - a.y) ** 2 > 14 ** 2 for a in self.anchors):
                big = self.rng.random() < 0.18
                w = int(self.rng.integers(14, 28) if big else self.rng.integers(5, 12))
                h = int(self.rng.integers(10, 22) if big else self.rng.integers(5, 12))
                self.anchors.append(Anchor(self._nid(), x, y, w, h, self.t))
                added += 1

    def _salient_point(self, gray):
        xs = self.rng.integers(20, 620, 24); ys = self.rng.integers(20, 340, 24)
        g = gray.astype(np.int16)
        s = np.abs(g[ys, xs + 4] - g[ys, xs - 4]) + np.abs(g[ys + 4, xs] - g[ys - 4, xs])
        i = int(np.argmax(s))
        return float(xs[i]), float(ys[i])

    def _update_probes(self, gray, name):
        if name == "search":
            while len(self.probes) < 5:
                x, y = self._salient_point(gray)
                tx, ty = self._salient_point(gray)
                self.probes.append([x, y, tx, ty, self._nid(), 0])
        elif name == "track":
            self.probes = []                # once it has a subject it looks at nothing else
        keep = []
        for p in self.probes:
            if name == "acquire":
                p[2], p[3] = self.ret[0], self.ret[1]
            p[0] += (p[2] - p[0]) * 0.18
            p[1] += (p[3] - p[1]) * 0.18
            p[5] += 1
            near = (p[2] - p[0]) ** 2 + (p[3] - p[1]) ** 2 < 14 ** 2
            if name == "acquire" and near:
                continue
            if name == "search" and near:
                p[2], p[3] = self._salient_point(gray)
            if name in ("track", "break", "lost") and p[5] > 22:
                continue
            keep.append(p)
        self.probes = keep

    def _update_side(self, side, side_mask):
        if side is None:
            self.side = None
            return
        x, y, w, h = (_bbox(side_mask) if side_mask is not None else None) or side
        goal = np.array([x + w / 2, y + h / 2, w, h])
        if self.side is None:
            if self.side_id is None:
                self.side_id = self._nid()
            self.side = [goal * np.array([1, 1, 2.0, 2.0]), 0]
        self.side[0] = self.side[0] + (goal - self.side[0]) * 0.3
        self.side[1] += 1

    def _update_sparks(self):
        if self.sparks_rate and len(self.poly):
            top = self.poly[np.argsort(self.poly[:, 1])[:14]]
            for _ in range(int(self.rng.poisson(self.sparks_rate))):
                x, y = top[int(self.rng.integers(len(top)))]
                self.sparks.append([x, y, self.rng.normal(0, 0.8), -self.rng.uniform(1.5, 4.0),
                                    self._nid(), deque(maxlen=14)])
        keep = []
        for s in self.sparks:
            s[5].append((s[0], s[1]))
            s[2] += self.rng.normal(0, 0.35)
            s[3] -= 0.05
            s[0] += s[2]
            s[1] += s[3]
            if -10 < s[0] < 650 and s[1] > -10 and len(keep) < 60:
                keep.append(s)
        self.sparks = keep

    # ------------------------------------------------------------------ draw
    @staticmethod
    def mesh_ink(level):
        return min(250 - level, 130)

    def mesh_amount(self):
        name, k = self.phase
        if name == "break":
            return max(0.0, 1.0 - k)
        if name != "track":
            return 0.0
        s = (self.locked / 24.0) % 5.5          # wave: build, hold, collapse, rest
        if s < 0.6:
            return 0.0
        if s < 1.8:
            return (s - 0.6) / 1.2
        if s < 3.4:
            return 1.0
        if s < 3.9:
            return 1.0 - (s - 3.4) / 0.5 * 0.9
        return 0.1

    def _mesh(self, d, lum, s):
        amt = self.mesh_amount()
        if amt <= 0 or self.mask is None or len(self.poly) < 8:
            return
        pts = np.array([(a.x, a.y) for a in self.anchors] + [tuple(p) for p in self.poly[::2]])
        _, first = np.unique(np.round(pts / 3).astype(int), axis=0, return_index=True)
        pts = pts[np.sort(first)]
        if len(pts) < 3:
            return
        tris = []
        for t in delaunay(pts):
            c = pts[list(t)].mean(0)
            if 0 <= c[0] < 640 and 0 <= c[1] < 360 and self.mask[int(c[1]), int(c[0])]:
                tris.append((float(np.hypot(*(c - self.ret[:2]))), c, t))
        if not tris:
            return
        tris.sort(key=lambda z: z[0])
        far = max(tris[-1][0], 1.0)
        front = ((self.locked / 24.0) * 0.85 % 1.0) * far * 1.5        # a reading head sweeping outwards
        shown = int(round(len(tris) * amt))
        for rank, (dist, c, t) in enumerate(tris[:shown]):
            v = pts[list(t)]
            edges = np.linalg.norm(v - np.roll(v, 1, 0), axis=1)
            if edges.max() > 0.62 * max(self.ret[2], self.ret[3]):     # a spike across a concavity
                continue
            ax, ay = v[1] - v[0]
            bx, by = v[2] - v[0]
            small = abs(ax * by - ay * bx) / 2 < 650
            samples = np.vstack([c, (v + c) / 2])
            sx = np.clip((samples[:, 0] * s).astype(int), 0, lum.shape[1] - 1)
            sy = np.clip((samples[:, 1] * s).astype(int), 0, lum.shape[0] - 1)
            level = (18, 62, 118, 180, 232)[min(4, int(np.median(lum[sy, sx]) // 48))]
            hot = small and (abs(dist - front) < far * 0.17 or (amt < 1.0 and rank >= shown - 3))
            ink = self.mesh_ink(level)                                 # read faces show the negative
            d.polygon([(float(x) * s, float(y) * s) for x, y in v],
                      fill=(ink, ink, ink, 150) if hot else None, outline=(235, 238, 240, 105))

    def _corners(self, d, box, s, colour, width, frac=0.28):
        cx, cy, w, h = box
        x0, y0, x1, y1 = (cx - w / 2) * s, (cy - h / 2) * s, (cx + w / 2) * s, (cy + h / 2) * s
        lx, ly = (x1 - x0) * frac, (y1 - y0) * frac
        for x, y, dx, dy in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
            d.line([(x + dx * lx, y), (x, y), (x, y + dy * ly)], fill=colour, width=width)

    def _label(self):
        if self.scramble:
            letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ#%?"
            n = max(3, len(self.word))
            keep = n - int(np.ceil(self.scramble / 14 * n))
            return self.word[:keep] + "".join(letters[int(self.rng.integers(len(letters)))] for _ in range(n - keep))
        return self.word

    def tag_position(self, box, s):
        cx, cy, w, h = box
        y = (cy - h / 2) * s - 30
        if y < 8:
            y = (cy + h / 2) * s + 14
            if y > 360 * s - 150:       # no room below either: tuck it inside the top edge
                y = 12
        y = float(np.clip(y, 8, 360 * s - 150))
        x = float(np.clip((cx - w / 2) * s, 8, 640 * s - 190))
        return x, y

    def _tag(self, d, box, s, text, colour):
        x, y = self.tag_position(box, s)
        f = font(17)
        tw = d.textlength(text, font=f)
        d.rectangle([x - 4, y - 2, x + tw + 4, y + 20], fill=(0, 0, 0, 150))
        d.text((x, y), text, font=f, fill=colour)
        d.line([(x - 4, y + 20), (x + tw + 4, y + 20)], fill=colour, width=1)

    def draw(self, frame):
        s = frame.shape[1] / 640.0
        lum = frame[..., 1].copy()
        im = Image.fromarray(frame)
        d = ImageDraw.Draw(im, "RGBA")
        name, k = self.phase
        white = (238, 240, 242, 235)
        dim = (225, 228, 232, 120)
        pts = list(self.trail)
        for i in range(1, len(pts)):                       # memory of where it has been
            a = int(20 + 130 * i / len(pts))
            d.line([(pts[i - 1][0] * s, pts[i - 1][1] * s), (pts[i][0] * s, pts[i][1] * s)],
                   fill=(235, 238, 240, a), width=1)
            if i % 6 == 0:
                x, y = pts[i][0] * s, pts[i][1] * s
                d.rectangle([x - 2, y - 2, x + 2, y + 2], outline=(235, 238, 240, a))
        self._mesh(d, lum, s)
        if len(self.poly):                                 # the silhouette draws itself
            frac = k if name == "acquire" else (1 - 0.7 * k if name == "break" else 1.0)
            n = int(len(self.poly) * frac)
            if n > 1:
                line = [(float(x) * s, float(y) * s) for x, y in self.poly[:n]]
                if n == len(self.poly):
                    line.append(line[0])
                d.line(line, fill=(238, 240, 242, 200), width=1)
                x, y = line[-1 if n < len(self.poly) else 0]
                d.rectangle([x - 3, y - 3, x + 3, y + 3], outline=white)
        f = font(11)
        for i, a in enumerate(self.anchors):               # trackers riding the feathers
            age = self.t - a.born
            g = min(1.0, (age + 1) / 5)
            w, h = a.w * s * g, a.h * s * g
            x, y = a.x * s, a.y * s
            d.rectangle([x - w / 2, y - h / 2, x + w / 2, y + h / 2], outline=white if age > 2 else (255, 255, 255, 255),
                        fill=(255, 255, 255, 170) if age < 2 else None)
            if a.w >= 12 or a.id % 3 == 0:
                d.text((x + w / 2 + 3, y - 7), str(a.id), font=f, fill=white)
            if i and (a.id + self.t // 18) % 3 == 0:
                b = self.anchors[i - 1]
                d.line([(x, y), (b.x * s, b.y * s)], fill=dim, width=1)
        for x, y, tx, ty, pid, age in self.probes:
            x, y = x * s, y * s
            d.rectangle([x - 9, y - 7, x + 9, y + 7], outline=white)
            d.text((x + 12, y - 7), str(pid), font=f, fill=white)
            d.line([(x, y), (self.ret[0] * s, self.ret[1] * s)], fill=(225, 228, 232, 55), width=1)
        for x, y, vx, vy, sid, tr in self.sparks:
            t = [(px * s, py * s) for px, py in tr] + [(x * s, y * s)]
            if len(t) > 1:
                d.line(t, fill=(240, 236, 230, 90), width=1)
            d.rectangle([x * s - 3, y * s - 3, x * s + 3, y * s + 3], outline=white)
            if sid % 7 == 0:
                d.text((x * s + 6, y * s - 7), str(sid), font=f, fill=dim)
        if self.side is not None:
            box, age = self.side
            self._corners(d, box, s, (232, 235, 238, 200), 1, 0.2)
            self._tag(d, box, s, f"{self.side_id:03d} {self._label()} {max(0.0, self.conf - 0.17):.2f}", (225, 228, 232, 210))
            d.line([(self.ret[0] * s, self.ret[1] * s), (box[0] * s, box[1] * s)], fill=dim, width=1)
        if name == "lost":
            cx, cy, w, h = self.ret
            if (self.t // 4) % 2 == 0:
                self._corners(d, self.ret, s, dim, 1, 0.12)
            self._tag(d, self.ret, s, f"{self.main_id:03d} PERDIDO", dim)
        else:
            self._corners(d, self.ret, s, white, 2)
            cx, cy = self.ret[0] * s, self.ret[1] * s
            d.line([(cx - 7, cy), (cx + 7, cy)], fill=white, width=1)
            d.line([(cx, cy - 7), (cx, cy + 7)], fill=white, width=1)
            if name == "track" and self.locked < 3:        # lock flash
                x0, y0 = cx - self.ret[2] * s / 2, cy - self.ret[3] * s / 2
                d.rectangle([x0, y0, x0 + self.ret[2] * s, y0 + self.ret[3] * s], outline=(255, 255, 255, 255),
                            fill=(255, 255, 255, 60), width=2)
            text = "BUSCANDO" if name == "search" else f"{self.main_id:03d} {self._label()} {self.conf:.2f}"
            self._tag(d, self.ret, s, text, white)
        return np.array(im)


@dataclass
class Parcel:
    id: int
    x: float
    y: float
    age: int = 0
    big: bool = False
    trail: deque = field(default_factory=lambda: deque(maxlen=18))


class Census:
    """Counting the current: parcels of water are tagged and carried by the measured flow."""

    def __init__(self, seed, exclude=None, limit=170):
        self.rng = np.random.default_rng(seed)
        self.parcels = []
        self.count = 0
        self.flow = None
        self.prev = None
        self.limit = limit

    def reset(self):
        self.parcels, self.flow, self.prev = [], None, None

    def update(self, gray, block_mask=None, rate=1.0):
        if self.prev is not None:
            mvx, mvy = estimate_motion(self.prev, gray, 16, 8)
            f = -np.stack([mvx, mvy], -1).astype(np.float32)
            p = np.pad(f, ((1, 1), (1, 1), (0, 0)), mode="edge")
            stack = np.stack([p[1 + i:p.shape[0] - 1 + i, 1 + j:p.shape[1] - 1 + j]
                              for i in (-1, 0, 1) for j in (-1, 0, 1)])
            f = np.median(stack, axis=0)
            self.flow = f if self.flow is None else 0.6 * self.flow + 0.4 * f
        keep = []
        for q in self.parcels:
            if self.flow is not None:
                by = min(int(q.y) // 16, self.flow.shape[0] - 1); bx = min(int(q.x) // 16, self.flow.shape[1] - 1)
                q.trail.append((q.x, q.y))
                q.x += float(self.flow[by, bx, 0]); q.y += float(self.flow[by, bx, 1])
                q.age += 1
            if 0 <= q.x < 640 and 0 <= q.y < 360 and q.age < 70 and not (block_mask is not None and block_mask[int(q.y), int(q.x)]):
                keep.append(q)
        self.parcels = keep
        n = int(rate) + int(self.rng.random() < rate - int(rate))
        for _ in range(n):
            for _try in range(20):
                x, y = self.rng.uniform(4, 636), self.rng.uniform(4, 356)
                if block_mask is None or not block_mask[int(y), int(x)]:
                    self.count += 1
                    if len(self.parcels) >= self.limit:
                        self.parcels.pop(0)
                    self.parcels.append(Parcel(self.count, float(x), float(y), 0, bool(self.rng.random() < 0.08)))
                    break
        self.prev = gray

    def caption(self, final):
        return f"AGUA? n={self.count:05d}" + ("  ninguna repetida" if final else "")

    def draw(self, frame, final=False):
        s = frame.shape[1] / 640.0
        im = Image.fromarray(frame)
        d = ImageDraw.Draw(im, "RGBA")
        f = font(11)
        for q in self.parcels:
            pts = [(x * s, y * s) for x, y in q.trail] + [(q.x * s, q.y * s)]
            for i in range(1, len(pts)):
                d.line([pts[i - 1], pts[i]], fill=(232, 238, 244, int(50 + 190 * i / len(pts))), width=1)
            x, y = q.x * s, q.y * s
            r = 9 if q.big else 3
            if q.age < 2:
                d.rectangle([x - r - 2, y - r - 2, x + r + 2, y + r + 2], fill=(255, 255, 255, 150))
            d.rectangle([x - r, y - r, x + r, y + r], outline=(238, 242, 246, 230))
            if q.big or q.id % 9 == 0:
                d.text((x + r + 3, y - 7), str(q.id), font=f, fill=(238, 242, 246, 220))
        g = font(20)
        text = self.caption(final)
        d.rectangle([18, frame.shape[0] - 48, 34 + d.textlength(text, font=g), frame.shape[0] - 18], fill=(0, 0, 0, 170))
        d.text((26, frame.shape[0] - 46), text, font=g, fill=(238, 242, 246, 245))
        return np.array(im)


@dataclass
class Card:
    key: object
    label: str
    image: Image.Image
    age: int = 0


class Dossier:
    """What the machine has already caught: a specimen card per lock, kept along the bottom edge."""
    W, H = 108, 76

    def __init__(self, limit=6):
        self.limit = limit
        self.cards = []
        self.filed = set()

    def add(self, key, frame, mask, label):
        if key in self.filed:
            return
        box = _bbox(mask)
        if box is None:
            return
        self.filed.add(key)
        s = frame.shape[1] / mask.shape[1]
        x, y, w, h = box
        side = max(w / self.W, h / self.H) * 1.15
        cw, ch = self.W * side, self.H * side
        cx, cy = x + w / 2, y + h / 2
        region = (int((cx - cw / 2) * s), int((cy - ch / 2) * s), int((cx + cw / 2) * s), int((cy + ch / 2) * s))
        cut = Image.fromarray(frame).crop(region).resize((self.W, self.H), Image.BILINEAR)
        keep = Image.fromarray((mask * 255).astype(np.uint8)).resize((frame.shape[1], frame.shape[0]), Image.NEAREST)
        keep = keep.crop(region).resize((self.W, self.H), Image.NEAREST)
        a = np.asarray(cut).astype(np.uint16)
        m = np.asarray(keep) > 127
        if m.any():                                                  # dark birds must still read
            lo, hi = np.percentile(a[m], (3, 97))
            a2 = np.clip((a.astype(np.float32) - lo) * (210 / max(hi - lo, 40)) + 30, 0, 255).astype(np.uint16)
        else:
            a2 = a
        flat = (a2 // 52) * 52 + 26                                  # the filed memory is a coarse one
        out = np.where(m[..., None], np.clip(flat, 0, 235), a // 6).astype(np.uint8)
        edge = m & ~(np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1))
        out[edge] = 245
        self.cards.append(Card(key, label, Image.fromarray(out)))
        self.cards = self.cards[-self.limit:]

    def draw(self, frame):
        if not self.cards:
            return frame
        im = Image.fromarray(frame)
        d = ImageDraw.Draw(im, "RGBA")
        f = font(11)
        y = frame.shape[0] - self.H - 30
        for i, c in enumerate(self.cards):
            x = 22 + i * (self.W + 8)
            rise = int(max(0, 6 - c.age) * 9)                        # slides up into the file
            im.paste(c.image, (x, y + rise))
            flash = c.age < 3
            d.rectangle([x - 1, y + rise - 1, x + self.W, y + rise + self.H],
                        outline=(240, 242, 244, 255 if flash else 140), width=2 if flash else 1)
            d.text((x, y + rise + self.H + 4), c.label, font=f, fill=(232, 236, 240, 220))
            c.age += 1
        return np.array(im)
