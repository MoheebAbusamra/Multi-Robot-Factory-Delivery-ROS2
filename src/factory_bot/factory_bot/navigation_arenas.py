"""Random factory-like arenas for training and testing the planner-free navigation policies.

Following the course's arena idea (arc_rl/arenas.py), every arena is drawn from one published
grammar and one integer seed identifies it completely. The grammar describes the kinds of things
the factory has, not the factory itself: a walled hall with racks and conveyor bars, machines,
restricted zones (seen through the zone beams, so they look like walls), pillars and pallets,
people walking back and forth, and sometimes a partition wall with doorways. The real factory map
is never used for training, so it stays a held-out transfer test.

Seed ranges follow the course: training layouts 0-99, validation 500-509, test 1000-1009.

Arenas are packed into fixed-size arrays (padded, with counts) so that the Python, C and Rust
environments simulate exactly the same worlds:
    segments [A, MAX_SEGMENTS, 4]  x1 y1 x2 y2          kinds [A, MAX_SEGMENTS]  0 wall, 1 zone edge
    circles  [A, MAX_CIRCLES, 3]   x y radius
    movers   [A, MAX_MOVERS, 6]    ax ay bx by radius speed   (back and forth between a and b)
    pairs    [A, PAIRS, 4]         start x y, goal x y (half of them with the straight line blocked)
"""
from collections import deque
from dataclasses import dataclass, field
from functools import lru_cache
import math

import numpy as np

TRAIN_SEEDS = tuple(range(100))
VALIDATION_SEEDS = tuple(range(500, 510))
TEST_SEEDS = tuple(range(1000, 1010))

MAX_SEGMENTS, MAX_CIRCLES, MAX_MOVERS, PAIRS = 72, 8, 2, 64
ROBOT_RADIUS = 0.25          # m: collision radius of the robot (planning.yaml robot_radius)
GAP = 0.90                   # m: minimum free gap between obstacles, so every passage fits the robot


@dataclass(frozen=True)
class Grammar:
    """Published parameters of the arena distribution."""
    width: tuple = (11.0, 16.0)
    height: tuple = (9.0, 14.0)
    partition_chance: float = 0.3
    doorway: tuple = (1.0, 1.6)
    bars: tuple = (1, 4)                 # racks and conveyors
    bar_length: tuple = (2.5, 5.0)
    bar_width: tuple = (0.35, 0.6)
    boxes: tuple = (1, 4)                # machines
    box_side: tuple = (0.6, 1.6)
    zones: tuple = (0, 2)                # restricted zones: walls to the zone beams
    zone_side: tuple = (2.0, 3.8)
    pillars: tuple = (0, 6)
    pillar_radius: tuple = (0.10, 0.30)
    movers: tuple = (0, 2)               # people and the forklift
    mover_speed: tuple = (0.20, 0.40)
    mover_radius: float = 0.25
    min_goal_distance: float = 1.0
    max_goal_distance: float = 12.0


GRAMMAR = Grammar()

# The scenario comparison (docs/rl-scenarios.md) uses the same grammar with exactly two walkers per
# arena. Walkers are drawn after the walls, racks, machines, zones and pillars, so every seed gives
# the same hall as GRAMMAR; only the walkers and the start/goal pairs (kept clear of walking lines)
# differ. 'mixed' is the training grammar; 'static' drops the walkers of the scenario arenas, so S1
# and S2 share halls, pairs and headings; 'emergency' uses the 'dynamic' arenas.
SCENARIOS = ('mixed', 'static', 'dynamic', 'emergency')
SCENARIO_GRAMMAR = Grammar(movers=(2, 2))


@dataclass
class Arena:
    seed: int
    width: float
    height: float
    segments: list = field(default_factory=list)    # (x1, y1, x2, y2, kind)
    rects: list = field(default_factory=list)       # (x0, y0, x1, y1, kind) for drawing
    circles: list = field(default_factory=list)     # (x, y, r)
    movers: list = field(default_factory=list)      # (ax, ay, bx, by, r, speed)
    pairs: list = field(default_factory=list)       # (sx, sy, gx, gy)


def rect_gap(a, b):
    dx = max(0.0, a[0] - b[2], b[0] - a[2])
    dy = max(0.0, a[1] - b[3], b[1] - a[3])
    return math.hypot(dx, dy)


def point_segment_distance(px, py, x1, y1, x2, y2):
    ex, ey = x2 - x1, y2 - y1
    length = ex * ex + ey * ey
    t = 0.0 if length <= 0.0 else max(0.0, min(1.0, ((px - x1) * ex + (py - y1) * ey) / length))
    return math.hypot(px - (x1 + t * ex), py - (y1 + t * ey))


def segments_cross(a, b):
    """Do the closed segments a and b (x1, y1, x2, y2) intersect?"""
    def orient(px, py, qx, qy, rx, ry):
        return (qx - px) * (ry - py) - (qy - py) * (rx - px)
    d1 = orient(*b[:2], *b[2:4], *a[:2])
    d2 = orient(*b[:2], *b[2:4], *a[2:4])
    d3 = orient(*a[:2], *a[2:4], *b[:2])
    d4 = orient(*a[:2], *a[2:4], *b[2:4])
    return (d1 * d2 <= 0.0) and (d3 * d4 <= 0.0)


def rect_segments(r, kind):
    x0, y0, x1, y1 = r
    return [(x0, y0, x1, y0, kind), (x1, y0, x1, y1, kind), (x1, y1, x0, y1, kind), (x0, y1, x0, y0, kind)]


def generate(seed, grammar=GRAMMAR):
    """One arena from its seed (deterministic)."""
    rng = np.random.default_rng(seed)
    for _ in range(50):                      # rare layouts without enough start/goal pairs are redrawn
        arena = _layout(rng, seed, grammar)
        if _place_pairs(arena, rng, grammar):
            return arena
    raise RuntimeError(f'arena {seed}: no usable layout')


def _layout(rng, seed, g):
    w, h = float(rng.uniform(*g.width)), float(rng.uniform(*g.height))
    arena = Arena(seed, w, h)
    arena.segments += [(0, 0, w, 0, 0), (w, 0, w, h, 0), (w, h, 0, h, 0), (0, h, 0, 0, 0)]
    blockers = []                            # partition pieces as thin rectangles, for gap tests
    if rng.random() < g.partition_chance:
        vertical = bool(rng.random() < (0.7 if w > h else 0.3))
        span = h if vertical else w
        at = float(rng.uniform(0.35, 0.65)) * (w if vertical else h)
        doors = sorted(float(rng.uniform(0.6, span - 2.2)) for _ in range(int(rng.integers(1, 3))))
        pieces, start = [], 0.0
        for door in doors:
            if door < start + 0.3:
                continue
            width = float(rng.uniform(*g.doorway))
            pieces.append((start, door))
            start = door + width
        pieces.append((start, span))
        for a, b in pieces:
            if b - a < 0.05:
                continue
            if vertical:
                arena.segments.append((at, a, at, b, 0))
                blockers.append((at, a, at, b))
            else:
                arena.segments.append((a, at, b, at, 0))
                blockers.append((a, at, b, at))

    def free(rect, margin_walls):
        x0, y0, x1, y1 = rect
        if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
            return False
        for wall_gap in (x0, y0, w - x1, h - y1):
            if 1e-9 < wall_gap < margin_walls:
                return False
        return all(rect_gap(rect, other[:4]) >= GAP for other in arena.rects) and \
            all(rect_gap(rect, b) >= GAP for b in blockers)

    def place(sizes, kind):
        for _ in range(60):
            rw, rh = sizes()
            if rng.random() < 0.25:              # against a wall, like the tool crib
                side = int(rng.integers(4))
                x0 = float(rng.uniform(0, w - rw)) if side in (0, 2) else (0.0 if side == 3 else w - rw)
                y0 = float(rng.uniform(0, h - rh)) if side in (1, 3) else (0.0 if side == 0 else h - rh)
            else:
                x0, y0 = float(rng.uniform(GAP, w - rw - GAP)), float(rng.uniform(GAP, h - rh - GAP))
            rect = (x0, y0, x0 + rw, y0 + rh)
            if free(rect, GAP):
                arena.rects.append(rect + (kind,))
                arena.segments.extend(rect_segments(rect, kind))
                return

    def bar():
        length, width = float(rng.uniform(*g.bar_length)), float(rng.uniform(*g.bar_width))
        return (length, width) if rng.random() < 0.5 else (width, length)

    for _ in range(int(rng.integers(g.bars[0], g.bars[1] + 1))):
        place(bar, 0)
    for _ in range(int(rng.integers(g.boxes[0], g.boxes[1] + 1))):
        place(lambda: (float(rng.uniform(*g.box_side)), float(rng.uniform(*g.box_side))), 0)
    for _ in range(int(rng.integers(g.zones[0], g.zones[1] + 1))):
        place(lambda: (float(rng.uniform(*g.zone_side)), float(rng.uniform(*g.zone_side))), 1)
    for _ in range(int(rng.integers(g.pillars[0], g.pillars[1] + 1))):
        for _ in range(40):
            r = float(rng.uniform(*g.pillar_radius))
            x, y = float(rng.uniform(0.7, w - 0.7)), float(rng.uniform(0.7, h - 0.7))
            box = (x - r, y - r, x + r, y + r)
            if all(rect_gap(box, o[:4]) >= GAP - 0.1 for o in arena.rects) and \
                    all(rect_gap(box, b) >= GAP - 0.1 for b in blockers) and \
                    all(math.hypot(x - c[0], y - c[1]) - r - c[2] >= GAP - 0.1 for c in arena.circles):
                arena.circles.append((x, y, r))
                break
    for _ in range(int(rng.integers(g.movers[0], g.movers[1] + 1))):
        for _ in range(40):
            ax, ay = float(rng.uniform(0.8, w - 0.8)), float(rng.uniform(0.8, h - 0.8))
            angle, length = float(rng.uniform(-math.pi, math.pi)), float(rng.uniform(2.0, 5.0))
            bx, by = ax + length * math.cos(angle), ay + length * math.sin(angle)
            if not (0.8 < bx < w - 0.8 and 0.8 < by < h - 0.8):
                continue
            clear = g.mover_radius + 0.15
            path = (ax, ay, bx, by)
            if all(_segment_rect_gap(path, o[:4]) >= clear for o in arena.rects) and \
                    all(_segment_segment_gap(path, b) >= clear for b in blockers) and \
                    all(point_segment_distance(c[0], c[1], *path) >= clear + c[2] for c in arena.circles):
                arena.movers.append((ax, ay, bx, by, g.mover_radius, float(rng.uniform(*g.mover_speed))))
                break
    return arena


def _segment_segment_gap(a, b):
    if segments_cross(a, b):
        return 0.0
    return min(point_segment_distance(*a[:2], *b), point_segment_distance(*a[2:4], *b),
               point_segment_distance(*b[:2], *a), point_segment_distance(*b[2:4], *a))


def _segment_rect_gap(seg, rect):
    return min(_segment_segment_gap(seg, s[:4]) for s in rect_segments(rect, 0)) \
        if not (rect[0] <= seg[0] <= rect[2] and rect[1] <= seg[1] <= rect[3]) else 0.0


def clearance_grid(arena, resolution=0.1):
    """Distance from every cell centre to the nearest static obstacle (segments and circles) and
    whether the centre lies inside a zone or obstacle rectangle."""
    xs = (np.arange(int(math.ceil(arena.width / resolution))) + 0.5) * resolution
    ys = (np.arange(int(math.ceil(arena.height / resolution))) + 0.5) * resolution
    px, py = np.meshgrid(xs, ys)
    best = np.full(px.shape, np.inf)
    for x1, y1, x2, y2, _ in arena.segments:
        ex, ey = x2 - x1, y2 - y1
        length = ex * ex + ey * ey
        t = np.zeros_like(px) if length <= 0 else np.clip(((px - x1) * ex + (py - y1) * ey) / length, 0, 1)
        best = np.minimum(best, np.hypot(px - (x1 + t * ex), py - (y1 + t * ey)))
    for x, y, r in arena.circles:
        best = np.minimum(best, np.hypot(px - x, py - y) - r)
    inside = np.zeros(px.shape, dtype=bool)
    for x0, y0, x1, y1, _ in arena.rects:
        inside |= (px >= x0) & (px <= x1) & (py >= y0) & (py <= y1)
    return xs, ys, best, inside


def _place_pairs(arena, rng, g):
    xs, ys, clearance, inside = clearance_grid(arena)
    passable = (clearance > ROBOT_RADIUS + 0.05) & ~inside
    # the largest connected free region (4-neighbour flood fill)
    label = np.full(passable.shape, -1, dtype=np.int32)
    sizes = []
    for start in zip(*np.nonzero(passable)):
        if label[start] >= 0:
            continue
        index, queue, count = len(sizes), deque([start]), 0
        label[start] = index
        while queue:
            r, c = queue.popleft()
            count += 1
            for nr, nc in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                if 0 <= nr < label.shape[0] and 0 <= nc < label.shape[1] and passable[nr, nc] and label[nr, nc] < 0:
                    label[nr, nc] = index
                    queue.append((nr, nc))
        sizes.append(count)
    if not sizes:
        return False
    region = label == int(np.argmax(sizes))
    candidate = region & (clearance > ROBOT_RADIUS + 0.20)
    px, py = np.meshgrid(xs, ys)
    for ax, ay, bx, by, r, _ in arena.movers:     # never start or stop on a walking path
        ex, ey = bx - ax, by - ay
        t = np.clip(((px - ax) * ex + (py - ay) * ey) / (ex * ex + ey * ey), 0, 1)
        candidate &= np.hypot(px - (ax + t * ex), py - (ay + t * ey)) > r + ROBOT_RADIUS + 0.2
    cells = np.argwhere(candidate)
    if len(cells) < 40:
        return False
    points = np.stack((xs[cells[:, 1]], ys[cells[:, 0]]), axis=1)
    for k in range(PAIRS):
        want_blocked = k % 2 == 0
        chosen = None
        for _ in range(300):
            s, e = points[int(rng.integers(len(points)))], points[int(rng.integers(len(points)))]
            d = math.dist(s, e)
            if not g.min_goal_distance <= d <= g.max_goal_distance:
                continue
            chosen = (float(s[0]), float(s[1]), float(e[0]), float(e[1]))
            if line_blocked(arena, chosen) == want_blocked:
                break
        if chosen is None:
            return False
        arena.pairs.append(chosen)
    return True


def line_blocked(arena, pair):
    """Is the straight line between start and goal blocked (for the robot's width)?"""
    seg = pair[:4]
    for s in arena.segments:
        if _segment_segment_gap(seg, s[:4]) < ROBOT_RADIUS:
            return True
    return any(point_segment_distance(c[0], c[1], *seg) < c[2] + ROBOT_RADIUS for c in arena.circles)


@lru_cache(maxsize=16)
def packed(seeds, scenario='mixed'):
    """Arenas for a tuple of seeds as padded NumPy arrays (see the module docstring), drawn from
    the training grammar ('mixed', the default) or for one of the comparison's SCENARIOS."""
    if scenario not in SCENARIOS:
        raise ValueError(f'unknown scenario {scenario!r}')
    if scenario == 'emergency':
        return packed(seeds, 'dynamic')
    if scenario == 'static':
        out = {k: v.copy() for k, v in packed(seeds, 'dynamic').items()}
        out['movers'][:] = 0.
        out['mover_count'][:] = 0
        for array in out.values():
            array.setflags(write=False)
        return out
    grammar = GRAMMAR if scenario == 'mixed' else SCENARIO_GRAMMAR
    count = len(seeds)
    out = dict(segments=np.zeros((count, MAX_SEGMENTS, 4)), kinds=np.zeros((count, MAX_SEGMENTS), np.int32),
               segment_count=np.zeros(count, np.int32), circles=np.zeros((count, MAX_CIRCLES, 3)),
               circle_count=np.zeros(count, np.int32), movers=np.zeros((count, MAX_MOVERS, 6)),
               mover_count=np.zeros(count, np.int32), pairs=np.zeros((count, PAIRS, 4)),
               size=np.zeros((count, 2)), seeds=np.asarray(seeds, np.int64))
    for a, seed in enumerate(seeds):
        arena = generate(seed, grammar)
        if len(arena.segments) > MAX_SEGMENTS or len(arena.circles) > MAX_CIRCLES:
            raise RuntimeError(f'arena {seed} exceeds the packed limits')
        out['segment_count'][a] = len(arena.segments)
        for k, s in enumerate(arena.segments):
            out['segments'][a, k] = s[:4]
            out['kinds'][a, k] = s[4]
        out['circle_count'][a] = len(arena.circles)
        for k, c in enumerate(arena.circles):
            out['circles'][a, k] = c
        out['mover_count'][a] = len(arena.movers)
        for k, m in enumerate(arena.movers):
            out['movers'][a, k] = m
        out['pairs'][a] = arena.pairs
        out['size'][a] = arena.width, arena.height
    for array in out.values():
        array.setflags(write=False)
    return out


def draw(arena, path=None, ax=None):
    """Plot an arena (and optionally one or more trajectories) with matplotlib."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle

    ax = ax or plt.gca()
    for x0, y0, x1, y1, kind in arena.rects:
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, color='orange' if kind else 'k', alpha=.5 if kind else 1))
    for x1, y1, x2, y2, kind in arena.segments:
        ax.plot([x1, x2], [y1, y2], color='orange' if kind else 'k', lw=1.5)
    for x, y, r in arena.circles:
        ax.add_patch(Circle((x, y), r, color='k'))
    for ax_, ay, bx, by, r, _ in arena.movers:
        ax.plot([ax_, bx], [ay, by], 'm--', lw=1)
    for track in (path or []):
        track = np.asarray(track)
        ax.plot(track[:, 0], track[:, 1], lw=1)
    ax.set_aspect('equal')
    ax.set_xlim(-.3, arena.width + .3)
    ax.set_ylim(-.3, arena.height + .3)
    ax.set_title(f'arena {arena.seed}')
    return ax
