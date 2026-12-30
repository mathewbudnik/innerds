"""A slice of the organ of Corti, 0.1 mm long, 200 times as large, all drawn by rule from the numbers in look.md section 6 and
the plan of Gray 931. Laid out in micrometers: a outward from the rim of the bony shelf, s along the spiral, h up toward the
upper duct. Writes tmp/corti.npz (part|tissue|v, f, n, d). Run: python3 models/inside/ear/corti.py"""
import os, sys
import numpy as np
from scipy import ndimage as nd
from scipy.interpolate import PchipInterpolator
from scipy.spatial import Delaunay
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from contour import Box, contour, normals, pack, volume
from rods import flow, rod, unit

HERE = os.path.dirname(os.path.abspath(__file__))
TIMES = .2                                                                   # mm in the model for one micrometer: 200 times life size
PLACE = np.array([-6., -6., -190.])                                        # where its rim of the shelf stands, clear of the ear
LONG = 100.                                                                  # the slice, 0.1 mm
rng = np.random.default_rng(11)
bags = {}


def put(part, tissue, v, f, d=None, n=None):
    """Collect a shape given in (a, s, h)."""
    v = np.asarray(v, float)
    if volume(v, f) < 0:
        f = np.asarray(f)[:, ::-1]
    bags.setdefault((part, tissue), []).append((v, np.asarray(f), None if d is None else np.asarray(d, float), n))


def cell(part, tissue, line, wide, long_, around=16, count=None, bumps=None):
    """A cell along a line (a, s, h): half widths across the slice and along it."""
    line = np.asarray(line, float)
    if count:
        k0 = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
        line, k = flow(line, count, 0)
        wide, long_ = np.interp(k / k[-1], k0 / k0[-1], np.broadcast_to(wide, len(k0))), np.interp(k / k[-1], k0 / k0[-1], np.broadcast_to(long_, len(k0)))
    v, f, d = rod(line, long_, wide, (1, 0, 0), around, bumps=bumps)
    put(part, tissue, v, f, d)


def slab(part, tissue, outline, s0=0., s1=LONG, steps=2, bend=None):
    """A shape of one outline (a, h) all through the slice."""
    q = np.asarray(outline, float)
    m = len(q)
    s = np.linspace(s0, s1, steps)
    v = np.concatenate([np.stack([q[:, 0], np.full(m, t), q[:, 1]], 1) for t in s])
    if bend is not None:
        v = bend(v)
    i, j = np.meshgrid(np.arange(steps - 1), np.arange(m), indexing='ij')
    a, b, c, e = i * m + j, i * m + (j + 1) % m, (i + 1) * m + (j + 1) % m, (i + 1) * m + j
    f = np.stack([a, b, c, a, c, e], -1).reshape(-1, 3)
    tri = Delaunay(q).simplices
    mid = q[tri].mean(1)
    p1, p2 = q, np.roll(q, -1, 0)
    hit = ((p1[:, 1] > mid[:, 1:]) != (p2[:, 1] > mid[:, 1:])) & (mid[:, :1] < (p2[:, 0] - p1[:, 0]) * (mid[:, 1:] - p1[:, 1]) / (p2[:, 1] - p1[:, 1] + 1e-12) + p1[:, 0])
    tri = tri[hit.sum(1) % 2 == 1]
    (x1, y1), (x2, y2) = (q[tri[:, 1]] - q[tri[:, 0]]).T, (q[tri[:, 2]] - q[tri[:, 0]]).T
    tri[x1 * y2 - x2 * y1 < 0] = tri[x1 * y2 - x2 * y1 < 0][:, ::-1]
    if (q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1]).sum() < 0:
        f = f[:, ::-1]
    n = len(v)                                                               # the two cut faces have corners of their own, so that their edges stay crisp
    put(part, tissue, np.vstack([v, v[:m], v[-m:]]), np.vstack([f, tri + n, tri[:, ::-1] + n + m]))


def smooth(outline, soft=3., gap=3.):
    """An outline with eased corners and evenly spaced points."""
    p = np.asarray(outline, float)
    q = np.vstack([p, p[:1]])
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
    m = 1500
    fine = np.stack([np.interp(np.arange(m) / m * s[-1], s, q[:, k]) for k in range(2)], 1)
    fine = nd.gaussian_filter1d(fine, soft / (s[-1] / m), axis=0, mode='wrap')
    n = int(s[-1] / gap)
    return fine[np.arange(n) * m // n]


def easy(points, count, soft=1.):
    """A thread through points without swinging out at its bends; `soft` in shares of the mean gap between them."""
    p = np.asarray(points, float)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    fine = np.stack([np.interp(np.linspace(0, s[-1], 400), s, p[:, k]) for k in range(3)], 1)
    fine = nd.gaussian_filter1d(fine, soft * 400 / len(p) / 3, axis=0, mode='nearest')
    fine[0], fine[-1] = p[0], p[-1]
    return fine[np.linspace(0, 399, count).astype(int)]


line2 = lambda p, q, s, n=2: np.array([[p[0] + (q[0] - p[0]) * t, s, p[1] + (q[1] - p[1]) * t] for t in np.linspace(0, 1, n)])
ceiling = PchipInterpolator([10, 24, 36, 50, 70, 88, 106, 125], [66, 69, 70.6, 71.6, 77, 83.5, 89.5, 95])      # the plate the hairs stand on

# ---------------------------------------------------------------- the shelf, the cushion on it, the membrane
slab('hearing-organ', 'shelf bone', smooth([[-178, -13], [-120, -11], [-60, -8], [-14, -4], [-2, -1], [-2, 1], [-20, 2.5], [-70, 2.5], [-178, 1]], 1.6, 2.6))
slab('hearing-organ', 'shelf bone', smooth([[-178, -48], [-120, -42], [-60, -27], [-20, -11], [-1, -3.5], [-1, -6], [-18, -17], [-60, -36], [-120, -53], [-178, -60]], 1.6, 2.6))
def teeth(v):
    """The lip of the cushion is notched like a row of teeth [Gray p. 1056 and plate 930]."""
    near = np.exp(-((v[:, 0] + 52) / 13) ** 2) * np.clip((v[:, 2] - 60) / 12, 0, 1)
    top = np.exp(-((v[:, 0] + 72) / 26) ** 2) * np.clip((v[:, 2] - 74) / 5, 0, 1)
    wave = np.cos(v[:, 1] / LONG * 2 * np.pi * 9)
    return v + np.stack([near * 2.6 * wave, 0 * wave, top * .9 * wave], 1)


slab('hearing-organ', 'cushion', smooth([[-178, 1.6], [-178, 74], [-150, 80], [-110, 82], [-72, 82], [-50, 78], [-49, 74], [-68, 68], [-86, 52], [-92, 32], [-84, 15], [-66, 7], [-40, 5], [-16, 4], [-6, 1.6]], 3, 3), steps=81, bend=teeth)
fine = np.linspace(-3, 246, 96)
sag = lambda a: -1.6 * np.sin(np.clip((a + 3) / 249, 0, 1) * np.pi)
top, bottom = np.stack([fine, sag(fine) + .1], 1), np.stack([fine, sag(fine) - np.interp(fine, [0, 100, 125, 240], [1.3, 1.4, 2.4, 2.0])], 1)[::-1]
slab('basilar-membrane', 'floor', np.vstack([bottom, top]))
for s in np.arange(1.2, LONG, 2.4):                                          # its fibers run outward, side by side
    a = np.linspace(2, 244, 16)
    r = np.interp(a, [2, 100, 125, 244], [.45, .5, .85, .7])
    p = np.stack([a, np.full(16, s) + rng.normal(0, .18, 16), sag(a) - np.interp(a, [0, 100, 125, 240], [1.3, 1.4, 2.4, 2.0])], 1)
    v, f, d = rod(p, r, r, (0, 0, 1), 5)
    put('basilar-membrane', 'floor fibers', v, f, d)

# ---------------------------------------------------------------- hair cells
INNER = 8.7                                                                  # one inner hair cell every 8.7 micrometers [Rask-Andersen]
inner = [(LONG - 10 * INNER) / 2 + i * INNER for i in range(11)]
OUTER = 8.25
outer = [[(LONG - 11 * OUTER) / 2 + (i + (.25 if row % 2 else -.25)) * OUTER for i in range(12)] for row in range(3)]
IB, IT = np.array([4.5, 29.]), np.array([24., 69.5])
for s in inner:
    j = rng.normal(0, .35, 3)
    p = line2(IB + j[:2], IT, s, 9)
    p[:, 0] -= 2.2 * np.sin(np.linspace(0, 1, 9) * np.pi)                    # a flask, bowed a little
    p[-3:] = [[22.6, s, 61.5], [23.7, s, 66], [IT[0], s, IT[1]]]             # its top stands level in the plate
    cell('inner-hair-cells', 'inner hair cell', p, [2.6, 4.7, 5.6, 5.8, 5.2, 4.2, 3.7, 3.9, 4.3], [2.1, 3.5, 3.95, 4.0, 3.8, 3.3, 2.9, 3.1, 3.8], 18, 22)
TOPS, FEET = [(70, 77.3), (88, 83.8), (106, 89.8)], [(98, 23.5), (116.5, 29.5), (135, 35.5)]
for row in range(3):
    t, b = np.array(TOPS[row]), np.array(FEET[row])
    for s in outer[row]:
        p = line2(b, t, s, 8)
        p[:, 0] += 1.2 * np.sin(np.linspace(0, 1, 8) * np.pi)
        cell('outer-hair-cells', 'outer hair cell', p, [2.6, 3.7, 3.9, 3.7, 3.55, 3.5, 3.5, 3.6], [2.6, 3.7, 3.9, 3.7, 3.55, 3.5, 3.5, 3.6], 16, 18)


def hairs(part, foot, places, lean):
    """A tuft: for each hair its foot on the cell's top (across, along), its height; hairs taper at the foot and end round."""
    for x, y, tall, thick in places:
        up = np.array([lean[0], 0, lean[1]])
        across = np.array([lean[1], 0, -lean[0]])
        p0 = foot + across * x + np.array([0, y, 0])
        v, f, d = rod(np.array([p0 - up * .3, p0 + up * tall * .94, p0 + up * tall]), np.array([.75, 1, .5]) * thick, np.array([.75, 1, .5]) * thick, (0, 1, 0), 4)
        put(part, 'hairs', v, f[(f != 12).all(1)])


for s in inner:                                                              # 45 hairs in three nearly straight rows, the tallest toward the outer side
    foot = np.array([IT[0], s, IT[1] + .2])
    place = []
    for k, (x, tall) in enumerate([(-1.5, 2.4), (-.35, 3.8), (.85, 5.6)]):
        n = 15
        y = np.linspace(-3.4, 3.4, n) + (.12 if k % 2 else 0)
        place += [(x - .45 * (abs(q) / 3.4) ** 2 + rng.normal(0, .03), q, tall * rng.uniform(.96, 1.04), .22) for q in y]
    hairs('inner-hair-cells', foot, place, unit([-.02, 1.]))
slope = lambda a: unit([-(ceiling(a + 2) - ceiling(a - 2)) / 4, 1])
for row in range(3):                                                         # three rows in a V, its point toward the outer side
    for s in outer[row]:
        foot = np.array([TOPS[row][0], s, TOPS[row][1] + .2])
        place = []
        for x, tall in ((-1.3, 1.7), (-.4, 2.9), (.5, 4.4)):
            for q in np.linspace(-1, 1, 13):
                place.append((x + 2.7 * (1 - abs(q)) - 1.25, q * 2.5, tall * rng.uniform(.97, 1.03), .21))
        hairs('outer-hair-cells', foot, place, slope(TOPS[row][0]))

# ---------------------------------------------------------------- the cells that hold them
for s in (np.arange(20) + .5) * LONG / 20:                                   # nearly 6,000 inner and 4,000 outer pillars to 3,400 inner hair cells: 20 and 13 in this slice
    cell('supporting-cells', 'pillar', [[2.5, s, .2], [4.5, s, 1.6], [8, s, 7], [19, s, 27], [31, s, 49], [37.5, s, 60], [41, s, 63.8], [45, s, 66.4]], [4.2, 3.8, 2.1, 1.5, 1.6, 2.6, 3.8, 2.2], [2.35, 2.3, 1.7, 1.35, 1.45, 2.1, 2.4, 2.3], 10, 20)
for s in (np.arange(13) + .5) * LONG / 13:
    cell('supporting-cells', 'pillar', [[112.5, s, .2], [109.5, s, 1.8], [104, s, 7], [85, s, 25], [65, s, 44], [55, s, 54], [51, s, 60], [52.5, s, 64.6], [58, s, 68.8]], [4.4, 4.0, 2.2, 1.5, 1.6, 2.6, 4.4, 3.0, 1.4], [3.6, 3.5, 2.3, 1.5, 1.7, 2.7, 3.6, 3.5, 3.0], 10, 22)
for row in range(3):                                                         # one beneath each outer hair cell, with a thin finger up to the plate
    fx, fh = FEET[row]
    foot_a = [122.5, 141.5, 160.5][row]
    for i, s in enumerate(outer[row]):
        cell('supporting-cells', 'holding cell', [[foot_a + 1.5, s, .2], [foot_a, s, 2], [foot_a * .72 + fx * .28, s, fh * .28], [foot_a * .4 + fx * .6, s, fh * .55], [fx + 3.4, s, fh - 6.5], [fx + .9, s, fh - 2.2], [fx - .6, s, fh + 1.6]],
             [3.6, 4.4, 5.2, 5.0, 4.6, 4.9, 4.4], [3.3, 3.9, 4.0, 4.0, 4.0, 4.0, 3.95], 14, 16)
        to = s + 1.5 * OUTER
        if to < LONG - 1.5:
            ta = TOPS[row][0] + 9.3
            cell('supporting-cells', 'holding cell', [[fx + 5.6, s + .8, fh - 6], [fx + 6.4, s + 2.6, fh + 4], [(fx + ta) / 2 + 2.6, (s + to) / 2 + .8, (fh + ceiling(ta)) / 2], [ta + .4, to, ceiling(ta) - 3], [ta, to, ceiling(ta) - .4]], [1.7, .95, .8, .95, 2.4], [1.7, .95, .8, .95, 2.4], 8, 14)
for s in (np.arange(11) + .5) * LONG / 11:                                   # around the inner hair cells, on the side of the core
    j = rng.normal(0, .5, 4)
    cell('supporting-cells', 'holding cell', [[-9, s, 2.2], [-9.5 + j[0], s, 12], [-7.5, s, 28], [-1, s, 45], [7, s, 57 + j[1]], [12.5, s, 64], [15.5, s, 67.2]], [5.5, 6.8, 7.0, 6.2, 5.4, 4.4, 2.2], [4.5, 4.9, 4.95, 4.9, 4.8, 4.4, 3.0], 14, 18)
def layer(tissue, near, far, roof, rows, count, step=1.1, depth=1.1):
    """Cells side by side without gaps: one body between the lines `near` and `far` (each [[a, h], ...]) and under `roof`, with a shallow furrow
    where two cells meet. `rows` of them across, `count` in each."""
    near, far, roof = (np.asarray(q, float) for q in (near, far, roof))
    b = Box((min(near[:, 0].min(), far[:, 0].min()) - 3, -2, -2), (max(near[:, 0].max(), far[:, 0].max()) + 3, LONG + 2, roof[:, 1].max() + 3), step)
    A, B, Hh = (q.astype(np.float32) for q in np.meshgrid(*b.axes, indexing='ij'))
    lo, hi = np.interp(Hh, near[:, 1], near[:, 0]), np.interp(Hh, far[:, 1], far[:, 0])
    u = (A - lo) / (hi - lo).clip(2) * rows                                  # which cell it is, across
    wide = ((hi - lo) / rows).clip(2)
    best, second = np.full(A.shape, 1e9, np.float32), np.full(A.shape, 1e9, np.float32)
    for i in range(-1, rows + 1):
        for j in range(-1, count + 1):
            at_u, at_s = i + .5 + rng.uniform(-.14, .14), (j + .5 + (.25 if i % 2 else -.25) + rng.uniform(-.12, .12)) * LONG / count
            d = np.hypot((u - at_u) * wide, B - at_s)
            second = np.where(d < best, best, np.minimum(second, d))
            best = np.minimum(best, d)
    furrow = depth * np.exp(-((second - best) / 2.6) ** 2)
    top = np.interp(A, roof[:, 0], roof[:, 1])
    lean = np.sqrt(1 + (np.gradient(np.interp(b.axes[0], roof[:, 0], roof[:, 1]), step)[:, None, None]) ** 2)
    ease = lambda x, y, k: np.maximum(x, y) + np.maximum(k - abs(x - y), 0) ** 2 / (4 * k)
    body = ease(ease((Hh - top) / lean, lo - A, 5.), A - hi, 5.)
    v, f, _ = contour([nd.gaussian_filter((body + furrow).astype(np.float32), .8), .3 - Hh, .6 + furrow * .5 - B, B - LONG + .6 + furrow * .5], b)
    put('supporting-cells', tissue, v, f)


layer('low cell', [[-60, 0], [-58, 30]], [[-13.5, 0], [-15.5, 12], [-13, 30]], [[-60, 15], [-46, 16.5], [-30, 19.5], [-20, 24], [-13, 27]], 4, 10)
layer('tall cell', [[167.5, 0], [163, 14], [147, 42], [129, 76], [120.5, 92], [120.5, 115]], [[217, 0], [217, 115]], [[118, 90], [124, 98], [132, 104.5], [143, 109], [156, 111], [170, 108], [184, 98], [197, 80], [208, 57], [217, 34]], 6, 9)      # the hump of tall cells, one rounded mass [Gray fig. 931]
layer('low cell', [[215.5, 0], [215.5, 40]], [[245, 0], [245, 40]], [[214, 33], [222, 26], [232, 20], [245, 16]], 3, 10)
box = Box((14, -1, 62), (121, LONG + 1, 97), .8)                              # the plate at the top, with a round hole for each hair cell
A, B, Hh = np.meshgrid(*box.axes, indexing='ij')
hole = np.full(A.shape[:2], 9.)
for a0, places, ra, rs in [(IT[0], inner, 4.0, 3.5)] + [(TOPS[r][0], outer[r], 3.3, 3.3) for r in range(3)]:
    for s in places:
        hole = np.minimum(hole, (np.hypot((A[..., 0] - a0) / ra, (B[..., 0] - s) / rs) - 1) * ra)
level = ceiling(A[..., 0])[..., None]
v, f, label = contour([Hh - level - .1, level - 1.2 - Hh, -np.repeat(hole[..., None], A.shape[2], 2), 17 - A, A - 117, .6 - B, B - LONG + .6], box)
for k in range(label.max() + 1):                                             # top and bottom take the light as the plain curved sheet they are, whatever the triangles round the holes do
    if (label == k).any():
        a_, b_ = pack(v, f[label == k])
        rise_ = (ceiling(a_[:, 0] + 3) - ceiling(a_[:, 0] - 3)) / 6
        put('supporting-cells', 'plate', a_, b_, n=unit(np.stack([-rise_, 0 * rise_, 1 + 0 * rise_], 1)) * (1 if k == 0 else -1) if k < 2 else None)

# ---------------------------------------------------------------- nerve fibers: 10 to each inner hair cell, a few across the tunnel to the outer ones
for i, s in enumerate(inner):
    for k in range(10):
        u, w = rng.uniform(-1, 1, 2)
        s0 = s + 4 * u + rng.normal(0, .8)
        h0 = np.interp(k, [0, 9], [-17, -42]) + rng.normal(0, 1.2)
        side = 2 * np.pi * k / 10 + rng.uniform(-.2, .2)
        end = np.array([IB[0] + 3.6 * np.cos(side) + 1.5, s + 2.9 * np.sin(side), IB[1] + 1.5 + 3.4 * (1 + np.cos(side + 2.2)) * .8])
        p = easy([[-178, s0 + rng.normal(0, 1.5), h0], [-120, s0 + rng.normal(0, 1.5), h0 * .86], [-62, s0, h0 * .5 - 3], [-22, s + 1.6 * u, -8.2 + .8 * w], [-4, s + .9 * np.sin(side), -2.4 + .7 * np.cos(side)], [-.6, s + 1.2 * np.sin(side), 5], [end[0] - 1.5, s + 2.2 * np.sin(side), 17], end], 15, .8)
        v, f, d = rod(p, .62, .62, (0, 1, 0), 5)
        put('hearing-fibers', 'nerve fiber', v, f, d)
gaps = (np.arange(1, 20)) * LONG / 20                                        # between the inner pillars
for i, (g, row, c) in enumerate(((2, 0, 1), (5, 1, 3), (8, 2, 4), (11, 0, 7), (14, 1, 9), (17, 2, 10))):
    s, to = gaps[g], outer[row][c]
    fx, fh = FEET[row]
    fence = (np.arange(1, 13)) * LONG / 13
    between = fence[abs(fence - (s + to) / 2).argmin()]
    p = easy([[-178, s, -30], [-100, s, -24], [-22, s, -9], [-3, s, -2.4], [5, s, 9], [13, s, 19], [50, (s + between) / 2, 23], [88, between, 21], [fx - 4.5, (between + to) / 2, fh - 3], [fx - 3.4, to, fh + 3]], 34, .9)
    v, f, d = rod(p, .72, .72, (0, 1, 0), 6)
    put('hearing-fibers', 'nerve fiber', v, f, d)

# ---------------------------------------------------------------- the clear flap: fixed on the cushion, over all the hair cells, its free edge lifted a little
tips = [(TOPS[r][0], TOPS[r][1] + 4.35) for r in range(3)]
under = [[-112, 82.4], [-72, 82.6], [-48, 80.5], [-28, 78], [0, 77], [IT[0] + .9, IT[1] + 5.6 + 1.3], [44, 79.5], *[[a, h] for a, h in tips], [122, 99.5], [140, 110]]
over = [[143, 113], [132, 114.5], [112, 113.5], [84, 112], [48, 109], [10, 104], [-30, 98], [-72, 90], [-112, 84.4]]
slab('covering-membrane', 'flap', smooth(np.vstack([under, over]), 1.6, 3.2), 1.0, LONG - 1.0, 9)

out = {}
for (part, tissue), shapes in bags.items():
    at, V, F, D, N = 0, [], [], [], []
    for v, f, d, n in shapes:
        V.append(v)
        F.append(f + at)
        D.append(np.tile([1., 0, 0], (len(v), 1)) if d is None else d)
        N.append(normals(v, f) if n is None else n)
        at += len(v)
    v, f, d, n = np.concatenate(V), np.concatenate(F), np.concatenate(D), np.concatenate(N)
    v = PLACE + v * TIMES                                                    # a to the viewer's right, s away from the viewer, h up: the order (a, s, h) keeps the hand
    key = f'{part}|{tissue}'
    out[f'{key}|v'], out[f'{key}|f'], out[f'{key}|n'] = v.astype(np.float32), f.astype(np.int32), n.astype(np.float32)
    if 'fiber' in tissue:
        out[f'{key}|d'] = d.astype(np.float32)
    print(f'{key}: {len(shapes)} pieces, {len(f)} triangles')
np.savez(f'{HERE}/tmp/corti.npz', **out)
print('organ of Corti', sum(len(out[k]) for k in out if k.endswith('|f')), 'triangles')
