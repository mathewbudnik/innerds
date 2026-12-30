"""The arteries at the base of the brain and the thickest nerve roots, drawn by rule: courses by hand after Gray 1918 and
Cunningham 1920 (vol. 3, 373 to 394), pushed out until they lie on the surface.

    python3 models/inside/brain/base.py        reads tmp/folds-*.npz, writes tmp/base.npz

Measured widths: basilar artery 4.2 mm (PMC11811384), middle cerebral artery 3 mm (PMC8751500), nerves II 4.3 (PMC6851876), III 2.0
(PMC2262868), V 5.6, VI 1.3 mm (look.md, section 2). The other widths are set by eye between those. The arteries are one shape,
so that each branch grows out of its stem, and run out thin where the painted ones on the cerebellum go on (paint.py). The four that
come up from the neck are cut open. A nerve is a bundle of strands that spreads where it leaves the brain, as in the photographs.
"""
import sys
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree
import blocks as B
from blocks import ease, melted, rope, rounded
from mesh import thin, used

sys.path.insert(0, f'{B.HERE}/..')
from shapes import along, join, smooth_path  # noqa: E402

box = B.Box(.5, np.array([-48, -62, -82]) * 2, np.array([48, 45, 8]) * 2)
p = np.stack(np.meshgrid(*(box.axis(k).ravel() for k in range(3)), indexing='ij')).astype(np.float32)
solid = np.full(box.n, 3., np.float32)
for name in ('left', 'right', 'stem', 'cerebellum'):
    z = np.load(f'{B.HERE}/tmp/folds-{name}.npz')
    q = p * np.array([-1 if name == 'right' else 1, 1, 1])[:, None, None, None]
    a = nd.map_coordinates(np.clip(z['pial'], -3, 3).astype(np.float32), [q[k] / z['h'] - z['lo'][k] for k in range(3)], order=1, cval=3.)
    solid = np.minimum(solid, a)
solid = np.minimum(solid, box.load(B.shapes_of('optic-chiasm'), whole=True))
solid = nd.gaussian_filter(np.minimum(solid, B.closing(solid < 0, 2., .5)), 1.)


def lay(way, r, sink=.75, step=1.2, dive=False, of=None):
    """A course through some points, pushed out until its middle is `sink` radii from the surface; dive: its end goes under it; of:
    the course that it branches from."""
    way = np.array(way, float)
    if of is not None:
        way[0] = of[0][cKDTree(of[0]).query(way[0])[1]]
    n = max(int(np.linalg.norm(np.diff(way, axis=0), axis=1).sum() / step), 6)
    q = smooth_path(way, n)
    r = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(np.atleast_1d(r))), np.atleast_1d(r))
    sink = r * (sink - dive * 2.2 * ease(np.linspace(0, 1, n), .8, 1))
    for i in range(14):
        s = q / .5 - box.lo
        g = np.stack([B.sample(solid, s + d) - B.sample(solid, s - d) for d in np.eye(3)], 1)
        push = (sink - B.sample(solid, s)).clip(-.3 * dive * ease(np.linspace(0, 1, n), .7, .85), .6)
        push[0], push[-1] = 0, push[-1] * dive
        q = q + push[:, None] * g / np.linalg.norm(g, axis=1, keepdims=True).clip(1e-6)
        q[1:-1] = q[1:-1] * .5 + (q[:-2] + q[2:]) * .25
    return q, r


def mesh(name, box, f, error, bend):
    v, t = B.surface(f)
    n = np.stack([B.sample(f, v + d) - B.sample(f, v - d) for d in np.eye(3) * .8], 1)
    n /= np.linalg.norm(n, axis=1, keepdims=True).clip(1e-9)
    v = ((v + box.lo) * box.h).astype(np.float32)
    return used(v, thin(name, v, n, [t], np.zeros(len(v), bool), error, bend)[0], n)


# ---- arteries
basilar = lay([[0, -9, -50], [1.4, -13.5, -45], [.3, -15, -37], [-1.1, -14.6, -28], [0, -13.5, -20.5]], [2.1, 2.1, 1.95], .8)
ways, stumps = [basilar], []
for s, wide in ((1, 1.55), (-1, 1.35)):                             # the two vertebral arteries are seldom alike
    m = lambda *way: np.array(way, float) * [s, 1, 1]
    vertebral = lay(m([8.2, 1, -69.5], [7, -4, -65], [4.6, -7.5, -58], [2, -9, -52.5], [0, -9.5, -49]), [wide, wide, wide * 1.05])
    ways += [
        vertebral,
        lay(m([0, -13.5, -21], [5, -14.8, -19.6], [11, -14, -20.5], [18, -9, -21], [21.5, 0, -20], [21, 8, -18], [18.5, 14, -15]), [1.35, 1.15, 1, .75, .4], dive=True, of=basilar),  # posterior cerebral
        lay(m([0, -14, -23.5], [6, -14.8, -23.6], [14, -11.5, -25], [20.5, -4, -26.5], [22.5, 5, -25], [20, 14, -21]), [.85, .72, .6, .5, .34], dive=True, of=basilar),              # upper cerebellar
        lay(m([.4, -14.5, -41], [7, -13.5, -45], [15, -9.5, -47], [23, -3, -47], [30, 2, -46.5]), [.62, .55, .48, .34], dive=True, of=basilar),                                       # lower front cerebellar
        lay(m([7.2, -3.5, -65.5], [10, 2, -66], [10, 8, -66], [8, 14, -66], [9, 22, -66]), [.75, .65, .52, .34], dive=True, of=vertebral),                                               # lower back cerebellar
        lay(m([10.4, -20.8, -25.4], [10.2, -24, -21.4], [11, -25.5, -17]), [1.9, 1.85, 1.7]),                                                # inner carotid
        lay(m([11, -25.5, -17], [17, -26.6, -16.5], [24, -26, -15.5], [31, -25, -12], [36, -23, -7]), [1.6, 1.5, 1.45, 1.35]),                                # middle cerebral
        lay(m([11, -25.5, -17], [7.5, -31, -13], [3.5, -36, -12], [1.6, -40, -11], [1.2, -46, -7]), [1.3, 1.2, 1.1, 1.]),                               # front cerebral
        lay(m([10.5, -24.5, -18], [9.5, -19, -19.5], [8.5, -14.5, -20]), [.7, .55, .7]),                                                             # back link
    ]
    stumps += [ways[-9], ways[-4]]
ways.append(lay([[1.9, -38, -11.8], [0, -38.6, -11.9], [-1.9, -38, -11.8]], .6))                                                                  # front link
b = B.Box(.26, np.floor(np.array([-39, -50, -73]) / .26).astype(int), np.ceil(np.array([39, 26, -3]) / .26).astype(int))
f = np.full(b.n, 9., np.float32)
for q, r in ways:
    f = melted(f, rope(b, q, r), .6)
x, y, zz = (b.axis(k) for k in range(3))
for q, r in stumps:                                                 # cut straight, with the hollow showing
    d = (q[0] - q[2]) / np.linalg.norm(q[0] - q[2])
    past = (x - q[0][0]) * d[0] + (y - q[0][1]) * d[1] + (zz - q[0][2]) * d[2]
    close = np.sqrt((x - q[0][0]) ** 2 + (y - q[0][1]) ** 2 + (zz - q[0][2]) ** 2) < 3.2 * r[0]
    hollow = rope(b, np.stack([q[0] - 2.6 * d, q[0] + 3 * d]), [.35 * r[0], .7 * r[0]])
    f = np.where(close, rounded(rounded(f, past, .25), -hollow, .2), f)
v, t, n = mesh('base-arteries', b, f, .07, .24)
out = {'arteries.v': v, 'arteries.f': t, 'arteries.n': n}


# ---- nerve roots
def nerve(way, r, strands, spread, name, seed, sink=.9):
    """A bundle: r, its radius along the way; spread, how many times as wide it is where it leaves the brain."""
    rng = np.random.default_rng(seed)
    q, r = lay(way, r, sink, .7)
    at = q[0] / .5 - box.lo
    inward = -np.array([B.sample(solid, (at + d)[None])[0] - B.sample(solid, (at - d)[None])[0] for d in np.eye(3)])
    q = np.r_[[q[0] + 2.4 * inward / np.linalg.norm(inward)], q]                                   # the root goes in
    r, t = np.r_[r[0], r], along(q)
    s = np.linspace(0, 1, len(q))
    e = np.cross(t, [0, 0, 1])
    e /= np.linalg.norm(e, axis=1, keepdims=True)
    g = np.cross(t, e)
    fine = .86 / strands ** .5
    lines = []
    for j in range(strands):
        a, c = ((j + .5) / strands) ** .5, 2.4 * j + seed
        wide = (r * (1 - .8 * fine) * (1 + (spread - 1) * (1 - ease(s, 0, .55)) + .16 * ease(s, .75, 1)))[:, None]
        way = q + a * np.cos(c) * wide * e + a * np.sin(c) * wide * g * (1 + .35 * (1 - ease(s, 0, .5)))[:, None]
        way += .12 * nd.gaussian_filter1d(rng.standard_normal((len(q), 3)), 3, axis=0) * 3
        lines.append((way, fine))
    pts = np.concatenate([w for w, _ in lines])
    b = B.Box(.2, np.floor((pts.min(0) - 3.4) / .2).astype(int), np.ceil((pts.max(0) + 3.4) / .2).astype(int))
    f = np.full(b.n, 9., np.float32)
    for w, k in lines:
        f = melted(f, rope(b, w, np.interp(np.linspace(0, 1, len(w)), s, r) * k), .6)
    d = t[-3]                                                       # cut across at its end, with a soft edge
    f = rounded(f, sum((b.axis(k) - q[-1][k]) * d[k] for k in range(3)) + .5, .45)
    v, t2, n = mesh(name, b, f, .07, .3)
    way = np.concatenate([np.gradient(w, axis=0) for w, _ in lines])
    return v, t2, n, way[cKDTree(pts).query(v)[1]]


for word, s in (('left', 1), ('right', -1)):
    m = lambda *way: np.array(way, float) * [s, 1, 1]
    k = 0 if s > 0 else 10
    three = nerve(m([3.4, -7.2, -17.4], [4.4, -11.4, -19.9], [7, -16.6, -24], [9.4, -20.6, -27.6], [11, -24, -30]), [.95, 1, 1, 1.05], 5, 1.9, f'nerve-{word}', 1 + k)
    five = nerve(m([13.6, -4.6, -33.6], [16.4, -8.4, -33.8], [18.4, -12, -34.2], [19.4, -16, -35.4]), [2.3, 2.6, 2.8, 2.9], 12, 1.25, f'nerve-{word}', 2 + k, .55)
    six = nerve(m([4, -5, -50.6], [4.8, -10.3, -50.2], [6, -15.4, -46.6], [7.6, -19.4, -41.4], [8.6, -21.6, -37]), [.6, .65, .65], 3, 1.8, f'nerve-{word}', 3 + k)
    v, t = join(*((a[0], a[1]) for a in (three, five, six)))
    out |= {f'{word}.v': v, f'{word}.f': t, f'{word}.n': np.concatenate([a[2] for a in (three, five, six)]), f'{word}.way': np.concatenate([a[3] for a in (three, five, six)])}
np.savez(f'{B.HERE}/tmp/base.npz', **out)
print('BASE', len(out['arteries.f']), 'triangles of arteries,', len(out['left.f']) + len(out['right.f']), 'of nerve roots', flush=True)
