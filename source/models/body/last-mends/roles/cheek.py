"""The cheek (December 30, 2026): the four zygomatic muscles as flat straps, and both parotid glands with their ducts.
Writes cheek.npz, which prepare.py puts in place of the shapes there are ('<key>|v', '|f', and '|t' for the share of tendon; metres).

    tools/blender-run.sh -P models/body/last-mends/roles/cheek.py -- models/body/tmp

Bones, muscles and skin round about are read from the arrays of prepare.py in the folder named last; what is made here is
not among them, so a second run gives the same result.
Seen for it: figures 378, 508 and 1024 of Gray's Anatomy, 1918 (outline and lobules of the gland, course of the duct, the
strap from the zygomatic bone to the corner of the mouth). Sizes: zygomaticus major 8 to 10 mm wide where it begins
(Sarilita and others, Morphologie 2021); duct 46 to 49 mm long on average (Translational Research in Anatomy, 2021) and 3 mm
wide, at the front of the masseter just above the line from the tragus to the corner of the mouth (PMC13043962).
"""
import json, os, sys
import numpy as np
import openvdb as vdb
from mathutils import Vector
from mathutils.bvhtree import BVHTree

ROOT, HERE = os.getcwd(), os.path.dirname(os.path.abspath(__file__))
TMP = sys.argv[sys.argv.index('--') + 1]
sys.path[:0] = [f'{ROOT}/models/body']
import mend  # noqa: E402

W = json.load(open(f'{TMP}/welded.json'))
V, F = np.memmap(f'{TMP}/v.bin', '<f4', 'r'), np.memmap(f'{TMP}/f.bin', '<u4', 'r')
ease = lambda x, a, b: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
unit = lambda a: a / np.linalg.norm(a, axis=-1, keepdims=True).clip(1e-12)
out = {}
SIDES = (('left', 1), ('right', -1))


def shapes(*pids):
    """Everything of some parts as one mesh, in mm, on the left: a right one is mirrored first."""
    v, f, n = [], [], 0
    for s in W.values():
        if s['part'] in pids:
            v.append(np.array(V[s['v'][0] * 3:sum(s['v']) * 3], float).reshape(-1, 3) * 1000)
            f.append(np.array(F[s['f'][0] * 3:sum(s['f']) * 3], int).reshape(-1, 3) + n)
            n += len(v[-1])
    assert v, pids
    return np.concatenate(v), np.concatenate(f)


def left(side, k, *names):
    v, f = shapes(*[n if n in ('skin', 'mandible') else f'{side}-{n}' for n in names])
    return v * (k, 1, 1), f[:, ::k]


tree = lambda mesh: BVHTree.FromPolygons(mesh[0].tolist(), mesh[1].tolist())


def keep(key, k, v, f, t=None):
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    assert (mend.edges(f)[1] == 2).all() and len(np.unique(e, axis=0)) == len(e), ('open, or turned over in places', key)
    out[f'{key}|v'], out[f'{key}|f'] = (v * (k, 1, 1) / 1000).astype(np.float32), f[:, ::k].astype(np.int32)
    if t is not None:
        out[f'{key}|t'] = t.astype(np.float32)


# ------------------------------------------------------------------ the zygomatic muscles
def curve(p, n):
    """n points at even steps on a smooth line through a few (Catmull and Rom)."""
    p = np.array(p, float)
    q = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    fine = []
    for i in range(1, len(q) - 2):
        t = np.linspace(0, 1, 60, endpoint=False)[:, None]
        a, b, c, d = q[i - 1:i + 3]
        fine.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3))
    fine = np.vstack([*fine, p[-1:]])
    s = np.append(0, np.cumsum(np.linalg.norm(np.diff(fine, axis=0), axis=1)))
    return np.stack([np.interp(np.linspace(0, s[-1], n), s, fine[:, c]) for c in range(3)], 1)


def strap(side, k, name, way, wide, thick, sag):
    """A flat band. way: about where its middle line runs, from the bone to the ring of the mouth; how far out it lies comes
    from what is under it. wide: at the bone, in the middle, at the mouth. sag: how far it sinks into the
    hollow of the cheek below the straight way across it."""
    floor = tree(left(side, k, 'zygomatic-bone', 'maxilla', 'mandible', 'masseter', 'buccinator', 'levator-labii-superioris'))
    ring = tree(left(side, k, 'orbicularis-oris', 'depressor-anguli-oris'))
    vessels = tree(left(side, k, 'facial-artery', 'face-veins'))
    skin = tree(left(side, k, 'skin'))
    out_ = unit(np.array([.86, -.46, .1]))  # the way the cheek faces
    n, m = 71, 15
    S, U = np.linspace(0, 1, n), np.linspace(-1, 1, m)
    far = lambda p, what=floor: (lambda h: h[3] if h[0] is not None else 60.)(what.ray_cast(Vector(p + out_ * 40), Vector(-out_), 90))
    line = curve(way, n)
    line = line - (line @ out_ - (line @ out_).mean())[:, None] * out_  # on a plane; heights are counted from it
    ahead = unit(np.gradient(line, axis=0))
    across = unit(np.cross(ahead, out_))
    half = np.interp(S, [0, .45, 1], np.array(wide) / 2) * (1 - .3 * ease(-S, -.035, 0)) * (1 - .35 * ease(S, .955, 1))
    half = np.convolve(np.pad(half, 3, 'edge'), np.ones(7) / 7, 'valid')
    spot = line[:, None] + across[:, None] * (half[:, None] * U)[..., None]
    floor_ = np.array([[40 - far(p) for p in row] for row in spot])  # the height of what is under it
    over = np.array([[40 - far(p, ring) for p in row] for row in spot])  # the ring of the mouth: the muscle runs in under its edge
    over = np.where((over > -19) & (S[:, None] > .6), over, 99.)
    floor_[-1] = np.where(over[-1] < 99, over[-1] - 2.4, floor_[-1])
    floor_ = np.minimum(floor_, over - 1.2)
    seat = np.empty_like(floor_)
    for j in range(m):  # a taut ribbon: the lowest line without a hollow over all that lies under it
        top = []
        for i in range(n):
            while len(top) > 1 and (floor_[top[-1], j] - floor_[top[-2], j]) * (i - top[-1]) <= (floor_[i, j] - floor_[top[-1], j]) * (top[-1] - top[-2]):
                top.pop()
            top.append(i)
        seat[:, j] = np.interp(np.arange(n), top, floor_[top, j])
    seat = np.maximum(seat - sag * np.sin(np.pi * S)[:, None] ** 2, floor_)
    for _ in range(40):
        seat[:, 1:-1] = (seat[:, :-2] + 2 * seat[:, 1:-1] + seat[:, 2:]) / 4
        seat[:, 0], seat[:, -1] = 2 * seat[:, 1] - seat[:, 2], 2 * seat[:, -2] - seat[:, -3]
        seat[1:-1] = (seat[:-2] + 2 * seat[1:-1] + seat[2:]) / 4
    seat = np.maximum(seat, floor_ - .5)
    need = np.array([[40 - far(p, vessels) for p in row] for row in spot])  # the facial artery and vein pass under it: there it rises a little, over a long way
    need = np.where(need < seat + 4, need - .3 - seat, 0).clip(0).max(1)
    seat = seat + (need[None] * np.exp(-((np.arange(n)[:, None] - np.arange(n)) / 11) ** 2)).max(1)[:, None]
    # flat on top, round at the rims; it rises slowly out of the bone
    late = .035 * U ** 2 + .008 * np.sin(5.3 * U + 1)  # the middle bundles begin a little higher on the bone than those at the rims
    start, end = S[:, None] - late, 1 - S[:, None] - late - .05 * U ** 2
    body = thick * np.minimum(ease(start, -.08, .4), ease(end, -.25, .3)) * (1 - abs(U) ** 3) ** .7
    upper, lower = seat + body, seat - .5
    bed = np.pad(floor_, 2, 'edge')  # the upper end keeps to the bone and goes into it on a clear slope: a thin edge level with it would come out in chips
    bed = np.max([bed[a:n + a, b:m + b] for a in range(5) for b in range(5)], 0)
    for _ in range(10):
        bed[1:-1] = (bed[:-2] + 2 * bed[1:-1] + bed[2:]) / 4
        bed[:, 1:-1] = (bed[:, :-2] + 2 * bed[:, 1:-1] + bed[:, 2:]) / 4
    low = bed + np.interp(start, [0, .035, .11, .2], [-1.6, -1.1, .6, 1.3]) * np.where(start > .06, (1 - abs(U) ** 4) ** .5, 1)
    much = 1 - ease(start, .11, .26)
    upper, lower = upper * (1 - much) + low * much, lower * (1 - much) + (low - 1.) * much
    under = np.pad(over, ((4, 4), (0, 0)), 'edge')  # it is down a little before the edge of the ring, without a step
    upper = np.minimum(upper, np.min([under[a:n + a] for a in range(9)], 0) - .6)
    for _ in range(30):
        for h in (upper, lower):
            h[n // 3:-1] = (h[n // 3 - 1:-2] + 2 * h[n // 3:-1] + h[n // 3 + 1:]) / 4
    lower = np.minimum(lower, upper - .3)
    upper[:, [0, -1]] = lower[:, [0, -1]] = ((upper + lower) / 2)[:, [0, -1]]
    skins = np.array([[(lambda h: h[3] if h[0] is not None else 60.)(skin.ray_cast(Vector(p + out_ * 0), Vector(out_), 90)) for p in row] for row in spot + upper[..., None] * out_])
    place, points = {}, []
    rim = lambda i, j: j in (0, m - 1) or i in (0, n - 1)
    for i in range(n):
        for j in range(m):
            for q in (0, 1):
                if q and rim(i, j):
                    place[i, j, q] = place[i, j, 0]
                    continue
                place[i, j, q] = len(points)
                points.append(spot[i, j] + ((upper + lower) / 2 if rim(i, j) and 0 < j < m - 1 else (upper, lower)[q])[i, j] * out_)
    f = []
    for i in range(n - 1):
        for j in range(m - 1):
            for q in (0, 1):
                a, b, c, d = (place[x, y, q] for x, y in ((i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j)))
                two = [(a, b, c), (a, c, d)] if (i < n / 2) == (j < m / 2) else [(a, b, d), (b, c, d)]
                f += two if q else [t[::-1] for t in two]
    f, points = np.array(f), np.array(points)
    if np.einsum('ij,ij->i', points[f[:, 0]] - points[0], np.cross(points[f[:, 1]] - points[0], points[f[:, 2]] - points[0])).sum() < 0:
        f = f[:, ::-1]
    # the tendon: only the first millimeters, and it runs out between the bundles in strands
    share = np.zeros(len(points))
    for (i, j, q), x in place.items():
        share[x] = .55 * (1 - ease(start[i, j], .05, .15 + .035 * np.sin(j * 2.4) + .02 * np.sin(j * 5.1 + 1)))
    keep(f'muscles:{side}-{name}', k, points, f, share)
    top = (spot + upper[..., None] * out_)[:, m // 2]
    print('CHEEK', side, name, 'length', np.linalg.norm(np.diff(top, axis=0), axis=1).sum().round(1), 'width', (2 * half[[3, n // 2, -6]]).round(1), 'over its bed', (seat - floor_)[:, m // 2][::10].round(1),
          'to the skin', skins.min().round(2), 'raised over vessels', need.max().round(1))


# ------------------------------------------------------------------ the parotid gland
STEP = .4
LOW, HIGH = np.array([18., -160., 1428.]), np.array([72., -68., 1506.])
N = np.round((HIGH - LOW) / STEP).astype(int)
AXES = [LOW[c] + STEP * np.arange(N[c]) for c in range(3)]
X, Y, Z = np.meshgrid(*AXES, indexing='ij')
TURN = vdb.createLinearTransform(STEP)


def distance(v, f, wide=11):
    """How far every place of the grid lies from a closed shape, in mm; negative inside it."""
    grid = vdb.FloatGrid.createLevelSetFromPolygons(np.ascontiguousarray(v, np.float32), triangles=np.ascontiguousarray(f, np.uint32), transform=TURN, halfWidth=float(wide))
    a = np.empty(tuple(N), np.float32)
    grid.copyToArray(a, ijk=tuple(int(x) for x in np.round(LOW / STEP)))
    return a.astype(float)


def blurred(a, sigma):
    r = int(np.ceil(3 * sigma / STEP))
    w = np.exp(-.5 * (np.arange(-r, r + 1) * STEP / sigma) ** 2)
    w /= w.sum()
    for c in range(3):
        a = np.moveaxis(np.pad(np.moveaxis(a, c, 0), ((r, r), (0, 0), (0, 0)), 'edge'), 0, 0)
        a = np.moveaxis(sum(w[i] * a[i:len(a) - 2 * r + i] for i in range(2 * r + 1)), 0, c)
    return a


def outline(points):
    """How far a place (y, z) lies outside a smooth closed outline, in mm; negative inside."""
    p = np.array(points, float)
    n = len(p)
    t = np.linspace(0, 1, 12, endpoint=False)[:, None]
    p = np.vstack([.5 * (2 * p[i] + (p[(i + 1) % n] - p[i - 1]) * t + (2 * p[i - 1] - 5 * p[i] + 4 * p[(i + 1) % n] - p[(i + 2) % n]) * t ** 2 + (3 * p[i] - p[i - 1] - 3 * p[(i + 1) % n] + p[(i + 2) % n]) * t ** 3) for i in range(n)])
    q = np.stack([Y[0], Z[0]], -1)
    a, b = p, np.roll(p, -1, 0)
    far, crossed = np.full(q.shape[:2], 1e9), np.zeros(q.shape[:2], int)
    for s, e in zip(a, b):
        w = np.clip(((q - s) @ (e - s)) / ((e - s) @ (e - s)), 0, 1)
        far = np.minimum(far, np.linalg.norm(q - s - w[..., None] * (e - s), axis=2))
        if s[1] != e[1]:
            crossed += ((s[1] > q[..., 1]) != (e[1] > q[..., 1])) & (q[..., 0] < (e[0] - s[0]) * (q[..., 1] - s[1]) / (e[1] - s[1]) + s[0])
    return np.where(crossed % 2 == 1, -far, far)


def lobules(size, seed):
    """Rounded cells of about one size: how near a place is to the furrow between two of them (0 on it, more inside), in mm."""
    cell = np.stack([X, Y, Z], -1) / size
    cell = cell + .22 * np.sin(cell[..., [1, 2, 0]] * 2.3 + seed)  # so that no row shows
    base = np.floor(cell).astype(int)
    first, second = np.full(X.shape, 9.), np.full(X.shape, 9.)
    for d in np.ndindex(3, 3, 3):
        at = base + np.array(d) - 1
        h = (at[..., 0] * 73856093) ^ (at[..., 1] * 19349663) ^ (at[..., 2] * 83492791) ^ (seed * 7919)
        r = np.stack([((h * m) % 10007) / 10007 for m in (1, 48271, 69621)], -1)
        far = np.linalg.norm(at + .15 + .7 * r - cell, axis=-1)
        second = np.where(far < first, first, np.minimum(second, far))
        first = np.minimum(first, far)
    return (second - first) * size


# from the side, as y and z: close under the arch and the ear, along the sternocleidomastoid down to a point behind and
# below the angle of the mandible, and forward over the back of the masseter
CELLS, FINE = lobules(7., 3), lobules(3.6, 11)
INTO = .9  # over the belly of the masseter the skin of this body lies on the muscle: there the gland takes this much, in mm, of the skin's thickness of 2
SHAPE = [(-82, 1499), (-77.5, 1493), (-75.5, 1484), (-77.5, 1474), (-82, 1464), (-87.5, 1454), (-93.5, 1445), (-100, 1438.5), (-107, 1440), (-112.5, 1447), (-117, 1456), (-119, 1465),
         (-121, 1474), (-121, 1482), (-117, 1488.5), (-110, 1492), (-104, 1494.5), (-95, 1498)]


def gland(side, k):
    skin, chew = left(side, k, 'skin'), left(side, k, 'masseter')
    inner = tree(skin)
    wall = np.array([[(lambda h: h[0].x if h[0] is not None else 99.)(inner.ray_cast(Vector((34, y, z)), Vector((1, 0, 0)), 80)) for z in AXES[2]] for y in AXES[1]])
    under_skin = np.where(X < wall[None], distance(*skin), -abs(X - wall[None]))
    masseter = distance(*chew, 25)
    hard = np.full(X.shape, 99.)
    for name, room in (('temporal-bone', .5), ('mandible', .1), ('sternocleidomastoid', .1), ('digastric', .1), ('stylohyoid', .1), ('medial-pterygoid', .2), ('jugular-vein', .8), ('neck-lymph-nodes', .2),
                       ('temporomandibular-ligament', .3), ('stylomandibular-ligament', .3), ('submandibular-gland', 1.), ('platysma', .2)):
        hard = np.minimum(hard, distance(*left(side, k, name)) - room)
    hard = np.minimum(hard, masseter + 1.)  # it lies close on the masseter: a little in it, so that no slit shows
    away = outline(SHAPE)[None] + .9 - 1.5 * np.clip(CELLS / 3.5, 0, 1)  # its border goes in and out with the lobules
    front = ease(-Y, 98, 124)
    thick = 9 - 6.6 * front + 40 * ease(Y, -108, -99)  # over the masseter it thins out toward the front
    roof = under_skin + INTO
    # a wedge: behind the mandible it reaches in toward the styloid process; in front there is only what lies on the masseter,
    # and at the back it stays in front of the digastric and the sternocleidomastoid
    deep = 34 + .12 * (1465 - Z).clip(0) + 1.4 * (Z - 1487).clip(0) + ease(-Y, 97, 105) * (10 + .2 * (Z - 1455)) + 1.15 * (Y + 95).clip(0)
    body = np.max([.2 - roof, -hard, away, masseter - thick, deep - X], 0)
    soft = blurred(np.clip(body, -4, 4), .8)
    furrow = .6 * np.exp(-(CELLS / 1.3) ** 2) + .16 * np.exp(-(FINE / .8) ** 2)
    field = np.max([soft + furrow * (1 - .5 * front), -roof, -hard], 0)
    return blurred(np.clip(field, -4, 4), .35), wall


def tube(line, wide, high, up, sides=14):
    """A closed tube with an oval section along a line; up: which way `high` stands at each point."""
    ahead = unit(np.gradient(line, axis=0))
    up = unit(up - ahead * np.einsum('ij,ij->i', up, ahead)[:, None])
    over = np.cross(ahead, up)
    a = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    v = (line[:, None] + (wide / 2)[:, None, None] * np.cos(a)[None, :, None] * over[:, None] + (high / 2)[:, None, None] * np.sin(a)[None, :, None] * up[:, None]).reshape(-1, 3)
    f = [(i * sides + j, i * sides + (j + 1) % sides, (i + 1) * sides + (j + 1) % sides) for i in range(len(line) - 1) for j in range(sides)]
    f += [(i * sides + j, (i + 1) * sides + (j + 1) % sides, (i + 1) * sides + j) for i in range(len(line) - 1) for j in range(sides)]
    n = len(v)
    v = np.vstack([v, line[0], line[-1]])
    f += [(n, (j + 1) % sides, j) for j in range(sides)] + [(n + 1, n - sides + j, n - sides + (j + 1) % sides) for j in range(sides)]
    f = np.array(f)
    if np.einsum('ij,ij->i', v[f[:, 0]] - v[0], np.cross(v[f[:, 1]] - v[0], v[f[:, 2]] - v[0])).sum() < 0:
        f = f[:, ::-1]
    return v, f


def duct(side, k, wall):
    """From the front of the gland over the masseter, round its front edge, and into the buccinator beside the second upper molar."""
    chew, cheek = tree(left(side, k, 'masseter')), tree(left(side, k, 'buccinator'))
    inner = tree(left(side, k, 'skin'))
    way = curve([(0, y, z) for y, z in DUCT], 40)
    p = []
    for _, y, z in way:
        x = chew.ray_cast(Vector((90, y, z)), Vector((-1, 0, 0)), 60)[0].x
        roof = inner.ray_cast(Vector((34, y, z)), Vector((1, 0, 0)), 80)[0].x
        p.append((min(x + .7, roof - .9), y, z))
    p = np.array(p)
    for _ in range(12):
        p[1:-1, 0] = (p[:-2, 0] + 2 * p[1:-1, 0] + p[2:, 0]) / 4
    end = Vector((60, *DIVE))
    end = np.array(cheek.ray_cast(end, Vector((-1, 0, 0)), 60)[0])
    line = curve([*p[::6], p[-1], (p[-1] * .55 + end * .45) + (1.4, -2.2, 0), end + (1.6, .1, 0), end + (-1.2, .5, 0)], 90)
    line = np.stack([np.convolve(np.pad(line[:, c], 4, 'edge'), np.ones(9) / 9, 'valid') for c in range(3)], 1)
    s = np.linspace(0, 1, len(line))
    up = np.outer(1 - ease(s, .55, .8), (1, 0, 0)) + np.outer(ease(s, .55, .8), (.3, -1, 0))
    length = np.append(0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1)))
    return *tube(line, np.full(len(s), 3.) - .5 * s, 2.3 + .2 * s, up), line, length


DUCT = [(-110, 1485.5), (-120, 1484.8), (-130, 1482), (-139, 1478.6), (-144.5, 1476)]
DIVE = (-146.5, 1472)
for side, k in SIDES:
    strap(side, k, 'zygomaticus-major', [(56, -137.5, 1496), (49, -147.5, 1487), (43, -154.5, 1474.8), (35, -162.5, 1463.2), (27.5, -168.6, 1454.8), (24, -171.2, 1452.2)], (9, 8.2, 8), 2., 1.5)
    strap(side, k, 'zygomaticus-minor', [(50, -147, 1503), (42.5, -156, 1491.5), (35, -165.3, 1480), (27, -172.5, 1471), (19.5, -178, 1463.8), (16.5, -180, 1461.4)], (7.4, 6.6, 6.6), 1.7, 1.)
    field, wall = gland(side, k)
    grid = vdb.FloatGrid(5.)
    grid.transform = TURN
    grid.copyFromArray(np.ascontiguousarray(np.clip(field, -5, 5), np.float32), ijk=tuple(int(x) for x in np.round(LOW / STEP)))
    v, t, q = grid.convertToPolygons(isovalue=0., adaptivity=0.)
    v = v.astype(float)
    f = np.concatenate([t.reshape(-1, 3), q[:, [0, 1, 2]], q[:, [0, 2, 3]]]).astype(np.int64)
    size = lambda v, f: np.einsum('ij,ij->i', v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]]))
    if size(v, f).sum() < 0:
        f = f[:, ::-1]
    piece = mend.loose(len(v), f)
    much = np.bincount(piece[f[:, 0]], size(v, f), len(v))
    v, f = mend.compact(v, f[much[piece[f[:, 0]]] == much.max()])[:2]
    v = mend.calmed(v, f, 4)
    ml = size(v, f).sum() / 6000
    a, b, line, length = duct(side, k, wall)
    v, f = mend.joined([(v / 1000, f), (a / 1000, b)], .00035)
    v = mend.calmed(v, f, 3) * 1000
    keep(f'organs:{side}-parotid-gland', k, v, f)
    front = next(i for i, p in enumerate(line) if field[tuple(np.clip(np.round((p - LOW) / STEP).astype(int), 0, N - 1))] > .3)
    print('CHEEK', side, 'parotid', ml.round(1), 'ml;', len(f), 'triangles; duct free for', (length[-1] - length[front]).round(1), 'mm; size', np.ptp(v[v[:, 1] > -127], 0).round(1))

np.savez_compressed(f'{HERE}/cheek.npz', **out)
print('CHEEK written', round(os.path.getsize(f'{HERE}/cheek.npz') / 1e3), 'kB')
