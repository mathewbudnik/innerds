"""Tools shared by build.py and check.py: the body as ray targets, smooth curves and fields, and closed muscle sheets.

Everything here works in millimetres, in the body's own frame. A muscle is designed once, for the left side. For the
right side the whole body is mirrored first, the same design is seated on those bones, and the result is mirrored back,
because the left and right ribs and skull bones differ by a millimetre or more.

A sheet is laid out on a fine grid, freed of the bones there, and only then thinned (thin.mjs), so that its outline and
its relief stay smooth while flat parts get by with few triangles.
"""
import json
import os
import subprocess
import sys

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

sys.dont_write_bytecode = True
HOME = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HOME, '../../..'))
sys.path.insert(0, f'{ROOT}/tools')
import bp3d  # noqa: E402

AXIS = -90.0  # the trunk and the face are measured round an upright axis at x = 0, y = -90
# The linea semilunaris: half-widths in mm at heights in mm. From z 850 to 1110 it follows the groove that is sculpted into
# this body's own belly wall (measured in tmp/groove.py); above, to the costal margin, and below, to the pubic tubercle.
SEMILUNAR = np.array([(800, 26), (812, 31), (830, 45), (850, 58), (870, 63), (890, 66.5), (910, 68.5), (930, 70), (950, 72), (970, 74.5), (990, 76), (1010, 75.5), (1030, 75),
                      (1050, 75), (1070, 76), (1090, 77), (1110, 78), (1130, 79.5), (1150, 80.5), (1170, 80.5), (1215, 80)], float)


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True).clip(1e-12)


def step(x, a, b):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


# ------------------------------------------------------------------------------------------------ the body to fit into
def plant(v, f):
    return BVHTree.FromPolygons(np.asarray(v, float).tolist(), np.asarray(f).tolist())


class Body:
    """One side of the body, always seen as the left one. Extra shapes (our own finished muscles) can be added."""

    def __init__(self, side):
        self.side, self.flip, self.kept, self.own = side, side == 'right', {}, {}

    def arrays(self, pattern):
        """Shapes whose name matches, or our own parts when the pattern starts with 'own:'. 'left' means this side."""
        if pattern.startswith('own:'):
            return self.own[pattern[4:]]
        if self.flip:
            pattern = pattern.replace('left', 'RIGHT').replace('right', 'left').replace('RIGHT', 'right')
        es = bp3d.search(pattern)
        assert es, pattern
        v, f = bp3d.arrays(es)
        v = v * 1000
        return (v * [-1, 1, 1], f[:, ::-1]) if self.flip else (v, f)

    def add(self, name, v, f):
        """Our own part, given in the real frame."""
        self.own[name] = (v * [-1, 1, 1], f[:, ::-1]) if self.flip else (v, f)
        self.kept = {k: t for k, t in self.kept.items() if f'own:{name}' not in k}

    def tree(self, *patterns):
        if patterns not in self.kept:
            vs, fs, at = [], [], 0
            for p in patterns:
                v, f = self.arrays(p)
                vs.append(v)
                fs.append(f + at)
                at += len(v)
            self.kept[patterns] = plant(np.concatenate(vs), np.concatenate(fs))
        return self.kept[patterns]


def cast(tree, p, d, far):
    """How far along d the first surface lies from each point p (nan: none within far)."""
    p, shape = np.asarray(p, float).reshape(-1, 3), np.asarray(p).shape[:-1]
    d = np.broadcast_to(d, (*shape, 3)).reshape(-1, 3)
    out = np.array([tree.ray_cast(Vector(a), Vector(b), far)[3] for a, b in zip(p, d)], dtype=float)
    return out.reshape(shape)


def nearest(tree, p, far=200):
    """The nearest surface point, and how far off it is (negative: the point is inside)."""
    p, shape = np.asarray(p, float).reshape(-1, 3), np.asarray(p).shape[:-1]
    q, s = np.zeros_like(p), np.full(len(p), np.nan)
    for i, a in enumerate(p):
        hit, n, _, dist = tree.find_nearest(Vector(a), far)
        if hit is not None:
            q[i], s[i] = hit, dist if (Vector(a) - hit).dot(n) >= 0 else -dist
    return q.reshape(*shape, 3), s.reshape(shape)


WAYS = [Vector(q).normalized() for q in ((.31, .83, .46), (-.62, .21, -.75), (.47, -.55, .69))]


def depth(tree, p, least=.05):
    """How deep each point lies inside a closed shape (0: outside), and the nearest point of its surface. The side of the
    nearest triangle can mislead at sharp edges, so it is confirmed by counting crossings along three rays."""
    deep, near = np.zeros(len(p)), np.array(p, float)
    for i, a in enumerate(near):
        a = Vector(a)
        hit, n, _, d = tree.find_nearest(a)
        if d < least or (d < 3 and (a - hit).dot(n) > .5 * d):
            continue
        votes = 0
        for way in WAYS:
            q, k = a, 0
            while k < 60:
                h = tree.ray_cast(q, way)[0]
                if h is None:
                    break
                q, k = h + way * 1e-3, k + 1
            votes += k % 2
        if votes >= 2:
            deep[i], near[i] = d, hit
    return deep, near


# -------------------------------------------------------------------------------------------- smooth curves and fields
def cubic(xk, y, x):
    """The natural cubic spline through the points (xk, y), read off at x."""
    xk, y, x = np.asarray(xk, float), np.asarray(y, float), np.asarray(x, float)
    n, h = len(xk), np.diff(xk)
    flat = y.reshape(n, -1)
    if n == 2:
        m = np.zeros_like(flat)
    else:
        a, b = np.eye(n), np.zeros_like(flat)
        for i in range(1, n - 1):
            a[i, i - 1:i + 2] = h[i - 1], 2 * (h[i - 1] + h[i]), h[i]
            b[i] = 6 * ((flat[i + 1] - flat[i]) / h[i] - (flat[i] - flat[i - 1]) / h[i - 1])
        m = np.linalg.solve(a, b)
    i = np.clip(np.searchsorted(xk, x) - 1, 0, n - 2)
    t, w = (x - xk[i])[:, None], h[i][:, None]
    out = flat[i] + t * ((flat[i + 1] - flat[i]) / w - w * (2 * m[i] + m[i + 1]) / 6) + t ** 2 * m[i] / 2 + t ** 3 * (m[i + 1] - m[i]) / (6 * w)
    return out.reshape(len(x), *y.shape[1:])


def knots(p):
    """Positions along a chain of points that keep a spline through them from overshooting (centripetal)."""
    d = np.linalg.norm(np.diff(np.asarray(p, float), axis=0), axis=-1)
    d = d.reshape(len(d), -1).mean(1)
    return np.concatenate([[0], np.cumsum(np.sqrt(d.clip(1e-9)))])


def curve(p, at):
    """A smooth curve through some points, read off at the shares `at` (0 to 1) of its length."""
    k = knots(p)
    fine = cubic(k, p, np.linspace(0, k[-1], 400))
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(fine, axis=0), axis=1))])
    want = np.asarray(at, float) * s[-1]
    return np.stack([np.interp(want, s, fine[:, i]) for i in range(fine.shape[1])], 1)


def net(rows, nu, along, even=.6):
    """A surface through some fibres, each a list of points from origin to insertion: grid [across, along, xyz].
    `even` is the place along the fibres where the columns are spread evenly."""
    g = np.stack([curve(r, along) for r in rows])
    k = knots(g)
    fine = cubic(k, g, np.linspace(0, k[-1], 300))
    line = fine[:, int(np.argmin(abs(np.asarray(along) - even)))]
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
    want = np.interp(np.asarray(nu) * s[-1], s, np.linspace(0, k[-1], 300))
    return cubic(k, g, want)


def blur(a, su, sv):
    """Gaussian smoothing over the first two axes, holding the edges."""
    for axis, s in ((0, su), (1, sv)):
        if s <= 0:
            continue
        r = max(1, int(np.ceil(3 * s)))
        w = np.exp(-.5 * (np.arange(-r, r + 1) / s) ** 2)
        w /= w.sum()
        b = np.moveaxis(a, axis, 0)
        b = np.pad(b, [(r, r)] + [(0, 0)] * (b.ndim - 1), 'edge')
        b = sum(wi * b[i:len(b) - 2 * r + i] for i, wi in enumerate(w))
        a = np.moveaxis(b, 0, axis)
    return a


def fill(a):
    """Carry known values into the gaps (nan)."""
    known = np.isfinite(a)
    if not known.any():
        return np.zeros(a.shape)
    weight, total, out, s = known.astype(float), np.where(known, a, 0), a.copy(), 1.0
    while np.isnan(out).any():
        w = blur(weight, s, s)
        out = np.where(np.isnan(out) & (w > 1e-3), blur(total, s, s) / w.clip(1e-9), out)
        s *= 1.6
    return out


def above(need, su, sv, rounds=40):
    """A smooth field that is nowhere (or hardly) below `need`; nan means no demand there."""
    floor, out = np.where(np.isfinite(need), need, -1e9), fill(need)
    for _ in range(rounds):
        out = np.maximum(blur(out, su, sv), floor)
    return blur(out, su / 2, sv / 2)


class Field:
    """Values on a regular grid, read off anywhere in between."""

    def __init__(self, x, y, values):
        self.x, self.y, self.values = x, y, values

    def __call__(self, x, y):
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
        i = np.clip((x - self.x[0]) / (self.x[1] - self.x[0]), 0, len(self.x) - 1.001)
        j = np.clip((y - self.y[0]) / (self.y[1] - self.y[0]), 0, len(self.y) - 1.001)
        i0, j0, r = i.astype(int), j.astype(int), self.values
        u, v = i - i0, j - j0
        return (1 - u) * (1 - v) * r[i0, j0] + u * (1 - v) * r[i0 + 1, j0] + (1 - u) * v * r[i0, j0 + 1] + u * v * r[i0 + 1, j0 + 1]


class Shell:
    """The outside (or inside) of some shapes seen from the trunk's upright axis: a smooth radius over (angle, height).
    Angle 0 is the front, 90 the left side, 180 the back.
    `taut` says how tightly it is stretched: more rounds bridge wider hollows. `thick`: ignore places where the wall that
    is seen from inside is thicker than this (the rolled edges of the eyelids)."""

    def __init__(self, tree, angles, heights, inside=False, smooth=(1.5, 1.5), taut=40, far=400, least=0, by=(2.0, 4.0), thick=None):
        self.a, self.z = np.arange(angles[0], angles[1] + .1, by[0]), np.arange(heights[0], heights[1] + .1, by[1])
        aa, zz = np.meshgrid(self.a, self.z, indexing='ij')
        d = out_dir(aa)
        c = np.stack([0 * aa, 0 * aa + AXIS, zz], -1)
        self.raw = cast(tree, c, d, far) if inside else far - cast(tree, c + d * far, -d, far)
        self.raw[self.raw < least] = np.nan  # rays that slipped past the edge of the shapes
        if thick:
            self.raw[~(far - cast(tree, c + d * far, -d, far) - self.raw < thick)] = np.nan
        self.r = -above(-self.raw, *smooth, taut) if inside else above(self.raw, *smooth, taut)

    def __call__(self, a, z):
        return Field(self.a, self.z, self.r)(a, z)

    def at(self, a, z, lift=0):
        a, z = np.broadcast_arrays(np.asarray(a, float), np.asarray(z, float))
        return np.stack([0 * a, 0 * a + AXIS, z], -1) + out_dir(a) * (self(a, z) + lift)[..., None]


class Dome:
    """The same idea for the scalp, in polar angles about the middle of the head: `lon` runs over the head in the midline
    (0 forehead, 90 crown, 180 back of the head), `lat` is the angle out to the left."""
    CENTRE = np.array([0, -80, 1550.0])

    def __init__(self, tree, lons, lats, inside=False, smooth=(1.2, 1.2), taut=8, far=180):
        self.lon, self.lat = np.arange(lons[0], lons[1] + .1, 2.0), np.arange(lats[0], lats[1] + .1, 2.0)
        d = self.way(*np.meshgrid(self.lon, self.lat, indexing='ij'))
        c = self.CENTRE + 0 * d
        raw = cast(tree, c, d, far) if inside else far - cast(tree, c + d * far, -d, far)
        self.r = Field(self.lon, self.lat, -above(-raw, *smooth, taut) if inside else above(raw, *smooth, taut))

    @staticmethod
    def way(lon, lat):
        lon, lat = np.radians(lon), np.radians(lat)
        return np.stack([np.sin(lat), -np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon)], -1)


def out_dir(a):
    a = np.radians(a)
    return np.stack([np.sin(a), -np.cos(a), 0 * a], -1)


def angle(p):
    p = np.asarray(p, float)
    return np.degrees(np.arctan2(p[..., 0], -(p[..., 1] - AXIS)))


# ------------------------------------------------------------------------------------------------------- closed sheets
def facing(p, out=1):
    """The outward normals of a grid [across, along]."""
    return out * unit(np.cross(np.gradient(p, axis=1), np.gradient(p, axis=0)))


def pace(p):
    """The usual distance between the neighbours of a grid, across and along."""
    return [np.median(np.linalg.norm(np.diff(p, axis=k), axis=-1)) for k in (0, 1)]


def seat(p, n, tree, gap, reach=10, mm=5, hold=1):
    """Lift a grid off what lies beneath it, softly over about `mm`, so that it clears it by `gap`. `hold` (0 to 1) damps it."""
    top = reach - cast(tree, p + n * reach, -n, 2 * reach)  # how high the thing beneath stands above the grid
    need = np.where(np.isfinite(top), np.maximum(top + gap, 0), 0)
    return p + n * (above(need, *(mm / np.array(pace(p)))) * hold)[..., None]


def room(p, n, tree, far=40):
    """Free distance above a grid (far when nothing is there)."""
    d = cast(tree, p, n, far)
    return np.where(np.isfinite(d), d, far)


def under(want, limit, p, mm=4):
    """The wanted thickness of a sheet on the grid p, brought down softly wherever it would pass the limit."""
    return want - above(np.maximum(want - limit, 0), *(mm / np.array(pace(p))))


def smooth(a, p, mm):
    """Values on the grid p, smoothed over about `mm`."""
    return blur(a, *(mm / np.array(pace(p))))


def edge(p, left, right):
    """How full a sheet is across its width: 0 at the free edges, rounding up to 1 within `left` / `right` mm."""
    d = np.linalg.norm(np.diff(p, axis=0), axis=-1)
    s = np.concatenate([np.zeros((1, p.shape[1])), np.cumsum(d, 0)])
    r = lambda x, w: np.sqrt(1 - (1 - np.clip(x / w, 0, 1)) ** 2)
    return r(s, np.broadcast_to(left, p.shape[1])) * r(s[-1] - s, np.broadcast_to(right, p.shape[1]))


def run(p):
    """Distance along the fibres from the origin, and to the insertion."""
    d = np.linalg.norm(np.diff(p, axis=1), axis=-1)
    s = np.concatenate([np.zeros((len(p), 1)), np.cumsum(d, 1)], 1)
    return s, s[:, -1:] - s


def rim(p, g):
    """How far the places of a grid where g > 0 lie from the border of that region (0 outside it), in mm."""
    line = []
    for axis in (0, 1):
        q, h = np.moveaxis(p, axis, 0), np.moveaxis(g, axis, 0)
        cut = (h[:-1] > 0) != (h[1:] > 0)
        t = (h[:-1][cut] / (h[:-1][cut] - h[1:][cut]))[:, None]
        line.append(q[:-1][cut] * (1 - t) + q[1:][cut] * t)
    line = np.concatenate(line)
    tree = KDTree(len(line))
    for i, q in enumerate(line):
        tree.insert(q, i)
    tree.balance()
    out = np.zeros(g.shape)
    out[g > 0] = [tree.find(q)[2] for q in p[g > 0]]
    return out


def tie(p, tree, end, reach, across=0):
    """Bring the first (0) or last (-1) points of the fibres onto what they attach to, easing out over `reach` mm. `across`:
    over how many fibres a jump from one bone to the next is evened out."""
    pull = blur((nearest(tree, p[:, end])[0] - p[:, end])[:, None], across, 0)
    return p + pull * (1 - step(run(p)[-end], 0, reach))[..., None]


def clear(p, tree, gap=.3, rounds=12, hold=1):
    """Move the parts of a grid that run through something out of it by the shortest way, neighbours following a little."""
    for _ in range(rounds):
        deep, q = depth(tree, p.reshape(-1, 3))
        if deep.max() < .05:
            break
        move = ((q - p.reshape(-1, 3)) * ((deep + gap) / deep.clip(1e-6))[:, None] * (deep > 0)[:, None]).reshape(p.shape)
        p = p + np.where(np.linalg.norm(move, axis=-1, keepdims=True) > 0, move, .6 * blur(move, 1, 1)) * np.broadcast_to(hold, p.shape[:2])[..., None]
    return p


def hollow(p, n, share=.75):
    """How thick a sheet may grow towards n before it folds over itself, where the grid is hollow on that side."""
    bend = []
    for axis in (0, 1):
        d = np.gradient(p, axis=axis)
        bend.append(np.einsum('ijk,ijk->ij', np.gradient(d, axis=axis), n) / np.einsum('ijk,ijk->ij', d, d))
    return share / blur(np.maximum(*bend), .7, .7).clip(share / 60)


def creases(nv, seed, count, ring=False):
    """The creases between `count` bundles of fibres of uneven width: where they run across a grid (0 to 1) and how deep they
    are, for every place along it. They wander a little, deepen and fade."""
    rng = np.random.default_rng(seed)
    v = np.linspace(0, 1, nv, endpoint=not ring)
    wave = lambda: np.sin(2 * np.pi * (rng.random() + v * (rng.integers(1, 3) if ring else rng.uniform(.4, 1.1))))
    line = np.concatenate([[0], np.cumsum(rng.uniform(.6, 1.4, count))])
    line = line[:, None] / line[-1] + .15 / count * np.array([wave() for _ in line])
    line[0], line[-1] = 0, 1
    return line, .7 + .3 * np.array([wave() for _ in line])


def bundles(nu, nv, seed, count, ring=False):
    """Relief along the fibres: rounded bundles with creases between them, from -1 (deepest crease) to 0 (crest)."""
    line, deep = creases(nv, seed, count, ring)
    out, u = np.zeros((nu, nv)), np.linspace(0, 1, nu)[:, None]
    for k in range(count):
        t = (u - line[k]) / (line[k + 1] - line[k])
        out = np.where((t >= 0) & (t <= 1), -(deep[k] * (1 - t) + deep[k + 1] * t) * abs(2 * t - 1) ** 2.4, out)
    return out


def relief(p, t, seed, count, strength=.11, most=.22, ring=False):
    """Raised bundles along the fibres, in mm: as high as suits their width here, never more than a share of the thickness."""
    wide = np.linalg.norm(np.diff(p, axis=0), axis=-1).sum(0) / count
    return bundles(*p.shape[:2], seed, count, ring) * np.minimum(strength * wide, most * t)


def woven(q, line, every, ring=False):
    """Of a grid [across, along, values] only the creases between its bundles and two lines on each of them, at every few
    places along. Thinned from there, the relief stays; from the whole grid its strands, narrower than a triangle, would
    end up as dents."""
    nu, nv = q.shape[:2]
    u = np.empty((3 * len(line) - 2, nv))
    u[::3], u[1::3], u[2::3] = line, .7 * line[:-1] + .3 * line[1:], .3 * line[:-1] + .7 * line[1:]
    j = np.arange(0, nv, every) if ring else np.unique(np.append(np.arange(0, nv - every / 2, every).astype(int), nv - 1))
    u = u[:, j] * (nu - 1)
    i = np.floor(u).astype(int).clip(0, nu - 2)
    t = (u - i)[..., None]
    return (q[i, j] * (1 - t) + q[i + 1, j] * t).reshape(-1, q.shape[2]), lattice(*u.shape, ring), (np.rint(u).astype(int) * nv + j).ravel()


def loop(pairs, u, nv):
    """A ring between two closed outlines, given as pairs of points (inner, outer) all the way round: grid [u, around]."""
    q = np.array(pairs, float)
    k = len(q)
    turn = np.arange(-k, 2 * k + 1)
    way = knots(q[turn % k])  # keeps the curves from overshooting where the points stand unevenly
    fine = cubic(way, q[turn % k], np.linspace(way[k], way[2 * k], 60 * k + 1))
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(fine.mean(1), axis=0), axis=1))])
    fine = np.stack([np.interp(np.arange(nv) / nv * s[-1], s, fine[:, i, j]) for i in (0, 1) for j in range(q.shape[2])], 1).reshape(nv, 2, -1)
    return fine[None, :, 0] + np.asarray(u, float)[:, None, None] * (fine[None, :, 1] - fine[None, :, 0])


def lattice(nu, nv, ring=False):
    """The triangles of a grid; with `ring` its last column joins up with the first."""
    i = np.arange(nu * nv).reshape(nu, nv)
    i = np.concatenate([i, i[:, :1]], 1) if ring else i
    a, b, c, d = i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]
    turn = (np.add.outer(np.arange(a.shape[0]), np.arange(a.shape[1])) % 2 == 0)[..., None, None]
    f = np.where(turn, np.stack([a, b, c, a, c, d], -1).reshape(*a.shape, 2, 3), np.stack([a, b, d, b, c, d], -1).reshape(*a.shape, 2, 3))
    return f.reshape(-1, 3)


def thin(v, f, faces, look=(), error=1e3, flags=(), pin=None):
    """Thin a mesh to about `faces` triangles; the points that stay are points of the mesh. `look`: values on the points,
    each with how many mm of moving it is worth to keep it from changing by 1. `pin`: points that have to stay."""
    if len(f) <= faces:
        return f
    job = f'{HOME}/tmp/job-{os.getpid()}'
    os.makedirs(job, exist_ok=True)
    a = np.concatenate([np.reshape(q, (len(v), -1)) * mm for q, mm in look] or [np.zeros((len(v), 1))], 1)
    for name, q in (('v', v.astype(np.float32)), ('a', a.astype(np.float32)), ('f', f.astype(np.uint32)),
                    ('pin', (np.zeros(len(v)) if pin is None else pin).astype(np.uint8))):
        np.ascontiguousarray(q).tofile(f'{job}/{name}.bin')
    json.dump({'wide': a.shape[1], 'faces': int(faces), 'error': error, 'flags': list(flags)}, open(f'{job}/job.json', 'w'))
    subprocess.run(['node', f'{HOME}/thin.mjs', job], check=True)
    out = np.fromfile(f'{job}/out.bin', np.uint32).reshape(-1, 3).astype(int)
    for q in os.listdir(job):
        os.remove(f'{job}/{q}')
    os.rmdir(job)
    _, back, n = np.unique(np.sort(out, 1), axis=0, return_inverse=True, return_counts=True)
    return out[n[back.ravel()] == 1]  # a fold pressed flat leaves two triangles back to back: both go


def swap(v, f, n, free=None):
    """Thinning leaves slivers. Turn the edge between two triangles the other way wherever that makes them better shaped and
    truer to the normals n of the fine surface, until nothing improves. `free`: only edges between such points."""
    v, n, f = v.tolist(), n.tolist(), f.tolist()

    def cost(a, b, c):
        (ax, ay, az), (bx, by, bz), (cx, cy, cz) = v[a], v[b], v[c]
        ux, uy, uz, wx, wy, wz = bx - ax, by - ay, bz - az, cx - ax, cy - ay, cz - az
        x, y, z = uy * wz - uz * wy, uz * wx - ux * wz, ux * wy - uy * wx
        area = (x * x + y * y + z * z) ** .5 + 1e-9
        off = 1 - min((x * p + y * q + z * r) / area for p, q, r in (n[a], n[b], n[c]))
        sides = ux * ux + uy * uy + uz * uz + wx * wx + wy * wy + wz * wz + (cx - bx) ** 2 + (cy - by) ** 2 + (cz - bz) ** 2
        return min(sides / (3.4641 * area), 60) + 25 * off + 1e3 * (off > .6)  # none may turn away from the surface
    at = {(t[k], t[k - 2]): i for i, t in enumerate(f) for k in range(3)}
    todo = [e for e in at if e[0] < e[1]]
    for _ in range(40 * len(f)):
        if not todo:
            break
        i, j = todo.pop()
        one, two = at.get((i, j)), at.get((j, i))
        if one is None or two is None or (free is not None and not (free[i] and free[j])):
            continue
        c, d = (next(q for q in f[t] if q != i and q != j) for t in (one, two))
        if (c, d) in at or (d, c) in at or cost(i, d, c) + cost(d, j, c) > cost(i, j, c) + cost(j, i, d) - .02:
            continue
        del at[i, j], at[j, i]
        f[one], f[two] = [i, d, c], [d, j, c]
        at.update({(i, d): one, (d, c): one, (c, i): one, (d, j): two, (j, c): two, (c, d): two})
        todo += [(i, d), (c, i), (d, j), (j, c)]
    return np.array(f)


def unfold(v, f, n, free=None):
    """Take out the few points round which thinning has folded the surface over, and tidy the edges (see swap)."""
    turned = lambda t: 1 - np.einsum('ij,ikj->ik', unit(np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])), n[t]).min(1)
    f = swap(v, f, n, free)
    for _ in range(60):
        rim, best = set(border(f).ravel().tolist()), None
        for t in f[turned(f) > .6]:
            for i, j in ((a, b) for a in t for b in t if a != b and a not in rim):
                ring = f[(f == i).any(1)]
                if len(set(ring.ravel()) & set(f[(f == j).any(1)].ravel()) - {i, j}) != 2:
                    continue
                new = np.where(ring == i, j, ring)[~(ring == j).any(1)]
                worst = turned(new).max()
                if worst < .6 and (best is None or worst < best[0]):
                    best = worst, i, new
        if best is None:
            return f
        f = swap(v, np.concatenate([f[~(f == best[1]).any(1)], best[2]]), n, free)
    return f


def border(f):
    """The edges that only one triangle uses, in the direction in which it runs through them."""
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    _, back, n = np.unique(np.sort(e, 1), axis=0, return_inverse=True, return_counts=True)
    return e[n[back.ravel()] == 1]


def iron(faces, ring, radius, rounds=80):
    """Ease the faces of a sheet, given as grids of points, wherever one of them bends more tightly than `radius` mm: thinning
    would make folds and shards of such places. The rim stays."""
    wrap = lambda a: np.concatenate([a[:, -1:], a, a[:, :1]], 1) if ring else np.pad(a, [(0, 0), (1, 1)] + [(0, 0)] * (a.ndim - 2), 'edge')
    tall = lambda a: np.pad(a, [(1, 1)] + [(0, 0)] * (a.ndim - 1), 'edge')

    def between(q):
        """Where each point would lie on the straight lines between its neighbours, the nearer ones counting for more."""
        out, all = 0, 0
        for a, b in ((tall(q)[:-2], tall(q)[2:]), (wrap(q)[:, :-2], wrap(q)[:, 2:])):
            da, db = (np.linalg.norm(x - q, axis=-1, keepdims=True).clip(1e-3) for x in (a, b))
            out, all = out + (a * db + b * da) / ((da + db) * da * db), all + 1 / (da * db)
        return out / all
    for _ in range(rounds):
        tight = np.zeros(faces[0].shape[:2])
        for q in faces:
            q = np.concatenate([q, q[:, :2]], 1) if ring else q
            a, b, c, d = q[:-1, :-1], q[1:, :-1], q[1:, 1:], q[:-1, 1:]
            mid, m, out = (a + b + c + d) / 4, unit(np.cross(c - a, d - b)), np.zeros(q.shape[:2])
            for axis, spots in ((0, (np.s_[1:-1, :-1], np.s_[1:-1, 1:])), (1, (np.s_[:-1, 1:-1], np.s_[1:, 1:-1]))):
                i, j = (np.s_[:-1], np.s_[1:]) if axis == 0 else (np.s_[:, :-1], np.s_[:, 1:])
                bend = np.arccos((m[i] * m[j]).sum(-1).clip(-1, 1)) / (np.linalg.norm(mid[j] - mid[i], axis=-1) / radius).clip(.05, .8)
                for spot in spots:
                    out[spot] = np.maximum(out[spot], bend)
            if ring:
                out[:, :2] = np.maximum(out[:, :2], out[:, -2:])
                out = out[:, :-2]
            tight = np.maximum(tight, out)
        w = step(tight, 1, 2)
        if w.max() < .05:
            break
        w = np.maximum(w, .5 * np.maximum.reduce([wrap(w)[:, :-2], wrap(w)[:, 2:], tall(w)[:-2], tall(w)[2:]]))
        w[[0, -1]] = 0
        if not ring:
            w[:, [0, -1]] = 0
        faces = [q + .8 * w[..., None] * (between(q) - q) for q in faces]
    return faces


def sheet(p, n, top, deep, colour, faces, hidden=None, ring=False, mask=None, bend=.9, tint=2.5, back=None, pin=None, ease=1.5, weave=None):
    """A closed sheet from a fine grid: its outer face stands `top` above the grid, its inner one `deep` below, and a wall a
    tenth of a millimetre high joins them round the edge. Both faces are thinned alike, to about `faces` triangles each, so
    that even a very thin sheet cannot cut through itself; `hidden` thins the inner one further where the sheet is thicker.
    Only what lies where `mask` is above 0 is kept. `back` is the colour of the inner face, where it differs; `pin` marks
    places of the grid that thinning must keep; `ease` is the tightest bend that is left as it is, in mm (see iron; 0: leave them all);
    `weave` gives the seed and number of its bundles and how many places along them to skip (see woven). Returns points, triangles, share of tendon, each point's partner on the other
    face (-1: none), and the place in the grid of the points of the outer face, which come first."""
    grid = p.shape[:2]
    top, deep, c, c2 = (np.broadcast_to(q, grid)[..., None] for q in (top, deep, colour, colour if back is None else back))
    up, down = p + n * top.clip(.05), p - n * deep.clip(.05)
    if ease:
        up, down = iron([up, down], ring, ease)
    q = np.concatenate([up, down, c, c2], 2)
    if weave:
        q, f, at = woven(q, creases(grid[1], *weave[:2], ring)[0], weave[2], ring)
    else:
        q, f, at = q.reshape(-1, 8), lattice(*grid, ring), np.arange(grid[0] * grid[1])
    if mask is not None:
        q, f, at = clip(q, f, np.broadcast_to(mask, grid).ravel())
    up, down, c, c2 = q[:, :3], q[:, 3:6], q[:, 6], q[:, 7]
    if np.einsum('ij,ij->i', np.cross(up[f[:, 1]] - up[f[:, 0]], up[f[:, 2]] - up[f[:, 0]]), (up - down)[f].sum(1)).sum() < 0:
        f = f[:, ::-1]
    look = [(point_normals(up, f), bend), (c, tint), (np.linalg.norm(up - down, axis=1), .7)]
    pin = None if pin is None else (at >= 0) & pin.ravel()[at]
    a = unfold(up, thin(up, f, faces, look, pin=pin), look[0][0])
    b = unfold(down, thin(down, a, hidden, [(c2, tint / 2)], flags=['LockBorder'], pin=look[2][0] < .7), point_normals(down, f), look[2][0] > 1.5) if hidden and hidden < len(a) else a
    i, j = np.unique(a), np.unique(b)
    new_i, new_j = np.full(len(up), -1), np.full(len(up), -1)
    new_i[i], new_j[j] = np.arange(len(i)), len(i) + np.arange(len(j))
    e = border(a)
    s, t, u, w = new_i[e[:, 0]], new_i[e[:, 1]], new_j[e[:, 0]], new_j[e[:, 1]]
    f = np.concatenate([new_i[a], new_j[b][:, ::-1], np.stack([t, s, u], 1), np.stack([t, u, w], 1)])
    return np.concatenate([up[i], down[j]]), f, np.concatenate([c[i], c2[j]]).clip(0, 1), np.concatenate([new_j[i], new_i[j]]), at[i]


def strewn(v, f, apart):
    """Points spread over triangles, no more than about `apart` from each other: places, triangle, shares of its corners."""
    long = np.linalg.norm(v[f] - v[f[:, [1, 2, 0]]], axis=2).max(1)
    k = np.ceil(long / apart).astype(int).clip(1)
    q, tri, share = [], [], []
    for m in np.unique(k):
        i = np.where(k == m)[0]
        a, b = np.meshgrid(np.arange(m + 1), np.arange(m + 1), indexing='ij')
        w = np.stack([a, b, m - a - b], -1).reshape(-1, 3)
        w = w[w[:, 2] >= 0] / m
        q.append(np.einsum('kc,ncd->nkd', w, v[f[i]]).reshape(-1, 3))
        tri.append(np.repeat(i, len(w)))
        share.append(np.tile(w, (len(i), 1)))
    return np.concatenate(q), np.concatenate(tri), np.concatenate(share)


def near(v, f, tree, reach=0):
    """Which triangles may touch a closed shape at all."""
    mid = v[f].mean(1)
    wide = np.linalg.norm(v[f] - mid[:, None], axis=2).max(1) + reach
    d = np.array([tree.find_nearest(Vector(q))[3] for q in mid])
    out = d <= wide
    out[~out] = depth(tree, mid[~out])[0] > 0
    return np.where(out)[0]


def follow(v, f, pair, tri, share, push, weight):
    """Move the corners of some triangles so that a point inside each of them makes its `push`. Partners give way as far as
    is needed to keep half of the thickness between them."""
    total, n = np.zeros_like(v), np.zeros(len(v))
    move = push[:, None] * (share / (share ** 2).sum(1, keepdims=True))[..., None]
    w = np.repeat(weight, 3) * share.ravel()
    np.add.at(total, f[tri].ravel(), move.reshape(-1, 3) * w[:, None])
    np.add.at(n, f[tri].ravel(), w)
    move = total / n.clip(1e-9)[:, None]
    has = np.where(pair >= 0)[0]
    other, gap = move[pair[has]], v[has] - v[pair[has]]
    thick, far = np.linalg.norm(gap, axis=1), np.linalg.norm(other, axis=1)
    towards = np.einsum('ij,ij->i', other, gap) / thick.clip(1e-9)
    other = other * ((towards - .5 * thick) / far.clip(1e-9)).clip(0, 1)[:, None]
    big = np.linalg.norm(other, axis=1) > np.linalg.norm(move[has], axis=1)
    move[has[big]] = other[big]
    return v + move


def free(v, f, pair, tree, most=.35, rounds=30):
    """Bring a sheet out of the bones: its faces are searched about every millimetre, and where one lies deeper than
    `most`, the corners of that triangle go the shortest way out."""
    for _ in range(rounds):
        t = near(v, f, tree)
        if not len(t):
            break
        q, tri, share = strewn(v, f[t], 1.0)
        deep, out = depth(tree, q, most)
        if deep.max() <= most:
            break
        order = np.lexsort((-deep, tri))
        worst = order[np.unique(tri[order], return_index=True)[1]]  # the deepest point of every triangle
        worst = worst[deep[worst] > most]
        v = follow(v, f, pair, t[tri[worst]], share[worst], (out - q)[worst] * (1 - .6 * most / deep[worst])[:, None], deep[worst])
    return v


def cover(v, f, pair, tree, size, most=.7, rounds=6):
    """Let no bone show through the outer face of a sheet that lies on it (its first `size` points)."""
    outer = np.where((f < size).all(1))[0]
    for _ in range(rounds):
        n = unit(np.cross(v[f[outer, 1]] - v[f[outer, 0]], v[f[outer, 2]] - v[f[outer, 0]]))
        q, tri, share = strewn(v, f[outer], 1.0)
        rise = most - np.nan_to_num(cast(tree, q + most * n[tri], -n[tri], most + .1), nan=9)  # how far the bone stands above each point
        i = np.where((rise > -.05) & (rise < most - .02))[0]
        if not len(i):
            break
        order = i[np.lexsort((-rise[i], tri[i]))]
        worst = order[np.unique(tri[order], return_index=True)[1]]
        v = follow(v, f, pair, outer[tri[worst]], share[worst], n[tri[worst]] * (rise[worst] + .1)[:, None], rise[worst] + .1)
    return v


# ------------------------------------------------------------------------------------------ working on a finished mesh
def signed_volume(v, f):
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    return float(np.einsum('ij,ij->i', a, np.cross(b, c)).sum() / 6)


def clip(v, f, g):
    """The part of a mesh where g > 0, cut cleanly across the triangles, and where its points were before (-1: new ones)."""
    v, new, keep, old = list(map(tuple, v)), {}, [], len(v)

    def at(i, j):
        k = (min(i, j), max(i, j))
        if k not in new:
            t = g[k[0]] / (g[k[0]] - g[k[1]])
            new[k] = len(v)
            v.append(tuple(np.array(v[k[0]]) * (1 - t) + np.array(v[k[1]]) * t))
        return new[k]
    inside = g > 0
    n = inside[f].sum(1)
    keep += f[n == 3].tolist()
    for t in f[(n == 1) | (n == 2)].tolist():
        ring = []
        for i, j in zip(t, t[1:] + t[:1]):
            if inside[i]:
                ring.append(i)
            if inside[i] != inside[j]:
                ring.append(at(i, j))
        keep += [(ring[0], ring[k], ring[k + 1]) for k in range(1, len(ring) - 1)]
    v, f = np.array(v), np.array(keep)
    used, f = np.unique(f, return_inverse=True)
    return v[used], f.reshape(-1, 3), np.where(used < old, used, -1)


def edges(f):
    return np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0)


def even_out(x, f, share, rounds):
    """Laplacian smoothing of values on the points; `share` (0 to 1) says how much each point takes part."""
    e, n = edges(f), len(x)
    deg = np.bincount(e.ravel(), minlength=n).clip(1)
    x, share = np.array(x, float).reshape(n, -1), np.broadcast_to(share, n)[:, None]
    for _ in range(rounds):
        s = np.stack([np.bincount(e[:, 0], x[e[:, 1], k], n) + np.bincount(e[:, 1], x[e[:, 0], k], n) for k in range(x.shape[1])], 1)
        x = x + share * .6 * (s / deg[:, None] - x)
    return x


def point_normals(v, f):
    c = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    return unit(np.stack([np.bincount(f.ravel(), np.repeat(c[:, k], 3), len(v)) for k in range(3)], 1))


def crossings(v, f):
    """Pairs of triangles that cut through each other, also where they share a point. Neighbours along an edge do not count."""
    tree = plant(v, f)
    return np.array([q for q in tree.overlap(tree) if q[0] < q[1]], int).reshape(-1, 2)


def settle(v, f, away, rounds=9):
    """Part triangles that cut through each other: move their points along `away`; those that have no way to go, and by turns
    all of them, are ironed out."""
    v = v.copy()
    for k in range(rounds):
        x = crossings(v, f)
        if not len(x):
            break
        spot = np.unique(f[x])
        v[spot] += .12 * away[spot]
        share = np.zeros(len(v))
        share[spot] = .6 * ((k % 3 == 2) | (np.abs(away[spot]).sum(1) == 0))
        v = even_out(v, f, share, 2)
    return v
