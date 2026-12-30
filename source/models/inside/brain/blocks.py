"""Working with signed distances on grids: what the steps of the brain share. Lengths in mm; below 0 is inside."""
import glob, os, re, sys
import numpy as np
from numba import njit, prange
from scipy import ndimage as nd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f'{HERE}/../../../research/inside')
from make_lists import ORGANS  # noqa: E402

rules = ORGANS['brain'][1]
KEY = {}   # shape of the atlas, without its side: the part it belongs to
GROUP = {}  # part: the group research/inside/make_lists.py puts it in
NAME = {}
for path in glob.glob(f'{HERE}/tmp/vox/*.npz'):
    shape = os.path.basename(path)[:-4]
    if shape.endswith('.fine'):
        continue
    rule = next(r for r in rules if re.fullmatch(r[0], shape if shape == 'optic_chiasm' else shape + '_R'))
    KEY[shape], GROUP[rule[1]], NAME[rule[1]] = rule[1], rule[3], rule[2]
shapes_of = lambda *parts: [s for s, k in KEY.items() if k in parts]
ease = lambda x, a, b: (lambda t: t * t * (3 - 2 * t))(np.clip((np.asarray(x, np.float32) - a) / (b - a), 0, 1))


class Box:
    """A block of the body: step h, first corner lo (in steps), shape n."""

    def __init__(self, h, lo, hi):
        self.h, self.lo, self.hi = h, np.asarray(lo), np.asarray(hi)
        self.n = tuple(self.hi - self.lo)

    @staticmethod
    def of(shapes, h, room=3, whole=False):
        """The block that holds some shapes with `room` mm around; `whole` makes it reach as far to the other side."""
        z = [np.load(f'{HERE}/tmp/vox/{s}{"" if h == .5 else ".fine"}.npz') for s in shapes]
        lo, hi, r = np.min([a['lo'] for a in z], 0), np.max([a['lo'] + a['a'].shape for a in z], 0), int(np.ceil(room / h))
        lo, hi = lo - r, hi + r
        if whole:
            lo[0] = 1 - hi[0]
        return Box(h, lo, hi)

    def load(self, shapes, far=3., whole=False):
        """The union of some shapes. `whole` adds their mirror images."""
        out = np.full(self.n, far, np.float32)
        for s in shapes:
            z = np.load(f'{HERE}/tmp/vox/{s}{"" if self.h == .5 else ".fine"}.npz')
            a, lo = z['a'].astype(np.float32), z['lo']
            for a, lo in ((a, lo), (a[::-1], np.array([1 - lo[0] - a.shape[0], *lo[1:]])))[:2 if whole else 1]:
                p, q = np.maximum(lo, self.lo), np.minimum(lo + a.shape, self.hi)
                if (q > p).all():
                    into, src = tuple(slice(*x) for x in zip(p - self.lo, q - self.lo)), tuple(slice(*x) for x in zip(p - lo, q - lo))
                    out[into] = np.minimum(out[into], a[src])
        return out

    def axis(self, k):
        """The coordinate along an axis, shaped so that it can be laid over a block."""
        return ((np.arange(self.n[k]) + self.lo[k]) * self.h).astype(np.float32).reshape([-1 if i == k else 1 for i in range(3)])

    def spot(self, p):
        """Where points in mm lie, in steps from the first corner."""
        return np.asarray(p) / self.h - self.lo


def rounded(a, b, r):
    """What two shapes share, with the edge between them rounded to radius r."""
    u, v = np.maximum(r + a, 0), np.maximum(r + b, 0)
    return np.minimum(-r, np.maximum(a, b)) + np.sqrt(u * u + v * v)


def melted(a, b, r):
    """Two shapes as one, with the corner between them filled to radius r."""
    return -rounded(-a, -b, r)


def distance(inside, h):
    """Signed distance to the border of a yes or no block; half a step off at worst."""
    return (nd.distance_transform_edt(~inside, sampling=h) - nd.distance_transform_edt(inside, sampling=h)).astype(np.float32) + np.where(inside, h / 2, -h / 2).astype(np.float32)


def closing(inside, r, h):
    """The shape with every gap narrower than 2 r filled."""
    grown = nd.distance_transform_edt(~inside, sampling=h) < r
    return (r - nd.distance_transform_edt(grown, sampling=h)).astype(np.float32)


blur = lambda a, mm, h: nd.gaussian_filter(a, mm / h, truncate=3)


def sample(a, p):
    """A block's value between its points; p in steps."""
    return nd.map_coordinates(a, np.asarray(p).T, order=1, mode='nearest')


@njit(parallel=True, fastmath=True)
def feet_apart(d, foot, h, widest, near, far):
    """Where neighbouring points have their nearest point of a shape in quite different directions: the middle of a groove.
    Gives back places in steps, the angle between the two directions as its cosine, and how far apart the two nearest points lie."""
    nx, ny, nz = d.shape
    room = 80000
    count, out = np.zeros(nx, np.int64), np.zeros((nx, room, 5), np.float32)
    for i in prange(1, nx - 1):
        k = 0
        for j in range(1, ny - 1):
            for l in range(1, nz - 1):
                if d[i, j, l] < near or d[i, j, l] > far:
                    continue
                q0, q1, q2 = foot[0, i, j, l], foot[1, i, j, l], foot[2, i, j, l]
                ux, uy, uz = i - q0, j - q1, l - q2
                uu = ux * ux + uy * uy + uz * uz
                for a in range(3):
                    e0, e1, e2 = a == 0, a == 1, a == 2
                    p0, p1, p2 = foot[0, i + e0, j + e1, l + e2], foot[1, i + e0, j + e1, l + e2], foot[2, i + e0, j + e1, l + e2]
                    vx, vy, vz = i + e0 - p0, j + e1 - p1, l + e2 - p2
                    vv = vx * vx + vy * vy + vz * vz
                    if vv ** .5 * h < near:
                        continue
                    c = (ux * vx + uy * vy + uz * vz) / (uu * vv) ** .5
                    if c > widest or k >= room:
                        continue
                    apart = 2. * ((p0 - q0) * e0 + (p1 - q1) * e1 + (p2 - q2) * e2)
                    t = min(max(((i - p0) ** 2 + (j - p1) ** 2 + (l - p2) ** 2 - uu) / apart, 0.), 1.) if apart != 0 else .5
                    out[i, k, 0], out[i, k, 1], out[i, k, 2], out[i, k, 3] = i + t * e0, j + t * e1, l + t * e2, c
                    out[i, k, 4] = ((p0 - q0) ** 2 + (p1 - q1) ** 2 + (p2 - q2) ** 2) ** .5 * h
                    k += 1
        count[i] = k
    return out, count


@njit(fastmath=True)
def spread(mask, label, dist, rounds):
    """Every point of the mask gets the label of the seed (dist 0) that is nearest to it on a way inside the mask."""
    nx, ny, nz = mask.shape
    for r in range(rounds):
        moved = 0
        for way in range(8):
            sx, sy, sz = 1 - 2 * (way & 1), 1 - 2 * (way >> 1 & 1), 1 - 2 * (way >> 2 & 1)
            for a in range(1, nx - 1):
                i = a if sx > 0 else nx - 1 - a
                for b in range(1, ny - 1):
                    j = b if sy > 0 else ny - 1 - b
                    for c in range(1, nz - 1):
                        l = c if sz > 0 else nz - 1 - c
                        if not mask[i, j, l]:
                            continue
                        best, who = dist[i, j, l], label[i, j, l]
                        for u in range(2):
                            for v in range(2):
                                for w in range(2):
                                    s = u + v + w
                                    if s == 0:
                                        continue
                                    p, q, o = i - u * sx, j - v * sy, l - w * sz
                                    if mask[p, q, o]:
                                        t = dist[p, q, o] + (1. if s == 1 else 1.41421 if s == 2 else 1.73205)
                                        if t < best - 1e-4:
                                            best, who = t, label[p, q, o]
                        if best < dist[i, j, l]:
                            dist[i, j, l], label[i, j, l] = best, who
                            moved += 1
        if moved == 0:
            break
    return r


# ------------------------------------------------------------------ from blocks to surfaces
@njit
def _cells(L):
    nx, ny, nz = L.shape
    at = np.full((nx, ny, nz), -1, np.int32)
    n = 0
    for i in range(nx - 1):
        for j in range(ny - 1):
            for l in range(nz - 1):
                a = L[i, j, l]
                if a != L[i + 1, j, l] or a != L[i, j + 1, l] or a != L[i, j, l + 1] or a != L[i + 1, j + 1, l] or a != L[i + 1, j, l + 1] or a != L[i, j + 1, l + 1] or a != L[i + 1, j + 1, l + 1]:
                    at[i, j, l] = n
                    n += 1
    return at, n


@njit(fastmath=True)
def _net(L, f, at, n):
    nx, ny, nz = L.shape
    v = np.zeros((n, 3), np.float32)
    skin = np.zeros(n, np.uint8)  # whether the outside comes to this point
    quads, m = 0, 0
    for i in range(nx - 1):
        for j in range(ny - 1):
            for l in range(nz - 1):
                k = at[i, j, l]
                a = L[i, j, l]
                if i > 0 and j > 0 and l > 0:
                    m += (a != L[i + 1, j, l]) + (a != L[i, j + 1, l]) + (a != L[i, j, l + 1])
                if k < 0:
                    continue
                s0, s1, s2, c = 0., 0., 0., 0
                t0, t1, t2, e = 0., 0., 0., 0
                for axis in range(3):
                    for u in range(2):
                        for w in range(2):
                            if axis == 0:
                                p, q = (i, j + u, l + w), (i + 1, j + u, l + w)
                            elif axis == 1:
                                p, q = (i + u, j, l + w), (i + u, j + 1, l + w)
                            else:
                                p, q = (i + u, j + w, l), (i + u, j + w, l + 1)
                            A, B = L[p], L[q]
                            if A == B:
                                continue
                            if A == 0 or B == 0:
                                fa, fb = f[p], f[q]
                                t = fa / (fa - fb) if fa * fb < 0 else .5
                                s0 += p[0] + t * (axis == 0); s1 += p[1] + t * (axis == 1); s2 += p[2] + t * (axis == 2); c += 1
                            else:
                                t0 += p[0] + .5 * (axis == 0); t1 += p[1] + .5 * (axis == 1); t2 += p[2] + .5 * (axis == 2); e += 1
                if c:
                    v[k, 0], v[k, 1], v[k, 2], skin[k] = s0 / c, s1 / c, s2 / c, 1
                else:
                    v[k, 0], v[k, 1], v[k, 2] = t0 / e, t1 / e, t2 / e
    F, P = np.zeros((2 * m, 3), np.int32), np.zeros((2 * m, 2), np.uint8)
    m = 0
    for i in range(1, nx - 1):
        for j in range(1, ny - 1):
            for l in range(1, nz - 1):
                a = L[i, j, l]
                for axis in range(3):
                    if axis == 0:
                        b, q = L[i + 1, j, l], (at[i, j - 1, l - 1], at[i, j, l - 1], at[i, j, l], at[i, j - 1, l])
                    elif axis == 1:
                        b, q = L[i, j + 1, l], (at[i - 1, j, l - 1], at[i - 1, j, l], at[i, j, l], at[i, j, l - 1])
                    else:
                        b, q = L[i, j, l + 1], (at[i - 1, j - 1, l], at[i, j - 1, l], at[i, j, l], at[i - 1, j, l])
                    if a == b:
                        continue
                    p0, p1, p2, p3 = q
                    # cut the square along its shorter diagonal
                    d0 = (v[p0, 0] - v[p2, 0]) ** 2 + (v[p0, 1] - v[p2, 1]) ** 2 + (v[p0, 2] - v[p2, 2]) ** 2
                    d1 = (v[p1, 0] - v[p3, 0]) ** 2 + (v[p1, 1] - v[p3, 1]) ** 2 + (v[p1, 2] - v[p3, 2]) ** 2
                    if d0 <= d1:
                        F[m] = (p0, p1, p2); F[m + 1] = (p0, p2, p3)
                    else:
                        F[m] = (p0, p1, p3); F[m + 1] = (p1, p2, p3)
                    P[m], P[m + 1] = (a, b), (a, b)
                    m += 2
    return v, skin, F[:m], P[:m]


def net(L, f):
    """The surfaces between the labels of a block (surface nets). f is a signed distance that is 0 on the border with label
    0, the outside. Gives back points in steps, whether each is on the outside, triangles, and the labels behind and in
    front of each triangle: it faces from the first to the second."""
    at, n = _cells(L)
    return _net(L, f, at, n)


def surface(f):
    """The surface where a block is 0, facing out: points in steps, triangles."""
    v, _, F, P = net((f < 0).astype(np.uint8), f.astype(np.float32))
    F = np.where((P[:, 0] == 0)[:, None], F[:, ::-1], F)
    return v, F


def rope(box, way, r):
    """Round tubes as one shape: along a line of points (mm), or several, of radius r (one, or one for each point)."""
    out = np.full(box.n, 9., np.float32)
    for way in ([way] if np.ndim(way) == 2 else way):
        way, wide = np.asarray(way, float), np.broadcast_to(r, len(way)).astype(float)
        for a, b, ra, rb in zip(way, way[1:], wide, wide[1:]):
            lo = np.floor((np.minimum(a, b) - max(ra, rb) - 3) / box.h).astype(int).clip(box.lo, box.hi) - box.lo
            hi = np.ceil((np.maximum(a, b) + max(ra, rb) + 3) / box.h).astype(int).clip(box.lo, box.hi) - box.lo
            if (hi <= lo).any():
                continue
            at = tuple(slice(i, j) for i, j in zip(lo, hi))
            q = [box.axis(k)[tuple(at[k] if i == k else slice(None) for i in range(3))] - a[k] for k in range(3)]
            d = b - a
            t = (sum(x * y for x, y in zip(q, d)) / max(d @ d, 1e-9)).clip(0, 1)
            out[at] = np.minimum(out[at], np.sqrt(sum((x - t * y) ** 2 for x, y in zip(q, d))) - ra - (rb - ra) * t)
    return out


def channel(box):
    """The two narrow ways of the fluid through the stem, across the midline: the aqueduct, about as wide as measured (2.0 mm, PubMed 11199433),
    and the thin canal down the medulla, along the atlas's course but 1 mm wide so that it can be seen."""
    way = [[0, 4.2, -5], [0, 5.9, -7], [0, 7.8, -9.3], [0, 9.3, -10.8], [0, 10.7, -13.8], [0, 11.6, -16.8], [0, 12.2, -19.8], [0, 12.8, -23], [0, 13, -26.5]]
    canal = [[0, 11, -61], [0, 9.6, -63.2], [0, 8.7, -64.5], [0, 8.3, -66], [0, 7.7, -68], [0, 7, -70.5], [0, 6.4, -74.5]]
    return rope(box, way, 1.1), rope(box, canal, .5)


def membrane(pial, h, off=None):
    """The outer membrane, which sags from crown to crown over the grooves: its level, and where it is seen to part from the folds (> 0).
    Where `off` is 0 it spans openings of up to 10 mm as well, 1 mm lower; elsewhere it sinks into them."""
    film = blur(closing(pial < 0, 2., h), .35, h)
    if off is not None:
        film = blur(np.minimum(film, closing(pial < 0, 5., h) + 1 + off), .35, h)
    apart = blur(pial - film, .8, h) - .05
    piece = nd.label((apart > 0) & (np.abs(film) < 1))[0]
    apart[(piece > 0) & (np.bincount(piece.ravel())[piece] * h ** 3 < 60)] = -.05      # without scraps under 30 mm2
    return film, apart
