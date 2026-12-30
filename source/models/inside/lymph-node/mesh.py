"""Tools: a surface through a block of numbers (marching cubes, with a flat, clean cut on its first layer), thinning, tubes, noise. Any unit."""
import os, subprocess
import numpy as np
from numba import njit
from scipy import ndimage as nd

HERE = os.path.dirname(os.path.abspath(__file__))
TMP = f'{HERE}/tmp'
unit = lambda a: a / np.linalg.norm(a, axis=-1, keepdims=True).clip(1e-12)
ease = lambda x, a, b: (lambda t: t * t * (3 - 2 * t))(np.clip((np.asarray(x) - a) / (b - a), 0, 1))
run = lambda p: np.append(0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1)))

# ------------------------------------------------------------------ the table of marching cubes, worked out instead of typed in
CORNER = np.array([[i >> 2 & 1, i >> 1 & 1, i & 1] for i in range(8)])
EDGE = [(a, b) for a in range(8) for b in range(a + 1, 8) if abs(CORNER[a] - CORNER[b]).sum() == 1]
EDGE_AT = np.array([(int(np.flatnonzero(CORNER[a] != CORNER[b])[0]), *CORNER[a]) for a, b in EDGE])      # its axis, and the corner it starts from


def _table():
    faces = []
    for k in range(3):
        u, w = (k + 1) % 3, (k + 2) % 3
        for side in (0, 1):
            ring = []
            for a, b in ((0, 0), (1, 0), (1, 1), (0, 1)):
                c = [0, 0, 0]
                c[k], c[u], c[w] = side, a, b
                ring.append(c[0] * 4 + c[1] * 2 + c[2])
            faces.append(ring if side else ring[::-1])                       # seen from outside the cube they run counterclockwise
    out = []
    for case in range(256):
        into, follow = [case >> c & 1 for c in range(8)], {}
        for ring in faces:
            for i in range(4):
                if into[ring[i]] and not into[ring[i - 1]]:                  # a run of inner corners begins here
                    j = i
                    while into[ring[(j + 1) % 4]]:
                        j += 1
                    e = lambda p, q: EDGE.index((min(p, q), max(p, q)))
                    follow[e(ring[j % 4], ring[(j + 1) % 4])] = e(ring[i - 1], ring[i])
        tris = []
        while follow:
            first, at = next(iter(follow.items()))
            loop = [first]
            del follow[first]
            while at != first:
                loop.append(at)
                at = follow.pop(at)
            tris += [(loop[0], loop[i], loop[i + 1]) for i in range(1, len(loop) - 1)]
        out.append(tris)
    n = max(map(len, out))
    t = np.full((256, n, 3), -1)
    for i, tris in enumerate(out):
        if tris:
            t[i, :len(tris)] = tris
    return t, np.array(list(map(len, out)))


TRIS, COUNT = _table()


@njit(cache=True)
def _march(a, TRIS, COUNT, EDGE_AT):
    nx, ny, nz = a.shape
    nv = nt = 0
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                s = a[i, j, k] < 0
                nv += (i + 1 < nx and s != (a[i + 1, j, k] < 0)) + (j + 1 < ny and s != (a[i, j + 1, k] < 0)) + (k + 1 < nz and s != (a[i, j, k + 1] < 0))
                if i + 1 < nx and j + 1 < ny and k + 1 < nz:
                    c = 0
                    for m in range(8):
                        c |= (a[i + (m >> 2 & 1), j + (m >> 1 & 1), k + (m & 1)] < 0) << m
                    nt += COUNT[c]
    v, f = np.empty((nv, 3), np.float32), np.empty((nt, 3), np.int32)
    at = np.full((2, 3, ny, nz), -1, np.int32)
    nv = nt = 0

    def number(i, slot, nv):
        for j in range(ny):
            for k in range(nz):
                p = a[i, j, k]
                for ax in range(3):
                    q = (i + (ax == 0), j + (ax == 1), k + (ax == 2))
                    if q[0] >= nx or q[1] >= ny or q[2] >= nz:
                        continue
                    r = a[q]
                    if (p < 0) == (r < 0):
                        continue
                    t = p / (p - r)
                    v[nv, 0], v[nv, 1], v[nv, 2] = i + (ax == 0) * t, j + (ax == 1) * t, k + (ax == 2) * t
                    at[slot, ax, j, k] = nv
                    nv += 1
        return nv

    nv = number(0, 0, nv)
    for i in range(nx - 1):
        nv = number(i + 1, (i + 1) % 2, nv)
        for j in range(ny - 1):
            for k in range(nz - 1):
                c = 0
                for m in range(8):
                    c |= (a[i + (m >> 2 & 1), j + (m >> 1 & 1), k + (m & 1)] < 0) << m
                for t in range(COUNT[c]):
                    for m in range(3):
                        e = EDGE_AT[TRIS[c, t, m]]
                        f[nt, m] = at[(i + e[1]) % 2, e[0], j + e[2], k + e[3]]
                    nt += 1
    return v, f


def march(a):
    """The surface where a block of numbers passes zero, below zero being inside, in steps of the grid."""
    v, f = _march(a, TRIS, COUNT, EDGE_AT)
    return v.astype(float), f[:, ::-1]


def loose(v, f):
    """Which connected piece each point belongs to."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    e = np.concatenate([f[:, :2], f[:, 1:]])
    return connected_components(coo_matrix((np.ones(len(e)), e.T), (len(v), len(v))), False)[1]


def used(v, f, *more):
    u, g = np.unique(f, return_inverse=True)
    return (v[u], g.reshape(-1, 3), *(None if m is None else m[u] for m in more))


def thin(v, f, n, error, bend, lock=None, least=0):
    """Fewer triangles: no point of the surface moves by more than `error`."""
    at = f'{TMP}/thin{os.getpid()}'
    for end, a, kind in (('v', v, '<f4'), ('n', n, '<f4'), ('f', f, '<u4'), ('lock', np.zeros(len(v)) if lock is None else lock, 'u1')):
        np.ascontiguousarray(a).astype(kind).tofile(f'{at}.{end}.bin')
    subprocess.run(['node', f'{HERE}/thin.mjs', at, str(error), str(bend), str(least)], check=True)
    g = np.fromfile(f'{at}.out.bin', '<u4').reshape(-1, 3).astype(int)
    for end in ('v', 'n', 'f', 'lock', 'out'):
        os.remove(f'{at}.{end}.bin')
    return used(v, g, n)


def facing(v, f):
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    return unit(np.stack([np.bincount(f.ravel(), weights=np.repeat(n[:, k], 3), minlength=len(v)) for k in range(3)], 1))


_block = nd.spline_filter(np.random.default_rng(5).random((48, 48, 48)), 3, mode='grid-wrap').astype(np.float32)


def noise(p, wide, seed=0):
    """Smooth noise, about -1 to 1, that wanders over `wide`."""
    q = np.asarray(p, float) / wide + np.array([.37, .71, .13]) * seed * 11.3
    return (nd.map_coordinates(_block, np.moveaxis(q, -1, 0) % 48, order=3, mode='grid-wrap', prefilter=False) - .5) * 2


def smooth_line(points, step):
    """Points about `step` apart along a smooth curve through some points."""
    import sys
    sys.path.insert(0, os.path.dirname(HERE))
    from shapes import smooth_path
    p = np.asarray(points, float)
    return smooth_path(p, max(int(np.ceil(run(p)[-1] / step)) + 1, 3))


def tube(path, radius, sides=8, caps=(True, True), flat=None):
    """A round tube: points, triangles, the way it faces, how far along and round each point lies. A capped end is a small dome."""
    path, r = np.asarray(path, float), np.broadcast_to(radius, len(path)).astype(float)
    t = unit(np.gradient(path, axis=0))
    s = unit(np.cross(t[0], [0, 0, 1] if abs(t[0][2]) < .9 else [1, 0, 0]))
    rows, at = [], []
    ring = np.arange(sides) / sides * 2 * np.pi
    for p, d, q in zip(path, t, r):
        s = unit(s - d * (s @ d))
        b = np.cross(d, s)
        rows.append((p, d, q, s, b))
    slope = np.gradient(r, run(path).clip(1e-9) + np.arange(len(r)) * 1e-9)
    P, N = [], []
    for (p, d, q, s, b), k in zip(rows, slope):
        o = np.cos(ring)[:, None] * s + np.sin(ring)[:, None] * b
        P.append(p + q * o)
        N.append(unit(o - d * k))
    n = len(path)
    i, j = np.arange(n * sides).reshape(n, sides), np.roll(np.arange(n * sides).reshape(n, sides), -1, 1)
    a, b_, c, d_ = i[:-1].ravel(), j[:-1].ravel(), j[1:].ravel(), i[1:].ravel()
    f = [np.stack([a, b_, c], 1), np.stack([a, c, d_], 1)]
    V, M = np.concatenate(P), np.concatenate(N)
    for end, cap in enumerate(caps):
        if cap:
            row, way = (0, -1) if end == 0 else (n - 1, 1)
            V, M = np.concatenate([V, [path[row] + way * t[row] * r[row] * .7]]), np.concatenate([M, [way * t[row]]])
            x, y = i[row], j[row]
            f.append(np.stack([y, x, np.full(sides, len(V) - 1)], 1) if end == 0 else np.stack([x, y, np.full(sides, len(V) - 1)], 1))
    return V, np.concatenate(f), M
