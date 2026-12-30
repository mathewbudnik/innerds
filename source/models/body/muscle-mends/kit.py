"""Tools shared by build.py, check.py and look.py: the body in millimetres (its own frame: +X its left, -Y its front, +Z up),
signed distances to any part, meshes that are bent with a soft falloff, surfaces drawn out of distance fields, and swept bellies.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
os.makedirs(f'{HERE}/tmp/numba', exist_ok=True)
os.environ.setdefault('NUMBA_CACHE_DIR', f'{HERE}/tmp/numba')
sys.dont_write_bytecode = True
sys.path += [f'{ROOT}/tools', f'{ROOT}/models/body/nerves', f'{ROOT}/models/body']  # last, so that no build.py or check.py in there is taken for the one here
import numba as nb  # noqa: E402
import numpy as np  # noqa: E402
from scipy import ndimage as nd  # noqa: E402
from scipy.sparse import coo_matrix, csr_matrix, diags, identity  # noqa: E402
from scipy.sparse.csgraph import connected_components, dijkstra  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402
import body_now as now  # noqa: E402
import bp3d  # noqa: E402
import geom as G  # noqa: E402

A = lambda *p: np.array(p, float)
unit = lambda x: np.asarray(x, float) / np.linalg.norm(x, axis=-1, keepdims=True).clip(1e-12)


def ease(x, a, b):
    """0 at a, 1 at b, flat at both ends"""
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


# ------------------------------------------------------------------------------------------------------------ meshes
def weld(v, f, near=.002):
    """points that coincide joined, triangles without area dropped"""
    _, first, inv = np.unique(np.round(v / near).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    f = inv.ravel()[f]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]
    return v[first], f


def part(ids):
    """a part, or several, of the map as it is today (mm)"""
    v, f = now.part(ids)
    return weld(v * 1000, f)


def shape(sid):
    """one shape of the map as it is today (mm), points as they are"""
    v, f = now.shape(sid)
    return v * 1000, f


def single(v, f, near=.05):
    """without the flaps of a few hundredths of a millimetre on which more than two faces share an edge: there the points become one, and
    faces that then lie back to back go"""
    e, n = np.unique(np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0, return_counts=True)
    many = np.unique(e[n > 2])
    if not len(many):
        return v, f
    tree = cKDTree(v[many])
    d, i = tree.query(v)
    first = many[[min(q) for q in tree.query_ball_point(v[many], near)]]
    f = np.where(d < near, first[i], np.arange(len(v)))[f]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]
    _, i, n = np.unique(np.sort(f, 1), axis=0, return_inverse=True, return_counts=True)
    return compact(v, f[n[i.ravel()] == 1])


def source(sid):
    """one shape of the source at full detail (mm), closed: points that coincide joined"""
    v, f = bp3d.arrays(sid)
    return single(*weld(v * 1000, f))


def mirrored(v, f):
    return v * [-1, 1, 1], f[:, ::-1]


def normals(v, f):
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    out = np.stack([np.bincount(f.ravel(), np.repeat(n[:, k], 3), len(v)) for k in range(3)], 1)
    return unit(out)


def links(f, n):
    """for each point its neighbours along the surface, as a matrix whose rows add up to one"""
    e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e = np.unique(np.vstack([e, e[:, ::-1]]), axis=0)
    m = csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n))
    return diags(1 / np.asarray(m.sum(1)).ravel().clip(1)) @ m


def pieces(f, n):
    """which connected piece each point belongs to"""
    return connected_components(coo_matrix((np.ones(len(f) * 3), (f.ravel(), f[:, [1, 2, 0]].ravel())), (n, n)), directed=False)[1]


def compact(v, f, *more):
    used, f = np.unique(f, return_inverse=True)
    return (v[used], f.reshape(-1, 3), *(m[used] for m in more))


def joined(meshes):
    vs, fs, at = [], [], 0
    for v, f, *_ in meshes:
        vs.append(v), fs.append(f + at)
        at += len(v)
    return np.concatenate(vs), np.concatenate(fs)


def along(v, f, start, reach=None):
    """distance over the surface (along its edges) from some points; inf beyond reach"""
    e = np.unique(np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0)
    g = coo_matrix((np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1) + 1e-9, (e[:, 0], e[:, 1])), (len(v),) * 2).tocsr()
    return dijkstra(g, directed=False, indices=np.atleast_1d(start), min_only=True, limit=np.inf if reach is None else reach)


def dots(v, f, step):
    """points scattered evenly over a surface, about `step` apart"""
    return G.scatter(v, f, np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1) / 2, step)[0]


class Net:
    """points about `step` apart on the skin, linked with their neighbours: values over the skin are gathered and smoothed on it"""

    def __init__(self, q, step=1.5, near=8, whole=False):
        self.q = q if whole else q[np.sort(np.unique(np.floor(q / step).astype(int), axis=0, return_index=True)[1])]
        self.tree, n = cKDTree(self.q), len(self.q)
        d, i = self.tree.query(self.q, near + 1)
        ok = d[:, 1:].ravel() < step * 3
        m = coo_matrix((np.ones(ok.sum()), (np.repeat(np.arange(n), near)[ok], i[:, 1:].ravel()[ok])), (n, n)).tocsr()
        m = ((m + m.T) > 0).astype(float)
        self.L = diags(1 / np.asarray(m.sum(1)).ravel().clip(1)) @ m

    def soft(self, x, rounds=1, share=.5):
        for _ in range(rounds):
            x = x + share * (self.L @ x - x)
        return x

    def least(self, q, x, r):
        """for every point of the net the smallest x of the points q nearer than r (inf: none)"""
        out = np.full(len(self.q), np.inf)
        near = self.tree.query_ball_point(q, r)
        np.minimum.at(out, np.concatenate(near).astype(int), x[np.repeat(np.arange(len(q)), [len(a) for a in near])])
        return out

    def at(self, p, x, k=5, wide=1.2):
        """a value of the net at other points"""
        d, i = self.tree.query(p, k)
        g = np.exp(-(d / wide) ** 2) + 1e-9
        return (x[i] * g).sum(1) / g.sum(1)

    def raised(self, need, rounds, share=.5):
        """the least bulging values nowhere below `need`"""
        u = need.clip(0)
        for _ in range(rounds):
            u = np.maximum(need, self.soft(u, 1, share))
        return u


# ------------------------------------------------------------------------------------------------ distances to shapes
class Solid(G.Field):
    """signed distance (mm, positive outside) to one closed shape or several, and the way out of it"""

    def __init__(self, v, f, step=1.2, open_=False):
        v, f = weld(v, f)
        ar = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1) / 2
        f, ar = f[ar > 1e-7], ar[ar > 1e-7]
        if G.volume(v, f) < 0 and not open_:  # an open sheet keeps its own two sides
            f = f[:, ::-1]
        self.v, self.f, self.names = v, f, ['']
        p, t = G.scatter(v, f, ar, step)
        self.load((p, t, v[f], G.pseudo_normals(v, f), np.zeros(len(f), np.int32)))
        self.box = v.min(0), v.max(0)

    def near(self, p):
        """the nearest point of the surface"""
        d, g = self(p)
        return np.atleast_2d(p) - g * d[:, None], d

    def deep(self, p):
        """depth inside (0: outside), the side checked by counting crossings: for shapes with thin folds"""
        p = np.atleast_2d(np.asarray(p, float))
        out = np.zeros(len(p))
        k = np.flatnonzero(((p > self.box[0]) & (p < self.box[1])).all(1))
        for i in range(0, len(k), 4000):
            q = k[i:i + 4000]
            q = q[G.inside(self.v, self.f, p[q])]
            if len(q):
                out[q] = np.abs(self(p[q])[0])
        return out


_kept = {}


def solid(ids, step=1.2):
    """distance field of a part (or parts joined, or shapes 'FJ...') of the map as it is today"""
    key = (ids if isinstance(ids, str) else tuple(ids), step)
    if key not in _kept:
        ids = [ids] if isinstance(ids, str) else list(ids)
        _kept[key] = Solid(*joined([shape(i) if i in now.SHAPES else part(i) for i in ids]), step)
    return _kept[key]


# ----------------------------------------------------------------------------------- a surface drawn out of a field
CORNERS = np.array([(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0), (0, 0, 1), (1, 0, 1), (0, 1, 1), (1, 1, 1)])
TETS = np.array([(0, 1, 3, 7), (0, 3, 2, 7), (0, 2, 6, 7), (0, 6, 4, 7), (0, 4, 5, 7), (0, 5, 1, 7)])  # six tetrahedra round one diagonal: neighbours fit


@nb.njit(cache=True)
def _march(F, level):
    nx, ny, nz = F.shape
    keys, tri = [], []
    C = ((0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0), (0, 0, 1), (1, 0, 1), (0, 1, 1), (1, 1, 1))
    T = ((0, 1, 3, 7), (0, 3, 2, 7), (0, 2, 6, 7), (0, 6, 4, 7), (0, 4, 5, 7), (0, 5, 1, 7))
    N = nx * ny * nz
    val = np.zeros(8)
    num = np.zeros(8, np.int64)
    for x in range(nx - 1):
        for y in range(ny - 1):
            for z in range(nz - 1):
                lo = hi = 0
                for c in range(8):
                    i, j, k = x + C[c][0], y + C[c][1], z + C[c][2]
                    val[c] = F[i, j, k] - level
                    num[c] = (i * ny + j) * nz + k
                    if val[c] < 0: lo += 1
                    else: hi += 1
                if lo == 0 or hi == 0: continue
                for t in range(6):
                    a, b, c, d = T[t]
                    ins = [q for q in (a, b, c, d) if val[q] < 0]
                    out = [q for q in (a, b, c, d) if val[q] >= 0]
                    if len(ins) == 0 or len(out) == 0: continue
                    e = []
                    if len(ins) == 1: e = [(ins[0], out[0]), (ins[0], out[1]), (ins[0], out[2])]
                    elif len(ins) == 3: e = [(ins[0], out[0]), (ins[1], out[0]), (ins[2], out[0])]
                    else: e = [(ins[0], out[0]), (ins[0], out[1]), (ins[1], out[1]), (ins[1], out[0])]
                    p = []
                    for u, w in e:
                        g, h = num[u], num[w]
                        p.append(min(g, h) * N + max(g, h))
                    # turn it so that it faces from inside to outside
                    P = [np.array([0., 0., 0.]) for _ in range(len(e))]
                    for m in range(len(e)):
                        u, w = e[m]
                        s = val[u] / (val[u] - val[w])
                        for r in range(3): P[m][r] = C[u][r] + (C[w][r] - C[u][r]) * s
                    n = np.cross(P[1] - P[0], P[2] - P[0])
                    way = np.array([0., 0., 0.])
                    for r in range(3):
                        way[r] = sum([C[q][r] * 1. for q in out]) / len(out) - sum([C[q][r] * 1. for q in ins]) / len(ins)
                    if (n * way).sum() < 0: p = p[::-1]
                    tri.append((p[0], p[1], p[2]))
                    if len(p) == 4: tri.append((p[0], p[2], p[3]))
    return np.array(tri)


def drawn(F, lo, step, level=0.):
    """the closed surface where a field on a grid (negative inside) passes `level`; marching tetrahedra, so it never has holes"""
    T = _march(F, level)
    if not len(T): return np.zeros((0, 3)), np.zeros((0, 3), int)
    N = F.size
    key, inv = np.unique(T.ravel(), return_inverse=True)
    a, b = key // N, key % N
    fa, fb = F.ravel()[a] - level, F.ravel()[b] - level
    s = np.clip(fa / (fa - fb), .02, .98)[:, None]
    pa, pb = (np.stack(np.unravel_index(k, F.shape), 1).astype(float) for k in (a, b))
    v = np.asarray(lo) + (pa + (pb - pa) * s) * step
    f = inv.reshape(-1, 3)
    return (v, f) if G.volume(v, f) > 0 else (v, f[:, ::-1])


def grid(lo, hi, step):
    """a grid over a box: its corner, its shape and its points"""
    lo = np.asarray(lo, float)
    n = np.ceil((np.asarray(hi, float) - lo) / step).astype(int) + 1
    return lo, n, np.stack(np.meshgrid(*(lo[k] + np.arange(n[k]) * step for k in range(3)), indexing='ij'), -1)


def taubin(v, f, rounds, share=None, up=.5, down=-.53):
    """smoothing that does not shrink"""
    L = links(f, len(v))
    w = 1 if share is None else np.asarray(share)[:, None]
    for _ in range(rounds):
        for k in (up, down):
            v = v + (L @ v - v) * k * w
    return v


# ------------------------------------------------------------------------------------------------- bending a shape
def spread(v, f, move, fixed=None, rounds=60, hold=.0):
    """a displacement known at some points (nan elsewhere) spread smoothly over the rest of the surface: harmonic, with `hold`
    pulling it to zero far away; `fixed`: points that stay"""
    n = len(v)
    L = identity(n) - links(f, n)
    known = np.isfinite(move[:, 0])
    if fixed is not None: known = known | fixed
    val = np.where(np.isfinite(move), move, 0)
    from scipy.sparse.linalg import spsolve
    M = (L.T @ L + hold * identity(n)).tocsr()
    k, u = np.flatnonzero(known), np.flatnonzero(~known)
    out = val.copy()
    if len(u):
        rhs = -M[u][:, k] @ val[k]
        out[u] = spsolve(M[u][:, u].tocsc(), rhs).reshape(len(u), 3)
    return out


# ------------------------------------------------------------------------------------------------------ report
def closed(f):
    e = np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)
    return bool((np.unique(e, axis=0, return_counts=True)[1] == 2).all())


# ------------------------------------------------------------------------------- sheets seen as heights over a plane
@nb.njit(cache=True)
def _heights(v, f, a, b, h, lo, step, na, nb_, top, low):
    for t in range(len(f)):
        i, j, k = f[t]
        ax, ay, bx, by, cx, cy = v[i, a] - lo[0], v[i, b] - lo[1], v[j, a] - lo[0], v[j, b] - lo[1], v[k, a] - lo[0], v[k, b] - lo[1]
        d = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(d) < 1e-12: continue
        for p in range(max(0, int(np.ceil(min(ax, bx, cx) / step))), min(na - 1, int(max(ax, bx, cx) / step)) + 1):
            for q in range(max(0, int(np.ceil(min(ay, by, cy) / step))), min(nb_ - 1, int(max(ay, by, cy) / step)) + 1):
                x, y = p * step, q * step
                u = ((by - cy) * (x - cx) + (cx - bx) * (y - cy)) / d
                w = ((cy - ay) * (x - cx) + (ax - cx) * (y - cy)) / d
                if u < -1e-9 or w < -1e-9 or u + w > 1 + 1e-9: continue
                z = u * v[i, h] + w * v[j, h] + (1 - u - w) * v[k, h]
                if z > top[p, q]: top[p, q] = z
                if z < low[p, q]: low[p, q] = z


def heights(v, f, axes, lo, step, shape):
    """for a grid in the plane of two axes: the highest and the lowest point of a mesh along the third (nan where there is none)"""
    a, b = axes
    h = 3 - a - b
    top, low = np.full(shape, -np.inf), np.full(shape, np.inf)
    _heights(v, f.astype(np.int64), a, b, h, np.asarray(lo, float), step, *shape, top, low)
    return np.where(np.isfinite(top), top, np.nan), np.where(np.isfinite(low), low, np.nan)


@nb.njit(cache=True)
def _crossings(v, f, a, b, h, lo, step, na, nb_, kind, num, at, what):
    """every place where a line along axis h through a grid point goes into (+) or out of (-) a mesh"""
    for t in range(len(f)):
        i, j, k = f[t]
        ax, ay, bx, by, cx, cy = v[i, a] - lo[0], v[i, b] - lo[1], v[j, a] - lo[0], v[j, b] - lo[1], v[k, a] - lo[0], v[k, b] - lo[1]
        d = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(d) < 1e-12: continue
        for p in range(max(0, int(np.ceil(min(ax, bx, cx) / step))), min(na - 1, int(max(ax, bx, cx) / step)) + 1):
            for q in range(max(0, int(np.ceil(min(ay, by, cy) / step))), min(nb_ - 1, int(max(ay, by, cy) / step)) + 1):
                x, y = p * step, q * step
                u = ((by - cy) * (x - cx) + (cx - bx) * (y - cy)) / d
                w = ((cy - ay) * (x - cx) + (ax - cx) * (y - cy)) / d
                if u < 0 or w < 0 or u + w > 1 or num[p, q] >= at.shape[2]: continue
                at[p, q, num[p, q]] = u * v[i, h] + w * v[j, h] + (1 - u - w) * v[k, h]
                what[p, q, num[p, q]] = kind * (1 if d * (1 if (b - a) % 3 == 1 else -1) < 0 else -1)
                num[p, q] += 1


def groove(bones, covers, lo, step, shape, least=5., within=25.):
    """for a grid over x and z: the back of the bone, and the front of what covers the first free room of at least `least` mm behind it"""
    n = np.zeros(shape, np.int64)
    at, what = np.zeros((*shape, 120)), np.zeros((*shape, 120), np.int64)
    for kind, meshes in ((1, bones), (2, covers)):
        for v, f in meshes:
            f = f if G.volume(v, f) > 0 else f[:, ::-1]
            _crossings(v, f.astype(np.int64), 0, 2, 1, np.asarray(lo, float) + 1.3e-4, step, *shape, kind, n, at, what)
    floor, roof = np.full(shape, np.nan), np.full(shape, np.nan)
    for i, j in np.argwhere(n):
        o = np.argsort(at[i, j, :n[i, j]])
        y, w = at[i, j, o], what[i, j, o]
        k = np.flatnonzero(w == -1)
        if not len(k):
            continue
        floor[i, j] = y[k[-1]]
        inside = np.cumsum(np.where(np.abs(w) == 2, np.sign(w), 0))
        rooms = [(y[m], y[m + 1]) for m in range(k[-1], len(y) - 1) if inside[m] <= 0 and y[m] - y[k[-1]] < within]
        good = [r for r in rooms if r[1] - r[0] >= least] or sorted(rooms, key=lambda r: r[0] - r[1])[:1]
        if good:
            floor[i, j], roof[i, j] = good[0]
    return floor, roof


def finer(v, f, where, longest):
    """edges longer than `longest` halved, again and again, in the part of a mesh where `where(points)` holds; stays closed"""
    v, f = v.copy(), f.copy()
    for _ in range(4):
        e = np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)
        u, inv = np.unique(e, axis=0, return_inverse=True)
        mid = v[u].mean(1)
        cut = (np.linalg.norm(v[u[:, 0]] - v[u[:, 1]], axis=1) > longest) & where(mid)
        if not cut.any():
            break
        num = np.full(len(u), -1)
        num[cut] = len(v) + np.arange(cut.sum())
        v = np.vstack([v, mid[cut]])
        m = num[inv.ravel()].reshape(3, -1).T  # middle of ab, bc, ca
        out = []
        for (a, b, c), (p, q, r) in zip(f.tolist(), m.tolist()):
            n = (p >= 0) + (q >= 0) + (r >= 0)
            if n == 0: out.append((a, b, c))
            elif n == 3: out += [(a, p, r), (p, b, q), (r, q, c), (p, q, r)]
            else:
                while not (p >= 0 and (n == 1 or q >= 0)): a, b, c, p, q, r = b, c, a, q, r, p
                if n == 1: out += [(a, p, c), (p, b, c)]
                else: out += [(p, b, q), (a, p, q), (a, q, c)]
        f = np.array(out)
    return v, f


class Side:
    """the body seen as if everything were on its left: for the right side the parts are mirrored, and what is built is mirrored back"""

    def __init__(self, name):
        self.name, self.k = name, 1 if name == 'left' else -1
        self._solids = {}

    def _id(self, i):
        return i.replace('{s}', self.name)

    def part(self, ids):
        v, f = part([self._id(i) for i in ([ids] if isinstance(ids, str) else ids)])
        return (v, f) if self.k == 1 else mirrored(v, f)

    def shape(self, left, right, full=False):
        v, f = (source if full else shape)(left if self.k == 1 else right)
        return (v, f) if self.k == 1 else mirrored(v, f)

    def solid(self, ids, step=1.2, where=None):
        """distance field of parts; `where(points)` keeps only the connected pieces with a point there"""
        key = (ids if isinstance(ids, str) else tuple(ids), step, None if where is None else id(where))
        if key not in self._solids:
            v, f = self.part(ids)
            if where is not None:
                own = pieces(f, len(v))
                f = f[np.isin(own[f[:, 0]], np.unique(own[where(v)]))]
                v, f = compact(v, f)
            self._solids[key] = Solid(v, f, step)
        return self._solids[key]

    def back(self, v, f):
        return (v, f) if self.k == 1 else mirrored(v, f)


def push_out(p, fields, need, along=None, reach=12.):
    """how far points have to go to be `need` away from every one of the fields; `along`: only this component of the way counts"""
    move = np.zeros_like(p)
    for F in fields:
        d, g = F(p, reach)
        w = np.clip(need - d, 0, None)[:, None] * g
        if along is not None:
            c = (g * along).sum(1)
            w = along * (np.clip(need - d, 0, None) * np.sign(c) / np.abs(c).clip(.5))[:, None]
        big = np.linalg.norm(w, axis=1) > np.linalg.norm(move, axis=1)
        move[big] = w[big]
    return move


def ringed(rings, ends=('flat', 'flat')):
    """a closed skin over a row of rings (stations, points round, 3); an end is closed flat or runs to a point ('point')"""
    R = np.asarray(rings, float)
    m, k = R.shape[:2]
    v, id = R.reshape(-1, 3), np.arange(m * k).reshape(m, k)
    nx = np.roll(id, -1, 1)
    alike = (ends[0] == 'zip') & (np.arange(k) >= k // 2)  # both faces of a flat sheet are split the same way, so that they never touch in a twist
    f = [np.stack([id[:-1], nx[:-1], np.where(alike, id[1:], nx[1:])], -1).reshape(-1, 3), np.stack([np.where(alike, nx[:-1], id[:-1]), nx[1:], id[1:]], -1).reshape(-1, 3)]
    for end, row, way in ((ends[0], id[0], -1), (ends[1], id[-1], 1)):
        if end == 'point':
            v = np.vstack([v, v[row].mean(0)])
            t = np.stack([row, np.roll(row, -1), np.full(k, len(v) - 1)], 1)
        elif end == 'zip':  # rungs between the upper and the lower side
            t = [(row[0], row[1], row[-1])]
            for i in range(1, k // 2 - 1):
                t += [(row[i], row[i + 1], row[-i]), (row[i + 1], row[-i - 1], row[-i])]
            t = np.array(t + [(row[k // 2 - 1], row[k // 2], row[k // 2 + 1])])
        else:  # a fan that zigzags between the two sides, so that its triangles stay stout
            t, lo, hi = [], 0, k - 1
            while hi - lo > 1:
                t.append((row[lo], row[lo + 1], row[hi]))
                lo += 1
                if hi - lo > 1:
                    t.append((row[lo], row[hi - 1], row[hi]))
                    hi -= 1
            t = np.array(t)
        f.append(t[:, ::way])
    f = np.vstack(f)
    return (v, f) if G.volume(v, f) > 0 else (v, f[:, ::-1])


def bilinear(grid, s, h):
    """values of a grid (stations, heights, ...) at fractional places"""
    s, h = np.clip(s, 0, grid.shape[0] - 1.0001), np.clip(h, 0, grid.shape[1] - 1.0001)
    i, j = s.astype(int), h.astype(int)
    a, b = s - i, h - j
    if grid.ndim > 2:
        a, b = a[..., None], b[..., None]
    return (1 - a) * ((1 - b) * grid[i, j] + b * grid[i, j + 1]) + a * ((1 - b) * grid[i + 1, j] + b * grid[i + 1, j + 1])


# --------------------------------------------------------------------------------- bellies swept along a middle line
def lead(points, bones, half, over=(), fixed=(0, -1), rounds=200, stiff=2.):
    """a line drawn through rough points, then settled: off the bones by `half` + 0.25 mm (a number or one per 1 mm step of the line is
    interpolated), below what lies over it, and as smooth as that allows"""
    p = G.resample(G.spline(np.asarray(points, float), 1.), 1.)
    h = np.interp(np.linspace(0, 1, len(p)), np.linspace(0, 1, len(np.atleast_1d(half))), np.atleast_1d(half))
    keep = p[list(fixed)].copy()
    for _ in range(rounds):
        push = push_out(p, bones, h + .25)
        cover = push_out(p, over, h + .25)
        q = p + .6 * push + .6 * cover
        q = q + (nd.gaussian_filter1d(q, stiff, axis=0, mode='nearest') - q) * .35
        q[list(fixed)] = keep
        p = q
    return p


@nb.njit(cache=True)
def _fill(n, at, what, y, gap, out):
    for i in range(n.shape[0]):
        for j in range(n.shape[1]):
            for b in range(len(y)):
                w = 0
                for k in range(n[i, j]):
                    if at[i, j, k] - gap * what[i, j, k] < y[b]:
                        w += what[i, j, k]
                if w > 0:
                    out[i, b, j] = True


def filled(meshes, lo, step, shape, y, gap=.15):
    """which points of a grid lie in one of the closed meshes, or closer than `gap`: x and z from `lo` in steps of `step` (two each), y as given"""
    out = np.zeros((shape[0], len(y), shape[1]), np.bool_)
    for v, f in meshes:
        f = f if G.volume(v, f) > 0 else f[:, ::-1]
        n = np.zeros(shape, np.int64)
        at, what = np.zeros((*shape, 60)), np.zeros((*shape, 60), np.int64)
        w = (v - (lo[0], 0, lo[1])) * (1, 1, step[0] / step[1])
        _crossings(w, f.astype(np.int64), 0, 2, 1, np.zeros(2) + 1.3e-4, step[0], *shape, 1, n, at, what)
        _fill(n, at, what, y, gap, out)
    return out


@nb.njit(cache=True)
def shares(free, h, y0, S, R, cap):
    """a groove filled with bundles: in every level (last index of `free`, a grid over x and y with cells of h) each free cell goes to the
    bundle whose circle (centre S, radius R, 0 where it is absent) it is nearest to, up to `cap` radii away; returns for each bundle and
    level the area and the sums of x and y"""
    n, m = R.shape
    out = np.zeros((n, m, 3))
    for j in range(m):
        for a in range(free.shape[0]):
            for b in range(free.shape[1]):
                if not free[a, b, j]: continue
                x, y = a * h, y0 + b * h
                best, w, far = 1e9, -1, 0.
                for i in range(n):
                    if R[i, j] > 0:
                        d = (x - S[i, j, 0]) ** 2 + (y - S[i, j, 1]) ** 2
                        if d - R[i, j] ** 2 < best:
                            best, w, far = d - R[i, j] ** 2, i, d
                if w >= 0 and far < (cap * R[w, j]) ** 2:
                    out[w, j, 0] += h * h
                    out[w, j, 1] += x * h * h
                    out[w, j, 2] += y * h * h
    return out


@nb.njit(cache=True)
def reaches(free, h, y0, S, R, cap, ways, O):
    """the same shares as outlines: how far each goes from its middle O in each direction (ways: unit vectors in the level)"""
    n, m = R.shape
    out = np.zeros((n, m, len(ways)))
    for i in range(n):
        for j in range(m):
            if R[i, j] <= 0: continue
            for w in range(len(ways)):
                r = 0.
                while r < cap * R[i, j]:
                    x, y = O[i, j, 0] + ways[w, 0] * (r + .2), O[i, j, 1] + ways[w, 1] * (r + .2)
                    a, b = int(np.floor(x / h + .5)), int(np.floor((y - y0) / h + .5))
                    if a < 0 or b < 0 or a >= free.shape[0] or b >= free.shape[1] or not free[a, b, j]: break
                    q = (x - S[i, j, 0]) ** 2 + (y - S[i, j, 1]) ** 2 - R[i, j] ** 2
                    ok = True
                    for k in range(n):
                        if k != i and R[k, j] > 0 and (x - S[k, j, 0]) ** 2 + (y - S[k, j, 1]) ** 2 - R[k, j] ** 2 < q:
                            ok = False
                            break
                    if not ok: break
                    r += .2
                out[i, j, w] = r
    return out


def rounded(p, up, a, top, low, around=14, full=2.4):
    """rings round the points p of a line: directions (m, around, 3) and radii of a rounded section, half width a, height top above and low
    below; full: 2 is an ellipse, more is boxier"""
    t = G.tangent(p)
    n = unit(up - t * (up * t).sum(1)[:, None])
    w = np.cross(n, t)
    th = np.arange(around) / around * 2 * np.pi
    c, s = np.cos(th), np.sin(th)
    d = w[:, None] * c[None, :, None] + n[:, None] * s[None, :, None]
    b = np.where(s >= 0, np.asarray(top)[:, None], np.asarray(low)[:, None])
    r = ((np.abs(c) / np.asarray(a)[:, None]) ** full + (np.abs(s) / b) ** full) ** (-1 / full)
    return d, r


@nb.njit(cache=True)
def _collapse(v, f, Q, E, cost, P, order, room, first, ring, limit, sliver):
    """one round of thinning: the cheapest edges, no two of them near one another, shrink to a point. An edge stays where the skin would
    pinch (its ends have more than two neighbours in common) or a triangle would turn over or become a splinter."""
    n = len(v)
    lock, to = np.zeros(n, np.bool_), np.arange(n)
    mark = np.full(n, -1)
    done = 0
    for e in order:
        if done >= room or cost[e] > limit:
            break
        i, j = E[e]
        if lock[i] or lock[j]:
            continue
        for k in range(first[i], first[i + 1]):
            for c in f[ring[k]]:
                mark[c] = e
        common, free = 0, True
        for k in range(first[j], first[j + 1]):
            for c in f[ring[k]]:
                if c != i and c != j and mark[c] == e:
                    common += 1
                    mark[c] = -2 - e
                if lock[c]:
                    free = False
        for k in range(first[i], first[i + 1]):
            for c in f[ring[k]]:
                if lock[c]:
                    free = False
        if common != 2 or not free:
            continue
        p, ok = P[e], True
        for m, o in ((i, j), (j, i)):
            for k in range(first[m], first[m + 1]):
                t = f[ring[k]]
                if t[0] == o or t[1] == o or t[2] == o:
                    continue
                a, b, c = v[t[0]], v[t[1]], v[t[2]]
                old = np.cross(b - a, c - a)
                a, b, c = p if t[0] == m else a, p if t[1] == m else b, p if t[2] == m else c
                new = np.cross(b - a, c - a)
                lo, ln = np.sqrt((old * old).sum()), np.sqrt((new * new).sum())
                side = max(((b - a) ** 2).sum(), ((c - a) ** 2).sum(), ((c - b) ** 2).sum())
                if ln < 1e-9 or (old * new).sum() < .55 * lo * ln or ln < sliver * side:
                    ok = False
                    break
            if not ok:
                break
        if not ok:
            continue
        for m in (i, j):
            for k in range(first[m], first[m + 1]):
                for c in f[ring[k]]:
                    lock[c] = True
        to[j] = i
        v[i] = p
        Q[i] += Q[j]
        done += 1
    return to, done


def thinned(v, f, faces, extra=None, even=.004, limit=1e9, hold=None, apart=None, sliver=.12):
    """a closed skin with about `faces` triangles: edges shrink to points where that moves the surface least (quadric errors), and it stays
    closed and unfolded. extra: a value per point, read off again from the full skin, or 'apart' for those numbers. even: how much it cares for even triangles.
    hold: points of an edge that stays where it is, the way out from it, and how firmly. apart: points with different numbers never become one,
    so that the two faces of a thin sheet keep an edge each and with it their own shading. sliver: how narrow a triangle may become"""
    v0, v, f = v, v.astype(float).copy(), f.astype(np.int64)
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    n = np.cross(b - a, c - a)
    ar = np.linalg.norm(n, axis=1)
    n /= np.maximum(ar, 1e-12)[:, None]
    ar /= 2
    q = np.concatenate([n, -(n * a).sum(1)[:, None]], 1)
    K4 = np.einsum('i,ij,ik->ijk', ar / 3, q, q)
    Q = np.zeros((len(v), 4, 4))
    w = np.zeros(len(v))
    for k in range(3):
        np.add.at(Q, f[:, k], K4), np.add.at(w, f[:, k], ar / 3)
    I = np.zeros((len(v), 4, 4))
    I[:, :3, :3] = np.eye(3)
    I[:, :3, 3] = I[:, 3, :3] = -v
    I[:, 3, 3] = (v ** 2).sum(1)
    Q += I * (w * even)[:, None, None]
    if hold is not None:
        i, way, firm = hold
        q = np.concatenate([way, -(way * v[i]).sum(1)[:, None]], 1)
        Q[i] += np.einsum('ij,ik->ijk', q, q) * firm
    while len(f) > faces:
        E = np.unique(np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0)
        if apart is not None:
            E = E[apart[E[:, 0]] == apart[E[:, 1]]]
        S = Q[E[:, 0]] + Q[E[:, 1]]
        P = np.linalg.solve(S[:, :3, :3] + np.eye(3) * 1e-9, -S[:, :3, 3][..., None])[..., 0]
        mid = v[E].mean(1)
        far = np.linalg.norm(P - mid, axis=1) > np.linalg.norm(v[E[:, 0]] - v[E[:, 1]], axis=1)
        P[far] = mid[far]
        h = np.concatenate([P, np.ones((len(P), 1))], 1)
        cost = np.einsum('ij,ijk,ik->i', h, S, h)
        order = np.argsort(cost)
        room = max(1, min((len(f) - faces + 1) // 2, max(1, len(E) // 25)))
        corner = np.argsort(f.ravel(), kind='stable')
        first = np.searchsorted(f.ravel()[corner], np.arange(len(v) + 1))
        to, done = _collapse(v, f, Q, E, cost, P, order, room, first, corner // 3, limit, sliver)
        if not done:
            break
        f = to[f]
        f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]
        used, f = np.unique(f, return_inverse=True)
        v, Q, f = v[used], Q[used], f.reshape(-1, 3)
        apart = apart if apart is None else apart[used]
    if isinstance(extra, str):
        return v, f, apart
    return (v, f) if extra is None else (v, f, extra[cKDTree(v0).query(v)[1]])


# ------------------------------------------------------------------------------------------------------------ skins that run through themselves
@nb.njit(cache=True)
def _through(p, q, e, a, b, c, tri, own, piece):
    """which edges run through a triangle of the same piece, and of another one, with which they share no corner"""
    same, other = np.zeros(len(p), np.bool_), np.zeros(len(p), np.bool_)
    for i in range(len(p)):
        d = q[i] - p[i]
        lo, hi = np.minimum(p[i], q[i]), np.maximum(p[i], q[i])
        for t in range(len(a)):
            if a[t, 0] < lo[0] and b[t, 0] < lo[0] and c[t, 0] < lo[0] or a[t, 0] > hi[0] and b[t, 0] > hi[0] and c[t, 0] > hi[0]: continue
            if a[t, 1] < lo[1] and b[t, 1] < lo[1] and c[t, 1] < lo[1] or a[t, 1] > hi[1] and b[t, 1] > hi[1] and c[t, 1] > hi[1]: continue
            if a[t, 2] < lo[2] and b[t, 2] < lo[2] and c[t, 2] < lo[2] or a[t, 2] > hi[2] and b[t, 2] > hi[2] and c[t, 2] > hi[2]: continue
            if e[i, 0] in (tri[t, 0], tri[t, 1], tri[t, 2]) or e[i, 1] in (tri[t, 0], tri[t, 1], tri[t, 2]): continue
            e1, e2 = b[t] - a[t], c[t] - a[t]
            h = np.cross(d, e2)
            det = (e1 * h).sum()
            if abs(det) < 1e-12: continue
            s = p[i] - a[t]
            u = (s * h).sum() / det
            k = np.cross(s, e1)
            w = (d * k).sum() / det
            if u < 0 or w < 0 or u + w > 1 or not 0 < (e2 * k).sum() / det < 1: continue
            if own[i] == piece[t]: same[i] = True
            else: other[i] = True
    return same, other


def crossings(v, f):
    """the edges of a mesh, which of them run through the skin of their own piece, and which through that of another"""
    e = np.unique(np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0)
    own = pieces(f, len(v))
    return e, *_through(v[e[:, 0]], v[e[:, 1]], e, v[f[:, 0]], v[f[:, 1]], v[f[:, 2]], f, own[e[:, 0]], own[f[:, 0]])


def untangled(v, f, rounds=60, only=None):
    """the few spots where a piece runs through itself, evened out until it no longer does, or as far as that helps; only: the points this may move"""
    L = links(f, len(v))
    least = np.inf, v
    for _ in range(rounds):
        e, same, _ = crossings(v, f)
        if only is not None:
            same &= only[e].all(1)
        if same.sum() < least[0]:
            least = same.sum(), v
        if not same.any():
            break
        spot = np.zeros(len(v))
        spot[e[same]] = 1
        spot = np.maximum(spot, .5 * (L @ spot > 0))[:, None] * (.5 if only is None else .5 * only[:, None])
        v = v + (L @ v - v) * spot
    return least[1]
