"""(Taken over from models/inside/stomach/mesh.py.) Tools for surfaces: distances on a grid, a surface through them, cutting along a line, smooth functions on triangles. Lengths in mm."""
import json, os, subprocess
import numpy as np
from numba import njit
from scipy import ndimage as nd
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu
from scipy.special import erfinv

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
TMP = f'{HERE}/tmp'
unit = lambda a: a / np.linalg.norm(a, axis=-1, keepdims=True).clip(1e-12)
ease = lambda x, a, b: (lambda t: t * t * (3 - 2 * t))(np.clip((np.asarray(x, float) - a) / (b - a), 0, 1))
mix = lambda a, b, t: a + (b - a) * t
run = lambda p: np.append(0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1)))


# ------------------------------------------------------------------ blocks of numbers
class Box:
    """A block of the body: first corner lo (mm), step h, n points along each axis."""

    def __init__(self, lo, hi, h):
        self.h, self.lo = float(h), np.asarray(lo, float)
        self.n = tuple(int(x) for x in np.ceil((np.asarray(hi) - self.lo) / h) + 1)

    def grid(self):
        return [(self.lo[k] + self.h * np.arange(self.n[k])).astype(np.float32).reshape([-1 if i == k else 1 for i in range(3)]) for k in range(3)]

    def points(self):
        return np.stack(np.broadcast_arrays(*self.grid()), -1)

    def at(self, a, p, order=1):
        return nd.map_coordinates(a, np.moveaxis((np.asarray(p, float) - self.lo) / self.h, -1, 0), order=order, mode='nearest', prefilter=False)

    def slope(self, a, p, d=.6, order=1):
        return np.stack([self.at(a, p + e, order) - self.at(a, p - e, order) for e in np.eye(3) * d], -1) / (2 * d)


@njit
def _fill(v, f, n):
    out = np.zeros(n, np.uint8)
    for t in range(len(f)):
        a, b, c = v[f[t, 0]], v[f[t, 1]], v[f[t, 2]]
        den = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if den == 0:
            continue
        for i in range(max(int(np.ceil(min(a[0], b[0], c[0]))), 0), min(int(np.floor(max(a[0], b[0], c[0]))), n[0] - 1) + 1):
            for j in range(max(int(np.ceil(min(a[1], b[1], c[1]))), 0), min(int(np.floor(max(a[1], b[1], c[1]))), n[1] - 1) + 1):
                x, y = i - a[0], j - a[1]
                u = (x * (c[1] - a[1]) - y * (c[0] - a[0])) / den
                w = ((b[0] - a[0]) * y - (b[1] - a[1]) * x) / den
                if u < 0 or w < 0 or u + w > 1:
                    continue
                for l in range(max(int(np.ceil(a[2] + u * (b[2] - a[2]) + w * (c[2] - a[2]))), 0), n[2]):
                    out[i, j, l] ^= 1
    return out


def fill(box, v, f):
    """Which points of a block lie inside a closed surface."""
    return _fill((v - box.lo) / box.h + 1.37e-4, f.astype(np.int64), box.n).astype(bool)


def far(inside, h):
    return (nd.distance_transform_edt(~inside, sampling=h) - nd.distance_transform_edt(inside, sampling=h)).astype(np.float32) + np.where(inside, h / 2, -h / 2).astype(np.float32)


def soft(inside, s, h):
    """The border of a yes or no block, evened out over s mm, as a distance (true near the border)."""
    g = nd.gaussian_filter(inside.astype(np.float32), s / h, truncate=3.5)
    return (s * 2 ** .5 * erfinv((1 - 2 * g).clip(-.9995, .9995))).astype(np.float32)


blur = lambda a, mm, h: nd.gaussian_filter(a, mm / h, truncate=3)


def least(a, b, k):
    """The smaller of two distances, the corner between them filled over k mm."""
    t = np.clip(.5 + .5 * (b - a) / k, 0, 1)
    return b + (a - b) * t - k * t * (1 - t)


def noise(p, over, seed=0):
    """Smooth noise in space, about -1 to 1, wandering over so many mm."""
    rng = np.random.default_rng(seed)
    table = rng.uniform(-1, 1, 4096).astype(np.float32)
    turn = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    q = np.asarray(p, float) @ turn / over + 100
    i = np.floor(q).astype(np.int64)
    t = q - i
    t = t * t * t * (t * (t * 6 - 15) + 10)
    out = 0
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                w = np.abs(1 - a - t[..., 0]) * np.abs(1 - b - t[..., 1]) * np.abs(1 - c - t[..., 2])
                out = out + w * table[((i[..., 0] + a) * 73 + (i[..., 1] + b) * 1181 + (i[..., 2] + c) * 2459) & 4095]
    return out * 1.6


# ------------------------------------------------------------------ a surface through a block, and its triangles
@njit
def _nets(G):
    nx, ny, nz = G.shape
    at, pts = np.full((nx, ny, nz), -1, np.int64), []
    for i in range(nx - 1):
        for j in range(ny - 1):
            for l in range(nz - 1):
                c, s = 0, np.zeros(3)
                for axis in range(3):
                    for u in range(2):
                        for w in range(2):
                            if axis == 0:
                                p, q = (i, j + u, l + w), (i + 1, j + u, l + w)
                            elif axis == 1:
                                p, q = (i + u, j, l + w), (i + u, j + 1, l + w)
                            else:
                                p, q = (i + u, j + w, l), (i + u, j + w, l + 1)
                            a, b = G[p], G[q]
                            if (a < 0) != (b < 0):
                                t = a / (a - b)
                                s[0] += p[0] + t * (q[0] - p[0]); s[1] += p[1] + t * (q[1] - p[1]); s[2] += p[2] + t * (q[2] - p[2])
                                c += 1
                if c:
                    at[i, j, l] = len(pts)
                    pts.append((s[0] / c, s[1] / c, s[2] / c))
    quads = []
    for i in range(1, nx - 1):
        for j in range(1, ny - 1):
            for l in range(1, nz - 1):
                a = G[i, j, l] < 0
                for axis in range(3):
                    if axis == 0:
                        b, q = G[i + 1, j, l] < 0, (at[i, j - 1, l - 1], at[i, j, l - 1], at[i, j, l], at[i, j - 1, l])
                    elif axis == 1:
                        b, q = G[i, j + 1, l] < 0, (at[i - 1, j, l - 1], at[i - 1, j, l], at[i, j, l], at[i, j, l - 1])
                    else:
                        b, q = G[i, j, l + 1] < 0, (at[i - 1, j - 1, l], at[i, j - 1, l], at[i, j, l], at[i - 1, j, l])
                    if a != b:
                        quads.append(q if a else (q[3], q[2], q[1], q[0]))
    return pts, quads


def nets(box, a):
    """Points (mm) and four-sided faces of the surface where a block passes 0, looking outward (to where it rises)."""
    p, q = _nets(np.asarray(a, np.float32))
    return np.array(p) * box.h + box.lo, np.array(q)


def edges(f):
    """Every edge once, and how many triangles share it."""
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)
    return np.unique(e, axis=0, return_counts=True)


def triangles(v, q):
    a, b, c, d = q.T
    short = np.linalg.norm(v[a] - v[c], axis=1) < np.linalg.norm(v[b] - v[d], axis=1)
    return np.concatenate([q[short][:, [0, 1, 2]], q[short][:, [0, 2, 3]], q[~short][:, [0, 1, 3]], q[~short][:, [1, 2, 3]]])


def flip(v, f, rounds=6):
    """Turn edges until the triangles are as round as they can be."""
    f = f.copy()
    for _ in range(rounds):
        e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
        t, opp = np.tile(np.arange(len(f)), 3), np.concatenate([f[:, 2], f[:, 0], f[:, 1]])
        key = np.sort(e, 1)
        order = np.lexsort((key[:, 1], key[:, 0]))
        k = key[order]
        pair = np.flatnonzero((k[1:] == k[:-1]).all(1))
        i, j = order[pair], order[pair + 1]
        a, b, c, d = e[i, 0], e[i, 1], opp[i], opp[j]
        ang = lambda o, x, y: np.arccos(np.clip(np.einsum('ij,ij->i', unit(v[x] - v[o]), unit(v[y] - v[o])), -1, 1))
        bad = ang(c, a, b) + ang(d, a, b) - np.pi
        ok = (bad > 1e-3) & (np.einsum('ij,ij->i', np.cross(v[d] - v[c], v[b] - v[c]), np.cross(v[a] - v[c], v[d] - v[c])) > 0)
        taken, flips = np.zeros(len(f), bool), []
        for x in np.flatnonzero(ok)[np.argsort(-bad[ok])]:
            if not taken[t[i[x]]] and not taken[t[j[x]]]:
                taken[t[i[x]]] = taken[t[j[x]]] = True
                flips.append(x)
        if not flips:
            break
        x = np.array(flips)
        f[t[i[x]]] = np.stack([c[x], d[x], b[x]], 1)
        f[t[j[x]]] = np.stack([d[x], c[x], a[x]], 1)
    return f


def normals(v, f):
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    return unit(np.stack([np.bincount(f.ravel(), weights=np.repeat(n[:, k], 3), minlength=len(v)) for k in range(3)], 1))


def carve(v, f, w, more=(), near=.28):
    """Cut triangles along the line where w is 0, so that points lie right on it: old ones close by move there, new ones come in between.
    `more` holds other numbers of the points, which go along. Gives back v, f, w, more; then (w[f].sum(1) < 0) tells the sides apart."""
    v, w, more = v.copy(), w.copy(), [m.copy() for m in more]
    ends, at = np.unique(np.sort(f[:, [[1, 2], [2, 0], [0, 1]]].reshape(-1, 2), 1), axis=0, return_inverse=True)

    def crossing():
        cut = np.flatnonzero(w[ends[:, 0]] * w[ends[:, 1]] < 0)
        a, b = ends[cut].T
        t = w[a] / (w[a] - w[b])
        mid = lambda x: (x[a].T * (1 - t) + x[b].T * t).T
        return cut, a, b, t, mid(v), [mid(m) for m in more]

    _, a, b, t, p, q = crossing()
    order = [i for i in np.argsort(-np.minimum(t, 1 - t)) if min(t[i], 1 - t[i]) < near]
    who = np.where(t < .5, a, b)[order]
    v[who], w[who] = p[order], 0
    for m, x in zip(more, q):
        m[who] = x[order]
    cut, a, b, t, p, q = crossing()
    new = np.full(len(ends), -1)
    new[cut] = len(v) + np.arange(len(cut))
    new = new[at.reshape(-1, 3)]
    faces = [f[(new < 0).all(1)]]
    for cuts, first, parts in ((2, np.argmin(new, 1), ((0, 5, 4), (5, 1, 2), (5, 2, 4))), (1, np.argmax(new, 1), ((0, 1, 3), (0, 3, 2)))):
        mine = np.flatnonzero((new >= 0).sum(1) == cuts)
        turned = (first[mine, None] + np.arange(3)) % 3
        six = np.concatenate([np.take_along_axis(f[mine], turned, 1), np.take_along_axis(new[mine], turned, 1)], 1)
        faces += [six[:, list(part)] for part in parts]
    return np.concatenate([v, p]), np.concatenate(faces), np.concatenate([w, 0 * t]), [np.concatenate([m, x]) for m, x in zip(more, q)]


def used(f, *more):
    """Only the points that the triangles use."""
    keep, g = np.unique(f, return_inverse=True)
    return g.reshape(-1, 3), *(m[keep] for m in more)


def loops(f):
    """The open edges of a surface as closed rings of points, each in the order in which its triangles run."""
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]).astype(np.int64)
    n = f.max() + 1
    key = lambda e: e[:, 0] * n + e[:, 1]
    nxt = {}
    for a, b in e[~np.isin(key(e), key(e[:, ::-1]))]:
        nxt.setdefault(int(a), []).append(int(b))
    out = []
    while nxt:
        a = next(iter(nxt))
        ring = [a]
        while True:
            b = nxt[ring[-1]].pop()
            if not nxt[ring[-1]]:
                del nxt[ring[-1]]
            if b == a:
                break
            ring.append(b)
            if b not in nxt:
                break
        out.append(np.array(ring))
    return sorted(out, key=lambda r: -len(r))


def zip_rings(p, a, b):
    """Triangles between two rings of points (numbers into p) that run the same way round."""
    b = np.roll(b, -np.argmin(np.linalg.norm(p[b] - p[a[0]], axis=1)))
    i = j = 0
    out = []
    while i < len(a) or j < len(b):
        a0, b0, a1, b1 = a[i % len(a)], b[j % len(b)], a[(i + 1) % len(a)], b[(j + 1) % len(b)]
        go = j >= len(b) or (i < len(a) and np.linalg.norm(p[a1] - p[b0]) <= np.linalg.norm(p[b1] - p[a0]))
        if go:
            out.append((a0, a1, b0)); i += 1
        else:
            out.append((a0, b1, b0)); j += 1
    return np.array(out)


# ------------------------------------------------------------------ smooth functions on triangles
def slopes(v, f):
    """What turns numbers at the points into their slope in each triangle: three sparse blocks, and the triangles' areas."""
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    n = np.cross(b - a, c - a)
    two = np.linalg.norm(n, axis=1).clip(1e-9)
    n = n / two[:, None]
    g = np.stack([np.cross(n, c - b), np.cross(n, a - c), np.cross(n, b - a)], 1) / two[:, None, None]
    i = np.repeat(np.arange(len(f)), 3)
    return [coo_matrix((g[:, :, k].ravel(), (i, f.ravel())), (len(f), len(v))).tocsr() for k in range(3)], two / 2, n


def stiffness(v, f, tensor=None):
    """The matrix of a soap film (or of one that pulls differently along `tensor`, one 3 x 3 for each triangle), and the points' areas."""
    G, area, _ = slopes(v, f)
    A = diags(area)
    if tensor is None:
        K = sum(g.T @ A @ g for g in G)
    else:
        K = sum(G[i].T @ diags(area * tensor[:, i, j]) @ G[j] for i in range(3) for j in range(3))
    return K.tocsc(), np.bincount(f.ravel(), np.repeat(area / 3, 3), len(v))


def film(K, fixed, values):
    """The smoothest function with given values at some points."""
    n = K.shape[0]
    free = np.ones(n, bool)
    free[fixed] = False
    x = np.zeros(n)
    x[fixed] = values
    free = np.flatnonzero(free)
    x[free] = splu(K[free][:, free].tocsc()).solve(-(K[free] @ x))
    return x


def distance_over(v, f, start):
    """mm over the surface from some points: how heat would run from there (Crane 2013)."""
    G, area, _ = slopes(v, f)
    K = sum(g.T @ diags(area) @ g for g in G)
    M = np.bincount(f.ravel(), np.repeat(area / 3, 3), len(v))
    h = np.linalg.norm(v[f[:, 0]] - v[f[:, 1]], axis=1).mean()
    u = np.zeros(len(v))
    u[start] = 1
    u = splu((diags(M) + 4 * h * h * K).tocsc()).solve(u)
    X = -unit(np.stack([g @ u for g in G], 1))
    d = splu((K + 1e-9 * diags(M)).tocsc()).solve(sum(g.T @ (area * X[:, k]) for k, g in enumerate(G)))
    return np.maximum(d - d[start].mean(), 0)


def streaks(v, f, along, wide, long, seed, mass=None):
    """Noise drawn out along a direction field: bundles `wide` mm across and `long` mm from end to end, about -2 to 2."""
    d = unit(along[f].mean(1) + 1e-9)
    T = long ** 2 * d[:, :, None] * d[:, None] + wide ** 2 * (np.eye(3) - d[:, :, None] * d[:, None])
    K, M = stiffness(v, f, T / 4)
    x = np.random.default_rng(seed).normal(size=len(v)) * np.sqrt(M)
    lu = splu((diags(M) + K).tocsc())
    x = lu.solve(x)
    x = lu.solve(M * x)
    return (x - np.average(x, weights=M)) / np.sqrt(np.average(x * x, weights=M))


def slope_at_points(v, f, x):
    """Which way a number rises along the surface, at each point."""
    G, area, _ = slopes(v, f)
    s = np.stack([g @ x for g in G], 1)
    w = np.repeat(area, 3)
    return np.stack([np.bincount(f.ravel(), np.repeat(s[:, k], 3) * w, len(v)) for k in range(3)], 1) / np.bincount(f.ravel(), w, len(v))[:, None].clip(1e-12)


def even_out(f, x, rounds, keep=None):
    """Each point takes the mean of itself and its neighbors, again and again."""
    e = edges(f)[0]
    n = len(x)
    W = coo_matrix((np.ones(2 * len(e)), (np.concatenate([e[:, 0], e[:, 1]]), np.concatenate([e[:, 1], e[:, 0]]))), (n, n)).tocsr()
    d = np.asarray(W.sum(1)).ravel()
    for _ in range(rounds):
        y = (x.T + (W @ x).T / d.clip(1)).T / 2
        x = y if keep is None else np.where(keep if x.ndim == 1 else keep[:, None], x, y)
    return x


def split_four(f, n):
    """Every triangle into four (n: how many points there are): which two points each new point lies between, and the new triangles (new points after the old ones)."""
    e, at = np.unique(np.sort(f[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), 1), axis=0, return_inverse=True)
    m = at.reshape(-1, 3) + n
    a, b, c = f.T
    return e, np.concatenate([np.stack([a, m[:, 0], m[:, 2]], 1), np.stack([m[:, 0], b, m[:, 1]], 1), np.stack([m[:, 2], m[:, 1], c], 1), m])


def thin(v, n, f, error, bend, lock=None, name='thin', target=0):
    """Fewer triangles, never further than `error` mm from the old ones. Points at the same place stay together."""
    at = f'{TMP}/{name}-{os.getpid()}'
    v.astype('<f4').tofile(f'{at}.v.bin'); n.astype('<f4').tofile(f'{at}.n.bin'); f.astype('<u4').tofile(f'{at}.f.bin')
    (np.zeros(len(v), np.uint8) if lock is None else lock.astype(np.uint8)).tofile(f'{at}.lock.bin')
    subprocess.run(['node', f'{HERE}/thin.mjs', at, str(error), str(bend), str(int(target))], check=True)
    g = np.fromfile(f'{at}.out.bin', '<u4').reshape(-1, 3).astype(int)
    for end in ('v', 'n', 'f', 'lock', 'out'):
        os.remove(f'{at}.{end}.bin')
    return g
