"""Surfaces out of fields, with crisp edges (dual contouring, after Ju and others 2002). A solid is where every one of its
fields is below zero: contour([bone, plane], ...) gives the bone cut by the plane, its edge drawn sharp, and says for each
triangle which field it lies on. Fields are arrays over one box of points, [x, y, z], in millimeters."""
import numpy as np
from numba import njit


class Box:
    """A block of points from `low` to `high` (mm), `step` apart."""
    def __init__(self, low, high, step):
        self.low, self.step = np.array(low, float), float(step)
        self.shape = tuple(np.ceil((np.array(high, float) - self.low) / step - 1e-9).astype(int) + 1)
        self.high = self.low + (np.array(self.shape) - 1) * step
        self.axes = [self.low[k] + step * np.arange(self.shape[k]) for k in range(3)]

    def plane(self, point, normal):
        """How far each point lies beyond a plane, on the side its normal points to."""
        n = np.array(normal, float) / np.linalg.norm(normal)
        x, y, z = ((self.axes[k] - point[k]) * n[k] for k in range(3))
        return (x[:, None, None] + y[:, None] + z).astype(np.float32)

    def points(self):
        return np.stack(np.meshgrid(*self.axes, indexing='ij'), -1)

    def index(self, p):
        return (np.asarray(p, float) - self.low) / self.step

    def at(self, field, p, order=1):
        from scipy.ndimage import map_coordinates
        return map_coordinates(field, self.index(p).T, order=order, mode='nearest')


@njit(cache=True)
def _cross(F, a, b):
    """Where the solid ends between a point inside and one outside it: the share of the way, and the field that ends it."""
    best, which = 2.0, 0
    for k in range(F.shape[0]):
        fb = F[k, b[0], b[1], b[2]]
        if fb >= 0:
            fa = F[k, a[0], a[1], a[2]]
            t = fa / (fa - fb)
            if t < best:
                best, which = t, k
    return best, which


@njit(cache=True)
def _slope(F, k, i, j, l):
    n = F.shape
    a, b = max(i - 1, 0), min(i + 1, n[1] - 1)
    x = (F[k, b, j, l] - F[k, a, j, l]) / (b - a)
    a, b = max(j - 1, 0), min(j + 1, n[2] - 1)
    y = (F[k, i, b, l] - F[k, i, a, l]) / (b - a)
    a, b = max(l - 1, 0), min(l + 1, n[3] - 1)
    z = (F[k, i, j, b] - F[k, i, j, a]) / (b - a)
    return x, y, z


@njit(cache=True)
def _run(F, inside, pull):
    K, nx, ny, nz = F.shape
    place = np.full((nx, ny, nz), -1, np.int32)
    count = 0
    for i in range(nx - 1):
        for j in range(ny - 1):
            for l in range(nz - 1):
                s = 0
                for di in range(2):
                    for dj in range(2):
                        for dl in range(2):
                            s += inside[i + di, j + dj, l + dl]
                if 0 < s < 8:
                    place[i, j, l] = count
                    count += 1
    V = np.empty((count, 3), np.float32)
    for i in range(nx - 1):
        for j in range(ny - 1):
            for l in range(nz - 1):
                c = place[i, j, l]
                if c < 0:
                    continue
                A = np.zeros((3, 3))
                rhs, mid, m = np.zeros(3), np.zeros(3), 0
                P, N = np.empty((12, 3)), np.empty((12, 3))
                for ax in range(3):
                    for u in range(2):
                        for w in range(2):
                            if ax == 0:
                                p, q = (i, j + u, l + w), (i + 1, j + u, l + w)
                            elif ax == 1:
                                p, q = (i + u, j, l + w), (i + u, j + 1, l + w)
                            else:
                                p, q = (i + u, j + w, l), (i + u, j + w, l + 1)
                            ip, iq = inside[p], inside[q]
                            if ip == iq:
                                continue
                            a, b = (p, q) if ip else (q, p)
                            t, k = _cross(F, a, b)
                            g, h = _slope(F, k, a[0], a[1], a[2]), _slope(F, k, b[0], b[1], b[2])
                            size = 0.
                            for d in range(3):
                                P[m, d] = a[d] + t * (b[d] - a[d])
                                N[m, d] = g[d] + t * (h[d] - g[d])
                                size += N[m, d] ** 2
                                mid[d] += P[m, d]
                            size = max(size ** .5, 1e-12)
                            for d in range(3):
                                N[m, d] /= size
                            m += 1
                mid /= m
                for e in range(m):
                    off = 0.
                    for d in range(3):
                        off += N[e, d] * (P[e, d] - mid[d])
                    for d in range(3):
                        rhs[d] += N[e, d] * off
                        for d2 in range(3):
                            A[d, d2] += N[e, d] * N[e, d2]
                for d in range(3):
                    A[d, d] += pull * m
                y = np.linalg.solve(A, rhs)
                for d in range(3):
                    lo = (i, j, l)[d]
                    V[c, d] = min(max(mid[d] + y[d], lo - .02), lo + 1.02)
    Q, L, total = np.empty((3 * count + 16, 4), np.int32), np.empty(3 * count + 16, np.int8), 0
    for ax in range(3):
        for i in range(nx - (ax == 0)):
            for j in range(ny - (ax == 1)):
                for l in range(nz - (ax == 2)):
                    p = (i, j, l)
                    q = (i + (ax == 0), j + (ax == 1), l + (ax == 2))
                    if inside[p] == inside[q]:
                        continue
                    if (ax != 0 and (i == 0 or i == nx - 1)) or (ax != 1 and (j == 0 or j == ny - 1)) or (ax != 2 and (l == 0 or l == nz - 1)):
                        continue
                    if ax == 0:
                        r = (place[i, j - 1, l - 1], place[i, j, l - 1], place[i, j, l], place[i, j - 1, l])
                    elif ax == 1:
                        r = (place[i - 1, j, l - 1], place[i - 1, j, l], place[i, j, l], place[i, j, l - 1])
                    else:
                        r = (place[i - 1, j - 1, l], place[i, j - 1, l], place[i, j, l], place[i - 1, j, l])
                    a, b = (p, q) if inside[p] else (q, p)
                    _, k = _cross(F, a, b)
                    for d in range(4):
                        Q[total, d] = r[d] if inside[p] else r[3 - d]
                    L[total] = k
                    total += 1
    return V, Q[:total], L[:total]


def triangles(v, q):
    """Two triangles for each four-sided piece, parted along the shorter way across."""
    a = np.linalg.norm(v[q[:, 0]] - v[q[:, 2]], axis=1) <= np.linalg.norm(v[q[:, 1]] - v[q[:, 3]], axis=1)
    one = np.where(a[:, None], q[:, [0, 1, 2]], q[:, [0, 1, 3]])
    two = np.where(a[:, None], q[:, [0, 2, 3]], q[:, [1, 2, 3]])
    f = np.stack([one, two], 1).reshape(-1, 3)
    return f


def contour(fields, box, pull=.01):
    """Points (mm), triangles, and for each triangle the number of the field it lies on."""
    F = np.stack([np.asarray(f, np.float32) for f in fields])
    inside = np.ascontiguousarray(F.max(0) < 0)
    v, q, label = _run(F, inside, pull)
    v = v.astype(float) * box.step + box.low
    v = snap(v, q, label, F, box)
    f = triangles(v, q)
    bad = (f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2]) | (f[:, 0] == f[:, 2])
    return v, f[~bad], np.repeat(label, 2)[~bad]


def snap(v, q, label, F, box, times=3):
    """Move each point onto all the surfaces that meet in it, so that edges run true."""
    K = len(F)
    on = np.zeros((len(v), K), bool)
    on[q.ravel(), np.repeat(label, 4)] = True
    far = np.zeros(len(v))
    for _ in range(times):
        val = np.stack([box.at(F[k], v) for k in range(K)], 1)
        g = np.zeros((len(v), K, 3))
        for d in range(3):
            h = np.zeros(3)
            h[d] = box.step / 2
            for k in range(K):
                g[:, k, d] = (box.at(F[k], v + h) - box.at(F[k], v - h)) / box.step
        g *= on[..., None]
        size = np.einsum('nkd,nkd->nk', g, g)
        A = np.einsum('nkd,nmd->nkm', g, g) + np.einsum('nk,km->nkm', np.where(on, .02 * size + 1e-9, 1), np.eye(K))
        dp = -np.einsum('nkd,nk->nd', g, np.linalg.solve(A, (val * on)[..., None])[..., 0])
        far = np.linalg.norm(dp, axis=1, keepdims=True)
        v = v + dp * np.minimum(1, .5 * box.step / far.clip(1e-12))
    return v


def pack(v, f, *more):
    """Only the points the triangles use."""
    keep, back = np.unique(f, return_inverse=True)
    return (v[keep], back.reshape(-1, 3), *(m[keep] for m in more))


def divide(v, f, g, *more):
    """Cut every triangle along the line g = 0 (g: one number per point), so that the border between two colors runs smooth instead of along the teeth
    of the triangles. Returns points, triangles, which of them have g above 0, and `more` (one entry per triangle) for the new triangles."""
    up = g > 0
    n = up[f].sum(1)
    cut = np.flatnonzero((n == 1) | (n == 2))
    t = f[cut]
    lone = np.argmax(up[t] == (n[cut] == 1)[:, None], 1)                     # the corner that stands alone on its side
    a, b, c = (t[np.arange(len(t)), (lone + k) % 3] for k in range(3))
    e, back = np.unique(np.sort(np.concatenate([np.stack([a, b], 1), np.stack([a, c], 1)]), 1), axis=0, return_inverse=True)
    w = np.clip(g[e[:, 0]] / (g[e[:, 0]] - g[e[:, 1]]), .02, .98)[:, None]
    back = back.ravel() + len(v)
    p, q = back[:len(t)], back[len(t):]
    whole = np.flatnonzero((n == 0) | (n == 3))
    from_ = np.concatenate([whole, cut, cut, cut])
    side = np.concatenate([n[whole] == 3, up[a], up[b], up[b]])
    f2 = np.concatenate([f[whole], np.stack([a, p, q], 1), np.stack([p, b, c], 1), np.stack([p, c, q], 1)])
    return np.vstack([v, v[e[:, 0]] * (1 - w) + v[e[:, 1]] * w]), f2, side, *(m[from_] for m in more)


def pieces(f, n):
    """Which connected piece each triangle belongs to."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    e = np.concatenate([f[:, :2], f[:, 1:]])
    _, part = connected_components(coo_matrix((np.ones(len(e), np.int8), (e[:, 0], e[:, 1])), (n, n)), directed=False)
    return part[f[:, 0]]


def even(v, f, times=10, still=None, a=.5, b=-.53):
    """Smooth without shrinking (Taubin 1995). Points marked `still` stay."""
    e = np.unique(np.sort(np.concatenate([f[:, :2], f[:, 1:], f[:, [2, 0]]]), 1), axis=0)
    n = np.bincount(e.ravel(), minlength=len(v)).clip(1)[:, None]
    move = np.ones((len(v), 1)) if still is None else (~still[:, None]).astype(float)
    for k in range(2 * times):
        s = np.stack([np.bincount(e[:, 0], v[e[:, 1], d], len(v)) + np.bincount(e[:, 1], v[e[:, 0], d], len(v)) for d in range(3)], 1)
        v = v + (b if k % 2 else a) * (s / n - v) * move
    return v


def volume(v, f):
    return np.einsum('ij,ij->', v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])) / 6


def normals(v, f):
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    out = np.stack([np.bincount(f.ravel(), weights=np.repeat(n[:, k], 3), minlength=len(v)) for k in range(3)], 1)
    return out / np.linalg.norm(out, axis=1, keepdims=True).clip(1e-12)


def distance(v, f, box, reach):
    """How far each point of the box lies outside a closed shape (below zero inside), true up to `reach`."""
    from scipy.ndimage import label
    from scipy.spatial import cKDTree
    n = normals(v, f)
    p, m = [v], [n]
    for w in ((1, 1, 1), (2, 2, 0), (0, 2, 2), (2, 0, 2)):
        w = np.array(w) / sum(w)
        p.append(np.einsum('k,nkd->nd', w, v[f]))
        m.append(np.einsum('k,nkd->nd', w, n[f]))
    p, m = np.concatenate(p), np.concatenate(m)
    m /= np.linalg.norm(m, axis=1, keepdims=True).clip(1e-12)
    out = np.full(box.shape, reach, np.float32)
    lo = np.maximum(np.floor(box.index(p.min(0) - reach)).astype(int), 0)
    hi = np.minimum(np.ceil(box.index(p.max(0) + reach)).astype(int) + 1, box.shape)
    if (hi <= lo).any():
        return out
    q = np.stack(np.meshgrid(*[box.axes[k][lo[k]:hi[k]] for k in range(3)], indexing='ij'), -1).reshape(-1, 3)
    d, i = cKDTree(p).query(q, distance_upper_bound=reach, workers=3)
    near = np.isfinite(d)
    r = q[near] - p[i[near]]
    over = np.einsum('ij,ij->i', r, m[i[near]])
    share = np.clip(d[near] / box.step - 1, 0, 1)
    val = np.full(len(q), reach, np.float32)
    val[near] = np.sign(over) * (d[near] * share + abs(over) * (1 - share))
    val = val.reshape(tuple(hi - lo))
    far = ~near.reshape(val.shape)
    part, count = label(far)
    rim = np.unique(np.concatenate([part[0].ravel(), part[-1].ravel(), part[:, 0].ravel(), part[:, -1].ravel(), part[:, :, 0].ravel(), part[:, :, -1].ravel()]))
    val[far & ~np.isin(part, rim)] = -reach
    out[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = val
    return out


def line_distance(points, box, reach, radius=0.):
    """How far each point of the box lies from a line through points; `radius` (one, or one for each point) is taken off."""
    from scipy.spatial import cKDTree
    q = np.asarray(points, float)
    r = np.broadcast_to(np.asarray(radius, float), len(q))
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
    t = np.linspace(0, s[-1], max(2, int(s[-1] / box.step * 2)))
    p = np.stack([np.interp(t, s, q[:, k]) for k in range(3)], 1)
    wide = np.interp(t, s, r)
    d, i = cKDTree(p).query(box.points().reshape(-1, 3), distance_upper_bound=reach, workers=3)
    return np.where(np.isfinite(d), d - wide[np.minimum(i, len(p) - 1)], reach).reshape(box.shape).astype(np.float32)
