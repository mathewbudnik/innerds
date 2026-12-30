"""What the steps of the liver share: signed distances on grids and the surfaces cut from them. Lengths in mm; below 0 is inside."""
import json, os, subprocess
import numpy as np
from numba import njit, prange
from scipy import ndimage as nd
from scipy.special import erfinv

HERE = os.path.dirname(os.path.abspath(__file__))
TMP = f'{HERE}/tmp'
ease = lambda x, a, b: (lambda t: t * t * (3 - 2 * t))(np.clip((np.asarray(x, np.float32) - a) / (b - a), 0, 1))
unit = lambda a: a / np.linalg.norm(a, axis=-1, keepdims=True).clip(1e-9)
mix = lambda a, b, t: a + (b - a) * t


class Box:
    """A block of the body: first corner lo (mm), step h, n points along each axis."""

    def __init__(self, lo, hi, h):
        self.h, self.lo = h, np.asarray(lo, float)
        self.n = tuple(int(x) for x in np.ceil((np.asarray(hi) - self.lo) / h) + 1)

    def axis(self, k):
        return (self.lo[k] + self.h * np.arange(self.n[k])).astype(np.float32).reshape([-1 if i == k else 1 for i in range(3)])

    def spot(self, p):
        return (np.asarray(p) - self.lo) / self.h

    def at(self, a, p, order=1):
        """A block's value at points in mm."""
        return nd.map_coordinates(a, self.spot(p).T, order=order, mode='nearest')

    def like(self, a, other):
        """A block that belongs to another (coarser) box, laid over this one."""
        grid = [((self.lo[k] + self.h * np.arange(self.n[k])) - other.lo[k]) / other.h for k in range(3)]
        for k in range(3):
            i = np.clip(np.floor(grid[k]).astype(int), 0, other.n[k] - 2)
            t = np.clip(grid[k] - i, 0, 1).astype(np.float32).reshape([-1 if j == k else 1 for j in range(3)])
            a = np.take(a, i, k) * (1 - t) + np.take(a, i + 1, k) * t
        return a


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
    return _fill(box.spot(v) + 1.37e-4, f.astype(np.int64), box.n).astype(bool)


def far(inside, h):
    return (nd.distance_transform_edt(~inside, sampling=h) - nd.distance_transform_edt(inside, sampling=h)).astype(np.float32) + np.where(inside, h / 2, -h / 2).astype(np.float32)


def soft(inside, s, h):
    """The border of a yes or no block, softened over s mm, as a distance (true within about 2 s)."""
    g = nd.gaussian_filter(inside.astype(np.float32), s / h, truncate=3.5)
    return (s * 2 ** .5 * erfinv((1 - 2 * g).clip(-.9995, .9995))).astype(np.float32)


blur = lambda a, mm, h: nd.gaussian_filter(a, mm / h, truncate=3)


@njit(parallel=True, fastmath=True)
def _capsules(out, who, a, b, ra, rb, flat, back, k, lo, h):
    nx, ny, nz = out.shape
    near = out.copy()
    for i in prange(nx):
        x = lo[0] + i * h
        for s in range(len(a)):
            r = max(ra[s], rb[s]) + 4 * h + 2 * k
            if x < min(a[s, 0], b[s, 0]) - r or x > max(a[s, 0], b[s, 0]) + r:
                continue
            d0, d1, d2 = b[s, 0] - a[s, 0], b[s, 1] - a[s, 1], b[s, 2] - a[s, 2]
            L = d0 * d0 + d1 * d1 + d2 * d2 + 1e-12
            j0, j1 = max(int((min(a[s, 1], b[s, 1]) - r - lo[1]) / h), 0), min(int((max(a[s, 1], b[s, 1]) + r - lo[1]) / h) + 1, ny - 1)
            l0, l1 = max(int((min(a[s, 2], b[s, 2]) - r - lo[2]) / h), 0), min(int((max(a[s, 2], b[s, 2]) + r - lo[2]) / h) + 1, nz - 1)
            for j in range(j0, j1 + 1):
                y = lo[1] + j * h
                for l in range(l0, l1 + 1):
                    z = lo[2] + l * h
                    u, v, w = x - a[s, 0], y - a[s, 1], z - a[s, 2]
                    t = min(max((u * d0 + v * d1 + w * d2) / L, 0.), 1.)
                    u, v, w = u - t * d0, v - t * d1, w - t * d2
                    R = ra[s] + t * (rb[s] - ra[s])
                    m = (u * u + v * v + w * w) ** .5
                    q = m - R
                    if flat[s] > 0:                                          # towards the back the round gives way to a flat side with rounded corners
                        e = u * back[s, 0] + v * back[s, 1] + w * back[s, 2]
                        if e > 0:
                            c = R * (1 - .3 * flat[s])
                            g, o = max(m * m - e * e, 0.) ** .5 - (R - c), e - (R * (1 - .02 * flat[s]) - c)
                            q = (max(g, 0.) ** 2 + max(o, 0.) ** 2) ** .5 + min(max(g, o), 0.) - c
                    if q < near[i, j, l]:
                        near[i, j, l], who[i, j, l] = q, s
                    o_ = out[i, j, l]
                    if k > 0 and abs(o_ - q) < k:
                        g = (k - abs(o_ - q)) / k
                        out[i, j, l] = min(o_, q) - g * g * k / 4
                    elif q < o_:
                        out[i, j, l] = q


def capsules(box, a, b, ra, rb, k=0., start=60., flat=None, back=(0, 1, 0)):
    """The union of round tubes; k: how far the corners between them are filled (0: not). flat: how far the side toward `back` is
    flattened (0 to 1). Also gives, for each spot, the tube that lies nearest."""
    out, who = np.full(box.n, start, np.float32), np.full(box.n, -1, np.int32)
    n = len(a)
    way = unit(np.asarray(b, float) - a)
    back = np.broadcast_to(np.asarray(back, float), (n, 3))
    back = unit(back - np.einsum('ij,ij->i', back, way)[:, None] * way)
    flat = np.zeros(n) if flat is None else np.broadcast_to(np.asarray(flat, float), n)
    _capsules(out, who, *(np.ascontiguousarray(x, np.float64) for x in (a, b, ra, rb, flat, back)), float(k), box.lo, float(box.h))
    return out, who


@njit(parallel=True, fastmath=True)
def _bundle(q, a, b, ra, rb, chain, k, start):
    out = np.empty(len(q))
    for i in prange(len(q)):
        ids, val, n = np.zeros(12, np.int64), np.zeros(12), 0
        best = start
        for s in range(len(a)):
            d0, d1, d2 = b[s, 0] - a[s, 0], b[s, 1] - a[s, 1], b[s, 2] - a[s, 2]
            u, v, w = q[i, 0] - a[s, 0], q[i, 1] - a[s, 1], q[i, 2] - a[s, 2]
            t = min(max((u * d0 + v * d1 + w * d2) / (d0 * d0 + d1 * d1 + d2 * d2 + 1e-12), 0.), 1.)
            u, v, w = u - t * d0, v - t * d1, w - t * d2
            d = (u * u + v * v + w * w) ** .5 - ra[s] - t * (rb[s] - ra[s])
            if d > best + k:
                continue
            best = min(best, d)
            for j in range(n):
                if ids[j] == chain[s]:
                    val[j] = min(val[j], d)
                    break
            else:
                if n < 12:
                    ids[n], val[n] = chain[s], d
                    n += 1
        o = start
        for d in np.sort(val[:n]):
            if k > 0 and abs(o - d) < k:
                g = (k - abs(o - d)) / k
                o = min(o, d) - g * g * k / 4
            else:
                o = min(o, d)
        out[i] = o
    return out


def bundle(q, a, b, ra, rb, chain, k=0., start=60.):
    """How far points lie outside the tubes a to b. Stretches of one chain only meet; where chains meet, the corner between them is filled over k mm."""
    if not len(a):
        return np.full(len(q), start)
    return _bundle(*(np.ascontiguousarray(x, np.float64) for x in (q, a, b, ra, rb)), np.ascontiguousarray(chain, np.int64), float(k), float(start))


def bundled(box, a, b, ra, rb, chain, k):
    """The same for a whole block, exact near the tubes."""
    out = capsules(box, a, b, ra, rb)[0]
    at = np.argwhere(out < k + 3 * box.h)
    out[tuple(at.T)] = bundle(box.lo + at * box.h, a, b, ra, rb, chain, k)
    return out


# ------------------------------------------------------------------ surfaces with sharp edges
@njit
def _cells(G):
    nx, ny, nz = G.shape
    at, n = np.full((nx, ny, nz), -1, np.int32), 0
    for i in range(nx - 1):
        for j in range(ny - 1):
            for l in range(nz - 1):
                a = G[i, j, l] < 0
                if a != (G[i + 1, j, l] < 0) or a != (G[i, j + 1, l] < 0) or a != (G[i, j, l + 1] < 0) or a != (G[i + 1, j + 1, l] < 0) or a != (G[i + 1, j, l + 1] < 0) or a != (G[i, j + 1, l + 1] < 0) or a != (G[i + 1, j + 1, l + 1] < 0):
                    at[i, j, l] = n
                    n += 1
    return at, n


@njit(fastmath=True)
def _slope(A, i, j, l):
    nx, ny, nz = A.shape
    a, b = max(i - 1, 0), min(i + 1, nx - 1)
    x = (A[b, j, l] - A[a, j, l]) / (b - a)
    a, b = max(j - 1, 0), min(j + 1, ny - 1)
    y = (A[i, b, l] - A[i, a, l]) / (b - a)
    a, b = max(l - 1, 0), min(l + 1, nz - 1)
    return x, y, (A[i, j, b] - A[i, j, a]) / (b - a)


@njit(fastmath=True)
def _cross(F, C, G, p, q):
    """Where the border crosses the way from p to q, which surface it is there, and on which side of the dividing ones."""
    if G[p] >= 0:
        p, q = q, p
    best, k = 2., 0
    for m in range(F.shape[0]):
        a, b = F[m][p], F[m][q]
        if b >= 0 and a < 0:
            t = a / (a - b)
            if t < best:
                best, k = t, m
    if best > 1:
        best = .5
    code = k
    for m in range(C.shape[0]):
        if C[m][p] * (1 - best) + C[m][q] * best < 0:
            code += F.shape[0] << m
    return p, q, best, k, code


@njit(fastmath=True)
def _mesh(F, C, G, at, n):
    nx, ny, nz = G.shape
    K = F.shape[0]
    v = np.zeros((n, 3), np.float32)
    for i in range(nx - 1):
        for j in range(ny - 1):
            for l in range(nz - 1):
                c = at[i, j, l]
                if c < 0:
                    continue
                A, B, mid, cnt = np.zeros((3, 3)), np.zeros(3), np.zeros(3), 0
                P, N, codes = np.zeros((12, 3)), np.zeros((12, 3)), np.zeros(12, np.int64)
                for axis in range(3):
                    for u in range(2):
                        for w in range(2):
                            if axis == 0:
                                p, q = (i, j + u, l + w), (i + 1, j + u, l + w)
                            elif axis == 1:
                                p, q = (i + u, j, l + w), (i + u, j + 1, l + w)
                            else:
                                p, q = (i + u, j + w, l), (i + u, j + w, l + 1)
                            if (G[p] < 0) == (G[q] < 0):
                                continue
                            p, q, t, k, code = _cross(F, C, G, p, q)
                            a, b = _slope(F[k], p[0], p[1], p[2]), _slope(F[k], q[0], q[1], q[2])
                            g0, g1, g2 = a[0] * (1 - t) + b[0] * t, a[1] * (1 - t) + b[1] * t, a[2] * (1 - t) + b[2] * t
                            L = (g0 * g0 + g1 * g1 + g2 * g2) ** .5 + 1e-9
                            P[cnt, 0], P[cnt, 1], P[cnt, 2] = p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1]), p[2] + t * (q[2] - p[2])
                            N[cnt, 0], N[cnt, 1], N[cnt, 2] = g0 / L, g1 / L, g2 / L
                            codes[cnt] = code
                            cnt += 1
                for e in range(cnt):
                    for x in range(3):
                        mid[x] += P[e, x] / cnt
                for e in range(cnt):
                    d = 0.
                    for x in range(3):
                        d += N[e, x] * (P[e, x] - mid[x])
                    for x in range(3):
                        B[x] += N[e, x] * d
                        for y in range(3):
                            A[x, y] += N[e, x] * N[e, y]
                for m in range(C.shape[0]):                                   # a dividing line runs through: the point belongs on it
                    bit, has, no = K << m, False, False
                    for e in range(cnt):
                        if (codes[e] // bit) % 2:
                            has = True
                        else:
                            no = True
                    if has and no:
                        value, g = 0., np.zeros(3)
                        for a_ in range(2):
                            for b_ in range(2):
                                for c_ in range(2):
                                    w = abs(1 - a_ - (mid[0] - i)) * abs(1 - b_ - (mid[1] - j)) * abs(1 - c_ - (mid[2] - l))
                                    x = C[m, i + a_, j + b_, l + c_]
                                    value += w * x
                                    g[0] += x * (2 * a_ - 1) / 4; g[1] += x * (2 * b_ - 1) / 4; g[2] += x * (2 * c_ - 1) / 4
                        L = (g[0] ** 2 + g[1] ** 2 + g[2] ** 2) ** .5 + 1e-9
                        for x in range(3):
                            B[x] -= 4 * g[x] / L * value / L
                            for y in range(3):
                                A[x, y] += 4 * g[x] * g[y] / L / L
                for x in range(3):
                    A[x, x] += .04 * cnt / 4
                s = np.linalg.solve(A, B)
                cell = (i, j, l)
                for x in range(3):
                    v[c, x] = min(max(mid[x] + s[x], cell[x] - .05), cell[x] + 1.05)
    m = 0
    for i in range(1, nx - 1):
        for j in range(1, ny - 1):
            for l in range(1, nz - 1):
                a = G[i, j, l] < 0
                m += (a != (G[i + 1, j, l] < 0)) + (a != (G[i, j + 1, l] < 0)) + (a != (G[i, j, l + 1] < 0))
    T, S = np.zeros((2 * m, 3), np.int32), np.zeros(2 * m, np.int32)
    m = 0
    for i in range(1, nx - 1):
        for j in range(1, ny - 1):
            for l in range(1, nz - 1):
                a = G[i, j, l] < 0
                for axis in range(3):
                    if axis == 0:
                        o, q = (i + 1, j, l), (at[i, j - 1, l - 1], at[i, j, l - 1], at[i, j, l], at[i, j - 1, l])
                    elif axis == 1:
                        o, q = (i, j + 1, l), (at[i - 1, j, l - 1], at[i - 1, j, l], at[i, j, l], at[i, j, l - 1])
                    else:
                        o, q = (i, j, l + 1), (at[i - 1, j - 1, l], at[i, j - 1, l], at[i, j, l], at[i - 1, j, l])
                    if a == (G[o] < 0):
                        continue
                    code = _cross(F, C, G, (i, j, l), o)[4]
                    p0, p1, p2, p3 = q
                    if not a:
                        p0, p1, p2, p3 = p3, p2, p1, p0
                    d0 = (v[p0, 0] - v[p2, 0]) ** 2 + (v[p0, 1] - v[p2, 1]) ** 2 + (v[p0, 2] - v[p2, 2]) ** 2
                    d1 = (v[p1, 0] - v[p3, 0]) ** 2 + (v[p1, 1] - v[p3, 1]) ** 2 + (v[p1, 2] - v[p3, 2]) ** 2
                    if d0 <= d1:
                        T[m] = (p0, p1, p2); T[m + 1] = (p0, p2, p3)
                    else:
                        T[m] = (p0, p1, p3); T[m + 1] = (p1, p2, p3)
                    S[m] = S[m + 1] = code
                    m += 2
    return v, T, S


def surface(box, fields, divide=()):
    """The surface of what lies inside all fields at once. Its edges stay sharp, and lines where a dividing field is 0 run
    along its triangles. Gives points (mm), normals, triangles, and for each point the field it lies on + len(fields) * (1, 2,
    4 ... for each dividing field below 0). Along an edge every side has points of its own, at the same place."""
    F, C = np.stack(fields).astype(np.float32), (np.stack(divide) if len(divide) else np.zeros((0, *box.n))).astype(np.float32)
    G = F.max(0)
    for k in range(3):                                                       # nothing may run out of the block
        edge = [slice(None)] * 3
        for e in (0, -1):
            edge[k] = e
            assert (G[tuple(edge)] >= 0).all(), 'the shape touches the side of its block'
    at, n = _cells(G)
    v, T, S = _mesh(F, C, G, at, n)
    key, tri = np.unique(T.astype(np.int64) * (len(F) << len(C)) + S[:, None], return_inverse=True)
    old, code = np.divmod(key, len(F) << len(C))
    p, T = v[old], tri.reshape(-1, 3)
    nrm = np.zeros_like(p)
    for k in range(len(F)):
        m = code % len(F) == k
        if m.any():
            nrm[m] = np.stack([nd.map_coordinates(F[k], (p[m] + d).T, order=1, mode='nearest') - nd.map_coordinates(F[k], (p[m] - d).T, order=1, mode='nearest') for d in np.eye(3) * .75], 1)
    return p * box.h + box.lo, unit(nrm), T, code.astype(np.int32)


def thin(v, n, f, error, bend, lock=None, name='thin'):
    """Fewer triangles, never further than `error` mm from the old ones. Points at the same place stay together."""
    at = f'{TMP}/{name}-{os.getpid()}'
    v.astype('<f4').tofile(f'{at}.v.bin'); n.astype('<f4').tofile(f'{at}.n.bin'); f.astype('<u4').tofile(f'{at}.f.bin')
    (np.zeros(len(v), np.uint8) if lock is None else lock.astype(np.uint8)).tofile(f'{at}.lock.bin')
    subprocess.run(['node', f'{HERE}/thin.mjs', at, str(error), str(bend)], check=True)
    g = np.fromfile(f'{at}.out.bin', '<u4').reshape(-1, 3).astype(int)
    for end in ('v', 'n', 'f', 'lock', 'out'):
        os.remove(f'{at}.{end}.bin')
    return g


def used(f, *more):
    """Only the points that the triangles use."""
    keep, g = np.unique(f, return_inverse=True)
    return g.reshape(-1, 3), *(m[keep] for m in more)


def rim(f, n):
    """Which of n points lie on the outline of a net."""
    e, many = np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0, return_counts=True)
    return np.isin(np.arange(n), e[many == 1])


def tidy(v, n, f, low=.15):
    """Takes the triangles out of a net that are flatter than `low` mm or lie on their face: a point is taken onto its neighbor, or the longest side
    is turned round. (The build shades a point as its triangles lie, so one that lies askew leaves a dark spot.) The outline stays."""
    _, back, many = np.unique(np.sort(f, 1), axis=0, return_inverse=True, return_counts=True)
    f = f[many[back.ravel()] == 1]                                           # two on the same three points are a fold
    fixed = rim(f, len(v))
    f = [tuple(t) for t in f.tolist()]
    round_ = {}
    for t, tri in enumerate(f):
        for i in tri:
            round_.setdefault(i, set()).add(t)

    def worth(tri):
        """The height of a triangle; below 0 if it does not face the way its points do."""
        p = v[list(tri)]
        c = np.cross(p[1] - p[0], p[2] - p[0])
        size = np.linalg.norm(c)
        long = max(np.linalg.norm(p[0] - p[1]), np.linalg.norm(p[1] - p[2]), np.linalg.norm(p[2] - p[0]))
        if size < 1e-9:
            return -1.
        return size / long if (n[list(tri)] @ c).min() > .4 * size else -1.

    def put(t, tri):
        for i in f[t] or ():
            round_[i].discard(t)
        f[t] = tri
        for i in tri or ():
            round_[i].add(t)

    def mended(t):
        now = worth(f[t])
        for i, j in sorted(((i, j) for i in f[t] for j in f[t] if i != j and not fixed[i]), key=lambda e: np.linalg.norm(v[e[0]] - v[e[1]])):
            both = round_[i] & round_[j]
            if len({x for q in round_[i] for x in f[q]} & {x for q in round_[j] for x in f[q]} - {i, j}) != len(both):
                continue
            new = {q: tuple(j if x == i else x for x in f[q]) for q in round_[i] - both}
            if all(worth(x) >= min(low, max(worth(f[q]), .01)) for q, x in new.items()):
                for q in both:
                    put(q, None)
                for q, x in new.items():
                    put(q, x)
                return True
        p, q, r = max((f[t][k:] + f[t][:k] for k in range(3)), key=lambda e: np.linalg.norm(v[e[0]] - v[e[1]]))
        other = [x for x in round_[p] & round_[q] if x != t]
        if len(other) != 1:
            return False
        s = next(x for x in f[other[0]] if x not in (p, q))
        if round_[r] & round_[s] or min(worth((p, s, r)), worth((s, q, r))) <= max(min(now, worth(f[other[0]])), 0) + .01:
            return False
        put(t, (p, s, r)); put(other[0], (s, q, r))
        return True
    for _ in range(6):
        bad = [t for t, tri in enumerate(f) if tri and worth(tri) < low]
        if not sum(f[t] is not None and worth(f[t]) < low and mended(t) for t in bad):
            break
    return np.array([t for t in f if t]).reshape(-1, 3)
