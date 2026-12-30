"""Geometry tools for the nerves. Everything here is in millimetres, in the body's own frame
(+X = the body's left, -Y = front, +Z = up): distances to the body's shapes, centre lines of its vessels, smooth routes
that are pushed clear of bone and vessel, and swept tubes with closed, tapered ends."""
import json, os, pickle, re, sys
import numba as nb
import numpy as np
from scipy.linalg import cho_solve_banded, cholesky_banded
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.dont_write_bytecode = True
sys.path.insert(0, ROOT + '/tools')
import bp3d  # noqa: E402

GROUPS = json.load(open(ROOT + '/research/body/bp3d-notes/groups.json'))
KIND = {n: k for k, v in GROUPS.items() for n in v}
MID = -0.65                       # the plane the skull, spine and ribs are symmetric about (measured, see measure.json)
A = lambda *p: np.array(p, float)


# ---------------------------------------------------------------- the body's shapes
def shapes(pattern=None, kinds=None, exclude=None, box=None):
    out = []
    for e in bp3d.CATALOG:
        if not e['name'] or (kinds and KIND.get(e['name'], 'other') not in kinds): continue
        if pattern and not re.search(pattern, e['name'], re.I): continue
        if exclude and re.search(exclude, e['name'], re.I): continue
        if box is not None and ((np.array(e['bounds'][1]) < box[0]).any() or (np.array(e['bounds'][0]) > box[1]).any()): continue
        out.append(e)
    return out


def weld(v, f):
    """points (mm) that coincide joined, and no triangle without a face"""
    k = np.round(v / 0.02).astype(np.int64)
    _, first, inv = np.unique(k, axis=0, return_index=True, return_inverse=True)
    f = inv.ravel()[f]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]
    return v[first], f


def mesh(ids):
    """points (mm) and triangles of shapes of the source, coincident points welded"""
    v, f = bp3d.arrays(ids)
    return weld(v * 1000, f)


def scatter(v, f, ar, step, seed=0):
    """points spread over triangles, at least one on each, and the triangle each belongs to"""
    k = np.maximum(1, np.ceil(ar / step ** 2).astype(int)); i = np.repeat(np.arange(len(f)), k); one = np.repeat(k == 1, k)
    r = np.random.default_rng(seed); u, w = r.random(len(i)), r.random(len(i)); s = u + w > 1; u[s] = 1 - u[s]; w[s] = 1 - w[s]; u[one] = w[one] = 1 / 3
    a, b, c = v[f[i, 0]], v[f[i, 1]], v[f[i, 2]]
    return a + (b - a) * u[:, None] + (c - a) * w[:, None], i


def cached(name, make):
    p = f'{HERE}/tmp/cache/{name}.pkl'
    if not os.path.exists(p):
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, 'wb') as h: pickle.dump(make(), h)
    with open(p, 'rb') as h: return pickle.load(h)


def pseudo_normals(v, f):
    """for every triangle the normals of its face, its three corners and its three edges, which give the true sign of a distance"""
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); n /= np.linalg.norm(n, axis=1)[:, None]; C = np.zeros_like(v); m = len(f)
    for k in range(3):
        a, b = v[f[:, (k + 1) % 3]] - v[f[:, k]], v[f[:, (k + 2) % 3]] - v[f[:, k]]; c = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)
        np.add.at(C, f[:, k], n * np.arccos(np.clip(c, -1, 1))[:, None])
    e = np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1); _, inv = np.unique(e, axis=0, return_inverse=True); inv = inv.ravel(); E = np.zeros((inv.max() + 1, 3)); np.add.at(E, inv, np.tile(n, (3, 1)))
    return np.stack([n, C[f[:, 0]], C[f[:, 1]], C[f[:, 2]], E[inv[:m]], E[inv[m:2 * m]], E[inv[2 * m:]]], 1).astype(np.float32)


@nb.njit(cache=True)
def _closest(p, a, b, c, n):
    """for each point and its candidate triangles: signed distance, direction away from the shape, and which candidate"""
    m, k = a.shape[0], a.shape[1]; sd = np.empty(m); g = np.zeros((m, 3)); w = np.zeros(m, np.int64); q = np.zeros(3); x = np.zeros(3); nn = np.zeros(3)
    for r in range(m):
        best = 1e18
        for t in range(k):
            ab, ac, ap = b[r, t] - a[r, t], c[r, t] - a[r, t], p[r] - a[r, t]; z = 0
            d1, d3 = (ab * ap).sum(), (ac * ap).sum()
            if d1 <= 0 and d3 <= 0: q[:] = a[r, t]; z = 1
            else:
                bp = p[r] - b[r, t]; d4, d5 = (ab * bp).sum(), (ac * bp).sum(); cp = p[r] - c[r, t]; d6, d7 = (ab * cp).sum(), (ac * cp).sum()
                va, vb, vc = d4 * d7 - d6 * d5, d6 * d3 - d1 * d7, d1 * d5 - d4 * d3
                if d4 >= 0 and d5 <= d4: q[:] = b[r, t]; z = 2
                elif d7 >= 0 and d6 <= d7: q[:] = c[r, t]; z = 3
                elif vc <= 0 and d1 >= 0 and d4 <= 0: q[:] = a[r, t] + ab * (d1 / (d1 - d4)); z = 4
                elif vb <= 0 and d3 >= 0 and d7 <= 0: q[:] = a[r, t] + ac * (d3 / (d3 - d7)); z = 6
                elif va <= 0 and (d5 - d4) >= 0 and (d6 - d7) >= 0: q[:] = b[r, t] + (c[r, t] - b[r, t]) * ((d5 - d4) / ((d5 - d4) + (d6 - d7))); z = 5
                else:
                    e = 1 / (va + vb + vc) if va + vb + vc != 0 else 0.; q[:] = a[r, t] + ab * (vb * e) + ac * (vc * e)
            d2 = ((p[r] - q) ** 2).sum()
            if d2 < best:
                best = d2; w[r] = t; x[:] = q
                for u in range(3): nn[u] = n[r, t, z, u]
        dist = np.sqrt(best); v = p[r] - x; sg = 1. if (v * nn).sum() >= 0 else -1.; sd[r] = sg * dist
        if dist > .02: g[r] = v / dist * sg
        else: g[r] = nn / (np.sqrt((nn ** 2).sum()) + 1e-12)
    return sd, g, w


class Field:
    """Exact signed distance (positive outside) to a set of closed shapes, and the direction that leads away from them."""
    def __init__(s, es, step=1.2, name=None):
        s.ids = [e['id'] for e in es]; s.names = [e['name'] for e in es]
        def make():
            P, T, N, I, at = [], [], [], [], 0; C = []
            for k, e in enumerate(es):
                v, f = mesh(e)
                if volume(v, f) < 0: f = f[:, ::-1]
                ar = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1) / 2; f, ar = f[ar > 1e-7], ar[ar > 1e-7]
                p, i = scatter(v, f, ar, step); P.append(p); T.append(i + at); C.append(v[f]); N.append(pseudo_normals(v, f)); I.append(np.full(len(f), k, np.int32)); at += len(f)
            return np.concatenate(P), np.concatenate(T), np.concatenate(C), np.concatenate(N), np.concatenate(I)
        s.load(cached(name, make) if name else make())

    def load(s, data): s.p, s.t, s.c, s.n, s.i = data; s.tree = cKDTree(s.p)

    def single(s, k):
        """the same for one of the shapes alone (nerves that lie in one muscle must still see the next one)"""
        lo, hi = np.searchsorted(s.i, [k, k + 1]); a, b = np.searchsorted(s.t, [lo, hi]); f = Field.__new__(Field); f.names = [s.names[k]]
        f.load((s.p[a:b], s.t[a:b] - lo, s.c[lo:hi], s.n[lo:hi], s.i[lo:hi] * 0)); f.box = f.p.min(0), f.p.max(0); return f

    def __call__(s, p, reach=np.inf):
        p = np.atleast_2d(np.asarray(p, float)); d, i = s.tree.query(p, k=12, distance_upper_bound=reach, workers=-1 if len(p) > 3000 else 1)
        ok = np.isfinite(d[:, 0]); sd = np.full(len(p), float(reach) if np.isfinite(reach) else 1e3); g = np.zeros((len(p), 3)); who = np.full(len(p), -1)
        if ok.any():
            t = s.t[np.where(np.isfinite(d[ok]), i[ok], i[ok][:, :1])]; c = s.c[t]
            sd[ok], g[ok], w = _closest(p[ok], c[:, :, 0], c[:, :, 1], c[:, :, 2], s.n[t]); who[ok] = s.i[t[np.arange(len(t)), w]]
        s.who = who
        return sd, g


def union(fields, q, reach=4.0):
    """distance to the nearest of several shapes, the direction away from it, and which one it is, where shapes may lie inside one another"""
    sd, g, who = np.full(len(q), float(reach)), np.zeros((len(q), 3)), np.full(len(q), -1)
    for k, F in enumerate(fields):
        i = np.nonzero(((q > F.box[0] - reach) & (q < F.box[1] + reach)).all(1))[0] if (F.box[0] < q.max(0) + reach).all() and (F.box[1] > q.min(0) - reach).all() else []
        if len(i): x, h = F(q[i], reach=max(reach, 12)); m = x < sd[i]; sd[i[m]], g[i[m]], who[i[m]] = x[m], h[m], k
    return sd, g, who


# ---------------------------------------------------------------- rays and inside tests on the true triangles
@nb.njit(cache=True, parallel=True)
def _hits(o, d, a, e1, e2):
    """for every ray: number of crossings ahead and distance to the first"""
    m = len(o); cnt = np.zeros(m, np.int64); near = np.full(m, 1e9)
    for r in nb.prange(m):
        for t in range(len(a)):
            px = d[r, 1] * e2[t, 2] - d[r, 2] * e2[t, 1]; py = d[r, 2] * e2[t, 0] - d[r, 0] * e2[t, 2]; pz = d[r, 0] * e2[t, 1] - d[r, 1] * e2[t, 0]
            det = e1[t, 0] * px + e1[t, 1] * py + e1[t, 2] * pz
            if abs(det) < 1e-12: continue
            tx = o[r, 0] - a[t, 0]; ty = o[r, 1] - a[t, 1]; tz = o[r, 2] - a[t, 2]
            u = (tx * px + ty * py + tz * pz) / det
            if u < 0 or u > 1: continue
            qx = ty * e1[t, 2] - tz * e1[t, 1]; qy = tz * e1[t, 0] - tx * e1[t, 2]; qz = tx * e1[t, 1] - ty * e1[t, 0]
            w = (d[r, 0] * qx + d[r, 1] * qy + d[r, 2] * qz) / det
            if w < 0 or u + w > 1: continue
            s = (e2[t, 0] * qx + e2[t, 1] * qy + e2[t, 2] * qz) / det
            if s > 0:
                cnt[r] += 1
                if s < near[r]: near[r] = s
    return cnt, near


def rays(v, f, o, d):
    o = np.atleast_2d(np.asarray(o, float)); d = np.broadcast_to(np.asarray(d, float), o.shape).copy()
    a = v[f[:, 0]]
    return _hits(o, d, a, v[f[:, 1]] - a, v[f[:, 2]] - a)


def inside(v, f, p):
    """majority of three ray-parity tests"""
    D = A([.6122, .3411, .7134], [-.2513, .8817, -.3994], [.1183, -.5122, .8507])
    return sum((rays(v, f, p, d)[0] % 2).astype(int) for d in D) >= 2


# ---------------------------------------------------------------- lines
def arc(p): return np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]


def resample(p, step=1.5, n=None):
    s = arc(p); n = n or max(3, int(np.ceil(s[-1] / step)) + 1); t = np.linspace(0, s[-1], n)
    return np.stack([np.interp(t, s, p[:, k]) for k in range(3)], 1)


def soften(p, w=5, it=1, ends=True):
    """moving average that keeps the ends"""
    p = p.copy()
    for _ in range(it):
        q = p.copy(); q[1:-1] = (p[:-2] + p[1:-1] * 2 + p[2:]) / 4
        p = q
        for _ in range(w): q = p.copy(); q[1:-1] = (p[:-2] + p[1:-1] * 2 + p[2:]) / 4; p = q
    return p


def spline(pts, step=1.5):
    """smooth curve through all points (centripetal Catmull-Rom)"""
    p = np.asarray(pts, float); keep = np.r_[True, np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-6]; p = p[keep]
    if len(p) == 2: return resample(p, step)
    q = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]]); out = []
    for i in range(1, len(q) - 2):
        P = q[i - 1:i + 3]; t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1) ** .5)]
        n = max(2, int(np.ceil(np.linalg.norm(P[2] - P[1]) / step * 2))); u = np.linspace(t[1], t[2], n, endpoint=False)[:, None]
        L = lambda a, b, ta, tb: (tb - u) / (tb - ta) * a + (u - ta) / (tb - ta) * b
        a1, a2, a3 = L(P[0], P[1], t[0], t[1]), L(P[1], P[2], t[1], t[2]), L(P[2], P[3], t[2], t[3])
        b1, b2 = L(a1, a2, t[0], t[2]), L(a2, a3, t[1], t[3]); out.append(L(b1, b2, t[1], t[2]))
    return resample(np.vstack(out + [q[-2:-1]]), step)


def tangent(p):
    t = np.gradient(p, axis=0); return t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)


def nearest(p, q):
    """index on line p nearest to point q, and the distance"""
    d = np.linalg.norm(p - np.asarray(q, float), axis=1); i = int(d.argmin()); return i, float(d[i])


def at(p, axis, value):
    """point where a line first crosses a coordinate value (or its nearest point to it)"""
    s = p[:, axis] - value; i = np.nonzero(np.sign(s[:-1]) != np.sign(s[1:]))[0]
    if not len(i): return p[np.abs(s).argmin()]
    i = i[0]; w = s[i] / (s[i] - s[i + 1]); return p[i] + (p[i + 1] - p[i]) * w


def part_of(p, a=None, b=None):
    """stretch of a line between the points nearest to a and b (either may be left out)"""
    i = 0 if a is None else nearest(p, a)[0]; j = len(p) - 1 if b is None else nearest(p, b)[0]
    return p[i:j + 1] if i <= j else p[j:i + 1][::-1]


def around(line, axis, spots):
    """points set beside a guide: spots = [(value of a coordinate where the guide is taken, mm to the side, mm to the front)].
    Side is away from the middle of the body (or upwards, where the guide runs outwards); front is -Y; both are square to the guide."""
    t = tangent(soften(line, 6)); out = []
    for value, side, front in spots:
        p = at(line, axis, value); u = t[nearest(line, p)[0]]; f = A(0, -1, 0) + u * u[1]; f /= np.linalg.norm(f); l = np.cross(u, f); l *= -1 if l @ A(np.sign(p[0]), 0, .6) < 0 else 1
        out.append(p + l * side + f * front)
    return out


def centre_line(ids, a=None, b=None, step=2.0, radius=False):
    """centre line of a tubular shape between the places nearest to a and b (default: its two far ends)"""
    v, f = ids if isinstance(ids, tuple) else mesh(ids); e = np.vstack([f[:, :2], f[:, 1:], f[:, ::2]]); L = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1)
    g = coo_matrix((L, (e[:, 0], e[:, 1])), (len(v),) * 2).tocsr()
    lab = connected_components(g, directed=False)[1]
    if a is None:
        big = np.nonzero(lab == np.bincount(lab).argmax())[0][0]
        d = dijkstra(g, directed=False, indices=big); d[~np.isfinite(d)] = -1; src = int(d.argmax())
    else: src = nearest(v, a)[0]
    d = dijkstra(g, directed=False, indices=src); ok = np.isfinite(d); k = np.where(ok, d / step, -1).astype(int)
    same = (k[e[:, 0]] == k[e[:, 1]]) & ok[e[:, 0]]
    n, node = connected_components(coo_matrix((np.ones(same.sum()), (e[same, 0], e[same, 1])), (len(v),) * 2), directed=False)
    c = np.zeros((n, 3)); w = np.bincount(node, minlength=n);
    for j in range(3): c[:, j] = np.bincount(node, v[:, j], n) / w
    r = np.bincount(node, np.linalg.norm(v - c[node], axis=1), n) / w
    x = node[e[:, 0]], node[e[:, 1]]; m = (x[0] != x[1]) & ok[e[:, 0]]
    h = coo_matrix((np.linalg.norm(c[x[0][m]] - c[x[1][m]], axis=1) + 1e-6, (x[0][m], x[1][m])), (n, n)).tocsr()
    far = node[int(np.where(ok, d, -1).argmax())] if b is None else int(np.where(np.isin(np.arange(n), node[ok]), np.linalg.norm(c - np.asarray(b, float), axis=1), 1e9).argmin())
    # parallel edges are summed by scipy: rebuild with the least length
    h.data[:] = np.linalg.norm(c[np.repeat(np.arange(n), np.diff(h.indptr))] - c[h.indices], axis=1) + 1e-6
    _, pre = dijkstra(h, directed=False, indices=node[src], return_predecessors=True)
    path = [far]
    while path[-1] != node[src]: path.append(pre[path[-1]])
    p = soften(resample(c[np.array(path[::-1])], step), 4)
    # the first estimate follows single rings of points: centre it on true cross-sections, twice
    tri = v[f]; rad = np.zeros(len(p))
    for _ in range(2):
        t = tangent(soften(p, 6)); q = p.copy()
        for i in range(len(p)):
            near = np.abs(tri - p[i]).max((1, 2)) < 16; T = tri[near]; s = (T - p[i]) @ t[i]; hit = (s.min(1) < 0) & (s.max(1) >= 0)
            if hit.sum() < 4: continue
            T, s = T[hit], s[hit]; seg = []
            for x, y in ((0, 1), (1, 2), (2, 0)):
                z = (s[:, x] < 0) != (s[:, y] < 0); w = np.where(z, s[:, x] / np.where(z, s[:, x] - s[:, y], 1), 0)[:, None]; seg.append((z, T[:, x] + (T[:, y] - T[:, x]) * w))
            Z = np.stack([a[0] for a in seg], 1); X = np.stack([a[1] for a in seg], 1); ok = Z.sum(1) == 2
            S = X[ok][Z[ok]].reshape(-1, 2, 3); lab = connected_components(coo_matrix(np.linalg.norm(S.reshape(-1, 1, 3) - S.reshape(1, -1, 3), axis=2) < 1e-3))[1].reshape(-1, 2) if len(S) < 400 else None
            if lab is None: continue
            # segments that share an end belong to one loop
            g2 = connected_components(coo_matrix((np.ones(len(lab)), (lab[:, 0], lab[:, 1])), (lab.max() + 1,) * 2), directed=False)[1]; loop = g2[lab[:, 0]]
            best = min(set(loop), key=lambda l: np.linalg.norm(S[loop == l].mean((0, 1)) - p[i])); U = S[loop == best]; w = np.linalg.norm(U[:, 0] - U[:, 1], axis=1)
            m = (U.mean(1) * w[:, None]).sum(0) / w.sum()
            if np.linalg.norm(m - p[i]) < 8: q[i] = m; rad[i] = (np.linalg.norm(U.mean(1) - m, axis=1) * w).sum() / w.sum()
        p = soften(q, 1)
    p = soften(p, 2)
    return (p, float(np.median(rad[rad > 0])) if (rad > 0).any() else 0.) if radius else p


def vessel(name, a=None, b=None, down=True, **k):
    """centre line of a vessel by its exact name, running downwards (or as given by a and b)"""
    es = bp3d.find(name)
    if not es: raise KeyError(name)
    p = centre_line(es, a, b, **k)
    return p if a is not None or not down or p[0, 2] >= p[-1, 2] else p[::-1]


# ---------------------------------------------------------------- settle a route into the body
def wire(n, k, hold=()):
    """A springy wire: gives the function that turns forces on n places into their shifts, and the strength with which each place is held to its route.
    k: stiffness, as a length in steps of the line: turns much tighter than this are straightened, wider ones stay. The held places do not give way."""
    w = np.ones(n); w[[0, -1]] = 30; w[list(hold)] = 1e6; d = diags([1., -2., 1.], [0, 1, 2], (n - 2, n)); K = (d.T @ d) * k ** 4
    ab = np.zeros((3, n)); ab[2] = K.diagonal() + w; ab[1, 1:] = K.diagonal(1); ab[0, 2:] = K.diagonal(2); c = cholesky_banded(ab)
    return (lambda q: cho_solve_banded((c, False), q)), w[:, None]


def settle(T, l, near, hold=(), turns=14):
    """The line of least energy that follows the route T: bending it costs energy, so does leaving the route, and so does every place where it presses into something.
    near(P): what lies round the line P: (index of the place, how far it is too close, direction away, stiffness of the obstacle); bone and skin hardly give, muscles do. l: stiffness of the line, mm."""
    n = len(T); S, w = wire(n, l * (n - 1) / arc(T)[-1], sorted({i % n for i in hold})); P = S(T * w); free = P.T.ravel()
    for _ in range(turns):
        i, x0, g, k = near(P)
        if len(i):
            M = coo_matrix((g.T.ravel(), (np.tile(np.arange(len(i)), 3), np.r_[i, i + n, i + 2 * n])), (len(i), 3 * n)).tocsr(); Mt = M.T.tocsr(); x0 = x0 + M @ P.T.ravel()
            pull = lambda y: S((Mt @ y).reshape(3, n).T).T.ravel(); v = np.random.default_rng(0).random(len(i)) - .5
            for _ in range(20): v = M @ pull(v); top = np.linalg.norm(v); v = v / max(top, 1e-12)
            rho = .75 / max(top, 1e-9); y = f = np.zeros(len(i)); t = 1.               # forces of the obstacles on the line, by accelerated steps
            for _ in range(200): x = x0 - M @ (free + pull(y)); q = np.maximum(0, (y + rho * x) / (1 + rho / k)); t1 = (1 + (1 + 4 * t * t) ** .5) / 2; y = q + (t - 1) / t1 * (q - f); f = q; t = t1
            Q = (free + pull(f)).reshape(3, n).T
        else: Q = free.reshape(3, n).T
        d = Q - P; m = np.linalg.norm(d, axis=1).max(); P = P + d * min(1, 4 / max(m, 1e-9))
        if m < .05: break
    return P


# ---------------------------------------------------------------- tubes
@nb.njit(cache=True)
def _spread(q, r, hid, m, M, turn, most, off, thin, room, way):
    """places m sections on the line q so that all are equally needed: returns them (as places in q) and the largest share of the limits that is used"""
    n = len(q); M = M.copy(); best = 1e9; keep = np.zeros(m); g = np.zeros(n); e = np.zeros(m); c = np.zeros((m, 3)); w = np.zeros(m); u = np.zeros(m)
    for turn_no in range(14):
        for i in range(1, n): g[i] = g[i - 1] + (M[i] + M[i - 1]) / 2
        u[:] = np.interp(np.linspace(0, g[-1], m), g, np.arange(n) * 1.); u[0] = 0; u[-1] = n - 1; e[:] = 0; worst = 0.
        for k in range(m):
            i = min(int(u[k]), n - 2); f = u[k] - i; c[k] = q[i] * (1 - f) + q[i + 1] * f; w[k] = r[i] * (1 - f) + r[i + 1] * f
        for k in range(m - 1):                                                    # e[k]: how much is asked of the piece between k and k + 1
            d = c[k + 1] - c[k]; L = max((d * d).sum(), 1e-12)
            for i in range(int(np.ceil(u[k])), int(u[k + 1]) + 1):
                x = q[i] - c[k]; t = min(1., max(0., (x * d).sum() / L)); x = x - d * t; h = max(np.sqrt((x * x).sum()) / off, abs(r[i] - w[k] - (w[k + 1] - w[k]) * t) / thin * (.3 if hid[i] else 1.), (x * way[i]).sum() / room[i]); worst = max(worst, h); e[k] = max(e[k], h ** .5)
        for k in range(1, m - 1):
            a, b = c[k] - c[k - 1], c[k + 1] - c[k]; la, lb = max(np.sqrt((a * a).sum()), 1e-9), max(np.sqrt((b * b).sum()), 1e-9); z = np.degrees(np.arccos(min(1., max(-1., (a * b).sum() / (la * lb))))) / min(most, max(turn, turn * 8 / min(la, lb)))
            if hid[int(u[k])]: z *= .3
            worst = max(worst, z); e[k - 1] = max(e[k - 1], z); e[k] = max(e[k], z)
        if worst < best: best = worst; keep[:] = u
        mean = e[:m - 1].mean() + 1e-9
        for k in range(m - 1):
            z = min(1.5, max(.67, ((e[k] + .15 * mean) / (1.15 * mean)) ** .6))
            for i in range(int(np.ceil(u[k])), int(u[k + 1]) + 1): M[i] *= z
        M /= M.mean(); M = np.maximum(M, .02)
    return keep, best


def sections(t, others, near, turn, most, off, thin):
    """Where a tube needs cross-sections. Its joints may turn by `turn` degrees (up to `most` where a straight piece beside it is shorter than 8 mm, as in a tight bend; three times
    as much where they are buried in a nerve it is joined to), its straight pieces may leave the smooth line by `off` mm, but towards a bone, an artery or an organ only as far as there is
    room (near: gives for places of the line the room and the direction away from the obstacle), and its half-width may be `thin` mm off.
    Returns a list: for 2, 3, 4 .. sections their best places (fractions of its length) and the largest share of these limits that is used."""
    a = arc(t['p']); L = a[-1]; n = max(4, int(L / .5)); s = np.linspace(0, L, n + 1); q = np.stack([np.interp(s, a, t['p'][:, k]) for k in range(3)], 1); r = np.interp(s, a, np.maximum(t['a'], t['b'])); hid = np.zeros(n + 1, bool)
    for e, j, o in t['links']: u = others[j]; i = cKDTree(u['p']).query(q)[1]; hid |= (np.linalg.norm(q - u['p'][i], axis=1) + r < np.minimum(u['a'], u['b'])[i]) & ((L - s if e else s) < 40)
    room, way = near(q, r); d = np.diff(q, axis=0); d /= np.linalg.norm(d, axis=1)[:, None]; k = np.zeros(n + 1); k[1:-1] = np.arccos(np.clip((d[1:] * d[:-1]).sum(1), -1, 1)); k = np.convolve(np.pad(k, 3, mode='edge'), np.ones(7) / 7, 'valid'); M = np.where(hid, .3, 1) * (k + .1 * k.mean() + 1e-4); out = []
    for m in range(2, 160):
        u, share = _spread(q, r, hid, m, M / M.mean(), float(turn), float(most), float(off), float(thin), np.maximum(room, .3), way)
        if not out or share < out[-1][1]: out.append((u / n, share))
        if share < .5 or m > n / 2: break
    return out


def tube(p, a, b=None, wide=None, sides=6, u=None, ends=(1.4, 1.4), first=None):
    """Closed swept tube through the sections at the fractions u. a, b: half-width and half-thickness along the line (numbers or one value per point);
    wide: direction of the width for flat nerves; first: where the first corner of a round one points. Each end closes in a point; ends: its length, in half-thicknesses.
    The corners lie a little outside the ellipse, so that the many-sided section has the same area as the round one."""
    p = np.asarray(p, float); m = len(p); a = np.broadcast_to(np.asarray(a, float), (m,)); b = a if b is None else np.broadcast_to(np.asarray(b, float), (m,)); u0 = arc(p); u0 = u0 / u0[-1]
    I = lambda y, x: np.interp(x, u0, y)
    c = np.stack([I(p[:, k], u) for k in range(3)], 1); ra, rb = (I(x, u) * (2 * np.pi / sides / np.sin(2 * np.pi / sides)) ** .5 for x in (a, b)); d = np.diff(c, axis=0); d /= np.linalg.norm(d, axis=1)[:, None]; t = np.vstack([d[:1], d[1:] + d[:-1], d[-1:]]); t /= np.linalg.norm(t, axis=1)[:, None]
    # frames: along the given width direction, or carried along without twist
    N = np.zeros_like(c)
    if wide is not None:
        W = np.broadcast_to(np.asarray(wide, float), (m, 3)); W = np.stack([I(W[:, k], u) for k in range(3)], 1); N = W - (W * t).sum(1, keepdims=True) * t
    else:
        x = np.eye(3)[np.abs(t[0]).argmin()] if first is None or np.linalg.norm(np.cross(first, t[0])) < .3 * np.linalg.norm(first) else first; N[0] = x - (x @ t[0]) * t[0]
        for i in range(1, len(c)): N[i] = N[i - 1] - (N[i - 1] @ t[i]) * t[i]; N[i] /= np.linalg.norm(N[i])
    N /= np.linalg.norm(N, axis=1, keepdims=True); B = np.cross(t, N); ph = np.arange(sides) * 2 * np.pi / sides; k = len(c); j = np.arange(sides); j1 = (j + 1) % sides
    V = (c[:, None] + np.cos(ph)[None, :, None] * (N * ra[:, None])[:, None] + np.sin(ph)[None, :, None] * (B * rb[:, None])[:, None]).reshape(-1, 3)
    F = [np.concatenate([np.stack([q + j, q + j1, q + sides + j1], 1), np.stack([q + j, q + sides + j1, q + sides + j], 1)]) for q in np.arange(k - 1) * sides]
    e = [c[0] - t[0] * min(ra[0], rb[0]) * ends[0], c[-1] + t[-1] * min(ra[-1], rb[-1]) * ends[1]]; q = k * sides
    return np.vstack([V, e]), np.vstack(F + [np.stack([np.full(sides, q), j1, j], 1), np.stack([np.full(sides, q + 1), (k - 1) * sides + j, (k - 1) * sides + j1], 1)])


def shading(v, sides):
    """normals for the points of a tube: those of the round (or flat) nerve that it stands for; its closed ends do not darken its sides"""
    ring = v[:-2].reshape(-1, sides, 3); c = ring.mean(1); ph = np.arange(sides) * 2 * np.pi / sides; w = np.stack([np.cos(ph), np.sin(ph)]); A = 2 / sides * np.einsum('hj,ijk->hik', w, ring - c[:, None]); q = (A ** 2).sum(-1, keepdims=True)
    n = np.einsum('hj,hik->ijk', w, A / q); n /= np.linalg.norm(n, axis=-1, keepdims=True); n -= np.gradient(q.prod(0)[:, 0] ** .25, arc(c))[:, None, None] * tangent(c)[:, None]
    n = np.vstack([n.reshape(-1, 3), v[-2] - c[0], v[-1] - c[-1]]); return n / np.linalg.norm(n, axis=1)[:, None]


def volume(v, f): return float(np.einsum('ij,ij->i', v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])).sum() / 6)


def mirror(p, lo=90.0, hi=170.0):
    """left to right: about x = -0.65 mm at the spine and head, about x = 0 in the limbs (as the body itself is)"""
    p = np.array(p, float); k = np.clip((np.abs(p[..., 0]) - lo) / (hi - lo), 0, 1); k = k * k * (3 - 2 * k)
    p[..., 0] = -p[..., 0] + 2 * MID * (1 - k); return p
