"""The middle lines of branching vessels and airways: from the place where the first one begins, every shape is cut into rings by its distance
through the wall; the middle of each ring is a point of the tree. Shapes are joined to the tree one after another, the nearest first."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

import body
from body import bp3d, geom


def rings(v, f, start, step):
    """one connected shape: ring middles, radii and the ring before each (-1 for the first)"""
    v, _, f = body.finer(v, np.zeros_like(v), f, lambda p: np.full(len(p), .6 * step))
    e = np.unique(np.sort(np.vstack([f[:, :2], f[:, 1:], f[:, ::2]]), 1), axis=0); L = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1); G = coo_matrix((L, (e[:, 0], e[:, 1])), (len(v),) * 2).tocsr()
    d = dijkstra(G, False, indices=[start], min_only=True); k = np.floor(d / step).astype(int); same = k[e[:, 0]] == k[e[:, 1]]; l = connected_components(coo_matrix((np.ones(same.sum()), (e[same, 0], e[same, 1])), (len(v),) * 2), False)[1]; n = l.max() + 1
    c = np.bincount(l); p = np.stack([np.bincount(l, v[:, i]) for i in range(3)], 1) / c[:, None]; r = np.bincount(l, np.linalg.norm(v - p[l], axis=1)) / c; lev = np.zeros(n, int); lev[l] = k; up = np.full(n, -1)
    a, b = l[e[~same, 0]], l[e[~same, 1]]; sw = lev[a] > lev[b]; a, b = np.where(sw, b, a), np.where(sw, a, b)                                      # a is nearer the start
    key, m = np.unique(b * n + a, return_counts=True)
    for t in np.argsort(m): up[key[t] // n] = key[t] % n
    o = np.argsort(lev, kind='stable'); at = np.empty(n, int); at[o] = np.arange(n); return p[o], r[o], np.where(up[o] >= 0, at[up[o]], -1)


def grow_tree(names, root, step=3.0, side=None, gap=12.):
    """names: a pattern for the shapes, or a list of shape ids. root: where the first one begins. -> points, radii, the point before each, name of the shape"""
    ids = names if isinstance(names, list) else [e['id'] for e in bp3d.search(names) if not side or side in e['name'].lower()]; parts = []
    for i in ids:
        v, f = geom.mesh([i]); l = connected_components(coo_matrix((np.ones(2 * len(f)), (f[:, :2].T.ravel(), f[:, 1:].T.ravel())), (len(v),) * 2), False)[1]
        for c in np.unique(l[f[:, 0]]):
            use, g = np.unique(f[l[f[:, 0]] == c], return_inverse=True)
            if len(use) > 12: parts.append((i, v[use], g.reshape(-1, 3)))
    P, R, U, W = np.zeros((0, 3)), np.zeros(0), np.zeros(0, int), []; near = [cKDTree(np.atleast_2d(root)).query(v)[0] for _, v, _ in parts]; left = set(range(len(parts)))
    while left:
        k = min(left, key=lambda j: near[j].min()); left.discard(k); i, v, f = parts[k]; base = len(P); s = near[k].argmin()
        if base and near[k].min() > gap: break
        if base: c = v[near[k] < near[k].min() + 1]; e = v[np.linalg.norm(v - c.mean(0), axis=1).argmax()]; s = np.linalg.norm(v - c[np.linalg.norm(c - e, axis=1).argmax()], axis=1).argmin()     # where a branch runs beside its stem it begins at its end
        p, r, u = rings(v, f, s, step); new = np.ones(len(p), bool); at = np.arange(len(p))
        if base:                                                                                  # what lies inside a vessel of the tree belongs to it: some are there twice
            joint = int((np.linalg.norm(P - v[s], axis=1) - .5 * R).argmin()); d, t = cKDTree(P).query(p); new = d > .9 * R[t]; at = np.where(new, base + np.cumsum(new) - 1, t); u = np.where(u < 0, joint, at[u])
        p, r, u = p[new], r[new], u[new]; P = np.vstack([P, p]); R = np.r_[R, r]; U = np.r_[U, u]; W += [i] * len(p)
        if not len(p): continue
        T = cKDTree(p)
        for j in left: d, t = T.query(parts[j][1]); d = np.maximum(d - r[t], 0); near[j] = np.minimum(near[j], d) if base else d
    return P, R, U.astype(int), np.array(W)


def order(U):
    """points so that each comes after the one it hangs on"""
    n = len(U); kids = [[] for _ in range(n)]; out = []
    for i, u in enumerate(U):
        if u >= 0: kids[u].append(i)
    st = [i for i in range(n) if U[i] < 0][::-1]
    while st: i = st.pop(); out.append(i); st += kids[i][::-1]
    return np.array(out), kids


def tidy(P, R, U, rounds=3, short=8.):
    """smooth the lines, drop stubs shorter than `short` mm and points that hang on nothing"""
    o, kids = order(U); at = np.full(len(U), -1); at[o] = np.arange(len(o)); P, R, U = P[o].copy(), R[o].copy(), np.where(U[o] >= 0, at[U[o]], -1); n = len(P); reach = np.zeros(n)
    seg = np.where(U >= 0, np.linalg.norm(P - P[np.maximum(U, 0)], axis=1), 0)
    for i in range(n - 1, 0, -1):
        if U[i] >= 0: reach[U[i]] = max(reach[U[i]], reach[i] + seg[i])
    depth = np.zeros(n); keep = np.ones(n, bool); kids = np.bincount(U[U >= 0], minlength=n); first = np.zeros(n, int); first[0] = 0
    for i in range(1, n):
        u = U[i]; first[i] = i if u < 0 or kids[u] > 1 else first[u]
        keep[i] = keep[u] and not (u >= 0 and kids[u] > 1 and reach[i] + seg[i] < max(short, 1.2 * R[u]))
    at = np.cumsum(keep) - 1; P, R, U = P[keep], R[keep], np.where(U[keep] >= 0, at[U[keep]], -1); n = len(P); kids = np.bincount(U[U >= 0], minlength=n)
    for _ in range(rounds):
        s, c = P.copy() * 2, np.full(n, 2.); h = U >= 0; s[h] += P[U[h]]; c[h] += 1; np.add.at(s, U[h], P[h]); np.add.at(c, U[h], 1.); Q = s / c[:, None]; fix = (kids == 0) | (U < 0); Q[fix] = P[fix]; P = Q
    return P, R, U


def tree(key, names, root, **k):
    """the finished tree, kept in cache/"""
    def make(): p, r, u, w = grow_tree(names, np.asarray(root, float), **{a: b for a, b in k.items() if a in ('step', 'side', 'gap')}); p, r, u = tidy(p, r, u, short=k.get('short', 8.)); return dict(p=p, r=r, u=u)
    z = body.kept('tree-' + key, make); return z['p'], z['r'], z['u']
