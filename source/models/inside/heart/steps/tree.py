# Fine branches over a surface, drawn by rule: from given vessels a tree grows to evenly spread end points along the cheapest way over the surface; where branches
# join, the cubes of their widths add up (Murray's law). A tree of cheapest ways never crosses itself. Lengths in mm.
import numpy as np, numba as nb
from scipy.spatial import cKDTree

@nb.njit(cache=True)
def _push(hk, hv, n, k, v):
    i = n
    while i > 0:
        p = (i - 1) >> 1
        if hk[p] <= k: break
        hk[i] = hk[p]; hv[i] = hv[p]; i = p
    hk[i] = k; hv[i] = v
@nb.njit(cache=True)
def _pop(hk, hv, n):
    k0, v0 = hk[0], hv[0]; n -= 1; k, v = hk[n], hv[n]; i = 0
    while True:
        c = 2 * i + 1
        if c >= n: break
        if c + 1 < n and hk[c + 1] < hk[c]: c += 1
        if hk[c] >= k: break
        hk[i] = hk[c]; hv[i] = hv[c]; i = c
    hk[i] = k; hv[i] = v; return k0, v0
@nb.njit(cache=True)
def _spread(ptr, nbr, wt, cost, prev, seeds, hk, hv):
    n = 0
    for s in seeds: _push(hk, hv, n, cost[s], s); n += 1
    while n > 0:
        k, x = _pop(hk, hv, n); n -= 1
        if k > cost[x] + 1e-9: continue
        for q in range(ptr[x], ptr[x + 1]):
            y = nbr[q]; c = k + wt[q]
            if c < cost[y] - 1e-9: cost[y] = c; prev[y] = x; _push(hk, hv, n, c, y); n += 1
@nb.njit(cache=True)
def _grow(ptr, nbr, wt, length, cost, prev, par, path, ends, bf, hk, hv):
    """ends one after the other; each joins the tree where that is cheapest. path: way back to the given vessel along the tree"""
    for e in ends:
        if par[e] != -2 or not np.isfinite(cost[e]): continue
        chain = [e]; x = e
        while par[x] == -2:
            x = prev[x]
            if x < 0: break
            chain.append(x)
        if x < 0: continue
        for i in range(len(chain) - 1, 0, -1):
            a, b = chain[i], chain[i - 1]; l = 0.0
            for q in range(ptr[a], ptr[a + 1]):
                if nbr[q] == b: l = length[q]
            par[b] = a; path[b] = path[a] + l; cost[b] = min(cost[b], bf * path[b]); prev[b] = a
        _spread(ptr, nbr, wt, cost, prev, np.array(chain[:-1]), hk, hv)

def graph(v, f):
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]).astype(np.int64); e = np.unique(np.sort(e, 1), axis=0); e = np.concatenate([e, e[:, ::-1]]); e = e[np.argsort(e[:, 0], kind="stable")]
    ptr = np.searchsorted(e[:, 0], np.arange(len(v) + 1)); return ptr, e[:, 1].copy(), np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1), e[:, 0].copy()

def scatter(v, ok, gap, rng):
    """points at least `gap` apart"""
    ix = rng.permutation(np.flatnonzero(ok)); t = cKDTree(v[ix]); dead = np.zeros(len(ix), bool); out = []
    near = t.query_ball_point(v[ix], gap, workers=-1)
    for i in range(len(ix)):
        if dead[i]: continue
        out.append(ix[i]); dead[near[i]] = True
    return np.array(out, int)

def lumps(v, size, rng, n=5):
    """slow uneven ground, 0 to 1, in steps of `size` mm"""
    s = np.zeros(len(v))
    for k in range(n):
        d = rng.normal(size=(6, 3)); d /= np.linalg.norm(d, axis=1)[:, None]; s += np.sin(v @ d.T * 2 * np.pi / (size * rng.uniform(.7, 1.5)) + rng.uniform(0, 7, 6)).sum(1)
    s = (s - s.mean()) / s.std(); return 1 / (1 + np.exp(-1.3 * s))

def grow(v, f, ok, mains, gaps, seed=1, bf=0.35, r0=0.11, rough=1.0, shy=None, keep=2.2, most=0.75, ahead=0):
    """mains: [(name, points, radii)] -> list of branches: dict(root, P, r, from_main). ahead: how much dearer the way back is beside the thin end of a main, so that what leaves it there goes on forward before it turns off"""
    rng = np.random.default_rng(seed); ptr, nbr, length, src = graph(v, f); hill = lumps(v, 6.5, rng) + 0.5 * lumps(v, 3.2, rng); c = 1 + rough * hill
    if shy is not None: c = c * shy
    for _, P, r in mains if ahead else []:
        for i, k in ((0, min(8, len(P) - 1)), (-1, -min(9, len(P)))):
            if r[i] < 0.4: q, w = v - P[i], P[i] - P[k]; d = np.linalg.norm(q, axis=1) + 1e-9; c = c * (1 + ahead * np.exp(-(d / 5) ** 2) * (0.5 - 0.5 * (q @ w) / d / np.linalg.norm(w)))
    c = np.where(ok, c, 60.0); wt = length * 0.5 * (c[src] + c[nbr]); n = len(v); cost = np.full(n, np.inf); prev = np.full(n, -1, np.int64); par = np.full(n, -2, np.int64); path = np.zeros(n); t = cKDTree(v); root = np.full(n, -1); rmain = np.zeros(n)
    allp = np.concatenate([P for _, P, _ in mains]); allr = np.concatenate([r for _, _, r in mains]); own = np.concatenate([[i] * len(P) for i, (_, P, _) in enumerate(mains)]); d, i = t.query(allp, distance_upper_bound=4.0)
    for q in np.flatnonzero(np.isfinite(d)):
        x = i[q]
        if allr[q] > rmain[x]: root[x] = own[q]; rmain[x] = allr[q]; par[x] = -1; cost[x] = 0.0
    hk = np.empty(40 * n); hv = np.empty(40 * n, np.int64); _spread(ptr, nbr, wt, cost, prev, np.flatnonzero(par == -1), hk, hv); far = cKDTree(allp).query(v)[0]; free = ok & (far > keep); ends = []
    for gap in gaps:
        e = scatter(v, free, gap, rng); e = e[np.argsort(-far[e] * rng.uniform(.8, 1.2, len(e)))]; _grow(ptr, nbr, wt, length, cost, prev, par, path, e, bf, hk, hv); ends.append(e)
    end = np.zeros(n, bool); end[np.concatenate(ends)] = True; T = np.flatnonzero(par >= 0); T = T[np.argsort(-path[T])]; flow = np.zeros(n)
    for x in T: flow[x] += end[x]; flow[par[x]] += flow[x] if par[par[x]] != -1 else 0
    kids = {}
    for x in T: kids.setdefault(par[x], []).append(x)
    rad = r0 * np.maximum(flow, 1) ** (1 / 3); pos = {}; out = []; todo = [(x, p, None) for p in np.flatnonzero(par == -1) for x in kids.get(p, [])]
    while todo:
        x, p, up = todo.pop(); chain = [p]; q = x; rt = root[p] if up is None else up
        while True:
            chain.append(q); k = kids.get(q, [])
            if not k: break
            k = sorted(k, key=lambda y: -flow[y]); todo += [(y, q, rt) for y in k[1:]]; q = k[0]
        chain = np.array(chain); P = v[chain].copy(); P[0] = pos.get(p, P[0]); R = np.r_[rad[chain[1]], rad[chain[1:]]]
        for _ in range(26): P[1:-1] = 0.5 * P[1:-1] + 0.25 * (P[2:] + P[:-2])
        for y, z in zip(chain[1:], P[1:]): pos[y] = z
        out.append(dict(root=int(rt), P=P, r=np.minimum(R, most), main=p if par[p] == -1 else -1, flow=float(flow[chain[1]]), ids=chain))
    out.sort(key=lambda b: -b["flow"]); return out

def dense(branches, step=0.2):
    """branches -> points close together with a radius, thinning out over the last few mm, and the branch each belongs to"""
    A = []; R = []; B = []
    for i, b in enumerate(branches):
        P, r = b["P"], b["r"]; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        if s[-1] < 0.5: continue
        r = np.convolve(np.pad(r, 4, mode="edge"), np.ones(9) / 9, mode="valid"); x = np.arange(0, s[-1], step); A.append(np.stack([np.interp(x, s, P[:, k]) for k in range(3)], 1)); q = np.interp(x, s, r); R.append(q * np.clip((s[-1] - x) / min(4.0, s[-1] * .6), 0.25, 1) ** .7); B.append(np.full(len(x), i))
    return np.concatenate(A), np.concatenate(R), np.concatenate(B)
