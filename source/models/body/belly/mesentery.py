"""Unfolds the source's own mesentery (FJ3396) into a grid: g[i, k] is a point of the sheet 2 i mm along the small bowel, from the root (k = 0) to the border on the bowel (k = 63).
Run it alone to make grid.npz again (about two minutes); build.py uses the saved grid."""
from body import *
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

PARTS = ['Proximal part of jejunum', 'Middle part of jejunum', 'Distal part of jejunum', 'Proximal part of ileum', 'Middle part of ileum', 'Distal part of ileum', 'Ileocecal junction']


def course(B, first='FJ2606'):
    """middle line of the whole small bowel, a point every 2 mm, from its start at the duodenum to the cecum. The source has it in many overlapping lengths without an order: the shortest way through all of them, part by part, gives it"""
    L = {}
    for e in bp3d.search(r'part of (jejunum|ileum)|ileocecal junction'):
        try: L[e['id']] = (G.centre_line(G.mesh(e), step=3.0, radius=True)[0], PARTS.index(e['name']))
        except Exception: pass                                                   # a sliver without a middle line
    ids = list(L); n = len(ids); turned = lambda a, r: L[ids[a]][0][::-1] if r else L[ids[a]][0]; D = np.full((n, 2, n, 2), 1e3)
    for a in range(n):
        for r in (0, 1):
            for b in range(n):
                if a != b: D[a, r, b] = [np.linalg.norm(turned(a, r)[-1] - turned(b, q)[0]) for q in (0, 1)]
    f = ids.index(first); start = (f, int(L[first][0][0][0] > 50)); ways = {start: (0, [start])}
    for k in range(len(PARTS)):                                                 # every order of the lengths of one part, the best way to each last one
        mem = [i for i in range(n) if L[ids[i]][1] == k]; best = {(1 << mem.index(a) if a in mem else 0, a, r): x for (a, r), x in ways.items()}
        for size in range(len(mem)):
            for (m, a, r), (c, p) in [x for x in best.items() if bin(x[0][0]).count('1') == size or (size == 0 and x[0][0] == 0)]:
                for j, b in enumerate(mem):
                    if m >> j & 1: continue
                    for q in (0, 1):
                        d = D[a, r, b, q]; key = (m | 1 << j, b, q); cc = c + d ** 1.5
                        if d <= 45 and (key not in best or cc < best[key][0]): best[key] = (cc, p + [(b, q)])
        ways = {(a, r): x for (m, a, r), x in best.items() if m == (1 << len(mem)) - 1}
    Q = [G.resample(turned(a, r), 1.5) for a, r in min(ways.values(), key=lambda x: x[0])[1]]; lo, hi = [0] * len(Q), [len(q) - 1 for q in Q]
    for k in range(len(Q) - 1):                                                 # overlapping ends are cut where the two lines come nearest to one another
        a, c = Q[k], Q[k + 1]; i0, j1 = len(a) // 2, len(c) // 2; d = np.linalg.norm(a[i0:, None] - c[None, :j1 + 1], axis=2); lost = (np.arange(len(a) - i0)[::-1][:, None] + np.arange(j1 + 1)[None]) * 1.5
        i, j = np.unravel_index((d + .12 * lost).argmin(), d.shape); hi[k], lo[k + 1] = i0 + i, j
    P = G.resample(np.concatenate([q[l:h + 1] for q, l, h in zip(Q, lo, hi) if h >= l]), 2.0)
    for _ in range(2): P = gaussian_filter1d(G.resample(P, 2.0), 1.2, axis=0, mode='nearest')
    P = G.resample(P, 2.0)
    for _ in range(60):                                                         # into the middle of the bowel as the map shows it
        d, g = B(P); T = G.tangent(P); g = g - T * (g * T).sum(1)[:, None] * .7; P = P + gaussian_filter1d(np.clip(d + 7, 0, 3)[:, None] * -g, 2.0, axis=0, mode='nearest') * .4
    return G.resample(P, 2.0)


def sheet():
    """the mesentery as a clean surface: points, triangles. Its folds touch, so the source has edges that four triangles share: there each triangle is paired with the one that goes on most evenly"""
    v, f = bp3d.arrays('FJ3396'); v, f = weld(np.asarray(v, float) * 1000, np.asarray(f, np.int64), .01); lab = connected_components(coo_matrix((np.ones(3 * len(f)), (f.ravel(), f[:, [1, 2, 0]].ravel())), (len(v),) * 2), directed=False)[1]; f = f[lab[f[:, 0]] == np.bincount(lab).argmax()]
    N = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); N /= np.maximum(np.linalg.norm(N, axis=1), 1e-12)[:, None]; H = {}; E = []
    for t, (a, b, c) in enumerate(f):
        for x, y in ((a, b), (b, c), (c, a)): H.setdefault((x, y), []).append(t)
    for (x, y), T in H.items():
        if x > y and (y, x) in H: continue
        T, U = list(T), list(H.get((y, x), []))
        while T and U: _, t, u = max((float(N[t] @ N[u]), t, u) for t in T for u in U); E.append((t, u, x, y)); T.remove(t); U.remove(u)
    E = np.array(E); corner = lambda t, x: t * 3 + np.argmax(f[t] == x[:, None], 1); a, b = np.r_[corner(E[:, 0], E[:, 2]), corner(E[:, 0], E[:, 3])], np.r_[corner(E[:, 1], E[:, 2]), corner(E[:, 1], E[:, 3])]
    n, lab = connected_components(coo_matrix((np.ones(len(a)), (a, b)), (3 * len(f),) * 2), directed=False); w = np.zeros((n, 3)); w[lab] = v[f.ravel()]; return w, lab.reshape(-1, 3)


def border(P, B, v, f):
    """the edge of the sheet along the bowel, a point for every point of the bowel's middle line P: the most edge-like places of the sheet near it, in one unbroken row"""
    A = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1) / 2; T = G.tangent(P); q, _ = G.scatter(v, f, A, .8); Q = cKDTree(q); out = q - np.array([q[i].mean(0) for i in Q.query_ball_point(q, 3.0, workers=-1)]); l = np.linalg.norm(out, axis=1); e = l / 1.26; out /= np.maximum(l, 1e-9)[:, None]
    back, best = [], None
    for k in range(len(P)):
        i = np.array(Q.query_ball_point(P[k], 20), int); w = P[k] - q[i]; d = np.linalg.norm(w, axis=1); m = (np.abs(w @ T[k]) < 1.6) & ((out[i] * w).sum(1) > .3 * d) & (e[i] > .4); i, d = i[m], d[m]; c = (1 - np.minimum(e[i], 1)) * 4 + np.maximum(d - 8, 0) * .5; o = np.argsort(c)[:120]; i, c = i[o], c[o]
        if not len(i): back.append(None); continue
        if best is None: tot = c.copy(); back.append((i, np.full(len(i), -1), None))
        else: pi, pt, pk = best; D = np.linalg.norm(q[i][:, None] - q[pi][None], axis=2); r = np.maximum(D - 2.8 * (k - pk), 0) * 1.2 + D * .1 + pt[None]; j = r.argmin(1); tot = c + r[np.arange(len(i)), j]; back.append((i, j, pk))
        best = (i, tot, k)
    _, tot, k = best; j = int(tot.argmin()); at = np.full(len(P), -1)
    while k is not None and k >= 0: i, jj, pk = back[k]; at[k] = i[j]; j = jj[j]; k = pk
    ok = np.flatnonzero(at >= 0); X = np.stack([np.interp(np.arange(len(P)), ok, q[at[ok], a]) for a in range(3)], 1); return gaussian_filter1d(median_filter(X, size=(7, 1), mode='nearest'), 1.0, axis=0, mode='nearest')


def grid():
    B = bowel(); v, f = sheet(); X = border(course(B), B, v, f)
    # every triangle in four, then the shortest way over the sheet from the superior mesenteric artery to each point of the border
    e = np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1); u, i = np.unique(e, axis=0, return_inverse=True); i = i.ravel() + len(v); m = len(f); a, b, c = i[:m], i[m:2 * m], i[2 * m:]; v, f = np.vstack([v, v[u].mean(1)]), np.vstack([np.c_[f[:, 0], a, c], np.c_[a, f[:, 1], b], np.c_[c, b, f[:, 2]], np.c_[a, b, c]])
    sma = G.centre_line(shape('FJ3644'), a=(8, -112, 1054), step=2.0, radius=True)[0]; root = (cKDTree(G.resample(sma[sma[:, 2] < 1004], 1.)).query(v)[0] < 8.2) & (cKDTree(G.resample(X, 1.0)).query(v)[0] > 6)
    I, J = f.ravel(), f[:, [1, 2, 0]].ravel(); pre = dijkstra(coo_matrix((np.linalg.norm(v[I] - v[J], axis=1), (I, J)), (len(v),) * 2).tocsr(), directed=False, indices=np.flatnonzero(root), min_only=True, return_predecessors=True)[1]
    n = np.zeros_like(v); fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    for k in range(3): np.add.at(n, f[:, k], fn)
    mid = v - n / np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None] * .4 * (1 if G.volume(v, f) > 0 else -1); K = 64; g = np.zeros((len(X), K, 3)); tau = np.linspace(0, 1, K)
    for i, a in enumerate(cKDTree(v).query(X)[1]):
        p = [a]
        while pre[p[-1]] >= 0: p.append(pre[p[-1]])
        q = mid[np.array(p[::-1])]; q = G.soften(G.resample(q, 1.0), 3) if len(q) > 4 else q; g[i] = G.resample(np.vstack([q, X[i]]), n=K)
    def along(h, lo=1.2, hi=5.0): return np.stack([gaussian_filter1d(h[:, k], lo + (hi - lo) * (1 - tau[k]) ** .7, axis=0, mode='nearest') for k in range(K)], 1)
    m = median_filter(g, size=(9, 1, 1), mode='nearest'); m[:, -1] = median_filter(g[:, -1], size=(3, 1), mode='nearest'); h = gaussian_filter1d(along(m), 1.2, axis=1, mode='nearest')
    want = np.where(tau < .9, 2.2, 2.2 * (1 - tau) / .1)                          # every way keeps clear of the bowel until it arrives, and arrives just at its wall
    for it in range(80):
        d, w = B(h.reshape(-1, 3), reach=8.); d, w = d.reshape(-1, K), w.reshape(-1, K, 3); miss = np.clip(want[None] - d, 0, 2); miss[:, -1] = np.clip(-d[:, -1], -2, 2); h = h + gaussian_filter1d(gaussian_filter1d(w * miss[..., None] * .7, 1.5, axis=0, mode='nearest'), 1.5, axis=1, mode='nearest') * 1.6
        if it % 10 == 9: h[:, :-1] = (h * .5 + along(h, .8, 1.5) * .5)[:, :-1]
    return h, v


if __name__ == '__main__':
    h, v = grid(); np.savez_compressed(HERE + '/grid.npz', grid=h.astype(np.float32)); d = cKDTree(v).query(h.reshape(-1, 3))[0]; w = bowel()(h[:, -1])[0]
    print(f'{2 * len(h) - 2} mm of bowel; grid to the source\'s sheet: median {np.median(d):.1f}, nine tenths under {np.quantile(d, .9):.1f} mm; border to the wall of the bowel: {np.abs(w).max():.2f} mm at most')
