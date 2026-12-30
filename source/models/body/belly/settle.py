"""Moves planned vessels off one another and off everything round them, as little and as smoothly as possible."""
from body import *
from net import Net, arc, unit
from scipy.interpolate import CubicSpline
from scipy.sparse import coo_matrix, csc_matrix, diags
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree


def parts_near(P, reach, skip=()):
    """parts of the map with a point nearer than reach to any of P"""
    T = cKDTree(P); lo, hi = P.min(0) - reach, P.max(0) + reach; out = []
    for k in now.PARTS:
        if k in skip: continue
        v = np.asarray(now.part(k)[0]) * 1000
        if (v.max(0) < lo).any() or (v.min(0) > hi).any(): continue
        v = v[((v > lo) & (v < hi)).all(1)]
        if len(v) and np.isfinite(T.query(v, distance_upper_bound=reach)[0]).any(): out.append(k)
    return out


def flatten(nets, step=1.2):
    """all points of all nets in one list; the edges become lists of indices"""
    X, r, fixed, who, E, ids, dist = [], [], [], [], [], [], []; at = 0
    for w, net in enumerate(nets):
        base = at; n = len(net.node); X += [np.array(net.node)]; rn = np.zeros(n)
        for e in net.edge: rn[e['a']] = max(rn[e['a']], e['r'][0]); rn[e['b']] = max(rn[e['b']], e['r'][-1])
        r += [rn]; fixed += [np.array(net.fixed)]; who += [np.full(n, w)]; at += n; L = []
        for e in net.edge:
            s = arc(e['q']); m = max(5, int(np.ceil(s[-1] / step))) + 1; t = np.linspace(0, s[-1], m); q = np.stack([np.interp(t, s, e['q'][:, k]) for k in range(3)], 1); rr = np.interp(t, s, e['r'])
            X.append(q[1:-1]); r.append(rr[1:-1]); fixed.append(np.zeros(m - 2, bool)); who.append(np.full(m - 2, w)); L.append(np.r_[base + e['a'], np.arange(at, at + m - 2), base + e['b']]); at += m - 2
        ids.append(L)
    return np.concatenate(X), np.concatenate(r), np.concatenate(fixed), np.concatenate(who), ids


def through(X, nets, ids, W):
    """the averages that smooth the lines: at a fork only the two pieces of one arch count, or else the two vessels that run on into one another, so that a line flows on past its branches; a vessel that divides evenly keeps to the middle of its two branches, and where that would leave a corner the two straightest pass the fork in one curve"""
    out = {}; S = W.tolil()
    for net, L in zip(nets, ids):
        for t, e in zip(net.edge, L): out.setdefault(int(e[0]), []).append((e[1], e[min(3, len(e) - 1)], t.get('chain'))); out.setdefault(int(e[-1]), []).append((e[-2], e[max(-4, -len(e))], t.get('chain')))
    for n, k in out.items():
        if len(k) != 3: continue
        d = unit(X[[b for _, b, _ in k]] - X[n]); c = d @ d.T; i, j = np.unravel_index(c.argmin(), c.shape); w = np.zeros(3); C = [x for _, _, x in k]; one = [x for x in C if x is not None and C.count(x) == 2]; lone = [q for q in range(3) if C[q] is None]
        if one: w[[q for q in range(3) if C[q] == one[0]]] = .5
        elif len(lone) == 1 and max(c[lone[0]][q] for q in range(3) if q != lone[0]) < -.77: w[:] = .25; w[lone[0]] = .5
        else: w[[i, j]] = .5
        S[n] = 0
        for (b, _, _), x in zip(k, w):
            if x: S[n, int(b)] = x
    S = S.tocsr(); S.eliminate_zeros(); return S


def flowing(nets, ids, S):
    """all threes of points that follow one another on one vessel, past the forks through which it runs on; and those that lead from a vessel into each of the two it divides into, with how firmly they hold"""
    out, split = [np.c_[e[:-2], e[1:-1], e[2:]] for L in ids for e in L], []; firm = {int(l[-2]): 1.5 if e['kind'] in ('main', 'trunk') else .8 for net, L in zip(nets, ids) for e, l in zip(net.edge, L) if e['kind'] in ('main', 'trunk', 'feeder')}
    for n in {int(x) for L in ids for e in L for x in (e[0], e[-1])}:
        a, b = S.indptr[n:n + 2]; k, w = S.indices[a:b], S.data[a:b]
        if len(k) == 2: out.append(np.array([[k[0], n, k[1]]]))
        if len(k) == 3 and int(k[w.argmax()]) in firm: split += [[k[w.argmax()], n, j, firm[int(k[w.argmax()])]] for j in np.delete(k, w.argmax())]
    return np.concatenate(out).astype(int), np.array(split, float).reshape(-1, 4)


def fair(X, three, split, free, mass, least, base=2., turns=9):
    """the lines drawn as evenly as thin rods would lie that are held near their places by soft springs; the rods are made stiffer wherever a bend is still tighter than the least radius allowed there"""
    stiff = np.r_[np.full(len(three), base), np.minimum(split[:, 3], base)]; least = np.r_[least, np.zeros(len(split))]; three = np.vstack([three, split[:, :3].astype(int)]); a, i, b = three.T; n = np.arange(len(three)); f, c = np.nonzero(free)[0], np.nonzero(~free)[0]; near = coo_matrix((np.ones(3 * len(n)), (np.r_[n, n, n], np.r_[a, i, b])), (len(n), len(X))).tocsr(); near = near @ near.T
    h, k = [np.linalg.norm(X[j] - X[i], axis=1).clip(.2) for j in (a, b)]; w = ((h + k) / 2) ** .5; D = coo_matrix((np.r_[2 / (h * (h + k)), -2 / (h * k), 2 / (k * (h + k))], (np.r_[n, n, n], np.r_[a, i, b])), (len(n), len(X))).tocsr()
    for _ in range(turns):
        A = (diags(mass) + D.T @ diags(w * w * stiff ** 4) @ D).tocsr(); Y = X.copy(); Y[f] = splu(csc_matrix(A[f][:, f])).solve(mass[f][:, None] * X[f] - A[f][:, c] @ X[c]); tight = np.linalg.norm(D @ Y, axis=1) * least > 1
        if not tight.any(): break
        stiff = np.where((near @ (near @ tight.astype(float)) > 0) & (least > 0), np.minimum(stiff * 1.35, 14), stiff)
    return Y


def settle(nets, organs, wall, turns=160, gap=.35, soft=4, bend=4.5, talk=True):
    """organs: [(name, distance field, clearance, role)]; role 'wall': vessels enter it with their tips, 'root': they start in it; wall: the distance field the tips slide on; bend: the tightest radius of a bend, in mm, and never under 3.3 half-widths. Returns the points and what still touches."""
    X, r, fixed, who, ids = flatten(nets); N = len(X); I = np.concatenate([np.c_[e[:-1], e[1:]] for L in ids for e in L]); W = coo_matrix((np.ones(2 * len(I)), (np.r_[I[:, 0], I[:, 1]], np.r_[I[:, 1], I[:, 0]])), (N, N)).tocsr(); W = diags(1 / np.asarray(W.sum(1)).ravel()) @ W
    length = np.linalg.norm(X[I[:, 0]] - X[I[:, 1]], axis=1); g = coo_matrix((np.r_[length, length] + 1e-6, (np.r_[I[:, 0], I[:, 1]], np.r_[I[:, 1], I[:, 0]])), (N, N)).tocsr()
    # neighbours along one vessel may touch; the branches of a fork must part, and stay parted
    edge = np.full(N, -1); k = 0
    for L in ids:
        for e in L: edge[e[1:-1]] = k; k += 1
    near, fork = [], []
    for a in range(0, N, 2000):
        d = dijkstra(g, indices=np.arange(a, min(a + 2000, N)), limit=14.); i, j = np.nonzero(np.isfinite(d)); w = d[i, j]; i = i + a; sum_ = r[i] + r[j]; same = (edge[i] == edge[j]) | (edge[i] < 0) | (edge[j] < 0)
        k = (w < 3.2 * sum_ + .8) | ~same; near.append(i[k] * N + j[k]); k = ~same & (i < j); fork.append(np.c_[i[k], j[k], np.minimum(sum_[k] + gap + .7, .46 * w[k])])
    near = np.sort(np.concatenate(near)); fork = np.concatenate(fork); fi, fj, part = fork[:, 0].astype(int), fork[:, 1].astype(int), fork[:, 2]
    # distance of every point to a tip in the bowel, and to a root in a great vessel
    base = np.cumsum([0] + [len(n.node) for n in nets]); tips, roots = [], []; off = 0
    for w, net in enumerate(nets):
        for e, L in zip(net.edge, ids[w]):
            for end in (0, -1):
                n = e['a'] if end == 0 else e['b']
                if net.fixed[n]: (roots if e.get('root') else tips).append(int(L[end]))
    tip = dijkstra(g, indices=tips, min_only=True, limit=12.) if tips else np.full(N, np.inf); root = dijkstra(g, indices=roots, min_only=True, limit=12.) if roots else np.full(N, np.inf)
    tips = np.array(tips, int)
    s, n = wall(X[tips]); X[tips] -= n * (s + .5)[:, None]; fixed = fixed.copy(); fixed[tips] = False                      # tips sit just inside the bowel's wall and may slide along it
    for net, L in zip(nets, ids):                                                                                          # the first bit of a vessel keeps its way out of the trunk
        for e, l in zip(net.edge, L): fixed[l[arc(X[l]) < 2.4]] |= bool(e.get('root'))
    free = ~fixed; T = X.copy(); S = through(X, nets, ids, W)
    for _ in range(soft): T[free] = (T * .5 + (S @ T) * .5)[free]
    S = through(T, nets, ids, W); three, split = flowing(nets, ids, S); least = np.maximum(bend, 3.3 * r[three[:, 1]]); mass = np.bincount(I.ravel(), np.repeat(length / 2, 2), N); d = np.zeros_like(X)
    for turn in range(turns):
        if turn % 50 == 0 and turn <= turns - 100 or turn > turns - 100 and turn % 20 == 0:                            # towards the end only what is still too tight
            if turn and turn <= turns - 100: S = through(T + d, nets, ids, W); three, split = flowing(nets, ids, S); least = np.maximum(bend, 3.3 * r[three[:, 1]])      # the lines have moved: which two go on into one another now?
            T = fair(T + d, three, split, free, mass, least, 2. if turn <= turns - 100 else .6); d[:] = 0
        X = T + d; c = np.zeros_like(X); m = np.zeros(N)
        ij = cKDTree(X).query_pairs(2 * r.max() + gap + .4, output_type='ndarray'); key = ij[:, 0] * N + ij[:, 1]; k = np.searchsorted(near, key); ij = ij[~(near[np.minimum(k, len(near) - 1)] == key)]
        v = X[ij[:, 0]] - X[ij[:, 1]]; l = np.linalg.norm(v, axis=1); miss = r[ij].sum(1) + gap + .3 * (who[ij[:, 0]] != who[ij[:, 1]]) - l; k = miss > 0; ij, v, l, miss = ij[k], v[k], l[k], miss[k]; push = v / np.maximum(l, 1e-6)[:, None] * miss[:, None] * .5
        np.add.at(c, ij[:, 0], push); np.add.at(c, ij[:, 1], -push); np.add.at(m, ij.ravel(), 1.)
        worst = {'one another': miss.max() if len(miss) else 0}; miss_ = miss
        v = X[fi] - X[fj]; l = np.linalg.norm(v, axis=1); miss = part - l; k = miss > .02; push = v[k] / np.maximum(l[k], 1e-6)[:, None] * miss[k][:, None] * .5; np.add.at(c, fi[k], push); np.add.at(c, fj[k], -push); np.add.at(m, fi[k], 1.); np.add.at(m, fj[k], 1.); worst['forks'] = miss.max()
        for name, F, clear, *role in organs:
            i = np.nonzero(((X > F.box[0] - 4) & (X < F.box[1] + 4)).all(1))[0] if hasattr(F, 'box') else np.arange(N)
            if not len(i): continue
            want = r[i] + clear
            if 'wall' in role: want = np.minimum(want, -.5 + .8 * tip[i])
            if 'root' in role: want = np.minimum(want, -.7 + .9 * root[i])
            s, n = F(X[i], reach=6.); miss = np.minimum(want - s, 2.5); k = (miss > 0) & free[i]; c[i[k]] += n[k] * miss[k][:, None]; m[i[k]] += 1
            if k.any(): worst[name] = max(worst.get(name, 0), miss[k].max())
        c /= np.maximum(m, 1)[:, None]; d += c * .7; d[fixed] = 0
        for _ in range(2): e = W @ d; d[free] = (d * .45 + e * .55)[free]
        d *= .998
        s, n = wall(T[tips] + d[tips]); d[tips] -= n * (s + .5)[:, None]
        if talk and (turn % 40 == 0 or turn == turns - 1): print(turn, 'moved: median %.2f, most %.1f;' % (np.median(np.linalg.norm(d, axis=1)), np.linalg.norm(d, axis=1).max()), 'still too near by', {k: round(float(v), 2) for k, v in sorted(worst.items(), key=lambda x: -x[1]) if v > .05}, 'at', X[ij[miss_.argmax()]].round(0).tolist() if len(miss_) else '')
    return T + d, r, who, ids, tip


def back(nets, X, r, ids, hook=3.5):
    """the nets with their vessels where they have settled; the last bit of a vessel that ends in a wall is drawn anew, without the hooks that sliding leaves there"""
    out = []; at = 0
    for net, L in zip(nets, ids):
        m = Net(); n = len(net.node); m.node = [X[at + k] for k in range(n)]; m.fixed, m.room = net.fixed, net.room; ends = {}; [ends.setdefault(k, []).append(e) for e in net.edge for k in (e['a'], e['b'])]
        for e, l in zip(net.edge, L):
            q = X[l].copy(); s = arc(q); t = s / s[-1]; k = np.ones(len(q), bool)
            for i, side in ((e['a'], s), (e['b'], s[-1] - s)):
                if net.fixed[i] and len(ends[i]) == 1 and not (e.get('root') and i == e['a']): k &= (side < 1e-9) | (side > min(hook, .4 * s[-1]))
            c = CubicSpline(s[k], q[k]); q = c(np.linspace(0, s[-1], len(q))); w = np.linspace(0, 1, len(e['r'])); m.edge.append({**{a: b for a, b in e.items() if a not in 'quh'}, 'q': q, 'r': np.interp(t, w, e['r'])})
        out.append(m); at += n + sum(len(l) - 2 for l in L)
    return out
