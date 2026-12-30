"""The lower ends of iliotibial tract, biceps femoris, Achilles tendon and tibialis posterior: each lies clear of what is under it down
to a drawn line and dips in steeply there, so that the page shows one clean edge and not a saw.
    python3 models/body/last-mends/leftovers/tendons.py <out.npz>
The thinning keeps these places finer too: SEAMS in models/body/simplify.mjs."""
import sys
sys.path.insert(0, 'models/body/muscle-mends')
import kit as K, numpy as np
from kit import ease
from scipy import ndimage as nd

# shape on the left and on the right, what it dips into, how far a point is above the line where it does (mm; below 0: under), how high and how deep, how steep
bow = lambda x, middle, half, low, up: low + up * np.clip((x - middle) / half, -1.6, 1.6) ** 2
ENDS = {
    'tract': (('FJ1423M', 'FJ1423'), ['{s}-tibialis-anterior', '{s}-extensor-digitorum-longus', '{s}-fibularis-longus', '{s}-tibia', '{s}-fibula'], lambda p: p[:, 2] - bow(p[:, 1], -92, 14, 334, 7), 0.9, 1.4, .8),
    'biceps, long head': (('FJ1395M', 'FJ1395'), ['{s}-fibularis-longus', '{s}-soleus', '{s}-fibula'], lambda p: p[:, 2] - bow(p[:, 1], -62, 10, 347, 4), .9, 1.3, .8),
    'biceps, short head': (('FJ1444M', 'FJ1444'), ['{s}-fibularis-longus', '{s}-soleus', '{s}-fibula'], lambda p: p[:, 2] - bow(p[:, 1], -62, 10, 347, 4), .9, 1.3, .8),
    'Achilles tendon': (('FJ1405M', 'FJ1405'), ['{s}-calcaneus'], lambda p: p[:, 2] - bow(p[:, 0] - .55 * (p[:, 1] + 32), 56, 10, -47, 4) - 14 * ease(p[:, 0], 60, 65), .9, 1.4, .8),
    'tibialis posterior': (('FJ1440M', 'FJ1440'), ['navicular-bone-of-{s}-foot', '{s}-medial-cuneiform-bone'], lambda p: np.where((p[:, 2] > -31.5) & (p[:, 2] < -12) & (p[:, 1] < -95), p[:, 1] + 110 - .05 * (p[:, 2] + 24) ** 2, 99), .8, 1.3, .8)}


def opened(v, f, s):
    """the part of a closed shape where s > 0: points, triangles, and the loops of its rim, turned as a lid would need them"""
    s = np.where(abs(s) < 1e-3, 1e-3, s)
    v, more, new, rim, edge = [*v], [], [], [], {}
    def at(a, b):
        k = min(a, b), max(a, b)
        if k not in edge:
            edge[k] = len(v); v.append(v[k[0]] + (v[k[1]] - v[k[0]]) * s[k[0]] / (s[k[0]] - s[k[1]]))
        return edge[k]
    up = s[f] > 0
    for t, u in zip(f[up.any(1) & ~up.all(1)].tolist(), up[up.any(1) & ~up.all(1)]):
        i = int(np.flatnonzero(u if u.sum() == 1 else ~u)[0]); a, b, c = t[i], t[(i + 1) % 3], t[(i + 2) % 3]
        p, q = at(a, b), at(c, a)
        if u.sum() == 1: new.append((a, p, q)); rim.append((q, p))
        else: new += [(p, b, c), (p, c, q)]; rim.append((p, q))
    nxt, loops = dict(rim), []; assert len(nxt) == len(rim)
    while nxt:
        a = next(iter(nxt)); loop = [a]
        while (b := nxt.pop(loop[-1])) != a: loop.append(b)
        loops.append(loop)
    v, f = np.array(v), np.vstack([f[up.all(1)], np.array(new)])
    keep, f = np.unique(f, return_inverse=True); place = np.full(len(v), -1); place[keep] = np.arange(len(keep))
    return v[keep], f.reshape(-1, 3), [place[loop] for loop in loops]


def cut(v, f, s):
    """the part of a closed shape where s > 0, with a lid on the cut"""
    v, f, loops = opened(v, f, s); new = []
    for loop in loops:
        q = np.array([v[i] for i in loop]); q = (q - q.mean(0)) @ np.linalg.svd(q - q.mean(0), full_matrices=False)[2][:2].T
        turn = lambda a, b, c: (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        x, y = q.T
        if (x * np.roll(y, -1) - np.roll(x, -1) * y).sum() < 0: q = q * (1, -1)
        left = list(range(len(loop)))
        while len(left) > 3:  # ears off, the best shaped first
            best = None
            for i in range(len(left)):
                a, b, c = left[i - 1], left[i], left[(i + 1) % len(left)]
                if turn(q[a], q[b], q[c]) <= 0 or any(turn(q[a], q[b], q[d]) >= 0 and turn(q[b], q[c], q[d]) >= 0 and turn(q[c], q[a], q[d]) >= 0 for d in left if d not in (a, b, c)): continue
                e = np.linalg.norm(q[a] - q[c])
                if best is None or e < best[0]: best = e, i
            i = best[1] if best else 0
            new.append((loop[left[i - 1]], loop[left[i]], loop[left[(i + 1) % len(left)]])); left.pop(i)
        new.append(tuple(loop[i] for i in left))
    return K.weld(v, np.vstack([f, new]))


def sewn(v0, f0, v1, f1, s):
    """the first shape where s < 0 and the second where s > 0, which run alike at s = 0, as one closed shape"""
    a, f, rims = opened(v0, f0, -s(v0)); b, g, others = opened(v1, f1, s(v1))
    others.sort(key=len, reverse=True)
    crumbs, others = others[len(rims):], others[:len(rims)]
    assert len(rims) == len(others) and all(len(c) < 40 for c in crumbs), (len(rims), len(others), [len(c) for c in crumbs])
    v, new = np.vstack([a, b]), [(c[0] + len(a), c[k] + len(a), c[k + 1] + len(a)) for c in crumbs for k in range(1, len(c) - 1)]  # a sliver at the edge gets a lid
    for A in rims:
        B = min(others, key=lambda o: K.cKDTree(b[o]).query(a[A])[0].mean())[::-1] + len(a)
        d, j = K.cKDTree(v[B]).query(v[A]); i = d.argmin()
        A, B = np.r_[np.roll(A, -i), A[i]], np.r_[np.roll(B, -j[i]), B[j[i]]]
        print('   sewn', len(A), 'to', len(B), 'points, apart by up to', d.max().round(2), 'mm')
        far = np.linalg.norm(v[A][:, None] - v[B][None], axis=2)  # the shortest rungs all the way round
        cost = np.full(far.shape, np.inf); cost[0, 0] = 0
        for i in range(len(A)):
            for j in range(len(B)):
                if i or j: cost[i, j] = far[i, j] + min(cost[i - 1, j] if i else np.inf, cost[i, j - 1] if j else np.inf)
        while i or j:
            if j == 0 or i and cost[i - 1, j] <= cost[i, j - 1]: new.append((A[i - 1], A[i], B[j])); i -= 1
            else: new.append((B[j], B[j - 1], A[i])); j -= 1
    v, f = K.weld(v, np.vstack([f, g + len(a), new]))
    own = K.pieces(f, len(v))[f[:, 0]]
    return K.compact(v, f[own == np.bincount(own).argmax()])[:2]


def seated(v, f, beds, line, high, deep, steep, reach=9., down=26., soft=2.2, smooth=2, end=0):
    """Both faces of the tendon move together, by what the outer one needs."""
    if end: v, f = cut(v, f, line(v) + end)  # what lay deeper in the bone goes
    v, f = K.finer(v, f, lambda p: (line(p) < reach) & (line(p) > -down), 1.)
    for turn in range(12):
        near = np.flatnonzero((line(v) < reach + 4) & (line(v) > -down - 4))
        p = v[near]; s = line(p)
        d, g = np.full(len(p), 99.), np.zeros((len(p), 3))
        for B in beds:
            e, h = B(p)
            m = e < d; d[m], g[m] = e[m], h[m]
        outer = (K.normals(v, f)[near] * g).sum(1) > .2
        want = np.clip(steep * s, -deep, high)
        go = np.where(s > 0, (want - d).clip(0) * ease(-s, -reach, -reach / 2), (want - d).clip(None, 0) * ease(s, -down, -down + 3))
        o = np.flatnonzero(outer)
        far, i = K.cKDTree(p[o]).query(p, 60 if soft > 3 else 30)
        w = np.exp(-(far / soft) ** 2) * (far < 6) + 1e-12
        go, g = (go[o][i] * w).sum(1) / w.sum(1), K.unit((g[o][i] * w[..., None]).sum(1))
        v = v.copy(); v[near] = p + g * (go * (far[:, 0] < 5))[:, None] * .8
        v = K.taubin(v, f, smooth if turn < 9 else 3 if smooth > 9 else 2, ease(-line(v), -reach + 2, -reach + 5) * ease(line(v), -down, -down + 4) * (.7 if smooth < 9 else 1))
    return v, f


def evened(v, f, line, fat, size=1.3, step=.5):
    """The wrinkles that seated() leaves where a wide thin sheet is drawn in: smoothed away on a grid, up to 21 mm above the line. `fat` gives back what a thin sheet loses by it (mm)."""
    end = v[line(v) < 30]
    a, k, g = K.grid(end.min(0) - 3, end.max(0) + 3, step); P = g.reshape(-1, 3)
    F = np.full(len(P), 6., np.float32); near = np.flatnonzero(K.cKDTree(K.dots(v, f, .6)).query(P, distance_upper_bound=4.)[0] < 4)
    B = K.Solid(v, f, 1.); F[near] = np.concatenate([np.abs(B(p)[0]) * np.where(K.G.inside(B.v, B.f, p), -1, 1) for p in np.array_split(P[near], 200)])
    F, s = F.reshape(k), line(P).reshape(k)
    F = np.where(nd.binary_closing(F < 0, nd.generate_binary_structure(3, 1), 4) & (F > -.4) & (s < 15), -.4, F)  # where the sheet had folded over itself, no holes
    w = 1 - ease(s, 12, 21); F = ((nd.gaussian_filter(F, .5 / step) - fat * .4) * (1 - w) + (nd.gaussian_filter(F, size / step) - fat) * w).astype(np.float32)
    for ax in range(3):
        for e in (0, -1): F[(slice(None),) * ax + (e,)] = 9.
    b, h = K.drawn(F, a, step); own = K.pieces(h, len(b)); b, h = K.compact(b, h[own[h[:, 0]] == np.bincount(own[h[:, 0]]).argmax()])[:2]
    b, h = K.thinned(K.taubin(b, h, 10), h, 14000)[:2]
    v, f = sewn(v, f, b, h, lambda p: 21.5 - line(p))
    return K.taubin(v, f, 25, ease(-abs(line(v) - 21.5), -5, -1)), f  # and the seam evened out


if __name__ == '__main__':
    new = {}
    for side in ('left', 'right'):
        S = K.Side(side)
        for name, (ids, beds, line, high, deep, steep) in ENDS.items():
            v0, f0 = K.weld(*S.shape(*ids))
            v, f = seated(v0, f0, [S.solid(b, 1.) for b in beds], line, high, deep, steep, **(dict(soft=3.6, reach=20., smooth=14, end=4) if name == 'tract' else dict(soft=3.6, smooth=10, end=4) if 'biceps' in name else dict(end=4) if 'Achilles' in name else {}))
            if name == 'tract' or 'biceps' in name: v, f = evened(v, f, line, .35 if name == 'tract' else .2)
            some = lambda v, f: K.compact(v, f[(abs(line(v)) < 9)[f].any(1)])
            print(f'{side} {name}: {len(f0)} -> {len(f)} triangles, moved by up to {np.abs(K.Solid(v0, f0, 1.)(v)[0]).max():.1f} mm, edges through itself {K.crossings(*some(v0, f0))[1].sum()} -> {K.crossings(*some(v, f))[1].sum()}')
            v, f = S.back(v, f); k = ids[side == 'right']
            new[k + '|v'], new[k + '|f'] = (v / 1000).astype('<f4'), f.astype('<i4')
    np.savez_compressed(sys.argv[1], **new)
