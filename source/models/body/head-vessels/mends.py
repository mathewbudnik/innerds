"""What this piece bends or moves out of the way of its new vessels, because it was laid round the old ones, which ran elsewhere: the vagus nerves with the superior laryngeal nerves, lymph nodes of the neck and
the vessels between them, the arch of the thoracic duct, and a loop of the superficial cervical arteries. build.py calls write(); the result is reshaped.npz, which models/body/prepare.py reads."""
import os
from routes import *
HERE = os.path.dirname(os.path.abspath(__file__))


def loose(v, f):
    """the separate bodies of a mesh: the numbers of their points"""
    l = connected_components(coo_matrix((np.ones(len(f) * 2), (f[:, [0, 1]].ravel(), f[:, [1, 2]].ravel())), (len(v),) * 2), directed=False)[1]; return [np.nonzero(l == k)[0] for k in dict.fromkeys(l.tolist())]


def rings(x, n=5):
    """the rings of a tube of n sides (its last two points close it): their points, middles and half-widths"""
    q = x[:-2].reshape(-1, n, 3); c = q.mean(1); return list(q), c, np.linalg.norm(q - c[:, None], axis=2).mean(1) / (2 * np.pi / n / np.sin(2 * np.pi / n)) ** .5


def along(v, places, n=5): return [v.ring(u, n) for u in places]


def tube(R):
    """a closed tube through a row of rings"""
    R = [R[0]] + R[1:]; n = len(R[0])
    for i in range(1, len(R)): a, b = R[i - 1] - R[i - 1].mean(0), R[i] - R[i].mean(0); R[i] = np.roll(R[i], -min(range(n), key=lambda o: ((np.roll(b, -o, 0) - a) ** 2).sum()), 0)
    m = len(R); k = np.arange(n); j = (k + 1) % n; v = np.vstack(R + [R[0].mean(0)[None], R[-1].mean(0)[None]]); f = [np.stack([i * n + k, i * n + j, (i + 1) * n + j], 1) for i in range(m - 1)] + [np.stack([i * n + k, (i + 1) * n + j, (i + 1) * n + k], 1) for i in range(m - 1)]
    f = np.vstack(f + [np.stack([j, k, np.full(n, m * n)], 1), np.stack([(m - 1) * n + k, (m - 1) * n + j, np.full(n, m * n + 1)], 1)]); return (v, f) if volume(v, f) > 0 else (v, f[:, ::-1])


def swap(v, f, new):
    """a mesh in which some of its separate bodies, {number in loose(): (points, triangles)}, are replaced"""
    V, F, n = [], [], 0
    for i, c in enumerate(loose(v, f)):
        if i in new: p, t = new[i]
        else: at = np.full(len(v), -1); at[c] = np.arange(len(c)); p, t = v[c], at[f[np.isin(f[:, 0], c)]]
        V.append(p); F.append(t + n); n += len(p)
    return np.vstack(V), np.vstack(F)


def vagus(S, Z, v, f):
    """the trunk from beneath the base of the skull to the root of the neck, behind and between the carotid artery and the jugular vein; the superior laryngeal nerve from its lower ganglion, behind the internal carotid artery and down the side of the throat; the outer branch of that nerve"""
    B = loose(v, f); left = Z.s > 0; q, c, r = rings(v[B[0]]); i = 3; j = next(k for k in range(i, len(c)) if c[k, 2] < (1356 if left else 1353))
    low = [(26.2, -99.4, 1370), (26.2, -102.4, 1366), (26.3, -105.4, 1361.6)] if left else [(25.6, -99.2, 1370), (25.4, -102.2, 1366), (24.6, -104.8, 1361.4)]
    P, R = Z.lay('vagus', [*Z.X(c[i - 1])[None], (26.2, -81.6, 1493), (26.4, -84.6, 1487), (26, -85.8, 1480), (25.6, -86, 1474), (25.8, -86.1, 1468), (25.6, -87, 1462), (25.6, -87.7, 1456), (25.7, -88.5, 1450), (26, -89.1, 1444), (26.1, -89.6, 1438), (25.9, -89.8, 1432), (26, -89.5, 1426), (26.5, -89.8, 1420), (26.6, -90.2, 1414), (26.6, -90.9, 1408), (27, -91.1, 1402), (27.2, -91.7, 1396), (27.1, -91.7, 1390), (26.7, -92.6, 1384), (26.4, -94.2, 1378), (26.4, -96.3, 1374), *low, *Z.X(c[j])[None]],
        {0: 1., 1: 1.3, 2: 1.05, 3: 1.6, 4: 1.6, 5: 1.05, 7: .95, 22: r[j]}, stiff=4, hold=[0, len(low) + 22], step=1.)
    V = S.laid[f'{Z.sd} vagus']; new = {0: tube(q[:i] + along(V, np.linspace(0, V.L, 36)[1:-1]) + q[j:])}
    Z.lay('superior laryngeal', [Z.near('vagus', (25.6, -86, 1475)), (23.6, -87, 1471.4), (21.8, -89.6, 1466.6), (21.4, -92.4, 1461.4), (22.2, -95, 1455.6), (22.6, -97.4, 1450), (21.8, -99.8, 1444), (20.6, -102, 1438), (18.8, -103.8, 1434), (17.4, -105.4, 1430.8), (16.2, -106.4, 1428.6)], {0: .8, 2: .65, 3: .55, 10: .4}, parent='vagus', stiff=2, hold=[0, 10], skip={'constrictor|membrane|palatoph|stylophar': (0, .2)})
    _, e, _ = rings(v[B[3]]); Z.lay('outer branch', [Z.near('superior laryngeal', (22.6, -97.4, 1450)), (21.4, -98.6, 1445.4), (19.6, -99.4, 1439), (18.6, -99.6, 1432), (18.4, -99.8, 1426), (18.8, -101.2, 1420), (18, -102.2, 1414), (16.4, -102.6, 1408), (14.9, -102.8, 1402), *Z.X(e[-1])[None]], {0: .5, 9: .3}, parent='superior laryngeal', stiff=3, hold=[0, 9], skip={'constrictor|membrane|palatoph|stylophar|sternothyroid|cricothyroid|thyroid cartilage': (0, .2)})
    for k, name, n in ((2, 'superior laryngeal', 13), (3, 'outer branch', 13)): V = S.laid[f'{Z.sd} {name}']; new[k] = tube(along(V, np.linspace(0, V.L, n)))
    return swap(v, f, new)


def duct(S, v, f):
    """the arch of the thoracic duct: behind the carotid artery, the vagus nerve and the jugular vein, in front of the vertebral artery; its two ends keep their old places"""
    q, c, r = rings(v[loose(v, f)[0]], 8); top = int(c[:, 2].argmax()); i, j = int(np.nonzero(c[:top, 2] < 1359)[0][-1]), top + int(np.nonzero(c[top:, 2] < 1359)[0][0])
    S.course('thoracic duct', [c[i - 1], c[i], (22.2, -96.2, 1362.6), (23.4, -96, 1365.6), (25.8, -96.4, 1367.6), (28.8, -98, 1367.9), (31.4, -100.8, 1366.4), (32.4, -104, 1363.4), (31.8, -107.4, 1360.4), c[j], c[j + 1]], 1.25, stiff=4, hold=[0, 1, 9, 10], skip={'duct': None}, step=1.)
    V = S.laid['thoracic duct']; return swap(v, f, {0: tube(q[:i] + along(V, np.linspace(0, V.L, 16)[1:-1], 8) + q[j + 2:])})


def nodes(S, sd, v, f):
    """every node that a new vessel, nerve or duct runs through moves, whole, to the nearest free place; the lymph vessels between the nodes follow them, round the great vessels"""
    B = loose(v, f); knot = [i for i, c in enumerate(B) if len(c) in (56, 72)]; mid = {i: v[B[i]].mean(0) for i in knot}; size = {i: np.linalg.norm(v[B[i]] - mid[i], axis=1).mean() for i in knot}; shift = {i: np.zeros(3) for i in knot}; new = {}
    met = lambda x: [w for w in S.laid.values() if (w.lo < x.max(0)).all() and (w.hi > x.min(0)).all()]
    def deep(x, near, i):
        """how far, at most, the points x lie inside anything, and the way out"""
        C = [(d.max(), g[d.argmax()]) for _, d, g, _, _ in near.touching(x, 0.)]
        for w in met(x): d, g, _ = w.near(x); k = d.argmin(); C.append((.3 - d[k], g[k]))
        for j in knot:
            e = x.mean(0) - mid[j] - shift[j]; L = np.linalg.norm(e)
            if j != i and L < 12: C.append((size[i] + size[j] + .4 - L, e / max(L, 1e-6)))
        return max(C, key=lambda c: c[0], default=(-1., np.zeros(3)))
    def into(x, r): return max([(r - w.near(x)[0]).max() for w in met(x)] + [(r - k(x, 9.)[0]).max() for k in S.shapes if k.src == 'made' and (k.box[0] < x.max(0)).all() and (k.box[1] > x.min(0)).all()], default=-1.)      # how deep a line of half-width r runs into a vessel
    for i in knot:
        x = v[B[i]]
        if max([-w.near(x)[0].min() for w in met(x)], default=-1) < .3: continue
        near = Scene.__new__(Scene); near.shapes = [k for k in S.shapes if (k.box[0] < x.max(0) + 9).all() and (k.box[1] > x.min(0) - 9).all()]; best = (1e9,)
        for o in np.stack(np.meshgrid(*[(-3.5, 0, 3.5)] * 3), -1).reshape(-1, 3):
            for _ in range(24):
                d, g = deep(x + o, near, i)
                if d < .05 or np.linalg.norm(o) > 11: break
                o = o + g * d * .8
            best = min(best, (max(d, 0) * 4 + np.linalg.norm(o) * .25, tuple(o), max(d, 0)))
        shift[i] = np.array(best[1]); at = np.full(len(v), -1); at[B[i]] = np.arange(len(x)); new[i] = x + shift[i], at[f[np.isin(f[:, 0], B[i])]]; print(f'  {sd} node at {mid[i].round(0).tolist()} moves {np.linalg.norm(shift[i]):.1f} mm by {shift[i].round(1).tolist()}, {best[2]:.1f} mm still in something')
    chains = {}
    for i in sorted((i for i in range(len(B)) if i not in knot), key=lambda i: -len(B[i])):              # the long vessels first; a short one runs from one of these to a node
        q, c, r = rings(v[B[i]]); ends = v[B[i]][-2:]; c = np.vstack([ends[:1], c[1:-1], ends[1:]]); move = []
        for e in ends:
            j = min(knot, key=lambda j: np.linalg.norm(mid[j] - e)); k = min(chains, key=lambda k: np.linalg.norm(chains[k][0] - e, axis=1).min(), default=None); d = np.linalg.norm(chains[k][0] - e, axis=1) if k is not None else np.array([99.])
            if np.linalg.norm(mid[j] - e) < min(6, d.min() + 1): move.append(shift[j])
            elif d.min() < 3: x = chains[k][2]; move.append(x[nearest(x, e + chains[k][1][d.argmin()])[0]] - e)            # stays on the vessel that it springs from
            else: move.append(np.zeros(3))
        u = arc(c) / arc(c)[-1]; p = c + move[0] * (1 - u[:, None]) + move[1] * u[:, None]; g, d = nearest(p, (26.4, -99.2, 1373.7)); p = p + np.outer(np.exp(-((arc(p) - arc(p)[g]) / 7) ** 2) * (d < 2), (-4, -3, 0)); x = resample(p, .8); hit = into(x, r.mean() + .2)
        if np.abs(move).max() < .05 and hit < .2: chains[i] = c, 0 * c, x; continue
        best = 9., None
        for k, o in ((1., 0), (.5, 0), (.3, 0), (1., (5, 0, 0)), (1., (-5, 0, 0)), (1., (0, 5, 0)), (1., (0, -5, 0))):      # the harder the vessels press, the less it runs into them; if it still does, it goes round their other side
            if best[0] < .1: break
            S.course(f'{sd} lymph {i}', p + np.outer(np.sin(np.pi * u), o), list(zip(u, r)), stiff=2.5, hold=[0, len(p) - 1], skip={'lymph': None}, step=1., keep=k); V = S.laid.pop(f'{sd} lymph {i}'); best = min(best, (into(V.p, V.r), V), key=lambda b: b[0])
        V = best[1]; at = np.linspace(0, V.L, max(len(c), int(V.L / (3.5 if len(c) > 5 else 1.5)))); new[i] = tube(along(V, at)); g = V.at(u * V.L, V.p); chains[i] = c, g - c, V.p; print(f'  {sd} lymph vessel of {V.L:.0f} mm moves up to {np.linalg.norm(g - c, axis=1).max():.1f} mm, {max(best[0], 0):.1f} mm in a vessel')
    return swap(v, f, new)


def write(S, trees, loop, made):
    """made: the finished meshes, which are wider at the forks than the lines of the vessels tell; loop: the left superficial cervical artery on its own line, which leaves out the narrow loop that ran round the outer side of the external jugular vein; the right one is its mirror image in the source too"""
    S.laid = {n: v for t in trees.values() for n, v in t.V.items()}; N = pieces(False); out = {}
    def put(piece, part, make):
        v, f = out[f'{piece}:{part}'] = make(*N[piece, part]); S.shapes = [k for k in S.shapes if k.name != part] + [Shape(part, np.array([v.min(0), v.max(0)]), lambda: (v, f), piece)]
    put('organs', 'thoracic-duct', lambda v, f: duct(S, v, f)); S.laid.pop('thoracic duct')
    for sd in SIDE: put('nerves', f'{sd}-vagus-nerve', lambda v, f: vagus(S, Side(S, sd), v, f))
    S.shapes = S.shapes + [Shape(k + ' vein', np.array([v.min(0), v.max(0)]), lambda v=v, f=f: (v, f), 'made') for k, (v, f, _) in made.items()]      # (vein: so that body.py takes them all for vessels)
    for sd in SIDE: out[f'organs:{sd}-neck-lymph-nodes'] = nodes(S, sd, *N['organs', f'{sd}-neck-lymph-nodes'])
    p, r = loop; V = Vessel('', '', np.vstack([[(60, -96, 1360)], p, [(53.2, -83, 1399.8), (52.4, -81.9, 1401.5), (51.6, -80.8, 1403)]]), np.r_[r[0], r, .3, .3, .25], 8); t = tube(along(V, np.linspace(0, V.L, 40), 8)); out |= {'FJ2256': t, 'FJ2308': (t[0] * [-1, 1, 1], t[1][:, ::-1])}
    np.savez_compressed(HERE + '/reshaped.npz', **{f'{k}|{a}': x for k, (v, f) in out.items() for a, x in (('v', (v / 1000).astype(np.float32)), ('f', f.astype(np.int32)))})
