"""V20: the right ascending lumbar vein and the lower part of the azygos vein out of the vertebrae, into the narrow space between them and the inferior vena cava; the small veins that open into them come along."""
from kit import *
from s_ribs import tubes_of, clean
LINE = {}                                                                                  # for check.py: the new lines


def out_of_spine(stage, W0, keys, ends=0):
    """the parts of the vessels between the ribs that run through vertebrae and discs are led over them; ends: how far the last places may leave what they lie in"""
    LIMIT[0] = stage; W = current(W0); lo, hi = (-60, -125, 1030), (60, -15, 1320); R = Room({k: s for k, s in W.items() if s.key not in keys and s.kind in ('bone', 'cartilage', 'nerve', 'artery', 'vein', 'lymph')}, lo, hi); moved = []; rules = {'bone': (.12, 18.), 'cartilage': (.12, 18.), 'nerve': (0, 3.), 'aorta': None, 'aorta-of-the-chest': None, 'azygos-veins': None, 'vein': (0, 2.), 'artery': (0, 2.), 'lymph': (0, 1.)}
    spine = [q for q in R.S if 'vertebra' in q.part or 'disc' in q.part]; deep = lambda P, r: float((np.min([R.dist(q, P, 9.)[0] for q in spine], 0) - r).min())
    for key in keys:
        v, f = clean(key); out = v.copy()
        for w, P, r in tubes_of(v, f):
            if ((P < A(*lo) + 14) | (P > A(*hi) - 3)).any(1).all() or deep(P, r) > -.4: continue
            on = np.nonzero(np.abs(P[:, 0]) < 45)[0]; held = [i for i in range(len(P)) if i < on[0] or i > on[-1]] + [0, len(P) - 1]; near = beside(R, r, rules, [], 0, .05); keepers = np.zeros(len(P), bool); keepers[held] = 1
            def push(Q): c = near(Q); m = ~keepers[c[0]]; return tuple(x[m] for x in c)
            Q = G.settle(P, 3., push, held, 24); out[w] = bend(v[w], P, Q, r, 30.); moved.append((P, Q, r)); print('   ', key, P[len(P) // 2].round(0), 'deepest in a vertebra or disc', round(deep(P, r), 1), '->', round(deep(Q, r), 1), 'moved', np.linalg.norm(Q - P, axis=1).max().round(1))
        each(stage, key, lambda _, g: (out, f))
    return moved


def run(W0):
    out_of_spine('8a', W0, ('FJ1961', 'FJ1967'))
    M = out_of_spine('8b', W0, ('FJ1981',)); LIMIT[0] = '8b'
    for key in ('FJ1985', 'FJ3434'):                                                       # what opens into the accessory hemiazygos vein comes along
        v, f = clean(key); w = v.copy()
        for P, Q, r in M: w = bend(w, P, Q, r, 8.)
        each('8b', key, lambda _, g: (w, f))
    veins(W0); out_of_spine('8d', W0, ('FJ1994',)); LIMIT[0] = '8e'
    for key in ('FJ1961', 'FJ1985', 'FJ1994', 'FJ3416'): unfolded('8e', key)
    arch(W0); beside_aorta(W0)


def arch(W0):
    """the arch of the azygos vein, which ran through the right main bronchus and the right pulmonary artery, over the root of the right lung to the back of the superior vena cava"""
    LIMIT[0] = '8f'; W = current(W0); v, f = now('FJ3416'); w, P, r = max(tubes_of(v, f, least=60), key=lambda t: len(t[1])); P, r = (P, r) if P[0, 2] < P[-1, 2] else (P[::-1], r[::-1]); i = int(np.nonzero(P[:, 2] < 1263)[0][-1])
    X = way([P[i - 6], P[i - 3], P[i], (-11.6, -64.8, 1273), (-13.4, -66.2, 1282), (-16.2, -70, 1293), (-17.2, -76, 1301), (-16.6, -82, 1304.5), (-15.9, -88, 1302), (-17, -94, 1298), (-17, -100, 1296), (-17, -106, 1295), (-17, -109.4, 1295)], .8); X = X[G.nearest(X, P[i])[0]:]; rr = np.interp(G.arc(X), [0, 10], [r[i], 3.])
    R = Room(W, (-45, -130, 1250), (10, -50, 1325), skip=('FJ3416', 'FJ1991', 'FJ1994')); rules = {'lymph': (0, 1.), 'lung': (-2.5, 3.), 'muscle': None, 'superior-vena-cava': None, 'vena-cava-of-the-chest': None}; X = G.settle(X, 5., beside(R, rr, rules, [], 3, .2), [0, 1, 2, len(X) - 2, len(X) - 1], 24); R.report('arch of the azygos vein before', P[i:], r[i:], .3, rules); R.report('  now', X, rr, .2, rules)
    each('8f', 'FJ3416', lambda v, f: run_on(v, f, X, rr, 6, 16)); O = P[i:-1]; N = X[np.linspace(0, len(X) - 1, len(O)).round().astype(int)]; each('8f', 'FJ1991', lambda v, f: (bend(v, O, N, r[i:-1], 25.), f))


def beside_aorta(W0):
    """the accessory hemiazygos vein out of the wall of the aorta, back on to the side of the vertebrae; what opens into it comes along"""
    LIMIT[0] = '8g'; W = current(W0); R = Room({k: s for k, s in W.items() if s.key != 'FJ1981' and (s.kind in ('bone', 'cartilage', 'nerve') or s.part in ('aorta', 'aorta-of-the-chest', 'thoracic-duct', 'rib-arteries', 'anterior-longitudinal-ligament', 'supraspinous-ligament'))}, (-15, -110, 1150), (45, -20, 1320)); rules = {'bone': (.1, 18.), 'cartilage': (.1, 18.), 'artery': (.1, 18.), 'rib-arteries': (0, 1.5), 'nerve': (0, 3.), 'lymph': (0, 1.), 'tendon': (0, 1.)}; v, f = now('FJ1981'); out = v.copy(); M = []
    for w, P, r in tubes_of(v, f):
        near = np.min([R.dist(s, P, 9.)[0] for s in R.S if s.part.startswith('aorta')], 0) - r
        if near.min() > -.3: continue
        Q = G.settle(P + np.outer(G.soften(np.stack([np.clip(-near, 0, 4)] * 3, 1), 6)[:, 0], (.7, .7, 0)), 4., beside(R, r, rules, [], 0, .05), [0, len(P) - 1], 24); least = np.min([R.dist(s, Q, 9.)[0] for s in R.S if s.kind in ('bone', 'cartilage') or s.part.startswith('aorta')], 0) - r; g = np.clip(1 + least / r, .5, 1); g = np.array([g[max(0, i - 3):i + 4].min() for i in range(len(g))]); g = G.soften(np.stack([g] * 3, 1), 4)[:, 0]; out[w] = bend(v[w], P, Q, r, 30., g); M.append((P, Q, r)); print('    thinned to', g.min().round(2), 'where it passes between the aorta and the vertebra'); R.report(f'left azygos vein at {P[len(P) // 2].round()} before', P, r, .3, rules); R.report('  now', Q, r * g, .3, rules)
    each('8g', 'FJ1981', lambda *_: (out, f))
    for key in ('FJ1985', 'FJ3434'):
        v, f = now(key); w = v.copy()
        for P, Q, r in M: w = bend(w, P, Q, r, 8.)
        each('8g', key, lambda *_: (w, f))
    LIMIT[0] = '8h'; [unfolded('8h', key) for key in ('FJ1981', 'FJ1985', 'FJ1991')]


def veins(W0):
    LIMIT[0] = '8c'; W = current(W0); lo, hi = (-45, -130, 985), (15, -35, 1285); own = [s for s in W.values() if s.part in ('azygos-veins', 'right-chest-wall-veins') and s.key != 'FJ1996' and s.key != 'FJ1993']; Z = {}
    for k in ('FJ3416', 'FJ3493'): (_, P, r), = [t for t in tubes_of(*W[k].vf, least=200)][:1]; Z[k] = (P, r) if P[0, 2] < P[-1, 2] else (P[::-1], r[::-1])      # both upwards
    a, ra = Z['FJ3416']; b, rb = Z['FJ3493']; R = Room(W, lo, hi, skip=[s.key for s in own]); rules = {'bone': (.25, 18.), 'cartilage': (.25, 16.), 'muscle': (0, .3), 'diaphragm': (0, .25), 'tendon': (.1, 5.), 'liver': (0, 1.), 'lymph': (0, 1.), 'thoracic-duct': (.1, 3.)}
    # ascending lumbar vein: free from its middle upwards; narrower where it runs between bone, renal artery and vena cava
    free = b[:, 2] > 996; s = G.arc(b); i0 = int(np.argmax(free)); g = np.interp(b[:, 2], [998, 1022, 1062, 1079], [1, .58, .58, .7]); out = A(-.55, -.84, 0); z = b[:, 2]
    C = way([b[np.abs(z - 1008).argmin()], (-21.4, -104.6, 1017), (-20.2, -100.6, 1026), (-21.4, -99.9, 1034), (-20, -102.3, 1042), (-17.6, -102.8, 1050), (-15.4, -102.6, 1064), (-13.6, -101.3, 1079)]); T = b.copy(); m = z > 1008; T[m] = np.stack([np.interp(z[m], C[:, 2], C[:, j]) for j in range(3)], 1); T = G.soften(T, 3)      # behind the right renal artery, beside the vertebrae
    X = G.settle(T, 6., beside(R, rb * g, rules, [], i0, .2), [*range(i0)], 24); R.report('ascending lumbar vein', b, rb, .5); R.report('  now', X, rb * g, .3)
    # azygos vein: up to the tenth thoracic vertebra
    k1 = int(np.nonzero(a[:, 2] < 1262)[0][-1]); T = a + out * np.interp(a[:, 2], [1074, 1094, 1110, 1140, 1168, 1206], [5.5, 5.5, 4.2, 1.6, 1.4, 0])[:, None]; j = np.nonzero(a[:, 2] < X[-1, 2] + .5)[0]
    D = X - b; e = np.clip((a[:, 2] - X[-1, 2] + 2) / 22, 0, 1); q = np.array([G.nearest(b, x)[0] for x in a]); T = np.where((a[:, 2] < X[-1, 2] + 20)[:, None], (a + D[q]) * (1 - ease(e, 0, 1))[:, None] + T * ease(e, 0, 1)[:, None], T)      # both ends lie in one another, as before: they move alike
    near = beside(R, ra * .95, rules, [], 0, .2)
    def held(P): c = near(P); m = c[0] < k1; return tuple(x[m] for x in c)
    Y = G.settle(T, 4., held, [*range(len(j)), *range(k1, len(T))], 24); R.report('azygos vein', a, ra, .5); R.report('  now', Y, ra, .3)
    ga = np.interp(Y[:, 2], [X[-1, 2] - 4, X[-1, 2] + 8, X[-1, 2] + 45], [.74, .78, 1]); LINE.update(azygos=(Y, ra * ga), lumbar=(X, rb * g))
    def along(v):                                                                           # what lies at the veins goes with them
        x = bend(v, b, X, rb, 9.); y = bend(v, a, Y, ra, 9.); d = [np.sqrt(cKDTree(L).query(v)[0]) + .05 for L in (b, a)]; w = (d[0] / (d[0] + d[1]))[:, None] ** 2; w = w / (w + (1 - w)); return x * (1 - w) + y * w
    each('8c', 'FJ3493', lambda v, f: (bend(v, b, X, rb, 60., g), f)); each('8c', 'FJ3416', lambda v, f: (bend(v, a, Y, ra, 60., ga), f))
    # the last lumbar vein and the first of the right side reached them through the bone: their ends are led to the new places
    for key, keepaway in (('FJ1995', 11.), ('FJ3635', 12.)):
        v, f = now(key); L = []
        for w, P, r in tubes_of(v, f, least=30):
            P, r = (P, r) if P[0, 0] < P[-1, 0] else (P[::-1], r[::-1]); V, q = (X, rb * g) if key == 'FJ3635' else (np.vstack([X, Y]), np.r_[rb * g, ra]); d = cKDTree(V).query(P[-1])[0]
            if d > 1.5:
                s = G.arc(P); e = P[s < s[-1] - keepaway]; c = V[cKDTree(V[:, 2:]).query([P[-1, 2] + .5])[1]]; mid = e[-1] * .45 + c * .55 + A(-1.6, 0, 0); T = np.vstack([e[:-1], way([e[-1], mid, c + unit(mid - c) * .4])]); r = np.interp(G.arc(T), s, r); T = G.settle(T, 4., beside(R, r, {**rules, 'muscle': (0, .2)}, [], 0, .1), [*range(len(e)), len(T) - 1], 16); R.report(f'  {key} led to its vein', T, r, .3); P = T
            L.append((P, r, 9, 'round', 'round'))
        redraw('8c', key, L)
    for q in own:
        if q.key in ('FJ1995', 'FJ3635') or q.key in Z or not ((q.lo < A(0, -60, 1262)) & (q.hi > A(-30, -115, 990))).all(): continue
        v, f = now(q.key); w = along(v); m = np.linalg.norm(w - v, axis=1)
        if m.max() < .05: continue
        t = [cKDTree(now(k)[0]).query(v)[0].min() for k in Z]; each('8c', q.key, lambda v, f: (w, f)); LIMIT[0] = '8d'; u = [cKDTree(now(k)[0]).query(w)[0].min() for k in Z]; LIMIT[0] = '8c'; print('      least distance of its points to the two veins before', np.round(t, 2), 'after', np.round(u, 2))


if __name__ == '__main__': run(world())
