"""V8 and the roots at the aorta: musculophrenic veins and the vessels and nerves between the ribs out of the cartilages (behind them) and out of the ribs (against their lower inner edge); every artery between the ribs starts just inside the wall of the aorta."""
from kit import *
AXIS = A(0, -95, 0)                                                                          # the middle of the chest, for what is inward


def clean(key): v, f = now(key); b = bodies(v, f); return compact(v, f[np.bincount(b)[b[f[:, 0]]] > 8])      # the source has specks of two faces beside some tubes


def tubes_of(v, f, least=60):
    """[(which points, centre line, half-widths)] of the separate tubes of a mesh"""
    b = bodies(v, f); out = []
    for u in np.unique(b[f[:, 0]]):
        w = b == u; a = compact(v, f[w[f[:, 0]]])
        if len(a[0]) >= least: L = G.centre_line(a, step=1.); L = L if L[0, 1] > L[-1, 1] else L[::-1]; out.append((w, *middle(*a, L[0], L[-1])))      # from the back to the front
    return out


def clearance(R, P, reach=9.):
    """least distance to rib, cartilage or breastbone, the way out, and whether it is cartilage"""
    d, g, soft = np.full(len(P), reach), np.zeros((len(P), 3)), np.zeros(len(P), bool)
    for s in R.S:
        a, b = R.F[s.key].box; m = np.nonzero(((P > a - reach) & (P < b + reach)).all(1))[0]
        if len(m): x, y = R.dist(s, P[m], reach); q = x < d[m]; d[m[q]], g[m[q]], soft[m[q]] = x[q], y[q], s.kind == 'cartilage' or s.part == 'sternum'
    return d, g, soft


def freed(R, P, r, others, ends, stiff=3., room=.12):
    """the line P led behind the cartilages and against the ribs; ends: {0 or -1: place}, held there"""
    inward = AXIS - P; inward[:, 2] = 0; inward = unit(inward); T = P.copy()
    for turn in range(3):
        d, g, soft = clearance(R, T); need = np.maximum(r + room - d, 0); hit = need > .15; way_ = np.where(soft[:, None], inward, unit(g + inward * .7 - A(0, 0, .5))); step = np.zeros(len(T)); i = np.nonzero(hit)[0]; open_ = i
        for t in np.arange(.4, 9, .4):                                                       # how far to go that way until it is free
            if not len(open_): break
            e, _, s2 = clearance(R, T[open_] + way_[open_] * t); ok = e > r[open_] + room; step[open_[ok]] = t; open_ = open_[~ok]
        step[open_] = need[open_]; M = way_ * step[:, None]; k = np.exp(-.5 * (np.arange(-15, 16) / 5.) ** 2); top = np.array([np.max(step[max(0, q - 4):q + 5]) for q in range(len(step))]); D = np.stack([np.convolve(np.pad(M[:, j], 15, 'edge'), k / k.sum(), 'valid') for j in range(3)], 1); T = T + D
    s = G.arc(P); soft_ = 10.
    for e, p in ends.items(): T += np.outer(1 - ease(s, 0, soft_) if e == 0 else ease(s, s[-1] - soft_, s[-1]), p - T[e])
    hold = [*([0] if 0 in ends else []), *([len(T) - 1] if -1 in ends else [])]; rules = {'cartilage': (room, 14.), 'bone': (room, 9.), 'lung': (0., .8)}
    return G.settle(T, stiff, beside(R, r, rules, others, 0, .05), hold, 14)


def behind(rect, P, gap):
    """the points of a row moved in depth until they lie `gap` mm plus a vessel's half-width behind the hind face of the rectus abdominis (which is evened out along the row)"""
    y = np.arange(-120, -224, -.5); out = np.array(P, float); got = np.full(len(P), np.nan)
    for i, p in enumerate(out): Y = np.stack([np.full(len(y), p[0]), y, np.full(len(y), p[2])], 1); d = np.min([rect.dist(s, Y, 6.)[0] for s in rect.S], 0); k = np.nonzero(d < 0)[0]; got[i] = y[k[0]] if len(k) else np.nan
    ok = np.isfinite(got); got = np.interp(np.arange(len(P)), np.nonzero(ok)[0], got[ok]); n = 5; got = np.array([got[max(0, i - n):i + n + 1].max() for i in range(len(P))]); out[:, 1] = G.soften(np.stack([got] * 3, 1), 6)[:, 0] + gap + 1.1; return out


def forward(rect, v, f, key, V, x_top=(18.2, 1024)):
    """an inferior epigastric vessel, which ran 20 to 25 mm behind the muscle, through the bowel: from its root forward to the rectus abdominis and up close behind it, into the end of the superior one, whose line on the left side is V"""
    (w, P, r), = tubes_of(v, f, least=60); P, r = (P, r) if P[0, 2] > P[-1, 2] else (P[::-1], r[::-1]); z = P[:, 2]; s = np.sign(P[0, 0]); lo = max(812, z.min() + 4); up = ease(z, lo, 866); X = P.copy(); X[:, 0] += s * (np.interp(z, [905, x_top[1]], [0, 1]) * 0 + ease(z, 950, x_top[1]) * (x_top[0] - np.interp(x_top[1], z[::-1], np.abs(P[:, 0])[::-1])))
    B = behind(rect, X, 1.); X[:, 1] = P[:, 1] * (1 - up) + B[:, 1] * up; X = np.vstack([X[:1], G.soften(X, 4)[1:-1], X[-1:]]); thin = np.interp(z, [1000, 1022], [1, .72]); low = min(int((z > lo - 1).sum()), len(z) - 3); X[low:] = P[low:]; X = blended(P[::-1], X[::-1], len(P) - low, len(P) + 40, 10)[::-1]; X = np.vstack([X[:1], G.soften(X, 3)[1:-1], X[-1:]])
    V = V[np.argsort(V[:, 2])]; e = ease(z, 998, 1018)[:, None]; X[:, :2] = X[:, :2] * (1 - e) + np.stack([s * np.interp(z, V[:, 2], V[:, 0]), np.interp(z, V[:, 2], V[:, 1])], 1) * e; X = np.vstack([X[:1], G.soften(X, 3)[1:-1], X[-1:]])
    d = np.min([rect.dist(q, X[::8], 30.)[0] for q in rect.S], 0) - r[::8] * thin[::8]; print(f'  {key}: moved forward by up to {np.linalg.norm(X - P, axis=1).max():.1f}; from its wall to the rectus, from above', np.round(d, 1)); return bend(v, P, X, r, 12., thin)


def run(W0):
    LIMIT[0] = '7a'; W = current(W0); pick = lambda s: (s.kind == 'cartilage' and 'rib-cart' in s.part) or re.search(r'-rib-\d\d', s.part) or s.part == 'sternum'; R = Room({k: s for k, s in W.items() if pick(s)}, (-150, -218, 985), (150, -5, 1365))
    moved = {}
    # V7: internal thoracic veins: the right one from inside the breastbone to behind it, and the missing left one, its mirror image as far as the first rib, then into the left brachiocephalic vein
    (_, P, r), = tubes_of(*now('FJ1993')); arts = [tubes_of(*now(k))[0][1:] for k in ('FJ1937', 'FJ1972')]; X = freed(R, P, r, arts[:1], {0: P[0], -1: P[-1]}); moved['FJ1993'] = P, X; each('7a', 'FJ1993', lambda v, f: (bend(v, P, X, r, 12.), f)); print('  right internal thoracic vein, least room to the breastbone before and after', (clearance(R, P)[0] - r).min().round(1), (clearance(R, X)[0] - r).min().round(1))
    K = Room({k: s for k, s in W.items() if s.kind in ('bone', 'artery', 'nerve', 'cartilage') or s.part in ('thyroid', 'trachea')}, (0, -215, 1170), (45, -100, 1350)); m = flip(X[X[:, 2] < 1303]); T = way([(16.6, -121.6, 1331.6), (18, -122.4, 1329.6), (21, -124, 1325), (22.6, -126, 1319), (22, -130.4, 1311.5), *m[::6], m[-1]]); a = G.arc(T); rl = np.interp(a, [0, 25, a[-1]], [1.45, 1.35, 1.3]); hold = [0, 1, 2, len(T) - 1]
    L = G.settle(T, 4., beside(K, rl, {'nerve': (.2, 5.)}, arts[1:], 3, .3), hold, 20); K.report('left internal thoracic vein', L, rl, .2); moved['left'] = flip(P), L; q = [s for s in W.values() if s.part == 'superior-vena-cava']; print('  its upper end lies in the left brachiocephalic vein by', max(float(-Room({s.key: s}, (0, -140, 1300), (40, -100, 1360)).dist(s, L[:1], 9.)[0][0].round(1)) for s in q)); new('7a', 'chest-wall-veins~internal-thoracic', 'left-chest-wall-veins', 'vein', *drawn(L, rl, 10))
    # V25, V22: the superior epigastric vessels keep close behind the rectus abdominis, in its sheath, down to where the inferior ones meet them
    rect = Room({k: s for k, s in W.items() if s.part.endswith('-rectus-abdominis')}, (-60, -225, 830), (60, -120, 1190)); (_, Q, q), = tubes_of(*now('FJ1971')); Q, q = (Q, q) if Q[0, 2] > Q[-1, 2] else (Q[::-1], q[::-1]); i = int(np.abs(Q[:, 2] - 1112).argmin())
    a = np.array([(9.7, 0, 1104), (9.8, 0, 1092), (10.6, 0, 1078), (12.4, 0, 1064), (15, 0, 1050), (18.2, 0, 1036), (21.2, 0, 1024.6), (22.4, 0, 1020)]); a = way(a); a = behind(rect, a, 1.1); E = way([Q[i - 6], Q[i - 3], Q[i], *a[4::6], a[-1]]); E = E[G.nearest(E, Q[i])[0]:]; g = G.arc(E); thin = np.interp(g, [0, 25, g[-1] - 8, g[-1] - 5, g[-1]], [q[i], 1.05, .95, .9, .5])
    pair('7a', 'FJ1971 FJ1936', '$-chest-wall-arteries', 'artery', lambda v, f: run_on(v, f, E, thin)); d = np.array([rect.dist(s, E[::4], 20.)[0] for s in rect.S]).min(0) - thin[::4]; print('  superior epigastric artery, from its wall to the rectus', np.round(d, 1))
    # the veins on the inner side of the arteries, new; the inferior epigastric veins, which lay in the bowel, are brought forward to the muscle and meet them there
    B = Room({k: s for k, s in W.items() if s.kind in ('bone', 'cartilage', 'nerve') or s.part == 'sternum' or s.part.endswith('rectus-abdominis')}, (0, -225, 1010), (45, -160, 1200)); a = behind(rect, way([(7.6, 0, 1104), (7.2, 0, 1090), (7.4, 0, 1078), (8.8, 0, 1064), (11.2, 0, 1050), (14.2, 0, 1036), (17.2, 0, 1024.6), (18.4, 0, 1020)]), 1.1)
    T = way([L[-1] + (0, 0, 4), L[-1], (10.4, -198.4, 1181), (9.8, -199.6, 1172), (9.6, -200.4, 1160), (8.8, -201, 1143), (8.2, -201.6, 1125), *a[4::6], a[-1]]); g = G.arc(T); rv = np.interp(g, [0, 8, g[-1] - 45, g[-1] - 8, g[-1] - 5, g[-1]], [1.2, 1.05, .9, .9, .85, .5])
    A2 = np.vstack([Q[:i], E]), np.r_[q[:i], thin]; V = G.settle(T, 5., beside(B, rv, {'muscle': (.6, 2.)}, [A2], 8, .3), [0, 1, *range(len(T) - 14, len(T), 3), len(T) - 1], 20); B.report('superior epigastric vein', V, rv, .1); new('7a', 'chest-wall-veins~superior-epigastric', '$-chest-wall-veins', 'vein', *drawn(V, rv, 9))
    for key in ('FJ3512', 'FJ3605'): each('7a', key, lambda v, f: (forward(rect, v, f, key, V), f))
    LIMIT[0] = '7b'; [unfolded('7b', key, 12) for key in ('FJ3512', 'FJ3605')]; LIMIT[0] = '7a'
    # musculophrenic veins, clear of their arteries
    for key, art in (('FJ1988', 'FJ1979'), ('FJ1996', 'FJ1969')):
        (w, P, r), = tubes_of(*now(key)); (_, Q, q), = tubes_of(*now(art)); X = freed(R, P, r, [(Q, q)], {0: P[0], -1: P[-1]}); moved[key] = P, X; d = clearance(R, X)[0] - r; print(key, 'least room to cartilage or rib, before and after', (clearance(R, P)[0] - r).min().round(1), d.min().round(1)); each('7a', key, lambda v, f: (bend(v, P, X, r, 12.), f))
    lines = {}; aorta = [Room({k: s}, (-40, -130, 1000), (45, -40, 1330)) for k, s in W.items() if s.part in ('aorta', 'aorta-of-the-chest')]; aorta = [(q, q.S[0]) for q in aorta if q.S]
    def wall(p):
        best = min(((*q.dist(s, p[None], 25.), s) for q, s in aorta), key=lambda c: c[0][0]); return best[0][0], best[1][0]
    order = [('nerves:left-intercostal-nerves', 'n'), ('nerves:right-intercostal-nerves', 'n'), ('FJ1961', 'a'), ('FJ1975', 'a'), ('FJ1977', 'a'), ('FJ1967', 'a'), ('FJ1985', 'v'), ('FJ1994', 'v')]
    for key, what in order: LIMIT[0] = '7b'; lines[key] = tubes_of(*clean(key))
    done = [(P, r) for key, what in order if what == 'n' for _, P, r in lines[key]]; tell = []
    for key, what in order:
        v, f = clean(key); out = v.copy()
        for w, P, r in lines[key]:
            d = clearance(R, P)[0] - r; ends = {}
            if what == 'n' and d.min() > -.5: continue
            if what == 'a':
                for e in (0, -1):
                    x, g = wall(P[e])
                    if -.5 < x < 9 and abs(P[e, 0]) < 30 and P[e, 1] > -130: ends[e] = P[e] + g * (-.8 - x); tell.append((key, P[e].round(0).astype(int).tolist(), 'to the wall before', round(float(x), 1), 'after', round(float(wall(ends[e])[0]), 1)))
            for e in (0, -1):
                if e in ends: continue
                ends[e] = P[e]
                for a, b in moved.values():
                    k = cKDTree(a).query(P[e])
                    if k[0] < 3.2: ends[e] = b[cKDTree(b).query(P[e] + (b[min(k[1], len(b) - 1)] - a[k[1]] if len(a) == len(b) else 0))[1]]
            near = [q for q in done if q[0] is not P and np.abs(q[0].mean(0) - P.mean(0)).max() < 45]; X = freed(R, P, r, near, ends); done = [q for q in done if q[0] is not P] + [(X, r)]; out[w] = bend(v[w], P, X, r, 12.); d2 = clearance(R, X)[0] - r; print(f'   {key} {P[len(P) // 2].round(0)} least room before {d.min():.1f} (deeper than 0.5: {(d < -.5).sum()} mm) after {d2.min():.1f} ({(d2 < -.5).sum()} mm), moved {np.linalg.norm(X - P, axis=1).max():.1f}')
        each('7b', key, lambda _, g: (out, f))
    [print('  ', *t) for t in tell]


if __name__ == '__main__': run(world())
