"""What the second check of the finished files still found: forks and ends that did not flow together (behind the knee, at the ankle, in the calf), the epigastric vessels, creases under the clavicle, and three small veins and an artery at the ribs and in front of the aorta."""
from kit import *
from s_ribs import forward, tubes_of
from s_joins import spliced
from s_knee import led, twin, SOFT


def upward(P, r): return (P, r) if P[0, 2] < P[-1, 2] else (P[::-1], r[::-1])


def popliteal(W0):
    """the popliteal artery takes over from the femoral one in one curve and one even taper, and sinks at its lower end into the two arteries that go on from it"""
    LIMIT[0] = 'a1'; W = current(W0); (_, P, r), = tubes_of(*now('FJ2086'), least=60); P, r = upward(P, r); P, r = P[3:-3], r[3:-3]; k = (P[:, 2] > 309) & (P[:, 2] < 449) | (P[:, 1] > -60) & (P[:, 2] > 325) & (P[:, 2] < 449); o, q = P[k], r[k]
    T = way([(87.5, -57, 283.5), (88.6, -59.2, 291), (89.8, -62.8, 298), (91, -66.9, 304.5), *o[2:-2:4], o[-1], (67.2, -78.1, 456.4), (65, -82.3, 461.6), (63.1, -86.2, 467), (61.75, -89.5, 472.2), (60.6, -91.3, 476.4), (59.2, -93.4, 481.4)], .8); T = np.vstack([T[:1], G.soften(T, 3)[1:-1], T[-1:]])
    n = len(T); g = G.arc(T); up = g[-1] - g; rr = np.interp(np.arange(n), [int(np.linalg.norm(T - x, axis=1).argmin()) for x in o[::3]], q[::3]); mid = T[:, 2] > 400; z = T[:, 2]; rr = np.where(mid, np.interp(z, [432, 442, 452, 462, 467.5, 471, 475.6, 478, 480, 481.4], [np.interp(432, z[mid], rr[mid]), 3.95, 4.3, 4.7, 5.1, 5.55, 5.6, 5.5, 5.35, 4.9]), rr); rr = np.where((z < 305) & ~mid, np.interp(z, [283.5, 287, 290, 294, 305], [1.8, 2.9, 3.35, 3.55, 3.6]), rr); rr = np.r_[rr[:1], G.soften(np.repeat(rr[:, None], 3, 1), 3)[1:-1, 0], rr[-1:]]
    R = Room(W, (35, -115, 265), (125, 0, 495), skip=('FJ2086', 'left-femoral-artery', 'FJ2065', 'FJ2087', 'FJ2093', 'FJ2076', 'FJ2077', 'FJ2080', 'FJ2083', 'FJ2084')); i, j = int(np.linalg.norm(T - o[0], axis=1).argmin()), int(np.linalg.norm(T - o[-1], axis=1).argmin()); hold = [0, *range(i, j, 5), *[k for k in range(n) if T[k, 2] > 478]]
    X = G.settle(T, 6., beside(R, rr, SOFT | {'left-femur': (-.55, 18.)}, [], 0, .1), hold, 16); X = np.vstack([X[:1], G.soften(X, 5)[1:-1], X[-1:]]); R.report('popliteal artery', X, rr, .3, SOFT); t = G.tangent(X); print('  sharpest bend over 6 mm, above and below', [round(float(np.degrees(np.arccos((t[:-8] * t[8:]).sum(1).clip(-1, 1))[w].max()))) for w in (z[:-8] > 445, z[:-8] < 305)])
    v, f = drawn(X, rr, 20, 1.6, 'round', 'round'); pair('a1', 'FJ2086 ' + twin('FJ2086'), '$-popliteal-artery', 'artery', lambda *_: (v, f))
    o = source('FJ2074')[0]; o = o[o[:, 2] < 476.5]; F = field(v, f, o.min(0), o.max(0)); d = F(o, 9.)[0]; print('  what of the end of the femoral artery stands out of it, at most', d.max().round(2), 'at', o[d.argmax()].round(1))
    # its two branches leave from its own middle line; the fibular vein, set free when the posterior tibial vein was moved, is led into it again
    LIMIT[0] = 'a2'; W = current(W0); veins = SOFT | {'vein': (.25, 12.)}; at = lambda z, o=(0, 0, 0): X[np.abs(z_ - z).argmin()] + o; z_ = np.where(X[:, 2] < 400, X[:, 2], 999.)
    led('a2', W, 'FJ2087', '$-posterior-tibial-artery', 'artery', A(88.5, -55.6, 289.3), 25, [(83.4, -57.4, 275), (85.6, -57.2, 280.5), at(286.5, (-.7, 0, 0)), at(292, (-.3, 0, 0)), at(298)], 2.5, veins, ['left-popliteal-artery', 'left-fibular-artery'])
    led('a2', W, 'FJ2093', '$-fibular-artery', 'artery', A(87.3, -56.1, 288), 21, [(90.6, -55.4, 274), (89.7, -56.2, 280.2), at(286.5, (.7, 0, 0)), at(292, (.3, 0, 0)), at(298)], 2.5, veins, ['left-popliteal-artery', 'left-posterior-tibial-artery'])
    LIMIT[0] = 'a3'; W = current(W0); (_, Q, q) = max(tubes_of(*now('FJ2118'), least=60), key=lambda t: len(t[1])); inside = lambda z: Q[np.abs(Q[:, 2] - z).argmin()]
    led('a3', W, 'FJ2187', '$-lower-leg-veins', 'vein', A(85.1, -67.4, 264.1), 26, [(86.6, -61.2, 247.5), (86.4, -64, 256), (86.1, -66.8, 265.5), inside(276) + (.5, .2, 0), inside(282), inside(288)], 2.2, SOFT | {'artery': (.25, 12.)}, ['FJ2118', 'FJ2183', 'left-popliteal-vein'], stiff=9.)


def ankle():
    """the artery of the shin runs on into the dorsalis pedis artery round the bend of the ankle in one curve and one skin line"""
    for s, a, b in ((1, 'FJ2065', 'FJ2073'), (-1, 'FJ2130', 'FJ2055')): spliced(a, b, A(78 * s, -95.6, 9.6), unit(A(0, -.4, -.9)), back=17., beyond=14., stage='a4', soft=16)


# the way of the inferior epigastric vessels from the external iliac ones, forward below the loops of the bowel, then up behind the wall of the belly to the back of the rectus abdominis; the loops differ from side to side
ROOTS = {('vein', 1): [(43.5, -115, 829.5), (44.6, -122, 828), (46.8, -131, 827), (48.4, -140, 828), (48.8, -147, 831), (47.4, -153, 836), (45, -158, 842), (42.5, -162.5, 848.5), (40, -166.5, 856), (37.6, -169.8, 864), (35.4, -172, 873)],
         ('artery', 1): [(55.5, -111, 834), (55, -118, 830), (53.6, -127, 827.5), (52.8, -138, 828.5), (52.6, -146, 831.5), (51.2, -152.5, 836), (48.8, -157.5, 842), (46.2, -162, 848.5), (43.8, -166.5, 856), (41.4, -170, 864), (39, -172, 873)],
         ('vein', -1): [(-45, -109, 828), (-46.5, -118, 826.5), (-48.6, -125, 825.5), (-50.6, -132, 822.5), (-51.2, -141, 822.5), (-50, -149, 827), (-47.6, -152.8, 833.5), (-45, -156, 840), (-42.5, -160.5, 847), (-40, -165, 854.5), (-37.6, -169.2, 862.5), (-35.6, -171.8, 872)],
         ('artery', -1): [(-55.5, -111, 833), (-55.4, -118, 830.5), (-55, -125, 827.5), (-55, -132, 824), (-55, -141, 824), (-53.8, -149, 828), (-51.4, -153.4, 834), (-48.8, -156.5, 840), (-46.2, -160.5, 847), (-43.8, -165, 854.5), (-41.4, -169.2, 862.5), (-39, -171.8, 872)]}


def epigastric(W0):
    """superior and inferior epigastric vessels on one line each and with one taper toward the place where they meet, behind the rectus abdominis"""
    LIMIT[0] = 'a5'; W = current(W0); MEET, team = 1020., {}; back = Room({k: s for k, s in W.items() if s.part.endswith('-rectus-abdominis')}, (-60, -225, 830), (60, -120, 1190)); E = max(tubes_of(*now('FJ1971'), least=60), key=lambda t: len(t[1]))[1]
    line_of = lambda v, f: upward(*max(tubes_of(v, f, least=60), key=lambda t: len(t[1]))[1:])[0]
    for s, side in ((1, 'left'), (-1, 'right')):
        done = []; rect = f'{side}-rectus-abdominis'; lo, hi = sorted((s * 1, s * 72)); own = {('vein', 1): 'FJ3512', ('vein', -1): 'FJ3605', ('artery', 1): 'FJ3511', ('artery', -1): 'FJ3604'}; upper = {'vein': f'new:{side}-chest-wall-veins~superior-epigastric', 'artery': {1: 'FJ1971', -1: 'FJ1936'}[s]}
        R = Room(W, (lo, -230, 805), (hi, -95, 1075), skip=[own['vein', s], own['artery', s], upper['artery'], upper['vein'], f'new:{side}-chest-wall-veins', 'FJ1993', f'{side}-iliac-veins', f'{side}-iliac-arteries', f'{side}-groin-lymph-nodes'])
        for what in ('artery', 'vein'):
            (_, U, u), = tubes_of(*now(upper[what]), least=60); U, u = upward(U, u); m = U[:, 2] > 1031; lowpart = line_of(*((lambda v, f: (forward(back, v, f, own[what, s], E, (22.2, 1024)), f))(*source(own[what, s])) if what == 'artery' else now(own[what, s]))); k = (lowpart[:, 2] > 884) & (lowpart[:, 2] < 1006)
            T = way([*[A(*p) for p in ROOTS[what, s]], *lowpart[k][::10], *U[m][::8], U[-1]], 1.); T = np.vstack([T[:1], G.soften(T, 4)[1:-1], T[-1:]]); T = T[:int(np.nonzero(T[:, 2] < 1072)[0][-1]) + 1]; z = T[:, 2]; g = G.arc(T); top = u[np.abs(U[:, 2] - 1068).argmin()]
            r = np.interp(z, [850, 880, 930, 985, MEET, 1068], [1.22, 1.15, 1., .8, .72, top]); r = np.where(g < 45, np.interp(g, [0, 45], [1.4 if what == 'vein' else 1.25, 1.22]), r); keep_ = 9
            rules = {rect: (.15, 9.), 'ileum': (.35, 14.), 'jejunum': (.35, 14.), 'transverse-colon': (.35, 14.), 'descending-colon': (.35, 14.), 'colon-bands': (.2, 9.), 'greater-omentum': None, 'muscle': (.1, 3.), 'sperm-ducts': (.2, 9.), 'testicular-arteries': (.2, 6.), 'testicular-veins': (.2, 6.), 'lymph': (0, 2.)}
            X = G.settle(T, 5., beside(R, r, rules, done, keep_, .3, 1.5), [0, 1, *range(len(T) - 8, len(T))], 30); done.append((X, r)); R.report(f'{side} epigastric {what}', X[keep_:], r[keep_:], .2, {f'{side}-iliac-lymph-nodes': None})
            i = int(np.abs(X[:, 2] - MEET).argmin()); j = int(np.nonzero(X[:, 2] < 1064)[0][-1]); low = slice(0, i + 4); a = G.arc(X); h = r - .3 * ease(a, a[i] + .7, a[i] + 3); v, f = drawn(X[low], h[low], 12, 3.2, 'round', 'round'); key = own[what, s]; part = f'{side}-chest-wall-' + {'artery': 'arteries', 'vein': 'veins'}[what]
            print(f'  {key}: {len(f)} faces, crossings {crossings(v, f)}', sound(v, f), 'root', X[0].round(1))
            if what == 'vein': store('a5', key, v, f, 'vein', part)
            else: team[key + '|v'], team[key + '|f'] = (v / 1000).astype(np.float32), f.astype(np.int32); done[-1] = X, r
            h = r - .3 * ease(-a, -a[i] + .7, -a[i] + 3); Y = X[i - 3:j + 1][::-1]; v, f = now(upper[what]); v, f = run_on(v, f, Y, h[i - 3:j + 1][::-1], 4, 9 if what == 'vein' else 12); store('a5', upper[what], v, f, what, part); print(f'  {upper[what]}: {len(f)} faces, crossings {crossings(v, f)}', sound(v, f), 'they meet at', X[i].round(1), 'width', round(2 * r[i], 2))
    np.savez_compressed(HERE + '/tmp/team.npz', **team)


def relaxed(key, x0, x1, stage='a6'):
    """creased facets at the border of a stretch that was bent: every section there made round about the middle line, with the width it has"""
    LIMIT[0] = stage; v, f = now(key); out = v.copy()
    for w, L, r in tubes_of(v, f, least=60):
        x = v[w]; r = G.soften(np.repeat(r[:, None], 3, 1), 3)[:, 0]; tr = cKDTree(L); _, k = tr.query(x); t = G.tangent(G.soften(L, 3)); c = np.abs(L[:, 0]); g = G.arc(L); m = ease(c, x0, x0 + 8) * (1 - ease(c, x1 - 8, x1)) * ease(g, 9, 18) * ease(g[-1] - g, 9, 18)
        a = ((x - L[k]) * t[k]).sum(1, keepdims=True); o = x - L[k] - a * t[k]; n = np.linalg.norm(o, axis=1); out[w] = x + o * np.where((n > .5 * r[k]) & (np.abs(a[:, 0]) < 1.5) & (n < 1.3 * r[k]), (r[k] / np.maximum(n, 1e-6) - 1) * m[k], 0)[:, None]
    each(stage, key, lambda *_: (out, f))


def small(W0):
    """the upper right intercostal vein out of the second rib; the left one into the left brachiocephalic vein, as it should, not on through the thymus, and well into the azygos vein below; an artery out of the twelfth rib"""
    LIMIT[0] = 'a7'; W = current(W0); v, f = now('FJ1991'); (w, P, r), = tubes_of(v, f, least=20); P, r = (P, r) if P[0, 2] > P[-1, 2] else (P[::-1], r[::-1]); R = Room({k: s for k, s in W.items() if s.kind == 'bone'}, (-60, -90, 1320), (-10, -30, 1370)); T = P + np.outer(1 - ease(G.arc(P), 3, 16), (.6, -1.6, -3.4)); X = G.settle(T, 3., beside(R, np.maximum(r, .9), {'bone': (.35, 18.)}, [], 0, .1), [len(P) - 1], 20); R.report('upper right intercostal vein before', P, r, .1); R.report('  now', X, r, .1); each('a7', 'FJ1991', lambda *_: (np.where(w[:, None], bend(v, P, X, r, 12.), v), f))
    v, f = now('FJ1981'); (w, P, r) = max(tubes_of(v, f, least=60), key=lambda t: len(t[1])); P, r = upward(P, r)
    if P[0, 2] > 1250: P, r = P[::-1], r[::-1]
    X = P
    LIMIT[0] = 'a8'; W = current(W0); i = int(np.nonzero((X[:, 1] < -99) & (X[:, 2] > 1315))[0][0]); Y = way([X[i - 6], X[i - 3], X[i], (23.4, -109.4, 1327), (19.6, -115.4, 1329.8), (14.6, -121, 1332.4)], .7); Y = Y[G.nearest(Y, X[i])[0]:]; rr = np.linspace(r[i], 1.35, len(Y)); R = Room(W, (-5, -140, 1300), (45, -80, 1350), skip=('FJ1981', 'superior-vena-cava', 'left-chest-wall-veins', 'left-subclavian-vein')); Y = G.settle(Y, 4., beside(R, rr, {}, [], 2, .15), [0, 1, len(Y) - 1], 16); R.report('  upper left intercostal vein to the left brachiocephalic vein', Y, rr, .2); each('a8', 'FJ1981', lambda v, f: run_on(v, f, Y, rr))
    from s_rest import off
    off(current(W0), 'FJ1977', ('left-rib-11', 'left-rib-12'), (0, -140, 960), (150, -5, 1110), lambda p: abs(p[0]) < 25, room=.3, stage='a9')


def home(W0):
    """ends of branches that were left beside the vessel they belong to, or only touched it, are drawn on into it; the shift fades out along the branch"""
    LIMIT[0] = 'b1'; W = current(W0); done = {}
    for key, end, other, fade in (('FJ1961', (-87.1, -171.7, 1047.7), 'FJ1969', 12), ('FJ1975', (87.3, -171.7, 1047.7), 'FJ1979', 12), ('FJ1981', (-15.2, -63, 1199.7), 'FJ3416', 12), ('FJ1985', (108.2, -148.1, 1022.6), 'FJ1988', 12), ('FJ1994', (-15.6, -85.5, 1129.4), 'FJ3416', 12), ('FJ1994', (-13.1, -179.6, 1226.7), 'FJ1993', 12),
                                   ('FJ1994', (-26.9, -45.2, 1322.8), 'FJ1991', 12), ('FJ1994', (-13.3, -172, 1251.1), 'FJ1993', 12), ('FJ2163', (-116.5, -99.1, -41.5), 'FJ2133', 9), ('FJ2081', (116.6, -98.8, -41.5), 'FJ2067', 9), ('FJ2065', (89.8, -73.4, 320.6), 'FJ2086', 14), ('FJ2130', (-89.8, -73.4, 320.6), 'FJ2170', 14), ('FJ2080', (106.2, -101.5, 390.9), 'FJ2066', 10),
                                   ('FJ2152', (-61.4, -106.1, 347.2), 'FJ2131', 9), ('FJ2184', (76.1, -42, -28.6), 'FJ2187', 9), ('FJ2194', (-76.1, -41.9, -28.6), 'FJ2200', 9)):
        v, f = done.get(key) or now(key); T = [(w, *(q if np.linalg.norm(q[0][0] - end) < np.linalg.norm(q[0][-1] - end) else (q[0][::-1], q[1][::-1]))) for w, *q in tubes_of(v, f, least=20)]; w, P, r = min(T, key=lambda t: np.linalg.norm(t[1][0] - end)); tip = end_of(P[::-1], v[w]); tip = tip[0] - tip[1]
        o, h = now(other)
        if key in ('FJ2065', 'FJ2130'): L = tubes_of(o, h, least=20)[0][1]; near = L[cKDTree(L).query(tip + (0, 5.5, 2.5))[1]]                  # it leaves the popliteal artery along the bend of that
        else:                                                                                                                                  # the nearest point that lies well inside
            n = np.arange(-5, 5.1, .3); Q = tip + np.stack(np.meshgrid(n, n, n), -1).reshape(-1, 3); Q = Q[np.linalg.norm(Q - tip, axis=1) < 5]; q = cKDTree(o).query(Q)[0]; near_wall = q < 3; Q, q = Q[near_wall], q[near_wall]; m = G.inside(o, h, Q); Q, q = Q[m], q[m]; Q = Q[q > min(.6, .8 * q.max())]; near = Q[np.linalg.norm(Q - tip, axis=1).argmin()]
        go = near - tip; g = G.arc(P); X = P + np.outer(1 - ease(g, 0, fade), go); out = v.copy(); out[w] = bend(v[w], P, X, r, 8.); done[key] = out, f
        R = Room({k: s for k, s in W.items() if s.kind in ('bone', 'cartilage')}, P[0] - 20, P[0] + 20); m = g < fade + 4; d = [min([float((R.dist(s, Y[m], 9.)[0] - r[m]).min()) for s in R.S] or [9.]) for Y in (P, X)]; print(f'  {key} to {other}: moved', go.round(1), np.linalg.norm(go).round(1), 'room to bone before and after', np.round(d, 1), 'crossings', crossings(v, f), crossings(out, f))
    for key, (v, f) in done.items(): each('b1', key, lambda *_: (v, f))


def heel(W0):
    """the last centimeter of the fibular artery out of the underside of the heel bone, straight away from the nearest point of its surface"""
    LIMIT[0] = 'b2'
    for k, side in (('FJ2093', 'left'), ('FJ2197', 'right')):
        b = next(s for s in W0.values() if s.part == side + '-calcaneus' and s.kind == 'bone').vf; v, f = now(k); (w, P, r), = tubes_of(v, f, least=20); P, r = (P, r) if P[0, 2] < P[-1, 2] else (P[::-1], r[::-1]); c = b[0][cKDTree(b[0]).query(P[0])[1]]; u = unit(c - P[0]) * (1 if G.inside(*b, P[:1])[0] else -1)
        X = P + np.outer(1 - ease(G.arc(P), 2, 16), u * 2.); each('b2', k, lambda *_: (bend(v, P, X, r, 8.), f))


def run(W0):
    popliteal(W0); ankle(); epigastric(W0)
    for k in ('FJ3479', 'FJ3579', 'FJ2216', 'FJ2268', 'FJ3486', 'FJ3587', 'FJ2217', 'FJ2269'): relaxed(k, 64, 112)
    small(W0); home(W0); heel(W0)


if __name__ == '__main__':
    import sys; W = world(); [globals()[n](*(() if n == 'ankle' else (W,))) for n in sys.argv[1:]] if sys.argv[1:] else run(W)
