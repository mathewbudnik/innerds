"""V23, V20 (knee): popliteal artery off the femur, out of the tibia and behind the popliteus, no wider than published; popliteal vein off the femur, from the outer side of the artery above the knee across its back to its inner side below, between it and the tibial nerve;
the anterior and posterior tibial veins meet at its lower end, clear of the arteries, and the anterior one runs on beside its artery; the branches of both and the small saphenous vein follow."""
from kit import *
from s_ribs import tubes_of
NAME = {e['id']: e['name'] for e in bp3d.CATALOG}


def twin(key):
    """the right shape that mirrors a left one: the nearest in place among those of the mirrored part"""
    v = source(key)[0]; m = flip(v); lo, hi = m.min(0), m.max(0); c = [(abs(np.array(e['bounds']) - [lo, hi]).max(), e['id']) for e in bp3d.CATALOG if e['name'] and np.abs(np.array(e['bounds']) - [lo, hi]).max() < 3]; return min(c)[1]


def pinned(P, T, pairs):
    """the route T as a row of as many places as P has, so that each pair (height on P, height on T) falls together; T is read by height from above"""
    a = [0, *[int(np.abs(P[:, 2] - z).argmin()) for z, _ in pairs], len(P) - 1]; b = [0, *[int(np.abs(T[:, 2] - z).argmin()) for _, z in pairs], len(T) - 1]; return np.interp(np.arange(len(P)), a, b)


def led(stage, W, key, part, kind, end, keepaway, pts, r1, rules, skip, stiff=4., after=None, others=()):
    for more in range(0, 13, 2):                                                             # a place where the plane of the cut meets no other stretch of the tube
        try: return led_(stage, W, key, part, kind, end, keepaway + more, pts, r1, rules, skip, stiff, after, others)
        except AssertionError as e: print('  ', key, 'cut elsewhere', e)
    raise SystemExit(key)


def led_(stage, W, key, part, kind, end, keepaway, pts, r1, rules, skip, stiff, after, others):
    """a side branch cut `keepaway` mm before its end (the one nearest to `end`) and led on through pts (the last one: its goal, inside its vessel), on both sides"""
    LIMIT[0] = stage; v, f = now(key); w, P, r = min(tubes_of(v, f, least=20), key=lambda t: min(np.linalg.norm(t[1][0] - end), np.linalg.norm(t[1][-1] - end))); P, r = (P, r) if np.linalg.norm(P[-1] - end) < np.linalg.norm(P[0] - end) else (P[::-1], r[::-1]); s = G.arc(P); i = int(np.nonzero(s < s[-1] - keepaway)[0][-1])
    X = way([P[i - 6], P[i - 3], P[i], *[A(*p) for p in pts]], .7); X = X[G.nearest(X, P[i])[0]:]; a = G.arc(X); rr = np.interp(a, [0, a[-1]], [r[i], r1]); lo, hi = np.minimum(X.min(0), P[i]) - 14, np.maximum(X.max(0), P[i]) + 14; R = Room(W, lo, hi, skip=[key, *skip]); X = G.settle(X, stiff, beside(R, rr, rules, list(others), 3, .15), [0, 1, 2, len(X) - 1], 20); R.report(f'{key} led to its vessel', X, rr, .3, rules)
    def make(v, f):
        b = bodies(v, f); u = b[np.linalg.norm(v - P[i], axis=1).argmin()]; m = b[f[:, 0]] == u; one = run_on(*compact(v, f[m]), X, rr, 5, 12); return one if m.all() else joined([compact(v, f[~m]), one])
    pair(stage, f'{key} {twin(key)}', part, kind, make, after=after); return X, rr


def anew(stage, keys, part, kind, L, r):
    """a trunk that is bent a good deal and has all its branches as shapes of their own is drawn anew along its new line, with its measured widths: bent, its long faces would fold"""
    v, f = drawn(G.soften(L, 2), np.maximum(r, np.interp(np.arange(len(r)), [0, 3, len(r) - 4, len(r) - 1], [r[3] * .97, 0, 0, r[-4] * .9])), 20, 1.8, 'round', 'round'); pair(stage, keys, part, kind, lambda *_: (v, f))


SOFT = {'left-plantaris': (0., .15), 'left-popliteus': (0., 1.5), 'left-soleus': None, 'left-adductor-magnus': None, 'left-biceps-femoris': None, 'left-gastrocnemius': (0., .15), 'left-semimembranosus': (0., .15), 'knee-lymph-nodes': None, 'left-knee-lymph-nodes': None, 'left-tibialis-posterior': (0., .1), 'left-flexor-digitorum-longus': (0., .1), 'left-tibialis-anterior': (0., .1), 'left-extensor-digitorum-longus': (0., .1), 'tendon': (0., .2)}


def run(W):
    LIMIT[0] = '2a'; W0 = W; W = current(W)
    ga = ['FJ2076', 'FJ2077', 'FJ2080', 'FJ2083', 'FJ2084']; gv = ['FJ2107', 'FJ2108', 'FJ2124', 'FJ2125']; own = ga + gv + ['left-popliteal-artery', 'left-popliteal-vein', 'left-femoral-vein', 'left-femoral-artery', 'FJ2065', 'FJ2183', 'FJ2118', 'FJ2187', 'FJ2066', 'FJ2097', 'left-small-saphenous-vein', 'left-posterior-tibial-artery', 'left-fibular-artery']
    R = Room(W, (35, -115, 200), (125, 10, 560), skip=own)
    # artery
    P, r = middle(*source('FJ2086'), (63.5, -90, 478), (88, -56.2, 284)); at = lambda z: G.nearest(P, P[np.abs(P[:, 2] - z).argmin()])[0]; i, j = at(474), at(312); thin = np.interp(P[:, 2], [326, 352, 440, 452, 471], [1, .79, .79, .84, 1]); ra = r * thin
    T = P.copy(); T[i:j + 1] = G.resample(way([P[i], (64.1, -84.6, 465), (67.2, -78.6, 456.5), P[at(447)] + (0, 1.6, 0), P[at(435)] + (0, .6, 0), P[at(420)], (73.6, -61.2, 405), (74.6, -58, 390), (75.6, -55.6, 378), (76.8, -52.6, 364), (78.6, -51.4, 353), (82, -52.8, 343), (86.4, -57.2, 334), (90, -63.6, 326.5), (92, -69.4, 319), P[j]]), n=j - i + 1)
    Q = R.course(T, ra, 7., hold=[*range(0, i + 1, 3), *range(j, len(P), 5)], rules=SOFT); Q = blended(P, Q, i - 1, j + 1, 8); R.report('artery before', P, r, .3, SOFT); R.report('artery', Q, ra, .3, SOFT)
    d = [min(R.dist(s, Q[k:k + 1], 40.)[0][0] for s in R.S if s.kind == 'bone') - ra[k] for k in (at(372), at(357), at(342))]; print('  artery wall to bone at the joint line, 15 and 30 mm below it', np.round(d, 1))
    anew('2a', 'FJ2086 ' + twin('FJ2086'), '$-popliteal-artery', 'artery', Q, ra)
    for k in ga[2:]: pair('2a', f'{k} {twin(k)}', '$-popliteal-artery', 'artery', lambda v, f: (bend(v, P, Q, r, 25.), f))
    # the nerve behind both gives way a little, where the vein needs the room
    LIMIT[0] = '2b'; nk = 'nerves:left-tibial-nerve'
    # vein, from the end of the femoral vein above it to the anterior tibial vein below
    f1 = middle(*source('FJ2102'), (52, -130, 700), (70, -88, 484)); f2 = middle(*source('FJ2117'), (70, -87, 495), (97.2, -71, 320)); z = np.load(f'{HERE}/tmp/reshaped/1b~FJ2183.npz'); f3 = middle(z['FJ2183|v'], z['FJ2183|f'], (97.4, -74.7, 323.7), (95.5, -87.5, 185)); a = f1[0][:, 2] > 500; b = (f2[0][:, 2] < 490) & (f2[0][:, 2] > 327); c = f3[0][:, 2] < 314
    L = np.vstack([f1[0][a], f2[0][b], f3[0][c]]); P2 = G.resample(L, 1.); r2 = np.interp(np.linspace(0, 1, len(P2)), G.arc(L) / G.arc(L)[-1], np.r_[f1[1][a], f2[1][b], f3[1][c]]); P2 = np.vstack([P2[:1], G.soften(P2, 3)[1:-1], P2[-1:]]); r2 = G.soften(np.stack([r2] * 3, 1), 3)[:, 0]
    at2 = lambda z: int(np.abs(P2[:, 2] - z).argmin()); i, j = at2(560), at2(205); u = at2(497); wide = np.interp(P2[:, 2], [300, 325, 460, 490], [1, 1.1, 1.08, 1]); rv = r2 * wide
    X = way([P2[i], P2[at2(540)], P2[at2(518)] + (0, .5, 0), P2[u] + (0, 3.4, 0), (72.6, -80.2, 484), (77, -76.4, 468), (80, -72.2, 452), (81.2, -67, 438), (80.7, -61, 424), (79.2, -55.4, 411), (77.6, -50.8, 399), (76, -47.4, 387), (75, -44.6, 375), (74.8, -42.4, 363), (75.8, -41.2, 351), (78.6, -42.2, 341), (82.2, -46, 333), (85, -52, 325.5), (85.6, -58.6, 317.5), (85, -64.4, 309.5), (84.4, -68.4, 301), (86, -70.6, 293), (90.4, -72, 286), (95, -73.4, 279.5), (98.6, -77, 271), (100.8, -82.6, 261.5), (101.6, -87, 252), (100.6, -89.6, 241), (97.8, -89.6, 229), (96.2, -88.6, 217), P2[j]])
    T = P2.copy(); q = pinned(P2[i:j + 1], X, [(440, 440), (380, 381), (320, 318), (305, 303), (283, 288), (255, 257)]); T[i:j + 1] = np.stack([np.interp(q, np.arange(len(X)), X[:, k]) for k in range(3)], 1); T[i:j + 1] = G.soften(T[i:j + 1], 2)
    RV = Room(current(W0), (35, -115, 195), (125, 10, 560), skip=[k for k in own if k not in ('left-popliteal-artery', 'left-femoral-artery', 'FJ2065', 'left-posterior-tibial-artery', 'left-fibular-artery')] + ga + ['nerves:left-tibial-nerve:26'])
    v, f = source(nk); trunk = max(tubes_of(v, f, least=20), key=lambda t: len(t[1])); N, rn = trunk[1:]; N, rn = (N, rn) if N[0, 2] > N[-1, 2] else (N[::-1], rn[::-1])
    Q2 = T; V = SOFT | {'left-popliteal-artery': (.3, 12.), 'left-anterior-tibial-artery': (.3, 12.)}
    Q2 = G.settle(T, 6., beside(RV, rv, V, [(N, rn)], 0, .15, 1.2), [*range(0, i, 6), *range(j, len(P2), 4)], 24); Q2 = blended(P2, Q2, i - 1, j + 1, 10); RV.report('vein before', P2, r2, .3, SOFT); RV.report('vein', Q2, rv, .3, SOFT); d = cKDTree(N).query(Q2); print('  vein wall to tibial nerve, least', round(float((d[0] - rv - rn[d[1]]).min()), 2), 'at', Q2[(d[0] - rv - rn[d[1]]).argmin()].round())
    for z in (470, 440, 420, 400, 380, 360, 345, 330, 320, 310, 300, 290, 280, 260, 240, 220): x, y = Q[np.abs(Q[:, 2] - z).argmin()], Q2[np.abs(Q2[:, 2] - z).argmin()]; print('  z', z, 'artery', x.round(1), 'vein', y.round(1), 'widths', (2 * ra[np.abs(Q[:, 2] - z).argmin()]).round(1), (2 * rv[np.abs(Q2[:, 2] - z).argmin()]).round(1))
    bendV = lambda v, f: (bend(v, P2, Q2, r2, 25., wide), f); own_ = slice(at2(490), at2(314)); anew('2b', 'FJ2117 ' + twin('FJ2117'), '$-popliteal-vein', 'vein', Q2[own_], rv[own_])
    pair('2b', 'FJ2102 FJ2144', '$-femoral-vein', 'vein', lambda v, f: (np.where(v[:, 2:] < 575, bend(v, P2, Q2, r2, 25., wide), v), f))
    pair('2b', 'FJ2121 ' + twin('FJ2121'), '$-small-saphenous-vein', 'vein', lambda v, f: (bend(v, P2, Q2, r2, 25.), f))
    pair('2b', 'FJ2183 FJ2193', '$-lower-leg-veins', 'vein', bendV, after='1b')
    branches(W0, own, Q, ra, Q2, rv)


def branches(W0, own, Q, ra, Q2, rv):
    """the side branches, each led into the wall of its own vessel, round what lies between"""
    LIMIT[0] = '2c'; W = current(W0); inV = lambda z, o=(0, 0, 0): Q2[np.abs(Q2[:, 2] - z).argmin()] + o; inA = lambda z, o=(0, 0, 0): Q[np.abs(Q[:, 2] - z).argmin()] + o; vein = ['left-popliteal-vein', 'left-lower-leg-veins', 'left-small-saphenous-vein']; art = ['left-popliteal-artery']; S = SOFT | {'left-popliteal-artery': (.25, 12.)}; pv = '$-popliteal-vein'
    led('2c', W, 'FJ2125', pv, 'vein', A(82, -71, 439), 26, [(63, -75, 442), (68.4, -69.6, 448), (74, -68.6, 452), inV(453, (-1, .5, 0))], 1.5, S, vein)
    led('2c', W, 'FJ2124', pv, 'vein', A(76, -71, 421), 14, [(84.6, -63.5, 417), inV(416, (.8, 0, 0))], 1.9, S, vein)
    led('2c', W, 'FJ2107', pv, 'vein', A(85, -59, 357), 15, [(92, -49.4, 358), (86, -43.6, 357), inV(356, (1, 0, 0))], 1.7, S, vein)
    led('2c', W, 'FJ2076', '$-popliteal-artery', 'artery', A(80, -67, 341), 22, [(93, -52.6, 350.6), (87.4, -50, 348.4), inA(347, (1, 0, 0))], 1.9, SOFT | {'left-popliteal-vein': (.25, 12.)}, art)
    led('2c', W, 'FJ2077', '$-popliteal-artery', 'artery', A(81, -66, 351), 17, [(70.6, -59.6, 343), (75, -55, 348), inA(353, (-1, 0, 0))], 1.8, SOFT | {'left-popliteal-vein': (.25, 12.)}, art)

    # the anterior recurrent vein reaches the anterior tibial vein lower down, the posterior tibial vein the popliteal vein on the inner side of the arteries
    low = '$-lower-leg-veins'; S2 = SOFT | {k: (.25, 12.) for k in ('left-anterior-tibial-artery', 'left-popliteal-artery', 'left-posterior-tibial-artery', 'left-fibular-artery')}
    led('2c', W, 'FJ2118', low, 'vein', A(102, -73, 283), 36, [(82.4, -69.4, 271), (85.4, -71, 280), (85.6, -70.6, 289), inV(298)], 3., S2, vein)
    led('2c', W, 'FJ2097', low, 'vein', A(106, -73, 292), 9, [(106.6, -76.4, 291), (105.4, -76, 282), (102, -77.6, 274), inV(268)], 1.8, S2, vein)
    # a branch of the tibial nerve to the calf crosses behind the vein, not through it
    LIMIT[0] = '2c'; key = 'nerves:left-tibial-nerve'; v, f = source(key); B = G.resample(G.centre_line((v, f), A(70.6, -52.4, 399), A(88.9, -39, 350), step=1.), 1.); rb = np.interp(B[:, 2], [350, 370, 392], [.45, .8, 1.1]); T = B + np.outer(np.exp(-((B[:, 2] - 380) / 9) ** 2), (0, 3, 0))
    C = G.settle(T, 4., beside(Room(W, (55, -70, 330), (105, -20, 410), skip=[k for k in W if k.startswith(key)]), rb, {'muscle': None}, [(Q2, rv)], 0, .2), [0, 1, 2, len(B) - 2, len(B) - 1], 20); pair('2c', key + ' nerves:right-tibial-nerve', '$-tibial-nerve', 'nerve', lambda v, f: (bend(v, B, C, rb, 1.5), f))


if __name__ == '__main__': run(world())
