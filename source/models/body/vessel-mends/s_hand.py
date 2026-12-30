"""V21: posterior interosseous arteries; V12: the veins on the back of the fingers and hand that bring the blood into the dorsal venous network."""
from kit import *
FINGER = dict(thumb='FJ3318', index='FJ3313', middle='FJ3316', ring='FJ3317', little='FJ3314')      # first (proximal) phalanges, left


def interosseous(W):
    R = Room(W, (205, -125, 775), (260, -55, 1010)); rules = {'muscle': (0, 2.), 'FJ2223': None, 'FJ2214': None, 'FJ2245': None, 'left-supinator': (0, .4), 'left-extensor-retinaculum': None}
    T = way([(217, -73.2, 997), (221, -75, 991.5), (225, -75.8, 984), (228, -73.4, 976.5), (230, -70.6, 968), (231.6, -70.3, 958), (232.4, -71.6, 949), (231.8, -76, 930), (230.8, -81, 910), (232.8, -85.8, 890), (235.6, -89.7, 870), (238.6, -97.2, 850), (238.2, -100, 838), (238, -104, 828), (238.6, -106, 820), (238.8, -108.2, 812), (238.4, -110.8, 804), (239, -112.8, 796), (241, -113.6, 789.6), (245.2, -114.1, 784.2)])
    a = G.arc(T); r = np.interp(a, [0, 12, 60, a[-1]], [.6, .56, .48, .36]); X = G.settle(T, 6., beside(R, r, rules, [], 8, .2), [*range(0, 7), len(T) - 2, len(T) - 1], 20); R.report('posterior interosseous artery', X, r, .2); D = R.dist(W['FJ2236'], X[-1:], 9.)[0]; print('  its end lies in the dorsal carpal branch of the ulnar artery by', -D.round(2), 'its start in the common interosseous by', -R.dist(W['FJ2223'], X[:1], 9.)[0].round(2))
    new('6a', 'ulnar-artery~posterior-interosseous', '$-ulnar-artery', 'artery', *drawn(X, r, 9))


def back_of_hand(W):
    S = Room(W, (205, -205, 660), (330, -95, 810), both=True); ax = {}
    for n, k in FINGER.items(): v = W[k].vf[0]; c = v.mean(0); u = np.linalg.svd(v - c, full_matrices=False)[2][0]; u *= -np.sign(u[2]); t = (v - c) @ u; d = unit(A(0, 1, 0) - u * u[1]); w = np.cross(u, d); w *= np.sign(w[0]); ax[n] = c + u * t.min(), c + u * t.max(), d, w, np.percentile(np.abs((v - c) @ w), 95)
    def at(p, d, deep):
        """the place `deep` mm under the skin, straight out of p towards the back of the hand"""
        L = p + np.arange(-6, 22, .1)[:, None] * d; q = np.nonzero(S.under(L)[0] > 0)[0]; return L[q[-1]] - unit(d) * deep if len(q) else p
    def side(n, s, z, deep=1.9): a, b, d, w, hw = ax[n]; return at(a + (b - a) * z + w * s * hw * .8, unit(d + w * s * .3), deep)
    def between(f, g, z, deep=2.2): a, b = [ax[q][0] + (ax[q][1] - ax[q][0]) * z for q in (f, g)]; return at((a + b) / 2, unit(ax[f][2] + ax[g][2]), deep)
    rules = {'muscle': (0, .4), 'left-extensor-digitorum': (.1, 2.), 'left-hand-veins': None, 'left-cephalic-vein': None, 'left-extensor-retinaculum': None}; hoop = [(231.4, -126, 744), (233, -129, 738), (235, -130, 734), (241, -131, 730), (250, -131, 726), (260, -131, 723.4), (271, -130, 722), (279, -129, 723), (286, -127, 726), (288, -126, 732), (285, -125, 742), (281, -122, 754), (279, -120, 762), (278, -117.6, 770)]; H = way(hoop, .5); tubes, laid = [], []
    def lay(pts, r0, r1, keep, name, last=1):
        T = way(pts); a = G.arc(T); r = np.interp(a, [0, a[-1]], [r0, r1]); X = G.settle(T, 4., beside(S, r, rules, [], keep, .25, 1.), [*range(keep), *range(len(T) - last, len(T))], 16); S.report(name, X, r, .3, {'left-hand-veins': None}); tubes.append((X, r)); return X, r
    ends = {}
    for f, g, h in (('index', 'middle', (277.4, -129.4, 722.8)), ('middle', 'ring', (257.4, -131, 724)), ('ring', 'little', (237, -130.4, 732.6))):
        h = H[np.linalg.norm(H - A(*h), axis=1).argmin()]; u = between(f, g, .16); m = between(f, g, -.02, 2.5)
        X, r = lay([side(f, -1, .97), side(f, -1, .7), side(f, -1, .42), u, m, h], .42, .85, 0, f'{f} and {g} finger to the network'); k = G.nearest(X, u)[0]; e = X[k]; lay([side(g, 1, .97), side(g, 1, .7), side(g, 1, .42), (side(g, 1, .28) + e) / 2, e], .42, .62, 0, f'  {g} finger, thumb side')
    lay([side('index', 1, .97), side('index', 1, .7), side('index', 1, .4), side('index', 1, .05, 2.2), H[np.linalg.norm(H - A(287.4, -126.4, 729), axis=1).argmin()]], .42, .75, 0, 'index finger, thumb side')
    lay([side('little', -1, .97), side('little', -1, .7), side('little', -1, .4), side('little', -1, .05, 2.2), H[np.linalg.norm(H - A(232.4, -128, 740.5), axis=1).argmin()]], .42, .75, 0, 'little finger, little side')
    # thumb: two veins unite over the back of its metacarpal bone
    mc = W['FJ3240'].vf[0]; c = mc.mean(0); u = np.linalg.svd(mc - c, full_matrices=False)[2][0]; u *= np.sign(u[2]); d = unit(ax['thumb'][2] - u * (ax['thumb'][2] @ u)); b = [at(c + u * x, d, 2.4) for x in (-14, -4, 8)]; e = H[np.linalg.norm(H - A(279.6, -120.6, 759), axis=1).argmin()]
    X, r = lay([side('thumb', 1, .97), side('thumb', 1, .6), side('thumb', 1, .2), b[0], b[1], (b[1] + e) / 2 + (0, 2, 0), e], .45, 1., 0, 'thumb to the network'); k = G.nearest(X, b[0])[0]; lay([side('thumb', -.45, .97), side('thumb', -.45, .6), side('thumb', -.35, .22), X[k]], .45, .62, 0, '  thumb, finger side')
    for s, q in ((1, 'left-hand-veins:trunk'), (-1, 'right-hand-veins:trunk')):
        key = next(k for k in (q, 'FJ2228' if s > 0 else 'FJ2280') if k in W); F = field(*W[key].vf, *(np.sort(np.array([A(s * 205, -205, 660), A(s * 330, -95, 810)]), axis=0))); print('  ends within the network, mm', q, [float(-F(X[-1:] * (s, 1, 1))[0][0].round(2)) for X, _ in tubes])
    new('6b', 'hand-veins~back-of-fingers', '$-hand-veins', 'vein', *joined([drawn(X, r, 7, end='flat') for X, r in tubes]))


def run(W): LIMIT[0] = '6a'; interosseous(current(W)); LIMIT[0] = '6b'; back_of_hand(current(W))


if __name__ == '__main__': run(world())
