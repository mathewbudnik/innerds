"""V10: the missing stretches that tie loose twigs on the heart to their vessels: the left marginal artery, a diagonal branch and its fork, and the right marginal vein. They lie on the surface of the heart as the source's own vessels do."""
from kit import *
import s_ribs


def run(W0):
    LIMIT[0] = '9a'; W = current(W0); R = Room(W, (-40, -190, 1165), (90, -70, 1275)); H = [s for s in R.S if s.part == 'heart']
    def on(P):                                                                              # distance to the nearest face of the heart, and the way out
        d, g = np.full(len(P), 30.), np.zeros((len(P), 3))
        for s in H: x, y = R.dist(s, P, 30.); m = x < d; d[m], g[m] = x[m], y[m]
        return d, g
    def lines(k): v, f = now(k); return [(P, r) for _, P, r in s_ribs.tubes_of(v, f, 20)]
    def lay(name, pts, ra, rb, ends, least, joins, hold=1, dip=0.):
        T = way(pts, .5); a = G.arc(T); r = np.interp(a, [0, a[-1]], [ra, rb]); keep_ = np.r_[0:hold, len(T) - hold:len(T)]; up = .3 * r - dip * ease(a, a[-1] - 4.2, a[-1] - 1.8)      # dip: how deep the last stretch goes under what crosses it
        for _ in range(30): d, g = on(T); m = np.ones(len(T)); m[keep_] = 0; T = T + g * ((up - d) * m)[:, None] * .6; T[1:-1] = (T[1:-1] * 2 + (T[:-2] + T[2:]) / 2 * 1) / 3 * (1 - (m == 0))[1:-1, None] + T[1:-1] * (m == 0)[1:-1, None]
        b = beside(R, r, {'heart': None, 'muscle': None, 'tendon': None, 'lung': None, **{k: None for k in joins}}, [], 0, .15)
        def near(P):
            c = b(P); d, g = on(P); x = up - d; i = np.arange(len(P)); s = np.sign(x); return np.r_[c[0], i], np.r_[c[1], np.abs(x)], np.vstack([c[2], g * s[:, None]]), np.r_[c[3], np.full(len(P), 6.)]
        T = G.settle(T, 3., near, list(keep_), 24); R.report(name, T, r, .15, {'heart': None}); d = on(T)[0]; print('   middle above the surface of the heart', d.min().round(2), '..', d.max().round(2)); return T, r
    near_on = lambda k, p: (lambda P, r: (P[G.nearest(P, A(*p))[0]], r[G.nearest(P, A(*p))[0]]))(*lines(k)[0])
    big = lambda k: (lambda P, r: (P[0], P[1]) if r[:4].mean() > r[-4:].mean() else (P[-1], P[-2]))(*lines(k)[0])
    # left marginal artery: goes on from the end of the circumflex branch beside the left marginal vein; five loose twigs begin in it
    c, _ = lines('FJ2649')[0]; c = c if c[0, 2] < c[-1, 2] else c[::-1]; b = {k: big(k)[0] for k in ('FJ2650', 'FJ2651', 'FJ2652', 'FJ2653', 'FJ2654')}
    T, r = lay('left marginal artery', [c[3], c[0], (53, -88.6, 1220), b['FJ2650'] + (.4, .2, .2), b['FJ2651'], b['FJ2652'] + (-.2, .3, .3), (69.6, -103.6, 1208), (73.6, -111, 1205.4), b['FJ2653'], (77.2, -126, 1195.6), b['FJ2654'], big('FJ2654')[1]], .8, .44, 0, 0, [*b, 'FJ2649'], 4)
    for k, p in b.items(): d = np.linalg.norm(T - p, axis=1); print('   ', k, 'begins', d.min().round(2), 'mm from its middle, which is', r[d.argmin()].round(2), 'wide (half)')
    new('9a', 'coronary-arteries~left-marginal', 'coronary-arteries', 'artery', *drawn(T, r, 9))
    # diagonal branch: from the longer diagonal branch to the loose twig, which forks
    q, ry = near_on('FJ2635', (65.2, -166.6, 1204.5)); e = lines('FJ2638')[0]; e = e if e[1][:4].mean() > e[1][-4:].mean() else (e[0][::-1], e[1][::-1]); T, r = lay('diagonal branch', [q, (67.6, -165.2, 1202.4), e[0][0], e[0][1]], .5, .46, 0, 0, ['FJ2635', 'FJ2638'], 2); new('9a', 'coronary-arteries~diagonal', 'coronary-arteries', 'artery', *drawn(T, r, 8))
    k = len(e[0]) // 2; m = np.interp(np.arange(len(e[0])), [0, k, len(e[0]) - 1], [1., 1.22, 1.]); each('9a', 'FJ2638', lambda v, f: (bend(v, e[0], e[0], e[1], 5., m), f)); p = big('FJ2639')
    T, r = lay('its fork', [e[0][k - 1], e[0][k + 1] * .5 + e[0][k] * .5 + (.1, .3, -.6), (e[0][k] + p[0]) / 2 + (.3, 0, 0), p[0], p[1]], .42, .4, 0, 0, ['FJ2638', 'FJ2639', 'FJ2640'], 1); new('9a', 'coronary-arteries~diagonal-fork', 'coronary-arteries', 'artery', *drawn(T, r, 8))
    # right marginal vein: beside the marginal branch of the right coronary artery, into the small cardiac vein
    s, _ = near_on('FJ2724', (-13.4, -157.6, 1222.6)); u, w = big('FJ2729'), big('FJ2728')
    T, r = lay('right marginal vein', [u[1], u[0], (8, -171.4, 1207.4), (2, -168.8, 1211.6), w[0] + (.4, 0, .2), (-6.6, -164.6, 1217.6), (-9.6, -161.4, 1220.6), s], .54, .74, 0, 0, ['FJ2724', 'FJ2728', 'FJ2729'], 2, 1.6); print('    FJ2728 begins', np.linalg.norm(T - w[0], axis=1).min().round(2), 'mm from its middle'); new('9a', 'heart-veins~right-marginal', 'heart-veins', 'vein', *drawn(T, r, 9))
    P, q = lines('FJ2728')[0]; P, q = (P, q) if P[0, 2] < P[-1, 2] else (P[::-1], q[::-1]); e = T[G.nearest(T, w[0] + (0, 0, 2.2))[0]]; X = way([P[-5], P[-3], (P[-1] + e) / 2 + unit(on(P[-1:])[1][0]) * .25, e], .4); each('9a', 'FJ2728', lambda v, f: run_on(v, f, X, .56, 3, 9))      # its last 2 mm, under the artery


if __name__ == '__main__': run(world())
