"""V6, V25 (heel): the great saphenous vein under the skin all the way down the leg; its loose branch led round the calf to the small saphenous vein; the ends of the fibular veins out of the heel bone."""
from kit import *


def run(W):
    LIMIT[0] = '4a'; W0 = W; W = current(W)
    R = Room(W, (5, -160, -50), (125, 10, 420), skip=('FJ2103',), both=True); v0, f0 = source('FJ2103'); P, r = middle(v0, f0, (37, -144, 790), (94, -153, -25)); m = P[:, 2] < 400; P, r = P[m], r[m]; i, j = (int(np.abs(P[:, 2] - z).argmin()) for z in (325, 12))
    T = P.copy(); d = R.under(P)[0] - r; T += R.under(P)[1] * np.clip(2.1 - d, 0, 3)[:, None] * ease(-np.arange(len(P)), -j, -j + 20)[:, None] * ease(np.arange(len(P)), i, i + 20)[:, None]
    Q = R.course(T, r, 7., hold=[*range(0, i, 6), *range(j, len(P), 6)], rules={'muscle': (0, .8)}, cover=1.9); Q = blended(P, Q, i - 2, j + 2, 15); R.report('great saphenous before', P, r, .3); R.report('after', Q, r, .3)
    # the calf muscle stands out to the skin from z 260 down, so the branch crosses above that, where 2 mm are left between the two
    B, rb = middle(v0, f0, (37, -144, 790), (27, -50, 176)); k = int(np.nonzero((B[:, 2] < 321))[0][0]); S = middle(*source('FJ2121'), (85, -63, 410), (112, -86, -35))[0]; to = S[np.abs(S[:, 2] - 282).argmin()]; M = W['FJ1397M']
    a = B[k]; c = A(65, -60); u = np.linspace(0, 1, 13)[1:-1]; a0, a1 = (np.arctan2(*(q[:2] - c)[::-1]) % (2 * np.pi) for q in (a, to)); th = a0 + (a1 - a0) * u; z = a[2] + (to[2] - a[2]) * ease(u, -.3, 1.25)
    def between(th, z):
        L = A(*c, z) + np.arange(15, 75, .25)[:, None] * A(np.cos(th), np.sin(th), 0); d = R.under(L)[0]; e = np.nonzero(d < 0)[0]; e = e[0] if len(e) else len(L) - 1; m = np.nonzero(R.dist(M, L[:e])[0] < 0)[0]; m = m[-1] if len(m) else e - 60; return L[int(max((m + e) / 2, e - 24))]
    mid = np.array([between(x, y) for x, y in zip(th, z)]); mid[-1] = mid[-1] * .5 + to * .5
    T = way([*B[k - 12:k + 1:4], *mid, to + unit(mid[-1] - to) * 1.6]); n0 = G.nearest(T, B[k])[0]; rr = np.interp(G.arc(T), [0, G.arc(T)[n0], G.arc(T)[n0] + 14, G.arc(T)[-1]], [rb[k], rb[k], .9, .85])
    X = R.course(T, rr, 8., hold=[*range(n0 + 1), len(T) - 1], rules={'muscle': (0, 3.), 'FJ2121': None}, cover=1.); X = np.vstack([X[:n0 + 1], G.soften(X[n0:], 2)[1:]]); R.report('branch to the small saphenous', X[n0:], rr[n0:], .2)
    def both(v, f):
        v2, f2 = run_on(v, f, X[n0:], rr[n0:]); far = (np.linalg.norm(v2[:, None] - X[None, n0::4], axis=2).min(1) < 4); y = bend(v2, P, Q, r, 14.); return np.where(far[:, None], v2, y), f2
    pair('4a', 'FJ2103 FJ2145', '$-great-saphenous-vein', 'vein', both)
    # the twig of the fibular veins at the heel, led over the heel bone in place of into it
    v0, f0 = source('FJ2184'); b = bodies(v0, f0); far = v0[:, 0] > 60; one = compact(v0, f0[far[f0[:, 0]]]); L = G.centre_line(one, step=1.); L = L if L[0, 0] > L[-1, 0] else L[::-1]; H, hr = middle(*one, L[0], L[-1]); RH = Room(W, (50, -60, -50), (95, -20, -10), skip=('FJ2184',), both=True); RH.report('heel twig before', H, hr, .2)
    end = H[-1].copy(); d, g = RH.dist(W['FJ3256'], end[None], 20.); end += g[0] * (.15 - d[0]); T = H + np.outer(ease(G.arc(H), 2, G.arc(H)[-1]), end - H[-1]); HQ = RH.course(T, hr, 1.5, hold=[0, 1], rules={'bone': (.1, 18.), 'muscle': (0, .3), 'tendon': (0, .3), 'FJ2187': None}); RH.report('after', HQ, hr, .2)
    pair('4b', 'FJ2184 FJ2194', '$-lower-leg-veins', 'vein', lambda v, f: (np.where((v[:, 0] > 60)[:, None], bend(v, H, HQ, np.full(len(H), 4.), 30.), v), f))
    LIMIT[0] = '4c'; now = current(W0); [print('  side', s, 'least skin over', np.round((R2.under(now[k].vf[0][(now[k].vf[0][:, 2] < 330)])[0]).min(), 2)) for s, k, R2 in (('left', 'FJ2103', R), ('right', 'FJ2145', Room({}, (-125, -160, -50), (-5, 10, 420))))]


if __name__ == '__main__': run(world())
