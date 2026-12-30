"""V4: the perforating arteries and veins of the thigh, whole, from the deep femoral vessels round the inner back of the femur and through the adductor magnus into the muscles behind it; the last end of the deep femoral artery beside, not in, the femoral vein."""
from kit import *


def run(W):
    LIMIT[0] = '3a'; W0 = W; W = current(W); D = middle(*source('FJ2094'), (66, -122, 800), (66, -101, 520)); P, r = D; tip = A(62.55, -89.8, 512.2); P = np.vstack([P[:-2], G.resample(np.array([P[-2], tip]), 1.)[1:]]); r = np.interp(np.arange(len(P)), np.arange(len(r)), r)
    R = Room(W, (45, -125, 495), (95, -75, 560), skip=('FJ2094', 'FJ2090', 'FJ2190')); i = int(np.abs(P[:, 2] - 533).argmin()); s = G.arc(P); T = P + np.outer(ease(s, s[i], s[-1]), (7.6, -.6, 0))
    Q = R.course(T, r, 4., hold=[*range(0, i, 5), len(P) - 1], rules={k: None for k in ('left-vastus-medialis', 'left-adductor-longus', 'left-adductor-magnus')}); Q = blended(P, Q, i - 2, len(P) + 40, 5)
    R.report('end of the deep femoral artery before', P[i:], r[i:], .3); R.report('after', Q[i:], r[i:], .3)
    pair('3a', 'FJ2094 FJ2203', '$-femoral-artery', 'artery', lambda v, f: (np.where(v[:, 2:] < 536, bend(v, P, Q, r, 12.), v), f))
    for k in ('FJ2090 FJ2127', 'FJ2190 FJ2192'):
        for key, side in zip(k.split(), ('left', 'right')): store('3a', key, np.zeros((0, 3)), np.zeros((0, 3), int), 'artery' if key in ('FJ2090', 'FJ2127') else 'vein', f'{side}-femoral-' + ('artery' if key in ('FJ2090', 'FJ2127') else 'vein'))      # the short hooks go; what follows takes their place, with the same roots
    # the crest on the back of the femur at each height
    fv, ff = W['FJ3259'].vf; crest = lambda z: (lambda q: q[q[:, 1].argmax()])(max(cuts(fv, ff, A(100, -90, z), A(0, 0, 1)), key=lambda c: c[0])[2])
    LIMIT[0] = '3b'; W = current(W0); R = Room(W, (55, -140, 470), (130, 0, 735), skip=('left-femoral-vein:trunk',)); SOFT = {'muscle': None, 'tendon': (0, .5), 'bone': (.9, 18.), 'left-obturator-nerve': None, 'left-thigh-lymph-vessels': None, 'duct': None}
    roots = {}
    for key in ('FJ2090', 'FJ2190'):
        v, f = source(key); b = bodies(v, f)
        for u in np.unique(b):
            a = compact(v, f[np.isin(f[:, 0], np.nonzero(b == u)[0])]); L = G.centre_line(a, step=1.); L = L if L[0, 1] < L[-1, 1] else L[::-1]; roots.setdefault(key, []).append(middle(*a, L[0], L[-1]))
        roots[key].sort(key=lambda q: -q[0][0, 2])
    # where they leave the trunk: the first and second artery pass close to the inner side of the shaft 123 and 179 mm below the top of the greater trochanter, as published for men; the others follow at like distances
    TOP = float(fv[fv[:, 0] > 120][:, 2].max()); ROOT = (TOP - 109.5, TOP - 173, TOP - 219, TOP - 262); trunk = {'artery': (Q, r), 'vein': middle(*source('FJ2099'), (60, -128, 800), (76, -106, 512))}; print('  top of the greater trochanter', round(TOP, 1), 'roots at', np.round(ROOT, 1))
    tubes = {'artery': [], 'vein': []}; lines = {}
    for n in range(4):
        laid = []
        for kind, key, w in (('artery', 'FJ2090', 1.), ('vein', 'FJ2190', 1.25)):
            H, hr = roots[key][n]; m = int(len(H) * .55); dz = 0 if kind == 'artery' else -5.5; L0, R0 = trunk[kind]; o0 = np.abs(L0[:, 2] - H[0, 2]).argmin(); o1 = np.abs(L0[:, 2] - ROOT[n] + (0 if kind == 'artery' else 3)).argmin(); H = H + L0[o1] - L0[o0]; H[0] = L0[o1]; z0 = H[0, 2]; c = crest(z0 - 18); big = (1., 1.06, .96, .9)[n]
            c1, c2 = c + (-5.6, .6, 0), c + (-3.5, 7.5, 0); back = [H[0], H[m // 2], H[m], (*((H[m][:2] + c1[:2]) / 2 + (0, 1)), z0 - 8 + dz * .3), (*c1[:2], z0 - 16 + dz), (*c2[:2], z0 - 23 + dz)]
            low = (c[0] - 8, c[1] + 15, z0 - 36 + dz); T = way([*back, low, (c[0] - 11, c[1] + 21, z0 - 52 + dz), (c[0] - 12, c[1] + 25, z0 - 70 + dz)]); s = G.arc(T); f1 = G.nearest(T, back[-1])[0]
            rr = np.minimum(w * big * np.interp(s, [0, 4, 11, s[f1], s[f1] + 3, s[-1]], [1.5, 1.45, 1.2, 1.05, .8, .42]), .68 * R0[o1]); other = lambda P: [(l, q) for l, q in laid]
            def lay(T, rr, hold, st=9., clear=0):
                skip = {'left-femoral-artery': None} if kind == 'artery' else {}; Rk = R.course
                near0 = G.settle
                def near(P):
                    C = [c[:4] for c in R.touching(P, rr, SOFT | ({'left-femoral-artery': (.3, 30.)} if kind == 'vein' else {}))]; a = G.arc(P)
                    for L, q in laid:
                        d, k = cKDTree(L).query(P); x = rr + q[k] + .35 - d; m = (x > 0) & (a > 6)
                        if m.any(): C.append((np.nonzero(m)[0], x[m], unit(P[m] - L[k[m]]), np.full(m.sum(), 9.)))
                    C = [tuple(y[c[0] > clear] for y in c) for c in C]; C = [c for c in C if len(c[0])]
                    return tuple(np.concatenate([c[j] for c in C]) for j in range(4)) if C else (np.zeros(0, int), np.zeros(0), np.zeros((0, 3)), np.zeros(0))
                return G.settle(T, st, near, hold, 16)
            X = lay(T, rr, [0, 1], clear=4); k_ = np.linalg.norm(np.gradient(G.tangent(X), axis=0), axis=1)[3:-3]; print('    sharpest bend: radius', round(float(1 / k_.max()), 1), 'mm at', X[3 + k_.argmax()].round()); laid.append((X, rr)); j = f1; t = unit(X[j + 1] - X[j - 1])
            B = way([X[j - 4], X[j - 1], X[j] + t * 2.5 + (1., .3, 0), (c[0] + 4, c[1] + 8.5, X[j, 2] - 7), (c[0] + 11, c[1] + 6.5, X[j, 2] - 13), (c[0] + 17, c[1] + 3.5, X[j, 2] - 21)]); br = np.minimum(w * big * np.interp(G.arc(B), [0, 5, G.arc(B)[-1]], [.86, .78, .4]), rr[j] * .95)
            Y = lay(B, br, [0, 1, 2, 3, 4], 4., clear=6); laid.append((Y, br)); R.report(f'{n + 1} {kind}', X, rr, .3, SOFT); R.report(f'{n + 1} {kind} outer branch', Y, br, .3, SOFT)
            tubes[kind] += [drawn(X, rr, 9), drawn(Y, br, 7)]; lines[f'{kind} {n + 1}'] = dict(length=round(float(G.arc(X)[-1]), 1), below_trochanter=round(TOP - X[np.argmax(cKDTree(fv).query(X)[0] - rr < 5), 2], 1))
    print(lines)
    for kind in tubes: v, f = joined(tubes[kind]); new('3b', f'femoral-{kind}~perforating', f'$-femoral-{kind}', kind, v, f)


if __name__ == '__main__': run(world())
