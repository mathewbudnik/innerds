"""V5, V20 (shoulder), V25 (thoracodorsal arteries): subclavian and axillary vein and artery out of the clavicle, through the gap between it and the first rib; the suprascapular vessels over the notch and down the back of the shoulder blade."""
from kit import *


def under_clavicle(W0, side, s, vk, ak, more):
    LIMIT[0] = '5a'; W = current(W0); X = A(s, 1, 1); box = sorted((s * 25, s * 135)); lo, hi = (box[0], -150, 1285), (box[1], -60, 1380); own = {f'{side}-subclavian-vein', f'{side}-subclavian-artery', f'{side}-axillary-artery', f'{side}-cephalic-vein', f'{side}-shoulder-veins', f'{side}-shoulder-arteries', f'{side}-armpit-lymph-nodes'}
    # the cords of the nerves give way a little upward and back, all together, so that vein and artery both fit in front of them
    key = f'nerves:{side}-brachial-plexus'; aside = lambda v: v + (ease(np.abs(v[:, 0]), 56, 74) * (1 - ease(np.abs(v[:, 0]), 88, 106)))[:, None] * (0, 4.8, 3.2); nv, nf = each('5a', key, lambda v, f: (aside(v), f)); W[key] = Shape(key, f'{side}-brachial-plexus', 'nerve', lambda: (nv, nf), nv.min(0), nv.max(0)); W.pop(next(k for k in W if k.startswith(key + ':')))
    def line(keys, a, m, b):
        S, Z = [middle(*source(k), p, q) for k, p, q in ((keys[0], A(*a) * X, A(*m) * X), (keys[1], A(*m) * X, A(*b) * X))]; c = np.abs(S[0][:, 0]) < 79.5; d = np.abs(Z[0][:, 0]) > 85; L = np.vstack([S[0][c], Z[0][d]]); r = np.r_[S[1][c], Z[1][d]]; P = G.resample(L, 1.); r = np.interp(np.linspace(0, 1, len(P)), G.arc(L) / G.arc(L)[-1], r); return np.vstack([P[:1], G.soften(P, 3)[1:-1], P[-1:]]), G.soften(np.stack([r] * 3, 1), 4)[:, 0]
    R = Room(W, lo, hi, skip=own); rules = {'muscle': (0, .5), f'{side}-subclavius': (0, 1.), f'{side}-serratus-anterior': None, f'{side}-chest-wall-veins': None, f'{side}-chest-wall-arteries': None}
    def lay(P, r, pts, a, b, soft, stiff, extra=None):
        at = lambda x: int(np.abs(np.abs(P[:, 0]) - x).argmin()); i, j = at(a), at(b); T = P.copy(); T[i:j + 1] = G.resample(way([P[i - 3], P[i], *[A(*p) * X for p in pts], P[j], P[j + 3]]), n=j - i + 7)[3:-3]; rr = rules
        def near(Y):
            C = [c[:4] for c in R.touching(Y, r, rr)]
            if extra is not None:
                d, k = cKDTree(extra[0]).query(Y); x = r + extra[1][k] + .4 - d; m = x > 0
                if m.any(): C.append((np.nonzero(m)[0], x[m], unit(Y[m] - extra[0][k[m]]), np.full(m.sum(), 10.)))
            return tuple(np.concatenate([c[n] for c in C]) for n in range(4)) if C else (np.zeros(0, int), np.zeros(0), np.zeros((0, 3)), np.zeros(0))
        return blended(P, G.settle(T, stiff, near, [*range(0, i, 5), *range(j, len(P), 5)], 16), i - 2, j + 2, soft)
    e1, e2 = ((26, -116, 1345), (82, -112, 1332)) if s > 0 else ((26, -117, 1345), (79, -112, 1332)); Pv, rv = line(vk, e1, e2, (155, -110, 1238))
    Qv = lay(Pv, rv, [(62, -108, 1339.5), (68, -104.5, 1337), (74, -100.5, 1331.5), (80, -98.5, 1326), (86, -101.5, 1323.5), (92, -105.5, 1324.5)], 52, 104, 8, 9.)
    Pa, ra = line(ak, (24, -95, 1341) if s > 0 else (27, -98, 1347), (78, -101, 1338) if s > 0 else (75, -104, 1339), (140, -85, 1250))
    Qa = lay(Pa, ra, [(68, -100.5, 1343), (74, -97, 1341), (80, -94.5, 1335.5), (86, -95, 1330.8)], 56, 100, 8, 7., (Qv, rv))
    for n, P, Q, r in (('vein', Pv, Qv, rv), ('artery', Pa, Qa, ra)): m = np.abs(P[:, 0]) < 112; R.report(f'{side} {n} before', P[m], r[m], .3); R.report(f'{side} {n} after', Q[m], r[m], .3)
    d, k = cKDTree(Qv).query(Qa); print('  artery to vein, wall to wall', round(float((d - ra - rv[k]).min()), 1)); K = W[{1: 'FJ3237', -1: 'FJ3362'}[s]]; rib = W[{1: 'FJ3228', -1: 'FJ3334'}[s]]
    for n, Q, r in (('vein', Qv, rv), ('artery', Qa, ra)): print(f'  {n} wall to clavicle', (R.dist(K, Q, 20.)[0] - r).min().round(1), 'to first rib', (R.dist(rib, Q, 20.)[0] - r).min().round(1))
    for q in vk: each('5a', q, lambda v, f: (bend(v, Pv, Qv, rv, 25.), f))
    for q in ak: each('5a', q, lambda v, f: (bend(v, Pa, Qa, ra, 25.), f))
    for q, w in more: P, Q, r = (Pv, Qv, rv) if w == 'v' else (Pa, Qa, ra); each('5a', q, lambda v, f: (bend(v, P, Q, r, 25.), f))
    return Qv, rv, Qa, ra


def suprascapular(W0, side, s, ak, vk, Qv, rv):
    """behind the clavicle, over the notch (the nerve lies in it), close to the bone under the supraspinatus, round the outer edge of the spine and down under the infraspinatus"""
    LIMIT[0] = '5b'; W = current(W0); X = A(s, 1, 1); lo, hi = sorted((s * 35, s * 146)); R = Room(W, (lo, -120, 1270), (hi, -25, 1365), skip=(ak, vk, f'{side}-external-jugular-vein')); rules = {'muscle': (0, .15), f'{side}-supraspinatus': None, f'{side}-infraspinatus': None, 'bone': (.35, 18.), f'{side}-armpit-lymph-nodes': None}
    v, f = now(ak); L = G.centre_line((v, f), step=1.); L = L if abs(L[0, 0]) < abs(L[-1, 0]) else L[::-1]; P, r = middle(v, f, L[0], L[-1]); i = int(np.abs(np.abs(P[:, 0]) - 73).argmin())
    T = way([*P[:i + 1:6], P[i], *[A(*p) * X for p in ((82, -85, 1345.5), (87, -81, 1341), (92, -75.5, 1335.5), (98, -69, 1334.5), (103, -65, 1333.7), (108, -61, 1332.8), (114, -57, 1328), (122, -53.6, 1322.5), (130, -49.5, 1318.4), (136, -47, 1314), (138, -47.5, 1308), (136, -46, 1302), (130, -44.6, 1298.4), (122, -43, 1296), (114, -36, 1295))]]); a = G.arc(T); ra = np.interp(a, [0, 5, a[-1] * .45, a[-1] * .7, a[-1]], [r[2], .8, .75, .6, .3]); m = G.nearest(T, P[i])[0]
    Q = G.settle(T, 4., beside(R, ra, rules, [], 4), [*range(0, 5), len(T) - 1], 24); R.report(f'{side} suprascapular artery', Q, ra, .2, rules)
    j = int(np.abs(np.abs(Qv[:, 0]) - 65).argmin()); t = unit(Qv[j + 1] - Qv[j]) * np.sign(s * (Qv[j + 1] - Qv[j])[0]); up = unit(A(0, .35, 1) - t * (A(0, .35, 1) @ t)); o = Qv[j] + up * (rv[j] - 1.)
    T = way([o, o + up * 1.8 + t * 1.2, *[A(*p) * X for p in ((72, -100, 1347), (80, -90.5, 1347.5), (87, -78.5, 1343), (92, -72.6, 1336.2), (98, -66.6, 1335), (103, -62.6, 1335), (108, -58.8, 1334), (114, -55, 1329.5), (122, -51.6, 1324.2), (130, -47.4, 1320), (136.4, -44.8, 1314), (138.6, -45.6, 1307), (137.4, -46, 1300), (135.6, -46.6, 1292), (138, -47.6, 1284))]]); a = G.arc(T); rr = np.interp(a, [0, a[-1] * .6, a[-1]], [.95, .85, .45])
    Y = G.settle(T, 4., beside(R, rr, rules, [(Q, ra)], 6), [*range(0, 4), len(T) - 1], 24); R.report(f'{side} suprascapular vein', Y, rr, .2, rules)
    redraw('5b', ak, [(Q, ra, 9, 'flat', 'round')]); redraw('5b', vk, [(Y, rr, 9, 'flat', 'round')])


def run(W):
    l = under_clavicle(W, 'left', 1, ('FJ3486', 'FJ2217'), ('FJ3479', 'FJ2216'), [('FJ2252', 'a')])
    r = under_clavicle(W, 'right', -1, ('FJ3587', 'FJ2269'), ('FJ3579', 'FJ2268'), [('FJ2304', 'a')])
    suprascapular(W, 'left', 1, 'FJ2251', 'FJ2250', *l[:2]); suprascapular(W, 'right', -1, 'FJ2303', 'FJ2302', *r[:2])
    # the artery to the latissimus dorsi thins out in the muscle in place of ending square in front of it
    X = way([(137.6, -65.1, 1207.9), (138.2, -64.5, 1202), (139, -62.8, 1193), (140.3, -60.4, 1184), (141.6, -57.6, 1175)]); pair('5b', 'FJ2253 FJ2305', '$-shoulder-arteries', 'artery', lambda v, f: run_on(v, f, X[:: 2], np.interp(G.arc(X[::2]), [0, 12, G.arc(X)[-1]], [.82, .62, .3])))


if __name__ == '__main__': run(world())
