"""V2, V3: the anterior tibial artery out of the tibia, in front of the ankle; the anterior tibial vein led on beside it to the foot."""
from kit import *


def run(W):
    LIMIT[0] = '1a'; W0 = W; BACK = ('left-tibialis-anterior', 'left-extensor-digitorum-longus', 'left-foot-arteries')
    W = current(W); R = Room(W, (45, -165, -50), (125, -55, 340), skip=('FJ2065', 'FJ2183', 'FJ2073', 'FJ2081', 'FJ2066'))
    a = source('FJ2065'); d = source('FJ2073'); Pa, ra = middle(*a, (91, -74, 321), (71, -92, 5)); Pd, rd = middle(*d, (70, -90, 7), (91, -148, -24))
    i = G.nearest(Pa, (75.5, -95.2, 38))[0]; j = G.nearest(Pd, (76.5, -101, -2))[0]
    # the place of each point of the old line on the new one: down to z 38 one to one, below that by length
    old = np.vstack([Pa[:-3], Pd[6:]]); r = np.r_[ra[:-3], rd[6:]]; cut = len(Pa) - 3; u = G.resample(old, 1.); r = np.interp(np.linspace(0, 1, len(u)), G.arc(old) / G.arc(old)[-1], r); old = u
    i, j = G.nearest(old, (75.5, -95.2, 38))[0], G.nearest(old, (80, -106.5, -4.4))[0]; low = way([old[i], (78.6, -96.2, 30), (79.6, -96.4, 21), (79.2, -97.4, 11.5), (78.2, -100, 2.5), (78.6, -103.4, -2.2), old[j]]); T = old.copy(); T[i:j + 1] = G.resample(low, n=j - i + 1)
    thin = 1 - .2 * ease(-old[:, 2], -110, -35); top = G.nearest(old, (96, -87, 268))[0]; e = G.nearest(old, (85.2, -122.7, -10.7))[0]
    Q = R.course(T, r * thin, 7., hold=[0, *range(1, top - 8, 6), e, *range(e, len(old), 5)], rules={k: None for k in BACK[:2]} | {'left-ankle-retinacula': (.1, 6.), 'left-popliteal-artery': None, 'left-popliteal-vein': None, 'left-lower-leg-veins': None}); Q = blended(old, Q, top - 12, e, 12)
    R.report('artery before', old, r, .3); R.report('artery after', Q, r * thin, .3)
    pair('1a', 'FJ2065 FJ2130', '$-anterior-tibial-artery', 'artery', lambda v, f: (bend(v, old, Q, r, scale=thin), f))
    ids = {e['name']: e['id'] for e in bp3d.CATALOG if e['name'] in ('Right dorsalis pedis artery', 'Right lateral tarsal artery')}; print(ids)
    pair('1a', 'FJ2073 ' + ids['Right dorsalis pedis artery'], '$-foot-arteries', 'artery', lambda v, f: (bend(v, old, Q, r, scale=thin), f)); pair('1a', 'FJ2081 ' + ids['Right lateral tarsal artery'], '$-foot-arteries', 'artery', lambda v, f: (bend(v, old, Q, r, 30., scale=np.minimum(1, thin + .1)), f))
    # the vein: on along the outer side of the artery, then behind it to the first space of the foot, where the vein that goes through to the sole starts
    v = source('FJ2183'); Pv, rv = middle(*v, (97.4, -74.7, 323.7), (83, -90, 41)); k = G.nearest(Pv, (84.6, -89.4, 48))[0]; q = lambda z, o: Q[np.abs(Q[i - 30:, 2] - z).argmin() + i - 30] + o
    L = way([*Pv[k - 24:k + 1:6], q(36, (6.6, 3.2, 0)), q(24, (6.4, 2.4, 0)), q(12, (6.2, .4, 0)), q(3, (5.6, -1.2, 0)), q(-4, (4.8, -.8, 1)), q(-9, (4.2, 1, 1.)), q(-14, (3.8, 1.5, 1.)), q(-20, (3.6, 1, .8)), (92.6, -149.5, -23.2), (93.4, -152.6, -24.4)]); n0 = G.nearest(L, Pv[k])[0]
    LIMIT[0] = '1b'; W2 = current(W0); R2 = Room(W2, (60, -165, -50), (110, -75, 90), skip=('FJ2183',)); rr = np.interp(G.arc(L), [0, 24, G.arc(L)[-1]], [rv[k - 24], rv[k], .95])
    X = R2.course(L, rr, 5., hold=[*range(0, n0 + 1, 4), len(L) - 1], rules={'left-tibialis-anterior': None, 'left-ankle-retinacula': (.1, 5.), 'left-foot-veins': None}); X[:n0 + 1] = L[:n0 + 1]; X = np.vstack([X[:n0 + 1], G.soften(X[n0:], 2)[1:]]); R2.report('vein on', X, rr, .3)
    def on(v, f): P = X[n0:]; c = min(cuts(v, f, P[0], unit(P[1] - P[0])), key=lambda c: np.linalg.norm(c[1] - P[0])); P = P + (c[1] - P[0]) * (1 - ease(G.arc(P), 0, 10))[:, None]; s = np.interp(G.arc(P), [0, 8], [(c[0] / np.pi) ** .5, 0]); w = ease(G.arc(P), 0, 10); return lengthened(v, f, P[0], unit(P[1] - P[0]), P, np.where(w < 1, (c[0] / np.pi) ** .5 * (1 - w) + rr[n0:] * w, rr[n0:]), 5)
    pair('1b', 'FJ2183 FJ2193', '$-lower-leg-veins', 'vein', on)


if __name__ == '__main__': run(world())
