"""What the check of the finished files still found: small folds, vessels a little way in bone, and twigs at the back of the shoulder that had lost the vessel they join."""
from kit import *
from s_ribs import tubes_of
STAGE = '9s'


def healed(v, f):
    """corners of faces that cut one another, and their neighbors, are evened out until nothing cuts"""
    v = v.copy(); e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]); near = [[] for _ in v]; [near[a].append(b) or near[b].append(a) for a, b in e]
    for turn in range(80):
        if turn == 0: hit = crossings(v, f, True); part = f[(cKDTree(v[hit]).query(v)[0] < 9)[f].any(1)] if len(hit) else f
        else: hit = crossings(v, part, True)
        if not len(hit): break
        hit = np.unique(np.concatenate([hit, *[near[i] for i in hit]]))
        for _ in range(2): v[hit] += .5 * (np.array([v[near[i]].mean(0) for i in hit]) - v[hit])
    return v


def heal(key, stage=STAGE):
    LIMIT[0] = stage; v, f = now(key); w = healed(v, f)
    each(stage, key, lambda *_: (w, f)); LIMIT[0] = STAGE; m = np.linalg.norm(w - v, axis=1); print(f'  {key}: crossings {crossings(v, f)} -> {crossings(w, f)}, {(m > .01).sum()} corners moved, at most {m.max():.2f}')


def off(W, key, bones, lo, hi, hold, others=(), room=.15, more=(), stiff=3., skin=False, first=None, stage=STAGE):
    """the tubes of a shape within a box are led off some bones, and off anything named by its part or key in `more`; where the room is too narrow the vessel is a little flatter, at least half as wide"""
    LIMIT[0] = stage
    R = Room({k: s for k, s in W.items() if (s.part in bones and s.kind in ('bone', 'cartilage', 'artery')) or s.part in more or s.key in more}, lo, hi); v, f = now(key); v = v if first is None else first(v); out = v.copy(); rules = {'bone': (room, 18.), 'cartilage': (room, 18.), 'artery': (0, 18.)} | {k: (.1, 14.) for k in more}
    for w, P, r in tubes_of(v, f, least=20):
        near = lambda Q: np.min([R.dist(q, Q, 9.)[0] - r for q in R.S] + ([R.under(Q)[0] - r] if skin else []), 0); d = lambda Q: float(near(Q).min())
        if d(P) > -.2: continue
        kept = [i for i in range(len(P)) if hold(P[i])] + [0, len(P) - 1]; Q = G.settle(P, stiff, beside(R, r, rules, list(others), 0, .05), sorted(set(kept)), 24); g = np.clip(1 + near(Q) / r, .5, 1); g[kept[-2:]] = 1; g = np.array([g[max(0, i - 3):i + 4].min() for i in range(len(g))]); g = G.soften(np.repeat(g[:, None], 3, 1), 3)[:, 0]; out[w] = bend(v[w], P, Q, r, 30., g); print(f'  {key} at {P[len(P) // 2].round(0).tolist()}: least room {d(P):.1f} -> {d(Q):.1f}, moved {np.linalg.norm(Q - P, axis=1).max():.1f}, thinned to {g.min():.2f}')
    n = crossings(v, f); each(stage, key, lambda *_: (out, f)); LIMIT[0] = stage + 'u'
    if crossings(out, f) > n: unfolded(stage + 'u', key, 12)
    LIMIT[0] = stage + 'v'
    if crossings(*now(key)) > n: heal(key, stage + 'v')
    LIMIT[0] = STAGE


def run(W0):
    LIMIT[0] = STAGE; W = current(W0)
    for k in ('FJ2102', 'FJ2144', 'FJ2121'): heal(k)
    off(W, 'FJ1993', ('right-clavicle', 'sternum'), (-45, -150, 1295), (0, -100, 1345), lambda p: p[2] < 1301); heal('FJ1993', '9t')
    off(W, 'FJ3658', ('second-lumbar-vertebra', 'spinal-discs', 'aorta'), (-30, -125, 950), (30, -85, 1022), lambda p: False); off(W, 'FJ3635', ('first-lumbar-vertebra', 'second-lumbar-vertebra', 'third-lumbar-vertebra', 'fourth-lumbar-vertebra'), (-60, -125, 960), (0, -50, 1060), lambda p: p[0] < -40 and p[2] > 1030, more=('right-ureter',))
    # two arteries between the ribs, that share a root, squeeze through between the esophagus and the spine; the right one also behind the azygos vein
    spine = ('spinal-discs', *(f'{n}-thoracic-vertebra' for n in ('third', 'fourth', 'fifth', 'sixth'))); root = A(0, -74.5, 1304.3); off(W, 'FJ1961', spine, (-25, -115, 1240), (35, -40, 1325), lambda p: False, more=('esophagus', 'FJ3416'), room=0.)
    LIMIT[0] = '9s'; a = now('FJ1961')[0]; b = np.load(f'{HERE}/tmp/reshaped/9s~FJ1961.npz')['FJ1961|v']; near = np.argsort(np.linalg.norm(a - root, axis=1))[:12]; go = (b - a)[near].mean(0); print('    the root moves by', go.round(1))
    off(W, 'FJ1975', spine, (-25, -110, 1270), (30, -40, 1325), lambda p: p[0] > 22, more=('esophagus',), room=0., first=lambda v: v + np.outer(1 - ease(np.linalg.norm(v - root, axis=1), 5, 28), go))
    # other places where a vessel held here lay in a bone, or in a vessel or nerve that it does not belong to
    off(W, 'FJ1991', ('right-rib-02', 'right-rib-03', 'right-rib-04'), (-70, -95, 1290), (0, -15, 1370), lambda p: False, room=.2)
    off(W, 'FJ1985', ('sternum',), (0, -205, 1195), (35, -130, 1312), lambda p: False, more=('left-chest-wall-arteries',)); off(W, 'FJ1994', ('sternum',), (-35, -205, 1195), (0, -130, 1312), lambda p: False, more=('right-chest-wall-arteries',))
    off(W, 'FJ1985', ('rib-cartilages', 'left-rib-09', 'left-rib-10', 'left-rib-11'), (70, -165, 985), (125, -85, 1065), lambda p: False, more=('descending-colon',), stage='9t')
    # the upper end of the left inferior epigastric vein, between the transverse colon and the rectus abdominis
    off(W, 'FJ3512', (), (8, -210, 995), (32, -180, 1040), lambda p: False, more=('transverse-colon', 'colon-bands'))
    # the deep femoral artery where it leaves in front of the vein
    for k, x, n in (('FJ2094', 1, 'left-femoral-vein'), ('FJ2203', -1, 'right-femoral-vein')): a, b = sorted((x * 55, x * 100)); off(W, k, (), (a, -150, 745), (b, -100, 800), lambda p: False, more=(n,))
    off(W, 'nerves:right-tibial-nerve', (), (-105, -75, 300), (-55, -20, 430), lambda p: False, more=('FJ2171', 'FJ2193')); off(W, 'FJ2173', ('right-tibia', 'right-talus', 'right-calcaneus'), (-65, -90, 35), (-20, -25, 135), lambda p: False, skin=True)
    # the branches round the knee and on the foot, out of the bones, on both sides
    from s_knee import twin
    for k, bones, lo, hi, more in (('FJ2080', ('femur',), (60, -115, 380), (125, -50, 440), ('FJ2124',)), ('FJ2083', ('femur',), (25, -120, 370), (85, -50, 435), ()), ('FJ2084', ('femur', 'tibia'), (35, -75, 365), (120, -40, 410), ()), ('FJ2077', ('tibia',), (35, -115, 325), (90, -35, 360), ()), ('FJ2081', ('cuboid-bone', 'calcaneus', 'navicular-bone', 'navicular', 'talus', 'lateral-cuneiform-bone', 'fifth-metatarsal-bone', 'fourth-metatarsal-bone'), (50, -200, -60), (140, -60, 20), ()), ('FJ2108', ('tibia',), (25, -125, 310), (115, -45, 365), ())):
        for key, side, x in ((k, 'left', 1), (twin(k), 'right', -1)): a, b = sorted((lo[0] * x, hi[0] * x)); off(W, key, tuple(f'{side}-{n}' for n in bones), (a, *lo[1:]), (b, *hi[1:]), lambda p: False, more=tuple(m if x > 0 else twin(m) for m in more), room=.3)
    # the great saphenous veins on the inner side of the lower thigh, where they ran outside the skin
    for k, x in (('FJ2103', 1), ('FJ2145', -1)):
        lo, hi = sorted((x * 2, x * 60)); R = Room(W, (lo, -125, 395), (hi, -30, 625), skip=(k,)); v, f = now(k); w, P, r = max(tubes_of(v, f, least=20), key=lambda t: len(t[1])); m = np.nonzero((P[:, 2] > 400) & (P[:, 2] < 615))[0]; i, j = m[0], m[-1]; p, q = P[i:j + 1], r[i:j + 1]; T = p.copy()
        for _ in range(4): d, g = R.under(T); push = np.clip(2.2 - (d - q), 0, 6); push = np.array([push[max(0, a - 6):a + 7].max() for a in range(len(push))]); s_ = np.arange(len(p)); T = T + G.soften(g * push[:, None], 4) * (ease(s_, 0, 25) * (1 - ease(s_, len(p) - 26, len(p) - 1)))[:, None]
        T = G.soften(T, 4) * 1.; e = (ease(s_, 0, 12) * (1 - ease(s_, len(p) - 13, len(p) - 1)))[:, None]; T = p * (1 - e) + T * e; X = P.copy(); X[i:j + 1] = T; print(f'  {k}: least cover of skin {(R.under(p)[0] - q).min():.1f} -> {(R.under(T)[0] - q).min():.1f}, moved {np.linalg.norm(T - p, axis=1).max():.1f}'); R.report(k + ' before', p, q, .3); R.report('  now', T, q, .3)
        each(STAGE, k, lambda *_: (bend(v, P, X, r, 12.), f)); heal(k, '9t')
    # the branches round the edge of the shoulder blade reach the suprascapular vessels again
    R = Room(W, (120, -100, 1270), (150, -30, 1320), skip=('FJ2251', 'FJ2250', 'FJ2221', 'FJ2222', 'FJ2273', 'FJ2274'))
    for keys, over, name, kind, pts, ends in (('FJ2221 FJ2273', 'FJ2251', '$-shoulder-arteries', 'artery', [(136.8, -48, 1296.5)], .55), ('FJ2222 FJ2274', 'FJ2250', '$-shoulder-veins', 'vein', [], .5)):
        v, f = now(keys.split()[0]); (_, P, r), = tubes_of(v, f, least=20); P, r = (P, r) if P[0, 1] < P[-1, 1] else (P[::-1], r[::-1]); _, Q, q = min(tubes_of(*now(over)), key=lambda t: cKDTree(t[1]).query(P[-1])[0]); goal = Q[cKDTree(Q).query(pts[-1] if pts else P[-1])[1]]; i = len(P) - 17                    # from where it still runs free of the shoulder blade
        X = way([P[i - 3], P[i], P[i + 6], P[-3], *[A(*p) for p in pts], goal]); X = X[G.nearest(X, P[i])[0]:]; rr = np.linspace(r[i], ends, len(X)); X = G.settle(X, 4., beside(R, rr, {'bone': (.3, 18.), 'muscle': None}, [], 2, .1), [0, 1, len(X) - 1], 16); R.report(f'{keys} led on by {G.arc(X)[-1]:.1f} mm to {over}', X, rr, .3); pair(STAGE, keys, name, kind, lambda v, f: run_on(v, f, X, rr))
        if kind == 'vein':                                                                   # the suprascapular vein turns into it in a round bend, not a corner
            Q, q = (Q, q) if np.linalg.norm(Q[-1] - X[-1]) < np.linalg.norm(Q[0] - X[-1]) else (Q[::-1], q[::-1]); b = len(Q) - 11; Y = way([Q[b - 3], Q[b], (Q[-6] * .7 + X[-7] * .3), X[-5], X[-9]], .7); Y = Y[G.nearest(Y, Q[b])[0]:]; Y = G.settle(Y, 3., beside(R, np.full(len(Y), .5), {'bone': (.3, 18.), 'muscle': None}, [], 2, .1), [0, 1, len(Y) - 2, len(Y) - 1], 16); R.report('  the suprascapular vein into it', Y, np.full(len(Y), .5), .3); [each(STAGE, k, lambda v, f: (lambda a, c: (a * (x, 1, 1), c[:, ::x]))(*run_on(v * (x, 1, 1), f[:, ::x], Y, np.linspace(q[b], .5, len(Y))))) for k, x in (('FJ2250', 1), ('FJ2302', -1))]
            X = X[:-5]; rr = rr[:-5]; pair(STAGE, keys, name, kind, lambda v, f: run_on(v, f, X, rr))
    off(W, 'FJ2250', (), (55, -125, 1320), (90, -80, 1360), lambda p: False, more=('FJ3479',), stage='9t')


if __name__ == '__main__': run(world())
