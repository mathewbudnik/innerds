"""Vessels of other pieces that ran through the new ligaments, led past them as in life (mm, the left side; the right one is seen in a mirror).

    course(v, f, start, reach)        the middle line of a vessel from the place `start` on, `reach` mm along it, and where on it each point of the vessel belongs
    led(v, f, start, reach, way ...)  the vessel with this stretch drawn along the points `way`; its width stays, and past the stretch nothing moves
    tube(line)                        a new round tube along a few places
    vessels(S)                        the shapes no other piece holds: they go into this piece's reshaped.npz
    vessels_of_others(S)              the shapes models/body/vessel-mends holds: they go into models/body/last-mends/lower/for-the-team.npz
"""
from kit import *
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra


def course(v, f, start, reach, step=1.2):
    e = np.vstack([f[:, :2], f[:, 1:], f[:, ::2]]); w = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1); L = coo_matrix((w, (e[:, 0], e[:, 1])), (len(v), len(v))).tocsr(); s = np.linalg.norm(v - np.asarray(start, float), axis=1).argmin()
    g = dijkstra(L, directed=False, indices=s); P, R, at = [], [], []
    for t in np.arange(step * .8, reach + 3 * step, step):                                                     # rings of points equally far from the start: their middles
        x = g[f]; k = (x.min(1) < t) & (x.max(1) >= t) & np.isfinite(x).all(1); a, b = f[k], x[k]; seg = []
        for i, j in ((0, 1), (1, 2), (2, 0)): on = (b[:, i] < t) != (b[:, j] < t); u = (t - b[:, i]) / np.where(b[:, j] == b[:, i], 1, b[:, j] - b[:, i]); seg.append((on, v[a[:, i]] + (v[a[:, j]] - v[a[:, i]]) * u[:, None]))
        on, q = np.stack([z[0] for z in seg], 1), np.stack([z[1] for z in seg], 1); q = q[on].reshape(-1, 2, 3)
        if not len(q): break
        key = np.round(q.reshape(-1, 3) / .002).astype(int); _, i = np.unique(key, axis=0, return_inverse=True); i = i.ravel().reshape(-1, 2); lab = pieces(i.max() + 1, np.c_[i, i[:, 1]])[i[:, 0]]; best = []
        for l in np.unique(lab): z = q[lab == l]; h = np.linalg.norm(z[:, 1] - z[:, 0], axis=1); m = z.mean(1); c = (m * h[:, None]).sum(0) / max(h.sum(), 1e-9); best.append((np.linalg.norm(c - (P[-1] if P else v[s])), c, (np.linalg.norm(m - c, axis=1) * h).sum() / max(h.sum(), 1e-9)))
        _, c, r = min(best, key=lambda z: z[0]); P.append(c); R.append(r); at.append(t)
    P, R, at = np.vstack([v[s], P]), np.r_[R[0], R], np.r_[0, at]
    for _ in range(3): P[1:-1] = .5 * P[1:-1] + .25 * (P[:-2] + P[2:]); R[1:-1] = .5 * R[1:-1] + .25 * (R[:-2] + R[2:])
    u = np.full(len(v), np.nan); i = np.flatnonzero(g < reach + 2 * step)                                        # and each point's place on that line
    a, d = P[:-1], P[1:] - P[:-1]; z = np.clip(((v[i, None] - a) * d).sum(2) / (d ** 2).sum(1), 0, 1); far = np.linalg.norm(v[i, None] - a - z[..., None] * d, axis=2) + np.where(abs(at[:-1][None] + step / 2 - g[i, None]) > 7, 1e3, 0); k = far.argmin(1); u[i] = k + z[np.arange(len(i)), k]
    return P, R, u


def turned(a, b):
    """for each pair of directions the turn that takes the one into the other by the shortest way"""
    c = np.cross(a, b); w = (a * b).sum(-1); K = np.zeros(a.shape[:-1] + (3, 3)); K[..., 0, 1], K[..., 0, 2], K[..., 1, 0], K[..., 1, 2], K[..., 2, 0], K[..., 2, 1] = -c[..., 2], c[..., 1], c[..., 2], -c[..., 0], -c[..., 1], c[..., 0]
    return np.eye(3) + K + K @ K / (1 + w)[..., None, None]


def led(v, f, start, reach, way, fixed=False, slim=None):
    """way: places the vessel is to pass, from the start on; fixed: the start stays where it is; slim: (mm, share), the start runs out to this share of its width over so many mm"""
    P, R, u = course(v, f, start, reach); n = len(P); keep = n - 3; was = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[:keep + 1], axis=0), axis=1))]
    c = curve(np.vstack([[P[0]] if fixed else np.zeros((0, 3)), way, P[keep:keep + 3]]), 600); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]; end = s[np.linalg.norm(c - P[keep], axis=1).argmin()]
    Q = P.copy(); Q[:keep + 1] = np.stack([np.interp(was / was[-1] * end, s, c[:, k]) for k in range(3)], 1)     # the stretch shared out evenly
    T = lambda X: unit(np.gradient(X, axis=0)); M = turned(T(P), T(Q)); M[keep:] = np.eye(3); i = np.flatnonzero(np.isfinite(u) & (np.nan_to_num(u, nan=1e9) < keep)); a = np.minimum(u[i].astype(int), n - 2); z = (u[i] - a)[:, None]
    p, q, m = P[a] * (1 - z) + P[a + 1] * z, Q[a] * (1 - z) + Q[a + 1] * z, M[a] * (1 - z[..., None]) + M[a + 1] * z[..., None]; o = v[i] - p
    if slim: far = was[a] * (1 - z[:, 0]) + was[a + 1] * z[:, 0]; o = o * (slim[1] + (1 - slim[1]) * ease(far, 0, slim[0]) ** .7)[:, None]
    out = v.copy(); out[i] = q + np.einsum('nij,nj->ni', m, o); return out, f


def tube(line, step=1., k=16):
    """a closed tube with a round section along a smooth curve through a few places (x, y, z, half width); both ends run out round, the thin one tapering"""
    n = int(np.linalg.norm(np.diff(np.array(line)[:, :3], axis=0), axis=1).sum() / step); c = curve(line, n); C, r = c[:, :3], c[:, 3].copy(); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
    thin = s if r[0] < r[-1] else s[-1] - s; r *= .45 + .55 * ease(thin, 0, 9); T = unit(np.gradient(C, axis=0)); u = unit(np.cross(T[0], (0, 0, 1) if abs(T[0, 2]) < .9 else (1, 0, 0))); U = [u]
    for t in T[1:]: u = unit(u - (u @ t) * t); U.append(u)                                                       # carried along without a twist
    U = np.array(U); W = np.cross(T, U); a = np.arange(k) * 2 * np.pi / k; h = np.radians([75, 50, 25])          # and three rings and a point round off each end
    C = np.vstack([C[0] - T[0] * r[0] * np.sin(h)[:, None], C, C[-1] + T[-1] * r[-1] * np.sin(h[::-1])[:, None]]); q = np.r_[r[0] * np.cos(h), r, r[-1] * np.cos(h[::-1])]; U, W = [np.vstack([X[:1].repeat(3, 0), X, X[-1:].repeat(3, 0)]) for X in (U, W)]
    v = (C[:, None] + q[:, None, None] * (np.cos(a)[None, :, None] * U[:, None] + np.sin(a)[None, :, None] * W[:, None])).reshape(-1, 3); m = len(C); i, j = np.meshgrid(np.arange(m - 1), np.arange(k), indexing='ij'); p = lambda i, j: (i * k + j % k).ravel()
    a, b = m * k, m * k + 1; f = np.vstack([np.c_[p(i, j), p(i, j + 1), p(i + 1, j + 1)], np.c_[p(i, j), p(i + 1, j + 1), p(i + 1, j)], [(a, (x + 1) % k, x) for x in range(k)], [(b, (m - 1) * k + x, (m - 1) * k + (x + 1) % k) for x in range(k)]])
    return np.vstack([v, C[3] - T[0] * r[0], C[-4] + T[-1] * r[-1]]), f


# the ascending branches of the lateral circumflex artery and vein: in front of the capsule and behind the straight muscle of the thigh, not under the capsule
CIRCUMFLEX = dict(artery=((111.2, -102.1, 835.7), 73, [(104.6, -103.9, 834.5), (104.4, -104.4, 830.5), (104.4, -104.3, 826.4), (104.4, -103.2, 822.5), (104.5, -101.7, 818.7), (105.4, -100, 815.2), (107.5, -98.1, 812.2), (110, -96.8, 809.3), (112.3, -96.4, 805.9), (114.3, -96.1, 802.4), (115.5, -95.8, 798.6), (115.6, -95.7, 794.5), (115.6, -95.4, 790.5), (114.9, -95.3, 786.5), (112, -96.2, 784), (108.7, -96, 781.2), (105.9, -95.1, 778.2), (103.9, -93.7, 774.7), (101.1, -92.2, 772.4)]),
                  vein=((111.8, -60.8, 791.1), 86, [(111.8, -60.8, 791.1), (113.3, -62, 794.4), (118.4, -67.7, 806), (120.2, -74, 811.6), (122.6, -83, 814.8), (122.8, -87.5, 814.4), (121.3, -94.4, 809.6), (111.4, -104.3, 794.6), (107, -106.3, 788.6)]))

# the veins of the pelvis past the new ligament, each laid anew as one smooth round tube: middle line and half width at a few places (x, y, z, half width).
# The lower gluteal one leaves the pelvis in front of the ligament's upper edge, turns down at its outer edge beside its artery, on the inner side of the sciatic nerve, and keeps the place where the obturator vein enters it;
# the pudendal one passes in front of the ligament and opens where the upper gluteal vein begins; the lower ends of the inner iliac vein end in front of the sacrum, where they stood behind it as loose pieces. For each side its own: the veins of this body are not alike.
# The lines are wires pushed clear of ligament, nerves, arteries and bone; none bends tighter than 4.6 times its half width.
PELVIC = dict(
    left=dict(FJ3513=[(63.8, -32.8, 760.4, 1.16), (65.1, -29.3, 771.8, 1.16), (66.3, -24.9, 784.4, 1.16), (66.7, -20.8, 795.7, 1.2), (65.3, -19.4, 808.8, 1.47), (61.3, -23.6, 819.1, 1.7), (54.7, -31.5, 824.9, 1.92), (45.7, -41.2, 827.3, 2.02), (37.1, -48.9, 829.9, 2.18), (29.6, -51.5, 840.4, 2.45), (23.9, -52.9, 850.9, 2.5), (18.1, -56.9, 862.3, 2.55), (16, -61, 869, 2.3), (15, -63.3, 875, 1.9)],
              FJ3525=[(22.4, -30.9, 851.6, 1.75), (27.4, -28.2, 843.9, 1.6), (33.6, -21.9, 833.2, 1.5), (39.6, -22.6, 822.9, 1.42), (42.1, -25.3, 811.5, 1.3), (39.8, -28.1, 798.6, 1.19), (34.2, -29.9, 788.2, 0.91), (26.3, -32.3, 779.6, 0.87), (17.3, -37.2, 773.3, 0.87), (10, -45.7, 766, 0.87), (4.7, -56, 763.5, 0.87), (0.2, -66.7, 766.2, 0.87), (-3.5, -78.5, 771.6, 0.85), (-6.3, -89.2, 776.3, 0.8)],
              FJ3471=[(22.9, -30.9, 795.1, 1.16), (26.2, -30.6, 803.5, 1.26), (28.8, -30, 812.1, 1.5), (30.1, -28.5, 820.9, 1.63), (28.8, -25.8, 830.9, 1.73), (25.8, -24.7, 839.4, 1.87), (22.3, -26.9, 847.3, 2.11), (20.7, -30.6, 855.4, 2.22)],
              FJ3470=[(11.1, -15.6, 825, 1.58), (14.6, -15.8, 833.3, 1.64), (17.7, -17.1, 841.8, 1.74), (19.4, -20.3, 850.1, 1.92), (19.7, -24.2, 856.5, 2.13), (19.3, -30.7, 862.7, 2.32), (19.4, -37.8, 868.4, 2.4), (19.9, -44.4, 874.6, 2.41)]),
    right=dict(FJ3606=[(63.5, -32.6, 760.6, 0.57), (65.5, -28.5, 773.4, 0.69), (67.2, -23.6, 787.5, 0.86), (67.2, -20.3, 800.5, 1.13), (64.3, -21, 813.6, 1.47), (56.9, -29, 823.5, 1.74), (47.8, -38.3, 827, 1.95), (37.8, -48.6, 830.8, 2.17), (32.5, -53.9, 841.8, 2.41), (30.9, -58.6, 854.3, 2.44), (27.9, -69.5, 864, 2.44), (25, -75.5, 870.5, 2.2), (23.2, -79, 876.5, 1.8)],
               FJ3610=[(29.5, -44.5, 853.5, 1.8), (31.9, -39.6, 847.6, 1.75), (32.6, -28.3, 836, 1.42), (35.9, -24, 828.9, 1.31), (39.8, -22.9, 820.9, 1.21), (41.9, -25, 812.4, 1.15), (41.6, -28.7, 804.2, 1.04), (39.6, -33.3, 796.7, 0.95), (35.8, -39, 788.7, 0.91), (31.9, -44.1, 782.3, 0.91), (27.9, -49.4, 776.2, 0.9), (23.7, -55, 770.4, 0.88), (19.5, -61.4, 765.7, 0.88), (15.5, -69.1, 764, 0.88), (11.5, -78.6, 765.9, 0.88), (8.8, -86.5, 769.4, 0.88), (6.6, -94.4, 773.1, 0.86), (4.4, -102.3, 776.7, 0.81)],
               FJ3572=[(25.6, -32.4, 800.6, 1.33), (25.6, -32.9, 812.6, 1.47), (25.8, -33.6, 824.6, 1.59), (26.2, -34.7, 835, 1.91), (26.7, -36.7, 846.8, 2.2), (27.2, -41, 857.5, 2.2)],
               FJ3571=[(22.2, -23.1, 820.3, 1.5), (22.7, -24.6, 829.2, 1.51), (23.1, -25.9, 836.6, 1.58), (23.7, -28.3, 845.2, 1.89), (24.4, -32, 853.4, 2.11), (25.5, -37.6, 860.3, 2.35), (26.8, -43.1, 865.3, 2.58), (27.3, -48.5, 872.3, 2.68)]))

# the small saphenous vein: behind the outer ankle over the straps that hold the fibularis tendons and outside the ligament from fibula to heel, not under them; the end of the fibular artery: beneath that ligament, on the heel bone, running out thin
SAPHENOUS = (111.6, -86.4, -34.7), 91, [(111.6, -86.4, -34.7), (109.8, -83.5, -35.3), (107, -80.1, -36.8), (106.8, -75.9, -36.8), (106.4, -71.7, -36.8), (105.7, -67.6, -37), (104.4, -63.8, -37), (102.5, -60.1, -36.4), (101, -56.2, -36), (98.8, -52.9, -35.2), (96.6, -49.9, -33.2), (95, -46.9, -30.8), (94.7, -43.9, -27.8), (93.7, -42.3, -24.1), (93.2, -42.2, -19.9), (91.4, -42.2, -16.2), (88.6, -42.2, -13.1), (86, -42.4, -9.9), (84.6, -42.7, -5.9), (83.9, -43, -1.7), (83.2, -43.2, 2.5)]
FIBULAR = (94, -68, -36.5), 36, [(89.4, -60.8, -35.2), (87.1, -57.5, -34.1), (85.4, -53.6, -32.7), (83.6, -50.5, -30.8)]


def vessels(S):
    """the vessels no other piece bends, for this side (in the mirror for the right one)"""
    import glb
    art, vein = dict(left=('FJ2091', 'FJ2188'), right=('FJ2195', 'FJ2201'))[S.name]; out = {art: led(*source(art, S.mirror), *CIRCUMFLEX['artery']), vein: led(*source(vein, S.mirror), *CIRCUMFLEX['vein'])}
    for key, line in PELVIC[S.name].items(): out[key] = tube(line)
    v, f = next(weld(v * 1000 * [-1 if S.mirror else 1, 1, 1], f[:, ::-1] if S.mirror else f) for n, _, v, f in glb.meshes(f'{ROOT}/models/body/pelvis-vessels/pelvis-vessels.glb') if n == f'{S.name}-gluteal-arteries')
    at, much = dict(left=((49, -23, 825), .9), right=((48, -22, 821), 1.9))[S.name]; w = np.exp(-((v - at) ** 2).sum(1) / (2 * 6. ** 2)); out[f'pelvis-vessels:{S.name}-gluteal-arteries'] = v - np.outer(much * w, (0, 1, 0)), f      # the trunk of the lower one clear of the upper edge; its small branch to the tail bone goes through the ligament, as in life
    return out


def vessels_of_others(S):
    """the two that the piece vessel-mends holds: from its shapes to this piece's wish (models/body/last-mends/lower/for-the-team.npz)"""
    d = np.load(f'{ROOT}/models/body/vessel-mends/reshaped.npz'); out = {}
    for key, how, more in zip(dict(left=('FJ2121', 'FJ2093'), right=('FJ2176', 'FJ2197'))[S.name], (SAPHENOUS, FIBULAR), ({}, dict(slim=(9, .45), fixed=True))): out[key] = led(*weld(d[key + '|v'] * 1000 * [-1 if S.mirror else 1, 1, 1], d[key + '|f'][:, ::-1] if S.mirror else d[key + '|f']), *how, **more)
    return out


if __name__ == '__main__':                                                                                      # python3 vessels.py: lays only the veins of the pelvis again, in reshaped.npz as it is
    path = f'{HERE}/reshaped.npz'; d = dict(np.load(path))
    for side, m in (('left', 1), ('right', -1)):
        for key, line in PELVIC[side].items(): v, f = tube(line); print(side, key, audit(v, f)); d[key + '|v'], d[key + '|f'] = v * [m, 1, 1] / 1000, f[:, ::m].astype(np.int32)
    np.savez_compressed(path, **d)
