"""The ligaments of the vertebral canal, of the dens and of the jaw, the rim of the shoulder socket and the bursa over the shoulder.

    python3 models/body/joints-upper/bands.py                 builds them all and writes joints-upper.glb (it never touches reshaped.npz)
    python3 models/body/joints-upper/bands.py canal rim       builds only these and writes the file with the others as last built (kept in tmp/pieces)

The same tools as build.py, which made the older ligaments: lines of attachment on this body's own bones, a sheet pulled taut between them and pushed clear of bones, vessels and nerves, then its thickness. Millimetres."""
import os, subprocess, sys
ASKED = sys.argv[1:]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build import *  # noqa: E402,F403
from scipy.ndimage import minimum_filter1d

OWN.clear()     # the snapshot already has the shapes that this piece moved
NERVES = [f'{s}-{r}-spinal-nerves' for s, _ in SIDES for r in ('cervical', 'thoracic', 'lumbar', 'sacral')]
#        height of the middle of each disc at the canal, from the second neck vertebra to the sacrum
DISCS = [1445, 1430, 1413, 1398, 1383, 1370, 1350, 1332, 1309, 1286, 1259, 1233, 1205, 1178, 1152, 1124, 1094, 1064, 1037, 1007, 977, 948, 916]
MIDDLE = np.array([(878, -18), (890, -26), (905, -34), (925, -50), (960, -62), (1008, -72), (1064, -61), (1104, -49), (1160, -36), (1228, -26), (1250, -30), (1280, -34), (1300, -38), (1320, -45), (1332, -49), (1380, -66), (1408, -70), (1448, -61), (1470, -60)], float)


def walls():
    """the front and back wall of the vertebral canal, seen from its middle: height, x, y of each wall, and whose bone the back wall is"""
    names = SPINE[1:] + ['spinal-discs', 'sacrum']; bones = [solid(p) for p in names]; v, f = join(bones); own = np.repeat(np.arange(len(names)), [len(s[1]) for s in bones]); c = v[f]; near = abs(c[..., 0] - MID).min(1) < 19; f, own, c = f[near], own[near], c[near]
    z = np.arange(903, 1470, 1.); x = np.arange(-18, 18.1); y = np.interp(z, *MIDDLE.T); out = np.full((2, len(z), len(x)), np.nan); who = np.full((len(z), len(x)), -1)
    for i in range(0, len(z), 12):
        g = np.nonzero((c[..., 2].max(1) > z[i] - 1) & (c[..., 2].min(1) < z[min(i + 11, len(z) - 1)] + 1))[0]; X, Z = np.meshgrid(x + MID, z[i:i + 12]); Y = np.repeat(y[i:i + 12, None], len(x), 1); o = np.stack([X, Y, Z], -1).reshape(-1, 3)
        for k, way in enumerate((-1, 1)):
            t = G.rays(v, f[g], o, np.repeat(A(0, way, 0)[None], len(o), 0))[1].reshape(X.shape); out[k, i:i + 12] = np.where(t < 30, Y + way * t, np.nan)
            if k: who[i:i + 12] = np.where(t < 30, own[g][cKDTree(c[g].mean(1)).query(o + A(0, 1, 0) * np.where(np.isfinite(t), t, 0).ravel()[:, None])[1]].reshape(X.shape), -1)
    return z, x, *out, who, names


def canal():
    z, x, front, back, who, names = walls(); behind(z, x, front); flava(z, x, back, who, names)


def behind(z, x, F):
    """the posterior longitudinal ligament: from the body of the axis to the upper edge of the sacrum (the canal of the source's sacrum is closed below it), broad over the discs, narrow over the bodies, whose hollow it bridges"""
    mid = len(x) // 2; F = F.copy(); ok = np.isfinite(F[:, mid + 3]) & (z > 908); F[~ok] = np.nan
    for s in (1, -1):     # beside the middle the wall may not jump: where it does (the root of an arch, an opening between two vertebrae) it runs on, bent a little forward like the back of a disc
        for k in range(1, mid + 1): a, b = F[:, mid + s * (k - 1)], F[:, mid + s * k]; step = b - a; F[:, mid + s * k] = np.where(np.isfinite(step), a + np.where(step > .8, -.03 * k, np.maximum(step, -.8)), a)
    F = np.stack([np.interp(z, z[np.isfinite(q)], q[np.isfinite(q)]) for q in F.T], 1); side = ramp(abs(x), 8, 12); low = gaussian_filter(F, (1.5, 1.2)) * (1 - side) + gaussian_filter(F, (6, 1.5)) * side; C = grey_closing(np.pad(low, ((20, 20), (0, 0)), mode='edge'), size=(31, 1))[20:-20]; C = gaussian_filter(np.minimum(C, low + 2. * np.exp(-(x / 8) ** 2)), (3, 1.5)); C = np.maximum(C, gaussian_filter(maximum_filter(low, (3, 3)), 1) - .2)
    top, end = 1457., 908.; keep = (z >= end - .6) & (z <= top + .6); g = np.stack([0 * z + MID, gaussian_filter1d(C[:, mid], 4), z], 1)[keep][::-1]; s = G.arc(g); n = int(s[-1]) + 1; h = np.interp(np.linspace(0, s[-1], n), s, g[:, 2]); X = np.linspace(-17, 17, 35)
    y = map_coordinates(C, [np.repeat((h - z[0])[:, None], 35, 1), np.repeat(X[None] + 18, n, 0)], order=1); P = np.stack([np.repeat(X[None] + MID, n, 0), y, np.repeat(h[:, None], 35, 1)], -1); N = normals(np.stack([gaussian_filter(P[..., i], (4, 3), mode='nearest') for i in range(3)], -1)); N *= np.sign(N[..., 1:2])
    waist = np.interp(h, [906, 926, 962, 1022, 1052, 1110, 1330, 1380, 1457], [3.6, 3.4, 4.6, 6.6, 7.6, 7., 6.5, 5.2, 6.5]); wide = np.interp(h, [916, 948, 977, 1007, 1037, 1064, 1094, 1150, 1332, 1383, 1457], [29.4, 30, 29.6, 29, 26, 17, 13.5, 12, 12, 10, 9.6]); gap = np.abs(np.gradient(DISCS)); bump = np.zeros(n)
    for c, d in zip(DISCS, gap):     # in the loins shorter downward, where the roots of the arches leave little width
        bump = np.maximum(bump, np.clip(1 - ((h - c) / (np.where((h < c) & (c < 1050), .27, .46) * d)) ** 2, 0, None) ** 1.3)
    bump = gaussian_filter1d(bump, 1.5); W = waist + (wide - waist) * bump; W *= .55 + .45 * ramp(top - h, 0, 5); r = abs(X[None]) / (W[:, None] / 2); T = (1.5 - .75 * ramp(abs(X)[None] * np.ones((n, 1)), 2.5, 9)) * (.75 + .25 * ramp(h, 940, 1040))[:, None]
    inside = np.minimum(W[:, None] / 2 - abs(X[None]), np.minimum(np.arange(n), np.arange(n)[::-1])[:, None] + .6); v, f = patch(P, T, np.full(T.shape, .35), inside, 2.6, 1.3, N); S = surface(*join([solid(p) for p in SPINE[1:] + ['spinal-discs', 'sacrum']])); tree = cKDTree(P.reshape(-1, 3)); out = lambda q: N.reshape(-1, 3)[tree.query(q)[1]]
    save('posterior-longitudinal-ligament', {'band': sunk(proud((v, f), S, .12, out), S, most=.8)})


def flava(z, x, K, who, names):
    """the ligamenta flava: from the lower part of the front of each arch to the upper edge of the arch below, from the second neck vertebra to the sacrum; the halves of the two sides meet in the middle in a shallow furrow"""
    out = {}; near = field(' '.join(NERVES + ['spinal-cord', 'cauda-equina'])); N = lambda p, reach=12.: (lambda d, g: (np.where(d < -1, 99, d), g))(*near(p, reach=reach));     # the sheets start behind the nerves: a point deep inside one is a wrong sign at the open end of a thread
    m = 25; mid = len(x) // 2
    for i, c in enumerate(DISCS):
        w = np.interp(c, [916, 977, 1007, 1037, 1094, 1150, 1330, 1383, 1445], [10.5, 9.8, 8.3, 8.2, 8.2, 7.2, 7.4, 9.5, 9.5]); T = np.interp(c, [916, 1037, 1094, 1332, 1370, 1445], [3.4, 3.2, 2.6, 2., 1.6, 1.4]); a, b = i, names.index('sacrum') if i == 22 else i + 1; up, low = [], []; at = [k for k in range(len(x)) if 3 <= abs(x[k]) <= w + .5]
        for k in at:
            r, q = np.nonzero(who[:, k] == a)[0], np.nonzero(who[:, k] == b)[0]; r = r[(z[r] < c + 26) & (z[r] > c - 32)]; q = q[(z[q] < c + 12) & (z[q] > c - 34)]
            if len(r) > 3: up.append((x[k], z[r[0]], z[r[-1]], r[0], r[-1], k))
            if len(q) > 1: j = q[-10:]; j = j[K[j, k] < K[j, k].min() + 2.][-1]; low.append((x[k], K[j, k], z[j]))     # its upper edge, not the root of the spine behind it
        e = np.array(up); t = e[:, 1] + np.clip(.45 * (e[:, 2] - e[:, 1]), 3., 9.); t = np.maximum(.35 * t + .65 * np.median(t), e[:, 1] + 2.5); t = np.minimum(t, e[:, 2] - 1); up = [(q[0], np.interp(h, z[int(q[3]):int(q[4]) + 1], K[int(q[3]):int(q[4]) + 1, int(q[5])]), h) for q, h in zip(e, t)]
        X = np.linspace(-w, w, m); L = []; basis = lambda x: np.stack([1 + 0 * x, x, np.sqrt(x ** 2 + 2.), x ** 2 / 10], 1)
        for q in (up, low):
            q = np.array(q); keep = abs(q[:, 1] - np.median(q[:, 1])) < 9; q = q[keep]; B = basis(q[:, 0]); L.append(np.stack([X + MID, *(basis(X) @ np.linalg.solve(B.T @ B + .3 * np.eye(4) * (0, 1, 1, 1), B.T @ q[:, j]) for j in (1, 2))], 1))
        U, D = field(names[a]), field(names[b]); p, q = (gaussian_filter1d(snap(F, l, h), 1.5, axis=0, mode="nearest") for F, l, h in ((U, L[0], .5), (D, L[1], .7))); t = lambda u, v: T / 2 * (1 - .4 * np.exp(-((v - .5) * 2 * w / 1.6) ** 2))
        P = taut(lay({0: p, 1: q}, 21, m), chain(clear(U, lambda u, v: np.where(u > .85, .2, -.5 + (.5 + t(u, v)) * ramp(u, 0, .2))), clear(D, lambda u, v: -.6 + (.6 + .6 * T) * ramp(1 - u, 0, .3)), clear(N, lambda u, v: t(u, v) + .35)), soft=4., across=5., reach=2., even=1.2)
        u, v = np.meshgrid(np.linspace(0, 1, 21), np.linspace(0, 1, m), indexing='ij'); H = t(u, v) * (.45 + .55 * ramp(np.minimum(u, (1 - u) * 1.3), 0, .28)); room = N(P.reshape(-1, 3), reach=12.)[0].reshape(H.shape) - .3; H = np.minimum(H, gaussian_filter(room, 1)).clip(.3)
        out[f'{names[a]} to {names[b]}'] = sunk(closed(P, H, step=2.6, wide=2.6, rim=1.6, ends=(1.6, 0), waist=.08), U, D, most=.9)
    save('ligamenta-flava', out)


def cord(P, T, step, fields, wide=None, ends=(0, 0), most=.8, rim=1.5):
    """a band on the grid P with the thicknesses T (a small table), whose ends lie in their bones"""
    return sunk(closed(P, half(T, P), step=step, wide=wide or step, rim=rim, ends=ends, waist=0), *fields, most=most)


def dens():
    """the strap that holds the dens against the front arch of the atlas, from the inner side of one lateral mass to the other, and the two cords from the sides of the dens to the inner sides of the condyles of the occipital bone"""
    at, ax, oc = (field(p) for p in ('atlas', 'axis', 'occipital-bone')); keep = field('brain-arteries brain-stem spinal-cord', 1, ((-20, -90, 1450), (20, -40, 1500)))
    a, b = (snap(at, line([(s * 11.2 + MID, -71.2, 1469.2), (s * 11.2 + MID, -71.2, 1473.4)], 13), .8) for s in (1, -1)); mid = line([(MID, -70., 1464.9), (MID, -68.2, 1473.2)], 13)
    P = taut(lay({0: a, .5: mid, 1: b}, 41, 13), chain(clear(ax, 1.05), clear(at, lambda u, v: -.8 + 1.7 * ramp(np.minimum(u, 1 - u), 0, .12)), clear(keep, 1.25)), soft=3., across=3., reach=1.5, keep=.25)
    save('transverse-ligament-of-atlas', {'strap': cord(P, [[1.2, 1.3, 1.2], [1.5, 1.7, 1.5], [1.7, 2., 1.7], [1.5, 1.7, 1.5], [1.2, 1.3, 1.2]], 1.7, (at,))})
    for side, m in SIDES:
        T, X, O = (field(p, m) for p in ('atlas', 'axis', 'occipital-bone')); c = m * MID; a = snap(X, line([(c + 4.4, -75, 1469.4), (c + 3.2, -74, 1476.8)], 11), .7); b = snap(O, line([(c + 12.3, -75.5, 1478.4), (c + 9.8, -76.8, 1485.8)], 11), .7)
        P = taut(lay({0: a, 1: b}, 25, 11), chain(clear(T, 1.6), clear(X, lambda u, v: -.7 + 2.2 * ramp(u, 0, .35)), clear(O, lambda u, v: -.7 + 2.2 * ramp(1 - u, 0, .35))), soft=4., across=4., reach=1.5)
        save(f'{side}-alar-ligament', {'cord': cord(P, [[3., 3.7, 3.], [3., 3.7, 3.], [3., 3.8, 3.]], 1.5, (X, O), rim=2.6)}, m)


def jaws(side, m):
    """the three bands that hold the jaw: outside the joint, from the lower border of the cheek arch and its tubercle down and back to the neck of the jaw; inside, from the spine of the sphenoid bone to the edge of the opening for the nerve of the lower teeth;
    and behind, from near the tip of the styloid process to the hind border of the jaw above its angle"""
    M, T, S = (field(p, m) for p in ('mandible', f'{side}-temporal-bone', 'sphenoid-bone')); soft = 'maxillary-artery external-carotid-artery superficial-temporal-artery face-veins facial-nerve trigeminal-nerve'.split()
    F = field(' '.join(f'{side}-{x}' for x in soft), m); flesh = field(' '.join(f'{side}-{x}' for x in ('masseter', 'medial-pterygoid', 'lateral-pterygoid', 'stylohyoid', 'digastric')), m)
    rise = lambda c, u, e: -.7 + (.7 + c) * ramp(u, 0, e)
    a = snap(T, line([(62.8, -110, 1504), (62.3, -106.5, 1504), (61.4, -102.8, 1505)], 15), .7); b = snap(M, line([(46.8, -102, 1485.5), (48., -99.5, 1486.2), (47.8, -96.8, 1487)], 15), .7)
    P = taut(lay({0: a, .5: (a + b) / 2 + (2, 0, 0), 1: b}, 31, 15), chain(clear(flesh, .6), clear(M, lambda u, v: rise(.85, 1 - u, .2)), clear(T, lambda u, v: rise(.85, u, .16)), clear(F, 1.)), soft=4., across=5., keep=.05, turns=400)
    e = np.minimum(1, np.minimum(np.arange(31), 30 - np.arange(31)) / 5)[:, None, None]; Q = P[:, [0, -1]]; Q = Q + e * (gaussian_filter(Q, (5, 0, 0), mode='nearest') - Q); v = np.linspace(0, 1, 15)[None, :, None]; Q = Q[:, :1] * (1 - v) + Q[:, 1:] * v; P = P + e * (Q + gaussian_filter(P - Q, (5, 3, 0), mode='nearest') - P)     # straight edges, without kinks
    for _ in range(4): P = P + (e > .99) * (chain(clear(F, .75), clear(M, .6), clear(T, .6))(P.reshape(-1, 3), 0, 0).reshape(P.shape) - P); P = P + .5 * e * (gaussian_filter(P, (2, 2, 0), mode='nearest') - P)
    save(f'{side}-temporomandibular-ligament', {'band': cord(P, [[1.2, 1.5, 1.2], [1.3, 1.6, 1.3], [1.3, 1.6, 1.3]], 1.6, (T, M), ends=(1.5, 1.5))}, m)
    d = {1: 0, -1: 1.4}[m]     # the nerves of the right side lie that much farther out
    a = snap(S, line([(32.6, -95.8, 1497.6), (33.1, -94.2, 1497.8)], 13), .6); b = snap(M, line([(35 + d, -117.6, 1475.8), (35 + d, -114, 1471)], 13), .6)
    # on the inner side of the nerve of the lower teeth, which runs between it and the jaw, and on the outer side of the nerve of the tongue; so it lies in the medial pterygoid, as both nerves of this body do
    P = taut(lay({0: a, .32: line([(31.6 + .5 * d, -98.8, 1489), (31.8 + .5 * d, -97., 1488.2)], 13), .52: line([(30.1 + d, -104.9, 1483.4), (30.5 + d, -102.6, 1481.6)], 13), .76: line([(30.8 + d, -111.2, 1478.6), (31.2 + d, -108.6, 1475.4)], 13), 1: b}, 37, 13), chain(clear(M, lambda u, v: rise(.7, 1 - u, .2)), clear(S, lambda u, v: rise(.7, u, .15)), clear(F, .75)), soft=3., across=4., keep=.06, turns=600)
    e = np.minimum(1, np.minimum(np.arange(37), 36 - np.arange(37)) / 6)[:, None, None]; P = P + e * (gaussian_filter(P, (2, 3, 0), mode='nearest') - P)     # one curve, without dents
    for _ in range(4): P = P + (e > .99) * (clear(F, .72)(P.reshape(-1, 3), 0, 0).reshape(P.shape) - P); P = P + .5 * e * (gaussian_filter(P, (1.2, 1.5, 0), mode='nearest') - P)     # and off the nerves again
    save(f'{side}-sphenomandibular-ligament', {'band': cord(P, [[1.1, 1.3, 1.1], [.8, .9, .8], [.8, .9, .8]], 1.4, (S, M), ends=(0, 1.5))}, m)
    a = snap(T, line([(40.2, -90.6, 1484), (39.7, -89.8, 1477)], 13), .6); b = snap(M, line([(38.3, -98.4, 1463), (37.3, -99.8, 1454)], 13), .6)
    P = taut(lay({0: a, 1: b}, 31, 13), chain(clear(flesh, .45), clear(M, lambda u, v: rise(.7, 1 - u, .2)), clear(T, lambda u, v: rise(.7, u, .2)), clear(F, .9)), soft=4., across=5., keep=.08, turns=400)
    save(f'{side}-stylomandibular-ligament', {'band': cord(P, [[1.1, 1.4, 1.1], [.9, 1.1, .9], [1., 1.2, 1.]], 1.8, (T, M), ends=(0, 1.2))}, m)


RIM = np.array([(0, 17), (20, 16.3), (40, 15), (60, 12.6), (80, 11.3), (100, 11.8), (120, 12.6), (140, 13.6), (160, 14.8), (180, 15.4), (200, 15.2), (220, 15.3), (240, 15), (260, 14.7), (280, 14.4), (300, 14.3), (320, 14.7), (340, 15.8), (360, 17)], float)     # how far the edge of the socket lies from its middle, by the angle from its top toward the front


def rim(side, m):
    """the labrum: a ring, three-sided in section, on the edge of the shoulder socket, inside the capsule and beside the head of the humerus; it is highest at the top, where the tendon of the biceps springs from it"""
    S, H = field(f'{side}-scapula', m), field(f'{side}-humerus', m); d = np.load(f'{TMP}/{side}-shoulder-ligaments.npz'); C = field(f'{side}-biceps-brachii', m); c, x = A(142.6, -66.9, 1308.7), unit(A(.853, -.439, .281))
    v, f = d['v'] * (m, 1, 1), d['f'][d['piece'] == 'capsule'][:, ::m]; f = f[np.einsum('ij,ij->i', np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), c + 12 * x - v[f].mean(1)) > 0]; K = surface(v, f)     # only the inner wall of the capsule: what lies beyond it is brought back in
    up = unit(A(0, 0, 1) - x * x[2]); front = np.cross(up, x); front *= -np.sign(front[1]); n = 72; a = np.linspace(0, 360, n, endpoint=False); R = gaussian_filter1d(np.interp(a, *RIM.T), 1.5, mode='wrap'); q = np.radians(a)[:, None]; w = np.cos(q) * up + np.sin(q) * front; near = np.exp(-((a + 180) % 360 - 180) ** 2 / (2 * 24 ** 2))
    face = lambda r: 9 - np.where(np.isfinite(t := G.rays(*solid(f'{side}-scapula', m), c + w * r[:, None] + x * 9, np.repeat(-x[None], n, 0))[1]), t, 12); low = gaussian_filter1d(np.maximum(face(R - 1), face(R - 2) - .3), 1.5, mode='wrap'); at = lambda r, h: c + w * r[:, None] + x * h[:, None]
    tall, broad = 2.6 + 2. * near, 3.4 + .8 * near; wide = lambda k: snap(S, gaussian_filter1d(k, 1, axis=0, mode='wrap'), .35)
    def room(h): t = G.rays(v, f, c + x * h[:, None], w)[1]; return gaussian_filter1d(minimum_filter1d(np.where(t < 25, t, 25), 5, mode='wrap'), 2, mode='wrap') - .45     # how far out the capsule lets it go
    lean = gaussian_filter1d(np.maximum(0, R - broad * .08 - room(low + tall)), 2, mode='wrap')     # below, where the capsule bends inward, the whole section leans in with it and its outer side slopes down to the edge of the bone
    slope = np.clip(lean / 1.2, 0, 1); foot = R + .3 - 1.6 * slope; deep = R - broad * .6 - 1.28 * slope
    rows = [wide(at(R - broad - lean * .8, face(R - broad - lean * .8)))] + [at(np.minimum(R - broad * i - lean, room(low + tall * j)), low + tall * j) for i, j in ((.7, .32), (.38, .72), (.08, 1.), (-.12, .92 - .47 * slope), (-.26, .5 - .33 * slope))] + [wide(at(foot, low - .8)), at(foot - 1.1, low - .8), at(deep, face(deep) - .7)]; V = np.stack(rows)
    P = V[1:6].reshape(-1, 3)
    for _ in range(60):
        for F, g in ((S, .25), (C, .1), (H, .3)): e, o = F(P, reach=12.); P = P + .9 * o * np.maximum(0, g - e)[:, None]
        P = P + .25 * (gaussian_filter1d(P.reshape(5, n, 3), 1, axis=1, mode='wrap').reshape(-1, 3) - P)
    V[1:6] = P.reshape(5, n, 3); e, o = K(V[6], reach=6.); V[6] = gaussian_filter1d(V[6] + o * np.maximum(0, .05 - e).clip(0, 1.2)[:, None], 1, axis=0, mode='wrap'); k = len(V); i, j = np.meshgrid(np.arange(k), np.arange(n), indexing='ij'); g = lambda i, j: (i % k) * n + j % n; T = np.vstack([np.stack([g(i, j), g(i + 1, j), g(i + 1, j + 1)], -1).reshape(-1, 3), np.stack([g(i, j), g(i + 1, j + 1), g(i, j + 1)], -1).reshape(-1, 3)]); V = V.reshape(-1, 3)
    save(f'{side}-glenoid-labrum', {'ring': (V, T if G.volume(V, T) > 0 else T[:, ::-1])}, m)


def bursa(side, m):
    """the sac under the roof of the shoulder: seen from the middle of the head of the humerus it fills the gap between the acromion, the ligament beside it and the deltoid above, and the supraspinatus, the hood of the capsule and the greater tubercle beneath. It lies on what is beneath it: where the source leaves no gap it presses into the underside of the deltoid"""
    d = np.load(f'{TMP}/{side}-shoulder-ligaments.npz'); part = lambda k: (d['v'] * (m, 1, 1), d['f'][d['piece'] == k][:, ::m]); low = [solid(f'{side}-{p}', m) for p in ('supraspinatus', 'infraspinatus', 'subscapularis', 'humerus', 'biceps-brachii')] + [part('capsule'), part('coracohumeral')]; top = [solid(f'{side}-{p}', m) for p in ('scapula', 'deltoid', 'clavicle')] + [part('coracoacromial')]
    t, p = np.meshgrid(np.radians(np.arange(-44, 87, 1.5)), np.radians(np.arange(-46, 53, 1.5)), indexing='ij'); w = np.stack([np.sin(t) * np.cos(p), -np.sin(p), np.cos(t) * np.cos(p)], -1); D = w.reshape(-1, 3); o = np.repeat(BALL[None], len(D), 0)
    l = np.max([np.where(np.isfinite(q), 42 - q, 0) for q in (G.rays(*s, o + D * 42, -D)[1] for s in low)], 0).reshape(t.shape); u = np.min([20 + G.rays(*s, o + D * 20, D)[1] for s in top], 0).reshape(t.shape); u = np.minimum(u, l + 6)
    l = np.maximum(gaussian_filter(l, 2), gaussian_filter(maximum_filter(l, 3), 1)); u = np.minimum(gaussian_filter(u, 2), gaussian_filter(minimum_filter(u, 3), 1) + .25); h = gaussian_filter(np.clip((u - l) / 2 - .12, .2, .8), 1.5); mid = l + .2 + h; P = BALL + w * mid[..., None]
    x, y = np.degrees(t), np.degrees(p); inside = (1 - np.abs((x - 20) / np.where(x > 20, 55, 56)) ** 2.4 - np.abs((y - 3) / np.where(y > 3, 40, 31)) ** 2.4) * 15
    save(f'{side}-subacromial-bursa', {'sac': patch(P, h, h, inside, 2.8, 1.5, w)}, m)


MORE = {'canal': canal, 'dens': dens, 'jaw': lambda: [jaws(*s) for s in SIDES], 'rim': lambda: [rim(*s) for s in SIDES], 'bursa': lambda: [bursa(*s) for s in SIDES]}

if __name__ == '__main__':
    for k in ASKED or MORE: MORE[k]()
    subprocess.run([f'{ROOT}/tools/blender-run.sh', '-P', f'{HERE}/build.py'], check=True, stdout=subprocess.DEVNULL); print(f'wrote {OUT}')
