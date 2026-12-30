"""The solid shapes of this piece: submandibular glands, sublingual glands, parathyroid glands, olfactory bulb and tract, top of the spinal cord, trochlear nerve. Millimetres."""
from scipy.ndimage import gaussian_filter
from scene import *
import routes as R


def smin(a, b, k): h = np.clip(.5 + .5 * (b - a) / k, 0, 1); return b * (1 - h) + a * h - k * h * (1 - h)


def nets(D, lo, cell):
    """closed triangle mesh of the zero surface of a grid of values (negative inside): one point in every cell that the surface crosses, then points slide on the surface until they are evenly spread"""
    n = np.array(D.shape); neg = D < 0; idx = np.full(n - 1, -1); C = [(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)]; cnt = sum(neg[tuple(slice(o, n[a] - 1 + o) for a, o in enumerate(c))].astype(int) for c in C)
    cells = np.argwhere((cnt > 0) & (cnt < 8)); idx[tuple(cells.T)] = np.arange(len(cells)); P = np.zeros((len(cells), 3)); W = np.zeros(len(cells))
    for a in range(3):
        for o1 in (0, 1):
            for o2 in (0, 1):
                c0 = cells.copy(); b, c = [x for x in range(3) if x != a]; c0[:, b] += o1; c0[:, c] += o2; c1 = c0.copy(); c1[:, a] += 1; d0, d1 = D[tuple(c0.T)], D[tuple(c1.T)]; m = (d0 < 0) != (d1 < 0); t = np.where(m, d0 / np.where(m, d0 - d1, 1), 0); q = c0 + 0.; q[:, a] += t; P += q * m[:, None]; W += m
    v = lo + P / W[:, None] * cell; F = []
    for a in range(3):
        b, c = (a + 1) % 3, (a + 2) % 3; s0 = [slice(None)] * 3; s1 = [slice(None)] * 3; s0[a] = slice(0, -1); s1[a] = slice(1, None); A0, A1 = neg[tuple(s0)], neg[tuple(s1)]; e = np.argwhere(A0 != A1)
        e = e[(e[:, b] > 0) & (e[:, c] > 0) & (e[:, b] < n[b] - 1) & (e[:, c] < n[c] - 1)]; up = A0[tuple(e.T)]; q = []
        for db, dc in ((1, 1), (0, 1), (0, 0), (1, 0)): z = e.copy(); z[:, b] -= db; z[:, c] -= dc; q.append(idx[tuple(z.T)])
        q = np.stack(q, 1); q[~up] = q[~up][:, ::-1]; s = np.linalg.norm(v[q[:, 0]] - v[q[:, 2]], axis=1) <= np.linalg.norm(v[q[:, 1]] - v[q[:, 3]], axis=1); F += [np.where(s[:, None], q[:, [0, 1, 2]], q[:, [0, 1, 3]]), np.where(s[:, None], q[:, [0, 2, 3]], q[:, [1, 2, 3]])]
    return v, np.concatenate(F)


def even(v, f, value, turns=8):
    """spreads the points evenly over the surface value(p) = 0"""
    e = np.unique(np.sort(np.vstack([f[:, :2], f[:, 1:], f[:, ::2]]), 1), axis=0); n = len(v); A = coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (n, n)).tocsr(); w = np.asarray(A.sum(1)); h = .05
    for _ in range(turns):
        v = v + .6 * (A @ v / w - v)
        for _ in range(2): d = value(v); g = np.stack([(value(v + h * u) - value(v - h * u)) / (2 * h) for u in np.eye(3)], 1); v = v - g * np.clip(d / np.maximum((g ** 2).sum(1), .15), -.8, .8)[:, None]
    return v


def grid(lo, hi, cell): ax = [np.arange(a, b + cell, cell) for a, b in zip(lo, hi)]; return np.stack(np.meshgrid(*ax, indexing='ij'), -1)


def sample(D, lo, cell):
    from scipy.ndimage import map_coordinates
    return lambda p: map_coordinates(D, ((p - lo) / cell).T, order=2, mode='nearest')


def blob(value, lo, hi, fine, cell, blur):
    """mesh of a shape given by a function: values on a fine grid, softened, cut into a mesh with coarser cells"""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float); Q = grid(lo, hi, fine); D = gaussian_filter(value(Q.reshape(-1, 3)).reshape(Q.shape[:3]), blur / fine); val = sample(D, lo, fine); G = grid(lo, hi - fine, cell); E = val(G.reshape(-1, 3)).reshape(G.shape[:3])
    v, f = nets(E, lo, cell); lab = connected_components(coo_matrix((np.ones(len(f) * 2), (np.r_[f[:, 0], f[:, 1]], np.r_[f[:, 1], f[:, 2]])), (len(v),) * 2), directed=False)[1]; big = lab == np.bincount(lab).argmax(); f = f[big[f[:, 0]]]; k = np.cumsum(big) - 1; v, f = even(v[big], k[f], val), k[f]
    return v, (f if volume(v, f) > 0 else f[:, ::-1])


def gland(S, side, lines, room=.6):
    sg = 1 if side == 'left' else -1; B = np.array(R.GLAND); B[:, 0] = B[:, 0] if sg > 0 else 2 * R.MID - B[:, 0]
    def value(p):
        d = np.full(len(p), 1e3)
        for a, b in zip(R.GLAND_LINKS[0], R.GLAND_LINKS[1]):                                             # round cones between neighbouring balls
            u = B[b, :3] - B[a, :3]; t = np.clip(((p - B[a, :3]) @ u) / (u @ u), 0, 1); d = smin(d, np.linalg.norm(p - B[a, :3] - t[:, None] * u, axis=1) - (B[a, 3] + (B[b, 3] - B[a, 3]) * t), 2.)
        near = d < 3; x = S.sd(p[near], R.GLAND_AVOID, reach=6)[0]; h = d[near]; c = room - x; k = 1.2; w = np.clip(.5 + .5 * (c - h) / k, 0, 1); d[near] = h * (1 - w) + c * w + k * w * (1 - w)
        for q, r in lines:
            x = cKDTree(q).query(p[near])[0] - r - .3; d[near] = np.maximum(d[near], -x)
        return d
    lo, hi = B[:, :3].min(0) - 9, B[:, :3].max(0) + 9
    for shift in np.linspace(0, 1.6, 9):                                                                 # the cutting grid is moved a little until no two sheets of the surface touch in one edge
        v, f = blob(value, lo - shift, hi, .6, 1.85, .85); e = np.sort(np.vstack([f[:, :2], f[:, 1:], f[:, ::2]]), 1)
        if (np.unique(e, axis=0, return_counts=True)[1] == 2).all(): return v, f


def side_of(p, sg): q = np.array(p, float); q[..., 0] = q[..., 0] if sg > 0 else 2 * R.MID - q[..., 0]; return q


def ball(n=2):
    """an even ball of 20 * 4 ** n triangles"""
    g = (1 + 5 ** .5) / 2; v = [np.array(x, float) for x in [(-1, g, 0), (1, g, 0), (-1, -g, 0), (1, -g, 0), (0, -1, g), (0, 1, g), (0, -1, -g), (0, 1, -g), (g, 0, -1), (g, 0, 1), (-g, 0, -1), (-g, 0, 1)]]
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    for _ in range(n):
        mid = {}; out = []
        def m(a, b):
            k = (min(a, b), max(a, b))
            if k not in mid: mid[k] = len(v); v.append((v[a] + v[b]) / 2)
            return mid[k]
        for a, b, c in f: x, y, z = m(a, b), m(b, c), m(c, a); out += [(a, x, z), (b, y, x), (c, z, y), (x, y, z)]
        f = out
    v = np.array(v); return v / np.linalg.norm(v, axis=1)[:, None], np.array(f)


def parathyroids(S):
    """four flat beans half sunk into the back of the lobes of the thyroid gland, their long side about up and down, each bent to the surface under it, on the smoothest place within 4 mm"""
    b, f = ball(); out = []; T = '^thyroid-gland$'; Q = lambda x, y: np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], 1)
    for name, (p, size, turn, egg, bend) in R.PARATHYROID.items():
        best = None
        for du in (-4, -2, 0, 2, 4):
            for dw in (-4, -2, 0, 2, 4):
                q = np.array(p, float) + (dw, 0, du)
                for _ in range(6): d, g, _w = S.sd(q, T); q = q - (g * d[:, None])[0]
                n = S.sd(q + g[0] * 1.5, T)[1][0]
                if n[1] < .6: continue                                                                    # the back of the lobe
                up = np.array([0, 0, 1.]) - n * n[2]; up /= np.linalg.norm(up); w = np.cross(n, up); c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn)); up, w = c * up + s * w, c * w - s * up
                G = np.stack(np.meshgrid(np.linspace(-.5, .5, 9) * size[0], np.linspace(-.5, .5, 7) * size[1], indexing='ij'), -1).reshape(-1, 2); G = G[((G / np.array(size[:2]) * 2) ** 2).sum(1) < 1.1]; h = np.zeros(len(G)); at_ = lambda: q + G[:, :1] * up + G[:, 1:] * w + h[:, None] * n
                for _ in range(12): h -= S.sd(at_(), T)[0] * .8                                           # height of the thyroid's surface under the gland, then the smooth sheet through it
                k = np.linalg.lstsq(Q(*G.T), h, rcond=None)[0]; rest = np.abs(h - Q(*G.T) @ k).max(); others = S.sd(at_(), 'arter|vein|nerve|trachea|larynx|esophagus|pharynx', 6)[0].min(); cost = rest + .03 * np.hypot(du, dw) + max(0, 2.2 - others)
                if best is None or cost < best[0]: best = (cost, q, n, up, w, k, h, G, rest, others)
        cost, q, n, up, w, k, h, G, rest, others = best; print('parathyroid', name, q.round(1), 'rest', round(float(rest), 2), 'room', round(float(others), 1))
        x, y, z = (b * np.array(size) / 2).T; r = b[:, 0]; y = y * (1 + egg * r) + bend * (r ** 2 - .4) * size[1]; z = z * (1 - .3 * egg * r) + min(max(.04 * size[2], rest - .3 * size[2]), .3 * size[2])
        v = q + x[:, None] * up + y[:, None] * w + (z + Q(x, y) @ k)[:, None] * n; out.append((name, v, f if volume(v, f) > 0 else f[:, ::-1]))
    return out


def olfactory(S, sg):
    t = np.array(R.OLFACTORY); t[:, :3] = side_of(t[:, :3], sg)
    if sg < 0: t[:, 0] += .65 * np.exp(-((t[:, 1] + 142) / 5) ** 2)  # the groove in the skull lies nearer the midline on the right
    p = spline(t[:, :3], .5); on = np.clip((p[:, 1] - R.OLFACTORY_ON) / 5, 0, 1)[:, None]
    for _ in range(4): d, g, _w = S.sd(p, 'FJ1793' if sg > 0 else 'FJ1794'); p = soften(p - on * g * d[:, None], 4)
    a = arc(p); s = np.array([a[nearest(p, q)[0]] for q in t[:, :3]]); w, h = np.interp(a, s, t[:, 3]), np.interp(a, s, t[:, 4]); w, h = (gaussian_filter(np.pad(x, 12, mode='edge'), 2.2)[12:-12] for x in (w, h))
    u = [0]; L = a[-1]
    while u[-1] < L - 1.2: u.append(u[-1] + (1.0 if u[-1] < 1 else 1.55))
    u[-1] = L; v, f = tube(p, w, h, (1, 0, 0), 10, np.array(u) / L, (.75, .75)); return p, w, h, v, f


def cord(S):
    """top of the spinal cord: below z 1424 mm the cord as it is; above, rings that widen smoothly into the outline of the cut end of the brain stem"""
    e, stem = S.of('^spinal-cord$')[0], S.of('^brain-stem$')[0]; v, f = e.v, e.f; f = f if volume(v, f) > 0 else f[:, ::-1]; ph = np.arange(24) * np.pi / 12; dirs = np.stack([np.cos(ph), np.sin(ph), 0 * ph], 1)
    def outline(k, z, c=None):
        """24 points round the section of a shape at the height z: farthest crossing in each direction from its middle"""
        s = k.v[:, 2] - z; t = s[k.f]; hit = (t.min(1) < 0) & (t.max(1) >= 0); T, t = k.v[k.f[hit]], t[hit]; seg = np.array([[(tri[i] + (tri[j] - tri[i]) * w[i] / (w[i] - w[j]))[:2] for i, j in ((0, 1), (1, 2), (2, 0)) if (w[i] < 0) != (w[j] < 0)] for tri, w in zip(T, t)]); m = seg.reshape(-1, 2); c = (m.min(0) + m.max(0)) / 2 if c is None else c; r = np.zeros(24)
        for i, d in enumerate(dirs[:, :2]):
            a, b = seg[:, 0] - c, seg[:, 1] - c; na, nb_ = a @ (-d[1], d[0]), b @ (-d[1], d[0]); m2 = (na < 0) != (nb_ < 0); x = a[m2] + (b[m2] - a[m2]) * (na[m2] / (na[m2] - nb_[m2]))[:, None]; r[i] = (x @ d).max()
        return c, r
    z0, z1 = R.CORD['from'], R.CORD['to']; cs, rs = outline(stem, R.CORD['outline']); rs = np.real(np.fft.ifft(np.where(np.minimum(np.arange(24), 24 - np.arange(24)) <= 4, np.fft.fft(rs), 0)))
    # rings of the source are far apart here (z 1409 and 1467): its own top ring gives the course, the level C2 its size
    low = sorted({round(float(z), 0) for z in v[v[:, 2] < 1415][:, 2]})[-1]; ca, ra = outline(e, 1420.); cb, rb = outline(e, 1465.5); rings = []
    for z in R.CORD['rings']:
        t = np.clip((z - z0) / (z1 - z0), 0, 1); t = t * t * t * (t * (6 * t - 15) + 10); s = (z - 1420.) / 45.5; c0 = ca + (cb - ca) * s; r0 = ra + (rb - ra) * s; g = R.CORD['c2'] ; q = np.clip((z - 1420) / 16, 0, 1); q = q * q * (3 - 2 * q); r0 = r0 * (1 - q) + q * g[0] * g[1] / np.sqrt((g[1] * np.cos(ph)) ** 2 + (g[0] * np.sin(ph)) ** 2)
        c, r = c0 * (1 - t) + cs * t, r0 * (1 - t) + (rs - R.CORD['inset'] * max(0, (z - 1464.5) / 3)) * t; rings.append(np.c_[c + dirs[:, :2] * r[:, None], np.full(24, z)])
    # everything of the source below its ring at z 1409 stays; that ring (12 corners) is joined to the first new one (24 corners)
    keep = v[:, 2] < 1415; base = np.nonzero(keep & (v[:, 2] > 1407))[0]; g = f[keep[f].all(1)]; ed = np.vstack([g[:, [0, 1]], g[:, [1, 2]], g[:, [2, 0]]]); have = {tuple(x) for x in ed.tolist()}; rim = {a: b for a, b in ed.tolist() if (b, a) not in have}; k = min(rim, key=lambda i: np.linalg.norm(v[i] - rings[0][0])); loop = [k]
    while rim[loop[-1]] != k: loop.append(rim[loop[-1]])
    idx = np.cumsum(keep) - 1; V = [v[keep]]; F = [idx[g]]; n0 = int(keep.sum()); lo = idx[np.array(loop)][::-1]; ang = lambda q, c: np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0]); P0 = v[keep][lo]
    if ((np.unwrap(ang(P0, P0[:, :2].mean(0)))[-1]) < np.unwrap(ang(P0, P0[:, :2].mean(0)))[0]): lo = lo[::-1]; P0 = P0[::-1]
    i = j = 0; m, tri = len(lo), []; A0 = np.unwrap(np.r_[ang(P0, P0[:, :2].mean(0)), ang(P0, P0[:, :2].mean(0))[:1] ]); A1 = np.r_[ph, 2 * np.pi]; A0 = A0 - 2 * np.pi * np.round((A0[0] - A1[0]) / (2 * np.pi)); A0[-1] = A0[0] + 2 * np.pi
    while i < m or j < 24:
        if j >= 24 or (i < m and A0[i + 1] - A0[0] < A1[j + 1] - 1e-9): tri.append((lo[i % m], lo[(i + 1) % m], n0 + j % 24)); i += 1
        else: tri.append((lo[i % m], n0 + (j + 1) % 24, n0 + j % 24)); j += 1
    F.append(np.array(tri)); J = np.arange(24); J1 = (J + 1) % 24; n = len(rings)
    for k in range(n - 1): a, b = n0 + 24 * k, n0 + 24 * (k + 1); F += [np.stack([a + J, a + J1, b + J1], 1), np.stack([a + J, b + J1, b + J], 1)]
    top = rings[-1]; dome = np.c_[(top[:, :2] - top[:, :2].mean(0)) * .5 + top[:, :2].mean(0), np.full(24, top[0, 2] + .5)]; a = n0 + 24 * (n - 1); b = a + 24; F += [np.stack([a + J, a + J1, b + J1], 1), np.stack([a + J, b + J1, b + J], 1), np.stack([b + J, b + J1, np.full(24, b + 24)], 1)]
    V = np.vstack(V + rings + [dome, [np.r_[top[:, :2].mean(0), top[0, 2] + .7]]]); F = np.vstack(F); return V, (F if volume(V, F) > 0 else F[:, ::-1])


def solid_report(S, v, f, least=.5, skip='^$'):
    """how deep a closed shape lies in others: its own points and face centres in them, and their points in it"""
    P = np.vstack([v, v[f].mean(1)]); me = Solid('x', 'x', v, f); rows = []
    for k in S.all.values():
        if (k.box[1] < me.box[0]).any() or (k.box[0] > me.box[1]).any() or re.search(skip, k.part) or re.search(skip, k.id): continue
        d = k(P)[0].min(); q = k.v[((k.v > me.box[0]) & (k.v < me.box[1])).all(1)]; e = me(q)[0].min() if len(q) else 9; x = -min(d, e)
        if x > least: rows.append((round(float(x), 2), k.part, k.id))
    return sorted(rows, reverse=True)


if __name__ == '__main__':
    from lay import lay
    S = Scene(); L = lay(S)
    for side in ('left', 'right'):
        near = [(L[f'{side}-hypoglossal']['p'], .75)]; v, f = gland(S, side, near); print(side, 'gland', len(f), 'cm3', volume(v, f) / 1000, v.min(0).round(1), v.max(0).round(1)); own = 'FJ2766' if side == 'left' else 'FJ2768'
        for r in solid_report(S, v, f, .3, own): print('   ', *r)
        S.all[own] = Solid(own, f'{side}-submandibular-gland', v, f)
    T = 'tmp/'; ln = {n: (e['p'], e['r']) for n, e in L.items()}; names = []
    for i, (k, a, b) in enumerate([('z', 1430, (5, 45, -140, -100)), ('z', 1434, (5, 45, -140, -100)), ('z', 1438, (5, 45, -140, -100)), ('z', 1442, (5, 45, -140, -100)), ('z', 1446, (5, 45, -140, -100)), ('y', -114, (5, 45, 1420, 1460)), ('y', -120, (5, 45, 1420, 1460)), ('y', -127, (5, 45, 1420, 1460)), ('y', -132, (5, 45, 1420, 1460))]): section(S, k, a, b, T + f'q{i}.png', lines=ln, size=600); names.append(T + f'q{i}.png')
    os.system('python3 tmp/sheet.py tmp/a.png 3 %s; rm %s' % (' '.join(names), ' '.join(names)))
