"""The superior rectal artery and vein no longer end blunt behind the rectum: each divides into two branches, one down each side of
the rectum (Gray 1918: the artery divides opposite the third sacral vertebra), which grow thin and end on its wall.
    python3 models/body/last-mends/leftovers/rectal.py <out.npz>"""
import sys
sys.path.insert(0, 'models/body/muscle-mends')
import kit as K, numpy as np
from kit import ease

STEP = .3
gut = K.solid('rectum', .8)
wall = K.part(['rectum'])[0]
middle = lambda z: np.array([(np.ptp(q) / 2 + q.min()) for q in wall[abs(wall[:, 2] - z) < 4][:, :2].T])
NAMES = [p for p in ('right-pelvic-arteries', 'left-pelvic-arteries', 'right-iliac-veins', 'left-iliac-veins', 'right-iliac-arteries', 'left-iliac-arteries', 'sacrum', 'pelvic-floor', 'right-sacral-plexus', 'left-sacral-plexus',
          'right-sacral-spinal-nerves', 'left-sacral-spinal-nerves', 'right-pudendal-nerve', 'left-pudendal-nerve', 'nerves-of-the-pelvis', 'right-ureter', 'left-ureter', 'sigmoid-colon', 'right-sympathetic-trunk', 'left-sympathetic-trunk') if p in K.now.PARTS]
others = [K.solid(p, 1.) for p in NAMES]


def course(start, turns, radius, more=(), over=()):
    """a way over the wall from a point of the vessel, through (angle round the rectum in degrees, 90: behind; height), clear of what is there"""
    p = [np.array(start, float)]
    for a, z in turns:
        c = np.append(middle(z), z); out = np.array([np.cos(np.radians(a)), np.sin(np.radians(a)), 0])
        t = np.arange(0, 60, .25); d = gut(c + t[:, None] * out)[0]
        p.append(c + out * (t[np.flatnonzero(d < 0).max()] + radius(1) + .3))
    p = np.array(p); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    at = np.linspace(0, s[-1], int(s[-1] / .8)); p = np.stack([np.interp(at, s, p[:, k]) for k in range(3)], 1); u = at / at[-1]
    r = np.array([radius(x) for x in u])
    for i in range(400):
        q = p.copy(); q[1:-1] += .45 * ((p[2:] + p[:-2]) / 2 - p[1:-1])
        d, way = gut(q)
        q += way * ((r + .25 - d) * np.where(d < r + .25, 1, .15))[:, None]
        lift = np.zeros(len(q))
        for other, need in over:  # it crosses over this one
            e, w = other(q); lift = np.maximum(lift, (r + .25 - e).clip(0) * need)
        q += way * lift[:, None]
        go = K.push_out(q, others + list(more), r + .2)
        if i < 360:  # it swings out of the way in a wide bend
            size = np.linalg.norm(go, axis=1); wide = np.exp(-((at[:, None] - at) / 5.) ** 2)
            go = K.unit(wide @ go) * (wide * size).max(1)[:, None] * .6
        q += go
        q[:2] = p[:2]
        p = q
    print('   nearest on the way:', sorted(((F(p)[0] - r).min().round(2), n) for F, n in zip(others, NAMES))[:4])
    return p, r


def tube(p, r):
    """distance to a tube of changing width"""
    a, b, ra, rb = p[:-1], p[1:], r[:-1], r[1:]
    tree = K.cKDTree((a + b) / 2)
    def F(x):
        i = tree.query(x, 6)[1]
        t = (((x[:, None] - a[i]) * (b - a)[i]).sum(2) / ((b - a)[i] ** 2).sum(2)).clip(0, 1)
        return (np.linalg.norm(x[:, None] - a[i] - t[..., None] * (b - a)[i], axis=2) - ra[i] - t * (rb - ra)[i]).min(1)
    return F


class Tube:  # as an obstacle, with the way out of it
    def __init__(self, p, r): self.p, self.r, self.tree, self.F = p, r, K.cKDTree(p), tube(p, r)
    def __call__(self, x, reach=None):
        d, i = self.tree.query(x); return d - self.r[i], K.unit(x - self.p[i])


def grown(sid, tubes, fork):
    v0, f0 = K.weld(*K.shape(sid)); old = K.Solid(v0, f0, .4)
    ring = lambda z: v0[abs(v0[:, 2] - z) < 1.5].mean(0); on = K.unit(ring(fork[2] - 2) - ring(fork[2] + 2))  # the way the vessel runs at the fork: what it had beyond goes
    lo = np.minimum(v0.min(0), np.min([p.min(0) for p, _ in tubes], 0)) - 2.5; hi = np.maximum(v0.max(0), np.max([p.max(0) for p, _ in tubes], 0)) + 2.5
    shape = np.ceil((hi - lo) / STEP).astype(int) + 1
    G = np.full(shape, 9., np.float32)
    dots = np.vstack([K.dots(v0, f0, .8)] + [p for p, _ in tubes])
    near = np.zeros(shape, bool); near[tuple(((dots - lo) / STEP).round().astype(int).T)] = True
    from scipy import ndimage as nd
    cells = np.argwhere(nd.binary_dilation(near, iterations=8)); x = lo + cells * STEP
    d = np.maximum(old(x)[0], (x - fork) @ on - .3)
    for p, r in tubes:
        e = tube(p, r)(x); h = (.5 + .5 * (d - e) / 1.).clip(0, 1); d = d * (1 - h) + e * h - 1. * h * (1 - h) * .5  # a soft fork
    G[tuple(cells.T)] = d
    v, f = K.drawn(G, lo, STEP)[:2]
    f = f if K.G.volume(v, f) > 0 else f[:, ::-1]
    v, f = K.single(K.taubin(v, f, 8), f)[:2]
    v, f = K.thinned(v, f, 14000)[:2]
    print(sid, len(f0), '->', len(f), 'closed', K.closed(f), 'off the old shape above the fork by', np.percentile(np.abs(old(v[v[:, 2] > 872])[0]), [50, 99, 100]).round(2))
    return v, f


if __name__ == '__main__':
    r = lambda a, b: lambda u: a + (b - a) * u + .15 * np.exp(-u / .08)
    A, V = (-17.05, -27., 855.5), (-14.2, -26.8, 860.)
    ar = course(A, [(140, 848), (155, 838), (172, 826), (182, 812)], r(.85, .4))
    al = course(A, [(120, 848), (95, 843), (65, 838), (35, 830), (12, 820), (2, 808)], r(.85, .4))
    beside = [al[0][int(u * (len(al[0]) - 1))] for u in (.2, .35, .5, .56)]  # the vein runs along the artery, 5 mm higher
    vl = course(V, [(np.degrees(np.arctan2(*(q[:2] - middle(q[2]))[::-1])), q[2] + 5) for q in beside], r(.75, .45), [Tube(*al)])
    vr = course(V, [(125, 851), (138, 838), (150, 826), (160, 814)], r(.75, .45), [Tube(*ar)], [(Tube(*al), 1.)])
    new = {}
    for sid, t, fork in (('FJ3656', [ar, al], A), ('FJ3657', [vl, vr], V)):
        for p, q in t: print(sid, 'branch', round(np.linalg.norm(np.diff(p, axis=0), axis=1).sum(), 1), 'mm, over the wall by', (gut(p)[0] - q)[[0, len(p) // 2, -1]].round(1), 'ends', p[-1].round(1))
        v, f = grown(sid, t, np.array(fork))
        new[sid + '|v'], new[sid + '|f'] = (v / 1000).astype('<f4'), f.astype('<i4')
    np.savez_compressed(sys.argv[1], **new)
