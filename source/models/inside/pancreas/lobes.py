"""The lobules: seeds of mixed size all through the gland, each with its own reach; where two reaches meet runs a groove. The same seeds make the relief
of the outside and the mosaic of a cut face, so that a groove goes on from one into the other. Drawn by rule: 2 to 8 mm wide (look.md, section 2)."""
import numpy as np
from numba import njit
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from mesh import TMP, Box, ease, noise, unit

COARSE, FINE = (2.0, 4.1, 1.35), (.95, 1.75, 1.2)                             # smallest and largest reach (mm), and how strongly small ones prevail


@njit
def throw(p, r, shy, most):
    keep = np.zeros(most, np.int64)
    n = 0
    for i in range(len(p)):
        ok = True
        for j in range(n):
            k = keep[j]
            m = shy * (r[i] + r[k])
            x = p[i, 0] - p[k, 0]
            if abs(x) > m:
                continue
            y, z = p[i, 1] - p[k, 1], p[i, 2] - p[k, 2]
            if x * x + y * y + z * z < m * m:
                ok = False
                break
        if ok:
            keep[n] = i
            n += 1
            if n == most:
                break
    return keep[:n]


def seeds():
    z = np.load(f'{TMP}/block.npz')
    d = z['d']
    b = Box(z['lo'], z['lo'] + 1, float(z['h'])); b.n = d.shape
    rng = np.random.default_rng(5)
    out = {}
    for name, (lo, hi, small), tries, shy in (('coarse', COARSE, 60000, .80), ('fine', FINE, 160000, .80)):
        at = np.argwhere(d < -.25 * lo)
        p = b.lo + (at[rng.integers(len(at), size=tries)] + rng.uniform(-.5, .5, (tries, 3))) * b.h
        r = lo + (hi - lo) * rng.uniform(0, 1, tries) ** small
        order = np.argsort(-r + rng.uniform(0, .9, tries) * (hi - lo))        # the big ones find their places first, more or less
        p, r = p[order], r[order]
        k = throw(p, r, shy, 9000)
        out[name] = p[k], r[k]
        print(name, len(k), 'lobules, reach', np.percentile(r[k], [0, 50, 100]).round(1))
    return out


SEEDS = None


def warp(p):
    shift = lambda over, k: np.stack([noise(p, over, 60 + 7 * k + i) for i in range(3)], -1)
    return p + 1.0 * shift(6., 0) + .30 * shift(2.1, 1) + .05 * shift(.8, 2)


def meet(p, name, k=14):
    """For each point: mm to the nearest groove, how deep that groove is (about 0 to 1), and which lobule the point lies in."""
    global SEEDS
    if SEEDS is None:
        SEEDS = {n: (q, r, cKDTree(q)) for n, (q, r) in seeds().items()}
    q, r, tree = SEEDS[name]
    d, i = tree.query(p, k=k, workers=3)
    m = d / r[i]
    o = np.argsort(m, 1)
    m, i, d = (np.take_along_axis(x, o, 1) for x in (m, i, d))
    e = (m[:, 1:4] - m[:, :1]) / (1 / r[i[:, :1]] + 1 / r[i[:, 1:4]]) * 1.0
    a, b = np.minimum(i[:, :1], i[:, 1:4]), np.maximum(i[:, :1], i[:, 1:4])
    h = np.modf(np.abs(np.sin(a * 127.1 + b * 311.7) * 43758.5453))[0]        # every border has a strength of its own
    return e, h, i[:, 0]


def smooth_body():
    z = np.load(f'{TMP}/block.npz')
    b = Box(z['lo'], z['lo'] + 1, float(z['h'])); b.n = z['d'].shape
    return b, z['d'], nd.gaussian_filter(z['d'], 1.6)


def skin_points(rng, count):
    """Places all over the smooth body, and which way is out there."""
    b, d, even = smooth_body()
    at = np.argwhere(np.abs(d) < .3)
    p = b.lo + (at[rng.choice(len(at), count, replace=False)] + rng.uniform(-.5, .5, (count, 3))) * b.h
    n = unit(b.slope(even, p, .8))
    return p - n * b.at(d, p)[:, None], n


LUMPS = None


def lumps():
    """Fat: small round lumps in strings, along the upper and lower borders and in a few grooves, clear of the vessels. (middles, half widths)"""
    global LUMPS
    if LUMPS is None:
        from lines import load
        rng = np.random.default_rng(17)
        p, n = skin_points(rng, 9000)
        free = np.ones(len(p), bool)
        for k, (q, r, _) in load()[0].items():
            if 'duct' not in k or k == 'bile duct':
                free &= cKDTree(q).query(p)[0] > r.max() + 2.3
        p, n = p[free], n[free]
        e = meet(warp(p), 'coarse')[0][:, 0]
        groove, border = np.flatnonzero(e < .35), np.flatnonzero((np.abs(n[:, 2]) > .86) & (e < .6))
        T, C, R = cKDTree(p[groove]), [], []
        starts = np.concatenate([p[rng.choice(border, 17, replace=False)], p[rng.choice(groove, 9, replace=False)]])
        for c in starts:
            near = groove[T.query_ball_point(c, rng.uniform(2.5, 6.0))]
            for i in rng.permutation(near)[:rng.integers(7, 15)]:
                r = rng.uniform(1.1, 2.3)
                if all(np.linalg.norm(p[i] - q) > .5 * (r + s) for q, s in zip(C, R)):
                    C.append(p[i]); R.append(r)
        LUMPS = np.array(C), np.array(R), cKDTree(np.array(C))
        print(len(C), 'lumps of fat')
    return LUMPS


def fat_height(p):
    c, r, tree = lumps()
    d, i = tree.query(p, k=5, workers=3)
    x = np.exp(-2.4 * (d / r[i]) ** 2).sum(1)                                 # soft lumps that flow into each other
    return np.where(x > .1, -1.6 + 2.6 * (1 - np.exp(-1.4 * x)) + .10 * noise(p, 1.1, 93), -9.)


def relief(p, scale=1.):
    """Height of the outside (mm) over the smooth body, and what the painter needs: distance to the coarse and the fine grooves and their strength, lobule, fat."""
    w = warp(p)
    e, h, one = meet(w, 'coarse')
    e2, h2, two = meet(w, 'fine')
    deep = .30 + .85 * h
    v = lambda e, s, wide: (s * np.exp(-e / wide)).max(1)
    broad = (deep * (1 - (e / 2.6).clip(0, 1)) ** 2.2).max(1)                # round shoulders, not a tent
    lift = np.modf(np.abs(np.sin(one * 12.9898) * 43758.5453))[0] - .5
    lift2 = np.modf(np.abs(np.sin(two * 78.233) * 43758.5453))[0] - .5
    deep2 = ease(h2, .12, .95) ** 1.2
    out = .36 - .80 * v(e, deep, .42) - .78 * broad + .5 * lift * (1 - np.exp(-e[:, 0] / .8))
    out += -.24 * v(e2, deep2, .26) - .17 * (deep2 * (1 - (e2 / 1.3).clip(0, 1)) ** 2).max(1) + .10 * lift2 * (1 - np.exp(-e2[:, 0] / .45))
    fat = fat_height(p)
    return np.maximum(out, fat) * scale, dict(e=e[:, 0], h=deep[:, 0], e2=e2[:, 0], h2=deep2[:, 0], one=one, two=two, fat=ease(fat - out, -.04, .10))
