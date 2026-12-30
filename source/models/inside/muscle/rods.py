"""Seven myofibrils, 38,000 times enlarged, two sarcomeres tall: striped rods, the lacy calcium store, nets of transverse tubules, mitochondria. The middle Z disc is at z 0, seen from -y."""
from common import *
from sarcomere import gather, seamless, sweep, wrapped, circle
from scipy.spatial import cKDTree

UM = 38.                                                                    # mm in the file for a micrometer
SARC, DARK, R_ROD = 3.58 * UM, 1.66 * UM / 2, .5 * UM                       # length of a sarcomere, half its dark band, a myofibril's radius (0.98 to 1 across)
APART = 46.
RODS = np.array([[0, 0]] + [[APART * np.cos(a), APART * np.sin(a)] for a in np.radians([240, 300, 0, 60, 120, 180])])
NAMES = ['middle', 'left front', 'right front', 'right', 'right back', 'left back', 'left']
TOPS = np.array([136, 62, 104, 128, 136, 132, 117.]) - 3
LEVELS = np.array([SARC / 2 - DARK, SARC / 2 + DARK])                       # both edges of the dark band
LEVELS = np.concatenate([-LEVELS[::-1], LEVELS])
rng = np.random.default_rng(7)


def outline(k, n=28):
    """A myofibril's section: round, a little many-sided."""
    a = np.arange(n) / n * 2 * np.pi
    r = R_ROD * (1 + .018 * np.cos(5 * a + k) + .012 * np.cos(3 * a + 2 * k) - .01)
    return np.stack([np.cos(a), np.sin(a)], 1) * r[:, None]


def blob(q):
    """The part of a grid where q > 0, with its edge where q is just 0: points (column, row, q) and triangles, counterclockwise."""
    H, W = q.shape
    pts, idx, cut = [], -np.ones((H, W), int), {}
    for r, c in zip(*np.where(q > 0)):
        idx[r, c] = len(pts); pts.append((c, r, q[r, c]))

    def edge(a, b):
        k = (a, b) if a < b else (b, a)
        if k not in cut:
            (r0, c0), (r1, c1) = k
            t = q[r0, c0] / (q[r0, c0] - q[r1, c1])
            cut[k] = len(pts); pts.append((c0 + t * (c1 - c0), r0 + t * (r1 - r0), 0.))
        return cut[k]
    f = []
    pos = q > 0
    any_ = pos[:-1, :-1] | pos[1:, :-1] | pos[:-1, 1:] | pos[1:, 1:]
    for r, c in zip(*np.where(any_)):
        quad = [(r, c), (r, c + 1), (r + 1, c + 1), (r + 1, c)]
        for t in (((0, 1, 2), (0, 2, 3)) if (r + c) % 2 else ((0, 1, 3), (1, 2, 3))):
            p = [quad[i] for i in t]
            on = [q[x] > 0 for x in p]
            poly = []
            for i in range(3):
                a, b = p[i], p[(i + 1) % 3]
                if q[a] > 0:
                    poly.append(idx[a])
                if (q[a] > 0) != (q[b] > 0):
                    poly.append(edge(a, b))
            f += [(poly[0], poly[i], poly[i + 1]) for i in range(1, len(poly) - 1)]
    return np.array(pts, float), np.array(f, int)


def skin(q, step, put, over=1., under=1.):
    """A closed skin over a flat pattern: q is the square of its half thickness. put(x, y, height) gives points in space."""
    p, f = blob(q)
    t = np.sqrt(np.maximum(p[:, 2], 0))
    rim = t < 1e-6
    n = len(p)
    low = np.where(rim, np.arange(n), n + np.cumsum(~rim) - 1)
    v = np.vstack([put(p[:, 0] * step, p[:, 1] * step, over * t), put(p[~rim, 0] * step, p[~rim, 1] * step, -under * t[~rim])])
    return v, np.concatenate([f, low[f][:, ::-1]])


soft_max = lambda k, *a: k * np.log(sum(np.exp(np.clip(x / k, -60, 60)) for x in a))
R_LACE = R_ROD + 1.7


def lace(step, bands=False):
    """The store round one myofibril for one sarcomere, unrolled: [row along, column round] the square of its half thickness. Z disc in the middle of the rows."""
    W, H = 2 * np.pi * R_LACE, SARC
    nx, nz = int(round(W / step)), int(round(H / step))
    x, z = np.meshgrid(np.arange(nx) / nx * W, (np.arange(nz) / nz - .5) * H)
    edge = SARC / 2 - DARK                                                  # where the dark band begins, seen from the Z disc
    # nets: meshes about 11 wide over the light band, long and narrow over the dark one
    pts = []
    for lo, hi, dx, dz in ((-edge + 9, edge - 9, 14.2, 13.5), (edge + 11, SARC / 2 - 7, 13.5, 14), (-SARC / 2 + 7, -edge - 11, 13.5, 14)):
        for i, h in enumerate(np.arange(lo + dz / 2, hi, dz)):
            for k in range(int(round(W / dx))):
                pts.append(((k + .5 * (i % 2)) * W / round(W / dx) + rng.normal(0, dx * .13), h + rng.normal(0, dz * .12), dz / dx))
    pts = np.array(pts)
    s = np.where(np.abs(pts[:, 1]) > edge, .62, 1.)
    pts2 = np.concatenate([pts + [o, 0, 0] for o in (-W, 0, W)])
    scale = np.where(np.abs(z) > edge, .62, 1.)
    d2 = (x[..., None] - pts2[:, 0]) ** 2 + (scale[..., None] * (z[..., None] - pts2[:, 1])) ** 2
    o = np.argpartition(d2, 3, -1)[..., :3]
    d = np.take_along_axis(d2, o, -1)
    k = np.argsort(d, -1); o, d = np.take_along_axis(o, k, -1), np.take_along_axis(d, k, -1)
    gap = lambda a, b: (d[..., b] - d[..., a]) / (2 * np.sqrt((pts2[o[..., a], 0] - pts2[o[..., b], 0]) ** 2 + (scale * (pts2[o[..., a], 1] - pts2[o[..., b], 1])) ** 2) + 1e-6)
    w = 1.55 + .25 * noise(np.stack([x, z], -1), 9, 5)
    lines = soft_max(.55, w ** 2 - gap(0, 1) ** 2, w ** 2 - gap(0, 2) ** 2) 
    # flat sacs on both sides of either tubule net, round the myofibril like beads
    sacs = np.full_like(lines, -9.)
    for sign in (1, -1):
        for off in (-7.4, 7.4):                                             # flat and a little swollen, about 11 tall = 0.28 um
            m = 9
            for k in range(m):
                c = (k + .5 * (off > 0)) * W / m + rng.normal(0, .7)
                dx = (x - c + W / 2) % W - W / 2
                sacs = np.maximum(sacs, 5.6 * (1 - (dx / (W / m * .60)) ** 4 - (np.abs(z - sign * edge - off - rng.normal(0, .3)) / 5.4) ** 2.6))
    # a collar with holes over the middle of the dark band
    h = SARC / 2 - np.abs(z)
    collar = 2.0 * (1 - (h / 7.2) ** 4)
    for row, y in enumerate((-3.4, 3.4)):
        m = 13
        for k in range(m):
            c = (k + .5 * row) * W / m + rng.normal(0, .5)
            dx = (x - c + W / 2) % W - W / 2
            zz = np.where(z > 0, z - SARC / 2, z + SARC / 2)
            collar = np.minimum(collar, 1.6 * ((dx / 2.6) ** 2 + ((zz - y) / 2.0) ** 2 - 1))
    if bands:                                                               # for the small copy: just the green rings
        return np.maximum(4 - ((np.abs(np.abs(z) - edge) - 7) / 4.6) ** 4 * 4, 4 - ((h - 0) / 3.4) ** 2), W
    out = soft_max(.35, lines, sacs, collar)
    out = np.where(np.abs(np.abs(z) - edge) < 2.0, -np.maximum(2.0 - np.abs(np.abs(z) - edge), .05), out)     # room for the tubules
    return out, W


def build(store, group='Myofibrils', fine=True):
    """fine: False for the small copy beside the next step."""
    sides = 28 if fine else 14
    # rods
    l, tops = [], []
    for k, (c, top) in enumerate(zip(RODS, TOPS)):
        o = outline(k, sides)
        h = np.linspace(-SARC + 2, top, 14 if fine else 3)
        sway = .5 * noise(np.stack([h / 60 + 9 * k, 0 * h], 1), 1, 3), .5 * noise(np.stack([h / 60 + 9 * k, 0 * h], 1), 1, 6)
        line = np.stack([c[0] + sway[0], c[1] + sway[1], h], 1)
        v, f, w, uv = wrapped(line, np.repeat(o[None], len(h), 0), h / SARC)
        m = len(o) + 1
        body = (f < len(h) * m).all(1)
        uv[:, 0] *= 2
        l.append((v, f[body], w, uv))
        for end, up in ((-1, 1), (0, -1)):
            ring = v[(len(h) - 1) * m:len(h) * m] if up > 0 else v[:m]
            e = np.vstack([ring[:-1], mix(ring[:-1], line[end], .10) + [0, 0, up * .5], line[end][None] + [0, 0, up * .7]])
            n = m - 1
            i, j = np.arange(n), (np.arange(n) + 1) % n
            t = np.concatenate([np.stack([i, j, j + n], 1), np.stack([i, j + n, i + n], 1), np.stack([i + n, j + n, np.full(n, 2 * n)], 1)])
            tops.append((e, t[:, ::up], np.tile([[1., 0, 0]], (len(e), 1)), (e[:, :2] - c) / [5 * .0424 * UM, 3 * np.sqrt(3) * .0424 * UM]))
    for name, x in (('rod', l), ('rodend', tops)):
        v, f, w = gather(x)
        store.add('myofibrils', group, name, v, f, 0., w, np.concatenate([a[3] for a in x]), seamless(v, f) if name == 'rod' else None)

    # calcium store: on the rods at the back and at the sides; at the front one is slipped half down
    laces = {s: lace(s, not fine) for s in ((1.7, 2.0, 2.4) if fine else (2.9,))}
    wear = {3: (-SARC, 118), 4: (-SARC, 126), 5: (-SARC, 122), 6: (-SARC, 84), 1: (-SARC, 3)}
    for k, (lo, hi) in wear.items():
        STEP = 2.9 if not fine else 2.4 if k in (4, 5) else 2.0 if k in (3, 6) else 1.7            # coarser at the back
        q, W = laces[STEP]
        q = np.concatenate([q, q[:, :1]], 1)
        step = W / (q.shape[1] - 1)
        c, spin = RODS[k], rng.uniform(0, W)
        full = np.concatenate([q, q, q])                                    # each tile runs from one M line to the next, with a Z disc in its middle
        zz = (np.arange(full.shape[0]) * SARC / q.shape[0]) - 1.5 * SARC
        a = (np.arange(q.shape[1]) * step + spin) / R_LACE
        spot = np.stack([np.cos(a), np.sin(a)], 1) * (R_LACE + 1)
        others = np.delete(RODS, k, 0) - c
        hidden = (np.linalg.norm(spot[:, None] - others[None], axis=-1) < R_ROD + 5.6).any(1)
        if k == 1:
            hidden[:] = False
        edge = np.minimum(zz - (lo + 3), hi - zz)[:, None] + (1.5 * noise(np.stack([np.cos(a) * 3, np.sin(a) * 3], 1), 1, k))[None]
        d = np.where(hidden[None], -1., 1.) * 9
        cut = np.minimum(full, np.minimum(edge, d) * .8)
        keep = (zz > lo - 4) & (zz < hi + 6)
        cut, z1 = cut[keep], zz[keep][0]

        def put(x, z, h, c=c, spin=spin, k=k, hi=hi, z1=z1):
            z = z * SARC / q.shape[0] / STEP + z1
            t = x / R_LACE + spin / R_LACE
            loose = ease(z, hi - 34, hi) * 3.4 * (1 + .5 * np.sin(3 * t)) if k == 1 else 0
            r = R_LACE + h + loose + (ease(z, hi - 26, hi) * 1.1 * np.sin((hi - z) * .8) if k == 1 else 0)
            return np.stack([c[0] + r * np.cos(t), c[1] + r * np.sin(t), z], 1)
        p, f = skin(cut, STEP, lambda x, z, h: put(x * step / STEP, z, h), 1., .45)
        store.add('calcium-store', group, 'store', p, f, None, None, thin=.7, bend=.05)

    # transverse tubules: flat nets straight across the fiber at both edges of every dark band
    s = 1.45 if fine else 2.9
    size = int(174 / s)
    x, y = np.meshgrid(np.arange(size) * s - size * s / 2, np.arange(size) * s - size * s / 2)
    corners = np.unique(np.round(np.concatenate([RODS + APART / np.sqrt(3) * np.array([np.cos(a), np.sin(a)]) for a in np.radians(np.arange(30, 390, 60))]), 2), axis=0)
    pairs = [(a, b) for a in range(len(corners)) for b in range(a) if abs(np.linalg.norm(corners[a] - corners[b]) - APART / np.sqrt(3)) < .1]
    for n, z in enumerate(LEVELS):
        r = np.random.default_rng(n)
        shake = corners + r.normal(0, .55, corners.shape)
        lines = [(shake[a], shake[b]) for a, b in pairs]
        far = np.linalg.norm(corners, axis=1)
        for i in np.where(far > 1.2 * APART)[0]:
            o = unit(corners[i] + r.normal(0, 7, 2))
            lines.append((shake[i], shake[i] + o * r.uniform(8, 17)))
        best = np.full(x.shape, -99.)
        for a, b in lines:
            d = b - a
            t = np.clip(((x - a[0]) * d[0] + (y - a[1]) * d[1]) / (d @ d), 0, 1)
            near = np.hypot(x - a[0] - t * d[0], y - a[1] - t * d[1])
            best = soft_max(.16, best, 1 - (near / (2.45 + .3 * np.sin(t * 7 + n))) ** 2)
        for c in RODS:
            best = np.minimum(best, (np.hypot(x - c[0], y - c[1]) - R_ROD - .55) * .7)
        tilt = r.normal(0, .006, 2)
        p, f = skin(np.minimum(best, 1.) * 1.55 ** 2, s, lambda a, b, h: np.stack([a - size * s / 2, b - size * s / 2, z + h + (a - size * s / 2) * tilt[0] + (b - size * s / 2) * tilt[1]], 1))
        store.add('transverse-tubules', group, 'membrane', p, f, None, None, thin=.6, bend=.055)

    # here and there a lengthwise tube joins the two nets of a dark band
    if fine:
        l = []
        for angle, (lo, hi) in ((270, LEVELS[:2]), (330, LEVELS[2:]), (150, LEVELS[:2])):
            z = np.linspace(lo, hi, 14)
            c = 2 * APART / np.sqrt(3) * np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
            l.append(sweep(np.stack([c[0] + .8 * np.sin(z * .11 + angle), c[1] + .5 * np.sin(z * .17), z], 1), circle(8)[None] * (1.75 + .15 * np.sin(z * .23))[:, None, None]))
        v, f, w = gather(l)
        store.add('transverse-tubules', group, 'membrane', v, f)

    # mitochondria: in pairs, one on each side of a Z disc, bent round the myofibrils
    def sausage(line, r, seed):
        n = len(line)
        s = np.linspace(-1, 1, n)
        rr = r * np.sqrt(np.maximum(1 - np.abs(s) ** 5, .02)) * (1 + .09 * noise(np.stack([s * 3 + seed, 0 * s], 1), 1, seed))
        return sweep(line, circle(11)[None] * rr[:, None, None] * [1., 1.])
    l = []
    gap = APART / np.sqrt(3)
    for zc, sides in ((0, (1, -1)), (SARC, (-1,)), (-SARC, (1,))):
        for a, turn, long_, rod in ((270, 0, 0, None), (330, 1, 1, 3), (210, -1, 1, 6), (30, 1, 1, 4), (150, 1, 1, 5), (90, 0, 0, None)):
            for side in sides:
                if zc > 0 and a in (270, 210, 330):
                    continue                                                # the rods at the front end below it
                zz = zc + side * (1.8 + .9 + 3.8 + rng.uniform(.2, 1.6))
                o = np.array([np.cos(np.radians(a)), np.sin(np.radians(a))])
                if rod is None:                                             # in the corner between three myofibrils, running outward
                    p = o * gap
                    line = np.stack([*(p[:, None] + o[:, None] * np.linspace(-1.5, 13, 9) + np.array([-o[1], o[0]])[:, None] * (np.linspace(0, 1, 9) ** 2 * 7 * side)), zz + np.linspace(0, 1, 9) ** 2 * 1.5 * side], 1)
                    r = 3.7
                else:                                                       # along the outside of a rod
                    c = RODS[rod]
                    a0 = np.degrees(np.arctan2(*(o * gap - c)[::-1]))
                    t = np.radians(a0 + turn * np.linspace(-4, rng.uniform(62, 98), 13)) if turn > 0 else np.radians(a0 - np.linspace(-4, rng.uniform(62, 98), 13))
                    R = np.interp(np.arange(13), [0, 2, 12], [gap - .6, R_ROD + 2.9 + 3.9, R_ROD + 2.9 + 3.9])
                    line = np.stack([c[0] + R * np.cos(t), c[1] + R * np.sin(t), zz + .9 * np.sin(np.arange(13) * .7)], 1)
                    r = 3.75
                l.append(sausage(line, r * rng.uniform(.93, 1.03), len(l) + 1))
    v, f, w = gather(l)
    store.add('mitochondria', group, 'mito', v, f, None, None, thin=.12, bend=.15)


if __name__ == '__main__':
    s = Store()
    build(s)
    s.save('rods')
