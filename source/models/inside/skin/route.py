"""Everything thin in the two blocks: sweat glands and their ducts, vessels, nerves. Laid out as rows of balls (a path and half its width),
each one placed so that it keeps clear of what is there already. Real millimetres; writes tmp/lines.npz for shape.py and paint.py."""
import json
import numpy as np
from numba import njit
from scipy.spatial import Voronoi, cKDTree
import plan
from mesh import smooth_path
from plan import HALF, at, ease, fields, layout, unit

F, L = fields(), layout()
LINES = {'A': [], 'B': []}                                                   # {kind, path, wide, of}
level = lambda b, k, x, y: at(F[f'{b}/{k}'], x, y)
NET = {'A': {'low': -.292, 'artery': -.264, 'top': -.236, 'nerve': -.322}, 'B': {'low': -.646, 'artery': -.618, 'top': -.590, 'nerve': -.676}}


def put(block, kind, path, wide, of=0):
    path = np.asarray(path, float)
    LINES[block].append({'kind': kind, 'path': path, 'wide': np.broadcast_to(np.asarray(wide, float), len(path)).copy(), 'of': of})
    return LINES[block][-1]


def dense(path, wide, step=.012):
    d = np.linalg.norm(np.diff(path, axis=0), axis=1)
    s = np.append(0, np.cumsum(d))
    t = np.linspace(0, s[-1], max(int(s[-1] / step), 2) + 1)
    return np.stack([np.interp(t, s, path[:, k]) for k in range(3)], 1), np.interp(t, s, wide)


class Crowd:
    """What a new line has to keep clear of."""

    def __init__(self, block, kinds):
        some = [dense(l['path'], l['wide']) for l in LINES[block] if l['kind'] in kinds]
        self.p, self.r = (np.concatenate(x) for x in zip(*some)) if some else (np.zeros((0, 3)), np.zeros(0))
        self.sizes = [(cKDTree(self.p[m]), self.r[m]) for lo, hi in ((0, .008), (.008, .02), (.02, .045), (.045, 9)) for m in [(self.r >= lo) & (self.r < hi)] if m.any()]

    def nearest(self, q, r):
        """For each point: how much room is left (below 0: overlap), and the point it would have to flee."""
        room, who = np.full(len(q), 9.), np.zeros((len(q), 3))
        for tree, rad in self.sizes:
            d, i = tree.query(q, k=min(6, len(rad)))
            d, i = d.reshape(len(q), -1), i.reshape(len(q), -1)
            g = d - rad[i]
            j = g.argmin(1)
            g = g[np.arange(len(q)), j] - r
            better = g < room
            room[better] = g[better]
            who[better] = tree.data[i[np.arange(len(q)), j]][better]
        return room, who


def room(block, path, wide, kinds, ends=0.):
    """The least room along a line; `ends` leaves that much of both ends out, where it joins something."""
    q, r = dense(np.asarray(path, float), np.broadcast_to(np.asarray(wide, float), len(path)))
    s = np.append(0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1)))
    keep = (s >= ends) & (s <= s[-1] - ends)
    return float(Crowd(block, kinds).nearest(q[keep], r[keep])[0].min()) if keep.any() else 9.


def dodge(crowd, path, wide, gap=.004, rounds=60, flat=False, hold=1):
    """Push a line sideways until it keeps clear; its ends stay."""
    p, w = np.asarray(path, float).copy(), np.broadcast_to(np.asarray(wide, float), len(path))
    for _ in range(rounds):
        g, who = crowd.nearest(p, w)
        bad = g < gap
        bad[:hold] = bad[len(p) - hold:] = False
        if not bad.any():
            break
        away = p - who
        if flat:
            away[:, 2] = 0
        t = unit(np.gradient(p, axis=0))
        away -= t * (away * t).sum(1)[:, None]
        away = np.where(np.linalg.norm(away, axis=1, keepdims=True) < 1e-5, np.cross(t, [0, 0, 1]) + [1e-4, 0, 0], away)
        step = np.where(bad[:, None], unit(away) * (gap - g)[:, None].clip(0, .02) * 1.1, 0)
        step[1:-1] = np.maximum(abs(step[1:-1]), .5 * np.maximum(abs(step[2:]), abs(step[:-2]))) * np.sign(step[1:-1] + .5 * (step[2:] + step[:-2]))
        p[hold:len(p) - hold] += step[hold:len(p) - hold]
        q = p.copy()
        q[1:-1] = .8 * p[1:-1] + .1 * (p[2:] + p[:-2])
        p[hold:len(p) - hold] = q[hold:len(p) - hold]
    return p


# ------------------------------------------------------------------ the tangle of a sweat gland
@njit(cache=True)
def _settle(p, start, step, thick, semi, rounds):
    """The tube grows from a few loose bends to its full length inside its ball. It keeps clear of itself and does not bend sharper than about its own width."""
    n = len(p)
    apart = np.array([0., 0., 1.88, 2.64, 3.1])                              # least distance of points two, three and four steps along: its stiffness
    for it in range(rounds):
        long = start + (step - start) * min(it / (.6 * rounds), 1.)
        for i in range(n - 1):
            d = p[i + 1] - p[i]
            l = (d[0] ** 2 + d[1] ** 2 + d[2] ** 2) ** .5 + 1e-9
            c = d * (.5 * (l - long) / l)
            if i > 0:
                p[i] += c
            if i < n - 2:
                p[i + 1] -= c
        for k in range(2, 5):
            for i in range(n - k):
                d = p[i + k] - p[i]
                l = (d[0] ** 2 + d[1] ** 2 + d[2] ** 2) ** .5 + 1e-9
                if l < apart[k] * long:
                    c = d * (.5 * (apart[k] * long - l) / l)
                    if i > 0:
                        p[i] -= c
                    if i + k < n - 1:
                        p[i + k] += c
        for i in range(n):                                                   # no two pieces in one place
            for j in range(i + 5, n):
                d = p[j] - p[i]
                l = (d[0] ** 2 + d[1] ** 2 + d[2] ** 2) ** .5 + 1e-9
                need = thick[i] + thick[j] + .004
                if l < need:
                    c = d * (.5 * (need - l) / l)
                    if i > 0:
                        p[i] -= c
                    if j < n - 1:
                        p[j] += c
        for i in range(1, n - 1):                                            # and within the ball of the gland
            l = ((p[i, 0] / semi[0]) ** 2 + (p[i, 1] / semi[1]) ** 2 + (p[i, 2] / semi[2]) ** 2) ** .5
            if l > 1:
                p[i] *= 1 / l
    return p


def tangle(seed, length=4.2, n=150):
    """One gland: a tube 0.05 wide and, for its last quarter, a duct 0.022 wide, wound up in an irregular ball 0.45 across and 0.3 high. Ends on top."""
    rng = np.random.default_rng(seed)
    thick = np.interp(np.arange(n) / (n - 1), [0, .70, .78, 1], [.025, .025, .011, .011])
    semi = np.array([.225, .225, .15]) - .025
    turn = rng.uniform(0, 2 * np.pi) + np.cumsum(rng.uniform(1.7, 2.9, 8))    # about seven bends, each to another side of the ball
    r, z = rng.uniform(.55, .95, 8), rng.permutation(np.linspace(-.85, .85, 8))
    knots = np.stack([r * np.cos(turn) * semi[0], r * np.sin(turn) * semi[1], z * semi[2]], 1)
    p = smooth_path(np.concatenate([knots, [[.02, .01, .15]]]), n=n)
    p[-1] = [0, 0, .152]
    first = np.linalg.norm(np.diff(p, axis=0), axis=1).mean()
    return _settle(p, first, length / (n - 1), thick, semi, 6000), thick


def least_gap(p, r):
    d = np.linalg.norm(p[:, None] - p[None], axis=-1) - r[:, None] - r[None]
    i, j = np.indices(d.shape)
    return d[abs(i - j) > 6].min()


# ------------------------------------------------------------------ hairs, their glands and muscles: what the rest must keep clear of
def muscle_paths(who):
    """Two straps from the foot on the follicle, one on either side past the oil gland, up to just under the epidermis; each splits in three at the top."""
    ex, ey = plan.HAIRS[who]
    foot, top = np.array([ex - 1.07, ey, -1.0]), np.array([ex + .45, ey, -.155])
    out = []
    for side in (-1, 1):
        t = np.linspace(0, 1, 26)
        bow = .030 + .160 * np.exp(-((t - .40) / .24) ** 2) + .035 * ease(t, .5, 1)
        p = foot + (top - foot) * t[:, None]
        p[:, 1] += side * bow
        p[:, 2] -= .050 * np.sin(np.pi * t)
        if who == 'front':                                                   # its strap stays wholly behind the cut face
            p[:, 1] += side * (.045 + .10 * ease(t, .35, .8))
        out.append((side, p))
    return out


for who in plan.HAIRS:
    q, way = plan.root(who)
    put('A', 'follicle', q, np.interp(way, *plan.WIDE.T), who)
    for s in [*plan.SACS, plan.FAR_SAC]:
        put('A', 'oil gland', [(plan.HAIRS[who][0] + x, plan.HAIRS[who][1] + y, z) for x, z, y, _ in s], [r + .006 for *_, r in s], who)
    for side, p in muscle_paths(who):
        put('A', 'hair muscle', p, .040, who)

# ------------------------------------------------------------------ sweat glands
shapes = [tangle(200 + k) for k in range(7)]
sharp = lambda p: float((lambda t: np.degrees(np.arccos((t[1:] * t[:-1]).sum(1).clip(-1, 1))).max())(unit(np.diff(p, axis=0))))
print('CHECK coils: sharpest bend from one point to the next, degrees', [round(sharp(p)) for p, _ in shapes], 'size', [tuple(np.ptp(p, axis=0).round(2) + .05) for p, _ in shapes[:3]])
print('CHECK coils: least gap between their own turns', [round(float(least_gap(*s)), 4) for s in shapes], 'length', round(float(np.linalg.norm(np.diff(shapes[0][0], axis=0), axis=1).sum()), 2))


def coil(k, where, rng, squash=1.):
    p, r = shapes[k % len(shapes)]
    a = rng.uniform(0, 2 * np.pi)
    c, s = np.cos(a), np.sin(a)
    p = p * [1 if rng.random() < .5 else -1, 1, 1]
    return np.stack([p[:, 0] * c - p[:, 1] * s, p[:, 0] * s + p[:, 1] * c, p[:, 2] * squash], 1) + where, r


rng = np.random.default_rng(5)
for i, ((x, y), z) in enumerate(zip(plan.PORES_A, plan.DEPTH_A)):
    p, r = coil(i, (x, y, z), rng)
    put('A', 'sweat coil', p, r, i)
for i, ((x, y), z) in enumerate(zip(plan.PORES_A, plan.DEPTH_A)):
    px, py = F['ducts_a'][i]
    start, crowd = np.array([x, y, z + .152]), Crowd('A', {'follicle', 'oil gland', 'hair muscle', 'sweat coil'})
    top, base = level('A', 'top', px, py), level('A', 'pap', px, py)
    t = np.linspace(0, 1, 26)[:, None]
    mid = start * (1 - t) + np.array([px, py, base - .05]) * t
    wave = rng.uniform(0, 6, 2)
    mid[:, 0] += .030 * np.sin(9 * t[:, 0] + wave[0]) * np.sin(np.pi * t[:, 0])
    mid[:, 1] += (0 if i == 0 else .030) * np.sin(8 * t[:, 0] + wave[1]) * np.sin(np.pi * t[:, 0])
    mid = dodge(crowd, mid[1:], .011, .010)
    s = np.linspace(0, 1, 11)                                                # one loose turn on its way through the epidermis
    up = np.stack([px + .010 * np.sin(2 * np.pi * s), py + .010 * (np.cos(2 * np.pi * s) - 1) * (i > 0), base - .02 + (top - base + .012) * s], 1)
    put('A', 'sweat duct', np.concatenate([[start], mid, up]), np.concatenate([np.full(len(mid) + 9, .011), [.012, .014, .016]]), i)

pores = L['pores_b']
front = [i for i, (x, y) in enumerate(pores) if y == -1.5]
spots = pores + rng.normal(0, .05, pores.shape) * (pores[:, 1:] != -1.5)
depth = np.where(np.arange(len(pores)) % 2 == 0, -1.42, -1.80)
row = 0
for k, ys in enumerate(plan.PORES_B):                                        # neighbors at different depths
    depth[row:row + len(ys)] = np.where((np.arange(len(ys)) + k) % 2 == 0, -1.42, -1.80); row += len(ys)
depth[front] = [-1.44, -1.80, -1.42]
for _ in range(300):                                                         # the coils push each other aside
    for i in range(len(spots)):
        for j in range(i):
            d = (spots[j] - spots[i]) / [1, 1]
            z = (depth[j] - depth[i]) / .30
            l = np.hypot(np.linalg.norm(d) / .47, z)
            if l < 1.02:
                push = unit(d) * .006
                for q, sg in ((i, -1), (j, 1)):
                    spots[q] += sg * push * ([1, 0] if q in front else [1, 1])
    spots = np.clip(spots, [-1.26, -1.5], [1.24, 1.26])
    inner = [i for i in range(len(spots)) if i not in front]
    spots[inner, 1] = spots[inner, 1].clip(-1.24)
for i, (x, y) in enumerate(spots):
    p, r = coil(i + 3, (x, y, depth[i] + rng.normal(0, .015)), rng)
    put('B', 'sweat coil', p, r, i)
for i, (px, py) in enumerate(pores):
    c = next(l for l in LINES['B'] if l['kind'] == 'sweat coil' and l['of'] == i)
    start, crowd = c['path'][-1], Crowd('B', {'sweat coil', 'sweat duct'})
    base = level('B', 'pap', px, py)
    t = np.linspace(0, 1, 24)[:, None]
    mid = start * (1 - t) + np.array([px, py, base - .015]) * t
    keep_y = 0 if i in front else 1
    lift = ease(t[:, 0], 0, .6)[:, None]                                     # first out from among the coils, then up
    mid[:, :2] = start[:2] * (1 - lift) + np.array([px, py]) * lift
    wave = rng.uniform(0, 6, 2)
    mid[:, 0] += .022 * np.sin(10 * t[:, 0] + wave[0]) * np.sin(np.pi * t[:, 0])
    mid[:, 1] += keep_y * .022 * np.sin(9 * t[:, 0] + wave[1]) * np.sin(np.pi * t[:, 0])
    mid = dodge(crowd, mid[1:], .011, .006)
    horn, top = level('B', 'horn', px, py), level('B', 'top', px, py)
    s = np.linspace(0, 1, 9)[1:]
    a0 = rng.uniform(0, 6.28)
    peg = np.stack([px + .010 * s * np.cos(a0 - 3 * (1 - s)), py + .010 * s * np.sin(a0 - 3 * (1 - s)), mid[-1, 2] + (horn - mid[-1, 2]) * s], 1)
    s = np.linspace(0, 1, 5 * 10 + 1)[1:]                                    # five turns, 0.09 wide over all
    wide = .034 * ease(s, -.12, .10)
    screw = np.stack([px + wide * np.cos(a0 + 10 * np.pi * s), py + wide * np.sin(a0 + 10 * np.pi * s), horn + (top + .004 - horn) * s], 1)
    put('B', 'sweat duct', np.concatenate([[start], mid, peg, screw]), np.concatenate([np.full(1 + len(mid) + len(peg), .011), np.interp(s, [0, .86, 1], [.011, .011, .020])]), i)


# ------------------------------------------------------------------ nets
def sway(x, y):
    """The nets of a block rise and dip together by a few hundredths, so that they keep their order."""
    return .010 * np.sin(2.3 * x + 1.1 * y + .7) + .008 * np.sin(4.1 * y - 1.7 * x + 2.) + .004 * np.sin(7 * x + 5 * y)


def web(block, kind, wide, z, seeds, crowd, seed, wave=.07, reach=1.62, extra=None, gone=.12, blind=.12, twigs=.28):
    """A flat net: the walls between scattered points as threads that wind and change their width, keeping clear of what comes up through them. A share of the walls is
    left out (`gone`), a share ends blind, and from a share a twig goes off. Gives back its threads."""
    rng = np.random.default_rng(seed)
    v = Voronoi(seeds)
    P, W, runs, slack = [], [], [], []
    node = {}
    pairs = [r for r in v.ridge_vertices if -1 not in r]
    segs = [(v.vertices[a], v.vertices[b], a, b) for a, b in pairs]
    if extra:
        segs = extra
    for p, q, a, b in segs:
        if max(abs(p).min(), 0) > reach and max(abs(q).min(), 0) > reach or (abs(p) > reach + .3).any() or (abs(q) > reach + .3).any():
            continue
        l = np.linalg.norm(q - p)
        if l < .02:
            continue
        if extra is None and rng.random() < gone:
            continue
        n = max(int(l / .035), 2)
        ids = []
        one, two = rng.uniform(-1, 1, 2)
        body, ends = wide * rng.uniform(.70, 1.22), rng.random() < blind and n > 4
        for i in range(n + 1):
            if i in (0, n):
                key = a if i == 0 else b
                if key not in node:
                    node[key] = len(P); P.append(p if i == 0 else q); W.append(wide)
                ids.append(node[key])
            else:
                ids.append(len(P)); t = i / n
                side = np.array([-(q - p)[1], (q - p)[0]]) / l
                P.append(p + (q - p) * t + side * (wave * l / .4) * (one * np.sin(np.pi * t) + .6 * two * np.sin(2 * np.pi * t) + .25 * one * np.sin(3 * np.pi * t)))
                W.append(body + (wide - body) * abs(2 * t - 1) ** 3)
        if ends:                                                             # it runs out into finer branches that are not drawn
            ids = ids[:max(int(n * .62), 3)]
            for k, i in enumerate(ids[-3:]):
                W[i] *= (.8, .6, .35)[k]
        runs.append(ids)
        if extra is None and rng.random() < twigs and n > 5:
            m = ids[len(ids) // 2]
            way = np.arctan2(*(q - p)[::-1]) + rng.choice([-1, 1]) * rng.uniform(.6, 1.1)
            long, turn = rng.uniform(.10, .20), rng.uniform(-6, 6)
            twig = [m]
            for k in range(1, 6):
                way += turn * long / 5
                twig.append(len(P)); P.append(P[twig[-2]] + long / 5 * np.array([np.cos(way), np.sin(way)])); W.append(wide * np.interp(k, [0, 5], [.72, .30]))
            runs.append(twig)
    P, W = np.array(P), np.array(W)
    if len(crowd.p):
        for _ in range(80):
            g, who = crowd.nearest(np.column_stack([P, z + sway(*P.T)]), W)
            bad = g < .005
            if not bad.any():
                break
            away = P - who[:, :2]
            P[bad] += (unit(away) * (.005 - g)[:, None].clip(0, .02))[bad]
            Q, c = np.zeros_like(P), np.zeros(len(P))
            for ids in runs:
                for i, j in zip(ids, ids[1:]):
                    Q[i] += P[j]; Q[j] += P[i]; c[i] += 1; c[j] += 1
            P = np.where((c > 1)[:, None], .9 * P + .1 * Q / c.clip(1)[:, None], P)
    height = z + sway(*P.T) + .0045 * np.sin(P[:, 0] * 9 + seed) * np.sin(P[:, 1] * 8 + 2 * seed)
    return [put(block, kind, np.column_stack([P[ids], height[ids]]), W[ids]) for ids in runs]


def longest(block, kind):
    q = [dense(l['path'], l['wide']) for l in LINES[block] if l['kind'] == kind]
    return np.concatenate([x[0] for x in q])


OUT_OF_THE_WAY = {'follicle', 'oil gland', 'hair muscle', 'sweat coil', 'sweat duct'}
for b in 'AB':
    crowd = Crowd(b, OUT_OF_THE_WAY)
    web(b, 'vein net low', .011, NET[b]['low'], plan.scatter(5.5, 2.0, 91 if b == 'A' else 92, jitter=.2), crowd, 1)
    web(b, 'artery net', .011, NET[b]['artery'], plan.scatter(6.5, 2.0, 93 if b == 'A' else 94, jitter=.2), crowd, 2)
    if b == 'A':
        web(b, 'vein net top', .011, NET[b]['top'], plan.scatter(7.5, 2.0, 95, jitter=.2), crowd, 3)
    else:                                                                    # in the hand the topmost veins follow the furrows of the fingerprint
        segs, rows = [], {}
        for k in range(-1, 6):
            y = np.arange(-1.65, 1.7, .11)
            rows[k] = [(np.array([plan.ridge_middle(k, v) + plan.RIDGE / 2 + .012 * np.sin(5 * v + k), v]), f'{k}/{i}') for i, v in enumerate(y)]
            segs += [(p, q, a, c) for (p, a), (q, c) in zip(rows[k], rows[k][1:])]
        r2 = np.random.default_rng(6)
        for k in range(-1, 5):
            for i in sorted(r2.choice(np.arange(1, 30), 8, replace=False)):
                (p, a), (q, c) = rows[k][i], rows[k + 1][min(i + r2.integers(-1, 2), 30)]
                segs.append((p, q, a, c))
        web(b, 'vein net top', .011, NET[b]['top'], np.random.default_rng(0).uniform(-1, 1, (5, 2)), crowd, 3, wave=.10, extra=segs)

# the lower net: larger vessels on top of the fat
LOW = {'A': {'vein': [[(-1.7, -.98), (-1.1, -1.06), (-.55, -.98), (0, -.93), (.55, -1.0), (1.1, -.72), (1.7, -.62)], [(-1.7, .52), (-1.0, .60), (-.45, .72), (.05, .66), (.62, .72), (1.15, .74), (1.7, .84)], [(0, -.93), (.06, -.45), (-.02, .1), (.05, .66)], [(.62, .72), (.72, 1.1), (.62, 1.7)],
                      [(.55, -1.0), (.80, -.50), (.74, .10), (.98, .42), (1.15, .74)], [(-1.1, -1.06), (-1.30, -.55), (-1.12, -.05), (-1.25, .30), (-1.0, .60)], [(-.02, .1), (.36, -.06), (.78, -.10)], [(-1.12, -.05), (-.66, .10), (-.36, -.02), (-.01, -.12)], [(.0, -.93), (.16, -1.28), (.02, -1.7)], [(-1.0, .60), (-.92, 1.05), (-1.12, 1.7)]],
             'artery': [[(-1.7, -.80), (-1.1, -.86), (-.55, -.80), (0, -.75), (.5, -.80), (1.05, -.54), (1.7, -.42)], [(-1.7, .70), (-1.05, .78), (-.5, .90), (0, .86), (.12, .84), (.55, .88), (1.1, .92), (1.7, 1.02)], [(-.2, -.77), (-.14, -.4), (-.2, .1), (-.14, .50), (-.12, .87)],
                         [(.5, -.80), (.62, -.40), (.55, .12), (.70, .50), (.80, .89)], [(-1.1, -.86), (-1.02, -.40), (-1.32, .10), (-1.05, .78)], [(-.17, -.1), (.20, .12), (.56, .16)], [(.80, .89), (.94, 1.25), (.86, 1.7)], [(-1.1, -.86), (-1.0, -1.25), (-1.15, -1.7)]]},
       'B': {'vein': [[(-1.7, -.72), (-1.0, -.80), (-.3, -.70), (.35, -.78), (1.0, -.70), (1.7, -.80)], [(-1.7, .92), (-1.0, .86), (-.3, .95), (.4, .88), (1.05, .95), (1.7, .88)], [(-.3, -.70), (-.42, -.2), (-.30, .4), (-.3, .95)], [(1.0, -.70), (1.02, 0), (1.05, .95)],
                      [(-1.0, -.80), (-1.16, -.2), (-.98, .3), (-1.0, .86)], [(-.38, .1), (.10, .18), (.52, .02), (1.02, .06)], [(-1.08, .05), (-.75, .0), (-.38, -.12)], [(.35, -.78), (.42, -1.2), (.30, -1.7)], [(-.3, .95), (-.42, 1.3), (-.30, 1.7)]],
             'artery': [[(-1.7, -.56), (-1.0, -.63), (-.3, -.54), (.35, -.62), (1.0, -.53), (1.7, -.63)], [(-1.7, 1.08), (-1.0, 1.02), (-.3, 1.11), (.4, 1.04), (1.05, 1.11), (1.7, 1.04)], [(.35, -.62), (.28, -.1), (.36, .45), (.4, 1.04)],
                         [(-1.0, -.63), (-.86, -.1), (-1.02, .5), (-1.0, 1.02)], [(1.0, -.53), (.86, -.05), (.98, .45), (1.05, 1.11)], [(-.92, .15), (-.55, .32), (-.05, .20), (.31, .16)], [(-.3, -.54), (-.50, -1.1), (-.38, -1.7)]]}}
for b in 'AB':
    for kind, wide, lift in (('vein', .050, .050), ('artery', .030, .036)):
        for one, q in enumerate(LOW[b][kind]):
            p = smooth_path(q, step=.05)
            size = 1 if one < 2 else (.80, .62, .70)[one % 3]                # the two main ones of each kind, and thinner ones between them
            p[1:-1, :2] += .022 * np.stack([np.sin(p[1:-1, 1] * 8 + one), np.sin(p[1:-1, 0] * 7 + 2 * one)], 1) * np.sin(np.linspace(0, np.pi, len(p)))[1:-1, None].clip(0, .5)
            z = level(b, 'fat', *p.T) + lift + (.0 if kind == 'vein' else .0)
            if b == 'B':                                                     # here the coils lie right under the dermis: the vessels pass above them
                z = np.maximum(z, -1.215)
            z = np.convolve(np.pad(z, 4, 'edge'), np.ones(9) / 9, 'valid')
            crowd = Crowd(b, OUT_OF_THE_WAY | ({f'{k} low' for k in ('vein',)} if kind == 'artery' else set()))
            w = wide * size * (1 + .10 * np.sin(np.linspace(0, 9, len(p)) + one))
            p = dodge(crowd, np.column_stack([p, z]), w, .006, rounds=120)
            put(b, f'{kind} low', p, w)

# risers: an artery and a vein side by side from the lower net to the upper
for b in 'AB':
    r2, made = np.random.default_rng(33), []
    low = {k: longest(b, f'{k} low') for k in ('artery', 'vein')}
    high = {'artery': longest(b, 'artery net'), 'vein': longest(b, 'vein net low')}
    crowd = Crowd(b, OUT_OF_THE_WAY)
    options = []
    for _ in range(900):
        a0 = low['artery'][r2.integers(len(low['artery']))]
        if (abs(a0[:2]) > 1.38).any():
            continue
        v0 = low['vein'][np.linalg.norm(low['vein'] - a0, axis=1).argmin()]
        near = high['artery'][np.linalg.norm(high['artery'][:, :2] - a0[:2], axis=1) < .16]
        if not len(near):
            continue
        a1 = near[r2.integers(len(near))]
        v1 = high['vein'][np.argmin(abs(np.linalg.norm(high['vein'][:, :2] - a1[:2], axis=1) - .055))]
        pair = []
        for p0, p1 in ((a0, a1), (v0, v1)):
            t = np.linspace(0, 1, 16)[:, None]
            q = p0 * (1 - t) + p1 * t
            q[:, :2] = p0[:2] * (1 - ease(t, 0, 1)) + p1[:2] * ease(t, 0, 1) + .012 * np.sin(np.pi * t) * np.sin(7 * t + r2.uniform(0, 6, 2))
            pair.append(q)
        g = min(crowd.nearest(q, np.full(len(q), .013))[0].min() for q in pair)
        apart = np.linalg.norm(pair[0][:, None] - pair[1][None], axis=-1).min() - .026
        cross = Crowd(b, {'vein low'}).nearest(pair[0][2:], np.full(14, .013))[0].min() if g > .004 else -1
        others = Crowd(b, {'vein net low'}).nearest(pair[0][-6:], np.full(6, .013))[0].min() if g > .004 else -1
        options.append((min(g, apart, cross, others), a1[:2], pair))
    options.sort(key=lambda o: -o[0])
    for g, xy, pair in options:
        if g > .002 and all(np.linalg.norm(xy - o) > .85 for o in made) and len(made) < 6:
            made.append(xy)
            put(b, 'artery riser', pair[0], .013); put(b, 'vein riser', pair[1], .013)
    print('CHECK risers in', b, len(made), 'pairs')

# ------------------------------------------------------------------ nerves
ALL = OUT_OF_THE_WAY | {'vein low', 'artery low', 'artery riser', 'vein riser'}
NERVE = {'A': [([(-.32, -.02, -3.75), (-.40, .06, -3.0), (-.34, .20, -2.3), (-.42, .28, -1.75), (-.45, .30, -1.50)], [.085, .08, .075, .06, .05]),
               ([(-.45, .30, -1.50), (-.80, -.25, -1.47), (-.95, -.75, -1.44), (-.72, -1.25, -1.42), (-.30, -1.38, -1.38)], [.045, .04, .036, .03, .026]),
               ([(-.45, .30, -1.50), (.10, .22, -1.45), (.72, .02, -1.42), (.95, -.35, -1.36)], [.04, .034, .028, .024])],
         'B': [([(1.02, -1.8, -2.92), (1.05, -1.2, -2.90), (1.00, -.4, -2.96), (1.06, .5, -2.92), (1.02, 1.1, -2.90), (1.05, 1.8, -2.92)], [.10] * 6),
               ([(1.00, -.4, -2.96), (.78, -.32, -2.5), (.66, -.22, -1.95), (.62, -.18, -1.2)], [.06, .055, .038, .026]),
               ([(1.06, .5, -2.92), (.3, .55, -2.6), (-.62, .5, -2.2), (-.72, .42, -1.2)], [.055, .05, .038, .026])]}
for b in 'AB':
    for knots, wide in NERVE[b]:
        p = smooth_path(knots, step=.07)
        w = np.interp(np.linspace(0, 1, len(p)), np.linspace(0, 1, len(wide)), wide)
        put(b, 'nerve trunk', dodge(Crowd(b, ALL), p, w, .006, rounds=150), w)
# the two vessels that run with the great nerve of the pad, and the pair that feeds the arm's nets from below
put('B', 'artery trunk', smooth_path([(.86, -1.8, -3.08), (.84, -.8, -3.10), (.86, .2, -3.12), (.85, 1.1, -3.08), (.86, 1.8, -3.08)], step=.08), .055)
put('B', 'vein trunk', smooth_path([(.97, -1.8, -3.16), (1.0, -.7, -3.18), (.98, .3, -3.20), (1.0, 1.1, -3.16), (.98, 1.8, -3.16)], step=.08), .070)
for b, kind, wide, knots in (('A', 'artery', .040, [(-.16, -.28, -3.75), (-.22, -.2, -3.0), (-.10, -.14, -2.3), (-.20, -.10, -1.9)]), ('A', 'vein', .058, [(.10, -.30, -3.75), (.03, -.22, -3.0), (.16, -.12, -2.3), (.05, -.08, -1.9)]),
                             ('B', 'artery', .034, [(.84, -.8, -3.10), (.60, -.72, -2.6), (.45, -.70, -2.1), (.42, -.66, -1.6)]), ('B', 'vein', .055, [(1.0, -.7, -3.18), (.40, -.95, -2.65), (.24, -.92, -2.1), (.22, -.86, -1.6)])):
    line = longest(b, f'{kind} low')
    others = {'nerve trunk', *OUT_OF_THE_WAY} | ({'vein low', 'vein feeder'} if kind == 'artery' else {'artery low', 'artery feeder'})
    free, best = Crowd(b, others), (-9, None)
    for end in line[np.linalg.norm(line[:, :2] - np.array(knots[-1][:2]), axis=1) < .45][::4]:    # it comes up where there is most room between the glands
        q = smooth_path([*knots[:-1], (end[0], end[1] - .04, knots[-1][2]), end], step=.07)
        g = free.nearest(q[2:-2], np.full(len(q) - 4, wide))[0].min() - .04 * np.linalg.norm(end[:2] - np.array(knots[-1][:2]))
        best = max(best, (g, q), key=lambda o: o[0])
    p = best[1]
    put(b, f'{kind} feeder', dodge(Crowd(b, others), p, wide, .006, rounds=150), wide)

for b in 'AB':
    top, below, crowd = longest(b, 'vein net top'), longest(b, 'vein net low'), Crowd(b, OUT_OF_THE_WAY | {'artery net', 'artery riser'})
    r2, made = np.random.default_rng(12), []
    d, i = cKDTree(below[:, :2]).query(top[:, :2])
    for j in r2.permutation(np.flatnonzero((d < .05) & (abs(top[:, :2]) < 1.42).all(1))):
        q = np.linspace(top[j], below[i[j]], 6)
        if len(made) < 12 and all(np.linalg.norm(top[j, :2] - o) > .55 for o in made) and crowd.nearest(q, np.full(6, .009))[0].min() > .001:
            made.append(top[j, :2]); put(b, 'vein link', q, .009)
    print('CHECK the two nets of veins join in', b, 'at', len(made), 'places')

THREADS = ALL | {'nerve trunk'}
for b in 'AB':
    crowd = Crowd(b, OUT_OF_THE_WAY | {'artery riser', 'vein riser'})
    if b == 'A':
        web(b, 'nerve net', .010, NET[b]['nerve'], plan.scatter(4.2, 2.0, 96, jitter=.30), crowd, 4, wave=.10, gone=.24, blind=.16, twigs=.35)
        run = lambda x: np.array([x, -1.455 + .014 * np.sin(5 * x) + .008 * np.sin(11 * x)])      # a thread behind the front face, for the endings there
        segs = [(run(x), run(x + .1), i, i + 1) for i, x in enumerate(np.arange(-1.6, 1.6, .1))]
    else:                                                                    # a line under every row of papillae
        segs = []
        for k in range(6):
            for side in (-1, 1):
                y = np.arange(-1.6, 1.65, .15)
                q = [(np.array([plan.ridge_middle(k, v) + side * (.105 + .014 * np.sin(6 * v + k) + .008 * np.sin(13 * v + 2 * k)), v]), f'{k}/{side}/{i}') for i, v in enumerate(y)]
                segs += [(p, r, a, c) for (p, a), (r, c) in zip(q, q[1:])]
                if side == 1:
                    segs += [(last[i][0], q[i][0], last[i][1], q[i][1]) for i in range(2 + k % 3, len(y), 5)]
                elif k:
                    segs += [(last[i][0], q[i][0], last[i][1], q[i][1]) for i in range(1 + k % 4, len(y), 6)]
                last = q
    web(b, 'nerve net', .010, NET[b]['nerve'], np.random.default_rng(0).uniform(-1, 1, (5, 2)), crowd, 5, wave=.012 if b == 'A' else .05, extra=segs)
    net = longest(b, 'nerve net')
    r2 = np.random.default_rng(8)
    trunks = longest(b, 'nerve trunk')
    trunks = trunks[(trunks[:, 2] > -1.75) & (abs(trunks[:, :2]) < 1.35).all(1)]
    made, best = [], []
    crowd = Crowd(b, ALL)
    for _ in range(700):                                                     # branches from the trunks up to the net
        p0 = trunks[r2.integers(len(trunks))]
        near = net[np.linalg.norm(net[:, :2] - p0[:2], axis=1) < .5]
        if not len(near):
            continue
        p1 = near[r2.integers(len(near))]
        t = np.linspace(0, 1, 16)[:, None]
        q = p0 * (1 - t) + p1 * t
        q[:, :2] = p0[:2] * (1 - ease(t, 0, 1)) + p1[:2] * ease(t, 0, 1) + .02 * np.sin(np.pi * t) * np.sin(6 * t + r2.uniform(0, 6, 2))
        best.append((crowd.nearest(q, np.full(16, .014))[0].min(), p1[:2], q))
    ends = [l for l in LINES[b] if l['kind'] == 'nerve trunk' and (abs(l['path'][-1][:2]) < 1.35).all() and l['path'][-1][2] > -1.45]
    for l in ends:                                                           # every trunk goes on into a branch, none ends blind
        p0 = l['path'][-1]
        options = []
        for p1 in net[np.linalg.norm(net[:, :2] - p0[:2], axis=1) < .35]:
            t = np.linspace(0, 1, 16)[:, None]
            q = p0 * (1 - t) + p1 * t
            q[:, :2] = p0[:2] * (1 - ease(t, 0, 1)) + p1[:2] * ease(t, 0, 1)
            options.append((crowd.nearest(q[2:], np.full(14, .014))[0].min(), q))
        g, q = max(options, key=lambda o: o[0])
        made.append(q[-1, :2]); put(b, 'nerve riser', q, np.linspace(l['wide'][-1], .012, 16))
    for g, xy, q in sorted(best, key=lambda o: -o[0]):
        if g > -.012 and all(np.linalg.norm(xy - o) > .75 for o in made) and len(made) < 7:
            made.append(xy); put(b, 'nerve riser', q, np.linspace(.020, .012, 16))
    print('CHECK nerve branches in', b, len(made))

# ------------------------------------------------------------------ push apart what still overlaps
KIND = {**dict.fromkeys(('vein low', 'vein net low', 'vein net top', 'vein riser', 'vein link', 'vein feeder', 'vein trunk'), 'vein'), **dict.fromkeys(('artery low', 'artery net', 'artery riser', 'artery feeder', 'artery trunk'), 'artery'),
        **dict.fromkeys(('nerve trunk', 'nerve riser', 'nerve net'), 'nerve'), **dict.fromkeys(OUT_OF_THE_WAY, 'still')}


def apart(b, gap=.004, rounds=140):
    """Vessels and nerves yield to one another and to glands, hairs and muscles; where they join, they stay joined."""
    move = [l for l in LINES[b] if KIND.get(l['kind'], 'still') != 'still']
    size = np.append(0, np.cumsum([len(l['path']) for l in move]))
    P, kind = np.concatenate([l['path'] for l in move]), np.repeat([KIND[l['kind']] for l in move], np.diff(size))
    # points in one place are one point
    _, first, node = np.unique(np.round(P, 6), axis=0, return_index=True, return_inverse=True)
    node = node.ravel()
    X = P[first].copy()
    # the end of a branch rides on the line it comes from
    joins = []
    for i, l in enumerate(move):
        for e, end in ((size[i], l['path'][0]), (size[i + 1] - 1, l['path'][-1])):
            if (node == node[e]).sum() > 1:
                continue
            best = (.075, None)
            for j, o in enumerate(move):
                if j == i or KIND[o['kind']] != KIND[l['kind']]:
                    continue
                q = o['path']
                t = (((end - q[:-1]) * np.diff(q, axis=0)).sum(1) / (np.diff(q, axis=0) ** 2).sum(1)).clip(0, 1)
                d = np.linalg.norm(q[:-1] + t[:, None] * np.diff(q, axis=0) - end, axis=1)
                if d.min() < best[0]:
                    k = d.argmin()
                    best = (d.min(), (node[e], node[size[j] + k], node[size[j] + k + 1], t[k]))
            if best[1]:
                joins.append(best[1])
    # each line looked at closely: points between its own points
    seg = np.concatenate([np.arange(a, z - 1) for a, z in zip(size[:-1], size[1:])])
    n = np.maximum((np.linalg.norm(P[seg + 1] - P[seg], axis=1) / .014).astype(int), 1)
    one = np.repeat(seg, n)
    t = np.concatenate([np.arange(k) / k for k in n])[:, None]
    R = np.concatenate([l['wide'] for l in move])
    r = R[one] * (1 - t[:, 0]) + R[one + 1] * t[:, 0]
    still = Crowd(b, OUT_OF_THE_WAY)
    old = X.copy()
    for turn in range(rounds):
        Q = X[node[one]] * (1 - t) + X[node[one + 1]] * t
        push, worst = np.zeros_like(Q), 9
        way = unit(X[node[one + 1]] - X[node[one]])
        aside = unit(np.cross(way, [0, 0, 1]) + 1e-5)
        for me in ('vein', 'artery', 'nerve'):
            m = kind[one] == me
            for who in ('still', 'vein', 'artery', 'nerve'):
                if who == me:
                    continue
                c = still
                if who != 'still':
                    c = Crowd.__new__(Crowd)
                    c.p, c.r = Q[kind[one] == who], r[kind[one] == who]
                    c.sizes = [(cKDTree(c.p[k]), c.r[k]) for lo, hi in ((0, .008), (.008, .02), (.02, .045), (.045, 9)) for k in [(c.r >= lo) & (c.r < hi)] if k.any()]
                g, flee = c.nearest(Q[m], r[m])
                inside = (abs(Q[m][:, :2]) < 1.56).all(1)
                worst = min(worst, g[inside].min())
                f = Q[m] - flee
                f -= way[m] * (f * way[m]).sum(1)[:, None]                   # sideways, also where it is met head on
                f = np.where(np.linalg.norm(f, axis=1, keepdims=True) < .002, aside[m], unit(f))
                f = f * (gap - g).clip(0, .03)[:, None] * (1.0 if who == 'still' else .55)
                push[m] += f
        if worst > gap * .3:
            break
        D, c = np.zeros_like(X), np.zeros(len(X))
        for idx, w in ((node[one], 1 - t[:, 0]), (node[one + 1], t[:, 0])):
            hit = np.linalg.norm(push, axis=1) > 0
            np.add.at(D, idx[hit], push[hit] * w[hit, None]); np.add.at(c, idx[hit], w[hit])
        X += D / c.clip(.6)[:, None]
        # keep the lines smooth: a push carries its neighbors along
        G, k = np.zeros_like(X), np.zeros(len(X))
        M = X - old
        np.add.at(G, node[seg], M[node[seg + 1]]); np.add.at(G, node[seg + 1], M[node[seg]]); np.add.at(k, node[seg], 1); np.add.at(k, node[seg + 1], 1)
        X = old + .72 * M + .28 * G / k.clip(1)[:, None]
        for e, p, q, u in joins:
            X[e] = X[p] * (1 - u) + X[q] * u
    print('CHECK pushed apart in', b, 'after', turn + 1, 'rounds; least room', round(float(worst), 4), '; moved at most', round(float(np.linalg.norm(X - old, axis=1).max()), 3), ';', len(joins), 'joins')
    for i, l in enumerate(move):
        l['path'] = X[node[size[i]:size[i + 1]]]


for b in 'AB':
    apart(b)
    for l in LINES[b]:                                                       # where a hair pulls the epidermis down like a funnel, the top nets pass under it
        if l['kind'] in ('artery net', 'vein net top'):
            p = l['path']
            p[:, 2] = np.minimum(p[:, 2], level(b, 'pap', p[:, 0], p[:, 1]) - l['wide'] - (.005 if l['kind'] == 'vein net top' else .032))

# loops: up through the middle of a papilla and down again, the way down one and a half times as wide
for b, seeds, rows in (('A', L['pa'], -1.06), ('B', L['pb'][:, :2], -1.0)):
    r2 = np.random.default_rng(44)
    arteries, veins = longest(b, 'artery net'), longest(b, 'vein net top')
    n, clear = 0, Crowd(b, {'follicle', 'oil gland', 'sweat duct'})
    arteries, veins = (q[(abs(q[:, 0]) < HALF - .02) & (q[:, 1] > -HALF)] for q in (arteries, veins))
    for i, (x, y) in enumerate(seeds):
        if not (abs(x) <= HALF + .01 and -HALF - .03 <= y <= rows):
            continue
        y = max(y, -1.5) if y > -1.48 else -1.5
        side = L['pb'][i, 3] if b == 'B' else (1 if r2.random() < .5 else -1)
        x0 = x + (side * .030 if b == 'B' and L['touch'][i] else 0)           # beside the touch corpuscle where there is one
        apart = .0085
        tip = min(level(b, 'pap', x0 + s, y) for s in (-.014, 0, .014)) - .0115
        base = {'A': max(level(b, 'pap', x0, y) - .070, -.19), 'B': -.53}[b]
        if tip < base + .03:                                                 # no papilla in the funnel of a hair
            continue
        limbs = []
        for s, lines, r, z in ((-1, arteries, .004, NET[b]['artery']), (1, veins, .006, NET[b]['top'])):
            s = s * side
            d = np.linalg.norm(lines[:, :2] - [x0 + s * .02, y], axis=1)
            foot = lines[d.argmin()] if y > -1.49 else lines[np.argmin(d + 5 * abs(lines[:, 1] + 1.5).clip(.0, .06))]
            up = np.array([x0 + s * apart * 1.15, y, base + .02])
            k = np.linspace(0, 1, 6)[:, None]                                 # along the net first, then in a bow up into the papilla, and round at the top
            bow = foot * (1 - k) ** 2 + np.array([up[0], y, min(foot[2] + .010, base)]) * 2 * k * (1 - k) + up * k ** 2
            limbs.append((np.array([*bow, (x0 + s * apart * 1.05, y, (base + tip) / 2), (x0 + s * apart * .95, y, tip - .012), (x0 + s * apart * .62, y, tip - .0030), (x0, y, tip)]), r))
        limbs = [(smooth_path(k, n=30), r) for k, r in limbs]
        if min(clear.nearest(k, np.full(30, r))[0].min() for k, r in limbs) < .002:      # none through a hair, a gland or a duct
            continue
        for (path, r), kind in zip(limbs, ('artery loop', 'vein loop')):
            put(b, kind, path, np.concatenate([np.full(28, r), [(r + .005) / 2, .005]]), i)
        n += 1
    print('CHECK loops in', b, n)

# bare endings: single threads up between the cells to the top of the living layer, 18 to the mm of the front cut on the arm, 11 on the finger
for b, per in (('A', 18), ('B', 11)):
    r2, net = np.random.default_rng(55), longest(b, 'nerve net')
    n = int(per * 3)
    crowd = Crowd(b, {'sweat duct', 'artery loop', 'vein loop'} | ({'follicle'} if b == 'A' else set()))
    done = 0
    for i in range(n):
        x0, best = -1.5 + (i + .5 + r2.uniform(-.3, .3)) * 3 / n, (-9, None)
        for tries in range(60):                                              # the first way up that keeps clear of ducts, hairs and loops
            x = np.clip(x0 + r2.normal(0, .004 + .0015 * tries), -1.485, 1.485)
            y = -1.5 + (r2.uniform(.012, .05) if i % 3 else .0)
            base, roof = level(b, 'pap', x, y), level(b, 'horn', x, y) - .006
            near = net[(net[:, 1] > -1.5) & (abs(net[:, 0]) < 1.49)]
            foot = near[np.argmin(np.linalg.norm(near[:, :2] - [x, y], axis=1) + 3 * abs(near[:, 1] + 1.455).clip(0, .1))]
            zig = lambda k: .005 * np.sin(k * 1.5 + i) + .002 * np.sin(k * 3.1 + 2 * i)
            s = np.linspace(0, 1, 9)
            up = np.stack([x + zig(s * 5), np.full(9, y), base + (roof - base) * s], 1)
            p = smooth_path([foot, (foot[0] * .4 + x * .6, foot[1] * .5 + y * .5, foot[2] * .55 + base * .45), *up], n=34)
            g = crowd.nearest(p, np.full(34, .004))[0].min()
            best = max(best, (g, p), key=lambda o: o[0])
            if g > .004:
                break
        put(b, 'bare ending', best[1], np.concatenate([np.full(31, .004), [.0048, .0062, .0058]]), i)
        done += 1
    print('CHECK bare endings in', b, done, 'over 3 mm of front cut =', round(done / 3, 1), 'per mm')

# round the hair that lies whole in the block: a thread reaches the follicle right below the mouth of the gland, splits in two and rings it; a second ring round its middle
q, way = plan.root('whole')
wide = np.interp(way, *plan.WIDE.T)
tang = unit(np.gradient(q, axis=0))
s1 = unit(np.cross(tang, [0, 1, 0]))
s2 = np.cross(tang, s1)


def round_root(at, turns, a0, spread, off=.007, n=30):
    a = np.linspace(0, 2 * np.pi * turns, n) + a0
    w = at + spread * np.linspace(0, 1, n)
    P = lambda M: np.stack([np.interp(w, way, M[:, k]) for k in range(3)], 1)
    p = P(q) + (np.interp(w, way, wide) + off)[:, None] * (np.cos(a)[:, None] * P(s1) + np.sin(a)[:, None] * P(s2))
    d = plan.follicle(p, 'whole')                                            # right on its skin
    c = P(q)
    return p + unit(p - c) * (off - d)[:, None]


stem = min((l for l in LINES['A'] if l['kind'] == 'nerve net'), key=lambda l: np.linalg.norm(l['path'][:, :2] - q[np.argmin(abs(way - .62)), :2] + [0, .12], axis=1).min())['path']
rings = [round_root(.60, 1.02, a, d) for a, d in ((.5, .030), (.5, -.022))] + [round_root(1.12, 1.02, .9, .026), round_root(1.12, 1.02, .9, -.03)]
for k, p in enumerate(rings):
    put('A', 'nerve ring', p, .0065, k)
for k in range(16):                                                          # and short threads along the hair between the rings
    p = round_root(.50, 0, k * 2 * np.pi / 16 + .2, .22, n=7)
    put('A', 'nerve ring', p, .0045, 10 + k)
for k in range(12):
    p = round_root(1.06, 0, k * 2 * np.pi / 12, .16, n=6)
    put('A', 'nerve ring', p, .0045, 30 + k)
branch = [l for l in LINES['A'] if l['kind'] in ('nerve riser', 'nerve trunk')]
for start in (rings[0][0], rings[2][0]):
    away = unit(start - np.array([np.interp(.60 if start is rings[0][0] else 1.12, way, q[:, k]) for k in range(3)]))
    pool = np.concatenate([dense(l['path'], l['wide'], .03)[0] for l in branch])
    options = []
    for p1 in pool[np.argsort(np.linalg.norm(pool - start, axis=1))[:260]]:
        p = smooth_path([start, start + away * .035, start * .5 + p1 * .5 + away * .04, p1], n=16)
        options.append((Crowd('A', ALL).nearest(p[3:-2], np.full(11, .007))[0].min() - .02 * np.linalg.norm(p1 - start), p))
    g, p = max(options, key=lambda o: o[0])
    print('CHECK thread to the hair: room', round(float(g), 4))
    put('A', 'nerve ring', p[::-1], np.linspace(.010, .007, 16), 50)

# an artery twig feeds the papilla in the bulb, and fine vessels make a basket round the root
bulb, low = plan.pocket('whole')[0], longest('A', 'artery low')
foot = low[np.linalg.norm(low - bulb[-1], axis=1).argmin()]
down = unit(bulb[-1] - bulb[0])
put('A', 'artery twig', dodge(Crowd('A', {'vein low', 'follicle', 'sweat coil'}), smooth_path([foot, foot * .4 + (bulb[-1] + down * .12) * .6 + [0, 0, -.03], bulb[-1] + down * .06, bulb[-2], bulb[1]], n=18), .010, .004, hold=5), np.linspace(.013, .008, 18))
for k in range(7):
    a = k * 2 * np.pi / 7
    p = round_root(1.45, .10 * (-1) ** k, a, .78, off=.006, n=12)
    put('A', 'basket', p, .005, k)
for k, w in enumerate((1.50, 1.68, 1.86, 2.04, 2.2)):
    put('A', 'basket', round_root(w, 1.0, .3 * k, .01, off=.006, n=22), .005, 10 + k)

# touch corpuscles: upright in the tips of the papillae, on the side of the deep peg; a nerve thread comes in at the foot
r2, net = np.random.default_rng(66), longest('B', 'nerve net')
n, least = 0, 9
for i in np.flatnonzero(L['touch']):
    x, y, k, side = L['pb'][i]
    y = -1.5 if y < -1.45 else y
    long, half = r2.uniform(.090, .112), r2.uniform(.0185, .0212)
    cx = x - side * .020
    ring = np.array([(u, v) for u in (-.7, 0, .7) for v in (-.7, 0, .7)]) * half
    top = min(level('B', 'pap', cx + u, y + v) for u, v in ring[np.linalg.norm(ring, axis=1) < half * .8]) - .006
    for _ in range(12):                                                      # lower it until all of it lies inside
        z = np.linspace(-1, 1, 9)
        wide = half * (1 - abs(z) ** 2.6) ** .5
        rim = min(float(level('B', 'pap', cx + w * np.cos(a), y + w * np.sin(a)) - (top - long / 2 + z0 * long / 2)) for z0, w in zip(z, wide) for a in np.linspace(0, 6.28, 7) if y + w * np.sin(a) >= -1.5)
        if rim > .004:
            break
        top -= .006
    least = min(least, rim)
    lean = r2.normal(0, .006, 2) * [1, y > -1.49]
    path = np.stack([cx + np.linspace(-1, 1, 7) * lean[0], y + np.linspace(-1, 1, 7) * lean[1], np.linspace(top - long, top, 7)], 1)
    put('B', 'touch', path, half * (1 - np.linspace(-1, 1, 7) ** 2 * .75) ** .5, i)
    d = np.linalg.norm(net[:, :2] - path[0, :2], axis=1)
    foot = net[d.argmin()]
    put('B', 'touch thread', smooth_path([foot, foot * .5 + path[0] * .5 + [0, 0, .02], path[0] - [0, 0, .022], path[0] + [0, 0, .006]], n=7), .0045, i)
    n += 1
print('CHECK touch corpuscles', n, '=', n / 9, 'per mm2; least cover by the papilla round them', round(least, 4))
# the nerve of the pressure corpuscle
on = plan.ONION[0]
trunk = next(l for l in LINES['B'] if l['kind'] == 'nerve trunk')['path']
put('B', 'stalk', smooth_path([trunk[np.argmin(abs(trunk[:, 1] - 1.12))], (1.22, 1.08, -2.74), (1.42, .86, -2.62), (1.487, .66, -2.6), (1.4995, .50, -2.6), (1.4995, 0, -2.6), (1.4995, -.44, -2.6)], step=.045), .016)


# ------------------------------------------------------------------ what runs through what
def clash(b, one, two, ends=.03):
    worst, count = 9, 0
    crowd = Crowd(b, two)
    if not len(crowd.p):
        return None
    for l in LINES[b]:
        if l['kind'] in one:
            q, r = dense(l['path'], l['wide'])
            s = np.append(0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1)))
            k = (s > ends) & (s < s[-1] - ends) & (abs(q[:, :2]) < HALF + .003).all(1)      # the cut faces count too
            if k.any():
                g = crowd.nearest(q[k], r[k])[0].min()
                if g < -.002:
                    print('   ', b, l['kind'], 'at', q[k][crowd.nearest(q[k], r[k])[0].argmin()].round(2), round(float(g), 4))
                worst, count = min(worst, g), count + (g < -.002)
    return round(float(worst), 4), int(count)


veins, arteries, nerves = {'vein low', 'vein net low', 'vein net top', 'vein link', 'vein riser', 'vein feeder', 'vein trunk'}, {'artery low', 'artery net', 'artery riser', 'artery feeder', 'artery trunk', 'artery twig'}, {'nerve trunk', 'nerve riser', 'nerve net'}
loops, bare = {'artery loop', 'vein loop'}, {'bare ending'}
for b in 'AB':
    for name, one, two in (('arteries in veins', arteries, veins), ('nerves in vessels', nerves, veins | arteries), ('arteries in ducts, coils, hairs', arteries, OUT_OF_THE_WAY - {'hair muscle'}), ('veins in ducts, coils, hairs', veins, OUT_OF_THE_WAY - {'hair muscle'}), ('nerves in ducts, coils, hairs', nerves, OUT_OF_THE_WAY - {'hair muscle'}),
                           ('ducts in coils', {'sweat duct'}, {'sweat coil'}), ('ducts in hairs and glands', {'sweat duct'}, {'follicle', 'oil gland'}), ('coils in hairs', {'sweat coil'}, {'follicle', 'oil gland', 'hair muscle'}), ('muscles in vessels', {'hair muscle'}, veins | arteries), ('muscles in glands', {'hair muscle'}, {'oil gland'}),
                           ('loops in ducts, hairs, glands', loops, {'follicle', 'oil gland', 'sweat duct'}), ('bare endings in ducts and hairs', bare, {'follicle', 'sweat duct'}), ('loops in bare endings', loops, bare)):
        print('CLASH', b, name, '(least room in mm, lines that overlap):', clash(b, one, two))
np.savez(f'{plan.TMP}/lines.npz', **{f'{b}/{i}/{k}': l[k] for b in 'AB' for i, l in enumerate(LINES[b]) for k in ('path', 'wide')}, index=json.dumps([(b, i, l['kind'], str(l['of'])) for b in 'AB' for i, l in enumerate(LINES[b])]))
