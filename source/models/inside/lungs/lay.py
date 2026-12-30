"""Step 7 of the lungs: where each piece goes when the lungs are taken apart, as on a plate in an anatomy book.

    python3 models/inside/lungs/lay.py             writes apart.json
    python3 models/inside/lungs/lay.py wide        only the segments on a wide screen anew; all else stays as it stands there

Worked out from the shadows the pieces throw on the picture: each lobe is moved in until it lies a few mm from what is there.
The segments then leave their lobe in the order they have in it. Their places are found by trying: small shifts and turns are
kept when the pieces lie closer together for it, show some of their outside and some of their cut faces, and run through
nothing on the way. Twice, for a phone (tall) and for a wide screen. Lengths in mm; the picture's right is the body's left.
"""
import json, multiprocessing, sys
import numpy as np
from numba import njit
from scipy import ndimage as nd
from scipy.spatial.transform import Rotation
from blocks import Box, HERE, TMP, ease, far, fill
from lobes import LOBES, PARTS

CELL, DEPTH = 2., -95.                                                       # width of a cell of the shadows; how far back everything is laid
SWING = -84.                                                                 # every lobe turns: the right ones show their inner side, the left ones their outer side
BLOCKS = {'left-posterior-segment': 'left-apical-segment', 'left-anterior-basal-segment': 'left-medial-basal-segment'}      # cut by the halves of one shared branch: they move as one


@njit
def _shade(p, f, mask):
    for t in range(len(f)):
        a, b, c = p[f[t, 0]], p[f[t, 1]], p[f[t, 2]]
        den = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        for x in range(int(min(a[0], b[0], c[0])), int(max(a[0], b[0], c[0])) + 1):
            for y in range(int(min(a[1], b[1], c[1])), int(max(a[1], b[1], c[1])) + 1):
                if abs(den) < 1e-6:
                    mask[y, x] = True
                    continue
                u = ((x + .5 - a[0]) * (c[1] - a[1]) - (y + .5 - a[1]) * (c[0] - a[0])) / den
                w = ((b[0] - a[0]) * (y + .5 - a[1]) - (b[1] - a[1]) * (x + .5 - a[0])) / den
                if u > -.3 and w > -.3 and u + w < 1.3:
                    mask[y, x] = True


SIZE = 700
ZERO = np.array([-700., 550.])                                               # the picture's lower left corner


def shade(skins, R=np.eye(3), mid=np.zeros(3), gap=0.):
    """The shadow of some skins, turned about `mid`, on the picture, grown by gap."""
    out = np.zeros((SIZE, SIZE), bool)
    for v, f in skins:
        q = (v - mid) @ R.T + mid
        _shade((q[:, [0, 2]] - ZERO) / CELL, f, out)
    return nd.binary_dilation(out, iterations=int(round(gap / CELL))) if gap >= CELL else out


def move(mask, dx, dz):
    a, b = int(round(dz / CELL)), int(round(dx / CELL))
    out = np.zeros_like(mask)
    H, W = mask.shape
    out[max(a, 0):H + min(a, 0), max(b, 0):W + min(b, 0)] = mask[max(-a, 0):H + min(-a, 0), max(-b, 0):W + min(-b, 0)]
    return out


def slide(there, mask, start, way, stop=None):
    """From `start` (dx, dz) on along `way` as long as the shadow lies clear, and no further than `stop`; None if it never does."""
    at = np.array(start, float)
    if (there & move(mask, *at)).any():
        return None
    while True:
        new = at + CELL * np.array(way)
        if (there & move(mask, *new)).any() or np.abs(new).max() > 900 or (stop is not None and (new - stop) @ np.array(way) > 0):
            return at
        at = new


# ------------------------------------------------------------------ the segments
WAY = np.array([.02, .05, .09, .14, .2, .28, .36, .44, .52, .6, .68, .78, .88, 1.])      # the moments of the way that are tested: closest at the start, where the pieces still lie side by side
FINE, HALF = 4., 48                                                          # width of a cell of a piece's own shadow, and half its size in cells
LEVEL = {'apical': 3, 'posterior': 3, 'anterior': 3, 'lateral': 2, 'medial': 2, 'superior-lingular': 2, 'inferior-lingular': 2, 'superior': 1}      # who lies higher than whom; the rest 0
rod = lambda way, share=1.: Rotation.from_rotvec(np.asarray(way) * share).as_matrix()
seen = lambda q: np.stack([q[..., 0], q[..., 2] + .105 * (q[..., 1] - DEPTH)], -1)      # right and up in the picture, for the page looks from 6 degrees above


@njit(fastmath=True)
def _deep(p, A, at, B, bt, field, lo, h):
    """How deep the points p of one piece, turned by A about its middle at `at`, lie in another, turned by B at `bt`."""
    worst = 0.
    X, Y, Z = field.shape
    a, b, c = at[0] - bt[0], at[1] - bt[1], at[2] - bt[2]
    for q in range(len(p)):
        x = A[0, 0] * p[q, 0] + A[0, 1] * p[q, 1] + A[0, 2] * p[q, 2] + a
        y = A[1, 0] * p[q, 0] + A[1, 1] * p[q, 1] + A[1, 2] * p[q, 2] + b
        z = A[2, 0] * p[q, 0] + A[2, 1] * p[q, 1] + A[2, 2] * p[q, 2] + c
        i = int((B[0, 0] * x + B[1, 0] * y + B[2, 0] * z - lo[0]) / h + .5)
        j = int((B[0, 1] * x + B[1, 1] * y + B[2, 1] * z - lo[1]) / h + .5)
        k = int((B[0, 2] * x + B[1, 2] * y + B[2, 2] * z - lo[2]) / h + .5)
        if 0 <= i < X and 0 <= j < Y and 0 <= k < Z:
            worst = max(worst, -field[i, j, k])
    return worst


@njit
def _over(a, b, right, up):
    """How many cells of the shadow a, moved right and up, lie on b."""
    n = 0
    for y in range(max(0, -up), min(a.shape[0], b.shape[0] - up)):
        for x in range(max(0, -right), min(a.shape[1], b.shape[1] - right)):
            n += a[y, x] and b[y + up, x + right]
    return n


class Piece:
    """A segment, or two that move as one, seen as the picture shows its lobe: turned, about its own middle."""

    def __init__(self, s, ids, lobe, swing, mid=None):
        v = [s[f'{i}|v'].astype(float) for i in ids]
        self.ids, self.lobe, self.level = ids, lobe, LEVEL.get(ids[0].split('-', 1)[1].replace('-segment', ''), 0)
        self.mid = (np.min([a.min(0) for a in v], 0) + np.max([a.max(0) for a in v], 0)) / 2 if mid is None else np.array(mid)
        start = np.cumsum([0] + [len(a) for a in v])
        cut = np.concatenate([s[f'{i}|c'][s[f'{i}|f'][:, 0]] > 1 for i in ids])
        v, f = (np.concatenate(v) - self.mid) @ swing.T, np.concatenate([s[f'{i}|f'] + a for i, a in zip(ids, start)])
        self.v, self.f, self.far = v, f, np.linalg.norm(v, axis=1).max()
        self.box = Box(v.min(0) - 7.5, v.max(0) + 7.5, 2.5)
        self.field = far(fill(self.box, v, f), 2.5).astype(np.float64)
        a = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        rng, size = np.random.default_rng(1), np.linalg.norm(a, axis=1)
        self.p = np.einsum('ij,ijk->ik', rng.dirichlet([1, 1, 1], 300), v[f[rng.choice(len(f), 300, p=size / size.sum())]])
        self.turns = [np.zeros(3)] + [np.radians(d) * np.array([np.cos(q), 0, np.sin(q)]) for d in (22, 35, 48) for q in np.arange(12) * np.pi / 6]
        self.shows, self.mask, self.wide, self.on_way = [], [], [], [[rod(t, x) for x in WAY] for t in self.turns]
        for t in self.turns:
            R = rod(t)
            front = np.maximum(-(a @ R.T)[:, 1], 0)
            share = front[cut].sum() / front.sum()
            self.shows.append(min(share / .45, (1 - share) / .45, 1))        # best when cut faces and outside are both in sight
            m = np.zeros((2 * HALF, 2 * HALF), bool)
            _shade(seen(v @ R.T + [0, DEPTH, 0]) / FINE + HALF, f, m)
            self.mask.append(m)
            self.wide.append(nd.binary_dilation(m))
        self.edge = [[(np.flatnonzero(m.any(k))[[0, -1]] + [0, 1] - HALF) * FINE for k in (0, 1)] for m in self.mask]      # left and right, bottom and top


def meet(A, a, B, b):
    """What two pieces cost: shadows that touch at the end, and how deep one runs into the other on the way. a, b: (turn, start, way)."""
    (s, x, d), (t, y, e) = a, b
    gap = (seen(x + d) - seen(y + e)) / FINE
    out = .6 * _over(A.mask[s], B.wide[t], int(round(gap[0])), int(round(gap[1])))
    for k, w in enumerate(WAY):
        p, q = x + w * d, y + w * e
        if np.linalg.norm(p - q) < A.far + B.far:
            out += 10 * (max(0, _deep(A.p, A.on_way[s][k], p, B.on_way[t][k], q, B.field, B.box.lo, 2.5) - 1) + max(0, _deep(B.p, B.on_way[t][k], q, A.on_way[s][k], p, A.field, A.box.lo, 2.5) - 1))
    return out


def back(aspect, clear, middle):
    """How far back the page has to stand (web/kit/explorer.js, fitDistance) for pieces with these edges to stay in sight while the model is turned,
    on a screen this many times as wide as high, of whose height this share is clear."""
    t = np.tan(np.radians(12))
    high, wide = t * clear, np.sin(np.arctan(t * aspect))

    def cost(left, right, bottom, top):
        r, z = np.maximum(-left, right), np.maximum(middle - bottom, top - middle)
        return .15 * (np.maximum((z + .1 * r) / high + r, r / wide) ** 12).mean() ** (1 / 12)
    return cost


def settle(P, start, way, turn, room, there=None, steps=9000, heat=12., free=True, seed=0):
    """Shift, turn, swap and move pieces until they lie well. start: where each one's middle is while its lobe is whole; way, turn: a first guess; room(left,
    right, bottom, top): what it costs that they reach so far, each of them; there: the shadow of what stands in the picture already."""
    rng, N = np.random.default_rng(seed), len(P)
    start, way, turn, level = np.array(start), np.array(way, float), np.array(turn), np.array([p.level for p in P])

    def alone(i, d, t):
        end = start[i] + d
        out = -22 * P[i].shows[t] + .06 * np.hypot(d[0], d[2]) + .05 * abs(d[1]) + .05 * np.degrees(np.linalg.norm(P[i].turns[t]))
        if there is not None:
            for w, cost in ((1., .6), (.5, .1)):
                x, z = (seen(start[i] + w * d) - ZERO) / FINE - HALF
                out += cost * _over(P[i].wide[t], there, int(round(x)), int(round(z)))
        return out

    def whole(way, turn):
        end = start + way
        e = np.array([P[i].edge[turn[i]] for i in range(N)]) + seen(end)[..., None]
        order = np.maximum(0, end[None, :, 2] - end[:, None, 2] + 14) * (level[:, None] > level[None])
        return room(*e[:, 0].T, *e[:, 1].T) + .8 * order.sum()
    both = lambda i, j, w, t: 0. if i == j else meet(P[i], (t[i], start[i], w[i]), P[j], (t[j], start[j], w[j]))
    pairs = np.array([[both(i, j, way, turn) for j in range(N)] for i in range(N)])
    own = np.array([alone(i, way[i], turn[i]) for i in range(N)])
    cost = pairs.sum() / 2 + own.sum() + whole(way, turn)
    best = cost, way, turn
    for k in range(steps):
        cool = 1 - k / steps
        w, t, moved = way.copy(), turn.copy(), [rng.integers(N)]
        i, what = moved[0], rng.random()
        if free and what < .2:
            t[i] = rng.integers(len(P[i].turns))
        elif what > .94:                                                     # two change places ...
            moved = list(rng.permutation(N)[:2])
            end = (start + way)[moved[::-1]]
            w[moved] = end - start[moved]
        elif what > .9:                                                      # ... or one jumps to where there may be room
            end = start + way
            w[i] = rng.uniform(end.min(0), end.max(0)) - start[i]
        else:
            w[i] += rng.normal(size=3) * [1, .5, 1] * (2 + 25 * cool * rng.random())
        w[moved, 1] = w[moved, 1].clip(-45, 45)
        q, a = pairs.copy(), own.copy()
        for i in moved:
            q[i] = q[:, i] = [both(i, j, w, t) for j in range(N)]
            a[i] = alone(i, w[i], t[i])
        new = q.sum() / 2 + a.sum() + whole(w, t)
        if new < cost or rng.random() < np.exp((cost - new) / (heat * cool ** 2 + .1)):
            cost, way, turn, pairs, own = new, w, t, q, a
            if cost < best[0]:
                best = cost, way, turn
    return best


JOB = {}


def _try(seed):
    return settle(**JOB, seed=seed)


def tried(times, **job):
    """The best of some tries, three at a time."""
    JOB.clear()
    JOB.update(job)
    with multiprocessing.get_context('fork').Pool(3) as pool:
        return min(pool.map(_try, range(times)), key=lambda x: x[0])


def main():
    s, t = np.load(f'{TMP}/skins.npz'), np.load(f'{TMP}/tubes.npz')
    skin = lambda z, k: (z[f'{k}|v'].astype(float), z[f'{k}|f'])
    trees = {'air': [skin(t, k) for k in ('air', 'rings-pipe', 'rings-left', 'air-thin')], 'artery': [skin(t, k) for k in ('artery0', 'artery-thin')],
             'vein': [skin(t, k) for k in ('vein-1', 'vein1', 'vein-thin')] + [skin(s, f'{x}-hilum') for x in LOBES], 'gristle': [skin(t, k) for k in ('rings-pipe', 'rings-left', 'plates')]}
    shadow = {k: shade(a, gap=0) for k, a in trees.items()}
    trunk = shadow['air'] | shadow['artery'] | shadow['vein']
    explode, wide, turn = {}, {}, {}
    # ---- the lobes
    swing = Rotation.from_euler('z', SWING, degrees=True).as_matrix()
    lobe = {}
    for side in LOBES:
        for k in LOBES[side]:
            v, f = skin(s, k)
            mid = (v.min(0) + v.max(0)) / 2
            lobe[k] = dict(mid=mid, side=side, mask=shade([(v, f)], swing, mid, 5.))
            turn[k] = [[0, 0, 1], SWING, mid.round(2).tolist()]
    here = trunk.copy()
    for k, x, way in (('right-lower-lobe', -76, 1), ('left-lower-lobe', 76, 1), ('right-middle-lobe', -70, -1), ('right-upper-lobe', -76, -1), ('left-upper-lobe', 78, -1)):
        L = lobe[k]
        at = slide(here, L['mask'], (x - L['mid'][0], (1257 - way * 420) - L['mid'][2]), (0, way))
        here |= move(L['mask'], *at)
        explode[k] = [at[0], DEPTH - L['mid'][1], at[1]]
    for side, s_, order in (('right', -1, ('right-middle-lobe', 'right-upper-lobe', 'right-lower-lobe')), ('left', 1, ('left-upper-lobe', 'left-lower-lobe'))):
        col, at = np.zeros_like(trunk), {}
        for n, k in enumerate(order):
            L = lobe[k]
            if n == 0:
                at[k] = np.array([s_ * 230 - L['mid'][0], 1270 - L['mid'][2]])
            else:
                way = 1 if 'lower' in k else -1
                at[k] = slide(col, L['mask'], (s_ * 230 - L['mid'][0], 1270 - way * 420 - L['mid'][2]), (0, way))
            col |= move(L['mask'], *at[k])
        rows = np.flatnonzero(col.any(1))
        lift = 1257 - ((rows[0] + rows[-1]) / 2 * CELL + ZERO[1])
        far = slide(trunk, col, (s_ * 160, lift), (-s_, 0))
        for k in order:
            wide[k] = [at[k][0] + far[0], DEPTH - lobe[k]['mid'][1], at[k][1] + far[1]]
    kept = json.load(open(f'{HERE}/apart.json')) if 'wide' in sys.argv[1:] else None
    if kept:
        explode, wide, turn = kept['explode'], kept['wide'], kept['turn']
    # ---- the segments
    around = np.zeros((SIZE // 2, SIZE // 2), bool)
    for v, f in trees['air'] + trees['artery'] + trees['vein']:
        _shade((seen(v) - ZERO) / FINE, f, around)
    for side, sign in (('right', -1), ('left', 1)):
        P = []
        for k in LOBES[side]:
            groups = {}
            for name in PARTS[k]:
                groups.setdefault(BLOCKS.get(f'{side}-{name}-segment', f'{side}-{name}-segment'), []).append(f'{side}-{name}-segment')
            P += [Piece(s, ids, k, swing, kept and turn[ids[0]][2]) for ids in groups.values()]
        inside = [swing @ (p.mid - lobe[p.lobe]['mid']) for p in P]
        way, turned = np.zeros((len(P), 3)), np.zeros(len(P), int)
        if kept:
            way = np.array([swing @ wide[p.ids[0]] for p in P])
            turned = np.array([np.linalg.norm(np.array(p.turns) - swing @ turn[p.ids[0]][0] * np.radians(turn[p.ids[0]][1]), axis=1).argmin() for p in P])
        for k in [] if kept else LOBES[side]:                                # first each lobe by itself
            mine = [i for i, p in enumerate(P) if p.lobe == k]
            _, way[mine], turned[mine] = tried(3, P=[P[i] for i in mine], start=[inside[i] for i in mine], way=[inside[i] * [.5, 0, .5] for i in mine], turn=[0] * len(mine),
                                               room=lambda a, b, c, d: .8 * (d.max() - c.min()) + .25 * (b.max() - a.min()) + 6 * max(0, b.max() - a.min() - 190))
        half = lambda a, b: 6 * max(0, 2 + max(-sign * (a if sign > 0 else b)))      # each lung keeps to its side
        phone, screen = back(390 / 844, .6, 1235.), back(1280 / 800, .66, 1257.)
        for out, room, free in ((explode, phone, True), (wide, screen, False))[bool(kept):]:
            start = [inside[i] + lobe[p.lobe]['mid'] + out[p.lobe] for i, p in enumerate(P)]
            cost, way, turned = tried(6, P=P, start=start, way=way, turn=turned, room=lambda a, b, c, d: room(a, b, c, d) + half(a, b), there=around, steps=30000, heat=14., free=free)
            q = turned
            worst = max(((max(_deep(A.p, rod(A.turns[a], w), x + w * d, rod(B.turns[b], w), y + w * e, B.field, B.box.lo, 2.5) for w in np.linspace(.05, 1, 20)), A.ids[0], B.ids[0])
                         for A, x, d, a in zip(P, start, way, q) for B, y, e, b in zip(P, start, way, q) if A is not B), key=lambda x: x[0])
            ends = np.array([np.array(p.edge[b]) + seen(x + d)[:, None] for p, x, d, b in zip(P, start, way, q)])
            print(side, 'phone' if out is explode else 'wide', 'cost', round(cost), 'of which reach', round(room(*ends[:, 0].T, *ends[:, 1].T)), '; from', ends[:, :, 0].min(0).round().tolist(), 'to', ends[:, :, 1].max(0).round().tolist(), '; deepest on the way', round(worst[0], 1), *worst[1:], flush=True)
            for p, d, b in zip(P, way, q):                                   # a segment rides on its lobe: its way and turn are seen from there
                for g in p.ids:
                    out[g] = swing.T @ d
                    if kept:
                        continue
                    angle = np.linalg.norm(p.turns[b])
                    turn[g] = [(swing.T @ p.turns[b] / max(angle, 1e-9)).round(5).tolist(), round(float(np.degrees(angle)), 2), p.mid.round(2).tolist()]
    # ---- the trees
    grow = lambda m, gap: nd.binary_dilation(m, iterations=int(gap / CELL))
    air, art, vein, gris = (shadow[k] for k in ('air', 'artery', 'vein', 'gristle'))
    up = slide(air | art, grow(vein, 5), (0, 420), (0, -1))[1]
    down = slide(air, grow(art, 5), (0, -420), (0, 1))[1]
    right = slide(air | art, grow(vein, 8), (420, 0), (-1, 0))[0]
    left = slide(air, grow(art, 8), (-420, 0), (1, 0))[0]
    lift = slide(air, grow(gris, 5), (0, 420), (0, -1))[1]
    beside = slide(air, grow(gris, 10), (420, 0), (-1, 0))[0]
    groups = {'Veins': ((0, 0, up), (right, 0, 0)), 'Arteries': ((0, 0, down), (left, 0, 0)), 'Cartilage': ((0, 0, lift), (beside, 0, 0))}
    clean = lambda d: {k: np.round(np.asarray(v, float), 2).tolist() for k, v in d.items()}
    json.dump({'explode': clean(explode), 'wide': clean(wide), 'turn': turn, 'groups': kept['groups'] if kept else groups}, open(f'{HERE}/apart.json', 'w'), indent=1)
    print({k: np.round(np.asarray(v, float)).tolist() for k, v in groups.items()})


if __name__ == '__main__':
    main()
