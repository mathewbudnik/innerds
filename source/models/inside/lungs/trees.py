"""Step 3 of the lungs: three trees, joined, set to measured widths, and grown on by rule until they fill the lungs.

    python3 models/inside/lungs/trees.py        writes tmp/trees.npz

What BodyParts3D gives (tmp/pieces.npz) stays where it is, but for the arteries and veins near the heart, which give way
to bronchi of a measured width. From its ends and sides twigs grow by rule: the free room of each segment is dotted evenly
with points; a branch heads for the middle of the points it has to reach, forks there, and each half goes on alike, until
every point has its twig. An artery runs along each of these bronchi. Veins grow toward the points that lie farthest from
both. The last few mm of every twig split into short points that stand wide apart, as in a cast of a lung. At the end whatever
touches is pushed apart. Lengths in mm.
"""
import sys, time
import numpy as np
from numba import njit, prange
from scipy.spatial import cKDTree
from blocks import Box, TMP, ease, mix, unit
from lobes import LOBES, PARTS

AIR, ARTERY, VEIN = 0, 1, 2
NUM = {'air': AIR, 'artery': ARTERY, 'vein': VEIN}
SEGMENTS = [(side, lobe, s) for side in ('right', 'left') for lobe in LOBES[side] for s in PARTS[lobe]]
EVERY = float(sys.argv[1]) if len(sys.argv) > 1 else 11.                      # one twig of each tree for a cube of this size
UNDER = 2.2                                                                  # how far under the surface of its lobe a twig ends
GAP = .22
ONLY = {'FJ2539': 5, 'FJ2450': 2, 'FJ2966': 1, 'FJ3019': 1, 'FJ2950': 1, 'FJ2955': 1, 'FJ2925': 1}     # so many lines of these shapes are tubes; the rest run into the edges of their blunt ends
MOUTH = {'FJ3020': (-16., -94.5, 1240.5), 'FJ3040': (-9.5, -83, 1222.5), 'FJ2925': (34.5, -90.5, 1254), 'FJ2944': (36, -74, 1229)}      # where the four veins meet the heart
rng = np.random.default_rng(11)
t0 = time.time()
say = lambda *a: print(f'{time.time() - t0:5.0f} s ', *a, flush=True)


class Tree:
    """Points joined to their parents."""

    def __init__(self):
        self.p, self.r, self.up, self.kind, self.seg, self.rule = [], [], [], [], [], []
        self.tip, self.mate = {}, {}                                         # where a twig splits into its points, and how long they are; the bronchus beside each artery grown by rule, and the other way round

    def add(self, p, r, up, kind, seg, rule):
        self.p.append(np.asarray(p, float)); self.r.append(float(r)); self.up.append(int(up)); self.kind.append(kind); self.seg.append(seg); self.rule.append(rule)
        return len(self.p) - 1

    def chain(self, p, r, up, *more):
        for q, w in zip(p, r):
            up = self.add(q, w, up, *more)
        return up


def run(p):
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]


def even(p, r, every):
    s = run(p)
    at = np.linspace(0, s[-1], max(int(round(s[-1] / every)), 1) + 1)
    return np.stack([np.interp(at, s, p[:, k]) for k in range(3)], 1), np.interp(at, s, r)


# ------------------------------------------------------------------ joining the pieces
def join():
    z = np.load(f'{TMP}/pieces.npz')
    s = z['start']
    T, of = Tree(), {}                                                       # of: the points of each shape
    lines = {}
    count = {}
    for k in range(len(s) - 1):
        shape = str(z['shape'][k])
        count[shape] = count.get(shape, 0) + 1
        if count[shape] <= ONLY.get(shape, 99):
            lines[k] = (shape, z['p'][s[k]:s[k + 1]].copy(), z['r'][s[k]:s[k + 1]].copy())
    first = {}
    for k, (shape, _, _) in lines.items():
        first.setdefault(shape, k)
    seg_of = {(side, name): i for i, (side, _, name) in enumerate(SEGMENTS)}
    parents = {k: str(z['parent'][k]) for k in lines}
    parents[first['FJ3019']] = 'FJ2966'
    for a, b in (('FJ2933', 'FJ2925'), ('FJ2950', 'FJ2944'), ('FJ2955', 'FJ2944')):
        parents[first[a]] = b
    todo = list(lines)
    while todo:
        k = next(k for k in todo if parents[k] == 'root' or (parents[k].isdigit() and int(parents[k]) not in todo) or parents[k] in of)
        todo.remove(k)
        shape, p, r = lines[k]
        kind, seg = NUM[str(z['tree'][k])], seg_of.get((str(z['side'][k]), str(z['seg'][k])), -1)
        up = -1
        if shape == 'FJ2966':                                                # the trunk: from its valve to where it forks
            keep = (p[:, 1] < -124) & (p[:, 1] > -146)
            p, r = np.r_[[(28., -149, 1259)], p[keep]], np.r_[12.2, r[keep]]
        if parents[k] == 'root' and shape in MOUTH:
            m = np.array(MOUTH[shape])
            way = unit(p[min(6, len(p) - 1)] - m)
            p = p[(p - m) @ way > 9]
            p, r = np.r_[[m, m + 5 * way], p], np.r_[7.3, 7.0, r[-len(p):]]
        elif parents[k] != 'root':
            near = of[parents[k]] if parents[k] in of else of[int(parents[k])]
            q = np.array([T.p[i] for i in near])
            d = np.linalg.norm(q - p[0], axis=1)
            j = near[d.argmin()]
            kids = [i for i in near if T.up[i] == j]
            if kids or d.min() > 1.5 * T.r[j]:                               # it leaves the side of its parent: a little further up than the nearest spot
                back = .8 * d.min()
                while back > 0 and T.up[j] >= 0 and T.up[T.up[j]] >= 0 and T.up[j] in near:
                    back -= np.linalg.norm(T.p[j] - T.p[T.up[j]])
                    j = T.up[j]
                out = np.linalg.norm(p - T.p[j], axis=1) > .75 * T.r[j]
                p, r = p[out.argmax():], r[out.argmax():]
            else:                                                            # it goes on where its parent ends
                way = unit(T.p[j] - T.p[T.up[j]])
                ok = (p - T.p[j]) @ way > 1.
                ok[-2:] = True
                p, r = p[ok.argmax():], r[ok.argmax():]
            up = j
        if len(p) > 2:
            p, r = even(p, r, 2.6)
        a = len(T.p)
        T.chain(p, r, up, kind, seg, False)
        new = list(range(a, len(T.p)))
        of[k] = new
        of.setdefault(shape, []).extend(new)
    return T, of, first


def tuck(p, r, up, far, seg, rooms):
    """The thin branches that run out of the lung: brought in where that takes little, else to be cut off. Gives places and which stay."""
    p, stay = p.copy(), np.ones(len(p), bool)
    for side, room in rooms.items():
        m = np.flatnonzero(((p[:, 0] < 0) == (side == 'right')) & ((far > 35) & (r < 2.8) | (far > 60) & (r < 3.6)) & (seg >= -1))
        lobe = room.lobe(p[m])
        want = lambda q: room.deep(q, lobe) + UNDER + .5 * r[m]
        stay[m[(want(p[m]) > 5.5) & (r[m] < 2.8)]] = False
        for _ in range(12):
            d = want(p[m])
            g = np.stack([room.deep(p[m] + e, lobe) - room.deep(p[m] - e, lobe) for e in np.eye(3) * .8], 1) / 1.6
            p[m] -= g * np.clip(d, 0, 1)[:, None]
    for i in range(len(p)):
        if up[i] >= 0 and not stay[up[i]]:
            stay[i] = False
    return p, stay


def arrays(T):
    return np.array(T.p), np.array(T.r), np.array(T.up), np.array(T.kind), np.array(T.seg), np.array(T.rule)


def smooth(p, up, times, fixed):
    """Even out lines, forks included."""
    n = len(p)
    has = up >= 0
    kids = np.bincount(up[has], minlength=n)
    p = p.copy()
    for _ in range(times):
        s = np.stack([np.bincount(up[has], weights=p[has, k], minlength=n) for k in range(p.shape[1])], 1) / np.maximum(kids, 1)[:, None]
        m = (p[up] + s) / 2
        ok = has & (kids > 0) & ~fixed
        p[ok] = mix(p[ok], m[ok], .5)
    return p


def widths(p, r, up, kind, of, first):
    """Outside half widths: what BodyParts3D has, corrected near the root of the lung to what was measured in people."""
    r = r.copy()
    far = np.zeros(len(p))
    for i in range(len(p)):
        if up[i] >= 0:
            far[i] = far[up[i]] + np.linalg.norm(p[i] - p[up[i]])

    def along(line, marks):
        s = far[line] - far[line[0]]
        r[line] = np.interp(s, [m[0] for m in marks], [m[1] for m in marks])
    a, b = first['FJ2539'], first['FJ2450']
    along(of[a], [(0, 9.05), (14, 9.0), (21, 8.0), (30, 7.8), (44, 7.0), (52, 6.3), (66, 5.4), (94, 4.2)])
    along(of[a + 2], [(0, 6.6), (12, 6.3), (20, 4.8)])
    along(of[b], [(0, 8.55), (46, 7.8), (56, 6.6), (75, 5.6), (102, 4.4)])
    along(of[b + 1], [(0, 6.3), (10, 5.8), (38, 4.8)])
    for shape, most in (('FJ2966', 12.3), ('FJ2924', 8.6), ('FJ3019', 7.8), ('FJ2973', 6.2)):
        r[of[shape]] = np.minimum(r[of[shape]], most)
    line = of['FJ3019']
    s = far[line] - far[line[0]]
    r[line] = np.minimum(r[line], np.interp(s, [0, 50, 75, 122], [7.8, 7.6, 6.7, 5.]))
    v = kind == VEIN
    r[v] = np.maximum(r[v] * 1.06, mix(7.3, r[v], ease(far[v], 3, 24)))
    n = len(r)
    for _ in range(3):                                                       # no steps in width along a line
        has = up >= 0
        kids = np.bincount(up[has], minlength=n)
        m = np.bincount(up[has], weights=r[has], minlength=n) / np.maximum(kids, 1)
        ok = has & (kids == 1)
        r[ok] = np.minimum(r[ok] * 1.1, mix(r[ok], (r[up[ok]].clip(0, 1.25 * r[ok]) + m[ok]) / 2, .5))
    return r, far


# ------------------------------------------------------------------ pushing apart
@njit(fastmath=True)
def _near(p1, q1, p2, q2):
    """Where two straight pieces come closest: shares s and t along them."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = d1 @ d1 + 1e-9, d2 @ d2 + 1e-9, d2 @ r
    c, b = d1 @ r, d1 @ d2
    den = a * e - b * b
    s = min(max((b * f - c * e) / den, 0.), 1.) if den > 1e-9 else .5
    t = (b * s + f) / e
    if t < 0:
        t, s = 0., min(max(-c / a, 0.), 1.)
    elif t > 1:
        t, s = 1., min(max((b - c) / a, 0.), 1.)
    return s, t


@njit(fastmath=True)
def _list(p, r, up, kind, free, a, big, cell, lo, n, head, nxt, reach, room):
    """The pairs of pieces that lie near enough to touch soon. Pieces of one tree count only if both grew by rule and are not close kin."""
    out, m = np.zeros((room, 2), np.int64), 0
    for x in range(len(a)):
        i = a[x]
        j = up[i]
        rx = max(r[i], r[j])
        c0, c1 = np.zeros(3, np.int64), np.zeros(3, np.int64)
        for k in range(3):
            if big[x]:
                c0[k] = max(int((min(p[i, k], p[j, k]) - rx - 5.5 - lo[k]) / cell), 0)
                c1[k] = min(int((max(p[i, k], p[j, k]) + rx + 5.5 - lo[k]) / cell), n[k] - 1)
            else:
                h = int(((p[i, k] + p[j, k]) / 2 - lo[k]) / cell)
                c0[k], c1[k] = max(h - 1, 0), min(h + 1, n[k] - 1)
        for cx in range(c0[0], c1[0] + 1):
            for cy in range(c0[1], c1[1] + 1):
                for cz in range(c0[2], c1[2] + 1):
                    y = head[(cx * n[1] + cy) * n[2] + cz]
                    while y >= 0:
                        if (big[x] and not big[y]) or (y > x and big[x] == big[y]):
                            u = a[y]
                            v = up[u]
                            ok = True
                            if kind[u] == kind[i]:
                                ok = free[u] and free[i] and u != j and v != i and v != j and up[j] != v and up[v] != j and up[j] != u and up[v] != i and not (up[j] >= 0 and up[j] == up[v])
                            if ok:
                                s, t = _near(p[i], p[j], p[u], p[v])
                                d = p[i] + s * (p[j] - p[i]) - p[u] - t * (p[v] - p[u])
                                if (d @ d) ** .5 < r[i] + s * (r[j] - r[i]) + r[u] + t * (r[v] - r[u]) + reach and m < room:
                                    out[m, 0], out[m, 1] = i, u
                                    m += 1
                        y = nxt[y]
    return out[:m]


@njit(fastmath=True)
def _push(pairs, p, r, up, kind, gap, move, push, hits, worst):
    """For every two pieces that come too close: how far each point has to give way."""
    total, bad = 0., 0
    for m in range(len(pairs)):
        i, u = pairs[m]
        j, v = up[i], up[u]
        same = kind[u] == kind[i]
        s, t = _near(p[i], p[j], p[u], p[v])
        d = p[i] + s * (p[j] - p[i]) - p[u] - t * (p[v] - p[u])
        L = (d @ d) ** .5
        need = r[i] + s * (r[j] - r[i]) + r[u] + t * (r[v] - r[u]) + gap
        if L >= need:
            continue
        deep = need - L
        if L < 1e-3:
            d = np.cross(p[j] - p[i], p[v] - p[u]) + 1e-3
            L = (d @ d) ** .5
        d = d / L
        if not same and deep > gap:
            bad += 1
            total += deep - gap
            worst[i] = max(worst[i], deep - gap)
            worst[u] = max(worst[u], deep - gap)
        ma, mb = (move[i] + move[j]) / 2, (move[u] + move[v]) / 2
        if ma + mb > 0:
            wa, wb = deep * ma / (ma + mb), deep * mb / (ma + mb)
            for k in range(3):
                push[i, k] += d[k] * wa * (1 - s); push[j, k] += d[k] * wa * s
                push[u, k] -= d[k] * wb * (1 - t); push[v, k] -= d[k] * wb * t
            hits[i] += 1 - s; hits[j] += s; hits[u] += 1 - t; hits[v] += t
    return total, bad


@njit
def _link(code, head, nxt):
    for i in range(len(code)):
        nxt[i] = head[code[i]]
        head[code[i]] = i


def apart(p, r, up, kind, free, move, times, gap=GAP, hold=.02, limit=None, bend=.12):
    """Push apart what touches. move: how readily each point gives way (0: not at all); free: grown by rule."""
    p, home = p.copy(), p.copy()
    a = np.flatnonzero(up >= 0)
    n = len(p)
    kids = np.bincount(up[a], minlength=n)
    for it in range(times):
        if it % 8 == 0 or it == times - 1:
            mid = (p[a] + p[up[a]]) / 2
            big = (np.maximum(r[a], r[up[a]]) > 1.5) | (np.linalg.norm(p[a] - p[up[a]], axis=1) > 5)
            cell = 7.5
            lo = mid.min(0) - 1
            dims = tuple(((mid.max(0) - lo) / cell).astype(int) + 1)
            k = ((mid - lo) / cell).astype(int)
            code = (k[:, 0] * dims[1] + k[:, 1]) * dims[2] + k[:, 2]
            head, nxt = np.full(np.prod(dims), -1), np.full(len(a), -1)
            _link(code, head, nxt)
            pairs = _list(p, r, up, kind, free, a, big, cell, lo, dims, head, nxt, gap + 1.2, 4000000)
        push, hits, worst = np.zeros_like(p), np.zeros(n), np.zeros(n)
        total, bad = _push(pairs, p, r, up, kind, gap, move, push, hits, worst)
        if it == times - 1:
            break
        ok = move > 0
        fade = 1 - .85 * it / times                                          # at first the lines stay smooth, at the end clearance counts
        p[ok] += (push / np.maximum(hits, 1)[:, None])[ok] * 1.05
        s = np.stack([np.bincount(up[a], weights=p[a, k], minlength=n) for k in range(3)], 1) / np.maximum(kids, 1)[:, None]
        go = ok & (up >= 0) & (kids > 0)
        p[go] = mix(p[go], (p[up[go]] + s[go]) / 2, bend * fade * np.minimum(move[go], 1)[:, None])
        p[ok] = mix(p[ok], home[ok], hold * fade)
        if limit is not None and it % 2:
            p = limit(p)
    return p, worst, total, bad, pairs


# ------------------------------------------------------------------ growing on
class Room:
    """What a lung leaves free: how deep a point lies under the surface of its lobe, and in which segment."""

    def __init__(self, side):
        z = np.load(f'{TMP}/room-{side}.npz')
        self.box = Box(z['lo'], z['lo'], float(z['h']))
        self.box.n = tuple(int(x) for x in z['n'])
        s = z['small']
        self.small = Box(s[:3], s[:3], s[3])
        self.small.n = tuple(int(x) for x in s[4:])
        self.whole = z['whole'].astype(np.float32)
        self.lobes = LOBES[side]
        self.phi = [z[k].astype(np.float32) for k in self.lobes]
        self.D = [z[f'{k}|D'].astype(np.float32) for k in self.lobes]
        self.side = side

    def lobe(self, p):
        return np.argmin([self.box.at(a, p) for a in self.phi], 0)

    def deep(self, p, lobe):
        """Distance to the surface of a lobe (one number for each point); below 0 inside."""
        w = self.box.at(self.whole, p)
        for i in range(len(self.lobes)):
            m = lobe == i
            if m.any():
                w[m] = np.maximum(w[m], self.box.at(self.phi[i], p[m]))
        return w

    def segment(self, p, lobe):
        out = np.full(len(p), -1)
        for i, k in enumerate(self.lobes):
            m = lobe == i
            if m.any():
                j = np.argmin([self.small.at(a, p[m]) for a in self.D[i]], 0)
                base = next(n for n, s in enumerate(SEGMENTS) if s[1] == k)
                out[m] = base + j
        return out


@njit
def _thinned(p, need):
    """Points in the order given, but for those too close to one taken before."""
    lo = np.array([p[:, k].min() for k in range(3)])
    cell = need
    n = np.array([int((p[:, k].max() - lo[k]) / cell) + 3 for k in range(3)])
    grid = np.full((n[0], n[1], n[2], 4), -1, np.int64)
    keep = np.zeros(len(p), np.bool_)
    for i in range(len(p)):
        c = [int((p[i, k] - lo[k]) / cell) + 1 for k in range(3)]
        ok = True
        for x in range(max(c[0] - 1, 0), min(c[0] + 2, n[0])):
            for y in range(max(c[1] - 1, 0), min(c[1] + 2, n[1])):
                for z in range(max(c[2] - 1, 0), min(c[2] + 2, n[2])):
                    for q in range(4):
                        j = grid[x, y, z, q]
                        if j >= 0 and ((p[i] - p[j]) ** 2).sum() < need * need:
                            ok = False
        if ok:
            keep[i] = True
            for q in range(4):
                if grid[c[0], c[1], c[2], q] < 0:
                    grid[c[0], c[1], c[2], q] = i
                    break
    return keep


def dots(room, lobe, every, prefer=None):
    """Points spread evenly through a lobe: first a layer just under its surface, then the inside. prefer: which to take first."""
    b = room.box
    d = np.maximum(room.whole, room.phi[lobe])
    at = np.argwhere(d < -UNDER)
    at = at[rng.permutation(len(at))[:120000]]
    p = b.lo + (at + rng.random(at.shape) - .5) * b.h
    d = np.maximum(b.at(room.whole, p), b.at(room.phi[lobe], p))
    p, d = p[d < -UNDER], d[d < -UNDER]
    first = np.where(d > -UNDER - 1.6, 0, np.where(d > -UNDER - .55 * every, 2, 1))
    order = np.lexsort((rng.random(len(p)) if prefer is None else -prefer(p), first))
    p = p[order]
    return p[_thinned(p, every * .92)]


def turned(d, toward, most):
    """d, brought to within `most` radians of `toward`."""
    c = float(np.clip(d @ toward, -1, 1))
    if np.arccos(c) <= most:
        return d
    side = d - c * toward
    L = np.linalg.norm(side)
    if L < 1e-6:
        side = np.cross(toward, [.3, .5, .8])
        L = np.linalg.norm(side)
    return np.cos(most) * toward + np.sin(most) * side / L


size = lambda n: .38 * n ** .38                                              # half width of a bronchus that feeds n twigs


class Grower:
    def __init__(self, T, kind, thin=1.):
        self.T, self.kind, self.thin = T, kind, thin

    def bend(self, up, a, d, b, r0, r1, seg, n):
        """A curved piece from a point, leaving it in direction d, to b."""
        L = np.linalg.norm(b - a)
        k = 2 if L > 3.2 else 1
        c = a + d * L * .42
        for t in np.linspace(0, 1, k + 1)[1:]:
            q = (1 - t) ** 2 * a + 2 * t * (1 - t) * c + t * t * b
            up = self.T.add(q, mix(r0, r1, t), up, self.kind, seg, True)
        return up

    def last(self, up, d, b, r, seg):
        """The last stretch toward a point: a stem that ends short of it, there to split."""
        a = self.T.p[up]
        L = np.linalg.norm(b - a)
        long = np.clip(.5 * L, 2.4, 5.5)
        end = self.bend(up, a, d, b - long * unit(b - a - .42 * L * d), r, .8 * r, seg, 1)
        self.T.tip[end] = long

    def grow(self, up, d, S, seg, widest):
        """Reach all points S from the point `up`, where the way so far had direction d."""
        P, n = self.T.p[up], len(S)
        r = min(size(n) * self.thin, widest)
        if n == 1:
            self.last(up, d, S[0], min(1.35 * r, widest), seg)
            return
        c = S.mean(0) - P
        axis = unit(c + .35 * np.linalg.norm(c) * d)
        q = S - S.mean(0)
        q = q - (q @ axis)[:, None] * axis
        w = np.linalg.svd(q, full_matrices=False)[2][0] if n > 2 else unit(q[0])
        x = q @ w
        cut = int(np.clip(round(n * rng.uniform(.38, .62)), 1, n - 1))
        order = np.argsort(x)
        for half in (S[order[:cut]], S[order[cut:]]):
            m = len(half)
            e = half.mean(0) - P
            L = np.linalg.norm(e)
            way = turned(e / max(L, 1e-9), d, 1.05)
            rc = min(size(m) * self.thin, .93 * widest)
            if m == 1:
                self.last(up, unit(d + .8 * way), half[0], min(1.35 * rc, widest), seg)
                continue
            step = np.clip(.58 * L, 2.2, 16)
            Q = P + step * way
            end = self.bend(up, P, unit(d + .9 * way), Q, min(1.12 * rc, widest), rc, seg, m)
            self.grow(end, unit(Q - (P + .42 * step * unit(d + .9 * way))), half, seg, rc)

    def fill(self, nodes, S, seg_of):
        """Reach the points S from lines that stand already."""
        T = self.T
        nodes = np.array(nodes)
        p, up, r = np.array([T.p[i] for i in nodes]), np.array([T.up[i] for i in nodes]), np.array([T.r[i] for i in nodes])
        place = {int(i): k for k, i in enumerate(nodes)}
        kids = {}
        for i, u in zip(nodes, up):
            kids.setdefault(int(u), []).append(int(i))
        end = np.array([int(i) not in kids for i in nodes])
        way = np.array([unit(T.p[i] - T.p[u]) if u >= 0 else unit(T.p[kids[int(i)][0]] - T.p[i]) if int(i) in kids else np.array([0, 0, -1.]) for i, u in zip(nodes, up)])
        usable = r < 4.2
        near, idx = cKDTree(p[usable]).query(S, k=min(60, usable.sum()))
        idx = np.flatnonzero(usable)[idx]
        d = S[:, None] - p[idx]
        L = np.linalg.norm(d, axis=2)
        c = np.einsum('ijk,ijk->ij', d, way[idx]) / L.clip(1e-6)
        cost = L * (1 + 1.1 * np.maximum(.25 - c, 0)) * np.where(end[idx], .8, 1)
        mine = idx[np.arange(len(S)), cost.argmin(1)]
        # along a line: the points beside it are gathered into tufts, each with a stem of its own
        line, s = np.zeros(len(nodes), int), np.zeros(len(nodes))
        for k, i in enumerate(nodes):                                        # parents come before their children
            u = place.get(int(up[k]), -1)
            main = u >= 0 and int(max(kids[int(up[k])], key=lambda j: T.r[j])) == int(i)
            line[k], s[k] = (line[u], s[u] + np.linalg.norm(p[k] - p[u])) if main else (k, 0)
        for k in np.unique(mine[end[mine]]):
            Q = S[mine == k]
            self.grow(int(nodes[k]), way[k], Q, seg_of(k), .96 * T.r[nodes[k]])
        side = np.flatnonzero(~end[mine])
        for g in np.unique(line[mine[side]]):
            sel = side[line[mine[side]] == g]
            on = np.flatnonzero(line == g)
            self.tufts(S[sel], s[mine[sel]], on, s, p, r, way, nodes, seg_of)

    def tufts(self, S, at, on, s, p, r, way, nodes, seg_of):
        mid = np.stack([np.interp(at, s[on], p[on, k]) for k in range(3)], 1)
        off = S - mid
        L = np.linalg.norm(off, axis=1)
        if len(S) > 1:
            u = unit(off)
            spread = np.ptp(at) / 19, 1.5 * (1 - np.linalg.norm(u.mean(0))), len(S) / 40
            if max(spread) > 1:
                if spread[1] == max(spread):
                    w = np.linalg.svd(u - u.mean(0), full_matrices=False)[2][0]
                    x = (u - u.mean(0)) @ w
                else:
                    x = at
                order = np.argsort(x, kind='stable')
                cut = len(S) // 2
                self.tufts(S[order[:cut]], at[order[:cut]], on, s, p, r, way, nodes, seg_of)
                self.tufts(S[order[cut:]], at[order[cut:]], on, s, p, r, way, nodes, seg_of)
                return
        k = on[np.abs(s[on] - (np.median(at) - .55 * np.median(L))).argmin()]
        d = unit(way[k] + 1.1 * unit(S.mean(0) - p[k]))
        self.grow(int(nodes[k]), d, S, seg_of(k), .72 * r[k])


def companions(T, first, last, host, seg_nodes):
    """An artery beside each bronchus grown by rule (points first to last): it runs on the side where the bronchus's next fork is
    flat, so that its own forks lie over those of the bronchus and do not cross them."""
    p, r, up = np.array(T.p), np.array(T.r), np.array(T.up)
    new = np.arange(first, last)
    kids = {}
    for i in new:
        kids.setdefault(int(up[i]), []).append(int(i))
    side, where = {}, {}

    def flat(i, d, u):
        """The upright on the plane of the next fork beyond i, on the side of u."""
        j = i
        while len(kids.get(j, [])) == 1:
            j = kids[j][0]
        k = kids.get(j, [])
        if len(k) < 2:
            return u
        w = np.cross(p[k[0]] - p[j], p[k[1]] - p[j])
        w = unit(w - (w @ d) * d)
        return w if w @ u >= 0 else -w

    roots = sorted({int(up[i]) for i in new if up[i] < first})
    for b in roots:
        for i in kids[b]:
            seg = T.seg[i]
            nodes = seg_nodes(seg)
            q = p[nodes]
            d = unit(p[i] - p[b])
            gap = np.linalg.norm(q - p[b], axis=1)
            a = int(nodes[gap.argmin()])
            u = p[a] - p[b]
            u = u - (u @ d) * d
            u = unit(u) if np.linalg.norm(u) > .3 else unit(np.cross(d, [.2, .4, .9]))
            todo = [(i, a, u, d)]
            while todo:
                i, below, u, d0 = todo.pop()
                d = unit(p[i] - p[up[i]])
                u = unit(u - (u @ d) * d)
                u = unit(mix(u, flat(i, d, u), .55))
                u = unit(u - (u @ d) * d)
                ra = r[i] * mix(.93, .84, ease(r[i], .5, 1.6))
                j = T.add(p[i] + u * (r[i] + ra + GAP), ra, below, ARTERY, T.seg[i], True)
                T.mate[i], T.mate[j] = j, i
                if i in T.tip:
                    T.tip[j] = T.tip[i]
                for k in kids.get(i, []):
                    todo.append((k, j, u, d))


def points(T):
    """The points in which each twig ends: two at its end, and one from its side where it has come some way. A bronchus and its artery turn theirs away
    from each other."""
    kids = np.bincount([u for u in T.up if u >= 0], minlength=len(T.p))
    for i, long in list(T.tip.items()):
        j, side = T.up[i], []
        e = unit(T.p[i] - T.p[j])
        while T.rule[j] and kids[j] == 1 and len(side) < 2:
            side.append(j)
            j = T.up[j]
        off = T.p[i] - T.p[T.mate[i]] if i in T.mate else rng.normal(size=3)
        off = unit(off - (off @ e) * e)
        turn = rng.uniform(1.3, 1.9) * rng.choice([-1, 1])
        for at, a, lean, share in [(i, turn, rng.uniform(.45, .8), rng.uniform(.85, 1.15)), (i, -turn, rng.uniform(.45, .8), rng.uniform(.75, 1.05)), *((k, rng.uniform(-.7, .7) + .9 * (-1) ** m, rng.uniform(.7, 1.), rng.uniform(.65, .95)) for m, k in enumerate(side))]:
            out = np.cos(a) * off + np.sin(a) * np.cross(e, off)
            T.add(T.p[at] + long * share * (np.cos(lean) * e + np.sin(lean) * out), .85 * T.r[i], at, T.kind[i], T.seg[i], True)


def main():
    T, of, first = join()
    p, r, up, kind, seg, rule = arrays(T)
    r, far = widths(p, r, up, kind, of, first)
    p = smooth(p, up, 6, far < 6)
    move = np.where(kind == AIR, np.where(r > 3.6, 0, .25), np.where(r > 6, .6, 1.))
    move[(up < 0) | (far < 4)] = 0
    before = apart(p, r, up, kind, rule, move, 1)
    p, worst, total, bad, _ = apart(p, r, up, kind, rule, move, 200, gap=.5, hold=.004, bend=.3)
    say('joined', len(p), 'points; touching before', before[3], round(before[2]), 'now', bad, 'deepest', worst.max().round(2), 'near', p[worst.argmax()].round())
    rooms = {side: Room(side) for side in ('right', 'left')}
    p, stay = tuck(p, r, up, far, seg, rooms)
    say('cut off outside the lungs', int((~stay).sum()), 'points')
    new = np.cumsum(stay) - 1
    of = {k: [int(new[i]) for i in v if stay[i]] for k, v in of.items()}
    p, r, up, kind, seg, rule = p[stay], r[stay], np.where(up[stay] >= 0, new[up[stay]], -1), kind[stay], seg[stay], rule[stay]
    T.p, T.r, T.up, T.kind, T.seg, T.rule = (list(x) for x in (p, r, up, kind, seg, rule))
    own = len(p)
    joint = [i for i, (side, lobe, s) in enumerate(SEGMENTS) if side == 'left' and s in ('medial-basal', 'anterior-basal')]
    kin = lambda g: joint if g in joint else [g]                             # these two hang on one shared branch
    air = Grower(T, AIR)
    for side, room in rooms.items():
        for l, lobe in enumerate(room.lobes):
            S = dots(room, l, EVERY)
            who = room.segment(S, np.full(len(S), l))
            for g in np.unique(who):
                nodes = [i for i in range(own) if kind[i] == AIR and seg[i] in kin(g)]
                air.fill(nodes, S[who == g], lambda k, g=g: g)
    n1 = len(T.p)
    say('bronchi', n1 - own, 'points by rule')

    def seg_nodes(g, memo={}):
        if g not in memo:
            n = [i for i in range(own) if kind[i] == ARTERY and seg[i] in kin(g) and r[i] < 5]
            if SEGMENTS[g][2] == 'medial-basal' and SEGMENTS[g][0] == 'right' or not n:      # no artery of its own among the shapes
                n = [i for i in range(own) if kind[i] == ARTERY and seg[i] >= 0 and SEGMENTS[seg[i]][1] == SEGMENTS[g][1] and r[i] < 5]
            memo[g] = np.array(n)
        return memo[g]
    companions(T, own, n1, None, seg_nodes)
    n2 = len(T.p)
    say('arteries', n2 - n1, 'points by rule')
    both = cKDTree(np.array(T.p)[:n2][np.r_[kind != VEIN, np.ones(n2 - own, bool)]])
    vein = Grower(T, VEIN, .95)
    for side, room in rooms.items():
        lobe_at = room.lobe(p[:own])
        for l, lobe in enumerate(room.lobes):
            S = dots(room, l, EVERY, prefer=lambda q: both.query(q)[0])
            inside = room.deep(p[:own], np.full(own, l)) < 2
            nodes = [i for i in range(own) if kind[i] == VEIN and inside[i] and (p[i, 0] < 0) == (side == 'right') and r[i] < 4.5]
            # a line that comes in from outside begins with its first point inside
            vein.fill(nodes, S, lambda k: -1)
    say('veins', len(T.p) - n2, 'points by rule')
    p, r, up, kind, seg, rule = arrays(T)
    twigs = np.bincount(up[up >= 0], minlength=len(p)) == 0
    twigs = twigs.astype(float)
    for i in range(len(p) - 1, 0, -1):
        if up[i] >= 0:
            twigs[up[i]] += twigs[i]
    m = ~rule & (r < 4)                                                      # the body's own branches end as thin as what goes on from them
    r[m] = np.minimum(r[m], 1.3 * size(twigs[m]))
    T.r = list(r)
    points(T)
    p, r, up, kind, seg, rule = arrays(T)
    lobe = np.full(len(p), -1)
    for side, room in rooms.items():
        m = (p[:, 0] < 0) == (side == 'right')
        l = room.lobe(p[m])
        lobe[m] = np.where(room.deep(p[m], l) < 3, l, -1)
    for i in range(own, len(p)):                                             # a twig stays in the lobe of its stem
        if lobe[up[i]] >= 0 and rule[up[i]]:
            lobe[i] = lobe[up[i]]

    w = np.where(p[:, 0] < 0, *(room.box.at(room.whole, p) for room in rooms.values()))
    run = np.zeros(len(p))                                                   # how far a branch has run since it came into the lung
    for i in range(len(p)):
        if up[i] >= 0 and (run[up[i]] > 0 or w[up[i]] < -.5 * r[up[i]]):
            run[i] = run[up[i]] + np.linalg.norm(p[i] - p[up[i]])
    slim = rule | ((np.r_[far[stay], np.full(len(p) - own, 99.)] > np.where(kind == AIR, 60, np.where(r < 2.5, 14, 30))) | (kind != AIR) & (run > 2)) & (r < 3.6)      # these keep under the surface of their lobe; near the root the tubes come out of it

    def limit(q, eps=.8):
        q = q.copy()
        for t in (0., .5):                                                   # the points, and the middle of each stretch between two
            for side, room in rooms.items():
                m = np.flatnonzero(((home[:, 0] < 0) == (side == 'right')) & slim & (lobe >= 0) & (up >= 0))
                x = mix(q[m], q[up[m]], t)
                d = room.deep(x, lobe[m]) + np.where(rule[m], UNDER, np.where(r[m] > 2.4, 3., 1.5)) * (1 - .5 * t) + r[m] * .7
                m, x, d = m[d > 0], x[d > 0], d[d > 0]
                if len(m):
                    g = np.stack([room.deep(x + e, lobe[m]) - room.deep(x - e, lobe[m]) for e in np.eye(3) * eps], 1) / (2 * eps)
                    step = -g * np.minimum(d, 1.5)[:, None]
                    q[m] += step
                    if t:
                        ok = slim[up[m]]
                        np.add.at(q, up[m][ok], .5 * step[ok])
        return q
    home = p.copy()
    move = np.where(rule, 1., np.where(kind == AIR, .02, .3))
    move[(~rule) & (r > 4)] = 0
    first_ = apart(p, r, up, kind, rule, move, 1)
    say('touching', first_[3], round(first_[2]))
    p, worst, total, bad, pairs = apart(p, r, up, kind, rule, move, 130, limit=limit)
    say('then', bad, 'places')
    p, worst, total, bad, pairs = apart(p, r, up, kind, rule, move, 130, limit=limit, hold=.002, bend=.05)
    for _ in range(3):                                                       # the few twigs that still run through something are left off
        _, worst, total, bad, pairs = apart(p, r, up, kind, rule, move, 1)
        load = np.ones(len(p))
        for i in range(len(p) - 1, -1, -1):
            if up[i] >= 0:
                load[up[i]] += load[i]
        gone = rule & (worst > .25) & (load < 60)
        for i in range(len(p)):
            gone[i] |= up[i] >= 0 and gone[up[i]]
        if not gone.any():
            break
        say('left off', int(gone.sum()), 'points of', bad, 'places')
        new = np.cumsum(~gone) - 1
        of = {k: [int(new[i]) for i in v if not gone[i]] for k, v in of.items()}
        p, r, up, kind, seg, rule, lobe, move = (x[~gone] for x in (p, r, np.where(up >= 0, new[up], -1), kind, seg, rule, lobe, move))
    say('left', bad, 'places,', round(total, 1), 'mm in all, deepest', worst.max().round(2), 'at', p[worst.argmax()].round())
    tips = np.setdiff1d(np.arange(len(p)), up)
    print('   tips', {k: int((kind[tips] == v).sum()) for k, v in NUM.items()}, 'points', len(p))
    np.savez_compressed(f'{TMP}/trees.npz', p=p.astype(np.float32), r=r.astype(np.float32), up=up, kind=kind, seg=seg, rule=rule, lobe=lobe, worst=worst)
    import json
    json.dump({'of': {str(k): [int(x) for x in v] for k, v in of.items()}, 'first': {k: int(v) for k, v in first.items()}}, open(f'{TMP}/trees.json', 'w'))


if __name__ == '__main__':
    main()
