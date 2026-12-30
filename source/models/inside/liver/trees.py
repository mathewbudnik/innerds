"""Step 2 of the liver: its four trees. Trunks and first forks as in plan.py; everything beyond them grown by rule.

    python3 models/inside/liver/trees.py [one twig for a cube of so many mm, 15]        writes tmp/trees.npz

Each piece of the liver is dotted evenly with points. A portal branch heads for the middle of the points it has to reach, forks there, and each half goes
on alike, until every point has its twig; artery and duct go with it, one on either side of the plane in which it forks next, so that they never cross
it. The hepatic veins leave the large ones in the borders and grow toward the points that lie farthest from the portal branches. At the end whatever
touches is pushed apart. (Grown like the lungs' trees, models/inside/lungs/trees.py.) Lengths in mm.
"""
import sys, time
import numpy as np
from numba import njit
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from blocks import TMP, blur, mix
from plan import JOINS, LINES, curve, unit
from room import FINE, WIDE, border, load

PORTAL, ARTERY, DUCT, VEIN, CAVA = 0, 1, 2, 3, 4
NUM = {'portal': PORTAL, 'artery': ARTERY, 'duct': DUCT, 'vein': VEIN, 'cava': CAVA}
UNDER = 3.2                                                                  # how far under the skin a twig ends, where the liver is thick enough
GAP = .3
size = lambda n: .35 * n ** .5                                               # half width of a portal branch that feeds n twigs: 12 mm at the trunk, 0.7 at the end
BESIDE = {ARTERY: (.36, .12), DUCT: (.33, .12)}                              # half width of artery and duct beside it: share of the vein's, and a little
rng = np.random.default_rng(4)
t0 = time.time()
say = lambda *a: print(f'{time.time() - t0:5.0f} s ', *a, flush=True)


class Tree:
    """Points joined to their parents."""

    def __init__(self):
        self.p, self.r, self.up, self.kind, self.seg, self.rule = [], [], [], [], [], []
        self.tip, self.mate, self.of = {}, {}, {}                            # where a twig splits into its last points, and how long they are; the portal branch beside each artery and duct; the points of each line of plan.py

    def add(self, p, r, up, kind, seg, rule):
        self.p.append(np.asarray(p, float)); self.r.append(float(r)); self.up.append(int(up)); self.kind.append(kind); self.seg.append(seg); self.rule.append(rule)
        return len(self.p) - 1

    def arrays(self):
        return [np.array(x) for x in (self.p, self.r, self.up, self.kind, self.seg, self.rule)]


def trunks(T, vein):
    for name, (tree, up, pts) in LINES.items():
        p = np.array(pts, float)
        if name == 'vein left':
            p = np.concatenate([p, vein[1::3], vein[-1:]])
        at = -1
        if up is not None:
            of = T.of[up]
            j = np.array(LINES[up][2][JOINS[name]][:3], float)
            at = of[int(np.linalg.norm([T.p[i] - j for i in of], axis=1).argmin())]
            p = curve(np.concatenate([np.r_[T.p[at], min(T.r[at], 1.25 * p[0, 3])][None], p]), 2.)[1:]
        else:
            p = curve(p, 2.)
        T.of[name] = []
        for q in p:
            at = T.add(q[:3], q[3], at, NUM[tree], 0, False)
            T.of[name].append(at)


# ------------------------------------------------------------------ where the twigs go
class Room:
    def __init__(self):
        self.box, self.W, self.C, z = load()
        self.lab, self.P, self.S = z['lab'], z['P'], z['S']
        self.vein = z['vein']
        h = self.box.h
        thick = blur(nd.maximum_filter(-self.W, int(11 / h) | 1), 3, h).clip(0)      # how thick the liver is hereabouts
        self.need = np.minimum(UNDER, .62 * thick).astype(np.float32)
        self.D = self.W + self.need                                          # below 0 where twigs may be
        L = self.lab
        edge = np.zeros(L.shape, bool)
        for a in range(3):
            s, t = [slice(None)] * 3, [slice(None)] * 3
            s[a], t[a] = slice(1, None), slice(None, -1)
            d = (L[tuple(s)] != L[tuple(t)]) & (L[tuple(s)] > 0) & (L[tuple(t)] > 0)
            edge[tuple(s)] |= d
            edge[tuple(t)] |= d
        self.E = nd.distance_transform_edt(~edge, sampling=h).astype(np.float32)      # how far the nearest border between two pieces is

    def deep(self, p):
        return self.box.at(self.D, p)

    def piece(self, p):
        i = np.round(self.box.spot(p)).astype(int).clip(0, np.array(self.box.n) - 1)
        return self.lab[tuple(i.T)]


@njit
def _thinned(p, need):
    """Points in the order given, but for those too close to one taken before."""
    keep, taken, m = np.zeros(len(p), np.bool_), np.zeros((len(p), 3)), 0
    for i in range(len(p)):
        ok = True
        for j in range(m):
            if (p[i, 0] - taken[j, 0]) ** 2 + (p[i, 1] - taken[j, 1]) ** 2 + (p[i, 2] - taken[j, 2]) ** 2 < need * need:
                ok = False
                break
        if ok:
            keep[i] = True
            taken[m] = p[i]
            m += 1
    return keep


def dots(room, k, every, off=None, prefer=None):
    """Points spread evenly through a piece: first a layer just under the skin, then the inside. off: how far from its borders; prefer: which to take first."""
    b = room.box
    m = (room.lab == k) & (room.D < 0)
    if off:
        m &= room.E > off
    at = np.argwhere(m)
    at = at[rng.permutation(len(at))[:30000]]
    p = b.lo + (at + rng.random(at.shape) - .5) * b.h
    d = b.at(room.D, p)
    p, d = p[d < 0], d[d < 0]
    first = np.where(d > -1.8, 0, np.where(d > -.6 * every, 2, 1))
    order = np.lexsort((rng.random(len(p)) if prefer is None else -prefer(p), first))
    p = p[order]
    return p[_thinned(p, every * .92)]


# ------------------------------------------------------------------ growing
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


class Grower:
    def __init__(self, T, kind, thin=1.):
        self.T, self.kind, self.thin = T, kind, thin

    def bend(self, up, a, d, b, r0, r1, seg):
        """A curved piece from a point, leaving it in direction d, to b."""
        L = np.linalg.norm(b - a)
        k = int(np.clip(round(L / 3.2), 1, 6))
        c = a + d * L * .42
        for t in np.linspace(0, 1, k + 1)[1:]:
            up = self.T.add((1 - t) ** 2 * a + 2 * t * (1 - t) * c + t * t * b, mix(r0, r1, t), up, self.kind, seg, True)
        return up

    def last(self, up, d, b, r, seg):
        """The last stretch toward a point: a stem that ends short of it, there to split."""
        a = self.T.p[up]
        L = np.linalg.norm(b - a)
        long = np.clip(.42 * L, 2.4, 6.5)
        end = self.bend(up, a, d, b - long * unit(b - a - .42 * L * d), r, .85 * r, seg)
        self.T.tip[end] = long

    def grow(self, up, d, S, seg, widest):
        """Reach all points S from the point `up`, where the way so far had direction d."""
        P, n = self.T.p[up], len(S)
        r = min(size(n) * self.thin, widest)
        if n == 1:
            self.last(up, d, S[0], min(1.25 * r, widest), seg)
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
                self.last(up, unit(d + .8 * way), half[0], min(1.25 * rc, widest), seg)
                continue
            Q = P + np.clip(.55 * L, 2.6, 20) * way
            out = unit(d + .9 * way)
            end = self.bend(up, P, out, Q, min(1.12 * rc, widest), rc, seg)
            self.grow(end, unit(Q - (P + .42 * np.linalg.norm(Q - P) * out)), half, seg, rc)

    def to(self, up, d, S, seg, share=.55, r=None, by=()):
        """One stem from a point toward the middle of S, so far of the way, perhaps by way of given points; gives its end and direction there."""
        n = len(S)
        r = min(size(n) * self.thin, .96 * self.T.r[up]) if r is None else r
        for q in by:
            q = np.asarray(q, float)
            a = self.T.p[up]
            up = self.bend(up, a, d, q, r, r, seg)
            d = unit(q - (a + .42 * np.linalg.norm(q - a) * d))
        a = self.T.p[up]
        e = S.mean(0) - a
        b = a + share * e
        up = self.bend(up, a, d, b, r, r, seg)
        return up, unit(b - (a + .42 * np.linalg.norm(b - a) * d))

    # -------- veins: from lines that stand already
    def fill(self, nodes, S, seg):
        T = self.T
        nodes = np.array(nodes)
        p, up, r = np.array([T.p[i] for i in nodes]), np.array([T.up[i] for i in nodes]), np.array([T.r[i] for i in nodes])
        place = {int(i): k for k, i in enumerate(nodes)}
        kids = {}
        for i, u in zip(nodes, up):
            kids.setdefault(int(u), []).append(int(i))
        end = np.array([int(i) not in kids for i in nodes])
        way = np.array([unit(T.p[i] - T.p[u]) if u >= 0 else unit(T.p[kids[int(i)][0]] - T.p[i]) for i, u in zip(nodes, up)])
        d = S[:, None] - p[None]
        L = np.linalg.norm(d, axis=2)
        c = np.einsum('ijk,jk->ij', d, way) / L.clip(1e-6)
        cost = (L - .8 * r) * (1 + 1.2 * np.maximum(.35 - c, 0)) * np.where(end, .8, 1)
        mine = cost.argmin(1)
        line, s = np.zeros(len(nodes), int), np.zeros(len(nodes))
        for k, i in enumerate(nodes):                                        # parents come before their children
            u = place.get(int(up[k]), -1)
            main = u >= 0 and int(max(kids[int(up[k])], key=lambda j: T.r[j])) == int(i)
            line[k], s[k] = (line[u], s[u] + np.linalg.norm(p[k] - p[u])) if main else (k, 0)
        for k in np.unique(mine[end[mine]]):
            self.grow(int(nodes[k]), way[k], S[mine == k], seg(S[mine == k]), .96 * T.r[nodes[k]])
        side = np.flatnonzero(~end[mine])
        for g in np.unique(line[mine[side]]):
            sel = side[line[mine[side]] == g]
            self.tufts(S[sel], s[mine[sel]], np.flatnonzero(line == g), s, p, r, way, nodes, seg)

    def tufts(self, S, at, on, s, p, r, way, nodes, seg):
        """Points beside a line are gathered into tufts, each with a stem of its own."""
        mid = np.stack([np.interp(at, s[on], p[on, k]) for k in range(3)], 1)
        off = S - mid
        L = np.linalg.norm(off, axis=1)
        if len(S) > 1:
            u = unit(off)
            spread = np.ptp(at) / 24, 1.5 * (1 - np.linalg.norm(u.mean(0))), len(S) / 26
            if max(spread) > 1:
                if spread[1] == max(spread):
                    w = np.linalg.svd(u - u.mean(0), full_matrices=False)[2][0]
                    x = (u - u.mean(0)) @ w
                else:
                    x = at
                order = np.argsort(x, kind='stable')
                cut = len(S) // 2
                self.tufts(S[order[:cut]], at[order[:cut]], on, s, p, r, way, nodes, seg)
                self.tufts(S[order[cut:]], at[order[cut:]], on, s, p, r, way, nodes, seg)
                return
        k = on[np.abs(s[on] - (np.median(at) - .5 * np.median(L))).argmin()]
        d = unit(way[k] + 1.2 * unit(S.mean(0) - p[k]))
        up, d = self.to(int(nodes[k]), d, S, seg(S), .4, min(size(len(S)), .75 * r[k])) if len(S) > 2 and np.median(L) > 9 else (int(nodes[k]), d)
        self.grow(up, d, S, seg(S), .92 * self.T.r[up] if up != int(nodes[k]) else .72 * r[k])


def companions(T, first, last, kind, hosts):
    """An artery or a duct beside each portal branch grown by rule (points first to last): on one side of the plane in which the branch forks next, so that
    its own forks lie over the vein's and do not cross them. hosts: the points of its own trunk that it may leave."""
    p, r, up = np.array(T.p), np.array(T.r), np.array(T.up)
    kids = {}
    for i in range(first, last):
        kids.setdefault(int(up[i]), []).append(int(i))
    share, more = BESIDE[kind]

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

    for b in sorted({int(up[i]) for i in range(first, last) if up[i] < first}):
        for i in kids[b]:
            d = unit(p[i] - p[b])
            q = p[hosts]
            a = int(hosts[(np.linalg.norm(q - p[b], axis=1) - .5 * np.einsum('ij,j->i', q - p[b], d)).argmin()])
            u = p[a] - p[b]
            u = u - (u @ d) * d
            u = unit(u) if np.linalg.norm(u) > .3 else unit(np.cross(d, [.2, .4, .9]))
            todo = [(i, a, u, 0.)]
            while todo:
                i, below, u, far = todo.pop()
                d = unit(p[i] - p[up[i]])
                far += np.linalg.norm(p[i] - p[up[i]])
                u = unit(u - (u @ d) * d)
                w = flat(i, d, u)
                u = unit(mix(u, w, .5 * min(far / 12, 1)))
                u = unit(u - (u @ d) * d)
                rc = share * r[i] + more
                j = T.add(p[i] + u * (r[i] + rc + GAP), rc, below, kind, T.seg[i], True)
                T.mate[j] = i
                if i in T.tip:
                    T.tip[j] = .75 * T.tip[i]
                for k in kids.get(i, []):
                    todo.append((k, j, u, far))


def points(T):
    """The points in which each twig ends: two at its end, one from its side where it has come some way."""
    kids = np.bincount([u for u in T.up if u >= 0], minlength=len(T.p))
    for i, long in list(T.tip.items()):
        j = T.up[i]
        e = unit(T.p[i] - T.p[j])
        beside = []
        if T.kind[i] in (PORTAL, VEIN):
            while T.rule[j] and kids[j] == 1 and len(beside) < 1:
                beside.append(j)
                j = T.up[j]
        off = T.p[i] - T.p[T.mate[i]] if i in T.mate else rng.normal(size=3)
        off = unit(off - (off @ e) * e)
        turn = rng.uniform(1.3, 1.9) * rng.choice([-1, 1])
        for at, a, lean, share in [(i, turn, rng.uniform(.35, .7), rng.uniform(.85, 1.15)), (i, -turn, rng.uniform(.4, .75), rng.uniform(.7, 1.05)), *((k, rng.uniform(-.7, .7), rng.uniform(.8, 1.1), rng.uniform(.7, 1.)) for k in beside)]:
            out = np.cos(a) * off + np.sin(a) * np.cross(e, off)
            way = np.cos(lean) * e + np.sin(lean) * out
            k = T.add(T.p[at] + .5 * long * share * unit(way + .25 * e), .8 * T.r[i], at, T.kind[i], T.seg[i], True)
            T.add(T.p[at] + long * share * way, .55 * T.r[i], k, T.kind[i], T.seg[i], True)


# ------------------------------------------------------------------ pushing apart (as for the lungs)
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
def _list(p, r, up, kind, free, reach, room):
    """The pairs of pieces that lie near enough to touch soon. Pieces of one tree count only if both grew by rule and are not close kin."""
    a = np.flatnonzero(up >= 0)
    mid = (p[a] + p[up[a]]) / 2
    half = np.empty(len(a))
    for x in range(len(a)):
        d = p[a[x]] - p[up[a[x]]]
        half[x] = (d @ d) ** .5 / 2 + max(r[a[x]], r[up[a[x]]])
    order = np.argsort(mid[:, 0])
    out, m = np.zeros((room, 2), np.int64), 0
    top = half.max()
    for x_ in range(len(a)):
        x = order[x_]
        i, j = a[x], up[a[x]]
        for y_ in range(x_ + 1, len(a)):
            y = order[y_]
            gap = mid[y, 0] - mid[x, 0]
            if gap > half[x] + top + reach:
                break
            lim = half[x] + half[y] + reach
            if gap > lim or abs(mid[y, 1] - mid[x, 1]) > lim or abs(mid[y, 2] - mid[x, 2]) > lim:
                continue
            u, v = a[y], up[a[y]]
            if kind[u] + kind[i] == VEIN + CAVA and kind[u] != kind[i]:      # the veins open into the cava
                continue
            if kind[u] == kind[i] and (not (free[u] and free[i]) or u == j or v == i or v == j or up[j] == v or up[v] == j or up[j] == u or up[v] == i or (up[j] >= 0 and up[j] == up[v])):
                continue
            s, t = _near(p[i], p[j], p[u], p[v])
            d = p[i] + s * (p[j] - p[i]) - p[u] - t * (p[v] - p[u])
            if (d @ d) ** .5 < r[i] + s * (r[j] - r[i]) + r[u] + t * (r[v] - r[u]) + reach and m < room:
                out[m, 0], out[m, 1] = i, u
                m += 1
    return out[:m]


@njit(fastmath=True)
def _push(pairs, p, r, up, kind, gap, move, push, hits, worst):
    """For every two pieces that come too close: how far each point has to give way."""
    bad = 0
    for m in range(len(pairs)):
        i, u = pairs[m]
        j, v = up[i], up[u]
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
        if deep > gap:
            bad += 1
            worst[i] = max(worst[i], deep - gap)
            worst[u] = max(worst[u], deep - gap)
        ma, mb = (move[i] + move[j]) / 2, (move[u] + move[v]) / 2
        if ma + mb > 0:
            wa, wb = deep * ma / (ma + mb), deep * mb / (ma + mb)
            for k in range(3):
                push[i, k] += d[k] * wa * (1 - s); push[j, k] += d[k] * wa * s
                push[u, k] -= d[k] * wb * (1 - t); push[v, k] -= d[k] * wb * t
            hits[i] += 1 - s; hits[j] += s; hits[u] += 1 - t; hits[v] += t
    return bad


def apart(p, r, up, kind, free, move, times, gap=GAP, hold=.02, limit=None, bend=.12):
    """Push apart what touches. move: how readily each point gives way (0: not at all); free: grown by rule."""
    p, home = p.copy(), p.copy()
    a = np.flatnonzero(up >= 0)
    n = len(p)
    kids = np.bincount(up[a], minlength=n)
    for it in range(times):
        if it % 8 == 0 or it == times - 1:
            pairs = _list(p, r, up, kind, free, gap + 1.2, 2000000)
        push, hits, worst = np.zeros_like(p), np.zeros(n), np.zeros(n)
        bad = _push(pairs, p, r, up, kind, gap, move, push, hits, worst)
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
    return p, worst, bad


def main(every):
    room = Room()
    T = Tree()
    trunks(T, room.vein)
    p, r, up, kind, seg, rule = T.arrays()
    move = np.where(np.isin(kind, [ARTERY, DUCT]), 1., 0)                    # the trunks at the gate: artery and duct give way to the vein
    move[(up < 0) | (p[:, 2] < 1076)] = 0
    q, worst, bad = apart(p, r, up, kind, rule, move, 120, gap=.5, hold=.01, bend=.3)
    T.p = list(q)
    say('trunks', len(T.p), 'points; touching', bad, worst.max().round(2), 'moved by up to', np.linalg.norm(q - p, axis=1).max().round(2))
    own = len(T.p)
    S = {k: dots(room, k, every, off=2.5) for k in range(1, 10)}
    say('points for the portal twigs', {k: len(v) for k, v in S.items()}, sum(len(v) for v in S.values()))
    g = Grower(T, PORTAL)
    tip = lambda name: (T.of[name][-1], unit(T.p[T.of[name][-1]] - T.p[T.of[name][-3]]))
    near = lambda name, q: T.of[name][int(np.linalg.norm([T.p[i] - np.array(q) for i in T.of[name]], axis=1).argmin())]
    up, d = tip('portal right')                                              # one stem to 5 and 8, one to 6 and 7
    for a, b, share in ((6, 9, .3), (7, 8, .42)):
        both = np.concatenate([S[a], S[b]])
        e, w = g.to(up, unit(d + .5 * unit(both.mean(0) - T.p[up])), both, 0, share)
        for k in (a, b):
            f, v = g.to(e, unit(w + .7 * unit(S[k].mean(0) - T.p[e])), S[k], k, .5)
            g.grow(f, v, S[k], k, .95 * T.r[f])
    e = near('portal left', (-1, -155.3, 1128.5))                            # the left one gives 2 first, then 3, 4a, 4b
    for k, at, start, share in ((2, near('portal left', (-1, -155.3, 1128.5)), (.8, .5, .3), .5), (3, tip('portal left')[0], (1, -.35, -.1), .5), (4, tip('portal left')[0], (-.45, -.5, .6), .5), (5, tip('portal left')[0], (-.75, -.5, -.15), .5)):
        f, v = g.to(at, unit(np.array(start, float)), S[k], k, share, r=min(size(len(S[k])), 2.9))
        g.grow(f, v, S[k], k, .95 * T.r[f])
    at = near('portal left', (-16.5, -147, 1115))
    f, v = g.to(at, unit(np.array([.35, 1, .1])), S[1], 1, .45, r=1.2)
    g.grow(f, v, S[1], 1, 1.1)
    n1 = len(T.p)
    host = {k: np.array([i for name in (f'{k} trunk', f'{k} right', f'{k} left') for i in T.of[name] if T.p[i][2] > 1098]) for k in ('artery', 'duct')}
    companions(T, own, n1, ARTERY, host['artery'])
    n2 = len(T.p)
    companions(T, own, n1, DUCT, host['duct'])
    n3 = len(T.p)
    say('portal', n1 - own, 'artery', n2 - n1, 'duct', n3 - n2, 'points by rule')
    both = cKDTree(np.array(T.p)[own:n1])
    v = Grower(T, VEIN)
    lines = {'right': ['vein right', 'vein right upper'], 'middle': ['vein middle', 'vein middle left'], 'left': ['vein left']}
    nodes = {k: [i for name in names for i in T.of[name]] for k, names in lines.items()}
    nodes = {k: [i for i in v_ if np.linalg.norm(T.p[i] - np.array([-15, -115, 1159])) > 22] for k, v_ in nodes.items()}
    prefer = lambda q: np.minimum(both.query(q)[0], 9) - .25 * room.box.at(room.E, q).clip(0, 12)
    V = {k: dots(room, k, every, prefer=prefer) for k in range(1, 10)}
    who = {2: ('left',), 3: ('left',), 4: ('middle', 'left'), 5: ('middle',), 6: ('middle', 'right'), 7: ('right',), 8: ('right',), 9: ('middle', 'right')}
    todo = {k: [] for k in lines}
    for k, names in who.items():                                             # each point goes to the nearest of the large veins that drain its piece
        dist = np.stack([cKDTree(np.array([T.p[i] for i in nodes[n]])).query(V[k])[0] for n in names])
        for j, n in enumerate(names):
            todo[n].append(V[k][dist.argmin(0) == j])
    for n, q in todo.items():
        v.fill(nodes[n], np.concatenate(q), lambda s: int(np.bincount(room.piece(s)).argmax()))
    cava = np.array([T.p[i] for i in T.of['cava']])                          # the caudate's veins go straight into the cava
    Q = V[1]
    order = np.argsort(Q[:, 2])
    for part in np.array_split(Q[order], 3):
        c = part.mean(0)
        i = np.linalg.norm(cava - c - [0, 0, 6], axis=1).argmin()
        w = unit(c - cava[i])
        at = T.add(cava[i] + w * 7, 1.5, -1, VEIN, 1, True)
        at = T.add(cava[i] + w * 13, 1.4, at, VEIN, 1, True)
        v.grow(at, w, part, 1, 1.3)
    say('veins', len(T.p) - n3, 'points by rule')
    points(T)
    p, r, up, kind, seg, rule = T.arrays()
    kids = np.bincount(up[up >= 0], minlength=len(p))
    say('in all', len(p), 'points, ends', {k: int(((kids == 0) & (kind == n)).sum()) for k, n in NUM.items()})

    inside = room.deep(p) < 1
    slim = rule & (r < 3)
    home_piece = np.where(rule & np.isin(kind, [PORTAL, ARTERY, DUCT]), seg, 0)
    own_piece = home_piece == room.piece(p)
    for i in range(len(p)):                                                  # once a branch is in its piece it stays there
        if up[i] >= 0 and own_piece[up[i]] and home_piece[i] == home_piece[up[i]] and home_piece[i] > 0:
            own_piece[i] = True

    def limit(q, eps=.8):
        q = q.copy()
        m = np.flatnonzero(slim)
        d = room.deep(q[m]) + .6 * r[m]
        k = d > 0
        m, d = m[k], d[k]
        g = np.stack([room.deep(q[m] + e) - room.deep(q[m] - e) for e in np.eye(3) * eps], 1) / (2 * eps)
        q[m] -= g * np.minimum(d, 1.5)[:, None]
        m = np.flatnonzero(slim & own_piece & (home_piece > 0))              # not over the border of its piece
        far = room.box.at(room.E, q[m])
        out = room.piece(q[m]) != home_piece[m]
        need = 1.4 + r[m]
        k = out | (far < need)
        m, far, out, need = m[k], far[k], out[k], need[k]
        g = unit(np.stack([room.box.at(room.E, q[m] + e) - room.box.at(room.E, q[m] - e) for e in np.eye(3) * eps], 1))
        q[m] += np.where(out, -np.minimum(far + need, 1.5), np.minimum(need - far, 1.))[:, None] * g
        return q
    move = np.where(rule, 1., 0)
    move[~rule & np.isin(kind, [ARTERY, DUCT]) & (p[:, 2] > 1100)] = .5
    move[up < 0] = 0
    _, worst, bad = apart(p, r, up, kind, rule, move, 1)
    say('touching', bad, worst.max().round(2))
    p, worst, bad = apart(p, r, up, kind, rule, move, 160, limit=limit)
    say('then', bad, worst.max().round(2))
    p, worst, bad = apart(p, r, up, kind, rule, move, 160, limit=limit, hold=.002, bend=.05)
    say('then', bad, worst.max().round(2))
    for _ in range(4):                                                       # the few twigs that still run through something are left off
        _, worst, bad = apart(p, r, up, kind, rule, move, 1)
        load = np.ones(len(p))
        for i in range(len(p) - 1, -1, -1):
            if up[i] >= 0:
                load[up[i]] += load[i]
        gone = rule & (worst > .12) & (load < 40)
        for i in range(len(p)):
            gone[i] |= up[i] >= 0 and gone[up[i]]
        if not gone.any():
            break
        say('left off', int(gone.sum()), 'points of', bad, 'places')
        new = np.cumsum(~gone) - 1
        T.of = {k: [int(new[i]) for i in v if not gone[i]] for k, v in T.of.items()}
        p, r, up, kind, seg, rule, move, home_piece, own_piece, slim = (x[~gone] for x in (p, r, np.where(up >= 0, new[up], -1), kind, seg, rule, move, home_piece, own_piece, slim))
    _, worst, bad = apart(p, r, up, kind, rule, move, 1)
    i = worst.argmax()
    say('left', bad, 'places, deepest', worst.max().round(2), 'at', p[i].round(), 'kind', kind[i])
    m = rule & np.isin(kind, [PORTAL, ARTERY, DUCT]) & (seg > 0)
    say('by rule outside the liver', int((rule & (room.box.at(room.W, p) + r > 0)).sum()), '; in their own piece', round(float((room.piece(p[m]) == seg[m]).mean()), 3))
    print('   total length, m', {k: round(float(np.linalg.norm(p[(up >= 0) & (kind == n)] - p[up[(up >= 0) & (kind == n)]], axis=1).sum()) / 1000, 1) for k, n in NUM.items()}, 'points', len(p))
    names = list(LINES)
    line = np.full(len(p), -1)
    for k, name in enumerate(names):
        line[T.of[name]] = k
    np.savez_compressed(f'{TMP}/trees.npz', p=p.astype(np.float32), r=r.astype(np.float32), up=up, kind=kind, seg=seg, rule=rule, line=line, worst=worst)


if __name__ == '__main__':
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 15.)
