"""Step 4 of the lungs: skins for the three trees.

    python3 models/inside/lungs/tubes.py [step in mm, .6]        writes tmp/tubes.npz

The large tubes near the root are one smooth body each, hollow, with clean cut ends; everything thinner is swept along its
line. The windpipe is built anew on this body's line: inside 17 mm wide and 17 deep, wall 2 mm, flat and soft at the back.
Its rings lie in the wall, under a coat that runs over them and shows them as low bands.
"""
import json, sys, time
import numpy as np
from scipy import ndimage as nd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from blocks import Box, TMP, capsules, ease, mix, surface, thin, unit, used

AIR, ARTERY, VEIN = 0, 1, 2
LARGE = 2.5                                                                  # half width from which a tube is part of the smooth body
t0 = time.time()
say = lambda *a: print(f'{time.time() - t0:5.0f} s ', *a, flush=True)
# the windpipe's line: the middle of this body's own (FJ2541) every 10 mm, a little further forward, for it is deeper than that one
PIPE = np.array([(-.2, -103.2, 1395.5), (-.2, -102.4, 1386), (-.2, -101.2, 1376), (-.2, -99.7, 1366), (-.2, -98, 1356), (-.1, -96.6, 1346), (0, -94.7, 1336), (0, -93, 1326), (.1, -91, 1316), (.2, -89, 1306), (.4, -86.6, 1296), (.6, -85.3, 1291.5)])
TOP, CUT = 1395.5, 1306.6                                                    # its upper end, and the level cut, through the middle of a ring
FORK = np.array([(-2.6, -86.3, 1294.5), (5., -86.1, 1294.5)])                # where the right and the left main bronchus begin
RIDGE = (1.5, -84.5, 1286.5)                                                 # the middle of the ridge between them
INSIDE, WALL = 8.5, 2.


class Trees:
    def __init__(self):
        z = np.load(f'{TMP}/trees.npz')
        self.p, self.r, self.up, self.kind, self.seg, self.rule = (z[k].astype(t) for k, t in zip(('p', 'r', 'up', 'kind', 'seg', 'rule'), (float, float, int, int, int, bool)))
        j = json.load(open(f'{TMP}/trees.json'))
        self.of, self.first = j['of'], j['first']
        n = len(self.p)
        self.kids = [[] for _ in range(n)]
        for i in range(n):
            if self.up[i] >= 0:
                self.kids[self.up[i]].append(i)
        self.load = np.ones(n)
        for i in range(n - 1, -1, -1):                                       # how many points hang on each
            if self.up[i] >= 0:
                self.load[self.up[i]] += self.load[i]
        first = {0: {self.of[str(self.first['FJ2966'])][0]}, 1: {self.of[str(self.first['FJ3019'])][0]}, 2: {self.of[str(self.first['FJ2924'])][0]}}
        self.branch = np.full(n, -1)                                         # of the arteries: 0 the trunk, 1 the right lung's, 2 the left lung's
        for i in range(n):
            self.branch[i] = next((k for k, v in first.items() if i in v), self.branch[self.up[i]] if self.up[i] >= 0 else -1)
        self.big = np.zeros(n, bool)
        for i in range(n):
            self.big[i] = not self.rule[i] and self.r[i] >= LARGE and (self.up[i] < 0 or self.big[self.up[i]])


def lines(T, kind):
    """The thin part of a tree as lines, each going on through its forks along the thickest branch."""
    out = []
    todo = [i for i in range(len(T.p)) if T.kind[i] == kind and not T.big[i] and T.up[i] >= 0 and T.big[T.up[i]]]
    while todo:
        i = todo.pop()
        way = [T.up[i], i]
        while T.kids[way[-1]]:
            k = sorted(T.kids[way[-1]], key=lambda j: -T.r[j] * T.load[j] ** .2)
            todo += k[1:]
            way.append(k[0])
        out.append(way)
    return out


def spare(p, r, most):
    """Which points of a line can go without moving it by more than `most`."""
    keep = np.zeros(len(p), bool)
    keep[[0, -1]] = True
    todo = [(0, len(p) - 1)]
    while todo:
        a, b = todo.pop()
        if b - a < 2:
            continue
        d = p[b] - p[a]
        t = np.clip((p[a + 1:b] - p[a]) @ d / max(d @ d, 1e-9), 0, 1)
        off = np.linalg.norm(p[a] + t[:, None] * d - p[a + 1:b], axis=1) + 1.5 * np.abs(r[a] + t * (r[b] - r[a]) - r[a + 1:b])
        k = off.argmax()
        if off[k] > most * (.6 + .5 * r[a + 1 + k]):
            keep[a + 1 + k] = True
            todo += [(a, a + 1 + k), (a + 1 + k, b)]
    return keep


SIDES = ((.62, 3), (1.05, 4), (1.7, 6), (2.6, 9), (99, 12))


def from_wall(p, r, along, big):
    """A line that leaves a wide tube at its middle, cut so that it begins in the wall and not in the hollow. along: the wide tube's direction."""
    a, d, ra, rb = big
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    way = np.arange(0, min(s[-1], 30), .3)
    x = np.stack([np.interp(way, s, p[:, k]) for k in range(3)], 1)
    t = np.clip(np.einsum('ijk,jk->ij', x[:, None] - a, d) / (d * d).sum(1), 0, 1)
    depth = (mix(ra, rb, t) - np.linalg.norm(x[:, None] - a - t[..., None] * d, axis=2)).max(1)
    k = np.flatnonzero(depth > .3 + r[1] * abs(unit(x[min(10, len(x) - 1)] - p[0]) @ along))
    if not len(k) or k[-1] == 0:
        return p, r, np.arange(len(p))
    go = way[k[-1]]
    n = np.searchsorted(s, go, 'right')
    return np.concatenate([x[k[-1]][None], p[n:]]), np.r_[r[min(1, n)], r[n:]], np.r_[0, np.arange(n, len(p))]


def sunk(x, walls):
    """How far points have come from the middle of the wall of the wide tubes toward their hollow, in mm. walls: blocks (box, field) with 0 there."""
    out = np.full(len(x), -9.)
    for box, field in walls:
        q = box.spot(x)
        on = np.all((q >= 0) & (q <= np.array(box.n) - 1), 1)
        out[on] = np.maximum(out[on], -box.at(field, x[on]))
    return out


def mitred(body, way, walls):
    """A branch (rings of points, one after the other) that begins in a wide tube: each of its long lines begins where it has passed the middle of that tube's
    wall for good, so that no stub stands in the hollow. way: the direction it sets out in."""
    out, fine = body.copy(), np.linspace(0, 1, 11)[:-1, None]
    for j in range(body.shape[1]):
        line = np.concatenate([body[0, j] - np.arange(4, 0, -.2)[:, None] * way, *(p + fine * (q - p) for p, q in zip(body[:-1, j], body[1:, j])), body[-1:, j]])
        near = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line[20:], axis=0), axis=1))] < 14      # 20: where it begins now
        k = np.flatnonzero(sunk(line, walls)[:20 + near.sum()] > 0)
        k = min(k[-1] + 1, len(line) - 2) if len(k) else 20                  # out to there, or back into the wall if its near side stands outside
        out[:max(int(np.ceil((k - 20) / 10)), 1), j] = line[k]
    return out


def sweep(T, ways, walls, most=.35):
    """Skins for lines: points, normals, triangles, the line's direction at each point, and which point of the tree it belongs to. walls: see sunk."""
    V, N, F, D, who, at = [], [], [], [], [], 0
    a, b = pieces(T, T.big & (T.kind == T.kind[ways[0][0]]))
    big = T.p[a], T.p[b] - T.p[a], T.r[a], T.r[b]
    for way in ways:
        way = np.array(way)
        p, r = T.p[way], T.r[way].copy()
        r[0] = min(r[0], 1.12 * r[1]) if not T.big[way[0]] or len(T.kids[way[0]]) > 1 else r[0]
        if T.big[way[0]] and len(T.kids[way[0]]) > 1 and T.up[way[0]] >= 0:
            p, r, k = from_wall(p, r, unit(p[0] - T.p[T.up[way[0]]]), big)
            way = way[k]
        depth = sunk(p, walls)
        if (depth > 0).all():                                                # hidden in there altogether
            continue
        again = np.flatnonzero((depth > 0) & (np.minimum.accumulate(depth) < 0))      # a few twigs run into a wide tube of their own tree: they end in its wall
        if len(again):
            i = again[0]
            t = depth[i - 1] / (depth[i - 1] - depth[i])
            way, p, r = way[:i + 1], np.r_[p[:i], mix(p[i - 1], p[i], t)[None]], r[:i + 1]
        keep = spare(p, r, most)
        way, p, r = way[keep], p[keep], r[keep]
        n = next(k for top, k in SIDES if r[:-1].max() < top)
        d = unit(np.diff(p, axis=0))
        t = unit(np.concatenate([d[:1], d[:-1] + d[1:], d[-1:]]))
        u = np.cross(t[0], [.31, .52, .79])
        frames = []
        for k in range(len(p)):
            u = u - (u @ t[k]) * t[k]
            u = u / np.linalg.norm(u)
            frames.append(u)
        u = np.array(frames)
        w = np.cross(t, u)
        a = np.arange(n) / n * 2 * np.pi
        ring = u[:, None] * np.cos(a)[None, :, None] + w[:, None] * np.sin(a)[None, :, None]
        grow = 1 / np.cos(np.pi / n) ** .5                                   # corners a little out, so that a thin tube is as wide as it should be
        m = len(p)
        spike = int(not T.kids[way[-1]] and r[-1] < .62)                     # a twig runs out in a point
        rows = m - spike
        size = np.r_[np.full(rows, n), np.ones(spike, int)]
        body = p[:rows, None] + ring[:rows] * (r[:rows] * grow)[:, None, None]
        if T.up[way[0]] >= 0 and rows > 1 and sunk(body[:4].reshape(-1, 3), walls).max() > 0:
            body = mitred(body, t[0], walls)
        V.append(np.concatenate([body.reshape(-1, 3), p[rows:]]))
        if not spike:
            ring[-1] = unit(.7 * ring[-1] + .7 * t[-1])                      # a blunt end
        N.append(np.concatenate([ring[:rows].reshape(-1, 3), t[rows:]]))
        D.append(np.repeat(t, size, 0))
        who.append(np.repeat(way, size))
        i, j = np.meshgrid(np.arange(rows - 1), np.arange(n), indexing='ij')
        i, j = i.ravel(), j.ravel()
        a, b, c, e = at + i * n + j, at + i * n + (j + 1) % n, at + (i + 1) * n + j, at + (i + 1) * n + (j + 1) % n
        end, k = at + (rows - 1) * n, np.arange(n) if spike else np.arange(1, n - 1)
        F += [np.stack([a, b, e], 1), np.stack([a, e, c], 1), np.stack([end + k, end + (k + 1) % n, np.full(n, end + n)] if spike else [np.full(n - 2, end), end + k, end + k + 1], 1)]
        at += size.sum()
    V, F = np.concatenate(V), np.concatenate(F)
    F = F[np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1) > 1e-6]      # where a branch was trimmed, rings lie on one another
    F, *more = used(F, V, np.concatenate(N), np.concatenate(D), np.concatenate(who))
    return more[0], more[1], F, *more[2:]


def rings(box, T, O, which=('pipe', 'right', 'left')):
    """The rings of the windpipe and the main bronchi: how far each spot lies from the nearest one, measured on the tube's skin."""
    out = np.full(box.n, 9., np.float32)
    rng = np.random.default_rng(5)
    at = np.argwhere(np.abs(O + .5) < 3.2)
    x = box.lo + at * box.h
    lines = [('pipe', PIPE[::1], 18, 1.2, 104.4)]
    for name, shape, count, a, b in (('right', 'FJ2539', 4, 3.5, 17.5), ('left', 'FJ2450', 11, 6.5, 50.)):
        p = T.p[T.of[str(T.first[shape])]]
        if name == 'right':                                                  # short and straight up to where the first bronchus leaves it
            far = np.linalg.norm(p - p[0], axis=1)
            p = p[0] + unit(p[np.abs(far - 17).argmin()] - p[0]) * np.arange(0, 30, 3.)[:, None]
        lines.append((name, p, count, a, b))
    best = np.full(len(x), 9., np.float32)
    for name, p, count, a, b in lines:
        if name not in which:
            continue
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        fine = np.linspace(0, s[-1], int(s[-1] / .5) + 1)
        q = np.stack([np.interp(fine, s, p[:, k]) for k in range(3)], 1)
        way = unit(np.gradient(q, axis=0))
        near = np.linalg.norm(q[None, ::6] - x[:, None], axis=2).argmin(1) * 6
        for _ in range(3):                                                   # the foot of each spot on the line
            near = np.clip(near + np.round(np.einsum('ij,ij->i', x - q[near], way[near]) / .5).astype(int), 0, len(q) - 1)
        e = x - q[near]
        long = fine[near] + np.einsum('ij,ij->i', e, way[near])
        back = unit(np.array([0, 1., 0]) - way[near][:, 1:2] * way[near])
        side = np.cross(back, way[near])
        w, u = np.einsum('ij,ij->i', e, back), np.einsum('ij,ij->i', e, side)
        turn = np.arctan2(u, -w)                                             # 0 in front, 3.14 at the back
        r = {'pipe': 10.2, 'right': 8.7, 'left': 8.0}[name]
        pitch = (b - a) / count
        for i in range(count):
            mid, half = a + pitch * (i + .5), pitch * (.385 if name == 'pipe' else .365)
            ends = np.array([2.36, 2.36]) + rng.uniform(-.13, .13, 2)
            f1, f2, a1, a2 = rng.uniform(0, 6.3, 4)
            c = mid + pitch * (.03 * np.sin(turn * 1.3 + f1) + .02 * np.sin(3.1 * turn + f2)) + .0026 * r * pitch * np.sin(turn) * rng.uniform(-1, 1)      # uneven, but never touching the next one
            h = half * (1 + .06 * np.sin(2.2 * turn + a1) + .04 * np.sin(4.7 * turn + a2))
            over = np.maximum(turn - ends[1], -turn - ends[0]) * r           # beyond the ring's ends
            d = np.abs(long - c)
            if name == 'pipe' and i == 0:                                    # the first ring is the broadest
                h, d = h * 1.16, np.abs(long - c + .16 * half)
            split = {'pipe': {3: 1, 8: -1, 13: 1}, 'left': {4: 1, 8: -1}, 'right': {3: 1}}[name].get(i)
            if split:                                                        # one in seven forks at one end
                open_ = ease(turn * split, .75, 2.0) * pitch * .27
                d = np.where(open_ > 0, np.abs(d - open_), d)
                h = np.where(open_ > 0, np.maximum(h * (1 - .52 * ease(turn * split, .75, 1.6)), .16 * pitch), h)
            band = np.hypot(np.maximum(d - h + .7, 0), np.maximum(over + .7, 0)) - .7 + np.minimum(np.maximum(d - h + .7, over + .7), 0)
            if name == 'pipe' and i == 10:                                   # one is slit in the middle
                band = np.maximum(band, .42 - np.hypot(long - c, np.maximum(np.abs(turn - .3) * r - 4, 0)))
            if name == 'pipe' and i == 5:                                    # one is joined to the next
                band = np.minimum(band, np.hypot(np.maximum(np.abs(turn + 1.3) * r - 1.6, 0), np.maximum(np.abs(long - c - pitch / 2) - pitch / 2, 0)) - .8)
            best = np.minimum(best, np.maximum(band, np.hypot(u, w) - r - 3))      # and not on the tubes that branch off
    # the last ring runs out in a beak between the two bronchi
    if 'pipe' not in which:
        out[tuple(at.T)] = best
        return out
    beak = np.array([(.3, -95.3, 1290.8), (.5, -94.3, 1288.8), (.8, -92, 1285.8)])
    for k, (r0, r1) in enumerate(((3.4, 3.), (3., 1.4))):
        d = beak[k + 1] - beak[k]
        t = np.clip((x - beak[k]) @ d / (d @ d), 0, 1)
        best = np.minimum(best, np.linalg.norm(x - beak[k] - t[:, None] * d, axis=1) - mix(r0, r1, t))
    out[tuple(at.T)] = best
    return out


bulge = lambda ring: .55 * ease(-ring, -.9, 1.2)                              # how far a ring lifts the coat over it


def pieces(T, sel):
    i = np.flatnonzero(sel & (T.up >= 0))
    return T.up[i], i


def pieces_of(v, f):
    """Which loose piece each point belongs to; points at one place are one."""
    same = np.unique(v.round(3), axis=0, return_inverse=True)[1].ravel()
    g = same[f]
    return connected_components(coo_matrix((np.ones(3 * len(g)), (g.ravel(), g[:, [1, 2, 0]].ravel())), shape=(len(v), len(v))), False)[1][same]


def plates(T, box, O, ring, v, n, f, where):
    """Plates of cartilage on the lobar and segmental bronchi: irregular scales that lie in the wall, just under its coat, close together on the wide
    tubes and sparse on the narrow ones, on the faces of the airway's skin that `where` picks. Also how far each spot lies from the nearest one,
    measured on the skin."""
    rng = np.random.default_rng(3)
    t = f[where]
    area = np.linalg.norm(np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]), axis=1) / 2
    pick = t[rng.choice(len(t), 14000, p=area / area.sum())]
    b = rng.dirichlet([1, 1, 1], len(pick))
    p, m = np.einsum('ij,ijk->ik', b, v[pick]), unit(np.einsum('ij,ijk->ik', b, n[pick]))
    i = np.flatnonzero((T.kind == AIR) & T.big & (T.up >= 0))
    near = i[cKDTree((T.p[i] + T.p[T.up[i]]) / 2).query(p)[1]]
    r, way = T.r[near], unit(T.p[near] - T.p[T.up[near]])
    around = np.cross(way, m)
    ok = (np.linalg.norm(around, axis=1) > .6) & (r > 3) & (box.at(ring, p) > .5 * (3 + r) + .4)      # not in the forks and not on the rings
    for shape, end in (('FJ2539', 19), ('FJ2450', 52)):                      # nor on the soft back of the main bronchi
        line = np.array(T.of[str(T.first[shape])])
        ok &= ~np.isin(near, line[np.r_[0, np.cumsum(np.linalg.norm(np.diff(T.p[line], axis=0), axis=1))] < end])
    p, m, r, way, around = p[ok], m[ok], r[ok], way[ok], unit(around[ok])
    each = 3. + r                                                            # how far apart they lie
    taken = []
    for k in range(len(p)):
        if all(np.linalg.norm(p[k] - p[q]) > .5 * (each[k] + each[q]) for q in taken):
            taken.append(k)
    taken = np.array(taken)
    P = p[taken]
    g = np.stack([box.at(O, P + e) - box.at(O, P - e) for e in np.eye(3) * box.h], 1)
    tree = cKDTree(P)

    def onto(x, up):                                                         # onto the skin of the tube, `up` mm off it
        for _ in range(4):
            G = np.stack([box.at(O, x + j) - box.at(O, x - j) for j in np.eye(3) * box.h], 1) / (2 * box.h)
            x = x - ((box.at(O, x) - up) / np.einsum('ij,ij->i', G, G).clip(.5))[:, None] * G
        return x, unit(G)
    V, N, F, at, S, area, edge = [], [], [], 0, 12, [], []
    q = np.arange(S) / S * 2 * np.pi
    for a, k in enumerate(taken):
        if rng.random() < .4 * ease(r[k], 4.6, 2.8):
            continue
        u, w, d = around[k], way[k], m[k]
        e = mix(1.25, 1.75, ease(r[k], 3, 6)) * np.cos(q)[:, None] * u + .92 * np.sin(q)[:, None] * w      # longer round the tube than along it
        reach = most = each[k] * np.minimum(mix(.6, .92, ease(r[k], 2.8, 5)), .66 / np.linalg.norm(e, axis=1))      # but where it has no neighbor, not so wide that the wall comes through
        for o in tree.query_ball_point(P[a], 2.6 * each[k]):                 # half way to each neighbour, but for a gap
            if o != a:
                D = P[o] - P[a]
                L = np.linalg.norm(D)
                c = e @ (D / L)
                reach = np.where(c > .15, np.minimum(reach, (L / 2 - .35) / np.maximum(c, .15)), reach)
                most = np.where(c > .15, np.minimum(most, (L / 2 - .15) / np.maximum(c, .15)), most)
        wild = 1 + sum(a * np.sin(i * q + rng.uniform(0, 6.3)) for i, a in ((2, .15), (3, .15), (4, .11), (5, .08)))      # no two alike, some with a dent
        reach = np.maximum(reach * wild / wild.max() * 1.08, .3 * each[k])
        reach = np.minimum(.6 * reach + .2 * (np.roll(reach, 1) + np.roll(reach, -1)), most)      # rounded, but not into the next one
        rows = [onto(P[a] + part * reach[:, None] * e if part else P[a][None], up) for part, up in ((.0, .34), (.6, .28), (.92, .06), (1.02, -.25), (.86, -.8), (0., -.8))]
        line = np.stack([np.interp(np.arange(0, S, .125), np.arange(S + 1), np.r_[x, x[:1]]) for x in (reach[:, None] * e).T], 1)
        edge.append(onto(P[a] + line, 0)[0])
        area.append(onto(P[a] + (np.linspace(0, 1, 25)[:, None, None] * line).reshape(-1, 3), 0)[0])      # so close that the .38 mm below leave no hole in the widest
        z, z1 = np.arange(S), (np.arange(S) + 1) % S
        start = []
        for j, (x, G) in enumerate(rows):
            out = unit(x - P[a] - ((x - P[a]) @ d)[:, None] * d) if len(x) > 1 else 0
            V.append(x)
            N.append([G, G, unit(G + .5 * out), unit(.35 * G + out), unit(-G + .3 * out), -G][j])
            start.append(at)
            at += len(x)
        F.append(np.stack([np.full(S, start[0]), start[1] + z, start[1] + z1], 1))
        for j in range(1, 4):
            A, B = start[j], start[j + 1]
            F += [np.stack([A + z, B + z, B + z1], 1), np.stack([A + z, B + z1, A + z1], 1)]
        F.append(np.stack([np.full(S, start[5]), start[4] + z1, start[4] + z], 1))
    V, N, F = np.concatenate(V), np.concatenate(N), np.concatenate(F)
    g = np.einsum('ij,ij->i', np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), N[F].sum(1))
    F[g < 0] = F[g < 0][:, ::-1]
    shown, at = np.full(box.n, 9., np.float32), np.argwhere(np.abs(O + .4) < 2.4)
    x = onto(box.lo + at * box.h, 0)[0]
    d = cKDTree(np.concatenate(edge)).query(x, distance_upper_bound=9, workers=3)[0].clip(0, 9)
    shown[tuple(at.T)] = np.where(cKDTree(np.concatenate(area)).query(x, distance_upper_bound=.38, workers=3)[0] < .38, -d, d)
    return V, N, F, shown


def rim(box, O, I, c, d):
    """The cut wall of a tube on the plane through c, facing d: a flat ring between its outside and its hollow, and the same ring facing back. The first
    65 points lie on its outside, from the side by way of the front (a quarter round) and back again; the next on its inside."""
    e1 = unit(np.cross(d, [0, 1., 0] if abs(d[1]) < .8 else [1., 0, 0]))
    e2 = np.cross(d, e1)
    q = np.arange(65) / 64 * 2 * np.pi
    way = e1 * np.cos(q)[:, None] + e2 * np.sin(q)[:, None]
    far = np.arange(0, 17, .2)
    p = c + way[:, None] * far[None, :, None]
    ring = []
    for f in (O, I):
        w = box.at(f, p.reshape(-1, 3)).reshape(len(q), -1)
        k = (w > 0).argmax(1)
        ok = k > 0                                                           # not where another tube leaves the plane at once
        a, b = w[np.arange(len(q)), k - 1], w[np.arange(len(q)), k]
        r = np.interp(np.arange(65), np.flatnonzero(ok), (far[k] - .2 + .2 * a / (a - b))[ok], period=64)
        ring.append(c + way * r[:, None])
    v = np.concatenate(ring)
    a, m = np.arange(64), np.arange(64) + 1
    f = np.concatenate([np.stack([a, m, a + 65], 1), np.stack([m, m + 65, a + 65], 1)])
    return np.r_[v, v], np.r_[np.tile(d, (130, 1)), np.tile(-d, (130, 1))], np.r_[f, f[:, ::-1] + 130]


def tucked(ring, v, f):
    """A rim whose outer edge follows the coat (v, f) that ends there, corner for corner: a true circle would stand out between the coat's corners and show
    as a dark line while the two pieces are together."""
    p, n, t = ring
    on = np.abs((v - p[0]) @ n[0]) < .02
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e = e[on[e].all(1)]
    if len(e):
        a, d, p, i = v[e[:, 0]], v[e[:, 1]] - v[e[:, 0]], p.copy(), np.flatnonzero(np.arange(len(p)) % 130 < 65)
        s = np.clip(np.einsum('ijk,jk->ij', p[i, None] - a, d) / (d * d).sum(1), 0, 1)
        x = a + s[..., None] * d
        far = np.linalg.norm(p[i, None] - x, axis=2)
        x, far = x[np.arange(len(i)), far.argmin(1)], far.min(1)
        p[i] = np.where(far[:, None] < .4, x - .02 * unit(x - p[:65].mean(0)), p[i])
    return p, n, t


def main(h):
    T = Trees()
    out, walls = {}, {AIR: [], ARTERY: [], VEIN: []}

    def keep(name, v, n, f, code):
        out.update({f'{name}|v': v.astype(np.float32), f'{name}|n': n.astype(np.float32), f'{name}|f': f.astype(np.int32), f'{name}|c': code.astype(np.int32)})
        say(name, len(f), 'triangles')

    # ---- arteries and veins: hollow for 40 mm from where they are cut
    for kind, name, wall, k in ((ARTERY, 'artery', 1.0, 3.), (VEIN, 'vein', .7, 2.5)):
        a, b = pieces(T, T.big & (T.kind == kind))
        P = np.r_[T.p[a], T.p[b]]
        roots = [i for i in range(len(T.p)) if T.up[i] < 0 and T.kind[i] == kind]
        for side in ((0,) if kind == ARTERY else (-1, 1)):
            m = np.ones(len(a), bool) if side == 0 else np.sign(T.p[b, 0]) == side
            box = Box(np.minimum(T.p[a[m]], T.p[b[m]]).min(0) - 15, np.maximum(T.p[a[m]], T.p[b[m]]).max(0) + 15, h)
            O, _ = capsules(box, T.p[a[m]], T.p[b[m]], T.r[a[m]], T.r[b[m]], k)
            walls[kind].append((box, O + wall / 2))
            gap = np.full(box.n, 60, np.float32)
            stop = np.full(box.n, -60, np.float32)
            ends = []
            for i in roots:
                if side and np.sign(T.p[i, 0]) != side:
                    continue
                d = unit(T.p[T.kids[i][0]] - T.p[i])
                q = [box.axis(j) - T.p[i, j] for j in range(3)]
                s = q[0] * d[0] + q[1] * d[1] + q[2] * d[2]
                near = q[0] ** 2 + q[1] ** 2 + q[2] ** 2
                stop = np.where(near < (T.r[i] + 4) ** 2, np.maximum(stop, .4 - s), stop)     # the clean cut, no wider than the round end: the next vein is near
                gap = np.minimum(gap, near ** .5 - 38)
                ends.append((T.p[i] + .4 * d, -d))
            own = []
            if kind == ARTERY:                                               # trunk, right and left lung artery: each to the nearest line
                D = [capsules(box, T.p[a[w]], T.p[b[w]], T.r[a[w]], T.r[b[w]], 0, 60)[0] for w in (T.branch[b] == k for k in range(3))]
                own = [D[1] - np.minimum(D[0], D[2]), D[2] - np.minimum(D[0], D[1])]
            v, n, f, c = surface(box, [O, stop], own)                         # the outside ...
            f = f[c[f[:, 0]] % 2 == 0]
            g = thin(v, n, f, .16, .22)
            g, v, n, c = used(g, v, n, c)
            w, m, f, d = surface(box, [np.maximum(O + wall, gap), stop], own)     # ... and the hollow, seen from inside
            f = thin(w, m, f[(d[f[:, 0]] & 1) == 0], .2, .2)
            f, w, m, d = used(f, w, m, d)
            rims = [rim(box, O - .08, O + wall + .08, *e) for e in ends]     # ... and a flat ring where it is cut
            at = len(v) + len(w) + 130 * np.arange(len(rims))
            keep(f'{name}{side}', np.concatenate([v, w] + [x[0][:130] for x in rims]), np.concatenate([n, -m] + [x[1][:130] for x in rims]), np.concatenate([g, f[:, ::-1] + len(v)] + [x[2][:128] + k for x, k in zip(rims, at)]),
                 np.r_[3 * (c >> 1), 1 + 3 * (d >> 1), np.full(130 * len(rims), 2)])     # 0 outside, 1 hollow, 2 rim, + 3 * (1 right, 2 left)
    # ---- the airway
    a, b = pieces(T, T.big & (T.kind == AIR))
    pa, pb, ra, rb = T.p[a], T.p[b], T.r[a], T.r[b]
    r0 = sorted((i for i in range(len(T.p)) if T.up[i] < 0 and T.kind[i] == AIR), key=lambda i: T.p[i, 0])
    A = np.concatenate([PIPE[:-2], FORK, pa])                                # the windpipe ends a little higher; the main bronchi leave it side by side, so that a ridge stands between them
    B = np.concatenate([PIPE[1:-1], T.p[r0], pb])
    n0 = len(PIPE) - 2
    RA = np.r_[np.full(n0, INSIDE + WALL), np.full(2, INSIDE + WALL - 1), ra]
    RB = np.r_[np.full(n0, INSIDE + WALL), T.r[r0], rb]
    part = np.r_[np.zeros(n0, int), np.zeros(2, int), np.full(len(pa), -1)]      # 0 windpipe, 1 main, 2 lobar, 3 segmental bronchi
    main_line = {j for s in ('FJ2539', 'FJ2450') for j in T.of[str(T.first[s])]}
    ends = {'FJ2539': 9.5, 'FJ2450': 42.}                                   # how long the main bronchi are, up to just before the first bronchus leaves
    planes = {}
    for k, (i, j) in enumerate(zip(a, b)):
        side = 'FJ2539' if T.p[j, 0] < 0 else 'FJ2450'
        line = T.of[str(T.first[side])]
        stop = np.abs(np.r_[0, np.cumsum(np.linalg.norm(np.diff(T.p[line], axis=0), axis=1))] - ends[side]).argmin()
        planes[side] = T.p[line[stop]], unit(T.p[line[stop + 1]] - T.p[line[stop - 2]] if side == 'FJ2450' else np.array([-1, 0, -.4]))      # where a main bronchus ends, and which way it is cut there
        part[n0 + 2 + k] = 3 if T.seg[j] >= 0 else 1 if j in line[:stop + 1] else 2
    wall = np.array([WALL, WALL, 1.5, 1.])[part]
    flat = np.array([1., .9, .35, 0])[part]
    box = Box(np.minimum(A, B).min(0) - 14, np.r_[np.maximum(A, B).max(0)[:2] + 14, TOP + 4], h)
    O, _ = capsules(box, A, B, RA, RB, 2.6, flat=flat)
    I, _ = capsules(box, A, B, RA - wall, RB - wall, 1.2, flat=flat)
    walls[AIR].append((box, I - .5))
    D = [capsules(box, A[part == k], B[part == k], RA[part == k], RB[part == k], 0, 30, flat=flat[part == k])[0] for k in range(4)]
    z = np.broadcast_to(box.axis(2), box.n)
    ring = rings(box, T, O)
    first = np.minimum(D[0], D[1])
    ridge = 7 * np.sqrt(((box.axis(0) - RIDGE[0]) / 7.5) ** 2 + ((box.axis(1) - RIDGE[1]) / 9.5) ** 2 + ((box.axis(2) - RIDGE[2]) / 7) ** 2) - 7
    beyond = np.where(box.axis(0) < 2, *(sum((box.axis(k) - c[k]) * d[k] for k in range(3)) for c, d in (planes['FJ2539'], planes['FJ2450'])))
    beyond = np.maximum(np.minimum(beyond, 1291 - z), first - np.minimum(D[2], D[3]) - 6)      # above 0 past the end of a main bronchus
    main_ = D[1] - D[0]                                                      # below 0 where the wall is a main bronchus's; two pieces, and the windpipe one: islands go to what lies round them
    for s, many in ((1, 2), (-1, 1)):
        own = nd.label((s * main_ < 0) & (ridge > 0) & (O < h) & (I > -h))[0]
        size = np.bincount(own.ravel())
        size[0] = 0
        loose = (own > 0) & (size[own] < np.sort(size)[-many])
        main_ = np.where(nd.binary_dilation(loose, iterations=2), s * np.maximum(s * main_, h), main_)
    cut = [CUT - z, main_, -beyond, D[3] - np.minimum(first, D[2]), ridge]
    v, n, f, c = surface(box, [O, z - TOP], cut)                             # the skin without any cartilage, to lay the plates on
    pv, pn, pf, plate = plates(T, box, O, ring, v, n, f, (c[f[:, 0]] % 2 == 0) & ((c[f[:, 0]] >> 1 & 12) > 0))
    ring = np.minimum(ring, plate)
    soft = O - bulge(ring)                                                   # the coat runs over them
    pv = pv - np.maximum(box.at(soft, pv) + .3, 0)[:, None] * pn
    t, own = pv[pf], np.arange(len(pv)) // 50                                # the 50 points of each plate; its flat faces can still stand out where the tube is hollowed, as at a fork: it sinks as a whole
    up = box.at(soft, np.concatenate([t.mean(1), *((t[:, k] + t[:, k - 1]) / 2 for k in range(3))])) + .2
    sink = np.zeros(own[-1] + 1)
    np.maximum.at(sink, np.tile(own[pf[:, 0]], 4), up)
    pv = pv - sink[own][:, None] * pn[50 * own]
    say('plates', len(pf), 'triangles; they stay', round(float(-box.at(soft, pv).max()), 2), 'mm under the coat')
    wall_ = (soft < 0) & (I > 0) & (z < TOP)
    out.update({'ring': ring.astype(np.float16), 'ring|lo': box.lo, 'ring|h': h,      # for the painter: how far from a ring or plate,
                'solid': (wall_ * (1 + sum((c < 0) * 2 ** k for k, c in enumerate(cut)))).astype(np.uint8)})      # and which piece the wall belongs to (1 + the code of its skin), 0 where there is none
    v, n, f, c = surface(box, [soft, z - TOP], [I] + cut)
    f = f[c[f[:, 0]] % 2 == 0]
    g = thin(v, n, f, .1, .22)
    g, v, n, c = used(g, v, n, c)
    keep('air', v, n, g, 3 * (c >> 2))                                       # 0 outside, 1 lining, 2 cut rim, + 3 * where it belongs
    up, level = np.array([0, 0, 1.]), lambda z: np.array([np.interp(-z, -PIPE[:, 2], PIPE[:, k]) for k in range(3)])
    rims = [rim(box, soft, I, level(CUT), up), rim(box, soft, I, *planes['FJ2539']), rim(box, soft, I, *planes['FJ2450']), tuple(x[:len(x) // 2] for x in rim(box, soft, I, level(TOP - .5) + .5 * up, up))]
    code = [2, 2 + 3, 2 + 3 * 2, 2 + 3 * 6, 2 + 3 * 2, 2 + 3 * 6, 2 + 3]     # which piece each side of a cut belongs to: windpipe and its upper piece, main and lobar bronchi; the upper end
    rims = [tucked(x, v, g[c[g[:, 0]] % 4 == 0]) for x in rims]
    at = np.cumsum([0] + [len(x[0]) for x in rims])
    keep('rims', np.concatenate([x[0] for x in rims]), np.concatenate([x[1] for x in rims]), np.concatenate([x[2] + a for x, a in zip(rims, at)]), np.repeat(code, 130))
    keep('plates', pv, pn, pf, np.zeros(len(pv), int))
    v, n, f, c = surface(box, [np.maximum(I, first - 9), z - TOP], cut)
    g = thin(v, n, f[c[f[:, 0]] % 2 == 0], .05, .12)
    g, v, n, c = used(g, v, n, c)
    keep('lining', v, -n, g[:, ::-1], 1 + 3 * (c >> 1))
    # ---- its cartilage: rings that lie in the wall, just under the coat
    fine = .6 * h
    for name, which, lo, hi in (('pipe', ('pipe', 'right'), (-34, -119, 1254), (17, -66, TOP + 3)), ('left', ('left',), (0, -98, 1236), (58, -56, 1306))):
        b = Box(lo, hi, fine)
        O, _ = capsules(b, A, B, RA, RB, 2.6, flat=flat)
        I, _ = capsules(b, A, B, RA - wall, RB - wall, 1.2, flat=flat)
        ring = rings(b, T, O, which)
        v, n, f, c = surface(b, [np.maximum(ring, np.maximum(O - bulge(ring) + .28, b.like(soft, box) + .3)), .45 - I, np.broadcast_to(b.axis(2), b.n) - TOP])
        g = thin(v, n, f, .08, .18)
        whose = pieces_of(v, g)[g[:, 0]]
        g = g[np.bincount(whose)[whose] > 150]                               # no crumbs
        g, v, n, c = used(g, v, n, c)
        whose = pieces_of(v, g)
        for w in np.unique(whose):                                           # 0 windpipe, 1 right main bronchus, 2 left
            m = whose == w
            c[m] = 2 if name == 'left' else int(v[m, 0].mean() < -6 and v[m, 2].mean() < 1289)
        keep(f'rings-{name}', v, n, g, c)
    # ---- the thin branches
    for kind, name in ((AIR, 'air'), (ARTERY, 'artery'), (VEIN, 'vein')):
        v, n, f, d, who = sweep(T, lines(T, kind), walls[kind])
        out.update({f'{name}-thin|v': v.astype(np.float32), f'{name}-thin|n': n.astype(np.float32), f'{name}-thin|f': f.astype(np.int32), f'{name}-thin|d': d.astype(np.float32), f'{name}-thin|who': who.astype(np.int32)})
        say(name, 'thin', len(f), 'triangles')
    np.savez_compressed(f'{TMP}/tubes.npz', **out)


if __name__ == '__main__':
    main(float(sys.argv[1]) if len(sys.argv) > 1 else .6)
