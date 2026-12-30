"""The ways of the blood vessels in the back half: trees that take the easiest way through the tissue, round follicles and sinuses. Real millimeters.

    python3 models/inside/lymph-node/vessels.py        writes tmp/vessels.npz (needs plan.npz)"""
import heapq, json
import numpy as np
from numba import njit
from fields import H, LO, P, at, base
from mesh import TMP, ease, run, smooth_line, unit
from plan import S, depth, far, onto

deep_x = lambda shape: (LO[0] + W * np.arange(shape[0]))[:, None, None]
deep_z = lambda shape: (LO[2] + W * np.arange(shape[2]))[None, None, :]
STEP = 2                                                                     # the ways are looked for on every second spot of the block
W = H * STEP
ARTERY, VEIN = .07, .10                                                      # radii at the hilum [So: .14; look.md: vein .2, choice]
FINEST, PLUMP = .012, .032                                                   # radii: the finest twigs and the capillaries, and the venules, both drawn thicker than they are


@njit(cache=True)
def _find(cost, start, d0):
    """Dijkstra over a block: the cost from the start spots to every spot, and where one came from."""
    nx, ny, nz = cost.shape
    dist, back = np.full(cost.size, np.inf), np.full(cost.size, -1, np.int64)
    heap = [(0., -1)]
    heap.pop()
    for i in range(len(start)):
        if d0[i] < dist[start[i]]:
            dist[start[i]] = d0[i]
            heapq.heappush(heap, (d0[i], start[i]))
    flat = cost.ravel()
    while heap:
        d, a = heapq.heappop(heap)
        if d > dist[a]:
            continue
        i, j, k = a // (ny * nz), a // nz % ny, a % nz
        for x in range(max(i - 1, 0), min(i + 2, nx)):
            for y in range(max(j - 1, 0), min(j + 2, ny)):
                for z in range(max(k - 1, 0), min(k + 2, nz)):
                    b = (x * ny + y) * nz + z
                    if flat[b] == np.inf:
                        continue
                    e = d + np.sqrt((x - i) ** 2 + (y - j) ** 2 + (z - k) ** 2) * (flat[a] + flat[b]) / 2
                    if e < dist[b]:
                        dist[b], back[b] = e, a
                        heapq.heappush(heap, (e, b))
    return dist, back


class Tree:
    """Branches: lists of spots, each branch beginning on an earlier one."""

    def __init__(self, cost, trunk):
        self.cost, self.shape = cost, cost.shape
        self.parent, self.order = {}, []
        for a, b in zip(trunk[:-1], trunk[1:]):
            self.parent[b] = a
        self.root = trunk[0]
        self.parent[self.root] = -1
        self.long = {self.root: 0.}
        for a, b in zip(trunk[:-1], trunk[1:]):
            self.long[b] = self.long[a] + 1
        self.leaves = []

    def reach(self, goal, pull=.35):
        spots = np.array(list(self.parent))
        d0 = np.array([self.long[s] for s in spots]) * pull
        dist, back = _find(self.cost, spots, d0)
        if not np.isfinite(dist[goal]):
            return False
        way = [goal]
        while way[-1] not in self.parent:
            way.append(int(back[way[-1]]))
        for a, b in zip(way[::-1][:-1], way[::-1][1:]):
            self.parent[b] = a
            self.long[b] = self.long[a] + 1
        self.leaves.append(goal)
        return True

    def branches(self, spot, top, least):
        """Smooth paths with radii: each from a fork to the next fork or tip."""
        kids, load = {}, {}
        for a, b in self.parent.items():
            kids.setdefault(b, []).append(a)
        for leaf in self.leaves:
            a = leaf
            while a != -1:
                load[a] = load.get(a, 0) + 1
                a = self.parent[a]
        many = load[self.root]
        size = lambda a: max(least, top * (load.get(a, 1) / many) ** .42)
        out, todo = [], [self.root]
        for a in todo:
            for b in kids.get(a, []):
                if b not in load:
                    continue
                way = [a, b]
                while len([c for c in kids.get(way[-1], []) if c in load]) == 1:
                    way.append([c for c in kids[way[-1]] if c in load][0])
                out.append((np.array([spot(s) for s in way]), size(b), size(a) if a != self.root else size(b)))
                todo.append(way[-1])
        return out


def main():
    b = base(1)
    c = {k: b[k][::STEP, ::STEP, ::STEP] for k in ('d', 'under', 'fol', 'lump', 'beam', 'lead')}
    shape = c['d'].shape
    spot = lambda s: LO + W * np.array(np.unravel_index(s, shape))
    cell = lambda p: int(np.ravel_multi_index(tuple(((np.asarray(p) - LO) / W).round().astype(int).clip(0, np.array(shape) - 1)), shape))
    y = (np.arange(shape[1]) * W)[None, :, None]
    r = np.random.default_rng(6)
    rough = 1 + .8 * r.random(shape)
    cost = (1 + 2 * (c['lump'] < .04) + 1.5 * (c['d'] < .8)) * rough
    shut = (c['fol'] < .05) | (c['d'] < c['under'] + .06) | (c['beam'] < S['beside beam'] + .05) | (c['lead'] < .05) | (y < .12) | ((np.hypot(deep_x(shape), y) < .22) & (deep_z(shape) < -1.7))     # nor through the sinus that gathers at the hilum
    cost = np.where(shut, np.inf, cost).astype(np.float64)
    deep = LO + W * np.stack(np.meshgrid(*map(np.arange, shape), indexing='ij'), -1).reshape(-1, 3)

    def keep_off(paths, extra, cost):
        """No way within the reach of vessels that are there already."""
        cost = cost.copy().ravel()
        for p, r1, r0 in paths:
            for q in p:
                i = np.floor((q - LO) / W).astype(int)
                n = int(np.ceil((r0 + extra) / W)) + 1
                g = np.stack(np.meshgrid(*(np.arange(max(i[k] - n, 0), min(i[k] + n + 2, shape[k])) for k in range(3)), indexing='ij'), -1).reshape(-1, 3)
                near = np.linalg.norm(LO + W * g - q, axis=1) < r0 + extra
                cost[np.ravel_multi_index(tuple(g[near].T), shape)] = np.inf
        return cost.reshape(shape)

    # ---- the trunks: through the notch and its fibrous floor, side by side
    notch = {'artery': smooth_line([[-.58, .42, -5.3], [-.45, .40, -4.7], [-.33, .36, -3.7], [-.32, .34, -2.9], [-.42, .36, -2.35], [-.55, .42, -1.95]], W * .8),
             'vein': smooth_line([[.68, .50, -5.3], [.52, .46, -4.7], [.36, .42, -3.7], [.36, .40, -2.9], [.50, .42, -2.3], [.66, .48, -1.9]], W * .8)}

    def trunk_cells(path, cost):
        cells = []
        for q in path[path[:, 2] > -3.2]:
            a = cell(q)
            if not cells or a != cells[-1]:
                cells.append(a)
            cost.ravel()[a] = 1
        return cells

    foot = P['at'] + P['inward'] * (S['capsule'] + S['sinus'] - .06)
    mid = foot + P['inward'] * (P['long'] / 2)[:, None]
    mine = np.flatnonzero((mid[:, 1] > .5) & (mid[:, 1] < 1.2))
    # follicles that get a rosette: spread over the back half
    chosen = [mine[np.argmin(np.linalg.norm(mid[mine] - [0, 1.0, 3.2], axis=1))]]
    while len(chosen) < 18:
        if len(chosen) == 10:                                                # the first ten near the cut, where one sees them, the others farther back
            mine = np.flatnonzero(mid[:, 1] > 1.2)
        away = np.min(np.linalg.norm(mid[mine][:, None] - mid[chosen][None], axis=2), 1)
        chosen.append(mine[away.argmax()])
    lumps = np.flatnonzero(P['lump'][:, 1] > -.1)

    def nearest_free(p, cost, reach=.35):
        a = np.array(cell(p))
        q = spot(a)
        g = np.flatnonzero((np.abs(deep - p).max(1) < reach) & np.isfinite(cost.ravel()))
        return int(g[np.argmin(((deep[g] - p) ** 2).sum(1))]) if len(g) else None

    def ring_spot(i, u):
        """A place just beneath the widest part of a follicle's rosette, to the side u."""
        n = P['inward'][i]
        s = unit(u - n * (u @ n))
        return mid[i] + n * P['long'][i] / 2 * .80 + s * P['wide'][i] / 2 * .55

    tubes = {}
    # ---- artery
    clear = keep_off([(notch['vein'], VEIN, VEIN)], ARTERY + .05, cost)
    tree = Tree(clear, trunk_cells(notch['artery'], clear))
    joins = {}
    for i in sorted(chosen, key=lambda i: np.linalg.norm(mid[i] - [0, 0, -2.75])):
        a = nearest_free(ring_spot(i, np.array([-1., .3, -.4])), clear)
        if a is not None and tree.reach(a):
            joins.setdefault(int(i), {})['artery'] = a
    tubes['artery'] = tree.branches(spot, ARTERY, FINEST * 1.4)
    # ---- vein: to the rosettes, and to the lumps of paracortex, where the venules gather
    clear = keep_off([(p, r1, max(r1, r0)) for p, r1, r0 in tubes['artery']], .05, cost)
    clear = keep_off([(p, r1, r0) for p, r1, r0 in tubes['artery'] if r0 > .03], .11, clear)
    tree = Tree(clear, trunk_cells(notch['vein'], clear))
    gather = {}
    for m in sorted(lumps, key=lambda m: np.linalg.norm(P['lump'][m] - [0, 0, -2.75])):
        n = P['lump_in'][m]
        u = unit(r.normal(size=3))
        q = P['lump'][m] + unit(n * 1.0 + .6 * (u - n * (u @ n))) * np.array([.40])
        if q[1] < .2:
            q[1] = .24
        a = nearest_free(q, clear)
        if a is not None and tree.reach(a):
            gather[int(m)] = a
    for i in chosen:
        a = nearest_free(ring_spot(i, np.array([1., .3, .4])), clear)
        if a is not None and int(i) in joins and tree.reach(a):
            joins[int(i)]['vein'] = a
    tubes['vein'] = tree.branches(spot, VEIN, FINEST * 1.6)
    # ---- smooth every branch between its forks, and see that it keeps clear
    ends = {}

    def soften(paths, trunk):
        out = []
        for p, r1, r0 in paths:
            q = p.copy()
            for _ in range(14):
                q[1:-1] = .5 * q[1:-1] + .25 * (q[:-2] + q[2:])
            q = smooth_line(q[np.unique(np.r_[0:len(q):3, len(q) - 1])], .09) if len(q) > 3 else q
            if q[0][2] < -3.0:                                               # the part outside the node is drawn, not found
                q = smooth_line(np.concatenate([trunk[trunk[:, 2] < -3.35][::4], q[3:]]), .09)
            rad = r1 + (r0 - r1) * np.exp(-run(q) / .15)
            out.append((q, rad))
        return out

    soft = {k: soften(v, notch[k]) for k, v in tubes.items()}
    # ---- rosettes: a cage of capillaries round a follicle, fed by the artery and drained by the vein
    cage = {'artery': [], 'vein': []}
    for i, j in joins.items():
        n, w, l = P['inward'][i], P['wide'][i] / 2 + .03, P['long'][i] / 2 + .03
        e1 = unit(np.cross(n, [.3, .2, 1]))
        e2 = np.cross(n, e1)
        on = lambda t, a: mid[i] + n * (np.sin(t) * l) + (e1 * np.cos(a) + e2 * np.sin(a)) * (np.cos(t) * w * (1 - .16 * np.sin(t)))     # t: from -90 degrees under the capsule to 90 at the deep end
        full = np.linspace(0, 2 * np.pi, 25)
        low, high = np.radians(52), np.radians(-28)
        for t, amp, kind in ((low, .05, 'artery'), (high, .07, 'vein')):
            q = np.array([on(t + amp * np.sin(3 * a + i), a) for a in full])
            cage[kind].append((q, np.full(25, FINEST)))
        m = 7
        for k in range(m):
            a0 = 2 * np.pi * k / m + r.uniform(-.2, .2)
            t = np.linspace(low + .05 * np.sin(3 * a0 + i), high + .07 * np.sin(3 * a0 + i), 11)
            q = np.array([on(x, a0 + .28 * np.sin(5 * x + k)) for x in t])
            q[0], q[-1] = on(low + .05 * np.sin(3 * (a0 + .28 * np.sin(5 * low + k)) + i), a0 + .28 * np.sin(5 * low + k)), on(high + .07 * np.sin(3 * (a0 + .28 * np.sin(5 * high + k)) + i), a0 + .28 * np.sin(5 * high + k))
            cage['artery'].append((q[:7], np.full(7, FINEST)))
            cage['vein'].append((q[6:], np.full(5, FINEST)))
        # the twig that feeds the lower ring, and the one that drains the upper one down along the side
        s = spot(j['artery'])
        a = full[np.argmin([np.linalg.norm(on(low, a) - s) for a in full])]
        cage['artery'].append((smooth_line([s, (s + on(low, a)) / 2 + n * .02, on(low + .05 * np.sin(3 * a + i), a)], .06), None))
        if 'vein' in j:
            s = spot(j['vein'])
            a = full[np.argmin([np.linalg.norm(on(high, a) - s) for a in full])]
            side = [mid[i] + (on(x, a) - mid[i]) * 1.16 for x in np.linspace(high + .25, low - .1, 5)]
            cage['vein'].append((smooth_line([on(high + .07 * np.sin(3 * a + i), a), *side, s], .06), None))
    # ---- high endothelial venules: short curved tubes that leave a lump of paracortex and gather in a twig of the vein
    hev = []
    for m, a in gather.items():
        c0, n, s = P['lump'][m], P['lump_in'][m], spot(a)
        out = unit(s - c0)
        for k in range(3):
            axis = unit(r.normal(size=3))
            axis = unit(axis - out * (axis @ out))
            turn, reach = r.uniform(.8, 1.7), r.uniform(.32, .38)
            t = np.linspace(0, turn, 9)
            q = np.array([c0 + (np.cos(x) * out + np.sin(x) * axis) * reach for x in t])
            for _ in range(5):                                               # along the surface of the paracortex, then into it
                g = np.stack([at(b['lump'], q + e, 1) - at(b['lump'], q - e, 1) for e in np.eye(3) * .04], 1) / .08
                want = np.interp(t / turn, [0, .55, 1], [.012, .012, -r.uniform(.05, .18)])
                q = q - ((at(b['lump'], q, 1) - want) / (g ** 2).sum(1).clip(.3))[:, None] * g
            q[:, 1] = np.maximum(q[:, 1], .07)
            q = np.concatenate([[s], q])
            q = smooth_line(q[[0, 1, 2, 4, 6, 8, 9]], .05)
            f = at(b['fol'], q, 1)
            if f.min() < PLUMP + .02:                                        # none enters a follicle: end before it
                stop = np.argmax(f < PLUMP + .02)
                q = q[:stop]
            wet = np.minimum(at(b['lead'], q, 1), at(b['beam'], q, 1) - S['beside beam'])   # nor does one cross the sinus beside a trabecula
            if len(q) and wet.min() < PLUMP:
                q = q[:np.argmax(wet < PLUMP)]
            if len(q) > 4 and at(b['d'] - b['under'], q, 1).min() > .08:
                hev.append(q)
    # ---- two fine arteries that come in through the capsule, inside a trabecula, and join the cage beside it
    more, painted = [], []
    outer = [m for m in range(P['gaps'], len(P['root'])) if P['root'][m][1] > .8]
    for goal in ([-3.2, 1.5, 2.6], [3.4, 1.5, 2.2]):
        m = min(outer, key=lambda m: np.linalg.norm(P['root'][m] - goal))
        o, d, n = P['root'][m], P['down'][m], P['lean'][m]
        s = np.linspace(0, P['size'][m] * .85, 7)
        inner = o + d * s[:, None] + n * (s ** 2)[:, None] + np.cross(d, n)[None] * (.35 * np.sin(s * 4))[:, None]
        clear = keep_off([(p, r1.max(), r1.max()) for p, r1 in soft['vein']], .05, np.where(c['beam'] < S['beside beam'] + .05, np.where(np.linalg.norm(deep - inner[-1], axis=1).reshape(shape) < .3, 1, np.inf), cost))
        i = min(joins, key=lambda i: np.linalg.norm(mid[i] - inner[-1]))
        t = Tree(clear, [cell(inner[-1])])
        clear.ravel()[cell(inner[-1])] = 1
        goal = joins[i]['artery']
        clear.ravel()[goal] = 1
        side = unit(np.cross(d, [0, 0, 1.]))
        side = side * (1 if side[1] > 0 else -1)                              # away from the cut
        if t.reach(goal):
            way = np.array([spot(x) for x in _way(t, goal)])
            for _ in range(10):
                way[1:-1] = .5 * way[1:-1] + .25 * (way[:-2] + way[2:])
            out, p, turn = [], o, np.cross(side, d)                         # outside it lies on the capsule, and tapers off among its painted fellows
            for k in range(14):
                p = onto((p + unit(side + turn * (.75 * np.sin(k * .55 + goal % 5) + .35 * np.sin(k * 1.7 + goal % 7))) * (.12 if k == 0 else .32))[None])[0]
                out.insert(0, p)
            painted.append(smooth_line(np.array(out), .02))                  # that stretch lies in the skin: paint.py draws it
            path = smooth_line(np.concatenate([inner[1:], way[2::3], way[-1:]]), .07)
            more.append((path, np.full(len(path), .024)))
    print('rosettes', len(joins), 'venules', len(hev), 'at', len(gather), 'lumps; arteries through the capsule', len(more))
    flat = lambda l, least: [(q, np.full(len(q), least) if rr is None else np.broadcast_to(rr, len(q)).copy()) for q, rr in l]
    art, vei = flat(soft['artery'] + cage['artery'] + more, FINEST * 1.4), flat(soft['vein'] + cage['vein'], FINEST * 1.4)
    kinds = {'artery': art, 'vein': vei, 'hev': [(q, np.interp(np.linspace(0, 1, len(q)), [0, .15, .85, 1], [.018, PLUMP, PLUMP, .017])) for q in hev]}
    check(kinds, b)
    np.savez(f'{TMP}/vessels.npz', **{f'skin{i}': q for i, q in enumerate(painted)}, index=json.dumps({k: len(v) for k, v in kinds.items()}), **{f'{k}{i}p': q for k, v in kinds.items() for i, (q, _) in enumerate(v)}, **{f'{k}{i}r': x for k, v in kinds.items() for i, (_, x) in enumerate(v)})


def _way(t, goal):
    out = [goal]
    while t.parent[out[-1]] != -1:
        out.append(t.parent[out[-1]])
    return out[::-1]


def check(kinds, b):
    from scipy.spatial import cKDTree
    fine = {k: (np.concatenate([smooth_line(q, .02) for q, _ in v]), np.concatenate([np.interp(np.linspace(0, 1, len(smooth_line(q, .02))), np.linspace(0, 1, len(q)), r) for q, r in v])) for k, v in kinds.items()}
    for k, (q, r) in fine.items():
        ins = at(b['d'], q, 1) > .2
        print(f"CHECK {k}: closest to a follicle {(at(b['fol'], q, 1) - r)[ins].min():.3f}, to the sinus along a trabecula {(at(b['beam'], q, 1) - r)[ins].min():.3f}, to the cut {(q[:, 1] - r).min():.3f}, share of it in the wrong place {np.mean((at(b['fol'], q, 1) < r)[ins]):.4f}")
    for a, c in (('artery', 'vein'), ('artery', 'hev')):
        t = cKDTree(fine[c][0])
        d, i = t.query(fine[a][0])
        gap = d - fine[a][1] - fine[c][1][i]
        print(f'CHECK {a} and {c}: closest {gap.min():.3f}, {np.mean(gap < -.004):.4f} of the {a} runs into it')


def load():
    z = np.load(f'{TMP}/vessels.npz')
    return {k: [(z[f'{k}{i}p'], z[f'{k}{i}r']) for i in range(n)] for k, n in json.loads(str(z['index'])).items()}


if __name__ == '__main__':
    main()
