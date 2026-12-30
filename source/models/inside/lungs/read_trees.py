"""Step 1 of the lungs: the middle lines and widths of the bronchi, lung arteries and lung veins of BodyParts3D.

    python3 models/inside/lungs/read_trees.py        writes tmp/pieces.npz

Each of the 290 shapes is a closed tube, some with branches. It is filled with small cubes; the way through the middle of the
cubes from where it joins its parent to its farthest end is one line, and so on for each branch (the TEASAR method).
Lengths in mm, in the body's frame.
"""
import os, re, sys, time
import numpy as np
from numba import njit
from scipy import ndimage as nd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f'{HERE}/../../../tools')
import bp3d  # noqa: E402

t0 = time.time()
KEYS = [('superior-lingular', r'superior lingular'), ('inferior-lingular', r'inferior lingular'), ('medial-basal', r'medial basal'), ('anterior-basal', r'anterior basal'), ('lateral-basal', r'lateral basal'),
        ('posterior-basal', r'posterior basal'), ('apical', r'apical segmental'), ('superior', r'superior segmental (bronch|artery|vein)'), ('posterior', r'(left|right) posterior segmental'), ('anterior', r'(left|right) anterior segmental'), ('lateral', r'lateral segmental'), ('medial', r'medial segmental')]
TREES = {'air': (r'bronchial tree|main bronchus', ['FJ2539', 'FJ2450']), 'artery': (r'pulmonary artery|pulmonary trunk|right upper lobar artery|(lingular|segmental) artery', ['FJ2966']),
         'vein': (r'pulmonary vein|(lingular|segmental) vein', ['FJ3020', 'FJ3040', 'FJ2944', 'FJ2925', 'FJ2933'])}
NOT = r'hepatic|renal|portal|frontobasal'


def key_of(name):
    return next((k for k, p in KEYS if re.search(p, name, re.I)), '')


def points_of(e):
    v, f = bp3d.arrays(e)
    k, inv = np.unique(np.round(v * 1000, 3), axis=0, return_inverse=True)
    f = inv.ravel()[f]
    return k, f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]


@njit
def fill(v, f, lo, h, n):
    """The cubes inside a closed surface: count its crossings along each upright line."""
    out = np.zeros(n, np.uint8)
    for t in range(len(f)):
        a, b, c = v[f[t, 0]], v[f[t, 1]], v[f[t, 2]]
        den = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if den == 0:
            continue
        i0, i1 = int(np.ceil((min(a[0], b[0], c[0]) - lo[0]) / h)), int(np.floor((max(a[0], b[0], c[0]) - lo[0]) / h))
        j0, j1 = int(np.ceil((min(a[1], b[1], c[1]) - lo[1]) / h)), int(np.floor((max(a[1], b[1], c[1]) - lo[1]) / h))
        for i in range(max(i0, 0), min(i1, n[0] - 1) + 1):
            for j in range(max(j0, 0), min(j1, n[1] - 1) + 1):
                x, y = lo[0] + i * h - a[0], lo[1] + j * h - a[1]
                u = (x * (c[1] - a[1]) - y * (c[0] - a[0])) / den
                w = ((b[0] - a[0]) * y - (b[1] - a[1]) * x) / den
                if u < 0 or w < 0 or u + w > 1:
                    continue
                k = int(np.ceil((a[2] + u * (b[2] - a[2]) + w * (c[2] - a[2]) - lo[2]) / h))
                for l in range(max(k, 0), n[2]):
                    out[i, j, l] ^= 1
    return out


STEPS = np.array([(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if (a, b, c) > (0, 0, 0)])


def middle_lines(v, f, root, h):
    """The lines through the middle of a tube and its branches: a list of (points, half widths, number of the line it leaves, place there)."""
    lo = v.min(0) - 2 * h - np.array([.137, .211, .173]) * h
    n = tuple((np.ceil((v.max(0) - lo) / h).astype(int) + 3).tolist())
    full = fill(v, f, lo, h, n).astype(bool)
    piece, count = nd.label(full, np.ones((3, 3, 3)))
    full = piece == 1 + np.bincount(piece.ravel())[1:].argmax()
    d = nd.distance_transform_edt(full) * h - h / 2
    at = np.argwhere(full)
    num = np.full(n, -1)
    num[full] = np.arange(len(at))
    deep = d[full]
    # how thick the tube is round about, so that the way keeps to the middle of thin branches as well
    wide = nd.maximum_filter(np.where(full, d, 0), size=max(3, int(2 * np.median(deep[deep > np.percentile(deep, 80)]) / h) | 1))[full]
    cost = 1 + 60 * (1 - deep / np.maximum(wide, h)).clip(0, 1) ** 3
    rows, cols, plain, dear = [], [], [], []
    for s in STEPS:
        to = num[tuple((at + s).T)]
        ok = to >= 0
        i, j = np.flatnonzero(ok), to[ok]
        L = np.linalg.norm(s) * h
        rows.append(i); cols.append(j); plain.append(np.full(len(i), L)); dear.append(L * (cost[i] + cost[j]) / 2)
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    g1, g2 = (coo_matrix((np.concatenate(w), (rows, cols)), shape=(len(at), len(at))).tocsr() for w in (plain, dear))
    p = lo + at * h
    near = np.argsort(((p - root) ** 2).sum(1))[:max(30, int(.02 * len(p)))]
    start = near[deep[near].argmax()]
    far = dijkstra(g1, directed=False, indices=start)
    _, back = dijkstra(g2, directed=False, indices=start, return_predecessors=True)
    left = np.isfinite(far)
    lines = []
    while True:
        i = np.where(left, far, -1).argmax()
        if not left[i]:
            break
        way = [i]
        while way[-1] != start and back[way[-1]] >= 0:
            way.append(back[way[-1]])
        way, joins = np.array(way[::-1]), None
        if lines:                                                            # a branch begins where its way leaves the tubes found so far
            q = np.concatenate([line[0] for line in lines])
            w = np.concatenate([line[1] for line in lines])
            gap, k = cKDTree(q).query(p[way])
            inside = np.flatnonzero(gap < w[k])
            first = inside[-1] + 1 if len(inside) else 0
            root = k[max(first - 1, 0)]
            joins = np.repeat(np.arange(len(lines)), [len(line[0]) for line in lines])[root]
            corner = (np.linalg.norm(q - p[i], axis=1) / w).min() < 1.7      # the edge of a blunt end lies 1.4 half widths from the last ball that fits: no branch
            way = way[first:]
        long = np.linalg.norm(np.diff(p[way], axis=0), axis=1).sum() if len(way) > 1 else 0
        if len(way) > 1:
            gap, k = cKDTree(p[way]).query(p, distance_upper_bound=float(deep[way].max() * 1.6 + 2))
            hit = np.isfinite(gap)
            hit[hit] = gap[hit] < 1.5 * deep[way[k[hit]]] + 1.5 * h
            left &= ~hit
        left[i] = False
        if joins is None or (long > max(5, w[root]) and not corner):
            lines.append((p[way], deep[way], joins))
    return lines


def even(p, r, every=2.):
    """A line with its points evenly spaced and the stairs of the cubes smoothed away; its far end drawn back to the middle of the cap and out to its face."""
    way = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    last = np.flatnonzero(way[-1] - way >= r)                                # the last ball that fits before the cap: from there on the way only makes for a corner
    end = r[last[-1]] if len(last) else r[0]
    keep = way <= max(way[-1] - end, way[-1] * .4)
    p, r, L = p[keep], r[keep], way[-1]
    way = way[keep]
    fine = np.linspace(0, way[-1], max(int(way[-1] / .4), 8))
    q = np.stack([np.interp(fine, way, p[:, k]) for k in range(3)], 1)
    s = 2.2 / (fine[1] - fine[0])
    pad = int(3 * s)
    long = np.concatenate([2 * q[0] - q[1:pad + 1][::-1] if len(q) > pad else np.repeat(q[:1], pad, 0), q, 2 * q[-1] - q[-pad - 1:-1][::-1] if len(q) > pad else np.repeat(q[-1:], pad, 0)])
    q = nd.gaussian_filter1d(long, s, axis=0)[pad:pad + len(q)]
    way2 = q[-1] - q[max(len(q) - 8, 0)]
    q = np.concatenate([q, q[-1:] + way2 / max(np.linalg.norm(way2), 1e-9) * max(.9 * end, .5)])
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    at = np.linspace(0, run[-1], max(int(round(run[-1] / every)) + 1, 3))
    q = np.stack([np.interp(at, run, q[:, k]) for k in range(3)], 1)
    return q


def widths(lines, v, f):
    """Half the width of the tubes of a shape at each point of their middle lines: from the points of its surface that lie beside them."""
    a, b, c = (v[f[:, k]] for k in range(3))
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    k = np.maximum(1, (area / 2 / .25).astype(int)).clip(1, 400)
    i = np.repeat(np.arange(len(f)), k)
    rng = np.random.default_rng(1)
    u = rng.random((len(i), 2))
    u = np.where(u.sum(1, keepdims=True) > 1, 1 - u, u)
    s = a[i] + u[:, :1] * (b - a)[i] + u[:, 1:] * (c - a)[i]
    q = np.concatenate(lines)
    way = np.concatenate([np.gradient(k, axis=0) for k in lines])
    way /= np.linalg.norm(way, axis=1, keepdims=True).clip(1e-9)
    d, near = cKDTree(q).query(s)
    out = np.full(len(q), np.nan)
    for j in range(len(q)):
        w = s[near == j] - q[j]
        x = w - (w @ way[j])[:, None] * way[j]
        L = np.linalg.norm(x, axis=1)
        if len(L) > 8 and np.linalg.norm((x / L.clip(1e-9)[:, None]).mean(0)) < .45:      # the surface goes all the way round it
            out[j] = np.median(L)
    done, at = [], 0
    for k in lines:
        w = out[at:at + len(k)]
        at += len(k)
        ok = np.isfinite(w)
        w = np.interp(np.arange(len(w)), np.flatnonzero(ok), w[ok]) if ok.any() else np.full(len(w), np.nan)
        done.append(w)
    return done


def main():
    out = {'p': [], 'r': [], 'line': [], 'of': []}
    info = []                                                                # for each line: tree, side, segment, shape, the line it leaves (-1: a root), the place there
    for tree, (pattern, roots) in TREES.items():
        shapes = {e['id']: e for e in bp3d.search(pattern) if not re.search(NOT, e['name'], re.I) and e['bounds'][1][2] > 1100}     # two arteries of the kidney share a name with arteries of the lung
        mesh = {i: points_of(i) for i in shapes}
        ground = {}
        for i, (v, f) in mesh.items():                                       # points on the surface, for the gaps between shapes
            m = v[f].mean(1)
            ground[i] = cKDTree(np.concatenate([v, m]))
        done, todo, best = {}, set(shapes), {}
        order = [(r, None, None) for r in roots]
        while todo:
            if order:
                i, parent, spot = order.pop(0)
            else:                                                            # the shape that lies nearest to those already joined
                i = min(todo, key=lambda k: best.get(k, (9e9,))[0])
                _, parent, spot = best[i]
            todo.discard(i)
            v, f = mesh[i]
            if spot is None:                                                 # a root: from its end nearest the middle of the chest
                heart = {'FJ2539': (-3, -80, 1296), 'FJ2450': (3, -80, 1296), 'FJ2966': (27, -150, 1257), 'FJ3020': (-14, -98, 1240), 'FJ3040': (-6, -83, 1222), 'FJ2944': (43, -76, 1226), 'FJ2925': (36, -93, 1255), 'FJ2933': (35, -90, 1254)}[i]
                spot = v[np.linalg.norm(v - heart, axis=1).argmin()]
            size = np.sqrt(np.median([np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1).sum() / 2]) / 1000)
            box = np.prod(np.ptp(v, axis=0) + 2)
            h = float(np.clip((box / 2.5e6) ** (1 / 3), .3, .7))
            lines = middle_lines(v, f, np.asarray(spot, float), h)
            base = len(info)
            smooth = [even(p, r) for p, r, _ in lines]
            for (p, r, joins), q, w in zip(lines, smooth, widths(smooth, v, f)):
                deep = r[cKDTree(p).query(q)[1]] + .15
                w = np.where(np.isfinite(w), np.clip(w, deep, 1.35 * deep), deep)
                out['p'].append(q); out['r'].append(nd.gaussian_filter1d(w, 1.5, mode='nearest'))
                info.append((tree, 'left' if v[:, 0].mean() > 0 else 'right', key_of(shapes[i]['name']), i, -1 if joins is None else base + int(joins), shapes[i]['name']))
            done[i] = float(np.median(np.concatenate(out['r'][base:len(info)])))
            for k in todo:
                d, _ = ground[i].query(ground[k].data, distance_upper_bound=30)
                w = np.argsort(d)[:7]
                if np.isfinite(d[w]).all() and (score := max(d[w[-1]] - .8, 0) - .02 * min(done[i], 12)) < best.get(k, (9e9,))[0]:
                    best[k] = score, i, ground[k].data[w].mean(0)
            for k in range(base, len(info)):
                if info[k][4] < 0:
                    info[k] = (*info[k][:4], ('root' if parent is None else parent), info[k][5])
        print(tree, len(shapes), 'shapes', sum(1 for x in info if x[0] == tree), 'lines', round(time.time() - t0, 1), 's', flush=True)
    start = np.r_[0, np.cumsum([len(p) for p in out['p']])]
    np.savez(f'{HERE}/tmp/pieces.npz', p=np.concatenate(out['p']), r=np.concatenate(out['r']), start=start, tree=[x[0] for x in info], side=[x[1] for x in info], seg=[x[2] for x in info], shape=[x[3] for x in info],
             parent=[str(x[4]) for x in info], name=[x[5] for x in info])


if __name__ == '__main__':
    main()
