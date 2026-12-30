"""Many-sided tiles close together: bundles on the cut, fibers in a bundle, rods in a fiber."""
from scipy.spatial import cKDTree
from common import *
from belly import even


def within(p, line):
    """Which points lie inside a closed line."""
    a, b = line, np.roll(line, -1, 0)
    up = (a[None, :, 1] > p[:, None, 1]) != (b[None, :, 1] > p[:, None, 1])
    x = a[:, 0] + (p[:, None, 1] - a[:, 1]) / np.where(b[:, 1] == a[:, 1], 1e-12, b[:, 1] - a[:, 1]) * (b[:, 0] - a[:, 0])
    return (up & (p[:, None, 0] < x)).sum(1) % 2 == 1


def tiles(rim, count, seed, small=1., wide=2., gaps=(.05, .10, .15), size_=1., fields=8, holes=()):
    """Cells between random spots in a closed line: [(outline, field, neighbors)], and their middles. They stand `gaps` mm back from the line between them: within a field, at the rim, between fields.
    small, wide: how unequal they are; size_: mm to a unit of all lengths in here; holes: [(x, y, radius)] left free."""
    rng = np.random.default_rng(seed)
    edge = even(rim, 900)
    t = np.gradient(edge, axis=0)
    out = unit(np.stack([t[:, 1], -t[:, 0]], 1))
    near = cKDTree(edge)

    def depth(p):
        d, i = near.query(p)
        return np.where(within(p, edge[::6]), d, -d), i
    lots = rng.uniform(edge.min(0), edge.max(0), (60000, 2))
    lots = lots[depth(lots)[0] > .1 * size_]
    for x, y, r in holes:
        lots = lots[np.hypot(lots[:, 0] - x, lots[:, 1] - y) > r]
    size = small + (wide - small) * np.clip(.45 + .5 * noise(lots, 5 * size_, seed), 0, 1)
    seeds = lots[rng.choice(len(lots), count, False, size ** -2 / (size ** -2).sum())]
    for _ in range(14):
        i = cKDTree(seeds).query(lots)[1]
        w = size ** -2
        seeds = np.stack([np.bincount(i, w * lots[:, k], count) / np.maximum(np.bincount(i, w, count), 1e-9) for k in (0, 1)], 1)
    field = cKDTree(lots[rng.choice(len(lots), max(4, count // fields), False)]).query(seeds + .4 * size_ * rng.normal(size=seeds.shape))[1]
    d, i = depth(seeds)
    mirror = d < 2.4 * size_
    pts = [seeds, seeds[mirror] + 2 * (edge[i[mirror]] - seeds[mirror])]
    for x, y, r in holes:                                                   # a hole pushes back like the rim
        q = seeds - [x, y]
        m = np.linalg.norm(q, axis=1)
        pts.append((q * ((2 * r - m) / m)[:, None] + [x, y])[m < r + 2.4 * size_])
    pts = np.vstack(pts)
    owner = np.append(field, np.full(len(pts) - len(seeds), -1))
    tree, cells = cKDTree(pts), []
    for a, c in enumerate(seeds):
        cell, by = 1.45 * size_ * np.stack([np.cos(np.arange(9) * .698), np.sin(np.arange(9) * .698)], 1) + c, np.full(9, -1)
        for b in tree.query(c, 14)[1][1:]:
            m, n = (pts[b] + c) / 2, unit(pts[b] - c)
            gap = gaps[0] if owner[b] == owner[a] else gaps[1] if owner[b] < 0 else gaps[2]
            h = (cell - m) @ n + gap
            if (h <= 0).all():
                continue
            new, label = [], []
            for q in range(len(cell)):
                r = (q + 1) % len(cell)
                if h[q] <= 0:
                    new.append(cell[q]); label.append(by[q])
                if h[q] * h[r] < 0:
                    new.append(cell[q] + h[q] / (h[q] - h[r]) * (cell[r] - cell[q])); label.append(b if h[q] <= 0 else by[q])
            cell, by = np.array(new), np.array(label)
        d, i = depth(cell)
        cell = np.where((d < gaps[1] + .02 * size_)[:, None], edge[i] - out[i] * (gaps[1] + .02 * size_), cell)
        spread = np.linalg.svd(cell - cell.mean(0), compute_uv=False)
        cells.append((cell, field[a], by) if abs(area(cell)) > .3 * size_ ** 2 and spread[0] < 3 * spread[1] else None)
    keep = [i for i, c in enumerate(cells) if c]
    new = {a: b for b, a in enumerate(keep)}
    return [(cells[i][0], cells[i][1], np.array([new.get(b, -1) for b in cells[i][2]])) for i in keep], np.array([cells[i][0].mean(0) for i in keep])


def rounded(p, n=2):
    """A corner cut twice makes a round one."""
    for _ in range(n - 1):
        q = np.roll(p, -1, 0)
        p = np.stack([mix(p, q, .22), mix(p, q, .78)], 1).reshape(-1, 2)
    return p
