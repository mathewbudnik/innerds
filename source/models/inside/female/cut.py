"""Fields on a grid, surfaces from them, and clean cuts through them; vessels that melt together, and give way to one another.
After the kidney's parts.py and plan.py, with what this organ needs besides: a sheet that fills an outline. Millimetres.
"""
import numpy as np
from walls import least, most, smooth, unit


class Box:
    """A grid of points, `step` mm apart."""
    def __init__(self, low, high, step):
        self.step = step
        self.first = np.floor(np.array(low) / step).astype(int)
        self.shape = np.ceil(np.array(high) / step).astype(int) - self.first + 1
        self.low = self.first * step
        self.x, self.y, self.z = (((np.arange(n) + k) * step).astype(np.float32) for n, k in zip(self.shape, self.first))
        self.xyz = self.x[:, None, None], self.y[None, :, None], self.z[None, None]

    def at(self, a, p):
        """The value of a field between the points of the grid."""
        q = (np.asarray(p, float) - self.low) / self.step
        q = np.clip(q, 0, np.array(a.shape) - 1.001)
        i = q.astype(int)
        t = q - i
        out = 0
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    w = abs(1 - dx - t[..., 0]) * abs(1 - dy - t[..., 1]) * abs(1 - dz - t[..., 2])
                    out = out + w * a[i[..., 0] + dx, i[..., 1] + dy, i[..., 2] + dz]
        return out

    def surface(self, a, level=0.0):
        """Points, triangles and the way out at each point, where a field passes a level."""
        import openvdb
        g = openvdb.FloatGrid(1e3)
        g.transform = openvdb.createLinearTransform(self.step)
        g.copyFromArray(np.pad(np.broadcast_to(a, self.shape), 1, constant_values=1e2).astype(np.float32), ijk=tuple(int(k) - 1 for k in self.first))
        v, t, q = g.convertToPolygons(isovalue=level, adaptivity=0)
        v, q = v.astype(float), q.astype(np.int64)
        short = np.linalg.norm(v[q[:, 0]] - v[q[:, 2]], axis=1) < np.linalg.norm(v[q[:, 1]] - v[q[:, 3]], axis=1)
        f = np.concatenate([t.astype(np.int64), q[short][:, [0, 1, 2]], q[short][:, [0, 2, 3]], q[~short][:, [0, 1, 3]], q[~short][:, [1, 2, 3]]])
        return v, f, self.slope(a, v)                                        # its triangles always face the way the field rises, as do these normals

    def slope(self, a, v):
        h = self.step * .75
        n = np.stack([self.at(a, v + h * e) - self.at(a, v - h * e) for e in np.eye(3)], 1)
        return n / np.linalg.norm(n, axis=1, keepdims=True).clip(1e-9)


def distance(v, f, box, out=30, inn=45):
    """How far every point of a box is from a closed surface, negative inside; good up to `out` mm outside and `inn` mm inside."""
    import openvdb
    g = openvdb.FloatGrid.createLevelSetFromPolygons(np.ascontiguousarray(v, np.float32), triangles=np.ascontiguousarray(f, np.uint32), transform=openvdb.createLinearTransform(box.step), exBandWidth=out / box.step, inBandWidth=inn / box.step)
    a = np.zeros(box.shape, np.float32)
    g.copyToArray(a, ijk=tuple(int(i) for i in box.first))
    return a


def measured(a, box, out=9, inn=12):
    """The true distance from where a field is 0."""
    return distance(*box.surface(a)[:2], box, out, inn)


def trim(v, f, n, keep):
    """The part of a surface where `keep` (a number for each point) is positive, cut clean along its zero line.
    Gives back points, triangles, normals, and the cut line: pairs of points."""
    keep = np.where(abs(keep) < 1e-4, 1e-4, keep)
    inside = keep > 0
    count = inside[f].sum(1)
    one, two = f[count == 1], f[count == 2]
    roll = lambda t, first: np.take_along_axis(t, (np.argmax(first, 1)[:, None] + np.arange(3)) % 3, 1)
    one, two = roll(one, inside[one]), roll(two, ~inside[two])
    pairs = np.concatenate([one[:, [0, 1]], one[:, [0, 2]], two[:, [0, 1]], two[:, [0, 2]]])
    key, at = np.unique(np.sort(pairs, 1), axis=0, return_inverse=True)
    a, b = key.T
    t = (keep[a] / (keep[a] - keep[b]))[:, None]
    v2, n2 = v[a] + t * (v[b] - v[a]), n[a] + t * (n[b] - n[a])
    at = at.ravel() + len(v)
    p, q, r, s = np.split(at, np.cumsum([len(one), len(one), len(two)]))
    f = np.concatenate([f[count == 3], np.stack([one[:, 0], p, q], 1), np.stack([r, two[:, 1], two[:, 2]], 1), np.stack([r, two[:, 2], s], 1)])
    line = np.concatenate([np.stack([p, q], 1), np.stack([r, s], 1)])
    v, n = np.concatenate([v, v2]), np.concatenate([n, n2])
    used, back = np.unique(f, return_inverse=True)
    place = np.zeros(len(v), np.int64)
    place[used] = np.arange(len(used))
    return v[used], back.reshape(-1, 3), n[used], place[line]


def lid(p, at, field, side, sheet, every):
    """The cut face that closes a body along the lines where the sheet y = sheet(x, z) went through it: points p, and pairs of them.
    `field(p)` is negative inside."""
    from mathutils import Vector
    from mathutils.geometry import delaunay_2d_cdt
    flat = p[:, [0, 2]]
    low, high = flat.min(0), flat.max(0)
    g = np.stack(np.meshgrid(np.arange(low[0], high[0], every), np.arange(low[1], high[1], every * .87), indexing='ij'), -1)
    g[:, ::2, 0] += every / 2
    held = np.zeros(g.shape[:2], bool)
    held[::4, ::4] = held[2::4, 2::4] = True                                 # these stay when the face is thinned, so that its shading has points to lie on
    g, held = g.reshape(-1, 2), held.ravel()
    on = lambda q: np.stack([q[:, 0], sheet(q[:, 0], q[:, 1]), q[:, 1]], 1)
    deep = field(on(g))
    g, held = g[deep < -.4 * every], held[deep < -.4 * every] & (deep[deep < -.4 * every] < -1.2 * every)
    q = np.concatenate([flat, g])
    got = delaunay_2d_cdt([Vector(k) for k in q.tolist()], at.tolist(), [], 0, 1e-5)
    q, f = np.array([tuple(k) for k in got[0]]), np.array([k for k in got[2] if len(k) == 3])
    v = on(q)
    inside = field(v[f].mean(1)) < 0
    rim = {tuple(sorted(e)) for e, came in zip(got[1], got[4]) if came}
    for k in range(3):                                                       # beside the outline its side decides: the middle of a flat triangle there says nothing
        a, b, c = (q[f[:, i % 3]] for i in (k, k + 1, k + 2))
        way = unit((b - a)[:, ::-1] * [1, -1])
        way = .1 * way * np.sign(((c - a) * way).sum(1))[:, None]
        by_rim = np.array([tuple(sorted(e)) in rim for e in f[:, [k, (k + 1) % 3]].tolist()])
        inside = np.where(by_rim, field(on((a + b) / 2 + way)) < field(on((a + b) / 2 - way)), inside)
    f = f[inside & (np.max([field((v[f[:, k]] + v[f[:, k - 1]]) / 2) for k in range(3)], 0) < .3)]        # none that spans a gap
    for i, came in enumerate(got[3]):                                        # exactly where the skin ends
        if came and came[0] < len(p):
            v[i] = p[came[0]]
        elif came and held[came[0] - len(p)]:
            CORNERS.add(v[i].tobytes())
    a = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])[:, 1]
    f = np.where((a * side > 0)[:, None], f[:, ::-1], f)                     # the back half's face looks to the front
    h = .05
    n = np.stack([(sheet(q[:, 0] + h, q[:, 1]) - sheet(q[:, 0] - h, q[:, 1])) / 2 / h, np.full(len(q), -1.), (sheet(q[:, 0], q[:, 1] + h) - sheet(q[:, 0], q[:, 1] - h)) / 2 / h], 1)
    used, back = np.unique(f, return_inverse=True)
    return v[used], back.reshape(-1, 3), side * (n / np.linalg.norm(n, axis=1, keepdims=True))[used]


CORNERS = set()                                                              # the points of a shared edge that stay where they are: see split() and stays()


def lifted(v, f, n, edge, reach=0.0):
    """A skin with some points of its rim raised by a hair above what ends or begins there, and drawn out by as much as `reach` says: the file rounds the
    points of each surface by itself, and wherever the one below came out on top, a dark dotted line showed. What lies closer to the rim than .1 mm
    goes into it: beside this hair the light would find it in the shade."""
    edge = np.arange(len(v))[edge]
    near = np.setdiff1d(f[np.isin(f, edge).any(1)], edge)
    far = np.linalg.norm(v[near][:, None] - v[edge], axis=2)
    to = np.arange(len(v))
    to[near] = np.where(far.min(1) < .1, edge[far.argmin(1)], near)
    f = to[f]
    f = f[(f != np.roll(f, 1, 1)).all(1)]
    out = v.copy()
    out[edge] += .008 * n[edge] + reach
    CORNERS.update(q.tobytes() for p, q in zip(v[edge], out[edge]) if p.tobytes() in CORNERS)
    used, back = np.unique(f, return_inverse=True)
    return out[used], back.reshape(-1, 3), n[used]


def end_ring(v, at, way):
    """Where a surface was cut off straight across a root (its middle, and the way it goes): which points lie on that edge, and its corners in order."""
    i = np.flatnonzero((abs((v - at) @ way) < 1e-3) & (np.linalg.norm(v - at, axis=1) < 9))
    a = unit(np.cross(way, [0, 1., 0]))
    p = np.array([q for q in v[i] if q.tobytes() in CORNERS])
    return i, p[np.argsort(np.arctan2((p - at) @ np.cross(way, a), (p - at) @ a))]


def stump(edge, way, hole=.01):
    """The flat face at the cut end of a cord: its corners in order, the way it looks, and how wide it stays open in the middle, for a canal."""
    mid, k = edge.mean(0), np.arange(len(edge))
    v = np.concatenate([edge, mid + unit(edge - mid) * hole])
    next_ = np.roll(k, -1)
    f = np.concatenate([np.stack([k, next_, k + len(k)], 1), np.stack([next_, next_ + len(k), k + len(k)], 1)])
    if np.cross(edge[1] - edge[0], mid - edge[0]) @ way < 0:
        f = f[:, ::-1]
    return v, f, np.tile(np.asarray(way, float), (len(v), 1))


def joined(body, on, ring):
    """The part of a surface where on(points) is positive, its edge laid onto the ring in which another surface ends (see end_ring), so that both keep
    the same edge as in split(), with no strip of one hidden under the other: such a strip is dark, and shows."""
    v, f, n, line = trim(*body, on(body[0]))
    i, way = np.unique(line), np.roll(ring, -1, 0) - ring
    t = (((v[i][:, None] - ring) * way).sum(-1) / (way * way).sum(-1)).clip(0, 1)
    p = ring + t[..., None] * way
    far = np.linalg.norm(v[i][:, None] - p, axis=-1)
    outer = far.min(1) < .5                                                  # not the edge of a hollow within
    v[i[outer]] = p[outer, far[outer].argmin(1)]
    v[i[outer][np.linalg.norm(v[i[outer]][:, None] - ring, axis=-1).argmin(0)]] = ring
    CORNERS.update(q.tobytes() for q in ring)
    return v, f, n


def without_crumbs(v, f, n, share=.05):
    """A surface without the loose bits that hold less than such a share of its points."""
    piece = np.arange(len(v))
    while True:
        low, new = piece[f].min(1), piece.copy()
        for k in range(3):
            np.minimum.at(new, f[:, k], low)
        new = new[new]
        if (new == piece).all():
            break
        piece = new
    f = f[np.bincount(piece, minlength=len(v))[piece[f[:, 0]]] > share * len(v)]
    used, back = np.unique(f, return_inverse=True)
    return v[used], back.reshape(-1, 3), n[used]


def split(sheet, field):
    """A surface parted along the zero line of a field: the side where it is positive, and the other. Between a few of its points the line is
    drawn straight, and these few stay when each piece is thinned by itself. So both keep the same edge, and no slit opens between them."""
    field = np.where(abs(field) < 1e-4, 1e-4, field)
    one, two = trim(*sheet, field), trim(*sheet, -field)
    if len(one[3]):
        first = one[3].min()                                                 # trim puts the points of the line last, in the same order on both sides
        one[0][first:] = two[0][two[3].min():] = straighten(one[0][first:], one[3] - first)
    return one[:3], two[:3]


def ringed(sheet, field, whole=False):
    """The same surface with a row of points along the zero line of a field, some of which stay: what lies in the dark on one side of it
    does not darken the other. Or, kept whole, its light goes on across the row."""
    (a, f, n), (b, g, m) = split(sheet, field)
    v, f, n = np.concatenate([a, b]), np.concatenate([f, g + len(a)]), np.concatenate([n, m])
    if whole:
        v, first, at = np.unique(v, axis=0, return_index=True, return_inverse=True)
        f, n = at.ravel()[f], n[first]
    return v, f, n


def straighten(p, line):
    """The points of cut lines (pairs of points), moved onto straight pieces between as few corners as hold each line to .02 mm, also once it is bent."""
    p, ways = p.copy(), {}
    for a, b in line.tolist():
        ways.setdefault(a, []).append(b)
        ways.setdefault(b, []).append(a)
    for start in sorted(ways, key=lambda i: len(ways[i])):                   # lines with two ends from one of them, then the rings
        path = [start]
        while ways[path[-1]]:
            path.append(ways[path[-1]].pop())
            ways[path[-1]].remove(path[-2])
        if len(path) < 2:                                                    # part of a ring that is done
            continue
        q, keep, todo = p[path].copy(), {0, len(path) - 1}, [(0, len(path) - 1)]
        while todo:
            i, j = todo.pop()
            if j - i > 1:
                way, off = q[j] - q[i], q[i + 1:j] - q[i]
                far = np.linalg.norm(off - (off @ way / max(way @ way, 1e-9)).clip(0, 1)[:, None] * way, axis=1)
                if far.max() > .02 or way @ way > 1.5 ** 2:
                    k = i + 1 + int(far.argmax()) if far.max() > .02 else (i + j) // 2
                    keep.add(k)
                    todo += [(i, k), (k, j)]
        keep, run = sorted(keep), np.append(0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1)))
        for k in range(3):
            p[path, k] = np.interp(run, run[keep], q[keep, k])
        CORNERS.update(c.tobytes() for c in p[path][keep])
    return p


def stays(v, f):
    """The thinning step leaves a point alone where `second` jumps to a neighbour by more than its --tint (build.env): here from each corner to one
    of its neighbours. Below 0 it means nothing else."""
    t = np.where([c.tobytes() in CORNERS for c in v], -1., -2.)
    a, b = np.concatenate([f[:, k] for k in ([0, 1], [1, 2], [2, 0], [1, 0], [2, 1], [0, 2])]).T
    next_to = (t[a] == -1) & (t[b] == -2)
    t[b[next_to][np.unique(a[next_to], return_index=True)[1]]] = -3
    return t


def share(sheet, mine, lap=0.0, dip=.2):
    """The part of a sheet where mine(points) is positive. With a lap it reaches so many mm past that border and dips there, by more than
    thinning can move it: the neighbour's edge covers it, and no slit shows between the two. A flat cut face need not dip: both sheets show the same picture."""
    v, f, n = trim(*sheet, mine(sheet[0]) + lap)[:3]
    return (v - dip * n * smooth(-mine(v), 0, .4)[:, None] if lap else v), f, n


def halves(body, field, sheet, every, front=None):
    """Both halves of a closed body: ((points, triangles, normals) of its own skin, the same of its cut face) for the back and the front.
    All four keep the same edge, as in split()."""
    v, f, n = body
    out, edge = [], None
    for side, sheet in ((1, sheet), (-1, front or sheet)):
        a, b, c, line = trim(v, f, n, side * (v[:, 1] - sheet(v[:, 0], v[:, 2])))
        first = line.min()                                                   # trim puts the points of the line last, in the same order on both sides
        own = a[first:].copy()
        own[:, 1] = sheet(own[:, 0], own[:, 2])
        if edge is None or len(own) != len(edge[0]) or abs(own - edge[0]).max() > 1e-3:
            edge = own, straighten(own, line - first)
        a[first:] = edge[1]
        out.append((lifted(a, b, c, slice(first, None)), lid(edge[1], line - first, field, side, sheet, every)))
    return out


def filled(mask, r):
    """How much of the small block round every point of a grid is taken, 0 to 1; it reaches r steps each way."""
    a = mask.astype(np.float32)
    for k in range(3):
        s = np.cumsum(np.pad(np.moveaxis(a, k, 0), [(r + 1, r), (0, 0), (0, 0)]), 0)
        a = np.moveaxis((s[2 * r + 1:] - s[:-2 * r - 1]) / (2 * r + 1), 0, k)
    return a


def follow(v, spots, runs):
    """For every point the way the paths beside it run, given at some spots; where two meet, one goes over into the other."""
    out = []
    for q in np.array_split(v, max(1, len(v) * len(spots) // 20_000_000)):
        d = np.sqrt(((q[:, None] - spots[None]) ** 2).sum(-1))
        w = np.exp((d.min(1, keepdims=True) - d) / .9) @ runs
        out.append(w / np.linalg.norm(w, axis=1, keepdims=True).clip(1e-6))
    return np.concatenate(out)


def chain(x, y, z, points, squash=1.0, k=2.0):
    """A soft body along a line of (x, y, z, radius); squash flattens it from front to back."""
    out = None
    for p, q in zip(points, points[1:]):
        a, b = np.array(p, float), np.array(q, float)
        d = b[:3] - a[:3]
        e = d * [1, 1 / squash ** 2, 1]
        t = np.clip(((x - a[0]) * e[0] + (y - a[1]) * e[1] + (z - a[2]) * e[2]) / (d @ e), 0, 1)
        u = (x - a[0] - t * d[0]) ** 2 + (z - a[2] - t * d[2]) ** 2
        v = (y - a[1] - t * d[1]) ** 2
        r = np.sqrt(u + v / squash ** 2) + 1e-6
        f = (r - (a[3] + (b[3] - a[3]) * t)) * r / (np.sqrt(u + v / squash ** 4) + 1e-6 / squash)     # as good as a distance near the surface
        out = f if out is None else least(out, f, k)
    return out


def branches(paths, box, blend):
    """The distance from a tree of tubes, melted together where they meet. Paths: (points, radii, directions, squash)."""
    a = np.full(box.shape, 5., np.float32)
    for p, r, _, squash in paths:
        r = r.clip(1.15 * box.step)                                          # thinner ones would break up on this grid
        room = r.max() + 2
        i = np.clip(np.floor((p.min(0) - room - box.low) / box.step).astype(int), 0, box.shape - 1)
        j = np.clip(np.ceil((p.max(0) + room - box.low) / box.step).astype(int) + 1, 1, box.shape)
        if (j <= i).any():
            continue
        own = np.full(j - i, 5., np.float32)
        for k in range(len(p) - 1):
            m = max(r[k], r[k + 1]) + 2
            u = np.clip(np.floor((np.minimum(p[k], p[k + 1]) - m - box.low) / box.step).astype(int), i, j) - i
            w = np.clip(np.ceil((np.maximum(p[k], p[k + 1]) + m - box.low) / box.step).astype(int) + 1, i, j) - i
            if (w <= u).any():
                continue
            cut = tuple(slice(*q) for q in zip(u, w))
            x, y, z = box.x[i[0] + u[0]:i[0] + w[0], None, None], box.y[None, i[1] + u[1]:i[1] + w[1], None], box.z[None, None, i[2] + u[2]:i[2] + w[2]]
            own[cut] = np.minimum(own[cut], chain(x, y, z, [(*p[k], r[k]), (*p[k + 1], r[k + 1])], squash))
        cut = tuple(slice(*q) for q in zip(i, j))
        a[cut] = least(a[cut], own, blend)
    return a


def opened(q, box, p, r, squash=1.0):
    """The distance from a tree of vessels, with the end of one of them (the last of its points p, r wide there) cut straight across and hollow, as far as
    its wall stays thick enough for this grid."""
    d = unit(p[-1] - p[-5])
    off = [a - b for a, b in zip(box.xyz, p[-1])]
    past, far = sum(a * b for a, b in zip(off, d)), np.sqrt(sum(a * a for a in off))
    wide = min(.6 * r, r - 2 * box.step / squash)
    back = np.linalg.norm(p - p[-1], axis=1)                                 # the bore follows the vessel for five times its half width
    line = [(*p[np.abs(back - k * r).argmin()], wide if k < 4 else .1 * r) for k in (5, 3.5, 2.4, 1.2, 0)]
    bore = chain(*box.xyz, line + [(*(p[-1] + 3 * r * d), wide)], squash, .05)
    return np.where(far < 3 * r + 1, most(most(q, past, .3 * r), -bore, .15 * r), q)


def settle(ways, room, gap=.35, rounds=300):
    """Move the middle lines of arteries and veins until no vessel runs through one of the other kind, or into what is in its way.
    ways: {kind: [(points, radii, squash)]}, evenly spaced; room: functions of points that give how much space there is, and
    the way to more of it. A move spreads softly along its vessel, so that nothing kinks; branches go along with their stem."""
    P, R, Q, ties, runs, kind_of, n = [], [], [], [], [], [], 0
    for kind in ways:
        first = n
        for i, (p, r, squash) in enumerate(ways[kind]):
            runs.append((n, n + len(p)))
            if i:                                                               # where it leaves an earlier one; the arches of the veins also end on one
                old = np.concatenate(P)[first:]
                for at, e in ((n, p[0]), (n + len(p) - 1, p[-1])):
                    d = np.linalg.norm(old - e, axis=1)
                    if at == n or d.min() < .3:
                        ties.append((at, first + int(d.argmin())))
            P.append(p); R.append(r); Q.append(np.full(len(p), float(squash))); kind_of.append(np.full(len(p), len(runs) and kind == list(ways)[0]))
            n += len(p)
    P, R, Q, one = map(np.concatenate, (P, R, Q, kind_of))
    A, B = np.flatnonzero(one), np.flatnonzero(~one)
    thick = lambda i, way: R[i] * np.sqrt(1 - (1 - Q[i] ** 2) * way[:, 1] ** 2)          # some are flattened from front to back
    inner = np.setdiff1d(np.arange(n), [k for lo, hi in runs for k in (lo, hi - 1)])
    flat = (abs(P[:, 1]) < 1.2) & (R < .9)                                      # the fine ones that lie in the cut stay in it
    move = np.zeros_like(P)
    for k in range(rounds):
        now, push = P + move, np.zeros_like(P)
        if k % 10 == 0:                                                         # the pairs that are near each other
            far = np.linalg.norm(now[A, None].astype(np.float32) - now[None, B].astype(np.float32), axis=2)
            i, j = np.nonzero(far < R[A, None] + R[None, B] + gap + 2)
            i, j = A[i], B[j]
        d = now[i] - now[j]
        far = np.linalg.norm(d, axis=1).clip(1e-3)
        d /= far[:, None]
        lack = thick(i, d) + thick(j, d) + gap - far
        for a, b, way in ((i, j, d), (j, i, -d)):                               # each gives way to the one nearest to it, the thinner one more
            most_ = np.zeros(n)
            np.maximum.at(most_, a, lack)
            m = (lack > 0) & (lack == most_[a])
            push[a[m]] = (lack * R[b] / (R[a] + R[b]))[m, None] * way[m]
        for free in room:
            space, way = free(now)
            push += (thick(np.arange(n), way) - space).clip(0)[:, None] * way
        late = k > rounds * .7
        move = move * (1 if late else .97) + (.8 if late else .6) * push
        move[flat, 1] *= .9
        for _ in range(2 if late else 14):
            move[inner] += (.2 if late else .25) * (move[inner - 1] + move[inner + 1] - 2 * move[inner])
            for lo, hi in runs:
                move[hi - 1] = move[hi - 2]
            for a, b in ties:
                move[a] = move[b]
    out, at = {}, iter(runs)
    for kind in ways:
        out[kind] = [((P + move)[slice(*next(at))], r, squash) for _, r, squash in ways[kind]]
    return out


def fill(line, every):
    """Points and triangles that fill a closed line in a plane."""
    from mathutils import Vector
    from mathutils.geometry import delaunay_2d_cdt
    from walls import ring
    low, high = line.min(0), line.max(0)
    g = np.stack(np.meshgrid(np.arange(low[0], high[0], every), np.arange(low[1], high[1], every * .87), indexing='ij'), -1)
    g[:, ::2, 0] += every / 2
    g = g.reshape(-1, 2)
    g = g[ring(g[:, 0], g[:, 1], line) < -.45 * every]
    q, n = np.concatenate([line, g]), len(line)
    got = delaunay_2d_cdt([Vector(k) for k in q.tolist()], [(i, (i + 1) % n) for i in range(n)], [], 0, 1e-5)
    q, f = np.array([tuple(k) for k in got[0]]), np.array([k for k in got[2] if len(k) == 3])
    m = q[f].mean(1)
    return q, f[ring(m[:, 0], m[:, 1], line) < 0]


def beyond(q):
    """Cells of a grid that nothing closes off from its first corner; q says which are taken."""
    out = np.zeros_like(q)
    out[0] = ~q[0]
    new = out.copy()
    while new.any():
        grown = np.zeros_like(q)
        grown[1:] |= new[:-1]; grown[:-1] |= new[1:]; grown[:, 1:] |= new[:, :-1]; grown[:, :-1] |= new[:, 1:]; grown[..., 1:] |= new[..., :-1]; grown[..., :-1] |= new[..., 1:]
        new = grown & ~q & ~out
        out |= new
    return out
