"""Building blocks for the shapes in this folder: fields on a grid, surfaces from them, clean cuts, tubes. Millimetres.
Runs in the system's python3 (numpy, scipy). trim, split and stays are the kidney's (models/inside/kidney/parts.py)."""
import numpy as np
from scipy import ndimage
from scipy.spatial import Delaunay, cKDTree
from frame import smooth, unit  # noqa: F401

CORES = 3


def least(a, b, k):
    """The smaller of two fields, one going over into the other within k."""
    h = np.clip(.5 + .5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)


most = lambda a, b, k: -least(-a, -b, k)


def noise(x, y, z, size, seed=0):
    """Soft random bumps, -1 to 1, about `size` mm across."""
    table = np.random.default_rng(seed).uniform(-1, 1, 4096).astype(np.float32)
    p = [np.asarray(q, np.float32) / size + 100 for q in (x, y, z)]
    i = [np.floor(q).astype(np.int32) for q in p]
    t = [(lambda f: f * f * (3 - 2 * f))(q - k) for q, k in zip(p, i)]
    out = 0
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                w = (t[0] if a else 1 - t[0]) * (t[1] if b else 1 - t[1]) * (t[2] if c else 1 - t[2])
                out = out + w * table[((i[0] + a) * 73 + (i[1] + b) * 1181 + (i[2] + c) * 2459) & 4095]
    return out


def cells(x, y, z, size, seed=5):
    """Rounded cells, like a heap of soap bubbles: how far (mm) the nearest and the second nearest middle are."""
    rng = np.random.default_rng(seed)
    table = rng.uniform(.12, .88, (4096, 3)).astype(np.float32)
    p = [np.asarray(q, np.float32) / size + 200 for q in np.broadcast_arrays(x, y, z)]
    i = [np.floor(q).astype(np.int32) for q in p]
    first, second = np.full(p[0].shape, 9, np.float32), np.full(p[0].shape, 9, np.float32)
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            for c in (-1, 0, 1):
                t = table[((i[0] + a) * 73 + (i[1] + b) * 1181 + (i[2] + c) * 2459) & 4095]
                d = (i[0] + a + t[..., 0] - p[0]) ** 2 + (i[1] + b + t[..., 1] - p[1]) ** 2 + (i[2] + c + t[..., 2] - p[2]) ** 2
                near = d < first
                second = np.where(near, first, np.minimum(second, d))
                first = np.where(near, d, first)
    return np.sqrt(first) * size, np.sqrt(second) * size


# ------------------------------------------------------------------ fields and their surfaces
class Box:
    """A grid of points, `step` mm apart, that holds fields: negative inside a body, positive outside."""
    def __init__(self, low, high, step):
        self.step = step
        self.first = np.floor(np.array(low) / step).astype(int)
        self.shape = tuple(np.ceil(np.array(high) / step).astype(int) - self.first + 1)
        self.low = self.first * step
        self.x, self.y, self.z = (((np.arange(n) + k) * step).astype(np.float32) for n, k in zip(self.shape, self.first))
        self.xyz = self.x[:, None, None], self.y[None, :, None], self.z[None, None]

    def points(self, mask=None):
        """The grid's points, or those where a mask holds."""
        i = np.stack(np.indices(self.shape), -1).reshape(-1, 3) if mask is None else np.argwhere(mask)
        return (i * self.step + self.low).astype(np.float32)

    def at(self, a, p):
        q = ((np.asarray(p, float) - self.low) / self.step).T
        return ndimage.map_coordinates(np.broadcast_to(a, self.shape), q, order=1, mode='nearest')

    def slope(self, a, v, h=.75):
        h = self.step * h
        return unit(np.stack([self.at(a, v + h * e) - self.at(a, v - h * e) for e in np.eye(3)], 1))

    def soften(self, a, mm):
        return ndimage.gaussian_filter(a, mm / self.step, mode='nearest')

    def distance(self, a, reach=1e3):
        """A field made even: how far (mm) it is to where `a` is 0, but no more than `reach`."""
        a = np.broadcast_to(a, self.shape)
        v, _, n = self.surface(a)
        near = np.zeros(self.shape, bool)                                    # the cells of the surface, and those within reach of them
        near[tuple(np.clip(np.round((v - self.low) / self.step).astype(int), 0, np.array(self.shape) - 1).T)] = True
        near = ndimage.maximum_filter(near, 2 * int(np.ceil(min(reach / self.step, max(self.shape)))) + 1)
        q = self.points(near)
        d, i = cKDTree(v).query(q, workers=CORES)
        flat = np.abs(np.einsum('ij,ij->i', q - v[i], n[i]))                 # beside the surface: from the flat piece there, not from its nearest point
        out = np.full(self.shape, reach, np.float32)
        out[near] = np.minimum(flat + (d - flat) * smooth(d, self.step, 3 * self.step), reach)
        return np.where(a < 0, -out, out)

    def surface(self, a, level=0.0):
        """Points, triangles and the way out at each point, where a field passes a level: one point in every cell that it
        crosses, put on the surface. Bodies that reach the edge of the box are closed there."""
        a = np.pad(np.broadcast_to(a, self.shape).astype(np.float32) - level, 1, constant_values=1e2)
        s, size = a < 0, np.array(a.shape)
        flat = lambda i: i[:, 0] * size[1] * size[2] + i[:, 1] * size[2] + i[:, 2]
        ids, spots, quads = [], [], []
        for k in range(3):
            e, u, w = np.eye(3, dtype=int)[[k, (k + 1) % 3, (k + 2) % 3]]
            lo, hi = (tuple(slice(p, n - 1 + p) if m == k else slice(None) for m, n in enumerate(size)) for p in (0, 1))
            i = np.argwhere(s[lo] != s[hi])
            one, two = a[tuple(i.T)], a[tuple((i + e).T)]
            p = i + (one / (one - two))[:, None] * e
            four = [flat(i - u - w), flat(i - w), flat(i), flat(i - u)]
            ids += four
            spots += [p] * 4
            q = np.stack(four, 1)
            quads.append(np.where((one < 0)[:, None], q, q[:, ::-1]))
        name, back = np.unique(np.concatenate(ids), return_inverse=True)
        p, count = np.concatenate(spots), np.bincount(back)
        v = np.stack([np.bincount(back, p[:, k]) / count for k in range(3)], 1)
        cell = np.stack(np.unravel_index(name, a.shape), 1)
        value = lambda q: ndimage.map_coordinates(a, q.T, order=1, mode='nearest')
        for _ in range(2):                                                   # onto the surface, but never out of its own cell
            g = np.stack([value(v + .5 * e) - value(v - .5 * e) for e in np.eye(3)], 1)
            v = np.clip(v - (value(v) / (g * g).sum(1).clip(1e-3))[:, None] * g, cell, cell + 1)
        q = np.searchsorted(name, np.concatenate(quads))
        short = np.linalg.norm(v[q[:, 0]] - v[q[:, 2]], axis=1) < np.linalg.norm(v[q[:, 1]] - v[q[:, 3]], axis=1)
        f = np.concatenate([q[short][:, [0, 1, 2]], q[short][:, [0, 2, 3]], q[~short][:, [0, 1, 3]], q[~short][:, [1, 2, 3]]])
        v = (v - 1 + self.first) * self.step
        return v, f, self.slope(np.broadcast_to(a[1:-1, 1:-1, 1:-1], self.shape), v)


def path_field(box, path, radius, reach=3.0):
    """How far every point of a box is from a round tube along a path (with one radius or one for each of its points)."""
    way = np.append(0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1)))
    at = np.linspace(0, way[-1], max(2, int(way[-1] / (.35 * box.step))))
    p = np.stack([np.interp(at, way, path[:, k]) for k in range(3)], 1)
    r = np.interp(at, way, np.broadcast_to(radius, len(path)))
    out = np.full(box.shape, reach, np.float32)
    lo = np.clip(np.floor((p.min(0) - r.max() - reach - box.low) / box.step).astype(int), 0, box.shape)
    hi = np.clip(np.ceil((p.max(0) + r.max() + reach - box.low) / box.step).astype(int) + 1, 0, box.shape)
    if (hi <= lo).any():
        return out
    cut = tuple(slice(*q) for q in zip(lo, hi))
    q = (np.stack(np.indices(hi - lo), -1).reshape(-1, 3) + lo) * box.step + box.low
    d, i = cKDTree(p).query(q, distance_upper_bound=r.max() + reach, workers=CORES)
    out[cut] = np.where(np.isfinite(d), d - r[np.minimum(i, len(r) - 1)], reach).clip(None, reach).reshape(hi - lo)
    return out


def mesh_field(v, f, box, reach=1e9, every=.6):
    """How far every point of a box is from a closed surface, negative inside (from points spread over its triangles).
    Only what lies within `reach` of the box is looked at; farther away the field is +reach."""
    a, b, c = (v[f[:, k]] for k in range(3))
    n = np.cross(b - a, c - a)
    if np.einsum('ij,ij->', a - v.mean(0), n) < 0:
        n = -n
    high = np.array([box.x[-1], box.y[-1], box.z[-1]])
    near = ((np.maximum(np.maximum(a, b), c) > box.low - reach) & (np.minimum(np.minimum(a, b), c) < high + reach)).all(1)
    a, b, c, n = a[near], b[near], c[near], n[near]
    area = np.linalg.norm(n, axis=1) / 2
    count = np.maximum(1, np.ceil(area / every ** 2 * 1.6)).astype(int)
    t = np.repeat(np.arange(len(a)), count)
    rng = np.random.default_rng(1)
    r, s = np.sqrt(rng.random(len(t))), rng.random(len(t))
    p = a[t] * (1 - r)[:, None] + b[t] * (r * (1 - s))[:, None] + c[t] * (r * s)[:, None]
    n = unit(n)[t]
    q = box.points()
    d, i = cKDTree(p).query(q, k=6, distance_upper_bound=reach, workers=CORES)
    i = np.minimum(i, len(p) - 1)
    w = np.where(np.isfinite(d), 1 / (d ** 2 + (.4 * every) ** 2), 0)
    flat = np.einsum('ijk,ijk,ij->i', q[:, None] - p[i], n[i], w) / w.sum(1).clip(1e-9)      # beside the surface: how far it is from the flat pieces near by
    first = np.where(np.isfinite(d[:, 0]), d[:, 0], reach)
    out = np.where(np.isfinite(d[:, 0]), flat + (np.sign(flat) * first - flat) * smooth(first, every, 2.2 * every), reach)
    return out.astype(np.float32).reshape(box.shape)


# ------------------------------------------------------------------ cuts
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


def lid(line, field, e1, e2, every):
    """The flat face that closes a body where a plane went through it, from the pairs of points on the cut line. It looks along
    e1 x e2. `field(points)` is negative inside the body."""
    e1, e2 = unit(e1), unit(e2)
    e3 = np.cross(e1, e2)
    flat = line.reshape(-1, 3)
    h = np.median(flat @ e3)
    q = np.stack([flat @ e1, flat @ e2], 1)
    key, at = np.unique(q.round(4), axis=0, return_inverse=True)
    at = at.reshape(-1, 2)
    at = at[at[:, 0] != at[:, 1]]
    on = lambda q: q[:, :1] * e1 + q[:, 1:] * e2 + h * e3
    low, high = key.min(0), key.max(0)
    g = np.stack(np.meshgrid(np.arange(low[0], high[0], every), np.arange(low[1], high[1], every * .87), indexing='ij'), -1)
    g[:, ::2, 0] += every / 2
    g = g.reshape(-1, 2)
    edge = np.linalg.norm(key[at[:, 0]] - key[at[:, 1]], axis=1)
    near = cKDTree(np.concatenate([key, (key[at[:, 0]] + key[at[:, 1]]) / 2]))
    g = g[(field(on(g)) < 0) & (near.query(g)[0] > max(.45 * every, .75 * np.percentile(edge, 98)))]
    p = np.concatenate([key, g])
    f = Delaunay(p).simplices
    c = p[f].mean(1)
    a = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
    f = np.where((a < 0)[:, None], f[:, ::-1], f)
    sides = np.max([field(on((p[f[:, k]] + p[f[:, k - 1]]) / 2)) for k in range(3)], 0)
    f = f[(field(on(c)) < 0) & (sides < .5 * every) & (abs(a) > 1e-7)]
    used, back = np.unique(f, return_inverse=True)
    return on(p)[used], back.reshape(-1, 3), np.repeat(e3[None], len(used), 0)


CORNERS = set()                                                              # the points of a shared edge that stay where they are: see split() and stays()


def straighten(line_points, line, off=.04):
    """The points of cut lines, drawn straight between as few corners as hold them to `off` mm. The corners go into CORNERS."""
    p, ways = line_points.copy(), {}
    for a, b in line.tolist():
        ways.setdefault(a, []).append(b)
        ways.setdefault(b, []).append(a)
    for start in sorted(ways, key=lambda i: len(ways[i])):                   # lines with two ends from one of them, then the rings
        path = [start]
        while ways[path[-1]]:
            path.append(ways[path[-1]].pop())
            ways[path[-1]].remove(path[-2])
        if len(path) < 2:
            continue
        q, keep, todo = p[path].copy(), {0, len(path) - 1}, [(0, len(path) - 1)]
        while todo:
            i, j = todo.pop()
            if j - i > 1:
                way, away = q[j] - q[i], q[i + 1:j] - q[i]
                far = np.linalg.norm(away - (away @ way / max(way @ way, 1e-9)).clip(0, 1)[:, None] * way, axis=1)
                if far.max() > off:
                    k = i + 1 + int(far.argmax())
                    keep.add(k)
                    todo += [(i, k), (k, j)]
        keep, run = sorted(keep), np.append(0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1)))
        for k in range(3):
            p[path, k] = np.interp(run, run[keep], q[keep, k])
        CORNERS.update(c.tobytes() for c in p[path][keep])
    return p


def split(sheet, field, off=.04):
    """A surface parted along the zero line of a field (numbers, or a function of points): the side where it is positive, and the other. Both keep the same edge,
    also after each has been thinned by itself, so that no slit opens between them."""
    field = field(sheet[0]) if callable(field) else field
    field = np.where(abs(field) < 1e-4, 1e-4, field)
    one, two = trim(*sheet, field), trim(*sheet, -field)
    if len(one[3]):
        first = one[3].min()                                                 # trim puts the points of the line last, in the same order on both sides
        one[0][first:] = two[0][two[3].min():] = straighten(one[0][first:], one[3] - first, off)
    return one[:3], two[:3]


def stays(v, f):
    """The thinning step leaves a point alone where `second` jumps to a neighbour by more than its --tint (build.env): here from each
    corner to one of its neighbours. Below 0 it means nothing else."""
    t = np.where([c.tobytes() in CORNERS for c in v], -1., -2.)
    a, b = np.concatenate([f[:, k] for k in ([0, 1], [1, 2], [2, 0], [1, 0], [2, 1], [0, 2])]).T
    next_to = (t[a] == -1) & (t[b] == -2)
    t[b[next_to][np.unique(a[next_to], return_index=True)[1]]] = -3
    return t


LIP = .015                                                                   # mm: how far each half of a closed body goes beyond its cut


def lipped(points, normals, across, lip=LIP):
    """The points of a cut moved a hair across it, along the surface. Two halves that overlap show no crack while they are closed; halves that only touch do, since every part of the file is rounded by itself."""
    n = unit(normals)
    return moved(points, lip * unit(across - (n @ across)[:, None] * n))


def moved(points, way):
    """Points of a shared edge moved; those that are held stay held."""
    there = (points + way).astype(points.dtype)
    CORNERS.update(t.tobytes() for t, p in zip(there, points) if p.tobytes() in CORNERS)
    return there


def halves(body, field, o, e1, e2, every, off=.04, lip=LIP, tuck=0):
    """A closed body cut by the plane through o that e1 and e2 span: ((its own skin, its cut face) on the side e1 x e2 points to,
    the same for the other side). Each is points, triangles, normals; the face has the corners of the skin's edge, `tuck` mm below it."""
    e3 = np.cross(unit(e1), unit(e2))
    keep = (body[0] - o) @ e3
    keep = np.where(abs(keep) < 1e-4, 1e-4, keep)
    out = []
    for (v, f, n, line), side in ((trim(*body, keep), -1), (trim(*body, -keep), 1)):
        first = line.min()                                                   # trim puts the points of the line last, in the same order on both sides
        q = straighten(v[first:], line - first, off)
        q = moved(q, -((q - o) @ e3)[:, None] * e3)
        v[first:] = lipped(q, n[first:], side * e3, lip)
        face = lid(q[line - first], field, *((e1, e2) if side > 0 else (e2, e1)), every)
        far, at = cKDTree(q).query(face[0])                                  # its edge takes the very points of the cut, so that the same ones are held
        at, below = at[far < 2e-3], n[first:] - (n[first:] @ e3)[:, None] * e3
        face[0][far < 2e-3] = moved(q[at], -tuck * unit(below[at]))
        out.append(((v, f, n), face))
    return out


def pieces(v, f):
    """Which connected piece each point belongs to, numbered from 0."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    e = np.concatenate([f[:, :2], f[:, 1:]])
    return connected_components(coo_matrix((np.ones(len(e)), e.T), (len(v), len(v))), directed=False)[1]


def without_crumbs(v, f, n, least_mm3=1.0):
    name = pieces(v, f)
    size = np.bincount(name[f[:, 0]], np.einsum('ij,ij->i', v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])) / 6, name.max() + 1)
    f = f[abs(size[name[f[:, 0]]]) > least_mm3]
    used, back = np.unique(f, return_inverse=True)
    return v[used], back.reshape(-1, 3), n[used]


# ------------------------------------------------------------------ tubes and sheets laid out as grids
def curve(points, n=None, step=None):
    """Points evenly spaced along a smooth curve through some points (Catmull-Rom). Further columns, such as radii, are carried along."""
    q = np.asarray(points, float)
    q = np.concatenate([[2 * q[0] - q[1]], q, [2 * q[-1] - q[-2]]])
    t = np.linspace(0, 1, 60)[:, None]
    fine = np.concatenate([.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3) for a, b, c, d in zip(q, q[1:], q[2:], q[3:])])
    way = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(fine[:, :3], axis=0), axis=1))])
    keep = np.concatenate([[True], np.diff(way) > 0])
    at = np.linspace(0, way[-1], n or max(4, int(round(way[-1] / step)) + 1))
    return np.stack([np.interp(at, way[keep], fine[keep, k]) for k in range(q.shape[1])], 1)


length = lambda p: float(np.linalg.norm(np.diff(p[:, :3], axis=0), axis=1).sum())
along = lambda p: unit(np.gradient(p[:, :3], axis=0))


def carried(path, first=None):
    """Two directions across a path at each of its points, carried along without twisting."""
    t = along(path)
    s = np.asarray(first if first is not None else [0, 0, 1] if abs(t[0][2]) < .9 else [1, 0, 0], float)
    out = []
    for d in t:
        s = unit(s - d * (s @ d))
        out.append(s)
    out = np.array(out)
    return out, np.cross(t, out)


def normals(p, f):
    n = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
    return unit(np.stack([np.bincount(f.ravel(), weights=np.repeat(n[:, k], 3), minlength=len(p)) for k in range(3)], 1))


def skin(g, ends=True):
    """A closed body from a grid of points g[row, around, xyz], whose rows run round it: points, triangles, normals, and for every point
    (how far along, how far round), 0 to 1. The last column repeats the first, so that a picture meets itself there."""
    rows, cols = g.shape[:2]
    p = np.concatenate([g, g[:, :1]], 1)
    i = np.arange(rows * (cols + 1)).reshape(rows, cols + 1)
    a, b, c, d = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()
    f = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    v, uv = p.reshape(-1, 3), np.stack(np.meshgrid(np.linspace(0, 1, rows), np.linspace(0, 1, cols + 1), indexing='ij'), -1).reshape(-1, 2)
    same = np.arange(len(v)).reshape(rows, cols + 1)
    same[:, -1] = same[:, 0]
    n = normals(v, same.ravel()[f])[same.ravel()]
    if ends:
        k = len(v)
        v = np.concatenate([v, g[0].mean(0)[None], g[-1].mean(0)[None]])
        uv = np.concatenate([uv, [[0, .5], [1, .5]]])
        j = np.arange(cols)
        f = np.concatenate([f, np.stack([i[0, j + 1], i[0, j], np.full(cols, k)], 1), np.stack([i[-1, j], i[-1, j + 1], np.full(cols, k + 1)], 1)])
        n = np.concatenate([n, unit(g[0].mean(0) - g[1].mean(0))[None], unit(g[-1].mean(0) - g[-2].mean(0))[None]])
    q = v[f]
    if np.einsum('ij,ij->', q[:, 0] - v.mean(0), np.cross(q[:, 1] - v.mean(0), q[:, 2] - v.mean(0))) < 0:
        f, n = f[:, ::-1], np.concatenate([-n[:rows * (cols + 1)], n[rows * (cols + 1):]])
    return v, f, n, uv


def tube(path, radius, sides=8, cap=None, first=None):
    """A round tube along a path: points, triangles, normals, (along, round). cap: 'round' draws both ends in to a dome,
    'open' cuts the far end across, so that it shows its hollow."""
    path = np.asarray(path, float)[:, :3]
    r = np.broadcast_to(np.asarray(radius, float), len(path)).copy()
    if cap == 'round':                                                       # three more rings at each end
        t, a = along(path), np.radians([80, 55, 28])
        path = np.concatenate([path[0] - t[0] * r[0] * np.sin(a)[:, None], path, path[-1] + t[-1] * r[-1] * np.sin(a[::-1])[:, None]])
        r = np.concatenate([r[0] * np.cos(a), r, r[-1] * np.cos(a[::-1])])
    s, b = carried(path, first)
    if cap == 'open':
        path = np.concatenate([path, path[-1] + along(path)[-1] * r[-1] * np.array([[.12], [.12], [0], [-1.8]])])
        r = np.concatenate([r, r[-1] * np.array([.90, .68, .58, .52])])
        s, b = (np.concatenate([x, np.repeat(x[-1:], 4, 0)]) for x in (s, b))
    a = np.arange(sides) / sides * 2 * np.pi
    return skin(path[:, None] + r[:, None, None] * (np.cos(a)[None, :, None] * s[:, None] + np.sin(a)[None, :, None] * b[:, None]))


def join(*bodies):
    """Several (points, triangles, ...) as one."""
    at, out = 0, []
    for b in bodies:
        out.append([b[0], b[1] + at, *b[2:]])
        at += len(b[0])
    return [np.concatenate(x) for x in zip(*out)]


# ------------------------------------------------------------------ what a section hands on
class Kit:
    """Collects the shapes of one section and writes them for parts.py."""
    def __init__(self):
        self.items = []

    def put(self, part, name, group, tissue, v, f, n=None, uv=None, second=None, fibre=None):
        assert len(f), f'{part} ({tissue}) is empty'
        assert np.isfinite(v).all(), f'{part} ({tissue}) has points nowhere'
        if n is not None:                                                    # light and tapping both go wrong where a triangle faces one way and its light the other
            c = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
            against, area = (np.linalg.norm(c[m], axis=1).sum() / 2 for m in (np.einsum('ij,ij->i', c, n[f].sum(1)) < 0, slice(None)))
            assert against < max(5, .03 * area), f'{part} ({tissue}): {against:.0f} of {area:.0f} mm2 face against their light'
        if second is None:
            second = stays(v, f) if CORNERS else None
        self.items.append(dict(part=part, name=name, group=group, tissue=tissue, v=np.asarray(v, float), f=np.asarray(f, np.int64), n=n, uv=uv, second=second, fibre=fibre))

    def save(self, path):
        out = {}
        for i, s in enumerate(self.items):
            for k, x in s.items():
                if x is not None:
                    out[f'{i}:{k}'] = np.asarray(x, np.float32) if k in ('v', 'n', 'uv', 'second', 'fibre') else np.asarray(x)
        np.savez(path, **out)


def load(path):
    got, out = np.load(path), {}
    for key in got.files:
        i, k = key.split(':')
        out.setdefault(int(i), {})[k] = got[key]
    return [{k: str(x) if x.ndim == 0 else x for k, x in out[i].items()} for i in sorted(out)]
