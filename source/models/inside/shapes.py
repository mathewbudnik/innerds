"""Building blocks for organs that are modelled from measurements: surfaces laid out as grids. Lengths in any unit."""
import numpy as np


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True).clip(1e-12)


def grid(p, wrap=False, flip=False):
    """Triangles over a grid of points p[row, column, xyz]. `wrap` joins the last column to the first."""
    rows, cols = p.shape[:2]
    i = np.arange(rows * cols).reshape(rows, cols)
    j = np.roll(i, -1, 1) if wrap else i[:, 1:]
    i = i if wrap else i[:, :-1]
    a, b, c, d = i[:-1].ravel(), j[:-1].ravel(), j[1:].ravel(), i[1:].ravel()
    f = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    return p.reshape(-1, 3), f[:, ::-1] if flip else f


def join(*pieces):
    """Several (points, triangles) as one."""
    at, vs, fs = 0, [], []
    for v, f in pieces:
        vs.append(v); fs.append(f + at); at += len(v)
    return np.concatenate(vs), np.concatenate(fs)


def solid(p):
    """A closed body from a grid whose rows run round it: p[row, around, xyz]; both ends are closed with a fan."""
    v, f = grid(p, wrap=True)
    n = p.shape[1]
    ends = np.stack([p[0].mean(0), p[-1].mean(0)])
    first, last, k = np.arange(n), np.arange(n) + (p.shape[0] - 1) * n, len(v)
    f = np.concatenate([f, np.stack([np.roll(first, -1), first, np.full(n, k)], 1), np.stack([last, np.roll(last, -1), np.full(n, k + 1)], 1)])
    return np.concatenate([v, ends]), f


def smooth_path(points, n):
    """n points evenly spaced along a smooth curve through some points (Catmull-Rom)."""
    q = np.asarray(points, float)
    q = np.concatenate([[2 * q[0] - q[1]], q, [2 * q[-1] - q[-2]]])
    t = np.linspace(0, 1, 40)[:, None]
    fine = np.concatenate([.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3) for a, b, c, d in zip(q, q[1:], q[2:], q[3:])])
    way = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(fine, axis=0), axis=1))])
    keep = np.concatenate([[True], np.diff(way) > 0])
    at = np.linspace(0, way[-1], n)
    return np.stack([np.interp(at, way[keep], fine[keep, k]) for k in range(3)], 1)


def along(path):
    return unit(np.gradient(path, axis=0))


def tube(path, radius, sides=12):
    """A round tube along a path; radius is one number or one for every point."""
    path = np.asarray(path, float)
    t = along(path)
    side = np.cross(t[0], [0, 0, 1] if abs(t[0][2]) < .9 else [1, 0, 0])
    sides_at = []
    for d in t:  # carry the side along without twisting
        side = unit(side - d * (side @ d))
        sides_at.append(side)
    s = np.array(sides_at)
    b = np.cross(t, s)
    a = np.arange(sides) / sides * 2 * np.pi
    r = np.broadcast_to(radius, len(path))[:, None, None]
    return solid(path[:, None] + r * (np.cos(a)[None, :, None] * s[:, None] + np.sin(a)[None, :, None] * b[:, None]))


def strap(path, up, width, thick, sides=28, power=2.6, hug=1e6):
    """A flat strap along a path. `up` is the way its flat side faces, at every point; width and thick are full sizes.
    `hug` is the radius of a ball under the strap that it bends round from side to side, for each point of the path.
    Gives back points, triangles, for each point how far along it lies (0 to 1), and which way the strap runs there."""
    path = np.asarray(path, float)
    t = along(path)
    up = unit(up - t * np.einsum('ij,ij->i', up, t)[:, None])
    across = np.cross(up, t)
    a = np.arange(sides) / sides * 2 * np.pi
    x, y = (np.sign(g) * abs(g) ** (2 / power) for g in (np.cos(a), np.sin(a)))
    w, h = np.broadcast_to(width, len(path))[:, None, None] / 2, np.broadcast_to(thick, len(path))[:, None, None] / 2
    R = np.broadcast_to(hug, len(path))[:, None, None]
    turn, out = w * x[None, :, None] / R, R + h * y[None, :, None]
    v, f = solid(path[:, None] + out * np.sin(turn) * across[:, None] + (out * np.cos(turn) - R) * up[:, None])
    k = np.arange(sides // 2)  # close the ends from edge to edge: a fan from the middle would not follow the bend
    p, q, r, s = k, k + 1, sides - k - 1, (sides - k) % sides
    cap = np.concatenate([np.stack([p, q, r], 1), np.stack([p, r, s], 1)])
    cap = cap[(cap[:, 0] != cap[:, 1]) & (cap[:, 1] != cap[:, 2]) & (cap[:, 2] != cap[:, 0])]
    v, f = v[:-2], np.concatenate([f[:-2 * sides], cap[:, ::-1], cap + (len(path) - 1) * sides])
    return v, f, np.repeat(np.linspace(0, 1, len(path)), sides), np.repeat(t, sides, 0)


def polar(rows, cols):
    """Triangles over a grid laid out in rings: point row * cols + column, and one in the middle, rows * cols."""
    i = np.arange(rows * cols).reshape(rows, cols)
    j = np.roll(i, -1, 1)
    a, b, c, d = i[:-1].ravel(), j[:-1].ravel(), j[1:].ravel(), i[1:].ravel()
    return np.concatenate([np.stack([a, d, c], 1), np.stack([a, c, b], 1), np.stack([np.full(cols, rows * cols), i[0], j[0]], 1)])


def normals(p, f):
    n = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
    return unit(np.stack([np.bincount(f.ravel(), weights=np.repeat(n[:, k], 3), minlength=len(p)) for k in range(3)], 1))


def layer(f, front, back, **more):
    """A closed body between two surfaces that share their triangles, with a wall along every edge of the patch. `more`
    holds numbers for each point of the shared grid. Gives back a dict: v, f, normal, and `more` for both surfaces.
    The normals come from the whole surfaces, so that a patch meets its neighbours without a seam."""
    whole = more.pop('whole', f)
    nf, nb = normals(front, whole), -normals(back, whole)
    used, g = np.unique(f, return_inverse=True)
    g, n = g.reshape(-1, 3), len(used)
    e = np.concatenate([g[:, [0, 1]], g[:, [1, 2]], g[:, [2, 0]]])
    key = lambda e: e[:, 0].astype(np.int64) * n + e[:, 1]
    a, b = e[~np.isin(key(e), key(e[:, ::-1]))].T
    faces = np.concatenate([g, g[:, ::-1] + n, np.stack([b, a, a + n], 1), np.stack([b, a + n, b + n], 1)])
    v, normal = np.concatenate([front[used], back[used]]), np.concatenate([nf[used], nb[used]])
    p, q, r = v[faces[:, 0]], v[faces[:, 1]], v[faces[:, 2]]
    if np.einsum('ij,ij->', p - v.mean(0), np.cross(q - v.mean(0), r - v.mean(0))) < 0:
        faces, normal = faces[:, ::-1], -normal
    return {'v': v, 'f': faces, 'normal': normal, **{k: np.concatenate([x[used], x[used]]) for k, x in more.items()}}
