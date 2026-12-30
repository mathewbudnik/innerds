"""Tools for the skin blocks: closed bodies out of a block of numbers with clean flat cut faces, fewer triangles, tubes cut by a plane. Lengths in any unit."""
import os, subprocess
import numpy as np
from numba import njit

HERE = os.path.dirname(os.path.abspath(__file__))
unit = lambda a: a / np.linalg.norm(a, axis=-1, keepdims=True).clip(1e-12)
LEFT, RIGHT, FRONT, BACK, BOTTOM, TOP, INNER = range(7)                     # the faces of a block of numbers, and what lies inside it


@njit(cache=True)
def _march(G):
    """Marching tetrahedra through a block padded with emptiness: where the body reaches the border of the block it is cut off flat, right on the outermost points."""
    nx, ny, nz = G.shape
    ways = np.array([[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]])
    solid = lambda i, j, k: 0 <= i < nx and 0 <= j < ny and 0 <= k < nz and G[i, j, k] < 0
    N = (nx + 2) * (ny + 2) * (nz + 2)
    edge = np.full((N, 8), -1, np.int32)
    ends, tris = [], []
    c, t = np.empty((4, 3), np.int64), np.empty(4, np.int64)
    ins, out = np.empty(4, np.int64), np.empty(4, np.int64)
    for i in range(-1, nx):
        for j in range(-1, ny):
            for k in range(-1, nz):
                n = 0
                for a in range(2):
                    for b in range(2):
                        for d in range(2):
                            n += solid(i + a, j + b, k + d)
                if n == 0 or n == 8:
                    continue
                for w in range(6):
                    c[0, 0], c[0, 1], c[0, 2] = i, j, k
                    for s in range(3):
                        for q in range(3):
                            c[s + 1, q] = c[s, q]
                        c[s + 1, ways[w, s]] += 1
                    ni = no = 0
                    for s in range(4):
                        if solid(c[s, 0], c[s, 1], c[s, 2]):
                            ins[ni] = s; ni += 1
                        else:
                            out[no] = s; no += 1
                    if ni == 0 or no == 0:
                        continue
                    if ni == 1:
                        pairs = [(ins[0], out[0]), (ins[0], out[1]), (ins[0], out[2])]
                    elif no == 1:
                        pairs = [(ins[0], out[0]), (ins[1], out[0]), (ins[2], out[0])]
                    else:
                        pairs = [(ins[0], out[0]), (ins[0], out[1]), (ins[1], out[1]), (ins[1], out[0])]
                    m = np.zeros((4, 3))
                    ids = np.empty(4, np.int64)
                    for q in range(len(pairs)):
                        a, b = pairs[q]
                        lo, hi = min(a, b), max(a, b)
                        way = 0
                        for r in range(3):
                            way = way * 2 + (c[hi, r] - c[lo, r])
                            m[q, r] = (c[a, r] + c[b, r]) / 2
                        node = ((c[lo, 0] + 1) * (ny + 2) + c[lo, 1] + 1) * (nz + 2) + c[lo, 2] + 1
                        if edge[node, way] < 0:
                            edge[node, way] = len(ends)
                            ends.append((c[a, 0], c[a, 1], c[a, 2], c[b, 0], c[b, 1], c[b, 2]))
                        ids[q] = edge[node, way]
                    u, v = m[1] - m[0], m[2] - m[0]
                    nrm = np.array([u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]])
                    aim = np.zeros(3)
                    for s in range(no):
                        for r in range(3):
                            aim[r] += c[out[s], r] / no
                    for s in range(ni):
                        for r in range(3):
                            aim[r] -= c[ins[s], r] / ni
                    good = nrm[0] * aim[0] + nrm[1] * aim[1] + nrm[2] * aim[2] > 0
                    for q in range(1, len(pairs) - 1):
                        tris.append((ids[0], ids[q], ids[q + 1]) if good else (ids[0], ids[q + 1], ids[q]))
    return np.array(ends), np.array(tris)


def march(G, P):
    """The body where G < 0, on a grid of points P[i, j, k, xyz]. Gives back points, triangles, and for each triangle the face of the block it lies on (or INNER)."""
    G = np.asarray(G, np.float64)
    n = np.array(G.shape)
    ends, f = _march(G)
    a, b = ends[:, :3], ends[:, 3:]
    outside = ((b < 0) | (b >= n)).any(1)
    b = np.where(outside[:, None], a, b)
    ga, gb = G[tuple(a.T)], G[tuple(b.T)]
    t = np.where(outside, 0, ga / np.where(ga == gb, 1, ga - gb))
    key = np.where(outside, np.ravel_multi_index(a.T, G.shape), len(ends) + np.arange(len(ends)) + G.size)
    _, first, back = np.unique(key, return_index=True, return_inverse=True)
    a, b, t = a[first], b[first], t[first][:, None]
    f = back.ravel()[f]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]
    v = P[tuple(a.T)] * (1 - t) + P[tuple(b.T)] * t
    on = np.stack([(a[:, 0] == 0) & (b[:, 0] == 0), (a[:, 0] == n[0] - 1) & (b[:, 0] == n[0] - 1), (a[:, 1] == 0) & (b[:, 1] == 0), (a[:, 1] == n[1] - 1) & (b[:, 1] == n[1] - 1),
                   (a[:, 2] == 0) & (b[:, 2] == 0), (a[:, 2] == n[2] - 1) & (b[:, 2] == n[2] - 1)], 1)
    flat = on[f].all(1)
    return v, f, np.where(flat.any(1), flat.argmax(1), INNER)


def normals(v, f):
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    return unit(np.stack([np.bincount(f.ravel(), weights=np.repeat(n[:, k], 3), minlength=len(v)) for k in range(3)], 1))


def part_ways(v, f, face):
    """A point of its own for each face it lies on, so that edges stay sharp. Gives back v, f, normals, and the face of every point."""
    pairs, back = np.unique(np.stack([f.ravel(), np.repeat(face, 3)], 1), axis=0, return_inverse=True)
    f = back.reshape(-1, 3)
    return v[pairs[:, 0]], f, normals(v[pairs[:, 0]], f), pairs[:, 1]


def used(f, *more):
    keep, g = np.unique(f, return_inverse=True)
    return g.reshape(-1, 3), *(None if m is None else m[keep] for m in more)


def thin(v, n, f, error, bend, lock=None, least=0):
    """Fewer triangles, never further than `error` from the old ones; `bend` weighs their normals. Points at one place stay together, so no crack opens at an edge."""
    at = f'{HERE}/tmp/thin-{os.getpid()}'
    v.astype('<f4').tofile(f'{at}.v.bin'); n.astype('<f4').tofile(f'{at}.n.bin'); f.astype('<u4').tofile(f'{at}.f.bin')
    (np.zeros(len(v), np.uint8) if lock is None else lock.astype(np.uint8)).tofile(f'{at}.lock.bin')
    subprocess.run(['node', f'{HERE}/thin.mjs', at, str(error), str(bend), str(int(least))], check=True)
    g = np.fromfile(f'{at}.out.bin', '<u4').reshape(-1, 3).astype(int)
    for end in ('v', 'n', 'f', 'lock', 'out'):
        os.remove(f'{at}.{end}.bin')
    return g


@njit(cache=True)
def _front(p, f, z, who):
    h, w = z.shape
    for k in range(len(f)):
        a, b, d = p[f[k, 0]], p[f[k, 1]], p[f[k, 2]]
        den = (b[0] - a[0]) * (d[1] - a[1]) - (b[1] - a[1]) * (d[0] - a[0])
        if den == 0:
            continue
        for y in range(max(int(np.ceil(min(a[1], b[1], d[1]))), 0), min(int(max(a[1], b[1], d[1])), h - 1) + 1):
            for x in range(max(int(np.ceil(min(a[0], b[0], d[0]))), 0), min(int(max(a[0], b[0], d[0])), w - 1) + 1):
                u, v = ((x - a[0]) * (d[1] - a[1]) - (y - a[1]) * (d[0] - a[0])) / den, ((b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])) / den
                if u >= 0 and v >= 0 and u + v <= 1:
                    deep = a[2] + u * (b[2] - a[2]) + v * (d[2] - a[2])
                    if deep > z[y, x]:
                        z[y, x] = deep; who[y, x] = k


def seen(v, f, share=.035, ways=120, px=640):
    """Which triangles of a body can be seen from outside: at least this share of them, taken over all sides one can look from."""
    k = np.arange(ways) + .5
    up, turn = 1 - 2 * k / ways, k * np.pi * (3 - 5 ** .5)
    show, whole = np.zeros(len(f)), np.zeros(len(f))
    mid, size = (v.min(0) + v.max(0)) / 2, np.linalg.norm(v.max(0) - v.min(0))
    for z0, a in zip(up, turn):
        d = np.array([np.cos(a) * (1 - z0 * z0) ** .5, np.sin(a) * (1 - z0 * z0) ** .5, z0])
        r = unit(np.cross(d, [0, 0, 1.] if abs(z0) < .9 else [1., 0, 0]))
        q = (v - mid) @ np.stack([r, np.cross(d, r), d], 1) * [px / size, px / size, 1] + [px / 2, px / 2, 0]
        z, who = np.full((px, px), -1e9), np.full((px, px), -1)
        _front(q, f, z, who)
        show += np.bincount(who[who >= 0], minlength=len(f))
        c = np.cross(q[f[:, 1], :2] - q[f[:, 0], :2], q[f[:, 2], :2] - q[f[:, 0], :2]) / 2
        whole += c.clip(0)                                                   # how many pixels it would fill if nothing lay in front
    return show > share * whole


# ------------------------------------------------------------------ tubes, and cutting closed bodies with a plane
def smooth_path(points, step=None, n=None, closed=False):
    """Points evenly spaced along a smooth curve through some points."""
    q = np.asarray(points, float)
    q = np.concatenate([[2 * q[0] - q[1]], q, [2 * q[-1] - q[-2]]])
    t = np.linspace(0, 1, 24, endpoint=False)[:, None]
    fine = np.concatenate([.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3) for a, b, c, d in zip(q, q[1:], q[2:], q[3:])] + [q[-2:-1]])
    way = np.append(0, np.cumsum(np.linalg.norm(np.diff(fine, axis=0), axis=1)))
    n = n or max(int(np.ceil(way[-1] / step)) + 1, 3)
    s = np.linspace(0, way[-1], n)
    return np.stack([np.interp(s, way, fine[:, k]) for k in range(q.shape[1])], 1)


def tube(path, radius, sides=6, ball=False):
    """A closed round tube along a path; radius is one number or one for every point. `ball` rounds its ends."""
    path, r = np.asarray(path, float), np.broadcast_to(np.asarray(radius, float), len(path)).copy()
    t = unit(np.gradient(path, axis=0))
    if ball:
        path = np.concatenate([[path[0] - t[0] * r[0] * .75], path, [path[-1] + t[-1] * r[-1] * .75]])
        r, t = np.concatenate([[r[0] * .55], r, [r[-1] * .55]]), np.concatenate([t[:1], t, t[-1:]])
    side, sides_at = np.cross(t[0], [0, 0, 1] if abs(t[0][2]) < .9 else [1, 0, 0]), []
    for d in t:
        side = unit(side - d * (side @ d))
        sides_at.append(side)
    s = np.array(sides_at)
    b = np.cross(t, s)
    a = np.arange(sides) / sides * 2 * np.pi
    ring = path[:, None] + r[:, None, None] * (np.cos(a)[None, :, None] * s[:, None] + np.sin(a)[None, :, None] * b[:, None])
    m = len(path)
    i = np.arange(m * sides).reshape(m, sides)
    j = np.roll(i, -1, 1)
    f = np.concatenate([np.stack([i[:-1], j[:-1], j[1:]], -1).reshape(-1, 3), np.stack([i[:-1], j[1:], i[1:]], -1).reshape(-1, 3),
                        np.stack([j[0], i[0], np.full(sides, m * sides)], 1), np.stack([i[-1], j[-1], np.full(sides, m * sides + 1)], 1)])
    return np.concatenate([ring.reshape(-1, 3), path[:1], path[-1:]]), f


def join(pieces):
    at, vs, fs = 0, [], []
    for v, f in pieces:
        vs.append(v); fs.append(f + at); at += len(v)
    return np.concatenate(vs), np.concatenate(fs)


def _ears(p):
    """Triangles in a ring of points of the plane (indices), whatever its shape."""
    i = list(range(len(p)))
    area = np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])
    if area < 0:
        i = i[::-1]
    turn = lambda a, b, c: (p[b, 0] - p[a, 0]) * (p[c, 1] - p[a, 1]) - (p[b, 1] - p[a, 1]) * (p[c, 0] - p[a, 0])
    out = []
    while len(i) > 3:
        best = None
        for k in range(len(i)):
            a, b, c = i[k - 1], i[k], i[(k + 1) % len(i)]
            if turn(a, b, c) <= 1e-14:
                continue
            rest = [q for q in i if q not in (a, b, c)]
            if any(turn(a, b, q) >= 0 and turn(b, c, q) >= 0 and turn(c, a, q) >= 0 for q in rest):
                continue
            size = turn(a, b, c)
            longest = ((p[a] - p[c]) ** 2).sum()
            if best is None or longest < best[0]:
                best = (longest, k, (a, b, c))
        if best is None:
            i.pop(0)
            continue
        out.append(best[2]); i.pop(best[1])
    out.append(tuple(i))
    return out if area > 0 else [t[::-1] for t in out]


def cut(v, f, axis, at, keep):
    """A closed body cut flat by the plane where the coordinate `axis` is `at`; `keep` is +1 or -1, the side that stays. Gives back (v, f) of the rest of its skin, and (v, f) of the cut face."""
    w = (v[:, axis] - at) * keep
    w = np.where(abs(w) < 1e-7, 1e-7, w)
    if (w > 0).all():
        return (v, f), None
    if (w < 0).all():
        return None, None
    s = w[f] > 0
    whole = f[s.all(1)]
    new, made = {}, []

    def mid(a, b):
        k = (min(a, b), max(a, b))
        if k not in new:
            t = w[a] / (w[a] - w[b])
            new[k] = len(v) + len(made)
            made.append(v[a] * (1 - t) + v[b] * t)
        return new[k]

    more, nxt = [], {}
    for tri, m in zip(f[s.any(1) & ~s.all(1)], s[s.any(1) & ~s.all(1)]):
        k = int(np.argmax(m)) if m.sum() == 1 else int(np.argmin(m))
        a, b, c = tri[k], tri[(k + 1) % 3], tri[(k + 2) % 3]
        if m.sum() == 1:
            p, q = mid(a, b), mid(a, c)
            more.append((a, p, q)); nxt[q] = p
        else:
            p, q = mid(a, b), mid(a, c)
            more += [(p, b, c), (p, c, q)]; nxt[p] = q
    v2 = np.concatenate([v, np.array(made).reshape(-1, 3)])
    v2[len(v):, axis] = at
    caps = []
    plane = [k for k in range(3) if k != axis]
    while nxt:
        a = next(iter(nxt)); ring = []
        while a in nxt:
            ring.append(a); a = nxt.pop(a)
        if len(ring) >= 3:
            p = v2[ring][:, plane]
            caps += [tuple(ring[i] for i in t) for t in _ears(p)]
    g = np.concatenate([whole, np.array(more, int).reshape(-1, 3)])
    skin = used(g, v2)[::-1]
    if not caps:
        return skin, None
    c = np.array(caps)
    n = np.cross(v2[c[:, 1]] - v2[c[:, 0]], v2[c[:, 2]] - v2[c[:, 0]])[:, axis] * keep
    c[n > 0] = c[n > 0][:, ::-1]
    return skin, used(c, v2)[::-1]
