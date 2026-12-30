"""Laying a surface flat in a picture. It is cut into pieces of about a fold's width, each piece is unrolled so that its angles
stay (least squares conformal maps), pieces that come out crumpled are cut again, and all are packed close together."""
import heapq
import numpy as np
from numba import njit
from PIL import Image, ImageDraw
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from mesh import edges

CELL = 4


@njit
def _grow(near, middle, seeds, mine):
    """Which seed each triangle of a set (mine) is nearest to, walking from triangle to triangle; and how far."""
    owner, far = np.full(len(near), -1, np.int64), np.full(len(near), 1e9)
    heap = [(0., np.int64(s), np.int64(k)) for k, s in enumerate(seeds)]
    heapq.heapify(heap)
    while len(heap):
        cost, t, k = heapq.heappop(heap)
        if owner[t] >= 0:
            continue
        owner[t], far[t] = k, cost
        for j in range(3):
            q = near[t, j]
            if q >= 0 and owner[q] < 0 and mine[q]:
                step = ((middle[q, 0] - middle[t, 0]) ** 2 + (middle[q, 1] - middle[t, 1]) ** 2 + (middle[q, 2] - middle[t, 2]) ** 2) ** .5
                heapq.heappush(heap, (cost + step, np.int64(q), np.int64(k)))
    return owner, far


@njit
def _twice(p, f, n):
    """How many points of a small picture are covered by two triangles."""
    full, twice = np.zeros((n, n), np.uint8), 0
    for t in range(len(f)):
        a, b, c = p[f[t, 0]], p[f[t, 1]], p[f[t, 2]]
        den = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if den == 0:
            continue
        for x in range(max(int(min(a[0], b[0], c[0])), 0), min(int(max(a[0], b[0], c[0])) + 1, n)):
            for y in range(max(int(min(a[1], b[1], c[1])), 0), min(int(max(a[1], b[1], c[1])) + 1, n)):
                u, w = ((x - a[0]) * (c[1] - a[1]) - (y - a[1]) * (c[0] - a[0])) / den, ((b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])) / den
                if u > 1e-3 and w > 1e-3 and u + w < 1 - 1e-3:
                    twice += full[x, y]
                    full[x, y] = 1
    return twice


@njit
def _fit(full, mask, start):
    """The first place, row by row, where a shape lies clear of what is there already."""
    H, W = full.shape
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    for y in range(start, H - h + 1):
        for x in range(W - w + 1):
            ok = True
            for k in range(len(ys)):
                if full[y + ys[k], x + xs[k]]:
                    ok = False
                    break
            if ok:
                return y, x
    return -1, -1


def unroll(v, f):
    """Flat places for the points of one piece, about true to size; None where it crumples or stretches too much."""
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    twice = np.linalg.norm(n, axis=1).clip(1e-9)
    a = v[f[:, 1]] - v[f[:, 0]]
    a /= np.linalg.norm(a, axis=1, keepdims=True).clip(1e-12)
    b = np.cross(n / twice[:, None], a)
    q = np.stack([np.einsum('ij,ij->i', v[f[:, k]] - v[f[:, 0]], a) + 1j * np.einsum('ij,ij->i', v[f[:, k]] - v[f[:, 0]], b) for k in range(3)], 1)
    w = np.stack([q[:, 2] - q[:, 1], q[:, 0] - q[:, 2], q[:, 1] - q[:, 0]], 1) / np.sqrt(twice)[:, None]
    m = coo_matrix((w.ravel(), (np.repeat(np.arange(len(f)), 3), f.ravel())), shape=(len(f), len(v))).tocsc()
    i = np.linalg.norm(v - v.mean(0), axis=1).argmax()
    j = np.linalg.norm(v - v[i], axis=1).argmax()
    held, free = np.array([i, j]), np.setdiff1d(np.arange(len(v)), [i, j])
    p = np.zeros(len(v), complex)
    p[j] = np.linalg.norm(v[i] - v[j])
    if len(free):
        A = m[:, free]
        p[free] = spsolve((A.conj().T @ A).tocsc(), -(A.conj().T @ (m[:, held] @ p[held])))
    p = np.stack([p.real, p.imag], 1)
    d, e = p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]]
    area = d[:, 0] * e[:, 1] - d[:, 1] * e[:, 0]
    if len(f) == 1:
        return np.nan_to_num(p)
    if not np.isfinite(p).all() or (area <= 0).any() and (area >= 0).any():
        return None
    p *= np.sqrt(twice.sum() / abs(area.sum()))
    ratio = area / twice * twice.sum() / area.sum()
    order = np.argsort(ratio)
    share = np.cumsum(twice[order]) / twice.sum()
    if ratio[order[np.searchsorted(share, .95).clip(0, len(f) - 1)]] / ratio[order[np.searchsorted(share, .05)]] > 4.5:
        return None
    q = (p - p.min(0)) * 2.5 + 1
    return None if q.max() > 600 or _twice(q, f, int(q.max()) + 3) > 2 else p


def flat(v, f, finer, size, across=22., gap=2):
    """A picture of size x size points for a surface. `finer` (one for each triangle) gives some places less room. Gives back, for
    new points (one for each piece that a point is in): the old point, its place in the picture (0 to 1 from the lower left); then
    the triangles over the new points, and how many points of the picture a mm gets."""
    e = np.sort(edges(f), 1)
    code = e[:, 0].astype(np.int64) * len(v) + e[:, 1]
    order = np.argsort(code, kind='stable')
    same = np.flatnonzero(code[order][1:] == code[order][:-1])
    p, q = order[same], order[same + 1]
    near = np.full(3 * len(f), -1)
    near[p], near[q] = q % len(f), p % len(f)
    near, middle = near.reshape(3, -1).T, v[f].mean(1)
    cell = np.unique(np.floor(middle / across).astype(int), axis=0, return_index=True)[1]
    seeds, mine = cell, np.ones(len(f), bool)
    owner, _ = _grow(near, middle, seeds, mine)
    todo = [np.flatnonzero(owner == k) for k in range(len(seeds))] + ([np.flatnonzero(owner < 0)] if (owner < 0).any() else [])
    done = []
    while todo:
        t = todo.pop()
        mine = np.zeros(len(f), bool)
        mine[t] = True
        own, far = _grow(near, middle, t[:1], mine)
        if (own[t] < 0).any():                                     # not in one piece
            todo += [t[own[t] >= 0], t[own[t] < 0]]
            continue
        u, g = np.unique(f[t], return_inverse=True)
        g = g.reshape(-1, 3)
        p = unroll(v[u], g)
        if p is not None:
            done.append((t, u, g, p * finer[t].mean()))
            continue
        a = t[far[t].argmax()]                                     # cut across the longest way
        own, far = _grow(near, middle, np.array([a]), mine)
        own, _ = _grow(near, middle, np.array([a, t[far[t].argmax()]]), mine)
        half = own[t] == 0
        todo += [t[half], t[~half]] if 0 < half.sum() < len(t) else [t[:1], t[1:]]
    boxes = []
    for t, u, g, p in done:                                        # turn each to its narrowest box
        best = None
        for a in np.linspace(0, np.pi / 2, 19)[:-1]:
            r = p @ np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
            box = np.ptp(r, axis=0)
            if best is None or box.prod() < best[0]:
                best = box.prod(), r - r.min(0)
        boxes.append(best)
    lot = size // CELL
    line = np.argsort([-b[0] for b in boxes])
    scale = np.sqrt(size * size * .95 / sum(b[0] for b in boxes))
    while True:
        full, at, low = np.zeros((lot, lot), bool), {}, {}
        for c in line:
            p, g = boxes[c][1] * scale + gap + .5, done[c][2]
            w, h = (int(np.ceil(x / CELL)) + 1 for x in p.max(0) + gap)
            im = Image.new('1', (w * CELL, h * CELL))
            pen = ImageDraw.Draw(im)
            for x in p[g]:
                pen.polygon([tuple(c) for c in x.tolist()], fill=1)
            m = np.asarray(im)
            for _ in range(gap):
                m = m | np.roll(m, 1, 0) | np.roll(m, -1, 0) | np.roll(m, 1, 1) | np.roll(m, -1, 1)
            m = m.reshape(h, CELL, w, CELL).any((1, 3))
            best = None
            for turn in range(2):
                r = m.T if turn else m
                y, x = _fit(full, r.copy(), low.get(r.shape, 0))   # one of the same size did not fit lower down
                if y >= 0:
                    low[r.shape] = y
                    if best is None or y + r.shape[0] < best[0]:
                        best = y + r.shape[0], y, x, turn, r
            if best is None:
                break
            _, y, x, turn, r = best
            full[y:y + r.shape[0], x:x + r.shape[1]] |= r
            at[c] = x * CELL, y * CELL, turn
        if len(at) == len(boxes):
            break
        scale *= .96
    old, uv, new, start = [], [], np.zeros_like(f), 0
    for c, (x, y, turn) in at.items():
        t, u, g, _ = done[c]
        p = boxes[c][1] * scale + gap + .5
        old.append(u)
        uv.append((p[:, ::-1] if turn else p) + [x, y])
        new[t] = g + start
        start += len(u)
    print(f'CHARTS {len(done)} pieces, {start} points for {len(np.unique(f))}, {scale:.2f} points of the picture for a mm, {full.mean():.0%} of it used', flush=True)
    return np.concatenate(old), np.concatenate(uv) / size, new, scale
