"""Step 6 of the lungs: the pictures.

    python3 models/inside/lungs/paint.py [share of the full size, 1]        writes tmp/paint.npz and tmp/paint-*.png

Three skins are laid out flat (lobes, segments, airway with the cuffs of the root) and painted. Every colour is worked out
from the place in the body, not from the place in the picture, so no seam shows where two pieces of a skin meet. The cut
faces of the segments get a picture for each number, in its tint, that repeats every 24 mm. Colours are those of
research/inside/lungs/swatches.json; what is not measured there is by eye.
"""
import sys, time
import numpy as np
from numba import njit, prange
from PIL import Image
from scipy import ndimage as nd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components, maximum_flow
from scipy.spatial import cKDTree
from blocks import Box, TMP, ease, mix, unit
from lobes import LOBES, PARTS

t0 = time.time()
say = lambda *a: print(f'{time.time() - t0:5.0f} s ', *a, flush=True)
rgb = lambda h: np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], np.float32) / 255
WAYS = unit(np.array([(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if x or y or z], float))      # the ways a piece of a skin may face when it is laid flat
CRUMB = 25.                                                                  # pieces smaller than so many square mm are not cut out
TINT = {1: '#f0b48c', 2: '#a8607c', 3: '#e88a80', 4: '#f3cdb0', 5: '#8a5878', 6: '#d07a48', 7: '#d9b0d0', 8: '#cc544e', 9: '#f0b8b4', 10: '#9e5c50'}      # one for each number, by eye, all of the lung's own family; neighbors differ in how light they are
NUMBER = {'apical': 1, 'posterior': 2, 'anterior': 3, 'lateral': 4, 'medial': 5, 'superior-lingular': 4, 'inferior-lingular': 5, 'superior': 6, 'medial-basal': 7, 'anterior-basal': 8, 'lateral-basal': 9, 'posterior-basal': 10}


# ------------------------------------------------------------------ noise in space
@njit(fastmath=True)
def _dice(i, j, k, s):
    n = ((i * 73856093) ^ (j * 19349663) ^ (k * 83492791) ^ (s * 122949823)) & 0xffffffff
    n = ((n ^ (n >> 15)) * 2246822519) & 0xffffffff
    n = ((n ^ (n >> 13)) * 3266489917) & 0xffffffff
    return n ^ (n >> 16)


@njit(parallel=True, fastmath=True)
def _noise(p, s):
    out = np.zeros(len(p), np.float32)
    for q in prange(len(p)):
        i, j, k = int(np.floor(p[q, 0])), int(np.floor(p[q, 1])), int(np.floor(p[q, 2]))
        x, y, z = p[q, 0] - i, p[q, 1] - j, p[q, 2] - k
        u, v, w = x * x * x * (x * (x * 6 - 15) + 10), y * y * y * (y * (y * 6 - 15) + 10), z * z * z * (z * (z * 6 - 15) + 10)
        t = 0.
        for a in range(2):
            for b in range(2):
                for c in range(2):
                    h = _dice(i + a, j + b, k + c, s)
                    gx, gy, gz = (h & 1023) / 511.5 - 1, ((h >> 10) & 1023) / 511.5 - 1, ((h >> 20) & 1023) / 511.5 - 1
                    t += (u if a else 1 - u) * (v if b else 1 - v) * (w if c else 1 - w) * (gx * (x - a) + gy * (y - b) + gz * (z - c))
        out[q] = 1.6 * t
    return out


noise = lambda p, mm, seed: _noise(p / np.float32(mm), seed)


@njit(fastmath=True)
def _cell(px, py, pz, nx, ny, nz, s, loose):
    i, j, k = int(np.floor(px)), int(np.floor(py)), int(np.floor(pz))
    best, ax, ay, az, code, wall, third = 99., 0., 0., 0., 0, 99., 99.
    for step in range(2):
        for a in range(-2, 3):
            for b in range(-2, 3):
                for c in range(-2, 3):
                    h = _dice(i + a, j + b, k + c, s)
                    x = i + a + .5 + loose * ((h & 1023) / 1023 - .5) - px
                    y = j + b + .5 + loose * (((h >> 10) & 1023) / 1023 - .5) - py
                    z = k + c + .5 + loose * (((h >> 20) & 1023) / 1023 - .5) - pz
                    if step == 0:
                        d = x * x + y * y + z * z
                        if d < best:
                            best, ax, ay, az, code = d, x, y, z, h
                    elif h != code:
                        ex, ey, ez = x - ax, y - ay, z - az
                        L = (ex * ex + ey * ey + ez * ez) ** .5 + 1e-9
                        d = (.5 * (x + ax) * ex + .5 * (y + ay) * ey + .5 * (z + az) * ez) / L
                        cx, cy, cz = ey * nz - ez * ny, ez * nx - ex * nz, ex * ny - ey * nx
                        d /= max((cx * cx + cy * cy + cz * cz) ** .5 / L, .3)
                        if d < wall:
                            wall, third = d, wall
                        elif d < third:
                            third = d
    return wall, third, best ** .5, code


@njit(parallel=True, fastmath=True)
def _cells(p, n, s, loose):
    """Many-sided fields: how far a point is along the skin from the nearest wall, from where three fields meet, from the middle, and the number of its field."""
    out, who = np.zeros((len(p), 3), np.float32), np.zeros(len(p), np.int64)
    for q in prange(len(p)):
        w = _cell(p[q, 0], p[q, 1], p[q, 2], n[q, 0], n[q, 1], n[q, 2], s, loose)
        out[q, 0], out[q, 1], out[q, 2], who[q] = w[0], w[1], w[2], w[3]
    return out, who


def cells(p, n, mm, seed, loose=.8):
    d, who = _cells(p / np.float32(mm), n, seed, loose)
    return d[:, 0] * mm, d[:, 1] * mm, d[:, 2] * mm, (who % 4093) / 4093.


# ------------------------------------------------------------------ vessels that run over a skin
def threads(P, N, group, every, long, wide, seed, wall=None):
    """Small trees of vessels, one for every `every` mm of a skin (given by its dots; each group of dots for itself): points and half widths, in mm. Each
    begins where `wall` is small, or anywhere, runs on for up to `long` mm, forks every few mm, thins out, and stops where it meets another."""
    from trees import _thinned
    rng, step = np.random.default_rng(seed), .3
    Q, W, lines = [], [], 0
    for g in np.unique(group):
        m = np.flatnonzero(group == g)[::2]
        p, n = P[m].astype(float), N[m].astype(float)
        dots = cKDTree(p)
        i = rng.permutation(len(p))[:200000]
        if wall is not None:
            i = i[wall(p[i], n[i]) < .6]
        i = i[_thinned(p[i], every)]
        pos, up = p[i], n[i]
        ways = unit(np.cross(up, rng.normal(size=up.shape)))
        if wall is not None:                                                 # away from the wall it comes from
            turns = [np.cos(a) * ways + np.sin(a) * np.cross(up, ways) for a in np.arange(8) * np.pi / 4]
            ways = np.stack(turns)[np.argmax([wall(pos + 2.5 * w, up) for w in turns], 0), np.arange(len(pos))]
        left = long * rng.uniform(.55, 1, len(pos))
        name, age, spin = lines + np.arange(len(pos)), np.zeros(len(pos)), np.zeros(len(pos))
        lines += len(pos)
        seen = {}
        while len(pos):
            half = wide * (left / long) ** .6
            Q += [pos, pos + .5 * step * ways]
            W += [half, half]
            spin = .8 * spin + rng.normal(0, .06, len(pos))
            ways = np.cos(spin)[:, None] * ways + np.sin(spin)[:, None] * np.cross(up, ways)
            pos = pos + step * ways
            far, i = dots.query(pos, distance_upper_bound=.9)
            on = np.isfinite(far)
            i = np.where(on, i, 0)
            up = n[i]
            pos = pos - np.einsum('ij,ij->i', pos - p[i], up)[:, None] * up
            ways = unit(ways - np.einsum('ij,ij->i', ways, up)[:, None] * up)
            left, age = left - step, age + step
            for k, key in enumerate(map(tuple, np.floor(pos / .7).astype(int))):
                on[k] &= seen.setdefault(key, name[k]) == name[k] or age[k] < 1.6
            on &= left > .2
            fork = on & (left > 2) & (age > 1.2) & (rng.random(len(pos)) < step / 2.4)
            turn = rng.uniform(.5, 1., len(pos)) * rng.choice([-1, 1], len(pos))
            side = np.cos(turn)[:, None] * ways + np.sin(turn)[:, None] * np.cross(up, ways)
            ways = np.where(fork[:, None], np.cos(.3 * turn)[:, None] * ways - np.sin(.3 * turn)[:, None] * np.cross(up, ways), ways)
            add = lambda a, b: np.concatenate([a[on], b[fork]])
            new = lines + np.arange(len(pos))
            lines += len(pos)
            pos, up, ways, spin, age, name, left = add(pos, pos), add(up, up), add(ways, side), add(spin, 0 * spin), add(age, 0 * age), add(name, new), add(left, left * rng.uniform(.45, .85, len(left)))
    Q, W = np.concatenate(Q), np.concatenate(W)
    say(len(Q), 'points of vessels on a skin')
    return cKDTree(Q), W


def drawn(p, n, vessels, dot, reach=.8):
    """How much of each dot of a skin such vessels cover. dot: how wide it is, in mm."""
    tree, half = vessels
    far, i = tree.query(p, distance_upper_bound=reach, workers=3)
    m = np.flatnonzero(np.isfinite(far))
    e = p[m] - tree.data[i[m]]
    side = np.linalg.norm(e - np.einsum('ij,ij->i', e, n[m])[:, None] * n[m], axis=1)
    out = np.zeros(len(p), np.float32)
    out[m] = np.clip((half[i[m]] - side) / dot + .5, 0, 1) * np.minimum(1, 2 * half[i[m]] / dot)
    return out


# ------------------------------------------------------------------ laying skins flat
def charts(v, f, dear=None):
    """Pieces of a skin that each face one way: a number for each triangle, and the way. Few and with short borders, for the kit takes the shade on
    either side of a border by itself and it can jump there; dear: how much a border counts, for each triangle."""
    same = np.unique(v.round(3), axis=0, return_inverse=True)[1].ravel()[f]
    m = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    area, count = np.linalg.norm(m, axis=1) / 2, len(f)
    e = np.sort(np.concatenate([same[:, [0, 1]], same[:, [1, 2]], same[:, [2, 0]]]), 1)
    ends = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    long = np.linalg.norm(v[ends[:, 0]] - v[ends[:, 1]], axis=1)
    own = np.tile(np.arange(count), 3)
    key = e[:, 0] * (same.max() + 1) + e[:, 1]
    order = np.argsort(key, kind='stable')
    pair = key[order][1:] == key[order][:-1]
    a, b, w = own[order[:-1][pair]], own[order[1:][pair]], long[order[1:][pair]]
    if dear is not None:
        w = w * (dear[a] + dear[b]) / 2
    fit = unit(m) @ WAYS.T
    cost = .02 * area[:, None] * np.maximum(1 / fit.clip(.05) - 1.6, 0) + 1e4 * (fit < .15)
    way = cost.argmin(1)
    whole = lambda way: cost[np.arange(count), way].sum() + w[way[a] != way[b]].sum()
    best = whole(way)
    for turn in range(4):                                                    # one way after the other takes what makes the sum smaller: a cut through a net
        before = best
        for k in range(len(WAYS)):
            c0, c1 = cost[np.arange(count), way], cost[:, k].copy()
            A, B, C = w * (way[a] != way[b]), w * (way[a] != k), w * (way[b] != k)
            np.add.at(c1, a, C - A)
            np.add.at(c1, b, -C)
            link = np.maximum(B + C - A, 0)
            up, down = np.maximum(c1 - c0, 0), np.maximum(c0 - c1, 0)
            n = np.arange(count)
            S, E = count, count + 1
            net = coo_matrix((np.round(100 * np.minimum(np.r_[down, up, link], 1e6)).astype(np.int32), (np.r_[np.full(count, S), n, b], np.r_[n, np.full(count, E), a])), shape=(count + 2,) * 2).tocsr()
            left = net - maximum_flow(net, S, E).flow
            left.data = np.where(left.data > 0, 1, 0)
            left.eliminate_zeros()
            took = np.zeros(count + 2, bool)
            took[breadth_first_order(left, S, return_predecessors=False)] = True
            new = np.where(took[:count], k, way)
            if whole(new) < best - 1e-6:
                way, best = new, whole(new)
        if best > before - 1:
            break

    def pieces():
        link = way[a] == way[b]
        return connected_components(coo_matrix((np.ones(link.sum()), (a[link], b[link])), shape=(count,) * 2), False)[1]
    part = pieces()
    size = np.bincount(part, area)
    for k in np.argsort(size)[:(size < CRUMB).sum()]:                        # a crumb goes to the neighbor it shares most of its border with, if it can lie flat there
        m, edge = part == k, (part[a] == k) != (part[b] == k)
        ways, i = np.unique(way[np.where(part[a[edge]] == k, b[edge], a[edge])], return_inverse=True)
        fits = [j for j in np.argsort(-np.bincount(i, w[edge], len(ways))) if (area[m] * fit[m, ways[j]]).sum() > .5 * area[m].sum()]
        if fits:
            way[m] = ways[fits[0]]
    return pieces(), way


def half_open(p, n):
    """How much a border may cost at places on the lungs: most where the closed lungs, or the windpipe, take half of the light, least where all
    of it comes in or none."""
    from trees import Room
    from tubes import PIPE
    rooms = [Room(side) for side in LOBES]
    rng = np.random.default_rng(6)
    free = np.zeros(len(p))
    for _ in range(24):
        d = unit(n + .98 * unit(rng.normal(size=n.shape)))
        shut = np.zeros(len(p), bool)
        for far in np.arange(2, 170, 3.):
            q = p + far * d
            for room in rooms:
                at = (q - room.box.lo) / room.box.h
                inside = np.all((at > 0) & (at < np.array(room.box.n) - 1), 1)
                shut[inside] |= room.box.at(room.whole, q[inside]) < 0
            shut |= (q[:, 2] > 1290) & (np.hypot(q[:, 0], q[:, 1] - np.interp(-q[:, 2], -PIPE[:, 2], PIPE[:, 1])) < 10.5) & (q[:, 2] < 1395)
        free += ~shut / 24
    return .06 + 4 * free * (1 - free)


@njit
def _place(full, mask, start):
    """The first place, row by row, where a shape lies clear of what is there."""
    H, W = full.shape
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    for y in range(start, H - h + 1):
        for x in range(W - w + 1):
            ok = True
            for k in range(0, len(ys)):
                if full[y + ys[k], x + xs[k]]:
                    ok = False
                    break
            if ok:
                for k in range(len(ys)):
                    full[y + ys[k], x + xs[k]] = 1
                return y, x
    return -1, -1


@njit
def _cover(p, f, mask, grow):
    for t in range(len(f)):
        a, b, c = p[f[t, 0]], p[f[t, 1]], p[f[t, 2]]
        den = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        for x in range(max(int(min(a[0], b[0], c[0]) - grow), 0), min(int(max(a[0], b[0], c[0]) + grow) + 1, mask.shape[1])):
            for y in range(max(int(min(a[1], b[1], c[1]) - grow), 0), min(int(max(a[1], b[1], c[1]) + grow) + 1, mask.shape[0])):
                if abs(den) < 1e-9:
                    mask[y, x] = 1
                    continue
                u = ((x + .5 - a[0]) * (c[1] - a[1]) - (y + .5 - a[1]) * (c[0] - a[0])) / den
                w = ((b[0] - a[0]) * (y + .5 - a[1]) - (b[1] - a[1]) * (x + .5 - a[0])) / den
                far = .75 / abs(den) ** .5
                if u > -far and w > -far and u + w < 1 + far:
                    mask[y, x] = 1


@njit
def _draw(uv, f, v, n, code, P, N, C):
    """The place in the body, the way the skin faces and the skin's code for every dot of the picture."""
    H, W = C.shape
    for t in range(len(f)):
        a, b, c = uv[f[t, 0]], uv[f[t, 1]], uv[f[t, 2]]
        den = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if abs(den) < 1e-9:
            continue
        for x in range(max(int(min(a[0], b[0], c[0])) - 1, 0), min(int(max(a[0], b[0], c[0])) + 2, W)):
            for y in range(max(int(min(a[1], b[1], c[1])) - 1, 0), min(int(max(a[1], b[1], c[1])) + 2, H)):
                u = ((x + .5 - a[0]) * (c[1] - a[1]) - (y + .5 - a[1]) * (c[0] - a[0])) / den
                w = ((b[0] - a[0]) * (y + .5 - a[1]) - (b[1] - a[1]) * (x + .5 - a[0])) / den
                inside = u >= 0 and w >= 0 and u + w <= 1
                if inside or (C[y, x] < 0 and u > -.2 and w > -.2 and u + w < 1.2):
                    for k in range(3):
                        P[y, x, k] = (1 - u - w) * v[f[t, 0], k] + u * v[f[t, 1], k] + w * v[f[t, 2], k]
                        N[y, x, k] = (1 - u - w) * n[f[t, 0], k] + u * n[f[t, 1], k] + w * n[f[t, 2], k]
                    C[y, x] = code[t]


def lay(skins, px, dear=None):
    """Lay skins (points, normals, triangles, a code for each triangle) out in one square picture. Gives for each skin its points, normals,
    triangles and places in the picture (its points are doubled along the borders of the pieces), what every dot shows, and how wide a dot is."""
    pieces, out, at = [], [], 0
    for s, (v, n, f, code) in enumerate(skins):
        part = np.full(len(f), -1)
        way = np.zeros(len(f), int)
        count = 0
        for c in np.unique(code):
            m = np.flatnonzero(code == c)
            p, w = charts(v, f[m], None if dear is None else dear[s][m])
            part[m], way[m] = p + count, w
            count += p.max() + 1
        key, g = np.unique(f.astype(np.int64) * count + part[:, None], return_inverse=True)
        old, of = np.divmod(key, count)
        g = g.reshape(-1, 3)
        d = WAYS[way[np.unique(part, return_index=True)[1]]][of]
        e1 = unit(np.where(np.abs(d[:, 2:]) > .8, [[1., 0, 0]] - d[:, :1] * d, np.cross([0, 0, 1.], d)))
        e2 = np.cross(d, e1)
        flat = np.stack([np.einsum('ij,ij->i', v[old], e1), np.einsum('ij,ij->i', v[old], e2)], 1)
        out.append([v[old], n[old], g, flat, code])
        for k in range(count):
            pieces.append((s, np.flatnonzero(of == k), np.flatnonzero(part == k)))
    CELL = 4
    area = 0.
    for _, _, g, flat, _ in out:
        a, b = flat[g[:, 1]] - flat[g[:, 0]], flat[g[:, 2]] - flat[g[:, 0]]
        area += np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum() / 2
    scale = (.86 * px * px / area) ** .5
    while True:
        full, places, start = np.zeros((px // CELL, px // CELL), np.uint8), {}, 0
        jobs = []
        for k, (s, pts, tri) in enumerate(pieces):
            q = out[s][3][pts] * scale / CELL
            low = q.min(0)
            q = q - low + 1.
            size = np.ceil(q.max(0) + 1).astype(int)
            mask = np.zeros((size[1], size[0]), np.uint8)
            number = np.zeros(len(out[s][3]), int)
            number[pts] = np.arange(len(pts))
            _cover(q, number[out[s][2][tri]], mask, 1)
            jobs.append((k, low, mask))
        ok = True
        for k, low, mask in sorted(jobs, key=lambda j: -j[2].shape[0] * j[2].shape[1]):
            y, x = _place(full, mask, 0)
            if y < 0:
                ok = False
                break
            places[k] = (np.array([x, y]) + 1. - low) * CELL
        if ok:
            break
        scale *= .965
    P, N, C = np.zeros((px, px, 3), np.float32), np.zeros((px, px, 3), np.float32), np.full((px, px), -1, np.int32)
    for k, (s, pts, tri) in enumerate(pieces):
        out[s][3][pts] = out[s][3][pts] * scale + places[k]
    for o in out:
        _draw(o[3], o[2], o[0].astype(float), o[1].astype(float), o[4], P, N, C)
        o[3] = np.stack([o[3][:, 0] / px, 1 - o[3][:, 1] / px], 1)
    say(f'{len(pieces)} pieces, {1 / scale:.2f} mm a dot, {(C >= 0).mean():.0%} full')
    return out, P, N, C, 1 / scale


def save(name, C, paint):
    """Colours for the dots that show a skin (C >= 0), spread 6 dots beyond the borders; the rest one even tone, which costs no bytes."""
    img = np.zeros((*C.shape, 3), np.float32)
    img[C >= 0] = paint.clip(0, 1)
    far, (i, j) = nd.distance_transform_edt(C < 0, return_indices=True)
    img = img[i, j]
    img[far > 6] = paint[::97].mean(0)
    Image.fromarray((img * 255 + .5).astype(np.uint8)).save(f'{TMP}/paint-{name}.png')
    say('painted', name)


# ------------------------------------------------------------------ what the skins look like
def over(c, colour, share):
    return c + (rgb(colour) if isinstance(colour, str) else colour) * np.asarray(share, np.float32)[:, None] - c * np.asarray(share, np.float32)[:, None]


bent = lambda p: p + 1.5 * np.stack([noise(p, 11, s) for s in (1, 2, 3)], 1)
border = lambda p, n: cells(bent(p), n, 14., 5)[0]                           # how far from the wall between two of the lung's fields


def lung(p, n, base, clean, red):
    """The outside of a living lung: soft pink in many-sided fields, richer in blood toward the back, hair-fine vessels (red: how much of each dot
    they cover), a little carbon along the walls between the fields. clean (0 or 1): the walls of the fissures, smooth and pale."""
    q = bent(p)
    wall, third, _, who = cells(q, n, 14., 5)
    fine, _, _, who2 = cells(q, n, 3.6, 6)
    who, who2 = mix(.5, who, ease(wall, 0, 4)), mix(.6, who2, ease(fine, 0, .8))      # each field has a tone of its own, but no straight edge
    big, mid = noise(p, 46, 7), noise(p, 19, 8)
    pale, rich = mix(base, rgb('#f6cbbb'), .5), base * rgb('#dfa09c')
    c = np.broadcast_to(base, (len(p), 3)).astype(np.float32)
    c = over(c, pale, .55 * ease(who + .5 * mid, .35, 1.1))
    c = over(c, rich, .75 * ease(-mid - .6 * big + .35 * (.5 - who), -.05, .75))
    c = over(c, pale, .22 * ease(who2, .2, 1))
    c *= (1 - .07 * (1 - ease(fine, .05, .55)))[:, None]                     # the finest net
    back = ease(p[:, 1] + 12 * big + 7 * mid, -118, -40)
    c = over(c, c * rgb('#c98084'), .62 * back)                              # lying down, the blood sinks to the back
    c *= (1 + .035 * noise(p, 2.2, 9) + .05 * noise(p, 6.5, 10))[:, None]
    c = over(c, '#a02c33', .62 * red * (1 - .45 * clean))
    smoke = ease(noise(p, 30, 15) + .55 * noise(p, 8, 16), -.12, .5) * (1 - clean)
    gap = ease(noise(p, 3.4, 17) + .35 * noise(p, 1.4, 18), -.16, .2)
    c = over(c, '#b98d95', .42 * (1 - ease(wall, .2, 2.4)) * (.35 + .65 * smoke) * (1 - .8 * clean))
    c = over(c, '#7d5058', (.8 * smoke * gap + .1 * (1 - clean)) * (1 - ease(wall, .10, .5)))
    c = over(c, '#4d2c33', .85 * (1 - ease(third, .25, 1.5 + noise(p, 5, 19))) * ease(smoke * gap, .25, .8))
    a, _, near, w3 = cells(q * np.float32([1, 1, .62]), n, 7.5, 20)
    c = over(c, '#5c363c', .7 * (1 - ease(near, .25, .95)) * (w3 > .72) * ease(smoke, .1, .8))      # single specks
    return c


def lobes_and_segments(size):
    z = np.load(f'{TMP}/skins.npz')
    names = [k for side in LOBES for k in LOBES[side]]
    done = {}
    skins = []
    for k in names:
        v, n, f, c = (z[f'{k}|{x}'] for x in 'vnfc')
        c = c[f[:, 0]]
        skins.append((v.astype(float), n, f[c < 2], c[c < 2] + 2 * len(skins)))      # even: outside, odd: wall of a fissure
    dear = [half_open(v[f].mean(1), unit(n[f].sum(1))) for v, n, f, _ in skins]
    out, P, N, C, dot = lay(skins, int(2048 * size), dear)
    m = C >= 0
    p, n = P[m], unit(N[m])
    vessels = threads(p, n, C[m], 6.5, 13., .16, 11, border)
    save('lobes', C, lung(p, n, rgb('#d58d84'), (C[m] % 2).astype(np.float32), drawn(p, n, vessels, dot)))
    done.update({f'{k}|{x}': a % 2 if x == 'c' else a for k, o in zip(names, out) for x, a in zip('vnfuc', o)})
    names = [(f'{side}-{s}-segment', s) for side in LOBES for k in LOBES[side] for s in PARTS[k]]
    skins = []
    for k, s in names:
        v, n, f, c = (z[f'{k}|{x}'] for x in 'vnfc')
        c = c[f[:, 0]]
        skins.append((v.astype(float), n, f[c == 0], np.full((c == 0).sum(), NUMBER[s])))
    out, P, N, C, dot = lay(skins, int(1280 * size))
    m = C >= 0
    p, n = P[m], unit(N[m])
    base = np.stack([rgb(TINT.get(i, '#ffffff')) for i in range(11)])[C[m]]
    save('segments', C, lung(p, n, base, 0., drawn(p, n, vessels, dot, 1.3)))      # the same vessels, seen a little deeper
    done.update({f'{k}|{x}': a for (k, _), o in zip(names, out) for x, a in zip('vnfuc', o)})
    return done, vessels


@njit(parallel=True, fastmath=True)
def _sky(p, n, own, walls, lo, h, rays, far, group):
    """How much each point sees of what lies within `far` mm: past the walls of its own piece alone, and past those of its group."""
    out = np.ones((len(p), 2))
    size = walls.shape
    for q in prange(len(p)):
        e = np.array([1., 0, 0]) if abs(n[q, 0]) < .7 else np.array([0, 1., 0])
        u = np.cross(n[q], e)
        u /= (u @ u) ** .5
        v = np.cross(n[q], u)
        mine, all_ = 0, 0
        for r in range(len(rays)):
            d = rays[r, 0] * u + rays[r, 1] * v + rays[r, 2] * n[q]
            t, met = 1., False
            while t < far:
                e = (p[q] + .7 * n[q] + t * d - lo) / h + .5
                i, j, k = int(np.floor(e[0])), int(np.floor(e[1])), int(np.floor(e[2]))
                if i < 0 or j < 0 or k < 0 or i >= size[0] or j >= size[1] or k >= size[2]:
                    break
                w = walls[i, j, k]
                if w and not met and (group[q] or w in (1, 3, 4, 5)):        # one looks into the hollow when the windpipe is off
                    met = True
                    all_ += 1
                if w == own[q]:
                    mine += 1
                    break
                t += .5
        out[q] = 1 - mine / len(rays), 1 - all_ / len(rays)
    return out


def even_light(z, skins, C):
    """The kit works out the shade on each piece as if it stood alone; at the borders between the pieces of the airway, which stay together, the shade would
    jump. This gives, for each dot, what to multiply its colour by so that both sides come out as dark as the whole."""
    box = Box(z['ring|lo'], z['ring|lo'], float(z['ring|h']))
    name = lambda bits, x: np.select([bits & 16 > 0, bits & 8 > 0, bits & 4 > 0, bits & 2 > 0, bits & 1 > 0], [3, 8 + (x > 0), 6 + (x > 0), 4 + (x > 0), 2], 1)      # 1 the foot of the windpipe, 2 the windpipe, 3 the ridge, 4 and 5 main bronchi, 6 to 9 the next ones
    solid = z['solid']
    x = np.broadcast_to(box.lo[0] + box.h * np.arange(solid.shape[0])[:, None, None], solid.shape)
    walls = np.where(solid > 0, name(solid.astype(int) - 1, x), 0).astype(np.int64)
    rng = np.random.default_rng(8)
    a, b = (np.arange(8)[:, None] + rng.random((8, 12))) / 8, (np.arange(12)[None] + rng.random((8, 12))) / 12
    rays = np.stack([np.sqrt(a) * np.cos(2 * np.pi * b), np.sqrt(a) * np.sin(2 * np.pi * b), np.sqrt(1 - a)], -1).reshape(-1, 3)      # even in what reaches a dull surface
    P, N, own, coat = [], [], [], []
    for v, n, f, uv, c in skins:
        bits = np.zeros(len(v), int)
        bits[f] = c[:, None]
        P.append(v); N.append(unit(n)); own.append(name(bits // 3, v[:, 0])); coat.append(bits % 3 == 0)
    count = [len(x) for x in P]
    P, N, own, coat = (np.concatenate(x) for x in (P, N, own, coat))
    sky = _sky(P.astype(float), N.astype(float), own, walls, box.lo, box.h, rays, 40., coat)
    far, i = cKDTree(P).query(P, k=16)                                       # the grain evened out
    w = np.exp(-(far / 2.5) ** 2) * (np.einsum('ijk,ik->ij', N[i], N) > .5) * (coat[i] == coat[:, None])
    both = (w * sky[i, 1]).sum(1) / w.sum(1)
    w = w * (own[i] == own[:, None])
    alone = (w * sky[i, 0]).sum(1) / w.sum(1)
    share = ((.34 + .66 * both) ** np.where(coat, 1, .5) / (.34 + .66 * alone)).clip(.25, 1.5)      # the lining a good deal lighter: one looks in with a lamp
    out = np.zeros((*C.shape, 3), np.float32)
    for (v, n, f, uv, c), q in zip(skins, np.split(share, np.cumsum(count)[:-1])):
        _draw(np.stack([uv[:, 0], 1 - uv[:, 1]], 1) * C.shape[0], f, np.stack([q] * 3, 1), n.astype(float), c, out, np.zeros_like(out), np.full(C.shape, -1, np.int32))
    share = np.where(own > 7, 1.17, 1) * share                               # the kit's shade on the segmental bronchi has that of their twigs in it
    say('light at the borders of the airway evened out: from', share.min().round(2), 'to', share.max().round(2))
    return np.where(out[..., 0] > 0, out[..., 0], 1)


def windpipe(size, over_lungs):
    """The airway's coat and the windpipe's lining, and the pleura round the roots. over_lungs: the vessels on the lobes, which run on over it."""
    from trees import Room
    z, s = np.load(f'{TMP}/tubes.npz'), np.load(f'{TMP}/skins.npz')
    box = Box(z['ring|lo'], z['ring|lo'], float(z['ring|h']))
    ring = z['ring'].astype(np.float32)
    skins, names = [], []
    for k in ('air', 'lining'):
        v, n, f, c = (z[f'{k}|{x}'] for x in 'vnfc')
        c = c[f[:, 0]]
        m = (c % 3 == 0) | (c // 3 & 12 == 0)
        skins.append((v.astype(float), n, f[m], c[m]))
        names.append(k)
    for side in LOBES:
        v, n, f, c = (s[f'{side}-hilum|{x}'] for x in 'vnfc')
        c = c[f[:, 0]]
        skins.append((v.astype(float), n, f[c == 0], np.full((c == 0).sum(), 900)))
        names.append(f'{side}-hilum')
    out, P, N, C, dot = lay(skins, int(1280 * size))
    m = C >= 0
    light = even_light(z, out[:2], C)[m]
    p, n, c = P[m], unit(N[m]), C[m]
    kind = np.where(c == 900, 2, c % 3)                                      # 0 coat, 1 lining, 2 pleura
    vessels = [threads(p[kind == k], n[kind == k], np.zeros((kind == k).sum()), *how) for k, how in enumerate(((7., 13., .2, 34), (5., 11., .14, 39), (7., 10., .16, 44)))]
    red = np.zeros(len(p), np.float32)
    for k in range(3):
        red[kind == k] = drawn(p[kind == k], n[kind == k], vessels[k], dot)
    red[kind == 2] = np.maximum(red[kind == 2], drawn(p[kind == 2], n[kind == 2], over_lungs, dot))
    r = nd.map_coordinates(ring, box.spot(p).T, order=1, mode='nearest')
    from tubes import PIPE, RIDGE
    back = ease(p[:, 1] - np.interp(-p[:, 2], -PIPE[:, 2], PIPE[:, 1]), 3.5, 7.5) * ease(p[:, 2], 1284, 1294)      # the soft back wall
    mid, small = noise(p, 9, 31), noise(p, 3, 32)
    # the coat: red and moist, with vessels; it is thin over the rings, which shine through
    on = ease(-r, -.3, .6)
    a = over(np.tile(rgb('#ae5e54'), (len(p), 1)), '#c5474c', .5 * ease(mid + .5 * small, -.35, .35))
    lone = ease(cKDTree(z['plates|v']).query(p, workers=3)[0], 3, 1.5)       # a plate that still lies under the red coat shows less than the rings, or it looks like a patch
    a = over(a, mix(rgb('#d0887f'), rgb('#d49088'), ease(small, -.3, .3)[:, None]), on * (.95 - .5 * ease(noise(p, 6.5, 35) + .3 * small, .12, .5)) * (1 - .65 * lone))
    a = over(a, '#bd7468', .7 * back)
    a *= (1 + .06 * noise(p * np.float32([1, 1, .16]), 1.6, 33) * back + .04 * small)[:, None]
    a = over(a, '#8a262c', .6 * red)
    # past the main bronchi it grows pale, over 2 cm: there the wall is that of the thin branches, with the net their colour has in the page
    b = np.tile(rgb('#dcae9a'), (len(p), 1))
    b = over(b, '#a8604c', .26 * (1 - ease(cells(p, n, 3.2, 47)[0], .04, .4)) * ease(noise(p, 8, 48), -.25, .3))
    b = over(b, '#ebcbb6', .65 * on)                                         # the plates shine through as the rings do
    b = over(b, '#a5483f', .45 * red)
    past = (kind == 0) & (c // 3 & 12 > 0)
    far = cKDTree(p[(kind == 0) & ~past]).query(p[past], workers=3)[0]
    a[past] = over(a[past], b[past], ease(far, 0, 18))
    # the lining
    on = ease(-r, -.9, .5)
    b = np.tile(rgb('#da8d76'), (len(p), 1))
    b = over(b, '#c9705a', .5 * ease(mid + .4 * small, -.1, .7))
    b = over(b, '#eab59c', .75 * on * (1 - back))
    fold = noise(p * np.float32([1, 1, .07]), 1.5, 38)                       # long low folds down the back
    b = over(b, '#c2604b', back * (.2 + .4 * ease(fold, -.1, .5)))
    b = over(b, '#e3b190', .45 * back * ease(-fold, .15, .6))
    b = over(b, '#a8342e', .55 * red)
    crest = 1 - ease(np.linalg.norm((p - np.float32(RIDGE)) / np.float32([5, 11, 4.5]), axis=1), .3, 1.)
    b = over(b, '#ecc0aa', .6 * crest)
    deep = ease(np.maximum(RIDGE[2] - p[:, 2], np.abs(p[:, 0] - RIDGE[0]) - 6.5), 0, 16) * (p[:, 2] < 1296)
    b *= 1 - deep[:, None] * np.float32([.3, .42, .42])                      # the light from above does not reach far into the bronchi
    # the pleura round the root goes on from that of the lung, and grows a little cleaner toward the heart
    off = np.min([room.box.at(room.whole, p) for room in map(Room, LOBES)], 0)
    d = lung(p, n, rgb('#d58d84'), .6 * ease(off, .5, 5), red)
    a, b = (x * light[:, None] ** (np.float32([.92, 1.06, 1.1]) / 2.2) for x in (a, b))      # as the kit tints its shade, which works on light, not on what a picture holds
    save('windpipe', C, np.where((kind == 2)[:, None], d, np.where((kind == 1)[:, None], b, a)))
    return {f'{k}|{x}': q for k, o in zip(names, out) for x, q in zip('vnfuc', o)}


def cut_wall():
    """The windpipe's wall where it is cut across: once round from left to right (the front at a quarter), from the outside (top) to the hollow. Its layers:
    a thin red coat, the bluish white ring, open at the back, a band of muscle between its ends, and the pink lining."""
    u, v = np.meshgrid((np.arange(512) + .5) / 512, 1 - (np.arange(40) + .5) / 40)
    turn = np.abs((u - .25 + .5) % 1 - .5) * 2 * np.pi                       # 0 in front, 3.14 at the back
    wave = lambda *f: sum(np.sin(2 * np.pi * k * u + 1.7 * k) / k ** .5 for k in f) / len(f)
    c = np.tile(rgb('#d99a88'), (*u.shape, 1))
    put = lambda c, colour, share: c + (rgb(colour) - c) * np.asarray(share, np.float32)[..., None]
    end = ease(turn, 1.95, 2.4)
    mid, half = .53 + .03 * wave(3, 5, 9), (.31 + .03 * wave(2, 7, 11)) * np.sqrt(np.clip(1 - end ** 2, 0, 1))
    d = np.abs(v - mid) - half
    c = put(c, '#c08478', (1 - ease(d, 0, .07)) * (half > .02))
    c = put(c, '#b9c8ce', (1 - ease(d, -.09, -.01)) * (half > .02))
    c = put(c, '#d6dedd', .7 * (1 - ease(d, -.3, -.08)))
    band = ease(turn, 2.3, 2.5)                                              # the muscle
    c = put(c, '#8c3a32', band * (1 - ease(np.abs(v - .55) - .2 - .03 * wave(13, 29), 0, .06)))
    c = put(c, '#b5655a', .5 * band * (1 - ease(np.abs(v - .55), .02, .2)) * (np.sin(v * 70 + 3 * wave(5, 8)) > .3))
    c = put(c, '#b04a45', ease(v + .02 * wave(4, 17), .885, .93))
    c = put(c, '#cf7263', 1 - ease(v + .02 * wave(6, 13), .09, .15))
    Image.fromarray((c.clip(0, 1) * 255 + .5).astype(np.uint8)).save(f'{TMP}/paint-rim.png')


def sponge(k, px):
    """A cut through lung in the tint of segment k, 24 mm wide, that goes on where it ends: a fine foam, pinholes well under half a millimeter, and pale
    tubes, most of them met lengthwise or aslant, some forked, a few cut across."""
    rng = np.random.default_rng(40 + k)
    WIDE = 24
    mm = WIDE / px
    y, x = np.mgrid[:px, :px].astype(np.float32) * mm

    def soft(size, seed):
        a = np.random.default_rng(100 * k + seed).normal(size=(px, px))
        a = nd.gaussian_filter(a, size / mm, mode='wrap')
        return (a / a.std()).astype(np.float32)
    round_ = lambda a: (a + WIDE / 2) % WIDE - WIDE / 2
    put = lambda c, colour, share: c + ((rgb(colour) if isinstance(colour, str) else colour) - c) * np.asarray(share, np.float32)[..., None]
    base = mix(rgb('#a95f52'), rgb(TINT[k]) * .9, .55)                       # living cut lung, a step darker than the outside, washed with the tint
    sunk = np.zeros((px, px), np.float32)                                    # how deep the cut face is sunk
    for count, lo, hi, deep in ((210, .13, .23, .9), (1500, .06, .13, .6)):      # pinholes; half widths in mm
        for _ in range(count):
            cx, cy, r = *rng.uniform(0, WIDE, 2), rng.uniform(lo, hi)
            m = int(2 * r / mm) + 2
            i, j = np.arange(int(cy / mm) - m, int(cy / mm) + m + 1), np.arange(int(cx / mm) - m, int(cx / mm) + m + 1)
            u, w, t = j[None] * mm - cx, i[:, None] * mm - cy, rng.uniform(0, 3.14)
            d = np.hypot((u * np.cos(t) + w * np.sin(t)) / rng.uniform(1, 1.6), w * np.cos(t) - u * np.sin(t)) - r
            at = np.ix_(i % px, j % px)
            sunk[at] = np.maximum(sunk[at], deep * rng.uniform(.6, 1) * ease(-d, -.05, .5 * r))
    q = rng.uniform(0, WIDE, (int((WIDE / .27) ** 2), 2))                    # the foam: air spaces of about a quarter of a millimeter
    near, _ = cKDTree(q, boxsize=WIDE).query(np.stack([x, y], -1).reshape(-1, 2) % WIDE, k=2, workers=3)
    foam = ease(near[:, 1] - near[:, 0], .0, .12).reshape(px, px).astype(np.float32)
    c = np.tile(base.astype(np.float32), (px, px, 1))
    c = put(c, mix(base, rgb('#f6d9c8'), .4), .5 * (1 - foam))               # its walls
    c = put(c, base * .68, .42 * foam * ease(soft(.3, 55), -.8, 1.4))
    c = put(c, base * rgb('#e8b4a8'), .2 * ease(soft(1.1, 56), 0, 2))
    slope = np.roll(sunk, -1, 0) - np.roll(sunk, 1, 0) + .5 * (np.roll(sunk, -1, 1) - np.roll(sunk, 1, 1))      # lit from above and the left
    c = put(c, base * rgb('#6a3f3c'), .8 * sunk)
    c = c * (1 + .7 * (-slope).clip(-.25, .25))[..., None]
    ragged = .07 * soft(.22, 57), .07 * soft(.22, 58)

    def tube(cx, cy, long, wide, turn, bend, thin, open_):
        """A tube that the cut meets lengthwise: a pale wall that tapers to one end, with the hollow showing as a slit where it is wide enough."""
        u, w = round_(x + ragged[0] - cx), round_(y + ragged[1] - cy)
        a, b = u * np.cos(turn) + w * np.sin(turn), w * np.cos(turn) - u * np.sin(turn)
        b = b + bend * a * a / long * .4
        half = wide * (1 - thin * (a / long).clip(-1, 1)) * (1 + .22 * np.sin(5 * a / wide ** .5 + cx) * np.sin(2.3 * a + cy))
        d = np.hypot(np.maximum(np.abs(a) - long, 0), b) - half
        out = put(c, base * rgb('#7a4640'), .5 * (1 - ease(d, 0, .22)) * ease(b, -.2 * wide, wide))      # its shadow
        out = put(out, '#efd6bd', .92 * (1 - ease(d, -.09, .04)))
        out = put(out, '#d8ab92', .5 * (1 - ease(d, -.3 * wide - .1, -.02)))
        slit = np.hypot(np.maximum(np.abs(a + .15 * long) - open_ * long, 0), b - .1 * wide) - .42 * half
        return put(out, base * rgb('#6b3a36'), .85 * (1 - ease(slit, -.08, .03))) if open_ else out
    for _ in range(80):                                                      # ticks: the smallest ones
        c = tube(*rng.uniform(0, WIDE, 2), rng.uniform(.1, .5), rng.uniform(.03, .075), rng.uniform(0, 6.28), rng.uniform(-.8, .8), .6, 0)
    spots = []
    while len(spots) < 17:                                                   # the larger ones keep clear of each other
        cx, cy = rng.uniform(0, WIDE, 2)
        if all(np.hypot(round_(cx - a), round_(cy - b)) > 4.1 for a, b in spots):
            spots.append((cx, cy))
    for i, (cx, cy) in enumerate(spots):
        turn = rng.uniform(0, 6.28)
        if i < 12:
            long, wide = rng.uniform(.6, 2.6), rng.uniform(.13, .4)
            open_ = rng.uniform(.3, .7) if wide > .24 else 0
            if i % 3 == 0:                                                   # with a side branch
                k0, t2 = rng.uniform(-.2, .5) * long, turn + rng.uniform(.6, 1.1) * rng.choice([-1, 1])
                l2 = .55 * long
                c = tube(cx + k0 * np.cos(turn) + l2 * np.cos(t2), cy + k0 * np.sin(turn) + l2 * np.sin(t2), l2, .6 * wide, t2, 0, .6, 0)
            c = tube(cx, cy, long, wide, turn, rng.uniform(-.7, .7), rng.uniform(.3, .75), open_)
        else:                                                                # cut across or aslant; two with their artery
            for dx, r, wall in ((0, rng.uniform(.3, .62), .13), (1, .3, .06))[:2 if i < 14 else 1]:
                u, w = round_(x + ragged[0] - cx - dx * 1.1 * np.cos(turn)), round_(y + ragged[1] - cy - dx * 1.1 * np.sin(turn))
                t, flat = turn + .8, rng.uniform(1.1, 2.1)
                a, b = u * np.cos(t) + w * np.sin(t), w * np.cos(t) - u * np.sin(t)
                an = np.arctan2(b, a / flat)
                d = np.hypot(a / flat, b) - r * (1 + .1 * np.sin(2 * an + cx) + .07 * np.sin(3 * an + cy))
                c = put(c, '#ecd2b8', .95 * (1 - ease(d, -.03, .07)))
                c = put(c, base * rgb('#5c302d'), .95 * (1 - ease(d + wall, -.04, .05)))
    c = c * (1 + .03 * soft(.07, 54))[..., None]
    Image.fromarray((c.clip(0, 1) * 255 + .5).astype(np.uint8)).save(f'{TMP}/paint-sponge-{k}.png')


PALETTE = ['#ead2b0', '#a5533f', '#8fa9d6', '#22396a', '#dd8f86', '#6e1b1a', '#4a1c15', '#1c2f5c', '#5a1614']          # walls and hollows of cut tubes: bronchus, artery, vein; what fills them where they are not hollow

if __name__ == '__main__':
    size = float(sys.argv[1]) if len(sys.argv) > 1 else 1.
    done, vessels = lobes_and_segments(size)
    done.update(windpipe(size, vessels))
    cut_wall()
    for k in TINT:
        sponge(k, int(512 * size))
    say('painted the cut faces')
    Image.fromarray((np.stack([rgb(c) for c in PALETTE])[None].repeat(8, 0).repeat(8, 1) * 255 + .5).astype(np.uint8)).save(f'{TMP}/paint-palette.png')
    np.savez_compressed(f'{TMP}/paint.npz', **{k: a.astype(np.float32 if a.dtype.kind == 'f' else np.int32) for k, a in done.items()})
