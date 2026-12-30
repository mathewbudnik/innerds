"""Step 1 of the liver: its outline as one block of signed distances, and the borders of its nine pieces.

    python3 models/inside/liver/room.py [step in mm, .8]        writes tmp/room.npz

The eight solids of BodyParts3D are joined and their grooves closed; vena cava, gallbladder, the gate with its vessels, and the cleft of the round
ligament are taken out of the one solid that this gives. The borders are the planes of look.md, section 4: each bends so that the vein that runs in it
lies in it, and sways a little everywhere else. Lengths in mm; below 0 is inside.
"""
import sys, time
import numpy as np
from numba import njit, prange
from scipy import ndimage as nd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from blocks import Box, TMP, HERE, blur, capsules, ease, far, fill, mix, soft
from plan import BORDERS, LEFT_VEIN_END, LEFT_VEIN_HALF, LINES, PIECES, ROUND, VENOSUM, WAVE, curve, noise, unit
sys.path.insert(0, f'{HERE}/../../../tools')
import bp3d  # noqa: E402

LO, HI = (-124, -212, 1016), (104, -34, 1194)
SEGMENTS = ['FJ2816', 'FJ2818', 'FJ2819', 'FJ2820', 'FJ2821', 'FJ2822', 'FJ2823', 'FJ2824']
NECK, GROW, SWING, LIFT = np.array([-28, -136, 1090.]), 1.1, 15., 3.          # the gallbladder: look.md section 3, item 7
WIDE, FINE = 170., 2.                                                         # half width and step of the sheets that hold the borders' waves
BEHIND = -113.
CLEFT, SLOT = 20., 2.3                                                        # how deep the cleft of the round ligament is, half its width
t0 = time.time()
say = lambda *a: print(f'{time.time() - t0:5.0f} s ', *a, flush=True)


def solid(box, ids):
    v, f = bp3d.arrays(ids)
    return fill(box, np.asarray(v, float) * 1000, np.asarray(f))


def smax(a, b, k):
    """The larger of two blocks, the edge between them rounded over k mm."""
    return np.maximum(a, b) + np.maximum(k - np.abs(a - b), 0) ** 2 / (4 * k)


def chain(box, p, r, k=0., start=60.):
    return capsules(box, p[:-1], p[1:], r[:-1], r[1:], k, start)[0]


def gallbladder_moved(v):
    """BodyParts3D's gallbladder, in the place and size that look.md gives it."""
    q = (v - NECK) * GROW
    a = np.radians(SWING)
    q = q @ np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]])
    way = q[np.linalg.norm(q, axis=1).argmax()]
    side = unit(np.cross([0, 0, 1.], way))                                    # tip up: turned about the level line across it
    b = np.radians(-LIFT)
    q = q * np.cos(b) + np.cross(side, q) * np.sin(b) + side * (q @ side)[:, None] * (1 - np.cos(b))
    return q + NECK


# ------------------------------------------------------------------ the outline
def outline(h):
    box = Box(LO, HI, h)
    whole = np.zeros(box.n, bool)
    for i in SEGMENTS:
        whole |= solid(box, i)
    before = whole.sum() * h ** 3 / 1000
    edt = lambda a: nd.distance_transform_edt(a, sampling=h)
    shut = lambda a, r: edt(edt(~a) <= r) > r                                # grown by r and shrunk again
    closed = shut(whole, 1.6)
    pits = shut(closed, 4.5) & (edt(shut(closed, 14)) > 7)                   # tunnels of vessels deep inside
    whole = nd.binary_fill_holes(closed | pits)
    part, n = nd.label(whole)
    whole = part == np.bincount(part.ravel())[1:].argmax() + 1
    say('joined', round(before), 'then', round(whole.sum() * h ** 3 / 1000), 'ml,', n, 'pieces')
    near, even = soft(whole, 1.2, h), soft(whole, 3.4, h)
    apart = np.abs(near.clip(-4, 4) - even.clip(-4, 4))
    W = mix(even.clip(-6, 6), near.clip(-6, 6), ease(blur(apart, 1.6, h), .6, 1.7))      # evened out where that moves it little: thin edges stay
    return box, np.where(np.abs(W) < 3, W, far(W < 0, h))


def taken_out(box, W):
    """Cava, gallbladder, gate and clefts."""
    h = box.h
    c = curve(LINES['cava'][2], 2.)
    W = smax(W, .35 - chain(box, c[:, :3], c[:, 3]), 1.6)
    v, f = bp3d.arrays('FJ2817')
    v = gallbladder_moved(np.asarray(v, float) * 1000)
    G = soft(fill(box, v, np.asarray(f)), 1.4, h)
    G = np.where(np.abs(G) < 2.5, G, far(G < 0, h))
    say('gallbladder', round((G < 0).sum() * h ** 3 / 1000, 1), 'ml, of it in the liver', round(100 * ((G < 0) & (W < 0)).sum() / (G < 0).sum(), 1), '%')
    W = smax(W, .3 - G, 2.)
    # the gate: a hollow round the trunks, open below, that narrows round the first stretch of each branch
    a, b, ra, rb = [], [], [], []
    for k, more in (('portal trunk', 2.6), ('artery trunk', 2.), ('duct trunk', 2.), ('portal right', 2.4), ('portal left', 2.4), ('artery right', 1.8), ('artery left', 1.8), ('duct right', 1.8), ('duct left', 1.8)):
        p = np.array(LINES[k][2], float)
        up = LINES[k][1]
        if up:
            p = np.concatenate([np.array(LINES[up][2][-1:], float), p])
        p = curve(p, 1.5)
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p[:, :3], axis=0), axis=1))]
        r = p[:, 3] + (more if up is None else more * (1 - ease(s, 2, 15)) + .25)
        keep = np.arange(len(p)) if up is None else np.flatnonzero(s < 24)
        a.append(p[keep[:-1], :3]); b.append(p[keep[1:], :3]); ra.append(r[keep[:-1]]); rb.append(r[keep[1:]])
    a, b, ra, rb = (np.concatenate(x) for x in (a, b, ra, rb))
    gate = capsules(box, a, b, ra, rb, 3.)[0]
    for down, less in ((5, .6), (10, 1.2)):                                  # open below
        low = (a[:, 2] < 1121) & (a[:, 2] > 1098)
        gate = np.minimum(gate, capsules(box, a[low] - [0, 0, down], b[low] - [0, 0, down], (ra[low] - less).clip(1), (rb[low] - less).clip(1), 3.)[0])
    W = smax(W, -blur(gate, 1., h), 3.)
    # the cleft of the round ligament: a narrow gap that runs up from the under side, wider at its mouth, shallower at the front edge
    p = snapped(box, W, curve(ROUND, 1.))
    p = np.concatenate([p[:1] + [[-.6, -14, -5]], p])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    deep = CLEFT * np.interp(s, [0, 14, 26, 50, s[-1] - 4, s[-1]], [.55, .6, 1., 1., .55, .3])
    x, y, z = box.axis(0), box.axis(1).ravel(), box.axis(2)
    order = np.argsort(p[:, 1])
    along = lambda a: nd.gaussian_filter1d(np.interp(y, p[order, 1], a[order]), 3 / h).astype(np.float32)[None, :, None]
    mid, roof, floor = along(p[:, 0]), along(p[:, 2] + deep), along(p[:, 2])
    mid = mid + (1.1 * np.sin(y / 8.) + .5 * np.sin(y / 3.7 + 1)).astype(np.float32)[None, :, None] + .8 * np.sin(z / 7.)
    end = (y - p[-1, 1]).astype(np.float32)[None, :, None]
    wide = SLOT * (.75 + .3 * ease(roof - z, 7, 0)) + 3.2 * ease(floor + 5 - z, 0, 13) + .5 * ease(roof - z, 8, 16)      # room for the cord at its roof, open lips below
    side = np.abs(x - mid) - wide
    round_ = np.sqrt(np.maximum(side + 2, 0) ** 2 + np.maximum(z - roof + 2, 0) ** 2) - 2      # its roof is round
    slot = smax(np.maximum(round_, np.maximum(side, z - roof)), end - 1, 9.)      # and so is its back end
    W = smax(W, -slot, 3.)
    y_ = np.arange(-200., p[-1, 1], 1.)                                      # the line of the cord, close under the roof
    j = (y_ - box.lo[1]) / h
    at = lambda a: np.interp(j, np.arange(box.n[1]), a.ravel())
    top = at(roof) - 3.
    cord = np.stack([at(along(p[:, 0])) + 1.1 * np.sin(y_ / 8.) + .5 * np.sin(y_ / 3.7 + 1) + .8 * np.sin(top / 7.), y_, top], 1)
    # a groove for the cord behind it
    p = snapped(box, W, curve(VENOSUM, 1.5))
    W = smax(W, -chain(box, p, np.full(len(p), 2.2)), 2.)
    part, n = nd.label(W < 0)
    if n > 1:
        W = np.where((W < 0) & (part != np.bincount(part.ravel())[1:].argmax() + 1), .5, W)
    return np.where(np.abs(W) < 1.5, W, far(W < 0, h)), G, cord


def slope(box, a, p, e=.8):
    return np.stack([box.at(a, p + d) - box.at(a, p - d) for d in np.eye(3) * e], 1) / (2 * e)


def snapped(box, W, p, off=0.):
    """Points brought onto the skin, `off` mm above it."""
    p = np.asarray(p, float).copy()
    for _ in range(12):
        g = slope(box, W, p)
        p -= g * ((box.at(W, p) - off) / np.einsum('ij,ij->i', g, g).clip(.3))[:, None] * .8
    return p


# ------------------------------------------------------------------ the borders
def frame(name):
    p, n = (np.array(x, float) for x in BORDERS[name])
    n = unit(n)
    u = unit(np.cross([0, 0, 1.], n)) if abs(n[2]) < .9 else np.array([1., 0, 0])
    u = unit(u - (u @ n) * n)
    return p, n, u, np.cross(n, u)


def left_vein(box, W):
    """Where the left hepatic vein goes on from its first stretch: from there into the border between 2 and 3 and along it, as deep inside as it can."""
    start = np.array(LINES['vein left'][2][-1][:3])
    step = 2.
    lo, hi = np.array([4, -196, 1116.]), np.array([76, -126, 1172.])
    ax = [np.arange(a, b + step, step) for a, b in zip(lo, hi)]
    n = tuple(len(a) for a in ax)
    q = np.stack(np.meshgrid(*ax, indexing='ij'), -1).reshape(-1, 3)
    p0, nn, _, _ = frame('2/3')
    d, deep = (q - p0) @ nn, -box.at(W, q)
    off = np.linalg.norm(q - start, axis=1)
    cost = 1 + .5 * (d / 5) ** 2 * ease(off, 4, 34) + 9 * np.exp(-(deep - 4) / 2.2).clip(0, 30)
    idx = np.arange(len(q)).reshape(n)
    rows, cols, w = [], [], []
    for a in range(-1, 2):
        for b in range(-1, 2):
            for c in range(-1, 2):
                if (a, b, c) <= (0, 0, 0):
                    continue
                s = lambda t, m: (slice(max(-t, 0), m - max(t, 0)), slice(max(t, 0), m - max(-t, 0)))
                (i0, i1), (j0, j1), (k0, k1) = s(a, n[0]), s(b, n[1]), s(c, n[2])
                x, y = idx[i0, j0, k0].ravel(), idx[i1, j1, k1].ravel()
                rows.append(x); cols.append(y); w.append((cost[x] + cost[y]) / 2 * step * (a * a + b * b + c * c) ** .5)
    g = coo_matrix((np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))), shape=(len(q),) * 2).tocsr()
    a, b = np.linalg.norm(q - start, axis=1).argmin(), np.linalg.norm(q - np.array(LEFT_VEIN_END), axis=1).argmin()
    _, prev = dijkstra(g, False, a, return_predecessors=True)
    way = [b]
    while way[-1] != a:
        way.append(prev[way[-1]])
    p = np.concatenate([[start], q[way[::-1]][2:]])
    for _ in range(25):
        p[1:-1] = .5 * p[1:-1] + .25 * (p[:-2] + p[2:])
    p = p[:np.flatnonzero(-box.at(W, p) > 4.5)[-1] + 1]                      # not into the thin edge
    r = np.linspace(LINES['vein left'][2][-1][3], LEFT_VEIN_HALF, len(p))
    return np.concatenate([p, r[:, None]], 1)


def sheets(box, W, veins):
    """The waves of the borders: how far each lies from its plane, on a square sheet of points."""
    n = int(2 * WIDE / FINE) + 1
    at = -WIDE + FINE * np.arange(n)
    U, V = np.meshgrid(at, at, indexing='ij')
    out, frames = [], []
    for i, name in enumerate(BORDERS):
        p, nn, u, v = frame(name)
        flat = p + U[..., None] * u + V[..., None] * v
        w = WAVE[name] * (noise(flat, 52, 3 + i) + .35 * noise(flat, 21, 30 + i))
        if name in veins:
            q = veins[name]
            a, b, d = (q - p) @ u, (q - p) @ v, (q - p) @ nn
            d = d - nd.map_coordinates(w, [(a + WIDE) / FINE, (b + WIDE) / FINE], order=1)
            K = lambda x, y: np.exp(-((x[:, None] - a) ** 2 + (y[:, None] - b) ** 2) / (2 * 19. ** 2))
            c = np.linalg.solve(K(a, b) + .03 * np.eye(len(a)), d)
            add = (K(U.ravel(), V.ravel()) @ c).reshape(n, n)
            w = w + add
            say(f'{name:6s} bends by', d.min().round(1), 'to', d.max().round(1), 'mm; what is left at the vein', np.abs(K(a, b) @ c - d).max().round(2))
        out.append(w)
        frames.append(np.stack([p, nn, u, v]))
    return np.array(frames), np.array(out, np.float32)


@njit(fastmath=True)
def border(k, x, y, z, P, S, wide, fine):
    a, b, c = x - P[k, 0, 0], y - P[k, 0, 1], z - P[k, 0, 2]
    d = a * P[k, 1, 0] + b * P[k, 1, 1] + c * P[k, 1, 2]
    u = (a * P[k, 2, 0] + b * P[k, 2, 1] + c * P[k, 2, 2] + wide) / fine
    v = (a * P[k, 3, 0] + b * P[k, 3, 1] + c * P[k, 3, 2] + wide) / fine
    n = S.shape[1]
    i, j = min(max(int(u), 0), n - 2), min(max(int(v), 0), n - 2)
    s, t = min(max(u - i, 0.), 1.), min(max(v - j, 0.), 1.)
    d -= (S[k, i, j] * (1 - t) + S[k, i, j + 1] * t) * (1 - s) + (S[k, i + 1, j] * (1 - t) + S[k, i + 1, j + 1] * t) * s
    return min(d, max(BEHIND - y, x + 8)) if k == 0 else d                   # behind the cava the left side has no share


@njit(parallel=True, fastmath=True)
def behind_gate(C, P, S, wide, fine, lo, h, line):
    """The quadrate lobe ends at the gate: what the planes would leave of 4b behind the portal vein goes to the caudate lobe."""
    nx, ny, nz = C.shape
    out = C.copy()
    for i in prange(nx):
        x = lo[0] + i * h
        if x < -70 or x > 30:
            continue
        front = np.interp(x, line[:, 0], line[:, 1])
        for j in range(ny):
            y = lo[1] + j * h
            if y < front - 6 or y > -100:
                continue
            for k in range(nz):
                z = lo[2] + k * h
                r = max(front - y, border(5, x, y, z, P, S, wide, fine), -border(0, x, y, z, P, S, wide, fine), border(2, x, y, z, P, S, wide, fine))
                c = C[i, j, k]
                g = max(2. - abs(c - r), 0.) / 2.
                out[i, j, k] = min(c, r) - g * g * .5
    return out


@njit(fastmath=True)
def piece(w, c, x, y, z, P, S, wide, fine):
    """Which piece a point lies in, 0 outside (see PIECES in plan.py)."""
    if w >= 0:
        return 0
    if c < 0:
        return 1
    if border(0, x, y, z, P, S, wide, fine) > 0:
        if border(2, x, y, z, P, S, wide, fine) > 0:
            return 2 if border(6, x, y, z, P, S, wide, fine) > 0 else 3
        return 4 if border(5, x, y, z, P, S, wide, fine) > 0 else 5
    if border(1, x, y, z, P, S, wide, fine) > 0:
        return 9 if border(3, x, y, z, P, S, wide, fine) > 0 else 6
    return 8 if border(4, x, y, z, P, S, wide, fine) > 0 else 7


@njit(parallel=True, fastmath=True)
def pieces(W, C, P, S, wide, fine, lo, h):
    nx, ny, nz = W.shape
    out = np.zeros((nx, ny, nz), np.uint8)
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                out[i, j, k] = piece(W[i, j, k], C[i, j, k], lo[0] + i * h, lo[1] + j * h, lo[2] + k * h, P, S, wide, fine)
    return out


def main(h):
    box, W = outline(h)
    W, G, cord = taken_out(box, W)
    caudate = solid(box, SEGMENTS[0])
    others = np.zeros(box.n, bool)
    for i in SEGMENTS[1:]:
        others |= solid(box, i)
    C = blur((far(caudate, h) - far(others & ~caudate, h)) / 2, 2.2, h)
    vein = left_vein(box, W)
    say('left vein goes on for', round(float(np.linalg.norm(np.diff(vein[:, :3], axis=0), axis=1).sum()), 1), 'mm, least depth', (-box.at(W, vein[:, :3])).min().round(1))
    line = lambda k: curve(np.array(LINES[k][2], float), 4.)[:, :3]
    off = np.linalg.norm(vein[:, :3] - vein[0, :3], axis=1)
    P, S = sheets(box, W, {'main': line('vein middle'), 'right': np.concatenate([line('vein right')[2:], line('vein right upper')]), '2/3': vein[off > 26, :3][::2]})
    C = behind_gate(C, P, S, WIDE, FINE, box.lo, h, np.array([(-60, -138), (-31, -141.6), (-18, -142.5), (-13.2, -149.8), (-8.5, -152.6), (-3, -154.6), (2, -156.4), (12, -160.)]))
    lab = pieces(W, C, P, S, WIDE, FINE, box.lo, h)
    for k in range(1, 10):                                                   # crumbs go to the piece they touch most
        part, n = nd.label(lab == k)
        main_ = np.bincount(part.ravel())[1:].argmax() + 1
        for i, at in enumerate(nd.find_objects(part), 1):
            if i != main_:
                at = tuple(slice(max(q.start - 1, 0), q.stop + 1) for q in at)
                own = part[at] == i
                side = lab[at][nd.binary_dilation(own) & ~own]
                side = side[(side > 0) & (side != k)]
                lab[at][own] = np.bincount(side).argmax() if len(side) else 0
    size = np.bincount(lab.ravel(), minlength=10) * h ** 3 / 1000
    say('whole', round(size[1:].sum(), 1), 'ml')
    for k in range(1, 10):
        part, n = nd.label(lab == k)
        s = np.sort(np.bincount(part.ravel())[1:])[::-1] * h ** 3 / 1000
        print(f'   {PIECES[k]:14s} {size[k]:6.1f} ml  {100 * size[k] / size[1:].sum():4.1f} %   loose bits', n - 1, [round(float(x), 2) for x in s[1:4]])
    np.savez_compressed(f'{TMP}/room.npz', lo=box.lo, h=h, n=box.n, W=W.astype(np.float16), C=C.astype(np.float16), G=G.astype(np.float16), P=P, S=S, vein=vein, cord=cord, lab=lab)
    say('written')


def load():
    """The room as the later steps use it."""
    z = np.load(f'{TMP}/room.npz')
    box = Box(z['lo'], z['lo'], float(z['h']))
    box.n = tuple(int(x) for x in z['n'])
    return box, z['W'].astype(np.float32), z['C'].astype(np.float32), z


if __name__ == '__main__':
    main(float(sys.argv[1]) if len(sys.argv) > 1 else .8)
