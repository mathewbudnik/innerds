"""Step 5 of the liver: the gallbladder with its duct, in two halves, and the vessels on it.

    python3 models/inside/liver/bile.py [step in mm, .3]        writes tmp/bile.npz and the pictures tmp/gall.png, tmp/lining.png, tmp/lining-relief.png

The outside is BodyParts3D's gallbladder, moved and enlarged as look.md says (room.py). Wall, lining, folds and duct are built from measurements: wall 2 mm,
duct 4.5 mm wide with a bore of 3 and six crescent folds. The vessels on the wall and the honeycomb inside are painted (atlas, painted). The cut runs along its length, between the side that lies in the liver and the free under side.
"""
import sys, time
import numpy as np
from numba import njit
from PIL import Image
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from blocks import Box, TMP, HERE, blur, capsules, ease, far, fill, mix, soft, surface, thin, tidy, unit, used
from plan import CYSTIC, LINES, curve, noise
from room import gallbladder_moved, smax
from tubes import SIDES
sys.path.insert(0, f'{HERE}/../../../tools')
import bp3d  # noqa: E402

THICK, BORE = 2., 1.5                                                        # the wall of the sac; half the width of the duct's hollow
NECK = [(-45, -147, 1076, 8), (-42, -142.8, 1079.8, 6.2), (-38.4, -140.8, 1083.2, 4.6), (-34.9, -141.2, 1085.7, 3.3), (-31.9, -143, 1086.4, 2.5)]      # the sac narrows into its duct, which turns back and down
FOLDS = [(.5, .56, 1.45, .3, .5), (5.5, .5, -1.8, .45, .38), (9.5, .45, 1.2, .45, .34)]      # where the neck begins, and in it: mm along it, share of the hollow it shuts, turn, slant, half thickness
CRESCENTS = 6
MESH, GREEN = 1.7, '#6f7f3a'                                                 # mm from one large mesh of the lining to the next; the code of the bile ducts
DUCT = np.array([*CYSTIC, (-28.55, -128.1, 1069.9, 2.36)], float)            # it goes on a little into the bile duct, so that no crack shows where it joins
DUCT[-2, 3] = 2.36
FREE = unit(np.array([.85, .2, -.36]))                                       # which way the half looks that swings open: left, and a little down
t0 = time.time()
say = lambda *a: print(f'{time.time() - t0:5.0f} s ', *a, flush=True)
rng = np.random.default_rng(12)


def middle():
    """The line through sac, neck and duct, with half widths, and the way across the cut at each of its points."""
    sac = np.array([(-42.4, -186, 1054.6, 5), (-44.2, -180.3, 1058.6, 9), (-46.2, -172, 1062.6, 10), (-47.6, -163, 1066.8, 10), (-47.2, -154, 1071.4, 9)])
    p = curve(np.concatenate([sac, np.array(NECK), DUCT[1:]]), .5)
    t = unit(np.gradient(p[:, :3], axis=0))
    m = unit(mix(FREE, np.array([1., 0, 0]), ease(p[:, 1], -152, -141)[:, None]))
    return p, t, unit(m - np.einsum('ij,ij->i', m, t)[:, None] * t)


def shape(h):
    p, t, n = middle()
    d = DUCT
    v, f = bp3d.arrays('FJ2817')
    v = gallbladder_moved(np.asarray(v, float) * 1000)
    lo = np.minimum(v.min(0), d[:, :3].min(0) - 3) - 2.5
    hi = np.maximum(v.max(0), d[:, :3].max(0) + 3) + 2.5
    box = Box(lo, hi, h)
    say('block', box.n)
    G = soft(fill(box, v, np.asarray(f)), 1.4, h)
    G = np.where(np.abs(G) < 2.5, G, far(G < 0, h))
    neck, duct = curve(np.array(NECK), .7), curve(d, .5)
    x = [box.axis(i) for i in range(3)]
    G = smax(G, .45 * (x[0] + 41) + .35 * (x[1] + 143) + .82 * (x[2] - 1080.5), 3.)      # the source's ragged upper end gives way to a neck
    N = capsules(box, neck[:-1, :3], neck[1:, :3], neck[:-1, 3], neck[1:, 3], 1.)[0]
    D = capsules(box, duct[:-1, :3], duct[1:, :3], duct[:-1, 3], duct[1:, 3], .5)[0]
    k = 3.
    join = lambda a, b, k: -smax(-a, -b, k)
    O = join(join(G, N, 4.), D, 1.2)
    O = O - .10 * (noise(np.stack(np.broadcast_arrays(*x), -1), 9, 5)).astype(np.float32) * ease(O, -3, 0)      # never quite even
    true = np.where(np.abs(O) < 1.2, O, far(O < 0, h))
    bore = capsules(box, duct[:-1, :3], duct[1:, :3], np.interp(np.arange(len(duct) - 1), [0, 8], [1.7, BORE]), np.full(len(duct) - 1, BORE), .4)[0]
    inner = np.interp(neck[:, 3], [2.5, 8], [1.7, 6])
    I = join(join(blur(true + THICK, .8, h), capsules(box, neck[:-1, :3], neck[1:, :3], inner[:-1], inner[1:], 1.)[0], 2.), bore, .8)

    q = np.stack(np.broadcast_arrays(*x), -1)
    def fold(c, way, side, slant, half, r, share):
        """A crescent that stands into the hollow from one side of it."""
        across = np.cross(way, side)
        m = unit(way + slant * across)
        e = q - c
        flat = np.abs(e @ m) - half * (1.15 - .35 * ease(e @ side, r, -r))
        edge = -(e @ side) + r * (1 - 2 * share) + .10 * (e @ across) ** 2 / r      # a hollow free edge
        near = np.linalg.norm(e, axis=-1) - 1.9 * r
        return np.maximum(smax(flat, edge, .3), near).astype(np.float32)
    first = np.linalg.norm(p[:, :3] - np.array(NECK[1][:3]), axis=1).argmin()
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p[:, :3], axis=0), axis=1))]
    for at, share, turn, slant, half in FOLDS:
        j = np.abs(s - s[first] - at).argmin()
        side = np.cos(turn) * n[j] + np.sin(turn) * np.cross(t[j], n[j])
        r = max(np.interp(p[j, 3], [2.5, 8], [1.7, 6]), 1.7)
        I = smax(I, -fold(p[j, :3], t[j], side, slant, half, r, share), .35)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(duct[:, :3], axis=0), axis=1))]
    dt = unit(np.gradient(duct[:, :3], axis=0))
    for i in range(CRESCENTS):                                               # set askew, turned on from one to the next; no true spiral
        j = np.abs(s - (3 + (s[-1] - 12) * i / (CRESCENTS - 1))).argmin()
        w = unit(np.cross(dt[j], [.3, .5, .81]))
        a = 2.2 * i + rng.uniform(-.4, .4)
        side = np.cos(a) * w + np.sin(a) * np.cross(dt[j], w)
        I = smax(I, -fold(duct[j, :3], dt[j], side, rng.uniform(.35, .65) * rng.choice([-1, 1]), .24, BORE, rng.uniform(.5, .62)), .2)
    # the cut: a sheet through the middle line, that turns with it
    near = np.argwhere(O < 2 * h)
    y = box.lo + near * h
    tree = cKDTree(p[:, :3])
    dist, idx = tree.query(y, k=8, workers=3)
    w = 1 / (dist - dist[:, :1] + .4) ** 2
    w /= w.sum(1, keepdims=True)
    H = np.full(box.n, 9., np.float32)
    H[tuple(near.T)] = np.einsum('ij,ij->i', w, np.einsum('ijk,ijk->ij', y[:, None] - p[idx, :3], n[idx]))
    c = p[np.abs(p[:, 1] + 163).argmin(), :3]                                # through the sac it is flat
    H = np.where(O < 2 * h, mix(H, sum((x[i] - c[i]) * FREE[i] for i in range(3)).astype(np.float32), ease(x[1], -146, -154)), H)
    H = np.where(O < 1.5 * h, blur(np.where(O < 2 * h, H, 0), 1., h) / blur((O < 2 * h).astype(np.float32), 1., h).clip(.05), H)
    way = unit(duct[-1, :3] - duct[-4, :3])
    E = sum((x[i] - duct[-1, i]) * way[i] for i in range(3)).astype(np.float32)
    E = np.where(sum((x[i] - duct[-1, i]) ** 2 for i in range(3)) < 25, E, -9.).astype(np.float32)
    return box, O.astype(np.float32), I.astype(np.float32), H, E, true


def vessels(box, O, H):
    """The cystic artery's two branches and what they give off, drawn on the wall: grown by rule toward evenly spread spots."""
    slope = lambda q: unit(np.stack([box.at(O, q + e) - box.at(O, q - e) for e in np.eye(3) * .5], 1))

    def onto(q, up=.05):
        for _ in range(6):
            q = q - slope(q) * (box.at(O, q) - up)[:, None]
        return q
    root = np.array(LINES['artery cystic'][2][-1][:3])
    P, R, U = [root], [.75], [-1]

    def line(up, pts, r0, r1):
        q = curve(np.concatenate([np.array(P[up])[None], np.array(pts, float)]), 1.8)[1:]
        q = onto(q)
        for i, x in enumerate(q):
            P.append(x); R.append(mix(r0, r1, i / max(len(q) - 1, 1))); U.append(up)
            up = len(P) - 1
        return up
    free = line(0, [(-37, -147, 1081), (-37, -153, 1072), (-36, -161, 1064), (-37, -171, 1058), (-39, -180, 1053)], .56, .3)
    deep = line(0, [(-40, -146, 1085), (-46, -150, 1082), (-53, -157, 1076), (-57, -165, 1071), (-56, -174, 1066)], .5, .28)
    # spots spread over the wall
    at = np.argwhere(np.abs(O) < .6 * box.h)
    q = box.lo + at[rng.permutation(len(at))[:20000]] * box.h
    q = q[(q[:, 0] < -36)]
    spots = []
    for x in q:
        if all(((x - y) ** 2).sum() > 3.7 ** 2 for y in spots):
            spots.append(x)
        if len(spots) > 300:
            break
    spots = onto(np.array(spots))
    main = np.array(P)
    order = cKDTree(main).query(spots)[0].argsort()
    for x in spots[order]:
        A = np.array(P)
        way = unit(A - A[np.maximum(U, 0)])
        d = x - A
        L = np.linalg.norm(d, axis=1)
        c = np.einsum('ij,ij->i', d, way) / L.clip(1e-6)
        cost = L * (1 + .9 * np.maximum(.55 - c, 0)) + 2 * (np.arange(len(A)) < 4)
        up = int(cost.argmin())
        if L[up] < 1.5 or L[up] > 16:
            continue
        a, n = A[up], int(max(round(L[up] / 1.6), 1))
        side = np.cross(slope(a[None])[0], unit(x - a))
        bow = rng.uniform(-.14, .14) * L[up]
        r = min(.74 * R[up], .26)
        for i in range(1, n + 1):
            s = i / n
            q = a + (x - a) * s + side * (bow * np.sin(np.pi * s) + rng.uniform(-.18, .18) * (i < n))
            P.append(onto(q[None])[0]); R.append(max(r * (1 - .5 * s), .05)); U.append(up)
            up = len(P) - 1
    P, R, U = np.array(P), np.array(R), np.array(U)
    far_ = np.zeros(len(P))
    for i in range(1, len(P)):
        far_[i] = far_[U[i]] + np.linalg.norm(P[i] - P[U[i]])
    stem = np.flatnonzero((far_ < 11) & (np.arange(len(P)) < len(main)))      # only the first stretch stands out from the wall; it sinks in, and from there on it is painted
    new = np.full(len(P), -1)
    new[stem] = np.arange(len(stem))
    return (P[stem], (R * (1 - ease(far_, 3, 10.5)))[stem].clip(.02), np.where(U[stem] < 0, -1, new[U[stem]]), onto), (P, R, U)


# ------------------------------------------------------------------ the pictures: the wall outside and the lining, rolled out along the middle line
PX, WIDE_, TALL_, LOW = 9.6, 1024, 512, -9.5                                 # points a mm along it; size of the picture of one half; where it starts


def flat():
    """The middle line moved into the plane of the cut, as far as the sac goes: so each half ends at the tip in just half a turn."""
    p, t, n = middle()
    c = p[np.abs(p[:, 1] + 163).argmin(), :3]
    p[:, :3] -= ((1 - ease(p[:, 1], -154, -146)) * ((p[:, :3] - c) @ FREE))[:, None] * FREE
    t = unit(np.gradient(p[:, :3], axis=0))
    return p, t, unit(n - np.einsum('ij,ij->i', n, t)[:, None] * t)


def rolled(q, half):
    """Where points of one half lie in the picture (u and v, 0 to 1), how far along the middle line, and how wide the sac is there."""
    p, t, n = flat()
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p[:, :3], axis=0), axis=1))]
    k = int(np.searchsorted(s, 8))                                           # from here on toward the tip it is a round end
    out = np.empty((len(q), 4))
    for part in np.array_split(np.arange(len(q)), len(q) // 3000 + 1):
        j = (np.linalg.norm(q[part, None] - p[None, :, :3], axis=2) - p[:, 3]).argmin(1).clip(k)
        e = q[part] - p[j, :3]
        side = n[j] * (-1 if half == 0 else 1)
        a = np.arctan2(np.einsum('ij,ij->i', e, np.cross(t[j], side)), np.einsum('ij,ij->i', e, side))
        far_ = np.einsum('ij,ij->i', e, t[j])
        along = s[j] + np.where((j == k) & (far_ < 0), -10 * np.arctan2(-far_, np.linalg.norm(e - far_[:, None] * t[j], axis=1)), far_)      # round its tip, like degrees of latitude
        out[part] = np.stack([(along - LOW) * PX / WIDE_, np.clip(.5 + a / (1.24 * np.pi), .003, .997), along, p[j, 3]], 1)
    return out


@njit
def _spread(uv, V, F, wide, tall):
    """The place in the body of each point of the picture."""
    out = np.full((tall, wide, 3), np.nan)
    for t in range(len(F)):
        a, b, c = uv[F[t, 0]], uv[F[t, 1]], uv[F[t, 2]]
        ax, ay, bx, by, cx, cy = a[0] * wide, a[1] * tall, b[0] * wide, b[1] * tall, c[0] * wide, c[1] * tall
        den = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
        if abs(den) < 1e-9:
            continue
        for j in range(max(int(min(ay, by, cy)) - 1, 0), min(int(max(ay, by, cy)) + 2, tall)):
            for i in range(max(int(min(ax, bx, cx)) - 1, 0), min(int(max(ax, bx, cx)) + 2, wide)):
                x, y = i + .5, j + .5
                w1 = ((x - ax) * (cy - ay) - (cx - ax) * (y - ay)) / den
                w2 = ((bx - ax) * (y - ay) - (x - ax) * (by - ay)) / den
                w0 = 1 - w1 - w2
                if min(w0, w1, w2) > -.02:
                    for k in range(3):
                        out[j, i, k] = w0 * V[F[t, 0], k] + w1 * V[F[t, 1], k] + w2 * V[F[t, 2], k]
    return out


HEX = lambda h: np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], float) / 255


def spread(V, F, half):
    """The picture of one half as places in the body, the empty rest filled from beside; and how far along the middle line each lies."""
    X = _spread(rolled(V, half)[:, :2], V, F.astype(np.int64), WIDE_, TALL_)
    empty = np.isnan(X[..., 0])
    i, j = nd.distance_transform_edt(empty, return_distances=False, return_indices=True)
    return X[i, j]


def wall(X, tree):
    """Outside: gray violet to pearl, pinker toward the neck, with soft branching vessels under the skin; along its duct it turns into the green of the bile ducts."""
    P, R, U = tree
    q = X.reshape(-1, 3)
    half = rolled(q, 0)
    s, line = half[:, 2], flat()[0]
    total = np.linalg.norm(np.diff(line[:, :3], axis=0), axis=1).sum()
    neck = total - np.linalg.norm(np.diff(curve(DUCT, .5)[:, :3], axis=0), axis=1).sum()
    wander = noise(q, 13, 51) * .5 + noise(q, 5, 52) * .3 + noise(q, 1.6, 53) * .2
    c = mix(HEX('#b28698'), HEX('#a0899e'), ease(wander, -.8, .8)[:, None])
    c = mix(c, HEX('#b98791'), (.75 * ease(s, neck - 26, neck - 4))[:, None])
    # the vessels, as points along them
    i = np.flatnonzero(U >= 0)
    n = np.ceil(np.linalg.norm(P[i] - P[U[i]], axis=1) / .12).astype(int).clip(1)
    k = np.repeat(i, n)
    f = np.concatenate([np.arange(m) / m for m in n])[:, None]
    spots, r = P[U[k]] * (1 - f) + P[k] * f, (R[U[k]] * (1 - f[:, 0]) + R[k] * f[:, 0])
    d, j = cKDTree(spots).query(q + .12 * np.stack([noise(q, 1.3, 60 + m) for m in range(3)], 1), k=6, workers=3)
    r = r[j]
    seen = ease(r, .03, .30) * .34 + .5                                     # thin ones shine through less
    ink = (seen * (1 - ease(d, .45 * r, 1.25 * r + .13))).max(1)
    halo = (seen * np.exp(-(d / (2.6 * r + .25)) ** 2)).max(1)
    c = mix(c, HEX('#a8566a'), (.38 * halo)[:, None])
    c = mix(c, HEX('#8f3a52'), ink[:, None])
    c = c * (1 + .05 * noise(q, .7, 54))[:, None]
    c = mix(mix(HEX('#b28698'), HEX('#a0899e'), .5), c, np.tile(ease(LOW + (np.arange(X.shape[1]) + .5) / PX, -5.5, -1), len(X))[:, None])      # at its tip the picture runs together into a point: plain there
    return mix(c, HEX(GREEN), ease(s, neck + 1, total - 6)[:, None]).reshape(X.shape)


def honeycomb(X, h_u, h_v):
    """The lining: pale ridges round dark hollows, larger meshes with lower ones in them (Piersol 1907, fig. 1453). Its color and its relief."""
    q = X.reshape(-1, 3)
    some = np.unique(np.round(q[::7], 2), axis=0)
    some = some[rng.permutation(len(some))]

    def meshes(size, bend, seed):
        """How far each point lies from the border between the two nearest of a set of spots about `size` mm apart."""
        spots, grid = [], {}
        for x in some[:60000]:
            c = tuple((x // size).astype(int))
            if all(((x - y) ** 2).sum() > size ** 2 for a in range(-1, 2) for b in range(-1, 2) for e in range(-1, 2) for y in grid.get((c[0] + a, c[1] + b, c[2] + e), ())):
                grid.setdefault(c, []).append(x); spots.append(x)
        d, _ = cKDTree(np.array(spots)).query(q + bend * np.stack([noise(q, .9 * size, seed + m) for m in range(3)], 1), k=2, workers=3)
        return (d[:, 1] - d[:, 0]) / 2
    big, small = meshes(MESH, .30, 80), meshes(.62 * MESH, .22, 90)
    uneven = .75 + .25 * noise(q, 2.6, 71)
    ridge = np.exp(-(big / (.17 * uneven)) ** 2) * uneven
    low = np.exp(-(small / .11) ** 2) * .5 * ease(noise(q, 1.9, 72), -.5, .5)
    r = rolled(q, 0)[:, 3]
    high = np.maximum(ridge, low) * ease(r, 1.8, 6.5)                        # in the neck and the duct the lining is smooth but for its folds
    pit = ease(np.minimum(big, small + .25), .05, .55) * ease(r, 1.8, 6.5)
    c = mix(HEX('#a5782e'), HEX('#6f4014'), pit[:, None])
    c = mix(c, HEX('#dcbd74'), ease(high, .15, .85)[:, None])
    c = c * (1 + .10 * noise(q, 7, 73) + .06 * noise(q, .5, 74))[:, None]
    H = nd.gaussian_filter(high.reshape(X.shape[:2]), .8) * .42              # mm
    gu, gv = np.gradient(H, axis=1) / h_u, np.gradient(H, axis=0) / h_v
    n = unit(np.stack([-gu, -gv, np.ones_like(H)], 2))
    return c.reshape(X.shape), n * .5 + .5


def painted(halves, tree):
    out, inn, rel = [], [], []
    for k, (V, N, F, code) in enumerate(halves):
        X = spread(V, F[code[F[:, 0]] == 0], k)
        out.append(wall(X, tree))
        X = spread(V, F[code[F[:, 0]] == 1], k)
        step = [np.median(x[(x > 1e-3) & (x < .5)]) for x in (np.linalg.norm(np.diff(X[:, 60:500], axis=1), axis=2), np.linalg.norm(np.diff(X[:, 200:500], axis=0), axis=2))]
        c, n = honeycomb(X, *step)
        inn.append(c); rel.append(n)
    for name, pic in (('gall', out), ('lining', inn), ('lining-relief', rel)):
        pic = np.concatenate(pic)[::-1]                                      # v runs up, the rows of a picture down
        Image.fromarray((pic.clip(0, 1) * 255 + .5).astype(np.uint8)).save(f'{TMP}/{name}.png')
    say('pictures painted')


def ribbons(box, O, H, P, R, U, onto):
    """Skins for them, cut where the wall is cut."""
    kids = [[] for _ in P]
    for i, u in enumerate(U):
        if u >= 0:
            kids[u].append(i)
    side = box.at(H, P) > 0
    out = {0: [[], [], [], 0], 1: [[], [], [], 0]}
    todo = [[0]]
    while todo:
        way = todo.pop()
        while kids[way[-1]]:
            k = sorted(kids[way[-1]], key=lambda j: -R[j])
            todo += [[way[-1], j] for j in k[1:]]
            way.append(k[0])
        if len(way) < 2:
            continue
        way = np.array(way)
        runs = np.split(way, np.flatnonzero(np.diff(side[way].astype(int))) + 1)
        for a in range(len(runs) - 1):                                       # a hair over the cut, so that the two ends meet
            i, j = runs[a][-1], runs[a + 1][0]
            hi, hj = abs(box.at(H, P[[i]])[0]), abs(box.at(H, P[[j]])[0])
            m = P[i] + (P[j] - P[i]) * hi / max(hi + hj, 1e-6)
            runs[a] = [*runs[a], m]
            runs[a + 1] = [m, *runs[a + 1]]
        for run in runs:
            pts = np.array([P[x] if np.isscalar(x) or np.ndim(x) == 0 else x for x in run])
            half = [R[x] if np.ndim(x) == 0 else None for x in run]
            half = np.array([h if h is not None else next(q for q in half if q is not None) for h in half])
            s = int(side[next(x for x in run if np.ndim(x) == 0)])
            if len(pts) > 2:
                q = curve(np.c_[pts, half], .8)
                pts, half = onto(q[:, :3]), q[:, 3]
            if len(pts) < 2 or np.linalg.norm(pts[-1] - pts[0]) < .3:
                continue
            n = 5 if half.max() > .4 else 4 if half.max() > .22 else 3
            t = unit(np.gradient(pts, axis=0))
            up = unit(np.stack([box.at(O, pts + e) - box.at(O, pts - e) for e in np.eye(3) * .5], 1))
            w = unit(np.cross(t, up))
            up = np.cross(w, t)
            a = np.arange(n) / n * 2 * np.pi + np.pi / 2
            ring = up[:, None] * np.sin(a)[None, :, None] * .8 + w[:, None] * np.cos(a)[None, :, None]
            V, N, F, at = out[s]
            V.append((pts[:, None] + ring * half[:, None, None]).reshape(-1, 3))
            N.append(unit(ring).reshape(-1, 3))
            i, j = np.meshgrid(np.arange(len(pts) - 1), np.arange(n), indexing='ij')
            i, j = i.ravel(), j.ravel()
            q = [at + i * n + j, at + i * n + (j + 1) % n, at + (i + 1) * n + j, at + (i + 1) * n + (j + 1) % n]
            F += [np.stack([q[0], q[3], q[1]], 1), np.stack([q[0], q[2], q[3]], 1)]
            out[s][3] += len(pts) * n
    return {k: tuple(np.concatenate(x) for x in o[:3]) for k, o in out.items()}


def aside(box, O, H, V, N, F, code, line):
    """The points of the outer wall step out of the vessels' way, along the wall: one that lay under a vessel would get no light and darken all round it."""
    P, R, U, onto = line
    i = np.flatnonzero(U >= 0)
    a, d, r = P[U[i]], P[i] - P[U[i]], np.maximum(R[i], R[U[i]])
    m = np.flatnonzero((code == 0) & (np.abs(box.at(H, V)) > .15))
    q = V[m].copy()
    for _ in range(6):
        t = np.clip(np.einsum('ijk,jk->ij', q[:, None] - a, d) / np.einsum('ij,ij->i', d, d).clip(1e-9), 0, 1)
        off = q[:, None] - a - t[..., None] * d
        far_ = np.linalg.norm(off, axis=2)
        need = r + .75 - far_
        j = need.argmax(1)
        k = np.arange(len(q))
        q = q + unit(off[k, j] + 1e-9) * need[k, j].clip(0)[:, None]
        q = onto(q, 0)
    W = V.copy()
    W[m] = q
    side = lambda X, F: np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]])
    for _ in range(4):                                                       # but none so far that the net folds over
        bad = np.unique(F[np.einsum('ij,ij->i', unit(side(V, F)), unit(side(W, F))) < .8])
        W[bad] = V[bad]
    n = N.copy()
    n[m] = unit(np.stack([box.at(O, W[m] + e) - box.at(O, W[m] - e) for e in np.eye(3) * .75], 1))
    # those that could not are drawn together with a neighbor
    t = np.clip(np.einsum('ijk,jk->ij', W[m][:, None] - a, d) / np.einsum('ij,ij->i', d, d).clip(1e-9), 0, 1)
    under = m[(np.linalg.norm(W[m][:, None] - a - t[..., None] * d, axis=2) < r + .35).any(1)]
    gone = 0
    for i in under:
        own = (F == i).any(1)
        near = np.setdiff1d(F[own], under)
        for j in near[np.linalg.norm(W[near] - W[i], axis=1).argsort()]:
            g = np.where(F[own] == i, j, F[own])
            g = g[(g[:, 0] != g[:, 1]) & (g[:, 1] != g[:, 2]) & (g[:, 0] != g[:, 2])]
            if len(g) == own.sum() - 2 and (np.einsum('ij,ij->i', unit(side(W, g)), n[g[:, 0]]) > .8).all():
                F = np.concatenate([F[~own], g])
                gone += 1
                break
    say('stepped aside', int((np.linalg.norm(W - V, axis=1) > .05).sum()), 'of', len(m), 'points;', gone, 'of', len(under), 'more drawn together')
    return W, n, F


def seam(box, O, H, V, F, code):
    """The edges along the cut on the outside of one half: which triangles they belong to, and their two points in the order of the triangle."""
    out = []
    for c in (0, 2):                                                         # of the skin and of the cut face
        t = np.flatnonzero(code[F[:, 0]] == c)
        e = np.concatenate([F[t][:, [k, (k + 1) % 3]] for k in range(3)])
        t = np.tile(t, 3)
        _, first, cnt = np.unique(np.sort(e, 1), axis=0, return_index=True, return_counts=True)
        e, t = e[first[cnt == 1]], t[first[cnt == 1]]
        ok = ((np.abs(box.at(H, V[e.ravel()])) + np.abs(box.at(O, V[e.ravel()]))).reshape(-1, 2) < .15).all(1)
        out.append(np.c_[t[ok], e[ok]])
    return np.concatenate(out)


def welded(box, O, H, halves):
    """Both halves get the same points along the cut, so that no crack shows between them while they are together."""
    A, B = halves
    q = [np.unique(seam(box, O, H, h[0], h[2], h[3])[:, 1:]) for h in halves]
    d, j = cKDTree(A[0][q[0]]).query(B[0][q[1]])
    near = d < .07                                                           # what lies almost at the same place is brought together
    B[0][q[1][near]] = A[0][q[0][j[near]]]
    out = []
    for me, other, mine in ((A, B, 0), (B, A, 1)):
        V, N, F, code = me
        P = other[0][q[1 - mine]]
        M = other[1][q[1 - mine]]
        outer = other[3][q[1 - mine]] == 0
        P, M = P[outer], M[outer]
        tree = cKDTree(P)
        V, N, code, new, drop, extra = list(V), list(N), list(code), [], set(), []
        for t, a, b in seam(box, O, H, me[0], F, me[3]):
            x, y = me[0][a], me[0][b]
            L = np.linalg.norm(y - x)
            if L < 1e-6 or t in drop:
                continue
            i = np.array(tree.query_ball_point((x + y) / 2, L / 2 + .05), int)
            if not len(i):
                continue
            u = (P[i] - x) @ (y - x) / L ** 2
            off = np.linalg.norm(P[i] - x - u[:, None] * (y - x), axis=1)
            ok = (u > 1e-4) & (u < 1 - 1e-4) & (off < .08) & (np.linalg.norm(P[i] - x, axis=1) > 1e-5) & (np.linalg.norm(P[i] - y, axis=1) > 1e-5)
            i = i[ok][np.argsort(u[ok])]
            if not len(i):
                continue
            c = next(p for p in F[t] if p not in (a, b))
            way = [a]
            for k in i:
                V.append(P[k]); N.append(M[k] if me[3][a] == 0 else me[1][a]); code.append(me[3][a])
                way.append(len(V) - 1)
            way.append(b)
            drop.add(t)
            extra += [(p, r, c) for p, r in zip(way[:-1], way[1:])]
        F = np.concatenate([np.delete(F, sorted(drop), 0), np.array(extra, int).reshape(-1, 3)])
        out.append((np.array(V), np.array(N), F, np.array(code)))
    return out


def clear_of(box, O, H, V, F, code, line):
    """The points of the seam that lie under a vessel are drawn onto the next one beside it, in both halves alike."""
    P, R, U, _ = line
    i = np.flatnonzero(U >= 0)
    a, d, r = P[U[i]], P[i] - P[U[i]], np.maximum(R[i], R[U[i]])
    on = np.unique(seam(box, O, H, V, F, code)[:, 1:])
    t = np.clip(np.einsum('ijk,jk->ij', V[on][:, None] - a, d) / np.einsum('ij,ij->i', d, d).clip(1e-9), 0, 1)
    under = (np.linalg.norm(V[on][:, None] - a - t[..., None] * d, axis=2) < r + .35).any(1)
    goes = np.arange(len(V))
    for c in (0, 2):
        free, hid = on[~under & (code[on] == c)], on[under & (code[on] == c)]
        far_, j = cKDTree(V[free]).query(V[hid])
        goes[hid[far_ < 1]] = free[j[far_ < 1]]
    F = goes[F]
    say('seam points under a vessel:', int((goes != np.arange(len(V))).sum()))
    return F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]


def main(h):
    box, O, I, H, E, true = shape(h)
    say('outside', round((O < 0).sum() * h ** 3 / 1000, 1), 'ml, hollow', round((I < 0).sum() * h ** 3 / 1000, 1), 'ml, thinnest wall', round(float(-(O[(I < 0) & (I > -h)]).max()), 2))
    out = {}
    vessel, tree = vessels(box, O, H)
    halves = []
    for k, s in ((0, 1), (1, -1)):                                           # 0 the half in the liver, 1 the free half
        V, N, F, code = surface(box, [O, -I, s * H, E])
        spot = np.unique(V.round(4), axis=0, return_inverse=True)[1].ravel()
        line = np.isin(spot, spot[(code == 2) & (np.bincount(spot)[spot] > 1)])
        F = thin(V, N, F, .04, .10, line)                                    # the line of the cut stays as it is
        F, V, N, code = used(F, V, N, code)
        V, N, F = aside(box, O, H, V, N, F, code, vessel)
        F, V, N, code = used(F, V, N, code)
        halves.append((V, N, F, code))
    done = []
    for k, (V, N, F, code) in enumerate(welded(box, O, H, halves)):
        F = clear_of(box, O, H, V, F, code, vessel)
        F = np.concatenate([tidy(V, N, g) for g in (F[code[F[:, 0]] == c] for c in range(4)) if len(g)])
        F, V, N, code = used(F, V, N, code)
        done.append((V, N, F, code))
        uv = rolled(V, k)[:, :2]
        for q, x in zip('vnfcu', (V, N, F, code, np.stack([uv[:, 0], (uv[:, 1] + k) / 2], 1))):
            out[f'{k}|{q}'] = x
        say('half', k, len(F), [int((code[F[:, 0]] == c).sum()) for c in range(4)])
    painted(done, tree)
    for k, (V, N, F) in ribbons(box, O, H, *vessel).items():
        for q, x in zip('vnf', (V, N, F)):
            out[f'{k}-vessels|{q}'] = x
        say('vessels', len(F))
    np.savez_compressed(f'{TMP}/bile.npz', **out)


if __name__ == '__main__':
    main(float(sys.argv[1]) if len(sys.argv) > 1 else .3)
