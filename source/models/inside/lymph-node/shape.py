"""The shapes of the node: tissues of both halves out of their blocks of numbers, each with its cut face; the vessels as tubes; lymph vessels and fat.

    python3 models/inside/lymph-node/shape.py [back|front|vessels|lymph|fat ...]      writes tmp/shape-<step>.npz, real millimeters"""
import json, sys
import numpy as np
from numba import njit
from scipy import ndimage as nd
import fields as F
from fields import H, LO, N, P
from mesh import TMP, ease, facing, loose, march, noise, run, smooth_line, thin, tube, unit, used
from plan import S, body, depth, far
import valve, vessels as V

UV = lambda p: np.stack([(p[:, 0] + 6.5) / 13, (p[:, 2] + 4.6) / 9.2], 1)     # where a spot of the cut lies in its picture (paint.py)
SUNK = {'follicles': 0, 'cortex': .012, 'paracortex': .006, 'medullary-cords': .003, 'capsule': 0, 'trabeculae': .002}   # how far each lies back from the plane of the cut


class Shapes:
    def __init__(self, name):
        self.name, self.index, self.data = name, [], {}

    def add(self, part, tissue, v, f, n, uv=None, second=None, fibre=None):
        i = len(self.index)
        self.index.append((part, tissue))
        for k, a in (('v', v), ('f', f), ('n', n), ('uv', uv), ('second', second), ('fibre', fibre)):
            if a is not None:
                self.data[f'{i}/{k}'] = np.asarray(a, np.int32 if k == 'f' else np.float32)

    def save(self):
        np.savez(f'{TMP}/shape-{self.name}.npz', index=json.dumps(self.index), **self.data)
        tally = {}
        for i, (p, t) in enumerate(self.index):
            tally[p] = tally.get(p, 0) + len(self.data[f'{i}/f'])
        print(self.name, sum(tally.values()), 'triangles', tally)


def surface(a, side, back=0):
    """The surface of a block of numbers in real places, closed by a flat face on the cut, or so many steps behind it; and which points lie on that face."""
    a = a[:, back:]
    b = np.concatenate([np.full((N[0], 1, N[2]), 1e6, np.float32), a], 1)
    v, f = march(b)
    v[:, 1] -= 1
    on = v[:, 1] < 1e-4
    v = LO + H * v
    v[on, 1] = 0
    n = unit(np.stack([F.at(a, v + e, 1) - F.at(a, v - e, 1) for e in np.eye(3) * H], 1))
    v[:, 1] += back * H
    if side < 0:
        v, n, f = v * [1, -1, 1], n * [1, -1, 1], f[:, ::-1]
    return v, f, n, on


def crumbs(v, f, least):
    """Without the loose bits of fewer than `least` triangles."""
    of = loose(v, f)[f[:, 0]]
    return f[np.bincount(of)[of] >= least]


SKIN = .030                                                                  # the wet outside shows every facet: here the normals count more


NEAR_WALL = {1: .018, -1: .026}


def outer_rim(v, f, face):
    """The points round the outside of the cut, in order: both halves have the same ones."""
    e = lambda g: np.unique(np.sort(np.concatenate([g[:, :2], g[:, 1:], g[:, [2, 0]]]), 1), axis=0)
    a, b = e(f[face]), e(f[~face])
    both = np.array(sorted(set(map(tuple, a)) & set(map(tuple, b))))
    near = abs(depth(v * [1, 0, 1])) < .02
    both = both[near[both].all(1)]
    beside = {}
    for p, q in both:
        beside.setdefault(p, []).append(q)
        beside.setdefault(q, []).append(p)
    first = max((i for i in beside if len(beside[i]) == 1), key=lambda i: v[i, 0])     # it begins on the one side of the vessel in the notch and ends on the other
    way = [first, beside[first][0]]
    while True:
        on = [q for q in beside[way[-1]] if q != way[-2]]
        if not on or on[0] == first:
            break
        way.append(on[0])
    return np.array(way), len(beside)


def body_and_cut(out, part, name, a, side, tissue, error, bend, least=40, split=None, cut='cut', cut_error=.006):
    v, f, n, on = surface(a, side)
    f = crumbs(v, f, least)
    face = on[f].all(1)
    v[on, 1] = side * SUNK[part]
    g = f[face]
    lock, sparse = None, lambda p, g, m: (p, g, m)
    if part == 'capsule':                                                    # both halves keep the same points along the rim, every fifth of the finest, so that no gap and no crease shows between them
        rim, many = outer_rim(v, f, face)
        print(f'  rim of {name}: {len(rim)} of {many} points in one line')
        lock = np.zeros(len(v))
        lock[rim] = 1
        kept = v[rim[np.arange(len(rim)) // 5 * 5]]
        from scipy.spatial import cKDTree
        tree = cKDTree(v[rim])

        def sparse(p, g, m):
            d, i = tree.query(p)
            p = np.where((d < 1e-7)[:, None], kept[i], p)
            to = np.arange(len(p))
            hit = np.flatnonzero(d < 1e-7)
            u, first, back = np.unique(i[hit] // 5, return_index=True, return_inverse=True)
            to[hit] = hit[first][back]
            g = to[g]
            g = g[(g[:, 0] != g[:, 1]) & (g[:, 1] != g[:, 2]) & (g[:, 2] != g[:, 0])]
            return used(p, g, m)
    if len(g):
        p, g, m = sparse(*thin(v, g, np.tile([0, -side, 0], (len(v), 1)), cut_error, .001, lock))
        out.add(name, cut, p, g, np.tile([0, -side, 0], (len(p), 1)), uv=UV(p))
    f = f[~face]
    for tis, mine, who in (split(v, f) if split else [(tissue, slice(None), name)]):
        f1 = f[mine]
        near = abs(v[f1][..., 1]).mean(1) < .075                             # the walls one sees from the cut keep more of their shape
        for f2, err, b in ((f1[near], NEAR_WALL[side], .008), (f1[~near], error, bend)) if part == 'medullary-cords' else ((f1, error, SKIN if tis == 'skin' else bend),):
            if len(f2):
                p, g, m = thin(v, f2, n, err, b, lock)
                if tis == 'skin':
                    p, g, m = sparse(p, g, m)
                    m = unit(-np.stack([depth(p + e) - depth(p - e) for e in np.eye(3) * .03], 1))
                out.add(who, tis, p, g, m)


def paths(side):
    """What the tissues need to know of the vessels."""
    if side < 0:
        return [], [], WELLS[:3]
    z = V.load()
    ves = z['artery'] + z['vein'] + z['hev']
    sleeves = [(q[(q[:, 2] > -3.2) & (q[:, 2] < -2.0)], r[(q[:, 2] > -3.2) & (q[:, 2] < -2.0)] + .05) for k in ('artery', 'vein') for q, r in z[k] if r.max() > .055]
    return ves, [s for s in sleeves if len(s[0]) > 1], WELLS


WELLS = [(np.array([[0, 0, -2.80], [0, 0, -2.45], [0, 0, -2.2], [.03, .04, -1.8]]), np.array([.10, .15, .15, .06])), (np.array([[0, 0, -2.4], [-.25, 0, -2.12], [-.6, 0, -2.0]]), np.array([.10, .07, .05])),
         (np.array([[0, 0, -2.4], [.22, 0, -2.05], [.52, 0, -1.82]]), np.array([.10, .07, .05])), (np.array([[.04, .92, -2.62], [.04, .88, -2.30], [.02, .8, -1.95]]), np.array([.12, .13, .06]))]


def half(side):
    out = Shapes('back' if side > 0 else 'front')
    end = '' if side > 0 else '-front'
    b = F.base(side)
    ves, sleeves, wells = paths(side)
    pipes = [(q, r + .004) for q, r in stems() if (q[:, 1] * side).max() > -.3] + [(q[:5], np.full(5, ROOT / 2 + .004)) for q in ROOTS[:2 if side > 0 else 1]]
    t, zone = F.tissues(side, b, ves, sleeves, pipes, wells)
    if side < 0:                                                             # the lid shows only its cut: behind it the medulla is not worked out
        y = (np.arange(N[1]) * H)[None, :, None]
        core = np.minimum(t['medullary-cords'], t['sinus'])
        deep = (y - .10).astype(np.float32)
        med = zone == 2
        t['medullary-cords'] = np.where(med, np.minimum(t['medullary-cords'], np.maximum(core, -deep)), t['medullary-cords'])
        t['sinus'] = np.where(med, np.maximum(t['sinus'], deep), t['sinus'])
        del core, med
    skin = lambda v, f: (lambda o: [('skin', o, f'capsule{end}'), ('capsule', ~o, f'capsule{end}')])(F.at(b['d'], v[f].mean(1), side) < S['capsule'] * .45)
    lid = side < 0
    if lid:                                                                  # the two cut faces are one: where the vessels of the back half have shifted a channel, the lid follows
        same = np.load(f'{TMP}/face-back.npz')
        for k in t:
            t[k][:, 0] = same[k]
    for part, tissue, error, bend, coarse, least, more in (                      # how far thinning may move a surface; in the lid, whose depth no one sees, further
            ('capsule', 'capsule', .006, .012, .010, 40, {'split': skin, 'cut_error': .003}), ('trabeculae', 'trabecula', .012, .010, .025, 40, {}), ('follicles', 'follicle', .020, .016, .045, 40, {}),
            ('cortex', 'cortex', .030, .018, .055, 60, {}), ('paracortex', 'paracortex', .024, .020, .045, 400, {}), ('medullary-cords', 'cord', .030, .014, .055, 200, {'cut_error': .009})):
        body_and_cut(out, part, part + end, t[part], side, tissue, coarse if lid else error, bend * (.6 if lid and part != 'capsule' else 1), least=least, **more)

    def zones(v, f):
        c = ((v[f].mean(1) * [1, side, 1] - LO) / H).round().astype(int).clip(0, np.array(N) - 1)
        z = zone[c[:, 0], c[:, 1], c[:, 2]]
        return [('sinus', z == k, name + end) for k, name in enumerate(('subcapsular-sinus', 'trabecular-sinuses', 'medullary-sinuses'))]

    faces = {k: t[k][:, 0].copy() for k in t}
    if side > 0:                                                             # the dark floor of the spaces on the cut stays behind when the clear cast is lifted off
        v, f, n, on = surface(t['sinus'], side, 2)
        f = f[on[f].all(1)]
        for k, (tis, mine, who) in enumerate(zones(v, f)):
            p, g, _ = thin(v, f[mine], np.tile([0, -side, 0], (len(v), 1)), (.005, .006, .007)[k], .001)
            p[:, 1] -= .012
            out.add(f'{who}-floor', 'sinus cut', p, g, np.tile([0, -side, 0], (len(p), 1)))
        soft = nd.gaussian_filter(t['sinus'], (.75, 0, .75), truncate=2)      # smooth walls for the cast, along the cut and behind it alike
        soft[:, 3:] = nd.gaussian_filter(t['sinus'], .75, truncate=2)[:, 3:]
        t['sinus'] = soft
    v, f, n, on = surface(t['sinus'], side, 2)                               # sunk by two steps, .06
    f = crumbs(v, f, 300)
    face = on[f].all(1)
    for k, (tis, mine, who) in enumerate(zones(v, f)):
        g = f[mine & face]
        if len(g):
            p, g, _ = thin(v, g, np.tile([0, -side, 0], (len(v), 1)), (.005, .006, .007)[k], .001)
            out.add(who, 'sinus' if side > 0 else 'sinus cut', p, g, np.tile([0, -side, 0], (len(p), 1)))
        g = f[mine & ~face]
        if len(g):
            p, g, m = thin(v, g, n, ((.020, .018, .020) if side > 0 else (.045, .045, .05))[k], ((.010, .014, .014) if side > 0 else (.008, .010, .012))[k])
            p = p + m * .010 * (abs(p[:, 1:2]) > 2.5 * H)                    # a hair larger than the space, so that the skin of the cast stays out of sight behind the walls
            out.add(who, tis, p, g, m)
    np.savez_compressed(f'{TMP}/face-{out.name}.npz', **faces, **{k: b[k][:, 0] for k in ('d', 'fol', 'lump', 'beam')})
    out.save()


# ------------------------------------------------------------------ blood
SHOWN, NEAR = np.array([.86, .49, 2.47]), .75                                # where the few venules are that make a piece of their own


def mouth(out, part, ring, middle, share, way):
    """The flat cut face of a hollow vessel, from the ring of its outer points to that share of the way in."""
    k = len(ring)
    v, i = np.concatenate([ring, middle + (ring - middle) * share]), np.arange(k)
    f = np.concatenate([np.stack([i, (i + 1) % k, (i + 1) % k + k], 1), np.stack([i, (i + 1) % k + k, i + k], 1)])
    f = f if np.cross(v[f[0, 1]] - v[f[0, 0]], v[f[0, 2]] - v[f[0, 0]]) @ way > 0 else f[:, ::-1]
    out.add(part, 'vessel cut', v, f, np.tile(way, (2 * k, 1)))


def blood():
    out = Shapes('vessels')
    for kind, part, tissue in (('artery', 'node-artery', 'artery'), ('vein', 'node-vein', 'vein'), ('hev', 'high-endothelial-venules', 'venule')):
        vs, fs, ns, near, at = [], [], [], [], 0
        for q, r in V.load()[kind]:
            stump = min(q[0, 2], q[-1, 2]) < -5                              # the two trunks, cut off below the node: round, and hollow at the cut
            if stump and q[0, 2] < q[-1, 2]:
                q, r = q[::-1], np.broadcast_to(r, len(q))[::-1]
            step = max(5.6 * np.median(r), .10) if not stump else .14
            m = max(int(np.ceil(run(q)[-1] / step)) + 1, 3)
            s = np.linspace(0, run(q)[-1], m)
            w = np.stack([np.interp(s, run(q), q[:, k]) for k in range(3)], 1)
            rr = np.interp(s, run(q), r)
            v, f, n = tube(w, rr, 28 if stump else 12 if rr.max() > .05 else 5 if rr.max() > .018 else 4, (True, not stump))
            if stump:
                i, j = np.arange(140).reshape(5, 28), np.roll(np.arange(140).reshape(5, 28), -1, 1)
                wall = v[(m - 5) * 28:m * 28]
                hole = np.repeat(w[-5:], 28, 0) * .30 + wall * .70           # its inside, as far as light comes; the wall is by eye
                mouth(out, part, wall[-28:], w[-1], .70, unit(w[-1] - w[-2]))
                a, b, c, d = (x.ravel() + len(v) for x in (i[:-1], i[1:], j[1:], j[:-1]))
                f = np.concatenate([f, np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
                v, n = np.concatenate([v, hole]), np.concatenate([n, -n[(m - 5) * 28:m * 28]])
            near += [np.linalg.norm(q.mean(0) - SHOWN) if kind == 'hev' else 0] * len(f)
            vs.append(v); fs.append(f + at); ns.append(n); at += len(v)
        v, f, n = map(np.concatenate, (vs, fs, ns))
        few = (np.array(near) < NEAR) & (kind == 'hev')
        for who, mine in ((part, ~few), (f'{part}-more', few)):                # chosen from the list, all but these few are looked at: a few alone fill the screen and show nothing of where they lie
            if mine.any():
                out.add(who, tissue, *used(v, f[mine], n))
    out.save()


# ------------------------------------------------------------------ lymph vessels
WIDTH, TRUNK, ROOT = .25, .35, .18                                           # afferent [Pn: .2], efferent, and its two roots (choice)
ENTRY = [(153, -1.25, 2), (122, 1.05, 3), (92, -.75, 3), (62, .95, 2), (30, -1.05, 2)]      # degrees round the top from the right, mm from the cut, stems
EFFERENT = [[0, .50, -5.05], [.02, .52, -5.6], [.06, .50, -6.4], [0, .46, -7.5]]
ROOTS = [smooth_line(p, .1) for p in ([[0, 0, -2.46], [0, 0, -2.75], [-.01, 0, -3.2], [-.03, .02, -3.75], [-.05, .22, -4.4], [0, .50, -5.05]],      # the first lies in the cut, which opens it: there one sees the lymph leave
    [[.04, .92, -2.60], [.04, .93, -2.85], [.06, .90, -3.4], [.08, .75, -4.3], [0, .50, -5.05]])]


def surface_spot(deg, y):
    d = np.array([np.cos(np.radians(deg)) * 6, 0, np.sin(np.radians(deg)) * 4])
    lo, hi = 0., 2.
    for _ in range(40):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if body((d * m + [0, y, 0])[None])[0] < 0 else (lo, m)
    return d * lo + [0, y, 0]


def afferent(k):
    """One afferent vessel: its course, against the flow last, and its stems."""
    deg, y, many = ENTRY[k]
    o = surface_spot(deg, y)
    n = unit(far(o[None])[0])
    a = np.radians(90 + (deg - 90) * .55)
    away = np.array([np.cos(a), .25 * np.sign(y), np.sin(a)])
    slant = unit(away + .55 * np.array([-1, 0, 0]) * (1 if deg < 90 else -1) * (k != 2) + (.45 if k == 2 else 0) * np.array([1, 0, 0]))
    fork = o + n * .55 + slant * .35
    r = np.random.default_rng(k)
    side = unit(np.cross(slant, [0, 1, 0]))
    far_end = fork + slant * 1.5 + unit(away) * 3.0
    way = smooth_line([far_end, fork + slant * 1.7 + unit(away) * 1.55 + side * r.uniform(-.25, .25), fork + slant * 1.0 + side * r.uniform(-.1, .1), fork], .06)
    legs = []
    for j in range(many):
        t = (j - (many - 1) / 2) * .62
        ay = .18 * (-1) ** j
        e1 = unit(np.cross(n, [0, 1, 0]))
        p = o + e1 * t + np.array([0, ay, 0])
        for _ in range(5):
            g = far(p[None])[0]
            p = p - body(p[None])[0] / (g @ g) * g
        m = unit(far(p[None])[0])
        swell = depth(p[None])[0]
        p = p + m * swell
        legs.append(smooth_line([fork, fork * .55 + p * .45 + m * .16, p + m * .13 + (fork - p) * .10, p, p - m * .145], .05))
    return way, legs


def stems():
    return [(leg, np.full(len(leg), .062)) for k in range(len(ENTRY)) for leg in afferent(k)[1]]


def beads(s, width, first, every=2.0):
    """The radius along a vessel, s running downstream: it widens behind every valve. Gives back where the valves sit too."""
    r = np.full(len(s), width / 2)
    at = [x for x in np.arange(first, s[-1], every) if x + 2.6 * width < s[-1]]
    for x in at:
        t = (s - x) / width
        long = min(valve.LONG, 1.75 / width)
        r = np.maximum(r, width * .5 * (1 + .62 * np.sin(np.pi * np.clip(t / long, 0, 1)) ** 2))
    return r, at


@njit(cache=True)
def _melt(a, lo, h, p, r, blend):
    for m in range(len(p)):
        c = r[m] + 3 * blend + 2 * h
        i0 = [max(int((p[m, k] - c - lo[k]) / h), 0) for k in range(3)]
        i1 = [min(int((p[m, k] + c - lo[k]) / h) + 2, a.shape[k]) for k in range(3)]
        for i in range(i0[0], i1[0]):
            for j in range(i0[1], i1[1]):
                for k in range(i0[2], i1[2]):
                    d = np.sqrt((lo[0] + h * i - p[m, 0]) ** 2 + (lo[1] + h * j - p[m, 1]) ** 2 + (lo[2] + h * k - p[m, 2]) ** 2) - r[m]
                    if d < a[i, j, k]:
                        a[i, j, k] = d


def melted(tubes, ends=(), h=.025, blend=.05, wall=.034):
    """Several tubes as one skin with soft forks, hollow, and cut open flat at `ends` (a spot on the cut, the way out, how far round it the cut reaches): the clear wall, and the cut rings."""
    pts = np.concatenate([q for q, _ in tubes])
    lo = pts.min(0) - .45
    n = np.ceil((pts.max(0) + .45 - lo) / h).astype(int) + 1
    tot = [None, None]
    for q, r in tubes:
        s = np.linspace(0, run(q)[-1], int(run(q)[-1] / .012) + 2)
        for k, less in enumerate((0, wall)):
            a = np.full(n, .4, np.float32)
            _melt(a, lo, h, np.stack([np.interp(s, run(q), q[:, j]) for j in range(3)], 1), (lambda x: x - np.minimum(less, .42 * x))(np.interp(s, run(q), r)), blend)
            if tot[k] is None:
                tot[k] = a
            else:
                e = np.clip(.5 + .5 * (tot[k] - a) / blend, 0, 1)
                tot[k] = tot[k] * (1 - e) + a * e - blend * e * (1 - e)
    g = lo + h * np.stack(np.meshgrid(*map(np.arange, n), indexing='ij'), -1)
    a = np.maximum(tot[0], -tot[1])
    for spot, way, reach in ends:
        near = np.linalg.norm(g - spot, axis=-1) < reach
        a = np.where(near, np.maximum(a, (g - spot) @ way), a)
    v, f = march(a)
    pick = lambda b, v, o=1: nd.map_coordinates(b, v.T, order=o, mode='nearest')
    m = unit(np.stack([pick(a, v + e) - pick(a, v - e) for e in np.eye(3)], 1))
    v = lo + h * v
    c = v[f].mean(1)
    k = (c - lo) / h
    keep = abs(pick(tot[0], k)) < abs(pick(tot[1], k))                       # deep inside no light comes: only the mouths show their lining
    ring = np.zeros(len(f), bool)
    for spot, way, reach in ends:
        keep |= (np.linalg.norm(c - spot, axis=1) < min(reach, .45)) if reach < 5 else abs((c - spot) @ way) < .12
    for spot, way, reach in ends:                                            # what lies on the plane of a cut is its ring
        ring |= (abs((c - spot) @ way) < h * .5) & (np.linalg.norm(c - spot, axis=1) < reach) & (facing(v, f)[f].mean(1) @ way > .8)
    return (v, f[~ring & keep], m), (v, f[ring], m)


def vessel(out, part, tubes, ends):
    (v, f, n), (rv, rf, rn) = melted(tubes, ends)
    for tis, a, g, m, err in (('lymph vessel', v, f, n, .011), ('vessel cut', rv, rf, rn, .003)):
        if len(g):
            p, g, m = used(a, g, m)
            out.add(part, tis, *thin(p, g, m, err, .022))


def flaps(out, part, q, width, at, r, rows=6, cols=9):
    """The two cusps of every valve, small, inside the vessel."""
    s = run(q)
    for x in at:
        c = np.array([np.interp(x, s, q[:, k]) for k in range(3)])
        t = unit(np.array([np.interp(x + .1, s, q[:, k]) for k in range(3)]) - c)
        e1 = unit(np.cross(t, [0, 1, .2]))
        e2 = np.cross(t, e1)
        for k in (1, -1):
            g = valve.cusp(.22, rows, cols, 1.55)
            spine = np.stack([np.interp(x + g[..., 2].ravel() * width, s, q[:, j]) for j in range(3)], 1)
            # commissures toward the viewer and away, so that one sees the two cusps as a V
            p = spine + width * .97 * k * (g[..., 0].ravel()[:, None] * e2 + g[..., 1].ravel()[:, None] * e1)
            i = np.arange(rows * cols).reshape(rows, cols)
            a, b_, c_, d_ = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()
            f = np.concatenate([np.stack([a, b_, c_], 1), np.stack([a, c_, d_], 1)])
            out.add(part, 'flap', p, f, facing(p, f))


def lymph():
    out = Shapes('lymph')
    for k in range(len(ENTRY)):
        way, legs = afferent(k)
        s = run(way)
        r, at = beads(s, WIDTH, (.35, .75, .15, .6, .2)[k])
        flaps(out, 'afferent-vessels', way, WIDTH, [x for x in at if x < s[-1] - .5], r)
        tubes = [(way, r)] + [(leg, np.interp(run(leg), [0, .25], [.085, .062])) for leg in legs]
        vessel(out, 'afferent-vessels', tubes, [(way[4], unit(way[0] - way[4]), .4)] + [(leg[-2], unit(leg[-1] - leg[-2]), .14) for leg in legs])
        print('afferent', k, 'long', s[-1].round(2), 'valves at', np.round(at, 2), 'from', way[0].round(1), 'to', legs[0][-1].round(2), 'its tips lie', np.round([depth(l[-1:])[0] for l in legs], 3), 'deep')
    trunk = smooth_line(EFFERENT, .06)
    down = unit(trunk[5] - trunk[4])
    join = trunk[5]                                                          # below this the vessel can be drawn off; the two roots stay in the notch
    tubes = []
    for q, first in zip(ROOTS, (1.65, .75)):
        r, at = beads(run(q), ROOT, first, 9)
        r = np.maximum(r, np.interp(run(q), [0, .35], [.135, .0]))           # its mouth in the medulla is wide
        flaps(out, 'efferent-roots', q, ROOT, at, r)
        tubes.append((q, r))
    r, at = beads(run(trunk), TRUNK, .55, 2.0)
    flaps(out, 'efferent-vessel', trunk, TRUNK, at, r, 12, 21)
    own, wide = trunk[5:-4], r[5:-4]                                         # a plain round tube, for it is looked at from near: the skin made like the others has steps, and the torn edge of its lining showed through the clear wall as holes
    v, f, n = tube(own, wide, 32, (False, False))
    out.add('efferent-vessel', 'lymph vessel', v, f, n)
    mouth(out, 'efferent-vessel', v[:32], own[0], 1 - .034 / wide[0], -down)
    mouth(out, 'efferent-vessel', v[-32:], own[-1], 1 - .034 / wide[-1], unit(own[-1] - own[-2]))
    tops = [(q[1], unit(q[0] - q[1]), .2) for q in ROOTS]
    for who, tubs, side in (('efferent-roots', tubes + [(trunk[:9], r[:9])], 1), ('efferent-roots-front', tubes[:1], -1)):     # the cut goes through the first root
        vessel(out, who, tubs, tops + [(join, down, .45), (np.zeros(3), np.array([0, -side, 0.]), 9)])
    out.save()


# ------------------------------------------------------------------ fat
PLUG = lambda p: np.linalg.norm((p - [0, 0, -3.62]) / [.98, 1.42, 1.02], axis=-1) - 1     # what fills the notch


def grown(centers, sizes, ways, tall, lo, n, h, blend):
    """Soft lobules melted together: each a cushion of its own size, flat along `ways`."""
    a = np.full(n, 1., np.float32)
    _cushions(a, lo, h, centers, sizes, ways, tall, blend)
    return a


@njit(cache=True)
def _cushions(a, lo, h, c, r, w, tall, blend):
    for m in range(len(c)):
        reach = r[m] + .5
        i0 = [max(int((c[m, k] - reach - lo[k]) / h), 0) for k in range(3)]
        i1 = [min(int((c[m, k] + reach - lo[k]) / h) + 2, a.shape[k]) for k in range(3)]
        for i in range(i0[0], i1[0]):
            for j in range(i0[1], i1[1]):
                for k in range(i0[2], i1[2]):
                    p0, p1, p2 = lo[0] + h * i - c[m, 0], lo[1] + h * j - c[m, 1], lo[2] + h * k - c[m, 2]
                    t = p0 * w[m, 0] + p1 * w[m, 1] + p2 * w[m, 2]
                    q = np.sqrt(max(p0 * p0 + p1 * p1 + p2 * p2 - t * t, 0) + (t / tall) ** 2)
                    d = (q - r[m]) * (.8 if q > r[m] else 1.)
                    e = min(max(.5 + .5 * (a[i, j, k] - d) / blend, 0), 1)
                    a[i, j, k] = a[i, j, k] * (1 - e) + d * e - blend * e * (1 - e)


def fat():
    """A bed of fat, high behind the node and low in front of it, in soft lobules, and the plug in the notch, which the cut divides."""
    out = Shapes('fat')
    r = np.random.default_rng(12)
    h = .06
    lo = np.array([-8.2, -4.9, -6.6])
    n = np.ceil((np.array([8.2, 5.4, 4.2]) - lo) / h).astype(int) + 1
    # ---- where the lobules sit: all over the lower side, to a height that goes up and down
    d = unit(r.normal(size=(60000, 3)))
    t = np.full(len(d), 6.)
    for _ in range(25):                                                      # out onto the surface of the node
        t = t - body(d * t[:, None]) * .8
    p = d * t[:, None]
    high = lambda p: -1.75 + 3.0 * ease(p[:, 1], -.6, 2.2) + .95 * noise(p, 1.7, 24) + .35 * noise(p, .8, 27)      # so high it reaches, front and back
    p = p[(p[:, 2] < high(p)) & (PLUG(p) > .1)]
    size = .60 + .62 * r.random(len(p)) ** 1.5
    pick = []
    for i in np.argsort(-size + r.normal(size=len(p)) * .15):
        if all(np.linalg.norm(p[i] - p[j]) > .56 * (size[i] + size[j]) for j in pick):
            pick.append(i)
    c, s = p[pick], size[pick]
    out_ = unit(far(c))
    c1 = c + out_ * (s * r.uniform(.0, .30, len(c)))[:, None]
    tilt = unit(out_ + r.normal(size=c.shape) * .22)
    under = r.permutation(len(c))[:int(len(c) * .8)]                         # smaller ones pressed in between them
    c2, s2 = c[under] + out_[under] * (s[under] * .40)[:, None] + np.cross(out_[under], unit(r.normal(size=(len(under), 3)))) * (s[under] * .85)[:, None], s[under] * r.uniform(.42, .62, len(under))
    a = grown(np.concatenate([c1, c2]), np.concatenate([s, s2]), np.concatenate([tilt, tilt[under]]), .60, lo, n, h, .10)
    for i in range(0, n[0], 12):                                             # lobes, not balls: the space they lie in is bent
        q = lo + h * np.stack(np.meshgrid(np.arange(i, min(i + 12, n[0])), np.arange(n[1]), np.arange(n[2]), indexing='ij'), -1)
        w = q + .15 * np.stack([noise(q, 1.15, k) for k in (41, 42, 43)], -1) + .04 * np.stack([noise(q, .42, k) for k in (44, 45, 46)], -1)
        bent = nd.map_coordinates(a, np.moveaxis((w - lo) / h, -1, 0), order=1, mode='nearest') if i == 0 else np.concatenate([bent, nd.map_coordinates(a, np.moveaxis((w - lo) / h, -1, 0), order=1, mode='nearest')])
    a = nd.gaussian_filter(bent, .4)
    print('lobules', len(c1) + len(c2))
    g = lambda i, j: lo + h * np.stack(np.meshgrid(np.arange(i, j), np.arange(n[1]), np.arange(n[2]), indexing='ij'), -1)
    z = V.load()
    ways = [(q, rr) for k in ('artery', 'vein') for q, rr in z[k] if q[:, 2].min() < -2.9]
    holes = [(q, np.full(len(q), ROOT / 2 + .01)) for q in ROOTS] + [(smooth_line(EFFERENT, .06), .24)]
    legs = []
    for k in range(len(ENTRY)):
        way, l = afferent(k)
        legs += [(way, np.full(len(way), .21))] + [(x, np.full(len(x), .085)) for x in l]

    def bore(lo, n, h, ways, more):
        b = np.full(n, .5, np.float32)
        for q, rr in ways:
            s = np.linspace(0, run(q)[-1], int(run(q)[-1] / .02) + 2)
            _melt(b, lo, h, np.stack([np.interp(s, run(q), q[:, k]) for k in range(3)], 1), np.interp(s, run(q), np.broadcast_to(rr, len(q))) + more, .06)
        return b

    for i in range(0, n[0], 12):
        q = g(i, min(i + 12, n[0]))
        near = body(q) < .8
        x = a[i:i + 12]
        w = q[near]
        bed = np.where(w[:, 2] < -.25 + high(w), depth(w) * -1 - .42, 1).astype(np.float32)            # one sheet under them all, so that no gap opens between two
        e = np.clip(.5 + .5 * (x[near] - bed) / .15, 0, 1)
        x[near] = x[near] * (1 - e) + bed * e - .15 * e * (1 - e)
        x[near] = np.maximum(x[near], .025 + depth(q[near]))
        x[:] = np.maximum(x, .03 - PLUG(q) * .98)
    a = np.maximum(a, -bore(lo, n, h, ways + legs + holes, .025))


    def pour(part, tissue, a, lo, h, err, bend, plane=None, uv=None):
        v, f = march(a)
        f = crumbs(v, f, 1500 if plane is None else 200)
        m = unit(np.stack([nd.map_coordinates(a, (v + e).T, order=1, mode='nearest') - nd.map_coordinates(a, (v - e).T, order=1, mode='nearest') for e in np.eye(3)], 1))
        v = lo + h * v
        face = np.zeros(len(f), bool)
        if plane:
            face = (abs(v[f][..., 1]).max(1) < h * .75) & (facing(v, f)[f].mean(1)[:, 1] * -plane > .9)
        for tis, pick, e in ((tissue, ~face, err), ('plug cut', face, .004)):
            if pick.any():
                p, k, w = used(v, f[pick], m)
                if tis == 'plug cut':
                    p[:, 1], w = plane * .004, np.tile([0., -plane, 0], (len(p), 1))
                    p, k, w = thin(p, k, w, e, .001)
                    out.add(part, tis, p, k, w, second=.25 + .45 * (noise(p * [1, 1, .3], .22, 3) > .1), fibre=unit(np.stack([p[:, 0] * .5, 0 * p[:, 0], -np.ones(len(p))], 1)))
                else:
                    p, k, w = thin(p, k, w, e, bend)
                    out.add(part, tis, p, k, w, uv=shade(p, w))

    def shade(p, w):
        """Where a spot finds its color in the small picture of fat: how yellow or orange its lobule is, and how deep it lies between its neighbors."""
        i = np.argmin(((p[:, None] - every[None]) ** 2).sum(2), 1)
        hue = tone[i] * .55 + .45 * (.5 + .5 * noise(p, 1.6, 31))
        proud = .5 + 4.5 * nd.map_coordinates(round_, ((p - lo) / h).T, order=1, mode='nearest') + .12 * noise(p, .5, 32)
        return np.stack([hue.clip(.02, .98), proud.clip(.02, .98)], 1)

    round_ = nd.gaussian_filter(a, 3.5) - a                                  # above 0 on the back of a lobule, below 0 in the crease between two
    every, tone = np.concatenate([c1, c2]), r.random(len(c1) + len(c2))
    pour('fat', 'fat', a, lo, h, .020, .035)
    # ---- a few fine vessels that run over the lobules
    vs, fs, ns, at = [], [], [], 0
    grad = lambda q: unit(np.stack([nd.map_coordinates(a, ((q + e - lo) / h).T, order=1, mode='nearest') - nd.map_coordinates(a, ((q - e - lo) / h).T, order=1, mode='nearest') for e in np.eye(3) * .06], 1))
    value = lambda q: nd.map_coordinates(a, ((q - lo) / h).T, order=1, mode='nearest')
    starts = c[r.permutation(len(c))[:26]]
    for q in starts:
        q = q + unit(far(q[None]))[0] * 1.2
        way, line = unit(r.normal(size=3)), []
        for _ in range(30):
            for _ in range(4):
                q = q - grad(q[None])[0] * value(q[None])[0] * .8
            m = grad(q[None])[0]
            line.append(q + m * .002)
            way = unit(way - m * (way @ m) + r.normal(size=3) * .22)
            q = q + way * .09
        w = smooth_line(np.array(line)[::2], .11)
        x, k, m = tube(w, .022 * (1 - np.linspace(0, 1, len(w)) ** 2 * .75), 4, caps=(False, False))
        vs.append(x); fs.append(k + at); ns.append(m); at += len(x)
    out.add('fat', 'fat vessel', *map(np.concatenate, (vs, fs, ns)))
    # ---- the plug: fat and fibers round the vessels, half in the lid and half behind the cut
    h2 = .035
    lo2 = np.array([-1.3, -1.75, -5.0]) + [0, h2 / 2, 0]
    n2 = np.ceil((np.array([1.3, 1.75, -2.4]) - lo2) / h2).astype(int) + 1
    q = lo2 + h2 * np.stack(np.meshgrid(*map(np.arange, n2), indexing='ij'), -1)
    k = PLUG(q) - .10 * noise(q, .55, 33) - .05 * noise(q, .28, 34)
    k = np.maximum(k * .9, .012 + depth(q)).astype(np.float32)
    k = np.maximum(k, -bore(lo2, n2, h2, ways + holes, .006))
    for part, side in (('hilum-fat', 1), ('hilum-fat-front', -1)):
        pour(part, 'fat', np.maximum(k, -side * q[..., 1]).astype(np.float32), lo2, h2, .012, .02, side)
    out.save()


STEPS = {'back': lambda: half(1), 'front': lambda: half(-1), 'vessels': blood, 'lymph': lymph, 'fat': fat}
if __name__ == '__main__':
    for step in [x for x in sys.argv[1:] if x[0] != '-'] or STEPS:
        STEPS[step]()
