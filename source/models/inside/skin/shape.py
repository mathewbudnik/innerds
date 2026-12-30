"""Every shape of the skin page as triangles: the layers as bodies that fit into one another like molds, the fat and its sheets, hairs, glands, vessels, nerves,
corpuscles. Works from plan.py and tmp/lines.npz (route.py); writes tmp/shapes.npz for parts.py. Real millimetres, both blocks moved to their places."""
import json, os, sys
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
import mesh as M
import plan
from plan import HALF, ATLAS, at, ease, fields, layout, unit
sys.path.insert(0, os.path.dirname(plan.HERE))
from shapes import strap  # noqa: E402

COARSE = float(os.environ.get('COARSE', 1))                                  # 2 for a quick look
F, L = fields(), layout()
PLACE = {'A': np.array([-2., 0, 0]), 'B': np.array([2., 0, 0])}
PROUD = .004                                                                 # what is cut in the same plane as the layer round it stands out by this much
OUT = []
raw = np.load(f'{plan.TMP}/lines.npz')
LINES = [(b, kind, of, raw[f'{b}/{i}/path'], raw[f'{b}/{i}/wide']) for b, i, kind, of in json.loads(str(raw['index']))]
some = lambda block, *kinds, of=None: [(k, o, p, w) for b, k, o, p, w in LINES if b == block and k in kinds and (of is None or o == str(of))]


def add(part, tissue, block, v, f, n=None, uv=None, fibre=None, second=None):
    if f is None or len(f) == 0:
        return
    f, v, n, uv, fibre, second = M.used(np.asarray(f), np.asarray(v, float), n, uv, fibre, second)
    OUT.append({'part': part, 'tissue': tissue, 'v': v + PLACE[block], 'f': f, 'n': n, 'uv': uv, 'fibre': fibre, 'second': second})


# ------------------------------------------------------------------ bodies out of blocks of numbers
def side_uv(picture, block, face, v):
    side = ('left', 'right', 'front', 'back')[face]
    axis, way = plan.SIDES[side]
    s = v[:, axis] * (1 if side in ('front', 'right') else -1)
    return plan.in_picture((picture, block, side), s, v[:, 2])


def lifted(v, face, by=.0012):
    """A cut face a hair in front of the body it closes: the kit's shade is measured point by point, and a point that two surfaces share can come out black."""
    axis, way = plan.SIDES[('left', 'right', 'front', 'back')[face]]
    out = v.copy(); out[:, 1 - axis] += by * way
    return out


def flat_uv(v):
    return np.clip((v[:, :2] + HALF) / (2 * HALF), 0, 1)


def finish(v, f, face, error, bend, every=.13, again={}, rim=False):
    """Thin a body; on its flat cut faces leave a point every so often, for the shade. `again` thins one of its faces further, up to its unmoved rim."""
    v, f, n, of = M.part_ways(v, f, face)
    lock = np.zeros(len(v), bool)
    if rim:                                                                  # the outline of a cut face keeps the points that matter, so that it meets its neighbor's
        spot = np.unique(v.round(6), axis=0, return_inverse=True)[1].ravel()
        keep = np.zeros(spot.max() + 1, bool)
        for side in range(4):
            for edge in (M.TOP, M.BOTTOM):
                mine = np.flatnonzero((of == side) & np.isin(spot, spot[of == edge]))
                mine = mine[np.argsort(v[mine, 1 if side in (M.LEFT, M.RIGHT) else 0])]
                keep[spot[mine[corners(v[mine], .0012 if side in (M.RIGHT, M.FRONT) else .0025)]]] = True
        lock = keep[spot]
    flat = np.flatnonzero(of <= M.BOTTOM)
    if len(flat):
        q = np.unique(np.round(v[flat] / every), axis=0) * every
        d, i = cKDTree(v[flat]).query(q)
        lock[flat[i[d < every]]] = True
    g = M.thin(v, n, f, error, bend, lock)
    for one, more in again.items():
        mine = of[g[:, 0]] == one
        h = g[mine]
        e = np.sort(np.concatenate([h[:, :2], h[:, 1:], h[:, ::2]]), axis=1)
        e, count = np.unique(e, axis=0, return_counts=True)
        rim = np.zeros(len(v), bool); rim[e[count == 1]] = True
        k, w = np.unique(h, return_inverse=True)
        g = np.concatenate([g[~mine], k[M.thin(v[k], n[k], w.reshape(-1, 3), more, bend, rim[k])]])
    return v, g, n, of


def swirl(v, over, seed, cross=True):
    """Which way the bundles of the dermis run: flat with the skin, crossing at about 60 degrees from patch to patch."""
    a = 2.2 * plan.lumps(v * [1, 1, 2.2], over * 2.2, seed) + (np.pi / 3) * np.sign(plan.lumps(v * [1, 1, 3], over, seed + 1)) * (.5 if cross else 0)
    return np.stack([np.cos(a), np.sin(a), .12 * np.sin(3 * a)], 1)


def slab(part, block, upper, lower, n, k, error, looks, hole=None, again={}, bend=.012):
    """One layer between two surfaces. `looks` says what its top, its underside, its cut faces and the walls of its holes are made of: (tissue, how it is laid out)."""
    q = np.linspace(-HALF, HALF, n)
    x, y = np.meshgrid(q, q, indexing='ij')
    hi, lo = at(F[f'{block}/{upper}'], x, y) + .003 * (upper != 'top'), at(F[f'{block}/{lower}'], x, y)      # it reaches a hair into the layer above, so that no gap shows between them
    t = np.linspace(0, 1, k + 1)
    P = np.stack(np.broadcast_arrays(x[..., None], y[..., None], lo[..., None] * (1 - t) + hi[..., None] * t), -1)
    G = -np.ones(P.shape[:3]) if hole is None else -hole(P)
    v, f, face = M.march(G, P)
    v, g, normal, of = finish(v, f, face, error, bend, again=again, rim=True)
    kind = of[g[:, 0]]
    for name, faces in (('top', [M.TOP]), ('under', [M.BOTTOM]), ('cut', [M.LEFT]), ('cut', [M.RIGHT]), ('cut', [M.FRONT]), ('cut', [M.BACK]), ('hole', [M.INNER])):
        mine = g[np.isin(kind, faces)]
        if not len(mine):
            continue
        tissue, how = looks.get(name, looks['under'])
        uv = side_uv(how, block, faces[0], v) if name == 'cut' else flat_uv(v) if how == 'flat' else None
        fibre = swirl(v, float(how[1:]), 7) if how and how[0] == '~' else None
        add(part, tissue, block, lifted(v, faces[0]) if name == 'cut' else v, mine, normal, uv, fibre, None if fibre is None else np.zeros(len(v)))
    print(f'  {part}: {len(f)} -> {len(g)} triangles')


def layers():
    N = lambda n: int(n / COARSE)
    gap = -.006                                                              # the holes are a little tight, so that nothing shows between a follicle and what it lies in
    shaft = lambda P: np.min([plan.canal(P, w) for w in ('whole', 'front', 'left')], 0)
    skin = lambda P: plan.hollow(P, ('whole', 'front', 'left'), glands=False) - gap
    top, under = {M.TOP: .0080}, {M.BOTTOM: .0095}
    slab('horny-layer', 'A', 'top', 'horn', N(200), 2, .0058, {'top': ('arm', 'flat'), 'under': ('horn under', None), 'cut': ('horn cut', 'cuts-top')}, shaft, under)
    slab('living-epidermis', 'A', 'horn', 'pap', N(200), 3, .0056, {'top': ('living', None), 'under': ('pits', 'flat'), 'cut': ('living cut', 'cuts-top'), 'hole': ('living', None)}, skin, top)
    slab('papillary-dermis', 'A', 'pap', 'mid', N(200), 4, .0043, {'top': ('papillae', 'flat'), 'under': ('felt', '~.35'), 'cut': ('upper cut', 'cuts-top')}, skin)
    slab('reticular-dermis', 'A', 'mid', 'fat', N(118), 48, .0045, {'top': ('felt', '~.35'), 'under': ('bundles', '~.6'), 'cut': ('deep cut', 'cuts-deep')}, lambda P: plan.hollow(P) - gap, under)
    slab('horny-layer-finger', 'B', 'top', 'horn', N(236), 4, .0035, {'top': ('pad', 'flat'), 'under': ('horn under', None), 'cut': ('horn cut', 'cuts-top')}, None, under)
    slab('living-epidermis-finger', 'B', 'horn', 'pap', N(236), 4, .0074, {'top': ('living pad', None), 'under': ('pits pad', 'flat'), 'cut': ('living cut', 'cuts-top')})
    slab('papillary-dermis-finger', 'B', 'pap', 'mid', N(236), 5, .0066, {'top': ('papillae pad', 'flat'), 'under': ('felt', '~.35'), 'cut': ('upper cut', 'cuts-top')})
    slab('reticular-dermis-finger', 'B', 'mid', 'fat', N(110), 12, .0045, {'top': ('felt', '~.35'), 'under': ('bundles', '~.6'), 'cut': ('deep cut', 'cuts-deep')}, None, under)


def beads(v, n, f, block, wide=1.7):
    """Lay the picture of fat beads over lobules: each lobule from the side it mostly faces, in the middle of the picture."""
    e = np.concatenate([f[:, :2], f[:, 1:]])
    _, lump = connected_components(coo_matrix((np.ones(len(e)), e.T), (len(v), len(v))), directed=False)
    way = np.abs(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])).argmax(1)
    pairs, back = np.unique(np.stack([f.ravel(), np.repeat(way, 3)], 1), axis=0, return_inverse=True)
    p, a = pairs[:, 0], pairs[:, 1]
    q = np.where(a[:, None] == 2, v[p][:, [0, 1]], np.where(a[:, None] == 1, v[p][:, [0, 2]], v[p][:, [1, 2]]))
    key = lump[p] * 3 + a
    _, key = np.unique(key, return_inverse=True)
    lo = np.stack([np.minimum.reduceat(q[np.argsort(key, kind='stable')][:, k], np.append(0, np.cumsum(np.bincount(key))[:-1])) for k in (0, 1)], 1)
    hi = np.stack([np.maximum.reduceat(q[np.argsort(key, kind='stable')][:, k], np.append(0, np.cumsum(np.bincount(key))[:-1])) for k in (0, 1)], 1)
    size = np.maximum((hi - lo).max(1), wide)
    uv = (.5 + (q - ((lo + hi) / 2)[key]) / size[key][:, None]).clip(0, 1)
    uses = np.unique(f)                                                      # one of four tints for each lobule, the same as on its cut face
    (one, own), count = np.unique(np.stack([lump[uses], plan.lobule(v[uses], block)[1]]), axis=1, return_counts=True)
    most = np.zeros(lump.max() + 1, int)
    most[one[np.argsort(count)]] = own[np.argsort(count)]                    # the lobule most of its points lie in
    tint = plan.tint_of(most)[lump[p]]
    return p, back.reshape(-1, 3), (np.stack([tint % 2, tint // 2], 1) + .015 + .97 * uv) / 2


def whole(v, f, face, least=.0016):
    """Leave out crumbs: pieces smaller than so many cubic millimetres that no face of the block shows."""
    e = np.concatenate([f[:, :2], f[:, 1:]])
    _, lump = connected_components(coo_matrix((np.ones(len(e)), e.T), (len(v), len(v))), directed=False)
    size = np.bincount(lump[f[:, 0]], weights=(v[f[:, 0]] * np.cross(v[f[:, 1]], v[f[:, 2]])).sum(1) / 6, minlength=lump.max() + 1)
    open_ = np.bincount(lump[f[:, 0]], weights=face < 4, minlength=lump.max() + 1) > 0
    keep = (size > least)[lump[f[:, 0]]] | open_[lump[f[:, 0]]]
    return f[keep], face[keep]


def fat():
    for b, k in (('A', 80), ('B', 100)):
        n, k = int((128 if b == 'A' else 120) / COARSE), int(k / COARSE)
        q = np.linspace(-HALF, HALF, n)
        x, y = np.meshgrid(q, q, indexing='ij')
        t = np.linspace(0, 1, k + 1)
        P = np.stack(np.broadcast_arrays(x[..., None], y[..., None], -plan.DEEP[b] * (1 - t) + (at(F[f'{b}/fat'], x, y) + .005)[..., None] * t), -1)
        g = plan.lobule(P, b)[0]
        if b == 'A':
            keep_out = plan.hollow(P, ('whole', 'front', 'right'), glands=False) + .004
        else:
            g = plan.beds(P, g, [p[:-1].mean(0) for _, _, p, _ in some('B', 'sweat coil')])
            keep_out = (np.linalg.norm((P - plan.ONION[0]) / (plan.ONION[1] - .010), axis=-1) - 1) * .27      # room for the pressure corpuscle, a little tight: its rim covers the edge
        name = {'A': '', 'B': '-finger'}[b]
        both = lambda a, c, k=.022: k * np.logaddexp(a / k, c / k)              # their common body, with a soft edge
        lap = .006 if b == 'A' else .012                                     # they lap over by a hair, and show the same picture where they do: no seam
        deep = (1 - (P[..., 2] + plan.DEEP[b]) / .08).clip(0, 1) * (b == 'B')    # in the bottom only the sheets lap over: two lobules that cross there leave a dark smudge
        for part, field, skin, cut in ((f'fat-layer{name}', both(g - lap + deep * (lap + .010), -keep_out), 'fat', 'fat cut'), (f'fat-sheets{name}', both(-g - lap - deep * .012, -keep_out), 'sheet', 'sheet cut')):
            v, f, face = M.march(field, P)
            f, face = whole(v, f, face)
            v, h, normal, of = finish(v, f, face, .012 if b == 'A' else .018, .012, every=.2)
            low = (v[:, 2] < 1e-4 - plan.DEEP[b])[h].all(1) & (of[h[:, 0]] != M.BOTTOM)
            up = np.cross(v[h[:, 1]] - v[h[:, 0]], v[h[:, 2]] - v[h[:, 0]])[:, 2] > 0
            flat = h[low & ~up]                                              # bits of the side walls that came to lie in the bottom belong to it, or they show as dark spots
            h = np.concatenate([h[~low], np.arange(flat.size).reshape(-1, 3) + len(v)])
            v, normal, of = np.concatenate([v, v[flat.ravel()]]), np.concatenate([normal, np.tile([0, 0, -1.], (flat.size, 1))]), np.concatenate([of, np.full(flat.size, M.BOTTOM)])
            v[of == M.BOTTOM, 2] -= .0006 if skin == 'fat' else .0014        # where they lap over below, one lies clearly in front
            h, all_ = h[M.seen(v, h)], len(h)                                # deep inside, where no one can look, there is nothing
            kind = of[h[:, 0]]
            for side in range(4):
                add(part, cut, b, lifted(v, side), h[kind == side], normal, side_uv('cuts-deep', b, side, v))
            rest = h[kind >= 4]
            if skin == 'fat':
                p, r, uv = beads(v, normal, rest, b)
                add(part, skin, b, v[p], r, normal[p], uv)
            else:
                add(part, skin, b, v, rest, normal, None, swirl(v * [1, 1, .5], .8, 9, False), np.zeros(len(v)))
            print(f'  {part}: {len(f)} -> {all_} -> {len(h)} triangles')


# ------------------------------------------------------------------ hair units
def body(field, lo, hi, h, error, bend=.008):
    """A body from a distance, within a box; where the box ends at the edge of the block it is cut off flat."""
    axes = [np.linspace(a, b, max(int(np.ceil((b - a) / h)), 2) + 1) for a, b in zip(lo, hi)]
    P = np.stack(np.meshgrid(*axes, indexing='ij'), -1)
    v, f, face = M.march(field(P), P)
    v, g, n, of = finish(v, f, face, error, bend)
    return v, g, n, of[g[:, 0]]


def hairs():
    h = .0125 * COARSE
    for who, (ex, ey) in plan.HAIRS.items():
        lo, hi = np.array([ex - 1.74, ey - .20, -1.88]), np.array([ex + .13, ey + .20, .02])
        if who == 'front':
            lo[1] = -HALF
        if who == 'left':
            lo[0] = -HALF
        if who == 'right':
            hi[0] = HALF
        own = who == 'whole'
        roof = lambda P: P[..., 2] - at(F['A/horn'], P[..., 0], P[..., 1]) + .001
        root = lambda P: np.maximum.reduce([plan.follicle(P, who), roof(P), -plan.canal(P, who), -plan.chain(P, *plan.pocket(who))])
        sacs = lambda P: np.maximum(plan.gland(P, who), .0015 - plan.follicle(P, who))
        for part, field, skin, box in (('follicle', root, 'sheath', (lo, hi)), ('oil-gland', sacs, 'oil gland', (np.maximum(lo, [ex - .66, ey - .20, -.76]), np.minimum(hi, [ex - .28, ey + .20, -.26])))):
            if (box[1] <= box[0]).any():
                continue
            v, g, n, kind = body(field, *box, h if part == 'follicle' else .0095 * COARSE, .0011 if own else .0030)
            name = part if own else 'follicle-cut'
            if part == 'follicle':                                           # the fibers of its sheath run lengthwise
                q, way = plan.root(who)
                far = plan.along(v, q, way)[1]
                run = unit(np.stack([np.interp(far, way, d) for d in np.gradient(q, axis=0).T], 1))
                add(name, skin, 'A', v, g[kind >= 4], n, None, run, (.4 + .3 * plan.lumps(v, .045, 91)).clip(0, 1))
            else:
                add(name, skin, 'A', v, g[kind >= 4], n)
            for side in range(4):
                mine = g[kind == side]
                if len(mine):
                    uv = plan.in_picture(('unit', 'A', 'front'), v[:, 0], v[:, 2]) if side == 2 else side_uv('cuts-deep', 'A', side, v)
                    add(name, 'unit cut' if side == 2 else 'root cut', 'A', lifted(v, side, .0026), mine, n, uv)
        q, r = plan.pocket(who, .003)
        if who != 'left':
            knob, caps = within(*M.tube(M.smooth_path(q, n=12), np.interp(np.linspace(0, 1, 12), np.linspace(0, 1, 5), r), 12, ball=True))
            add('follicle' if own else 'follicle-cut', 'papilla', 'A', *knob)
            for c, g, m in caps:
                add('follicle-cut', 'unit cut', 'A', c, g, m, plan.in_picture(('unit', 'A', 'front'), c[:, 0], c[:, 2]))
        # the hair itself: its root begins in the bulb; above the skin it is cut short
        q, way = plan.root(who)
        inside = q[way < 2.10][::-1]
        n_up = 34
        up = M.smooth_path(plan.SHAFT, n=n_up)[1:]
        bend = {'whole': .10, 'front': -.03, 'left': -.08, 'right': 0}[who]
        s = np.linspace(0, 1, n_up)[1:]
        shaft = np.concatenate([inside[::2], np.stack([ex + up[:, 0] * {'left': .92}.get(who, 1), ey + bend * s ** 1.6, up[:, 1] * {'left': 1.12, 'front': .94}.get(who, 1)], 1)])
        k = np.linspace(0, 1, len(shaft))
        wide = .0200 * np.interp(k, [0, .05, .16, .85, 1], [.55, .95, 1, .96, .80])
        shaft, wide = fewer(shaft, wide, .0006 if own else .0012)
        v, f = M.tube(shaft, wide, 14)
        along = np.concatenate([np.repeat(unit(np.gradient(shaft, axis=0)), 14, 0), unit(np.gradient(shaft, axis=0))[[0, -1]]])
        cap = None
        if who in ('left', 'right'):                                         # a side of the block cuts it off, flush with its follicle
            way_in = 1 if who == 'left' else -1
            (w, f), cap = M.cut(v, f, 0, -way_in * (HALF + PROUD), way_in)
            along, v = along[cKDTree(v).query(w)[1]], w
        add('hair' if own else 'hair-cut', 'hair', 'A', v, f, None, None, along, np.zeros(len(v)))
        if cap:
            add('hair-cut', 'hair', 'A', *cap, np.tile([-way_in * 1., 0, 0], (len(cap[0]), 1)), None, np.tile([0, 0, 1.], (len(cap[0]), 1)), np.zeros(len(cap[0])))


def muscles():
    for b, kind, of, p, w in LINES:
        if kind != 'hair muscle' or of == 'left':
            continue
        side = np.sign(p[13, 1] - plan.HAIRS[of][1])
        if of == 'front' and side < 0:
            continue
        n = 24 if of == 'whole' else 18
        q = M.smooth_path(p, n=n)
        t = np.linspace(0, 1, n)
        # one belly that parts into three slips near its top; each runs out to a point, one sooner than the other
        for off, share, end in ((-1, .40, .95), (0, .46, 1.), (1, .40, .90)):
            part = ease(t, .52, 1)
            r = np.stack([np.interp(t * end, t, q[:, k]) for k in range(3)], 1)
            r[:, 1] += off * (.020 + .062 * part)
            r[:, 2] += .014 * abs(off) * part * (1 if off > 0 else -.4)
            r[:, 0] += .05 * off * part * (-.6)
            wide = .098 * share * np.interp(t, [0, .10, .5, .8, .93, 1], [.75, 1.1, 1.25, .90, .50, .10])
            thick = .052 * np.interp(t, [0, .10, .5, .8, .93, 1], [.8, 1, 1.05, .72, .40, .12])
            v, f, k, fibre = strap(r, np.tile([.45, 0, .9], (n, 1)), wide, thick, 10, 2.2)
            pieces = [(v, f)]
            name = 'hair-muscle' if of == 'whole' else 'follicle-cut'
            if of == 'front':
                rest, cap = M.cut(v, f, 1, -HALF - PROUD, 1)
                d, i = cKDTree(v).query(rest[0])
                add(name, 'hair muscle', 'A', *rest, None, None, fibre[i], np.zeros(len(rest[0])))
                if cap:
                    add(name, 'hair muscle', 'A', *cap, np.tile([0, -1., 0], (len(cap[0]), 1)), None, fibre[cKDTree(v).query(cap[0])[1]], np.zeros(len(cap[0])))
            elif of == 'right':
                rest, cap = M.cut(v, f, 0, HALF + PROUD, -1)
                if rest is None:
                    continue
                add(name, 'hair muscle', 'A', *rest, None, None, fibre[cKDTree(v).query(rest[0])[1]], np.zeros(len(rest[0])))
                if cap:
                    add(name, 'hair muscle', 'A', *cap, np.tile([1., 0, 0], (len(cap[0]), 1)), None, fibre[cKDTree(v).query(cap[0])[1]], np.zeros(len(cap[0])))
            else:
                add(name, 'hair muscle', 'A', v, f, None, None, fibre, np.zeros(len(v)))


# ------------------------------------------------------------------ tubes
def within(v, f, low=None):
    """Cut a closed body off at the faces of the block. Gives back its skin, and the cut faces with their normals."""
    caps = []
    for axis, where, keep in ((1, -HALF - PROUD, 1), (0, HALF + PROUD, -1), (0, -HALF - PROUD, 1), (1, HALF + PROUD, -1), *(((2, low, 1),) if low else ())):
        if v is None:
            break
        rest, cap = M.cut(v, f, axis, where, keep)
        if rest is None:
            return None, []
        v, f = rest
        fresh = []
        for c, g, m in caps:
            r, _ = M.cut(c, g, axis, where, keep) if ((c[:, axis] - where) * keep).min() < -1e-6 else ((c, g), None)
            if r:
                fresh.append((*r, np.tile(m[0], (len(r[0]), 1))))
        caps = fresh
        if cap:
            m = np.zeros(3); m[axis] = -keep
            caps.append((*cap, np.tile(m, (len(cap[0]), 1))))
    return (v, f), caps


def fewer(p, w, off):
    """The points of a line that matter: without the others it strays by no more than `off`."""
    i = corners(np.column_stack([p, w * 2]), off)
    return p[i], w[i]


def corners(q, off):
    keep, todo = {0, len(q) - 1}, [(0, len(q) - 1)]
    while todo:
        a, b = todo.pop()
        if b - a < 2:
            continue
        d, r = q[b] - q[a], q[a + 1:b] - q[a]
        t = ((r[:, :3] * d[:3]).sum(1) / max((d[:3] ** 2).sum(), 1e-12)).clip(0, 1)
        e = np.linalg.norm(r - t[:, None] * d, axis=1)
        k = int(e.argmax())
        if e[k] > off:
            keep.add(a + 1 + k); todo += [(a, a + 1 + k), (a + 1 + k, b)]
    return sorted(keep)


def evenly(p, w, step):
    way = np.append(0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1)))
    q = M.smooth_path(p, step=step)
    return q, np.interp(np.linspace(0, way[-1], len(q)), way, w)


def spots(part, tissue, block, p, w):
    """Where a face of the block cuts a thin vessel or nerve: a round spot, longer where it is cut at a slant."""
    a = np.linspace(0, 2 * np.pi, 17)[:-1]
    for axis in (0, 1):
        for side in (-1, 1):
            d = p[:, axis] * side - HALF
            for i in np.flatnonzero(d[:-1] * d[1:] < 0):
                t = d[i] / (d[i] - d[i + 1])
                c, r, u = p[i] + (p[i + 1] - p[i]) * t, 1.08 * (w[i] + (w[i + 1] - w[i]) * t), unit(p[i + 1] - p[i])
                if abs(c[1 - axis]) > HALF:
                    continue
                m = np.zeros(3); m[axis] = side
                one = u * (m == 0)
                one = unit(one) if np.linalg.norm(one) > .05 else np.array([0, 0, 1.])
                ring = c + r * (np.outer(np.cos(a), one) * min(1 / max(abs(u[axis]), .1), 2.4) + np.outer(np.sin(a), np.cross(m, one)))
                ring[:, 1 - axis] = ring[:, 1 - axis].clip(-HALF, HALF)
                ring[:, axis] = side * (HALF + PROUD + .0008)
                disk = np.stack([np.zeros(14, int), np.arange(1, 15), np.arange(2, 16)], 1)
                add(part, tissue, block, ring, disk, np.tile(m, (16, 1)))
                if tissue != 'nerve' and min(side, 1 - 2 * axis) != -1 or tissue != 'nerve' and axis and side < 0:      # a vessel is hollow; drawn on the front and the right
                    add(part, 'hollow', block, (c + (ring - c) * .52 + m * .0012)[::2], np.stack([np.zeros(6, int), np.arange(1, 7), np.arange(2, 8)], 1), np.tile(m, (8, 1)))


def line(part, tissue, block, p, w, sides, cut=None, ball=False, low=None, off=.0012, whole=False, hollow=.62, inside='hollow'):
    p, w = fewer(p, w, off)
    v, f = M.tube(p, w, sides, ball)
    if whole and (abs(v[:, 0]) > HALF).any():                                # one that lies in the front face, half out of it, still ends at the sides
        for side in (-1, 1):
            rest, cap = M.cut(v, f, 0, side * (HALF + PROUD), -side)
            if rest is None:
                return
            v, f = rest
            if cap:
                add(part, tissue, block, *cap, np.tile([side * 1., 0, 0], (len(cap[0]), 1)))
    if not whole and ((abs(v[:, :2]) > HALF + PROUD).any() or low and (v[:, 2] < low).any()):
        if sides <= 6:
            spots(part, tissue, block, p, w)
        rest, caps = within(v, f, low)
        if rest is None:
            return
        add(part, tissue, block, *rest)
        for c, g, m in caps:
            add(part, cut or tissue, block, c, g, m)
        if cut:                                                              # what a larger vessel or a gland has inside
            for c, g, m in within(*M.tube(p, w * hollow, sides), low)[1]:
                add(part, inside, block, c + m * .0012, g, m)
    else:
        add(part, tissue, block, v, f)


def slit(part, block, p, w):
    """The hollow of a duct that a face of the block opens lengthwise: a thin dark line down its middle."""
    for axis, side in ((0, -1), (0, 1), (1, -1), (1, 1)):
        d = abs(p[:, axis] * side - HALF) < .5 * w
        for i in np.flatnonzero(d[:-1] & d[1:]):
            m = np.zeros(3); m[axis] = side
            across = unit(np.cross(p[i + 1] - p[i], m))
            q = np.stack([p[i] - across * w[i] * .19, p[i] + across * w[i] * .19, p[i + 1] + across * w[i + 1] * .19, p[i + 1] - across * w[i + 1] * .19])
            q[:, axis] = side * (HALF + PROUD + .0010)
            f = np.array([[0, 1, 2], [0, 2, 3]])
            f = f if np.cross(q[1] - q[0], q[2] - q[0])[axis] * side > 0 else f[:, ::-1]
            add(part, 'duct hollow', block, q, f, np.tile(m, (4, 1)))


def tubes():
    lone = 2                                                                 # the sweat gland that can come forward by itself
    for b, name in (('A', ''), ('B', '-finger')):
        for kind, of, p, w in some(b, 'sweat coil'):
            part = 'sweat-gland-finger' if b == 'B' else 'sweat-gland' if of == str(lone) else 'sweat-glands-more'
            seen, cut, far = part == 'sweat-gland', (abs(p[:, :2]) > HALF).any(), p[0, 1] > -.2      # one by itself; one that a face of the block opens; the rows at the back
            turn = int(np.argmax(w < .02))                                   # where the gland's tube becomes the duct
            line(part, 'sweat tube', b, *evenly(p[:turn + 1], np.append(w[:turn], .014), .024 if seen else .034 if cut else .068 if far else .056), 10 if seen else 8 if cut else 4 if far else 5, 'sweat cut', ball=True, hollow=.42, inside='duct hollow')
            line(part, 'sweat duct', b, *evenly(p[turn - 1:], np.append(.013, w[turn:]), .020 if seen else .034 if cut else .050), 8 if seen else 6 if cut else 4, 'sweat cut' if cut else None, hollow=.36, inside='duct hollow')
        for kind, of, p, w in some(b, 'sweat duct'):
            part = 'sweat-gland-finger' if b == 'B' else 'sweat-gland' if of == str(lone) else 'sweat-glands-more'
            seen = part == 'sweat-gland'
            open_ = (abs(abs(p[:, :2]) - HALF) < .3 * w[:, None]).any()          # a face of the block opens it lengthwise
            line(part, 'sweat duct', b, *(evenly(p, w, .016 if open_ else .034) if b == 'B' else (p, w)), 8 if seen or open_ else 5 if p[0, 1] < -.2 else 4, off=.0006 if seen or open_ else .0050)
            if open_:
                slit(part, b, *fewer(p, w, .0008))
        low = -plan.DEEP[b]
        for kinds, part, tissue in ((('vein net low', 'vein net top', 'vein riser', 'vein link'), 'skin-veins', 'vein'), (('artery net', 'artery riser', 'artery twig', 'basket'), 'skin-arteries', 'artery')):
            for kind, of, p, w in some(b, *kinds):
                near = kind != 'basket' and 'riser' not in kind
                line(part + name, tissue, b, *(evenly(p, w, .022) if near else (p, w)), 5 if near and p[:, 1].min() < -1.2 else 4 if near or kind == 'basket' else 5, off=.0022 if near and p[:, 1].min() < -1.2 else .0040)
        for kind, tissue in (('vein', 'vein'), ('artery', 'artery')):
            for _, _, p, w in some(b, f'{kind} low', f'{kind} feeder', f'{kind} trunk'):
                line(f'skin-{"arteries" if kind == "artery" else "veins"}{name}', tissue, b, p, w, 12 if w.max() > .045 else 8, tissue, low=low - .0030, off=.0018)
            for _, _, p, w in some(b, f'{kind} loop'):
                front = p[-1, 1] < -1.47                                      # those in the front face are seen from near
                line(f'skin-{"arteries" if kind == "artery" else "veins"}{name}', tissue, b, p, w, 8 if front else 4, off=.0005 if front else .0052, whole=True)
        for kinds, sides in ((('nerve trunk',), 12), (('nerve riser',), 5), (('nerve net',), 4)):
            for kind, of, p, w in some(b, *kinds):
                line(f'skin-nerves{name}', 'nerve', b, *(evenly(p, w, .022) if kind == 'nerve net' else (p, w)), sides, low=low - .0030, off=.0024 if p[:, 1].min() < -1.2 or kind == 'nerve trunk' else .0040)
                if kind == 'nerve trunk':                                     # where a face cuts it: the bundles of fibers in it
                    down = p[:, 2].min() < low                                # it leaves through the bottom, or through the front
                    for a, r in ((0, 0), *((k * 1.257 + .4, .60) for k in range(5))):
                        q = p + w[:, None] * r * np.array([np.cos(a), np.sin(a), 0] if down else [np.cos(a), .3, np.sin(a)])
                        for c, g, m in within(*M.tube(*fewer(q, w * .27, .0028), 8), low - .0030)[1]:
                            add(f'skin-nerves{name}', 'nerve bundle', b, c + m * .0012, g, m)
        for kind, of, p, w in some(b, 'bare ending'):
            line(f'bare-endings{name}', 'nerve', b, p, w, 6 if p[-1, 1] < -1.495 else 4, off=.0005 if p[-1, 1] < -1.495 else .0014, whole=True)
    for kind, of, p, w in some('A', 'nerve ring'):
        if str(of) == '50':                                                  # the thread that comes from the nerves of the skin stays with them; a stub goes along with the hair
            line('skin-nerves', 'nerve', 'A', p, w, 6, off=.0010)
            p, w = p[-5:], w[-5:]
        line('nerve-ring', 'nerve', 'A', p, w, 5, off=.0007)


# ------------------------------------------------------------------ corpuscles, pigment cells
def corpuscles():
    front = sorted((o for _, o, p, _ in some('B', 'touch') if p[0, 1] <= -1.49), key=lambda o: abs(L['pb'][int(o), 0] + .1))
    near = set(front[:3])                                                    # three neighbors in the front cut can be looked at by themselves
    for _, of, p, w in some('B', 'touch'):
        own, cut = of in near, p[0, 1] <= -1.49
        n, sides = (31, 14) if own else (13, 8) if cut else (5, 5)
        t = np.linspace(0, 1, n)
        q = np.stack([np.interp(t, np.linspace(0, 1, 7), p[:, k]) for k in range(3)], 1)
        half = w.max()
        r = half * (1 - abs(2 * t - 1) ** 2.7).clip(.02) ** .5
        if n > 9:                                                            # flat cells stacked crosswise
            r *= 1 - .085 * (.5 + .5 * np.cos(2 * np.pi * 7.5 * t))
        v, f = M.tube(q, r, sides)
        part = 'touch-corpuscles' if own else 'touch-corpuscles-more'
        if cut:
            rest, cap = M.cut(v, f, 1, -HALF - PROUD, 1)
            add(part, 'corpuscle', 'B', *rest)
            if cap:
                add(part, 'corpuscle', 'B', *cap, np.tile([0, -1., 0], (len(cap[0]), 1)))
        else:
            add(part, 'corpuscle', 'B', np.column_stack([v[:, 0].clip(-HALF, HALF), v[:, 1].clip(-HALF, HALF), v[:, 2]]), f)
        thread = next(p for _, o, p, _ in some('B', 'touch thread') if o == of)
        if not own:                                                          # it ends just under the corpuscle: a point inside would come out black, and the whole thread with it
            thread = np.vstack([thread[:-1], thread[-1] - [0, 0, .008]])
        wind = []
        if own:                                                              # the nerve comes in at the foot and winds up
            s = np.linspace(0, 1, 40)
            k = np.stack([np.interp(s * .92 + .04, np.linspace(0, 1, 7), p[:, k]) for k in range(3)], 1)
            rr = np.interp(s * .92 + .04, t, r) + .0010
            a = 2 * np.pi * 3.5 * s + 1.2
            wind = k + np.stack([np.cos(a) * rr, np.sin(a) * rr, 0 * a], 1)
            v, f = M.tube(wind, .0022, 5)
            rest, _ = M.cut(v, f, 1, -HALF - PROUD - .0015, 1)
            add(part, 'nerve', 'B', *rest)
        line(part, 'nerve', 'B', thread, np.full(len(thread), .0045), 3 if not own else 6, off=.004 if not own else .0008)
    # the pressure corpuscle, halved by the right cut face
    c, half = plan.ONION
    u, a = -np.cos(np.linspace(0, np.pi, 31)), np.linspace(np.pi / 2, 3 * np.pi / 2, 19)
    ring = np.sqrt((1 - u ** 2).clip(0))
    skin = np.stack([np.outer(ring, np.cos(a)) * half[0], np.repeat(u[:, None], len(a), 1) * half[1], np.outer(ring, np.sin(a)) * half[2]], -1)
    skin *= (1 + .012 * plan.lumps(skin, .35, 51))[..., None]
    i = np.arange(skin.shape[0] * len(a)).reshape(-1, len(a))
    f = np.concatenate([np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:]], -1).reshape(-1, 3), np.stack([i[:-1, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 3)])
    v = skin.reshape(-1, 3) + c
    n = M.normals(v, f)
    if (n * (v - c)).sum() < 0:
        f, n = f[:, ::-1], -n
    add('pressure-corpuscles', 'onion', 'B', v, f, n)
    shells = 13                                                              # its cut face: every shell a low step
    t = np.concatenate([[0], np.linspace(.13, 1, shells * 3 + 1), [1.03, 1.065]])      # and a last thin sleeve of fiber round it
    b2 = np.linspace(0, 2 * np.pi, 49)[:-1]
    T, B = np.meshgrid(t, b2, indexing='ij')
    lift = np.where(T > 1, .0018 - .022 * (T - 1), np.where(T > .12, .0030 * np.cos((T - .13) / .87 * shells * 2 * np.pi), .004))
    out = unit(np.stack([np.cos(B) / half[1], np.sin(B) / half[2]], -1)) * (T - 1).clip(0)[..., None] / .065 * .017      # the sleeve is as wide at the ends as at the sides
    face = np.stack([PROUD + lift, np.cos(B) * T.clip(0, 1) * half[1] + out[..., 0], np.sin(B) * T.clip(0, 1) * half[2] + out[..., 1]], -1)
    edge = (1 + .012 * plan.lumps(face * [0, 1, 1], .35, 51))[..., None]
    face[..., 1:] *= edge
    i = np.arange(T.size).reshape(T.shape)
    j = np.roll(i, -1, 1)
    f = np.concatenate([np.stack([i[:-1], i[1:], j[1:]], -1).reshape(-1, 3), np.stack([i[:-1], j[1:], j[:-1]], -1).reshape(-1, 3)])
    v = face.reshape(-1, 3) + c
    n = M.normals(v, f)
    if n[:, 0].sum() < 0:
        f, n = f[:, ::-1], -n
    n[:len(b2)] = [1, 0, 0]
    add('pressure-corpuscles', 'onion cut', 'B', v, f, n, plan.in_picture(('cuts-deep', 'B', 'onion'), v[:, 1], v[:, 2]))
    _, _, p, w = some('B', 'stalk')[0]
    q = p.copy()
    q[:, 0] = np.where(np.linalg.norm((p - c) / half, axis=1) < 1.02, HALF + PROUD + .004, p[:, 0])
    v, f = M.tube(M.smooth_path(q, step=.035), np.interp(np.linspace(0, 1, len(M.smooth_path(q, step=.035))), [0, .62, .70, .96, 1], [.018, .018, .013, .012, .017]), 8, ball=True)
    add('pressure-corpuscles', 'nerve', 'B', v, f)


def pigment():
    """Pigment cells between the lowest cells of the epidermis: a round body, two to four thin arms up between its neighbors. Drawn only in one patch at the front edge of each
    block: a row of whole ones in the cut face, half of each standing out of it, and a few rows behind."""
    for b, per, (x0, x1), deep, name in (('A', 1560, (-.56, -.26), .026, ''), ('B', 312, (-.80, -.30), .060, '-finger')):
        rng, gap = np.random.default_rng(77), per ** -.5
        pap = lambda x, y: float(at(F[f'{b}/pap'], x, y))
        spots, area = [], 0
        for row in range(int(deep / gap) + 1):
            y = -HALF + row * gap
            q = np.linspace(x0, x1, 200)
            z = at(F[f'{b}/pap'], q, np.full(200, y))
            way = np.append(0, np.cumsum(np.hypot(np.diff(q), np.diff(z))))      # evenly along the wavy border, not along the straight face
            s = np.arange(gap * (.5 if row % 2 else .2), way[-1], gap)
            for x in np.interp(s + rng.normal(0, .12 * gap, len(s)), way, q):
                spots.append((x, y if row == 0 else y + rng.normal(0, .15 * gap)))
            area += way[-1] * gap
        pieces = []
        for x, y in spots:
            fine = y == -HALF
            e, r = .004, rng.uniform(.0056, .0064)
            up = unit(np.array([-(pap(x + e, y) - pap(x - e, y)) / 2 / e, 0 if y == -HALF else -(pap(x, y + e) - pap(x, y - e)) / 2 / e, 1.]))
            c = np.array([x, y, pap(x, y)]) + up * r * .95
            side = unit(np.cross([0, 1., 0], up))
            t = np.sin(np.linspace(-1, 1, 7 if fine else 5) * np.pi / 2)
            pieces.append(M.tube(c + up * t[:, None] * r * 1.12, r * np.sqrt((1 - t ** 2).clip(.03)), 10 if fine else 6))
            for a in rng.permutation([-1.05, -.35, .30, .95])[:rng.integers(2, 5)] + rng.normal(0, .10):      # up between the cells, in the plane of the cut in the front row
                d = up * np.cos(a) + side * np.sin(a)
                d = d if y == -HALF else unit(d + np.array([0, rng.normal(0, .5), 0]))
                l, k = rng.uniform(.015, .026), np.linspace(0, 1, 6 if fine else 3)
                path = c + d * (r * .7 + l * k)[:, None] + (up * .25 * l + side * rng.normal(0, .18) * l) * (k ** 2)[:, None]
                pieces.append(M.tube(path, np.interp(k, [0, .25, 1], [.0021, .0012, .0008]), 5 if fine else 3))
        v, f = M.join(pieces)
        add(f'pigment-cells{name}', 'pigment cell', b, v, f)
        print(f'CHECK pigment cells in {b}: {len(spots)} in a patch of {area:.3f} mm2 =', round(len(spots) / area), 'per mm2')


if __name__ == '__main__':
    for step in (layers, fat, hairs, muscles, tubes, corpuscles, pigment):
        step()
        print(step.__name__, 'done', sum(len(o['f']) for o in OUT))
    parts = {}
    for o in OUT:
        parts[o['part']] = parts.get(o['part'], 0) + len(o['f'])
    print('PARTS', len(parts), 'TRIANGLES', sum(parts.values()), parts)
    # shapes of one part and one tissue become one
    pack, index = {}, []
    for key in dict.fromkeys((o['part'], o['tissue']) for o in OUT):
        mine = [o for o in OUT if (o['part'], o['tissue']) == key]
        for o in mine:
            o['n'] = M.normals(o['v'], o['f']) if o['n'] is None else o['n']
        size = np.append(0, np.cumsum([len(o['v']) for o in mine]))
        i = len(index)
        pack[f'{i}/f'] = np.concatenate([o['f'] + s for o, s in zip(mine, size)]).astype(np.int32)
        for k in ('v', 'n', 'uv', 'fibre', 'second'):
            if mine[0][k] is not None:
                pack[f'{i}/{k}'] = np.concatenate([o[k] for o in mine]).astype(np.float32)
        index.append(key)
    np.savez(f'{plan.TMP}/shapes.npz', index=json.dumps(index), **pack)
