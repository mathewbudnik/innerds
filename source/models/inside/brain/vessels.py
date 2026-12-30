"""Step 4 of the brain: the vessels on one half of the cerebrum, drawn by rule along its grooves (the atlas has none).

    python3 models/inside/brain/vessels.py left|right        reads tmp/folds- and skin-<side>.npz, writes tmp/vessels-<side>.npz

Each tree is made of the cheapest ways over a surface, from many scattered ends to where the vessels come from: the side
groove, the front of the gap between the halves and the back of the underside for the arteries; the top midline, the front of
the side groove and the lower edge at the back for the veins. Walking in a groove is cheap, over a crown dear, so trunks form in the grooves.
Veins keep beside the arteries and pass over them where they cross; at the top they run down into the slot between the halves.
Widths follow Murray's law (the cubes of the radii add up) from the ends to the measured trunks: branches of the middle cerebral
artery 0.3 to 1.5 mm (PMC8751500), large veins 2.0 to 2.2 mm (doi 10.21203/rs.3.rs-779736/v1); 6 to 12 veins a side climb to the top
midline (Cunningham 1920, vol. 3, 377-378). A second, finer pair of trees over the bare folds is only for the picture.
"""
import sys, time
import numpy as np
from scipy import ndimage as nd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
import blocks as B
import trees
from blocks import blur, closing, ease
from mesh import edges, normals, thin, used

sys.path.insert(0, f'{B.HERE}/..')
from shapes import join, tube  # noqa: E402

side = sys.argv[1]
LEAST = {'artery': .22, 'vein': .32}   # mm of radius: what is thinner goes into the picture
MOST = {'artery': .75, 'vein': 1.1}    # and no thicker than measured (PMC8751500; Naidoo and others, 2021)
t0 = time.time()
say = lambda *a: print(f'VESSELS {side} {time.time() - t0:5.1f} s', *a, flush=True)
z = np.load(f'{B.HERE}/tmp/folds-{side}.npz')
kind, pial, cover, keys, lo, H = z['kind'], z['pial'].astype(np.float32), z['cover'].astype(np.float32), list(z['keys']), z['lo'], float(z['h'])
box = B.Box(H, lo, lo + kind.shape)
rng = np.random.default_rng({'left': 21, 'right': 22}[side])


def noise(p, over):
    """Soft noise about 0 that changes over so many mm, at points in steps."""
    step = max(over / H / 3, 1)
    a = nd.gaussian_filter(rng.standard_normal([int(k / step) + 4 for k in kind.shape]), 1., mode='wrap')
    return nd.map_coordinates(a / a.std(), (p / step + 1).T, order=1)


def settle(p, level, times=3):
    for _ in range(times):
        g = np.stack([B.sample(level, p + d) - B.sample(level, p - d) for d in np.eye(3) * .6], 1) / (1.2 * H)
        p = p - (B.sample(level, p)[:, None] * g / (g ** 2).sum(1, keepdims=True).clip(.2)).clip(-1, 1) / H
    return p


def thinned(p, off):
    """Which points of a path are needed to stay within `off` of it."""
    keep, todo = {0, len(p) - 1}, [(0, len(p) - 1)]
    while todo:
        a, b = todo.pop()
        if b - a < 2:
            continue
        d = p[b] - p[a]
        q = p[a + 1:b] - p[a]
        away = np.linalg.norm(q - np.outer((q @ d / max(d @ d, 1e-9)).clip(0, 1), d), axis=1)
        k = away.argmax()
        if away[k] > off or np.linalg.norm(d) > 7:
            keep.add(a + 1 + k)
            todo += [(a, a + 1 + k), (a + 1 + k, b)]
    return sorted(keep)


def pipes(p, up, main, r, on, least, end, high, film, others=None):
    """Round tubes along every vessel wider than `least`. p, in mm, lies on the outside. The thick ones come first: a branch starts on
    the line of the one it leaves, at a slant. A root goes on through the points `end` gives for it. `high`: how many radii the middle
    of a tube lies above the membrane, over a groove and on a crown. `others`: points and radii of tubes to keep clear of.
    Gives the tubes, and the lines in their middle."""
    p, pieces, wide, lines = p.copy(), [], [], []
    clear = others and cKDTree(others[0])

    def lay(q, height):
        for _ in range(3):
            g = np.stack([B.sample(film, (q + d) / H - lo) - B.sample(film, (q - d) / H - lo) for d in np.eye(3) * .4], 1)
            g /= np.linalg.norm(g, axis=1, keepdims=True).clip(1e-6)
            q = q + g * (height - B.sample(film, q / H - lo)).clip(-.8, .8)[:, None]
        return q, g

    first = np.flatnonzero((r >= least) & (main[up] != np.arange(len(p))))
    for i in first[np.argsort(-r[first], kind='stable')]:
        way, back = [i], [i]
        while main[way[-1]] >= 0 and r[main[way[-1]]] >= least:
            way.append(main[way[-1]])
        while up[back[0]] != back[0] and len(back) < 5:
            back.insert(0, up[back[0]])
        k, way = len(back) - 1, back[:-1] + way
        q, s = p[way], np.minimum(r[way], r[i])
        if np.linalg.norm(np.diff(q[k:], axis=0), axis=1).sum() < 7:
            continue
        s = nd.gaussian_filter1d(s, 3, mode='nearest')
        height = s * (high[0] + (high[1] - high[0]) * (1 - on[way]))
        for turn in range(5):
            for _ in range(12):                                     # soft bends; the first points stay on the line that is there already
                q[max(k, 1):-1] += .5 * ((q[max(k, 1) - 1:-2] + q[max(k, 1) + 1:]) / 2 - q[max(k, 1):-1])
            q[k:], up_there = lay(q[k:], height[k:])
            if others and len(q) > k + 3 and turn < 4:              # aside, with a last round of soft bends after it, and what is left of it over the other
                d, j = clear.query(q[k + 2:])
                off, need = q[k + 2:] - others[0][j], .95 * (s[k + 2:] + others[1][j]) + .1
                flat = off - (off * up_there[2:]).sum(1)[:, None] * up_there[2:]
                q[k + 2:] += .8 * (need - d).clip(0)[:, None] * flat / np.linalg.norm(flat, axis=1, keepdims=True).clip(.2)
        if others and len(q) > k + 3:
            lift = np.zeros(len(q))
            for _ in range(3):
                d, j = clear.query(q[k + 2:] + lift[k + 2:, None] * up_there[2:])
                lift[k + 2:] += (.95 * (s[k + 2:] + others[1][j]) - d).clip(0)
            lift = 1.05 * nd.gaussian_filter1d(nd.maximum_filter1d(lift, 11), 3.)      # it rises and sinks slowly
            q[k:] += lift[k:, None] * up_there
        p[way[k:]] = q[k:]
        q, s = q[max(k - 1, 0):], s[max(k - 1, 0):]
        s = s * np.minimum(1, .35 + np.arange(len(s))[::-1] / 9)    # runs out thin, and under the skin
        q[k > 0:] -= up_there * (1.3 * s * (1 - np.minimum(1, np.arange(len(s))[::-1] / 4)))[k > 0:, None]
        if up[i] == i:
            more = end(i, q)
            q, s = np.r_[more, q], np.r_[np.linspace(.6, .95, len(more)) * s[0], s]
        s = s * (1 + .07 * nd.gaussian_filter1d(rng.standard_normal(len(s)), 5, mode='nearest') * 4)     # no vessel is as even as a cable
        lines.append(np.c_[q, s])
        at = thinned(q, .06 + .05 * s.max())
        sides = 8 if s.max() > .8 else 6 if s.max() > .4 else 5
        pieces.append(tube(q[at], s[at], sides))
        wide.append(np.r_[np.repeat(s[at], sides), s[at[0]], s[at[-1]]])
    return *join(*pieces), np.concatenate(wide), np.concatenate(lines)


def on_skin(p, v, f):
    """For each point: the nearest place on a surface, which way is out there, and how high above it the point lies."""
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    n = np.cross(b - a, c - a)
    area = np.linalg.norm(n, axis=1) / 2
    n /= (2 * area).clip(1e-9)[:, None]
    who = np.repeat(np.arange(len(f)), np.ceil(area / .05).astype(int))
    s, t = rng.random((2, len(who), 1))
    s, t = np.where(s + t > 1, 1 - s, s), np.where(s + t > 1, 1 - t, t)
    i = who[cKDTree(a[who] + (b - a)[who] * s + (c - a)[who] * t).query(p, workers=6)[1]]
    high = ((p - a[i]) * n[i]).sum(1)
    return p - high[:, None] * n[i], n[i], high


def cut_out(f, value, *more):
    """The part of a surface where value > 0, cut cleanly along the line where it is 0: what its points carry, and its triangles."""
    over = value[f] > 0
    out, ends = [f[over.all(1)]], []
    for k in (1, 2):                                               # triangles with one corner in, or two
        g, t = f[over.sum(1) == k], over[over.sum(1) == k]
        i = (t if k == 1 else ~t).argmax(1)
        p, q, r = (g[np.arange(len(g)), (i + j) % 3] for j in range(3))
        m = len(value) + sum(map(len, ends)) + np.arange(2 * len(g)).reshape(2, -1)
        ends += [np.stack([p, q], 1), np.stack([p, r], 1)]
        out += [np.stack([p, *m], 1)] if k == 1 else [np.stack([m[0], q, r], 1), np.stack([m[0], r, m[1]], 1)]
    ends, same = np.unique(np.sort(np.concatenate(ends), 1), axis=0, return_inverse=True)
    f = np.concatenate([np.arange(len(value)), len(value) + same.ravel()])[np.concatenate(out)]
    a, b = ends.T
    t = (value[a] / (value[a] - value[b]))[:, None]
    return *(np.concatenate([x, x[a] + (x[b] - x[a]) * t]) for x in more), f


# ---- large vessels lie on the outside with a ball rolled over it, which does not sink into the grooves
bridge = blur(closing(pial < 0, 3., H), .4, H)
v, f = B.surface(bridge)
n = normals(v, f)
line = trees.lines(v, f, H)
say(len(v), 'points on the level of the large vessels')
over = ease(B.sample(pial, v), .15, 1.)                            # 1 over a groove, 0 on a crown
label = kind[tuple(np.rint(v - n * 2.4).astype(int).clip(0, np.array(kind.shape) - 1).T)]
bare = label == 255                                                # the cut through the middle
name = lambda *k: np.isin(np.where(kind > 100, kind - 100, kind), [keys.index(x) + 1 for x in k])
near = lambda mask, mm: B.sample(nd.distance_transform_edt(~mask, sampling=H).astype(np.float32), v) < mm
mm = (v + lo) * H
fissure = near(name('superior-temporal-gyrus', 'heschls-gyrus', 'temporal-pole'), 2.4) & near(name('inferior-frontal-gyrus', 'precentral-gyrus', 'postcentral-gyrus', 'supramarginal-gyrus', 'orbital-gyri', 'insula'), 2.4) & (mm[:, 0] > 24)
at = lambda p: cKDTree(mm).query(p)[1]
callosum = box.load(B.shapes_of('corpus-callosum'), far=9.)
inside = np.argwhere(callosum < 0)
front = (inside[inside[:, 1].argmin()] + lo) * H
stem = np.argwhere(box.load(B.shapes_of('cerebral-peduncle')) < 0)
stem = (stem[stem[:, 0].argmax()] + lo) * H
rim = B.sample(callosum, v)
arc = np.degrees(np.arctan2(mm[:, 2] - 5, -(mm[:, 1] - 8)))         # 0 in front, 90 on top, 180 behind
reach = np.hypot(mm[:, 2] - 5, mm[:, 1] - 8)
top = []
for a in np.linspace(22, 158, 10) + rng.uniform(-4, 4, 10):
    who = np.flatnonzero((abs(arc - a) < 1.2) & (mm[:, 0] < 9) & (mm[:, 0] > 2))
    top.append(who[reach[who].argmax()])
low = []
for y in (38, 60):
    who = np.flatnonzero(abs(mm[:, 1] - y) < 2)
    low.append(who[(mm[who, 0] * .6 - mm[who, 2] * .8).argmax()])
tip = np.flatnonzero(fissure)
roots = {'artery': [*trees.scatter(v, fissure, 11., H, rng), at([1, front[1] + 3, front[2] - 13]), at(stem + [3, 8, 0])], 'vein': [*top, *low, tip[mm[tip, 1].argmin()]]}
cost = {'artery': (1 + 4.5 * (1 - over)) * np.where((rim > 1) & (rim < 4.5) & (mm[:, 0] < 4), .35, 1), 'vein': 1 + 6 * (1 - over)}
out, level2 = {}, {}
beside, above = ((np.arange(pial.shape[k]) + lo[k]) * H for k in (0, 2))
film, apart = B.membrane(pial, H, np.maximum(24 - beside[:, None, None], np.minimum(-9 - above, 45 - beside[:, None, None])).clip(0).astype(np.float32))      # not underneath, where the arteries come in
a, r = np.meshgrid(np.radians(np.arange(181)), np.arange(30, 115, .25), indexing='ij')     # how far out the edge of the hemisphere lies beside the midplane, all around it: 0 in front, 90 on top, 180 behind
hill = np.stack([nd.map_coordinates(layer, [(8 - r * np.cos(a)) / H - lo[1], (5 + r * np.sin(a)) / H - lo[2]], order=1, cval=9) < 0 for layer in bridge[:int(14 / H - lo[0])]])
hill = np.where(hill.any(2), 114.75 - .25 * hill[:, :, ::-1].argmax(2), np.nan)
hill = hill[tuple(nd.distance_transform_edt(np.isnan(hill), return_distances=False, return_indices=True))]
high_at = lambda x, a: nd.map_coordinates(hill, [x / H - lo[0], np.degrees(a)], order=1, mode='nearest')
edge_at = lambda x, a: np.maximum(high_at(x, a), high_at(x + 5, a) - 3)     # right at the midplane there can be nothing but the callosum, far below

for what, slim, every in (('artery', .125, 7.), ('vein', .19, 9.)):
    c = cost[what] * np.exp(.5 * noise(v, 5.)) * np.where(bare, 6, 1)
    ends = trees.scatter(v, ~bare, every, H, rng)
    back, much = trees.tree(v, line, c, np.array(roots[what]), ends, rng)
    r = (slim * much ** (1 / 3)).clip(None, MOST[what])
    who = np.flatnonzero(much > 0)
    small = np.full(len(v), -1)
    small[who] = np.arange(len(who))
    p, up, r, on, m = v[who].astype(float), small[np.where(back[who] < 0, who, back[who])], r[who], over[who], n[who]
    root = up == np.arange(len(who))
    # soften the ways: every point toward the middle of the one before it and the thickest one after it
    main = np.full(len(who), -1)
    order = np.argsort(r)
    main[up[order[~root[order]]]] = order[~root[order]]
    for i in range({'artery': 14, 'vein': 24}[what]):
        nxt = np.where((main >= 0)[:, None], p[main], p)
        q = (p[up] + nxt) / 2
        p = np.where((root | (main < 0))[:, None], p, p + .55 * (q - p))
        if i % 4 == 3:
            p = settle(p, bridge, 1)
    for k in range(6):                                             # how much groove there is changes softly along it
        on = (on + on[up]) / 2
    p2 = (p + lo) * H

    def end(i, q):
        """How a root goes on: the upper veins over the edge and down between the two halves, everything else at a slant into the deep."""
        if what == 'vein' and q[0, 2] > 20 and q[0, 0] < 12:
            far, high = 1.15 * max(q[0, 0], 1.5), np.hypot(q[0, 1] - 8, q[0, 2] - 5)
            way = np.c_[q[:6, 0], high * np.arctan2(q[:6, 2] - 5, 8 - q[:6, 1])]       # across, and along the edge
            d = way[0] - way[-1]                                     # in a soft curve out of the way it came
            d *= far / np.linalg.norm(d).clip(1e-6)
            goal = np.array([.25, way[0, 1] + .6 * d[1]])
            t = np.linspace(0, 1, 10)[:, None]
            x, a = ((1 - t) ** 3 * goal + 3 * (1 - t) ** 2 * t * (goal + [.5 * far, 0]) + 3 * (1 - t) * t * t * (way[0] + .45 * d) + t ** 3 * way[0]).T
            a = a / high
            r = edge_at(x.clip(1.4), a) + .1 - 2.2 * (1.6 - x).clip(0)
            r += (high - r[-1]) * t[:, 0] ** 2
            x, a, r = np.r_[.2, x[:-1]], np.r_[a[0], a[:-1]], np.r_[r[0] - 2, r[:-1]]
            return np.stack([x, 8 - r * np.cos(a), 5 + r * np.sin(a)], 1)
        t = q[min(6, len(q) - 1)] - q[0]
        return q[0] - np.outer([4.5, 2.6, 1], m[i]) - np.outer([4.4, 2.9, 1.4], t / np.linalg.norm(t).clip(1e-6))

    a, b, c, middle = pipes(p2, up, main, r, on, LEAST[what], end, (.05, .45), film, None if what == 'artery' else beside)
    beside = middle[:, :3], middle[:, 3]
    out |= {f'{what}.v': a.astype(np.float32), f'{what}.f': b, f'{what}.r': c.astype(np.float32)}
    level2[what] = p[r >= LEAST[what]]
    if what == 'artery':                                           # a vein takes the other side of a groove
        cost['vein'] = cost['vein'] * (1 + 4 * ease(-cKDTree(beside[0]).query(mm)[0], -2.2, -1.2))
    say(f'{what}: {len(ends)} ends, {len(roots[what])} roots, widest {2 * r.max():.2f} mm across, tubes of {len(b)} triangles')

# ---- the outer membrane; it is left out where it lies on the folds
v, f = B.surface(film)
n = normals(v, f)
low = B.sample(pial, v)
bare = kind[tuple(np.rint(v - n * 2.4).astype(int).clip(0, np.array(kind.shape) - 1).T)] == 255
v, n, low, f = cut_out(f[~bare[f].any(1)], B.sample(apart, v), v, n, low[:, None])
f = thin(f'film-{side}', ((v + lo) * H).astype(np.float32), n, [f], np.zeros(len(v), bool), .14, .12)[0]
v = (v + lo) * H
piece = connected_components(coo_matrix((np.ones(2 * len(f)), (f[:, :2].T.ravel(), f[:, 1:].T.ravel())), shape=(len(v), len(v))), directed=False)[1][f[:, 0]]
size = np.bincount(piece, weights=np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1) / 2)
p, f, n, low = used(v, f[size[piece] > 30], n, low[:, 0])          # no loose scraps under 30 mm2
skin = np.load(f'{B.HERE}/tmp/skin-{side}.npz')
place, out_, high = on_skin(p, skin['v'].astype(float), skin['f'])
e = np.sort(edges(f), 1)
e, times = np.unique(e, axis=0, return_counts=True)
rim = np.zeros(len(p), bool)
rim[e[times == 1]] = True
rim &= abs(high) < 1                                                # where it ends on the crowns it lies on the skin itself, so that no slit shows, and nowhere under it
p = np.where((rim | (high < .06))[:, None], place + .06 * out_, p)
out['film.v'], out['film.f'], out['film.n'], out['film.u'] = p.astype(np.float32), f, n.astype(np.float32), ease(low, .04, .8)   # u: from the edge to the middle of a groove; low: how far it is to the nearest fold
say('membrane over the grooves:', len(f), 'triangles')

# ---- the finest ones over the bare folds, for the picture
v, f = B.surface(pial)
line = trees.lines(v, f, H)
n = normals(v, f)
label = kind[tuple(np.rint(v - n * 2.4).astype(int).clip(0, np.array(kind.shape) - 1).T)]
finder = cKDTree(v)
for what, slim, every, wild in (('artery', .043, 1.25, .8), ('vein', .052, 3., .6)):
    roots = np.unique(finder.query(settle(level2[what].astype(np.float32), pial), workers=6)[1])
    ends = trees.scatter(v, label != 255, every, H, rng)
    back, much = trees.tree(v, line, np.exp(wild * noise(v, 2.6) + .35 * noise(v, 1.5)), roots, ends, rng)
    who = np.flatnonzero((much > 0) & (back >= 0))
    p, q = v[who], v[back[who]]
    out |= {f'{what}.fine.p': ((p + lo) * H).astype(np.float32), f'{what}.fine.q': ((q + lo) * H).astype(np.float32), f'{what}.fine.r': (slim * much[who] ** (1 / 3)).astype(np.float32)}
    say(f'fine {what}: {len(ends)} ends, {np.linalg.norm(p - q, axis=1).sum() * H / 1000:.0f} m')
np.savez(f'{B.HERE}/tmp/vessels-{side}.npz', **out)
say('written')
