"""Step 6: ducts and vessels along the lines of lines.py. The wide vessels are one smooth surface, so that they flow into each other; the thin ones and the
ducts are round tubes that widen where they spring from a larger one. Vessels that lead elsewhere end in a clean cut: wall and hollow. The twigs of the ducts
are drawn by rule: 60 to 90 degrees off, leaning toward the tail, on all sides, long and short in turn. Writes tmp/tubes.npz."""
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from block import tube_field
from gland import block
from lines import JOINS, load, smooth
from mesh import TMP, Box, carve, ease, even_out, loops, nets, normals, run, thin, triangles, unit, used, zip_rings

WIDE = {'vein': ['mesenteric vein', 'portal', 'splenic vein', 'splenic vein 2', 'splenic vein 3', 'inferior mesenteric vein'],
        'artery': ['celiac', 'splenic artery', 'hepatic artery', 'gastroduodenal artery', 'splenic artery 2', 'splenic artery 3', 'mesenteric artery']}
OPEN = {'portal': -1, 'mesenteric vein': -1, 'splenic vein': -1, 'splenic vein 2': -1, 'splenic vein 3': -1, 'inferior mesenteric vein': -1, 'mesenteric artery': (0, -1), 'celiac': 0, 'hepatic artery': -1, 'splenic artery': -1, 'splenic artery 2': -1, 'splenic artery 3': -1}
WALL = {'vein': .13, 'artery': .24}                                           # the wall at a cut end, as a share of the half width: by eye


JOINT = 9.                                                                   # mm of a thin vein that are made as one surface with the wide one it opens into
SMALL = 1.95                                                                 # below this half width the grid cannot hold a wall


def sweep(p, r, sides, flare=0, blunt=0):
    """A round tube: p its line, r its half widths; flare: it widens so many mm at its root; blunt: it is rounded off at its far end."""
    r = np.asarray(r, float).copy()
    if blunt:                                                                # rings close together where it is rounded off
        s = run(p); at = np.append(s[s < s[-1] - 1.3 * blunt], s[-1] - blunt * np.array([1, .45, .12, 0]))
        p, r = np.stack([np.interp(at, s, p[:, k]) for k in range(3)], 1), np.interp(at, s, r)
    t = unit(np.gradient(p, axis=0))
    s = run(p)
    if flare:
        r = r * (1 + .55 * np.exp(-(s / flare) ** 2))
    if blunt:
        r = r * np.sqrt(np.clip(1 - (1 - np.clip((s[-1] - s) / blunt, 0, 1)) ** 2, .05, 1))
    side = np.cross(t[0], [0, 0, 1.] if abs(t[0][2]) < .9 else [1., 0, 0]); out = []
    for d in t:
        side = unit(side - d * (side @ d)); out.append(side)
    u = np.array(out); w = np.cross(t, u)
    a = np.arange(sides) / sides * 2 * np.pi
    way = np.cos(a)[None, :, None] * u[:, None] + np.sin(a)[None, :, None] * w[:, None]
    slope = np.gradient(r, s)[:, None, None]
    v = p[:, None] + r[:, None, None] * way
    n = unit(way - slope * t[:, None])
    i = np.arange(len(p) * sides).reshape(len(p), sides); j = np.roll(i, -1, 1)
    f = np.concatenate([np.stack([i[:-1].ravel(), j[:-1].ravel(), j[1:].ravel()], 1), np.stack([i[:-1].ravel(), j[1:].ravel(), i[1:].ravel()], 1)])
    k = len(p) * sides
    f = np.concatenate([f, np.stack([j[0], i[0], np.full(sides, k)], 1), np.stack([i[-1], j[-1], np.full(sides, k + 1)], 1)])
    return np.concatenate([v.reshape(-1, 3), p[:1], p[-1:]]), np.concatenate([n.reshape(-1, 3), -t[:1], t[-1:]]), f


OPENED = 7.                                                                   # so many mm of the two ducts lie open with the front half of the papilla
duct_wall = lambda r: np.maximum(.22, .22 * r)


def opened(p, r, k):
    """The last stretch of a duct, from the shared end on, and the rest of it, both in the order of p."""
    s = run(p)
    if k == 'bile duct':
        m = int(np.searchsorted(s, s[-1] - OPENED)); return (p[m:], r[m:]), (p[:m + 1], r[:m + 1])
    m = int(np.searchsorted(s, OPENED)); return (p[:m + 1], r[:m + 1]), (p[m:], r[m:])


def mouth(part, tissue, line, k, sides):
    """Where the whole duct begins behind the opened stretch: a cut wall round a hollow."""
    p, r = opened(*line[:2], k)[1]
    p, r = (p, r) if k == 'bile duct' else (p[::-1], r[::-1])
    p, r = steps(p, r) if k == 'bile duct' else tuple(a[::-1] for a in steps(p[::-1], r[::-1]))
    rim, hole = stub(p, r[-1], duct_wall(r[-1]) / r[-1], sides)
    return [(part, tissue, i, x[0], normals(*x), x[1]) for i, x in ((1, rim), (2, hole))]


def steps(p, r, wide=.55):
    """Fewer rings where the line is straight: about one for each `wide` radii or 9 degrees."""
    s = run(p)
    t = unit(np.gradient(p, axis=0))
    bend = np.append(0, np.cumsum(np.arccos(np.clip((t[1:] * t[:-1]).sum(1), -1, 1)))) / np.radians(11)
    way = bend + s / (r * 6)
    at = np.interp(np.linspace(0, way[-1], max(int(np.ceil(way[-1])) + 1, 4)), way, s)
    return np.stack([np.interp(at, s, p[:, k]) for k in range(3)], 1), np.interp(at, s, r)


def stub(p, r, wall, sides=26, deep=2.2):
    """The cut far end of a swept tube: rim and hollow, as two shapes, to go on the end of an open tube."""
    end, t = p[-1], unit(p[-1] - p[-3])
    u = unit(np.cross(t, [0, 0, 1.] if abs(t[2]) < .9 else [1., 0, 0])); w = np.cross(t, u)
    a = np.arange(sides) / sides * 2 * np.pi
    way = np.cos(a)[:, None] * u + np.sin(a)[:, None] * w
    def turn(prof):
        q = np.array(prof)
        v = end + q[:, None, :1] * r * way[None] + q[:, None, 1:] * r * t
        m = len(q); i = np.arange(m * sides).reshape(m, sides); j = np.roll(i, -1, 1)
        f = np.concatenate([np.stack([i[:-1].ravel(), j[:-1].ravel(), j[1:].ravel()], 1), np.stack([i[:-1].ravel(), j[1:].ravel(), i[1:].ravel()], 1)])
        return v.reshape(-1, 3), f
    o = 1 - wall
    rim = turn([(1, -.02), (.99, .03), (.97, .05), (o + .03, .05), (o, .02), (o - .01, -.03)])
    hole = turn([(o - .01, -.03), (o - .03, -.4), (o - .04, -1.2), (o - .2, -deep + .3), (o - .5, -deep), (.001, -deep - .05)])
    return rim, hole


def wide(kind, L):
    names = WIDE[kind]
    L, joins = dict(L), dict(JOINS)
    if kind == 'vein':                                                       # the ends of the thin veins, so that they flow into the wide ones
        names = names + []
        for k in ('front vein', 'back vein'):
            for e in (0, -1):
                q, r, part = L[k]; q, r = (q, r) if e == 0 else (q[::-1], r[::-1])
                m = int(np.searchsorted(run(q), JOINT)); s = run(q[:m])
                L[f'{k} {e}'] = q[:m], r[:m] * (1.15 - .13 * s / s[-1] - .40 * ease(s, JOINT - 2.2, JOINT)), part
                joins[(f'{k} {e}', 0)] = JOINS[(k, e)]; names.append(f'{k} {e}')
    pts = np.concatenate([L[k][0] for k in names])
    b = Box(pts.min(0) - 9, pts.max(0) + 9, .4)
    d = np.full(b.n, 9., np.float32)
    g = b.points().astype(np.float32)
    for k in names:
        t = tube_field(b, *L[k][:2], reach=7.)
        soft_ = np.full(b.n, .15, np.float32)
        for (a, e), of in joins.items():
            if a == k and of in names or of == k and a in names and names.index(a) < names.index(k):
                c = L[a][0][e]
                R = min(L[a][1].max(), L[of][1].max())
                soft_ += 1.5 * R * np.exp(-((g - c) ** 2).sum(-1) / (2.2 * R) ** 2)
        h = np.clip(.5 + .5 * (t - d) / soft_, 0, 1)
        d = t + (d - t) * h - soft_ * h * (1 - h)
    stubs = []
    for k in names:
        ends = OPEN.get(k, ())
        for e in np.atleast_1d(ends):
            p, r, _ = L[k]
            p, r = (p, r) if e == -1 else (p[::-1], r[::-1])
            c, t, R = p[-1], unit(p[-1] - p[-6]), r[-4]
            rin = R - max(R * WALL[kind], min(.8, .34 * R))                  # thick enough for the grid to hold
            back = p[-1 - int(min(2.3 * R / .5, len(p) - 1)):]
            some = np.abs(g - c).max(-1) < 3.6 * R
            q = g[some]
            s = (q - c) @ t
            hole = np.min([np.linalg.norm(q - x, axis=1) for x in np.concatenate([back, c + t * np.arange(.4, 3, .4)[:, None]])], 0) - rin
            x = np.maximum(d[some], np.where(np.linalg.norm(q - c, axis=1) < 1.6 * R, s, -9))
            d[some] = x if R < SMALL else np.maximum(x, -hole)                 # the hollow of a thin one is made with its rim
            stubs.append((c, t, R, rin, back))
    v, q = nets(b, d)
    f = triangles(v, q)
    v = even_out(f, v, 1)
    n = unit(b.slope(d, v, .45))
    # the grid cannot hold a clean rim: the last half mm is taken off and put back as rings of even points
    for c, t, R, rin, back in stubs:
        w = np.where(np.linalg.norm(v - c, axis=1) < 1.6 * R, (v - c) @ t + .5, -1.)
        v, f, w, (n,) = carve(v, f, w, [n])
        f, v, n = used(f[w[f].sum(1) < 0], v, n)
    n = unit(n)
    rims, ends_ = [], loops(f)
    for c, t, R, rin, back in stubs:
        mine = [l for l in ends_ if np.linalg.norm(v[l].mean(0) - c) < R]
        assert len(mine) == (1 if R < SMALL else 2), f'{kind}: {len(mine)} open rings at a cut end'
        size = [np.linalg.norm(v[l] - v[l].mean(0), axis=1).mean() for l in mine]
        rims.append((c, t, R, rin, mine[int(np.argmax(size))], None if R < SMALL else mine[int(np.argmin(size))]))
    near = np.ones(len(v)) * 9
    for c, t, R, rin, back in stubs:
        s = (v - c) @ t
        rad = np.linalg.norm(v - c - s[:, None] * t, axis=1)
        off = np.min([np.linalg.norm(v - x, axis=1) for x in back], 0)
        m = np.linalg.norm(v - c, axis=1) < 3.2 * R
        inner = np.where(s > -.8 * R, rad, off) - (rin + .12)
        near = np.where(m, np.minimum(near, inner), near)
    parts = sorted({L[k][2] for k in names})
    dist = lambda v: np.stack([np.min([(lambda dd, i: dd - r[i])(*cKDTree(p).query(v)) for p, r, part in (L[k] for k in names) if part == x], 0) for x in parts], 1)
    D = dist(v)
    for k in range(len(parts)):
        w = D[:, k] - np.min(np.delete(D, k, 1), 1) if len(parts) > 1 else D[:, 0] * 0 - 1
        v, f, w, (near, n) = carve(v, f, w, [near, n])
        D = dist(v)
    who = D[f].mean(1).argmin(1)
    kindof = np.where(near[f].mean(1) < 0, 2, 0)                            # the hollow is a surface of its own
    n = unit(n)
    out = []
    lab = who * 3 + kindof
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1); tt = np.tile(np.arange(len(f)), 3)
    o = np.lexsort((e[:, 1], e[:, 0])); e, tt = e[o], tt[o]; same = np.flatnonzero((e[1:] == e[:-1]).all(1)); m = lab[tt[same]] != lab[tt[same + 1]]
    lock = np.zeros(len(v), bool); lock[e[same[m]]] = True
    for l in ends_:
        lock[l] = True
    # thinning knows nothing of the borders: thin each piece by itself, its border held
    for l in np.unique(lab):
        h = thin(v, n, f[lab == l], .06, .32, lock, name=kind)
        h, vv, nn = used(h, v, n)
        out.append((parts[l // 3], kind, l % 3, vv, nn, h))
    for c, t, R, rin, a, b_ in rims:
        part = parts[int(dist(c[None])[0].argmin())]
        out += [(part, kind, k, *x) for k, x in ring_end(v, n, a, b_, c, t, R, rin)]
    return out


def ring_end(v, n, outer, inner, c, t, R, rin, sides=36):
    """The last half mm of a cut vessel: from its two open rings (numbers into v) to an even, round rim. Gives (kind, (points, normals, triangles))."""
    u = unit(np.cross(t, [0, 0, 1.] if abs(t[2]) < .9 else [1., 0, 0])); w = np.cross(t, u)
    a = np.arange(sides) / sides * 2 * np.pi
    way = np.cos(a)[:, None] * u + np.sin(a)[:, None] * w
    ring = lambda r, up: c + r * way + up * t
    out = []
    if inner is None:                                                        # a hollow of its own
        rows = [(rin, -.10), (rin, -.8 * R), (.75 * rin, -1.7 * R), (.002, -2.0 * R)]
        p = np.concatenate([ring(r, up) for r, up in rows]); i = np.arange(len(rows) * sides).reshape(len(rows), sides); j = np.roll(i, -1, 1)
        f = np.concatenate([np.stack([i[:-1].ravel(), j[:-1].ravel(), j[1:].ravel()], 1), np.stack([i[:-1].ravel(), j[1:].ravel(), i[1:].ravel()], 1)])
        f = f if (normals(p, f)[:sides] * way).sum() < 0 else f[:, ::-1]
        out.append((2, (p, normals(p, f), f)))
    for kind, old, r, sg in ((0, outer, R, 1), (2, inner, rin, -1))[:1 if inner is None else 2]:
        q = v[old]; m = q.mean(0)
        turn = np.unwrap(np.arctan2((q - m) @ w, (q - m) @ u))
        if turn[-1] < turn[0]:
            q, old = q[::-1], old[::-1]
        p = np.concatenate([q, ring(r, -.10)])
        f = zip_rings(p, np.arange(len(q)), len(q) + np.arange(sides))
        nn = np.concatenate([n[old], sg * way])
        if (normals(p, f)[len(q):] * sg * way).sum() < 0:
            f = f[:, ::-1]
        out.append((kind, (p, nn, f)))
    soft_ = min(.10, .3 * (R - rin))
    rows = [(R, -.10, way), (R - .3 * soft_, -.03, unit(way + t)), (R - soft_, 0, 0 * way + t), (rin + soft_, 0, 0 * way + t), (rin + .3 * soft_, -.03, unit(t - way)), (rin, -.10, -way)]
    p = np.concatenate([ring(r, up) for r, up, _ in rows]); nn = np.concatenate([x for _, _, x in rows])
    i = np.arange(len(rows) * sides).reshape(len(rows), sides); j = np.roll(i, -1, 1)
    f = np.concatenate([np.stack([i[:-1].ravel(), j[:-1].ravel(), j[1:].ravel()], 1), np.stack([i[:-1].ravel(), j[1:].ravel(), i[1:].ravel()], 1)])
    if (normals(p, f)[2 * sides:4 * sides] @ t).mean() < 0:
        f = f[:, ::-1]
    return out + [(1, (p, nn, f))]


def twigs(p, r, tree, rad, inside, rng, first=5., every=3.9, long=(9.5, 5.0)):
    """Side branches of a duct: (line, half widths)."""
    s = run(p); t = unit(np.gradient(p, axis=0)); out = []
    at, k = first, 0
    while at < s[-1] - 2:
        c = np.array([np.interp(at, s, p[:, i]) for i in range(3)]); d = unit(np.array([np.interp(at, s, t[:, i]) for i in range(3)])); R = np.interp(at, s, r)
        up = unit(np.array([0, 0, 1.]) - d * d[2]); back = np.cross(d, up); back = back if back[1] > 0 else -back
        best = None
        for _ in range(26):
            a = np.radians(rng.uniform(-40, 34)) + (0 if k % 2 else np.pi)
            side = up * np.cos(a) + back * abs(np.sin(a)) * (1 if rng.random() < .6 else -.6)
            side = unit(side - d * (side @ d))
            lean = np.radians(rng.uniform(62, 88))
            way = unit(side * np.sin(lean) + d * np.cos(lean))
            L = long[(k // 2) % 2] * rng.uniform(.75, 1.2) * (.75 + .25 * R / 1.7)
            bend, sway = rng.normal(size=3) * .30, rng.normal(size=3) * .22
            q = np.array([c + way * x + bend * (x / L) ** 2 * L * .55 + sway * np.sin(x * 1.1) * x / L for x in np.linspace(0, L, 24)])
            deep = inside(q)
            n_ok = int(np.argmax(np.append(deep > -1.5, True)))
            dd, i = tree.query(q[4:]); hit = dd < rad[i] + .75
            n_ok = min(n_ok, 4 + int(np.argmax(np.append(hit, True))) - 1)
            if best is None or n_ok > best[0]:
                best = n_ok, q[:max(n_ok, 2)], way, side
            if n_ok >= 23:
                break
        n_ok, q, way, side = best
        if n_ok > 7:
            r0 = np.clip(.30 * R, .34, .55)
            q = smooth(q[::4] if len(q) > 9 else q[::2], .4)
            out.append((q, r0 + (.24 - r0) * np.linspace(0, 1, len(q)) ** .7))
            for j in range(rng.integers(2, 5) if n_ok > 13 else rng.integers(1, 3)):
                x = rng.uniform(.30, .88); m = int(x * (len(q) - 1)); g = unit(q[min(m + 2, len(q) - 1)] - q[m - 1])
                o = unit(np.cross(g, rng.normal(size=3) * [.5, 1.2, .5])); w = unit(g * .62 + o * (1 if j % 2 else -1))
                l = rng.uniform(2.2, 5.0)
                u_ = rng.normal(size=3) * .12
                e = np.array([q[m] + w * y + u_ * y * y / 2 for y in np.linspace(0, l, 7)])
                e = e[:max(4, int(np.argmax(np.append(inside(e) > -1.4, True))))]
                if (inside(e) < -1.4).all() and (tree.query(e)[0] > .9).all():
                    out.append((e, np.linspace(.26, .17, len(e))))
        at += every * rng.uniform(.8, 1.25); k += 1
    return out


def main():
    L, z = load()
    S = []                                                                    # part, tissue, kind (0 outside, 1 cut wall, 2 hollow), v, n, f
    for kind in WIDE:
        S += wide(kind, L)
    small = {'front arch': 1, 'back arch': 1, 'dorsal artery': 1, 'dorsal artery 2': 1, 'great artery': 1, 'great artery 2': 0, 'tail artery': 0, 'tail artery 2': 0, 'front vein': 1, 'back vein': 1}   # 1: joined at both ends
    b, d, _ = block()
    inside = lambda q: b.at(d, q)
    for k, both in small.items():
        p, r, part = L[k]
        p2, r2 = steps(p, r)
        wide_ = .6
        s = run(p2)
        if k in ('front vein', 'back vein'):                                 # its ends are made with the wide veins
            s = run(p); m = (s > JOINT - 3) & (s < s[-1] - JOINT + 3)
            S.append((part, 'vein', 0, *sweep(*steps(p[m], r[m] * (1 - .40 * ease(np.abs(s[m] - s[-1] / 2), s[-1] / 2 - JOINT + 1, s[-1] / 2 - JOINT + 3))), 12)))
            continue
        r2 = r2 * (1 + wide_ * np.exp(-(s / 1.5) ** 2) + (wide_ * np.exp(-((s[-1] - s) / 1.5) ** 2) if both else 0))
        S.append((part, 'vein' if 'vein' in k else 'artery', 0, *sweep(p2, r2, 12, 0, 0 if both else 2.5)))
    # small branches of the arches to the bowel and into the head; of the splenic artery and into the splenic vein along the gland
    rng = np.random.default_rng(3)
    pts = np.concatenate([L[k][0] for k in L]); rad = np.concatenate([L[k][1] for k in L]); own = np.concatenate([np.full(len(L[k][0]), i) for i, k in enumerate(L)])
    B = np.load(f'{TMP}/bowel_line.npz')
    even = nd.gaussian_filter(d, 1.6)
    to_gland = lambda q: unit(-b.slope(even, q, .8))
    rings = cKDTree(B['c'])
    def in_bowel(q):
        """How deep a point lies in the duodenum, mm (minus: outside)."""
        _, i = rings.query(q); x = q - B['c'][i]
        a = np.arctan2((x * B['w'][i]).sum(1), (x * B['u'][i]).sum(1)) / (2 * np.pi) * B['R'].shape[1] % B['R'].shape[1]
        return B['R'][i, a.astype(int) % B['R'].shape[1]] - np.linalg.norm(x, axis=1)
    count = {}
    def sprig(k, sites, goal, l, r0):
        """Small branches: each runs over the surface and then dives into the gland, or into the wall of the bowel; what does not get there is left out."""
        p, r, part = L[k]; i0 = list(L).index(k)
        tree = cKDTree(pts[own != i0]); rr = rad[own != i0]
        for x in sites:
            for _ in range(12):
                i = int(np.clip(x + rng.uniform(-.03, .03), 0, 1) * (len(p) - 1)); q = [p[i]]
                t = unit(p[min(i + 2, len(p) - 1)] - p[max(i - 2, 0)]) * rng.choice([-1, 1])
                ok = False
                if goal == 'gland':
                    n = -to_gland(p[i][None])[0]; side = unit(np.cross(t, n)) * (rng.choice([-1, 1]) if k != 'splenic artery' else 0)
                    way = unit(side + .5 * t) if k != 'splenic artery' else unit(.35 * t - n)
                    far_ = l * rng.uniform(.7, 1.2)
                    for step in range(60):
                        inn = to_gland(q[-1][None])[0]; x_ = b.at(d, q[-1][None])[0]
                        dive = ease(step * .35, far_ - 5, far_) if k != 'splenic artery' else .8
                        flat = way - inn * (way @ inn)
                        way = unit(way + rng.normal(size=3) * .10)
                        go = unit(unit(flat) * (1 - dive) + inn * (dive + (.5 * np.clip(x_ - .1, -.5, 1) if dive < .05 else 0)))
                        q.append(q[-1] + go * .35)
                        if b.at(d, q[-1][None])[0] < -3.2:
                            ok = True; break
                else:
                    for step in range(40):
                        j_ = rings.query(q[-1])[1]; go = unit(B['c'][j_] - q[-1])
                        go = unit(go + .35 * t * np.exp(-step / 5) + rng.normal(size=3) * .08); x_ = b.at(d, q[-1][None])[0]
                        out_ = -to_gland(q[-1][None])[0]
                        if x_ < .3:                                           # over the gland, not through it
                            go = unit(go - out_ * min(go @ out_, 0) + out_ * min(.6 * (.3 - x_), .8))
                        q.append(q[-1] + go * .35)
                        if in_bowel(q[-1][None])[0] > 1.5:
                            ok = True; break
                q = np.array(q)
                if len(q) < 5 or not ok:
                    continue
                dd, j = tree.query(q[4:]); clash = (dd < rr[j] + r0 + .1).any()
                if not clash:
                    break
            else:
                continue
            q = smooth(q[np.unique(np.r_[np.arange(0, len(q), 4), len(q) - 1])], .5)
            S.append((part, 'vein' if 'vein' in k else 'artery', 0, *sweep(*steps(q, r0 * np.linspace(1, .2, len(q)) ** .6), 7, .9, .15)))
            count[k] = count.get(k, 0) + 1
    sprig('front arch', np.linspace(.18, .72, 8), 'bowel', 8, .42); sprig('front arch', np.linspace(.22, .74, 6), 'gland', 7, .42)
    sprig('back arch', np.linspace(.36, .66, 5), 'bowel', 9, .40); sprig('back arch', np.linspace(.3, .75, 5), 'gland', 7, .40)
    sprig('front vein', np.linspace(.3, .72, 5), 'gland', 7, .42); sprig('back vein', np.linspace(.32, .72, 5), 'gland', 7, .42)
    low = [np.argmin(np.where(np.abs(L['splenic artery'][0][:, 0] - x) < 6, b.at(d, L['splenic artery'][0]), 99)) / (len(L['splenic artery'][0]) - 1) for x in (19, 57)]
    sprig('splenic artery', low, 'gland', 6, .55); sprig('splenic vein', (.24, .36, .47, .58), 'gland', 5, .6)
    print('small branches', count)
    # ducts
    for k in ('pancreatic duct', 'accessory duct', 'bile duct'):
        p, r, part = L[k]
        if k != 'accessory duct':                                            # their last stretch is cut open together with the papilla: papilla.py
            p, r = opened(p, r, k)[1]
        if k == 'bile duct':
            p, r = p[::-1], r[::-1]
            p2, r2 = steps(p, r)
            v, n, f = sweep(p2, r2, 28)
            f = f[:-56]                                                       # open at both ends: the cut above, the papilla below
            S.append((part, 'bile', 0, v, n, f))
            rim, hole = stub(p2, r2[-1], .16, 28)
            S += [(part, 'bile', 1, rim[0], normals(*rim), rim[1]), (part, 'bile', 2, hole[0], normals(*hole), hole[1])]
            S += mouth(part, 'bile', L[k], k, 28)
            continue
        p2, r2 = steps(p, r)
        v, n, f = sweep(p2, r2, 22, 0, 0 if k == 'accessory duct' else 1.5)
        if k == 'pancreatic duct':
            f = f[(f != len(v) - 2).all(1)]                                   # open toward the papilla
            S += mouth(part, 'duct', L[k], k, 22)
        S.append((part, 'duct', 0, v, n, f))
        i0 = list(L).index(k)
        tree = cKDTree(pts[own != i0]); rr = rad[own != i0]
        if k == 'accessory duct':
            tw = twigs(p[::-1], r[::-1], tree, rr, inside, np.random.default_rng(8), 5, 4.2, (6.5, 4))
            tw = [t for t in tw if np.linalg.norm(t[0][0] - z['minor']) > 5]
        else:
            tw = twigs(p, r, tree, rr, inside, np.random.default_rng(4), 9.5, 3.0, (11., 6.5))
        print(k, len(tw), 'twigs')
        for q, w in tw:
            q2, w2 = steps(q, w * 3.4); w2 = w2 / 3.4
            S.append((part, 'duct', 0, *sweep(q2, w2, 7 if w[0] > .3 else 5, .7, w2[-1])))
    out, n = {}, {}
    for part, tissue, kind, v, nn, f in S:
        key = f'{part}:{tissue}:{kind}'
        out.setdefault(key, []).append((v, nn, f))
    res = {}
    for key, x in out.items():
        k = np.cumsum([0] + [len(a[0]) for a in x])
        res[f'{key}/v'] = np.concatenate([a[0] for a in x]).astype(np.float32); res[f'{key}/n'] = np.concatenate([a[1] for a in x]).astype(np.float32); res[f'{key}/f'] = np.concatenate([a[2] + j for a, j in zip(x, k)])
        print(f'{key:44}{len(res[key + "/f"]):7}')
    np.savez(f'{TMP}/tubes.npz', **res)


if __name__ == '__main__':
    main()
