"""The two blocks of skin: their sizes, where everything lies, and the surfaces between the layers.
Real millimetres. Each block runs from -1.5 to 1.5 both ways and its top lies at 0; +x is the viewer's right, -y the front cut face, +z out of the skin.
A is the back of the forearm, B the pad of the index finger. Sizes and places follow research/inside/skin/look.md (sections 3 and 5)."""
import functools, os
import numpy as np
from numba import njit
from scipy import ndimage as nd
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
TMP = f'{HERE}/tmp'
HALF, FINE, FAR = 1.5, .005, 1.62                                           # half a block; the step of the surfaces, and how far they are known
DEEP = {'A': 3.6, 'B': 3.9}                                                  # where the block is cut off below
RIDGE = .47                                                                  # from one ridge of the fingerprint to the next
unit = lambda a: a / np.linalg.norm(a, axis=-1, keepdims=True).clip(1e-12)
ease = lambda x, a, b: (lambda t: t * t * (3 - 2 * t))(np.clip((np.asarray(x, float) - a) / (b - a), 0, 1))

# hairs: where each leaves the skin. One root lies whole in the block; the others are opened by its front, left and right faces
HAIRS = {'whole': (.50, .15), 'front': (.55, -1.5), 'left': (-.95, 1.0), 'right': (1.9, 1.0)}
ROOT = np.array([(0, 0), (-.18, -.14), (-.40, -.35), (-.80, -.70), (-1.20, -1.10), (-1.42, -1.42), (-1.55, -1.70)])       # from the exit down: along x, and depth
SHAFT = np.array([(0, 0), (.24, .185), (.52, .36), (.82, .50), (1.10, .59)])                                             # and up, out of the skin
PORES_A = [(1.10, -1.5), (.60, -1.0), (-.36, -.86), (-1.22, -.62), (.50, -.45), (.34, .58), (1.22, .32), (-.36, 1.18), (-1.2, .62), (1.16, 1.2)]        # 10 sweat glands
DEPTH_A = [-1.22, -1.27, -1.24, -1.25, -1.28, -1.23, -1.26, -1.24, -1.27, -1.24]
PORES_B = [[-1.24, -.66, -.08, .50, 1.08], [-1.5, -.93, -.36, .21, .78, 1.33], [-1.12, -.52, .06, .66, 1.24], [-1.5, -.88, -.27, .36, .97], [-1.30, -.72, -.12, .44, 1.0], [-1.5, -.96, -.38, .20, .76, 1.32]]        # 32, along the tops of the six ridges


# ------------------------------------------------------------------ noise, seeds, fields between seeds
AXIS = np.arange(-FAR, FAR + 1e-9, FINE)                                    # the surfaces are depths over this fine square of points
X, Y = np.meshgrid(AXIS, AXIS, indexing='ij')


def wander(over, seed=0, stretch=(1, 1)):
    """Smooth noise over the fine square, about -1 to 1, wandering over so many mm (`stretch`: further along x or y)."""
    a = np.random.default_rng(seed).normal(size=(len(AXIS), len(AXIS)))
    a = nd.gaussian_filter(a, [over * k / 3.6 / FINE for k in stretch], mode='wrap', truncate=3)
    return a / a.std() * .5


def scatter(per, size, seed, fixed=None, rounds=14, jitter=.1):
    """Points spread evenly over a square of `size` (half), `per` to the square mm; the fixed ones stay where they are."""
    rng = np.random.default_rng(seed)
    n = int(per * (2 * size) ** 2)
    fixed = np.zeros((0, 2)) if fixed is None else np.asarray(fixed, float)
    p = rng.uniform(-size, size, (n - len(fixed), 2))
    probe = rng.uniform(-size, size, (n * 60, 2))
    for _ in range(rounds):
        near = cKDTree(np.concatenate([fixed, p])).query(probe)[1] - len(fixed)
        c = np.bincount(near[near >= 0], minlength=len(p)).clip(1)
        p = np.stack([np.bincount(near[near >= 0], weights=probe[near >= 0, k], minlength=len(p)) / c for k in (0, 1)], 1)
    return np.concatenate([fixed, p + rng.normal(0, jitter / per ** .5, p.shape)])


def cells(p, seeds, k=7):
    """For every point: its nearest seed, how far that is, and how far it is to the wall of its field."""
    d, i = cKDTree(seeds).query(p, k=k)
    gap = np.linalg.norm(seeds[i[..., 1:]] - seeds[i[..., :1]], axis=-1)
    return i[..., 0], d[..., 0], ((d[..., 1:] ** 2 - d[..., :1] ** 2) / (2 * gap)).min(-1)


def furrows():
    """The net of main furrows on the arm: two sets of long lines that cross at a slant, most fields between them split once more, so that they have three to five sides.
    Hairs leave where lines cross. One row for each piece of a line: from, to, how deep; and how many fields the block shows."""
    rng, n = np.random.default_rng(6), range(-6, 7)
    a, b = .51 * np.array([np.cos(.30), np.sin(.30)]), .52 * np.array([np.cos(1.52), np.sin(1.52)])
    knot = {(i, j): i * a + j * b + rng.normal(0, .066, 2) for i in n for j in n}
    for h in ('whole', 'front', 'left'):
        knot[min(knot, key=lambda k: np.linalg.norm(knot[k] - HAIRS[h]))] = np.array(HAIRS[h], float)
    lines, count = [], 0
    here = lambda q: (abs(q) <= HALF).all()
    for (i, j), p in knot.items():
        if i == n[-1] or j == n[-1]:
            continue
        right, up, over = knot[i + 1, j], knot[i, j + 1], knot[i + 1, j + 1]
        count += here((p + right + up + over) / 4)
        for q, share, deep in ((right, .97, 1.), (up, .90, .92)):
            if rng.random() < share:
                lines.append((*p, *q, deep * rng.uniform(.82, 1.12)))
            else:
                count -= here((p + q) / 2)
        if rng.random() < .66:
            one, two = (p, over) if rng.random() < .3 else (right, up)
            lines.append((*one, *two, rng.uniform(.50, .85))); count += here((p + right + up + over) / 4)
    return np.array(lines), int(count)


@njit(cache=True, fastmath=True)
def _net(x, y, lines, wide):
    """How deep the net of furrows is at each point (0 to 1), and how far off its nearest line lies."""
    deep, far = np.zeros(len(x)), np.empty(len(x))
    for i in range(len(x)):
        near = 1e9
        for k in range(len(lines)):
            ax, ay, bx, by, d = lines[k]
            ux, uy = bx - ax, by - ay
            t = ((x[i] - ax) * ux + (y[i] - ay) * uy) / (ux * ux + uy * uy)
            t = 0. if t < 0 else 1. if t > 1 else t
            r = ((x[i] - ax - t * ux) ** 2 + (y[i] - ay - t * uy) ** 2) ** .5
            near = min(near, r)
            if r < 5 * wide:
                deep[i] = max(deep[i], d * np.exp(-(r / (wide * (.55 + .45 * d))) ** 1.35))
        far[i] = near
    return deep, far


# ------------------------------------------------------------------ surfaces
def at(field, x, y):
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    return nd.map_coordinates(field, [(x.ravel() + FAR) / FINE, (y.ravel() + FAR) / FINE], order=1, mode='nearest').reshape(x.shape)


steep = lambda f: np.sqrt(1 + sum(g ** 2 for g in np.gradient(f, FINE)))


def ridge_middle(k, y):
    """Where the middle of ridge k runs: the ridges wind a little, together."""
    return (k - 2.5) * RIDGE + .030 * np.sin(1.7 * y + 1.1) + .013 * np.sin(3.9 * y + 2.2) - (.030 * np.sin(-2.55 + 1.1) + .013 * np.sin(-5.85 + 2.2))


def papillae_a():
    rng = np.random.default_rng(3)
    row = np.arange(-1.72, 1.72, .142)
    front = np.stack([row, -1.5 + rng.normal(0, .008, len(row))], 1)
    side = np.stack([1.5 + rng.normal(0, .008, len(row)), row], 1)[(row > -1.38)]
    return scatter(57, 1.75, 4, np.concatenate([front, side]), jitter=.09)


def papillae_b():
    """Two rows to each ridge, one on either side of its deep peg. The first of every row is cut in half by the front face."""
    rng = np.random.default_rng(8)
    out = []
    for k in range(-1, 7):
        for side in (-1, 1):
            y = -1.65 + np.arange(23) * .15 + rng.normal(0, .013, 23)
            y[1] = -1.5 + rng.normal(0, .006)
            out.append(np.stack([ridge_middle(k, y) + side * (.092 + rng.normal(0, .006, 23)), y, np.full(23, k), np.full(23, side)], 1))
    p = np.concatenate(out)
    return p, .2 * (1 + .09 * rng.normal(size=len(p))).clip(.8, 1.2)


@functools.cache
def layout():
    """Everything that is scattered by chance (always the same chance)."""
    rng = np.random.default_rng(21)
    pa, (pb, high) = papillae_a(), papillae_b()
    touch = np.zeros(len(pb), bool)
    inside = (abs(pb[:, 0]) <= HALF) & (abs(pb[:, 1]) <= HALF + .02)
    pick = rng.permutation(np.flatnonzero(inside))[:180]                      # 20 to the square mm
    touch[pick] = True
    pores = np.array([(ridge_middle(k, y), y) for k, row in enumerate(PORES_B) for y in row])
    return {'pa': pa, 'pb': pb, 'high': high, 'touch': touch, 'pores_b': pores}


def window(x, y, r):
    """The part of the fine square within r of a point."""
    return [int(v) for c in (x, y) for v in np.clip([(c - r + FAR) / FINE, (c + r + FAR) / FINE], 0, len(AXIS))]


def valley(seeds, near):
    """The spot between three papillae that lies nearest to a point."""
    from scipy.spatial import Voronoi
    v = Voronoi(seeds).vertices
    return np.array([v[np.argmin(((v - p) ** 2).sum(1))] for p in np.asarray(near, float)])


def surfaces():
    L, P, out = layout(), np.stack([X, Y], -1), {}
    # ---- A: the top, with its net of furrows
    bent = P + np.stack([.030 * wander(.34, 1) + .010 * wander(.12, 2), .030 * wander(.34, 3) + .010 * wander(.12, 4)], -1)
    for h in ('whole', 'front', 'left'):                                     # (no bend where lines cross at a hair)
        bent += (P - bent) * np.exp(-((X - HAIRS[h][0]) ** 2 + (Y - HAIRS[h][1]) ** 2) / .12 ** 2)[..., None]
    net, e = (q.reshape(X.shape) for q in _net(*bent.reshape(-1, 2).T.copy(), furrows()[0], .038))
    _, _, e2 = cells(bent + .02 * np.stack([wander(.2, 5), wander(.2, 6)], -1), scatter(25, 1.9, 6, jitter=.22))
    top = -.056 * (1 + .25 * wander(.5, 7)) * net - .015 * (1 + .7 * wander(.3, 8)).clip(.15, 2) * np.exp(-(e2 / .016) ** 1.7)
    top += .012 * ease(e, 0, .20) + .0045 * wander(.26, 9) + .0022 * wander(.07, 10) + .0008 * wander(.03, 11)
    for h in ('whole', 'front', 'left'):                                     # the funnel a hair comes out of, drawn out the way it leans
        dx, dy = X - HAIRS[h][0], Y - HAIRS[h][1]
        top -= .050 * np.exp(-((dx - .012) / .085) ** 2 - (dy / .060) ** 2)
    ducts = valley(L['pa'], PORES_A)
    ducts[0] = ducts[0] * [1, 0] + [0, -1.5]
    for x, y in ducts:
        top -= .016 * np.exp(-((X - x) ** 2 + (Y - y) ** 2) / .022 ** 2)
    top = nd.gaussian_filter(top, 1.2)
    top -= np.percentile(top[40:-40, 40:-40], 92)
    horn = top - .018 * steep(nd.gaussian_filter(top, 1.5))
    # ---- A: the papillae, low blunt cones in a net; the pegs between them uneven, a few twice as deep
    low = nd.gaussian_filter(horn, .030 / FINE) - .050
    peg = .050 * (1 + .40 * wander(.42, 12)) + .055 * ease(wander(.55, 13), .55, 1.2)
    rng, bump = np.random.default_rng(9), np.zeros_like(X)
    for x, y in L['pa']:
        i0, i1, j0, j1 = window(x, y, .17)
        if i1 - i0 > 2 and j1 - j0 > 2:
            a, s, w = rng.uniform(0, np.pi), rng.uniform(.84, 1.16), rng.uniform(.050, .058)
            dx, dy = X[i0:i1, j0:j1] - x, Y[i0:i1, j0:j1] - y
            r2 = ((dx * np.cos(a) + dy * np.sin(a)) * s) ** 2 + ((dy * np.cos(a) - dx * np.sin(a)) / s) ** 2
            bump[i0:i1, j0:j1] += (rng.uniform(.74, 1.1) * np.exp(-(r2 / w ** 2) ** 1.35 / 1.1)) ** 4
    pap = low - peg * (1 - bump ** .25) + .0022 * wander(.06, 14)
    for h in ('whole', 'front', 'left'):                                     # round a hair the epidermis turns down into its sheath
        dx, dy = X - HAIRS[h][0] + .05, Y - HAIRS[h][1]
        pap -= .060 * np.exp(-(dx / .11) ** 2 - (dy / .085) ** 2)
    pap = nd.gaussian_filter(pap, 1.4)
    out |= {'A/top': top, 'A/horn': horn, 'A/pap': pap, 'A/mid': np.minimum(-.262 + .011 * wander(.6, 15) + .004 * wander(.15, 16), nd.gaussian_filter(pap, 5) - .055)}
    # ---- B: ridges, cut lengthwise by nothing: they run away from the viewer
    phase = np.stack([X - ridge_middle(k, Y) for k in range(-1, 7)])
    k = abs(phase).argmin(0)
    off = np.take_along_axis(phase, k[None], 0)[0] / RIDGE                   # -0.5 to 0.5 across a ridge
    hump = np.clip(.5 + .5 * np.cos(2 * np.pi * off), 0, 1)
    top = -.100 * (1 + .10 * wander(.8, 21)) * (1 - hump ** .62) + .0030 * wander(.055, 22, (3.4, 1)) + .0050 * wander(.35, 23) + .0012 * wander(.03, 20)
    for x, y in L['pores_b']:                                                # the trumpet-shaped mouths of the sweat ducts
        r = np.hypot((X - x), (Y - y) * .85)
        top += .006 * np.exp(-((r - .06) / .022) ** 2) - .055 * np.exp(-(r / .036) ** 2.4)
    top -= np.percentile(top[40:-40, 40:-40], 95)
    bulge = np.zeros_like(X)
    pb, high = L['pb'], L['high']
    for (x, y, *_), has in zip(pb, L['touch']):
        if has:
            bulge = np.maximum(bulge, .025 * np.exp(-((X - x) ** 2 + (Y - y) ** 2) / .055 ** 2))
    horn = -.250 - .078 * (1 - hump ** .8) + .006 * wander(.25, 24) + bulge      # the border arches up under every ridge (Corniani 2025, fig. 1A and 1C; how far is read by eye)
    # ---- B: tall blunt cones, two rows to a ridge; the peg between the rows deep, the one under a groove shallow
    floor = -.562 + .085 * ease(abs(off), .10, .30) + .010 * wander(.3, 25) + .006 * wander(.09, 19)
    share = np.zeros_like(X)
    best = np.zeros_like(X)
    rng = np.random.default_rng(31)
    for (x, y, *_), h in zip(pb, high):
        a, s, lean = rng.uniform(0, np.pi), rng.uniform(.9, 1.12), rng.normal(0, .010, 2)
        i0, i1, j0, j1 = window(x, y, .12)
        if i1 - i0 < 3 or j1 - j0 < 3:
            continue
        dx, dy = X[i0:i1, j0:j1] - x, Y[i0:i1, j0:j1] - y
        u, v = (dx * np.cos(a) + dy * np.sin(a)) * s, (dy * np.cos(a) - dx * np.sin(a)) / s
        r = np.hypot(u, v) / .078
        r = r * (1 + .05 * np.cos(3 * np.arctan2(v, u) + a * 5))
        cone = (1 - r.clip(0, 1) ** 2.7) ** .82
        tip = -.362 + (h - .2) * .45 + bulge[i0:i1, j0:j1]
        z = cone * 1.0
        here = z > best[i0:i1, j0:j1]
        best[i0:i1, j0:j1] = np.maximum(best[i0:i1, j0:j1], z)
        share[i0:i1, j0:j1] = np.where(here, tip, share[i0:i1, j0:j1])
    share = np.where(best > 0, share, -.362)
    pap = floor + (share - floor) * best
    for x, y in L['pores_b']:                                                # the duct enters at the bottom of the deep peg
        pap -= .030 * np.exp(-((X - x) ** 2 + (Y - y) ** 2) / .026 ** 2)
    pap = nd.gaussian_filter(pap, 1.3) + .0020 * wander(.05, 26)
    out |= {'B/top': top, 'B/horn': horn, 'B/pap': pap, 'B/mid': -.675 + .012 * wander(.5, 27) + .005 * wander(.14, 28), 'B/hump': hump}
    return {k: v.astype(np.float32) for k, v in out.items()}, ducts


# ------------------------------------------------------------------ hair roots, as distances (below 0 inside)
@njit(cache=True, fastmath=True)
def _chain(p, q, r):
    """How far points lie from a row of balls of changing size, run together."""
    out = np.empty(len(p))
    for i in range(len(p)):
        best = 1e9
        for s in range(len(q) - 1):
            dx, dy, dz = q[s + 1, 0] - q[s, 0], q[s + 1, 1] - q[s, 1], q[s + 1, 2] - q[s, 2]
            ax, ay, az = p[i, 0] - q[s, 0], p[i, 1] - q[s, 1], p[i, 2] - q[s, 2]
            t = (ax * dx + ay * dy + az * dz) / (dx * dx + dy * dy + dz * dz + 1e-12)
            t = 0. if t < 0 else 1. if t > 1 else t
            d = ((ax - t * dx) ** 2 + (ay - t * dy) ** 2 + (az - t * dz) ** 2) ** .5 - (r[s] + t * (r[s + 1] - r[s]))
            best = d if d < best else best
        out[i] = best
    return out


def chain(p, q, r):
    p = np.asarray(p, float)
    q = np.asarray(q, float)
    return _chain(p.reshape(-1, 3), q, np.broadcast_to(np.asarray(r, float), len(q)).copy()).reshape(p.shape[:-1])


@njit(cache=True, fastmath=True)
def _along(p, q, way):
    d, s = np.empty(len(p)), np.empty(len(p))
    for i in range(len(p)):
        best, at = 1e18, 0.
        for k in range(len(q) - 1):
            e, a = q[k + 1] - q[k], p[i] - q[k]
            t = (a * e).sum() / ((e * e).sum() + 1e-15)
            t = 0. if t < 0 else 1. if t > 1 else t
            r = ((a - t * e) ** 2).sum()
            if r < best:
                best, at = r, way[k] + t * (way[k + 1] - way[k])
        d[i], s[i] = best ** .5, at
    return d, s


def along(p, q, way=None):
    """How far points lie from a line, and how far down its length the nearest spot is."""
    q = np.asarray(q, float)
    way = np.append(0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))) if way is None else way
    d, s = _along(np.asarray(p, float).reshape(-1, q.shape[1]), q, way)
    return d.reshape(p.shape[:-1]), s.reshape(p.shape[:-1])


blend = lambda k, *d: -k * np.log(sum(np.exp(-x / k) for x in d))            # the nearest of several, run together over about k


@functools.cache
def root(who):
    """The middle line of a hair from the exit down to the bulb, and how far down its length each point lies."""
    from mesh import smooth_path
    q = smooth_path(ROOT, n=70)
    way = np.append(0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1)))
    y = 0 * way if who == 'front' else .022 * np.sin(way * 2.1 + {'whole': .4, 'left': 2., 'right': 4.}[who]) * ease(way, 0, .5)
    ex, ey = HAIRS[who]
    return np.stack([ex + q[:, 0], ey + y, q[:, 1]], 1), way


WIDE = np.array([(0, .054), (.15, .050), (.44, .060), (.9, .072), (1.30, .086), (1.48, .080), (1.68, .070), (1.95, .068), (2.13, .086), (2.33, .107)])       # half the width of the follicle down its length
SACS = [[(-.40, -.35, 0, .024), (-.47, -.50, .0, .040), (-.530, -.640, .006, .068)], [(-.40, -.35, 0, .024), (-.375, -.47, .012, .036), (-.375, -.585, .018, .062)],
        [(-.40, -.35, 0, .024), (-.425, -.50, .065, .034), (-.430, -.615, .110, .054)], [(-.40, -.35, 0, .024), (-.42, -.50, -.055, .034), (-.445, -.630, -.100, .057)]]        # the oil gland under the slanting root: from its mouth, x, z, y, half its width
FAR_SAC = [(-.47, -.42, 0, .022), (-.525, -.372, .006, .032), (-.575, -.328, .01, .045)]        # and the small one on the far side


def lumps(p, over, seed):
    """Smooth lumps in space, about -1 to 1."""
    rng = np.random.default_rng(seed)
    out = 0
    for _ in range(9):
        d = unit(rng.normal(size=3)) * rng.uniform(.7, 1.3) * 2 * np.pi / over / 1.5
        out = out + np.sin(p @ d + rng.uniform(0, 6.28))
    return out / 2.2


def follicle(p, who):
    q, way = root(who)
    return chain(p, q, np.interp(way, *WIDE.T)) + .0022 * lumps(p, .09, 5)


def pocket(who, less=0.):
    """The hollow at the bottom of the bulb that the papilla fills: a pear on a stalk."""
    q, _ = root(who)
    d = unit(q[-1] - q[-4])
    return np.array([q[-1] + d * t for t in (-.050, -.012, .035, .080, .135)]), np.array([.016, .034, .029, .020, .024]) - less


def canal(p, who):
    """The free space round the hair, from the skin down to the mouth of the gland."""
    q, way = root(who)
    up = q[0] + (q[0] - q[3]) / np.linalg.norm(q[0] - q[3]) * .12
    keep = way < .43
    return chain(p, np.concatenate([[up], q[keep]]), np.concatenate([[.052], np.interp(way[keep], [0, .1, .43], [.043, .033, .0225])]))


def gland(p, who):
    ex, ey = HAIRS[who]
    sacs = [chain(p, [(ex + x, ey + y, z) for x, z, y, _ in s], [r for *_, r in s]) for s in [*SACS, FAR_SAC]]
    return blend(.007, *sacs) + .0045 * lumps(p, .062, 6)


def hollow(p, which=('whole', 'front', 'left', 'right'), glands=True):
    """How far points of block A lie from the nearest hair unit."""
    d = np.full(p.shape[:-1], 9.)
    for who in which:
        ex, ey = HAIRS[who]
        near = (abs(p[..., 1] - ey) < .32) & (p[..., 0] > ex - 1.8) & (p[..., 0] < ex + .3)
        if near.any():
            q = p[near]
            d[near] = np.minimum(d[near], np.minimum(follicle(q, who), gland(q, who)) if glands else follicle(q, who))
    return d


# ------------------------------------------------------------------ where the cut faces lie in the pictures (paint.py draws them, shape.py points into them)
SIDES = {'front': (0, -1), 'right': (1, 1), 'back': (0, 1), 'left': (1, -1)}        # the coordinate that runs along each cut face, and which face it is
RIM = .008                                                                   # the pictures reach this far beyond the edges


def spread(block, z1, z0, per, x, y, wide=2 * (HALF + RIM)):
    return {'block': block, 'x': x, 'y': y, 'per': per, 's0': -wide / 2, 's1': wide / 2, 'z1': z1, 'z0': z0}


ATLAS, SIZE_OF = {}, {'cuts-top': (1932, 1328), 'cuts-deep': (1812, 1884), 'unit': (1088, 976)}      # name of a cut face: picture, place (pixels from the upper left), pixels to the mm, and the millimetres it shows
for _side, _per, _xa, _ya, _xb, _yb in (('front', 640, 0, 0, 0, 236), ('right', 320, 0, 724, 0, 846), ('back', 320, 966, 724, 966, 846), ('left', 320, 966, 1088, 0, 1088)):
    ATLAS['cuts-top', 'A', _side] = spread('A', .045, -.315, _per, _xa, _ya)
    ATLAS['cuts-top', 'B', _side] = spread('B', .035, -.715, _per, _xb, _yb)
for _side, _per, _xa, _ya, _xb, _yb in (('front', 300, 0, 0, 906, 0), ('right', 150, 0, 1030, 453, 1030), ('back', 110, 906, 1030, 906, 1408), ('left', 110, 1240, 1030, 1240, 1408)):
    ATLAS['cuts-deep', 'A', _side] = spread('A', -.200, -3.610, _per, _xa, _ya)
    ATLAS['cuts-deep', 'B', _side] = spread('B', -.615, -3.910, _per, _xb, _yb)
ATLAS['unit', 'A', 'front'] = {'block': 'A', 'x': 0, 'y': 0, 'per': 512, 's0': -1.30, 's1': .82, 'z1': .03, 'z0': -1.87}
ATLAS['cuts-deep', 'B', 'onion'] = {'block': 'B', 'x': 0, 'y': 1546, 'per': 560, 's0': -.70, 's1': .70, 'z1': -2.6 + .30, 'z0': -2.6 - .30}


def in_picture(key, s, z):
    """Where a spot of a cut face lies in its picture: 0 to 1 from the lower left."""
    a, (w, h) = ATLAS[key], SIZE_OF[key[0]]
    return np.stack([(a['x'] + (np.asarray(s) - a['s0']) * a['per']) / w, 1 - (a['y'] + (a['z1'] - np.asarray(z)) * a['per']) / h], -1)


# ------------------------------------------------------------------ fat: lobules between sheets
SHEET_A = -2.55                                                              # the middle of the flat sheet in the fat of the arm, 0.4 thick
ONION = np.array([1.5, 0., -2.6]), np.array([.25, .65, .25])                 # the pressure corpuscle: its middle on the right cut face of B, and half its size


@functools.cache
def lobules():
    rng = np.random.default_rng(12)
    a = np.concatenate([np.column_stack([q, z + rng.normal(0, .10, len(q))]) for z, seed, per in ((-1.99, 47, 1.0), (-3.24, 48, .78)) for q in [scatter(per, 2.6, seed, jitter=.10)]])
    b, wide = [], []                                                         # small ones right under the dermis of the finger, large ones below
    for x, y, z in rng.uniform((-2.4, -2.4, -4.6), (2.4, 2.4, -1.30), (60000, 3)):
        r = np.interp(-z, (1.3, 1.75, 2.5, 4), (.36, .42, .92, 1.15))
        if all((x - q[0]) ** 2 + (y - q[1]) ** 2 + 1.1 * (z - q[2]) ** 2 > (.5 * (r + w)) ** 2 for q, w in zip(b, wide)):
            b.append((x, y, z)); wide.append(r)
    return {'A': a, 'B': np.array(b)}


TINTS = 4                                                                    # lobules differ a little in color: the same one on its cut face and round it
tint_of = lambda i: (np.asarray(i) * 7919 + 3) % 1009 % TINTS


@functools.cache
def cords():
    """The cords of the finger pad: from the skin down to the bone, spreading as they go."""
    rng = np.random.default_rng(17)
    out = []
    for x, y in [(-1.15, -1.5), (-.42, -1.46), (.52, -1.5), (1.22, -1.38), (-.85, -.62), (.12, -.55), (.86, -.60), (-1.28, .30), (-.25, .42), (.62, .34), (1.2, .75), (-.72, 1.22), (.25, 1.3), (1.0, 1.42)]:
        z = np.linspace(-1.12, -4.05, 14)
        s = (z[0] - z) / 2.9
        q = np.stack([x * (1 + .30 * s ** 1.3) + .05 * np.sin(4 * s + rng.uniform(0, 6)), np.where(abs(y + 1.5) < .01, -1.5, y * (1 + .22 * s) + .05 * np.sin(4 * s + rng.uniform(0, 6))), z], 1)
        out.append((q, rng.uniform(.026, .048) * (1 + .7 * abs(1 - 2 * s) ** 2)))
    return out


def beds(p, g, coils):
    """The sweat glands of the finger lie in loose pale fiber, not among the fat cells: so much is added to the sheets there."""
    for c in coils:
        g = np.maximum(g, (1 - np.linalg.norm((p - c) / [.235, .235, .165], axis=-1)) * .19)
    return g


def lobule(p, block):
    """How far points lie outside the lobules (below 0: in the fat), and which lobule is the nearest."""
    seeds = lobules()[block]
    q = p + .055 * np.stack([lumps(p, .55, 61 + k) for k in range(3)], -1) + (.06 if block == 'A' else .10) * np.stack([lumps(p, 1.5, 64 + k) for k in range(3)], -1)
    d, i = cKDTree(seeds).query(q, k=9)
    other, mine = seeds[i[..., 1:]], seeds[i[..., :1]]
    wall = (d[..., 1:] ** 2 - d[..., :1] ** 2) / (2 * np.linalg.norm(other - mine, axis=-1))
    lo, hi = np.minimum(i[..., :1], i[..., 1:]), np.maximum(i[..., :1], i[..., 1:])
    chance = ((lo * 7919 + hi * 104729) % 1009) / 1009                       # each wall has a thickness of its own
    thick = .044 + .120 * chance ** 5 if block == 'A' else (.044 + .120 * chance ** 5) * np.interp(-p[..., 2], (1.3, 2.3), (.75, 1))[..., None]      # most are thin, a few broad; where several meet they run together
    walls = [wall - thick / 2]
    if block == 'A':
        walls.append((abs(p[..., 2] - SHEET_A - .035 * lumps(p * [1, 1, 0], 1.6, 71)) - .20)[..., None])
    else:
        walls += [chain(p, *c)[..., None] for c in cords()]
        walls.append(((np.linalg.norm((p - ONION[0]) / (ONION[1] + .03), axis=-1) - 1) * .27)[..., None])
    w = np.concatenate(walls, -1)
    k = .024
    return k * np.log(np.exp(-w.clip(-1, 3) / k).sum(-1)), i[..., 0]


def floor_of_dermis(block):
    """Where the dermis meets the fat: the lobules bulge up into it."""
    z = {'A': -1.86, 'B': -1.36}[block]
    out = -lobule(np.stack([X[::6, ::6], Y[::6, ::6], np.full(X[::6, ::6].shape, z)], -1), block)[0]
    e = nd.zoom(out, np.array(X.shape) / out.shape, order=1)
    e = nd.gaussian_filter(e, 5)
    return {'A': -1.655 + .105 * ease(e, -.03, .34), 'B': -1.245 + .085 * ease(e, -.05, .17)}[block] + .016 * wander(.45, {'A': 81, 'B': 82}[block])


@functools.cache
def fields():
    """The surfaces, made once and kept."""
    path = f'{TMP}/fields.npz'
    if not os.path.exists(path) or os.path.getmtime(path) < os.path.getmtime(__file__):
        s, ducts = surfaces()
        s |= {'ducts_a': ducts, **{f'{b}/fat': floor_of_dermis(b).astype(np.float32) for b in 'AB'}}
        np.savez(path, **s)
    return dict(np.load(path))


if __name__ == '__main__':
    F, L = fields(), layout()
    m = slice(24, -24)
    for b in 'AB':
        T = {k: F[f'{b}/{k}'][m, m] for k in ('top', 'horn', 'pap', 'mid', 'fat')}
        print('CHECK', b, {k: (round(float(v.min()), 3), round(float(np.median(v)), 3), round(float(v.max()), 3)) for k, v in T.items()})
        print('   thin places: horn', round(float((T['top'] - T['horn']).min()), 4), 'living', round(float((T['horn'] - T['pap']).min()), 4), 'upper', round(float((T['pap'] - T['mid']).min()), 4))
    for b, seeds in (('A', L['pa']), ('B', L['pb'][:, :2])):
        s = seeds[(abs(seeds) <= HALF).all(1)]
        over = at(F[f'{b}/horn'], *s.T) - at(F[f'{b}/pap'], *s.T)
        print('CHECK', b, 'papillae in the block', len(s), 'per mm2', round(len(s) / 9, 1), '; living layer over their tips', over.mean().round(4), 'sd', over.std().round(4), '; horn', (at(F[f'{b}/top'], *s.T) - at(F[f'{b}/horn'], *s.T)).mean().round(4))
    print('CHECK fields between furrows', furrows()[1], '; touch corpuscles', L['touch'].sum(), '; pores', len(PORES_A), len(L['pores_b']))
