"""Blocks of numbers for one half of the node: how far each spot lies from every kind of tissue, in real millimeters. Below 0 is inside.
The block runs along x, then away from the cut (depth = |y|), then z."""
import numpy as np
from numba import njit
from scipy import ndimage as nd
from mesh import TMP, ease, noise, unit
from plan import HILUM, S, body, off_hilum

H = .03
LO = np.array([-6.36, 0, -4.5])
N = (425, 109, 301)
P = dict(np.load(f'{TMP}/plan.npz'))
BLOCK = np.arange(N[0]) * H + LO[0], np.arange(N[1]) * H, np.arange(N[2]) * H + LO[2]


def points(i0, i1, side):
    x, y, z = BLOCK
    return np.stack(np.meshgrid(x[i0:i1], side * y, z, indexing='ij'), -1)


def over(fn, side, slab=24):
    """A function of points, slab by slab."""
    return np.concatenate([np.asarray(fn(points(i, min(i + slab, N[0]), side)), np.float32) for i in range(0, N[0], slab)])


def at(a, p, side, order=1):
    """The value of a block at points of the body."""
    p = np.asarray(p, float) * [1, side, 1]
    return nd.map_coordinates(a, ((p - LO) / H).T, order=order, mode='nearest', prefilter=False)


@njit(cache=True)
def _reach(c, r, lo, h, n):
    out = np.empty(6, np.int64)
    for k in range(3):
        out[2 * k] = max(int(np.floor((c[k] - r - lo[k]) / h)), 0)
        out[2 * k + 1] = min(int(np.ceil((c[k] + r - lo[k]) / h)) + 1, n[k])
    return out


@njit(cache=True)
def _eggs(a, lo, h, c, u, wide, long, blend, margin):
    """The nearest of many egg shaped bodies; `blend` lets neighbors flow into one another."""
    for m in range(len(c)):
        b = _reach(c[m], max(wide[m], long[m]) + margin, lo, h, a.shape)
        for i in range(b[0], b[1]):
            for j in range(b[2], b[3]):
                for k in range(b[4], b[5]):
                    p0, p1, p2 = lo[0] + h * i - c[m, 0], h * j - c[m, 1], lo[2] + h * k - c[m, 2]
                    t = p0 * u[m, 0] + p1 * u[m, 1] + p2 * u[m, 2]
                    s = np.sqrt(max(p0 * p0 + p1 * p1 + p2 * p2 - t * t, 0))
                    w = wide[m] * (1 - .16 * min(max(t / long[m], -1), 1))   # a pear: narrower at its deep end
                    q = np.sqrt((s / w) ** 2 + (t / long[m]) ** 2)
                    g = np.sqrt((s / w / w) ** 2 + (t / long[m] ** 2) ** 2) + 1e-9
                    d = q * (q - 1) / g if q > .05 else -min(w, long[m])
                    o = a[i, j, k]
                    if blend > 0:
                        e = min(max(.5 + .5 * (o - d) / blend, 0), 1)
                        a[i, j, k] = o * (1 - e) + d * e - blend * e * (1 - e)
                    elif d < o:
                        a[i, j, k] = d


@njit(cache=True)
def _rods(a, lo, h, p, q, r0, r1, side, flat, margin):
    """The distance to many rods, each from p to q with a radius at either end; `flat` times as wide along `side`."""
    for m in range(len(p)):
        mid, half = (p[m] + q[m]) / 2, np.sqrt(((p[m] - q[m]) ** 2).sum()) / 2
        b = _reach(mid, half + max(r0[m], r1[m]) * flat[m] + margin, lo, h, a.shape)
        w = q[m] - p[m]
        ww = (w * w).sum() + 1e-12
        for i in range(b[0], b[1]):
            for j in range(b[2], b[3]):
                for k in range(b[4], b[5]):
                    x0, x1, x2 = lo[0] + h * i - p[m, 0], h * j - p[m, 1], lo[2] + h * k - p[m, 2]
                    t = min(max((x0 * w[0] + x1 * w[1] + x2 * w[2]) / ww, 0), 1)
                    x0 -= t * w[0]; x1 -= t * w[1]; x2 -= t * w[2]
                    s = x0 * side[m, 0] + x1 * side[m, 1] + x2 * side[m, 2]
                    r = r0[m] + (r1[m] - r0[m]) * t
                    out = max(abs(s) - r * (flat[m] - 1), 0)                 # a rounded blade
                    d = np.sqrt(max(x0 * x0 + x1 * x1 + x2 * x2 - s * s, 0) + out * out) - r
                    if d < a[i, j, k]:
                        a[i, j, k] = d


def rods(a, side, paths, flat=1, margin=.3):
    """The same for paths: (points, radius for each, the wide way or None)."""
    p, q, r0, r1, s, fl = [], [], [], [], [], []
    for path, r, *w in paths:
        path = np.asarray(path, float) * [1, side, 1]
        r = np.broadcast_to(r, len(path)).astype(float)
        way = np.array(w[0], float) * [1, side, 1] if w and w[0] is not None else np.array([0, 0, 1.])
        f = flat if w and w[0] is not None else 1
        p.append(path[:-1]); q.append(path[1:]); r0.append(r[:-1]); r1.append(r[1:]); s.append(np.repeat(way[None], len(path) - 1, 0)); fl.append(np.full(len(path) - 1, float(f)))
    _rods(a, LO, H, *map(np.concatenate, (p, q, r0, r1, s, fl)), margin)
    return a


@njit(cache=True)
def _speckle(total, square, lo, h, c, u, across, along, sign):
    for m in range(len(c)):
        b = _reach(c[m], 2.6 * along[m], lo, h, total.shape)
        for i in range(b[0], b[1]):
            for j in range(b[2], b[3]):
                for k in range(b[4], b[5]):
                    p0, p1, p2 = lo[0] + h * i - c[m, 0], h * j - c[m, 1], lo[2] + h * k - c[m, 2]
                    t = p0 * u[m, 0] + p1 * u[m, 1] + p2 * u[m, 2]
                    e = (p0 * p0 + p1 * p1 + p2 * p2 - t * t) / across[m] ** 2 + (t / along[m]) ** 2
                    if e < 7:
                        w = np.exp(-e / 2)
                        total[i, j, k] += sign[m] * w
                        square[i, j, k] += w * w


LANE = .50                                                                   # half the width of a channel, in the measure of that noise
FINE = .064                                                                  # half the width of a grain of the medulla at the cut; it grows behind it


def crooked(inside):
    """Smooth noise for the medulla: crooked strands that run toward the hilum, fine at the cut and coarser behind it. About -2 to 2.
    The same at the cut for both halves."""
    r = np.random.default_rng(77)
    size = lambda y: FINE * (1 + 2.6 * ease(y, .05, .8))
    many = 1500000
    c = np.stack([r.uniform(-5.8, 5.8, many), r.uniform(-.25, 2.3, many), r.uniform(-3.7, 3.5, many)], 1)
    keep = r.random(many) < (size(0) / size(abs(c[:, 1]))) ** 3
    c = c[keep]
    i = ((c * [1, 1, 1] - LO) / H).round().astype(int).clip(0, np.array(N) - 1)
    c = c[inside[i[:, 0], abs((c[:, 1] / H).round().astype(int)).clip(0, N[1] - 1), i[:, 2]]]
    u = c * [1, .5, 1] - HILUM
    u = u / np.linalg.norm(u, axis=1)[:, None] + r.normal(size=c.shape) * .5
    u /= np.linalg.norm(u, axis=1)[:, None]
    s = size(abs(c[:, 1]))
    t, q = np.zeros(N, np.float32), np.full(N, 1e-6, np.float32)
    _speckle(t, q, LO, H, c, u, s, s * 1.75, r.choice([-1., 1.], len(c)))
    print('grains in the medulla', len(c))
    return np.where(q > .05, t / np.sqrt(q), -1)


def beams(half=0):
    """The trabeculae as paths with radii: a stem that leaves the capsule at right angles, and two fine ends."""
    r = np.random.default_rng(8)
    out = []
    for m in range(len(P['root'])):
        o, d, w, n = P['root'][m], P['down'][m], P['size'][m], P['lean'][m]
        s = np.linspace(-.12, w, 9)
        path = o + d * s[:, None] + n * (s.clip(0) ** 2)[:, None] + np.cross(d, n)[None] * (.35 * np.sin(s * 4))[:, None] * (m >= P['gaps'])
        rad = np.interp(s, [-.12, .10, .22, .42, w], [.27, .15, .085, S['beam'] / 2, .024])       # a broad, three-cornered foot [P 790]
        out.append((path, rad, P['side'][m]))
        for k in r.permutation([-1, 1])[:r.integers(1, 3)]:
            way = np.cross(d, [0, 1, 0]) * k * r.uniform(.25, 1.1) + d + (np.array([0, r.uniform(-.8, .8), 0]) if m >= P['gaps'] else 0)
            t = np.linspace(0, r.uniform(.2, .6), 6)[:, None]
            bow = np.cross(way, [0, 1, 0]) * r.uniform(-.5, .5) * t * t
            foot = path[-1 - r.integers(0, 3)]
            tip = foot + way / np.linalg.norm(way) * t[-1]
            if np.linalg.norm(P['lump'] - tip, axis=1).min() < .48:          # it would run into a lump of paracortex
                continue
            out.append((foot + way / np.linalg.norm(way) * t + bow, np.linspace(.024, .015, 6), None))
    return out


def leads():
    """Where the sinus beside a trabecula runs on: from its tip through the paracortex down to the medullary channels [P 790]."""
    r = np.random.default_rng(15)
    out = []
    for m in range(len(P['root'])):
        o, d, w, n = P['root'][m], P['down'][m], P['size'][m], P['lean'][m]
        tip = o + d * w + n * w ** 2 + np.cross(d, n) * .35 * np.sin(w * 4) * (m >= P['gaps'])
        way = unit(d + .5 * unit(HILUM * [1, 0, 1] + [0, 0, 1.6] - tip))
        long = max(1.95 - w, .5)
        t = np.linspace(-.12, long, 14)
        across = unit(np.cross(way, [0, 1, 0]))
        bow = .10 * np.sin(t * r.uniform(5, 8) + r.uniform(0, 6)) * ease(t, 0, .3)
        q = tip + way * t[:, None] + across * bow[:, None]
        if m < P['gaps']:
            q[:, 1] = 0
        out.append((q, np.interp(t, [-.12, .1, long], [.050, .058, .050])))
    return out


def base(side):
    """What both the ways of the vessels and the tissues need: depth under the surface, follicles, lumps, trabeculae."""
    raw = over(body, side)
    g = np.gradient(raw, H)
    d = -raw / np.sqrt(sum(x * x for x in g)).clip(.35)
    del g, raw
    top = P['at'] * [1, side, 1]
    swell = np.zeros(N, np.float32)
    one = np.ones(len(top))
    _bumps(swell, LO, H, top, P['wide'] * .85, np.where(P['center'], .13, .10))
    d += swell
    del swell
    off = over(off_hilum, side)
    coat = S['capsule'] + (S['capsule at hilum'] - S['capsule']) * (1 - ease(off, .75, 1.5)).astype(np.float32)
    under = coat + S['sinus']
    long = P['long'] / 2
    c = P['at'] + P['inward'] * (S['capsule'] + S['sinus'] - .06 + long)[:, None]
    fol = np.full(N, .5, np.float32)
    _eggs(fol, LO, H, c * [1, side, 1], P['inward'] * [1, side, 1], P['wide'] / 2, long, 0., .3)
    lump = np.full(N, .5, np.float32)
    k = S['lump']
    r = np.random.default_rng(4)
    q = len(P['lump'])
    _eggs(lump, LO, H, P['lump'] * [1, side, 1], P['lump_in'] * [1, side, 1], k[0] * r.uniform(.88, 1.12, q), k[1] * r.uniform(.9, 1.12, q), .26, .4)
    # the lumps hang on a sheet of the same tissue under the cortex, thinner here and thicker there
    ripple = over(lambda p: noise(p, 1.3, 14), side)
    sheet = np.abs(d - 1.0) - .09 * ease(off, 1.6, 2.3).astype(np.float32) - .17 * ripple * ease(off, 1.7, 2.3).astype(np.float32) + .02 * (off < 1.7) + .05 * (1 - ease(off, 1.6, 2.2)).astype(np.float32)
    e = np.clip(.5 + .5 * (lump - sheet) / .22, 0, 1)
    lump = lump * (1 - e) + sheet * e - .22 * e * (1 - e) + .025 * over(lambda p: noise(p, .5, 15), side)
    del sheet, e, ripple
    beam = rods(np.full(N, .5, np.float32), side, beams(), flat=3)
    lead = rods(np.full(N, .5, np.float32), side, leads())
    return dict(d=d, off=off, coat=coat, under=under, fol=fol, lump=lump, beam=beam, lead=lead)


@njit(cache=True)
def _bumps(a, lo, h, c, wide, high):
    for m in range(len(c)):
        b = _reach(c[m], 2.6 * wide[m], lo, h, a.shape)
        for i in range(b[0], b[1]):
            for j in range(b[2], b[3]):
                for k in range(b[4], b[5]):
                    e = ((lo[0] + h * i - c[m, 0]) ** 2 + (h * j - c[m, 1]) ** 2 + (lo[2] + h * k - c[m, 2]) ** 2) / wide[m] ** 2
                    a[i, j, k] += high[m] * np.exp(-e * 1.4)


def tissues(side, b, vessels, sleeves, pipes, wells):
    """All tissues of one half. vessels: paths of the blood vessels, which keep to cords; sleeves: the fibrous tissue round them at the hilum;
    pipes: lymph vessels that go through the capsule; wells: where the medullary sinuses gather at the hilum."""
    d, coat, under, fol, lump, beam, lead = (b[k] for k in ('d', 'coat', 'under', 'fol', 'lump', 'beam', 'lead'))
    if sleeves:
        rods(beam, side, sleeves)
    wander = over(lambda p: .10 * np.sin(p[..., 0] * 3.1 + p[..., 2]) * np.sin(p[..., 2] * 2.7 - p[..., 1] * 2) , side)
    floor = S['capsule'] + S['sinus'] + (S['cortex'] - S['capsule'] - S['sinus']) * ease(b['off'], 1.15, 1.95).astype(np.float32) + wander * ease(b['off'], 1.3, 2)
    del wander
    dip = .09 * np.exp(-(beam.clip(0) / .20) ** 2) + .035 * ease(fol, .06, .30).astype(np.float32)     # where a trabecula goes in, and between the follicles, the tissue draws back
    rim = np.maximum.reduce([under + dip - d, S['beside beam'] - beam, -lead])               # outside the tissue proper: under the capsule, along the trabeculae and where their sinus runs on
    top = S['capsule'] + S['sinus'] + .50
    para = np.maximum.reduce([lump, top - d, rim])
    near = .012                                                              # neighbors reach a little way under each other's edge, so that no seam opens
    core = np.maximum.reduce([rim, floor - d, -fol - near, -para - near])
    n = crooked(core < .25)
    gate = 1 + 1.1 * over(lambda p: noise(p, .30, 16), side)                 # they open and close, so that the cords stay joined to one another
    lanes = (np.abs(n) - LANE * gate) * .055                                        # the channels: long and winding, about two fifths of the medulla [P 789]
    if vessels:
        ves = rods(np.full(N, .5, np.float32), side, vessels)
        lanes = np.maximum(lanes, .045 - ves)                                # a vessel always runs inside a cord
    if wells:
        lanes = np.minimum(lanes, rods(np.full(N, .5, np.float32), side, wells))
    film = np.maximum(rim, d - under - dip - .035)                           # a film of cortex goes over every follicle, so that its shell has no holes but for the trabeculae
    out = {'follicles': np.maximum(fol, rim + .025), 'cortex': np.minimum(np.maximum.reduce([rim, d - floor - near, -fol - near, -para - near]), np.maximum(film, 1.25 - b['off'])), 'paracortex': np.maximum(para, -fol - near),
           'medullary-cords': np.maximum(core, -lanes)}
    room = np.minimum.reduce([d - under - dip, beam - S['beside beam'], lead, np.maximum(core - .02, lanes)])
    room = np.maximum.reduce([room, coat - d, -beam])
    if vessels:
        room = np.maximum(room, .02 - ves)
    shell = np.maximum(-d, d - coat)
    if pipes:
        hole = rods(np.full(N, .5, np.float32), side, pipes)
        shell = np.maximum(shell, -hole)
        room = np.maximum(room, -hole)
    # the sinus is one connected space: what does not hang together with it is no sinus
    lab, many = nd.label(room < 0)
    size = np.bincount(lab.ravel())
    size[0] = 0
    main = size.argmax()
    print(f'  sinus: {size[main] / size.sum():.4f} of it hangs together, {many - 1} closed off bits filled in')
    alone = (lab > 0) & (lab != main)
    grown = nd.binary_dilation(alone, iterations=2) & (lab != main)
    room[grown] = np.maximum(room[grown], .012)
    fill = grown & (core < 0)
    out['medullary-cords'][fill] = np.minimum(out['medullary-cords'][fill], -.012)
    out['sinus'] = room
    if vessels:                                                              # nor does a bit of cord hang loose: it goes to the paracortex beside it
        lab, many = nd.label(out['medullary-cords'] < 0)
        size = np.bincount(lab.ravel())
        size[0] = 0
        grown = nd.binary_dilation((lab > 0) & (lab != size.argmax()), iterations=2) & (room > 0) & (lab != size.argmax())
        print(f'  cords: {many - 1} loose bits, {1 - size.max() / size.sum():.4f} of them')
        grown &= lump < .10
        out['medullary-cords'][grown] = np.maximum(out['medullary-cords'][grown], .012)
        out['paracortex'][grown] = np.minimum(out['paracortex'][grown], -.012)
    out['capsule'] = shell
    out['trabeculae'] = np.maximum(beam, coat - .03 - d)
    if vessels:
        out['trabeculae'] = np.maximum(out['trabeculae'], -ves)
        out['capsule'] = np.maximum(out['capsule'], -ves)
    zone = np.where(d < under + dip + .06, 0, np.where((beam < S['beside beam'] + .03) | ((lead < .03) & (d < 1.45)), 1, 2)).astype(np.uint8)
    return out, zone
