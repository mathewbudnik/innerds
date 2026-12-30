"""The pictures of the skin page, drawn by rule: no photograph is used. Measured colors from research/inside/skin/swatches.json, forms from the plates named in look.md.
Every cut face is drawn in its real millimetres over the same surfaces that shape.py builds (plan.py), so that cells, bundles and lobules sit where the bodies have them.
    python3 paint.py [name ...]        writes tmp/cuts-top.png, cuts-deep.png, unit.png, arm.png, pad.png, papillae*.png, pits*.png, beads.png"""
import json, sys
import numpy as np
from numba import njit
from PIL import Image
from scipy import ndimage as nd
from scipy.spatial import cKDTree
import plan
from plan import ATLAS, FAR, FINE, HALF, SIDES, SIZE_OF, at, ease, fields, layout, unit

F, L = fields(), layout()
rgb = lambda h: np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)]) / 255
mix = lambda a, b, t: a + (b - a) * np.asarray(t)[..., None]
raw = np.load(f'{plan.TMP}/lines.npz')
LINES = [(b, kind, of, raw[f'{b}/{i}/path'], raw[f'{b}/{i}/wide']) for b, i, kind, of in json.loads(str(raw['index']))]


def cloud(shape, over, seed, stretch=(1, 1)):
    """Smooth noise over a picture, about -1 to 1; `over` in pixels, rows and columns stretched on their own."""
    a = np.random.default_rng(seed).normal(size=shape).astype(np.float32)
    a = nd.gaussian_filter(a, [max(over * k / 3.6, .3) for k in stretch], mode='wrap', truncate=3)
    return a / a.std() * .5


def relief(h, strong, light=(-.55, .83)):
    """Light and shade on a height map: 1 is flat. `light` points to the lamp: along the picture, and up."""
    gz, gs = np.gradient(h)
    return 1 + strong * (gz * light[1] - gs * light[0])


# ------------------------------------------------------------------ strokes: bundles of fibers as lens-shaped ribbons that lie over one another
@njit(cache=True, fastmath=True)
def _strokes(H, C, K, s0, z1, per, q):
    """q: one row for each stroke: middle s, z, angle, length, width, bow, level, shade, cross-cut (0 or 1), phase, how much it waves (in widths)."""
    rows, cols = H.shape
    for n in range(len(q)):
        s, z, a, l, w, bow, lev, shade, dot, ph, wave = q[n]
        ca, sa = np.cos(a), np.sin(a)
        r = l / 2 + w
        x0, x1 = max(int((s - r - s0) * per), 0), min(int((s + r - s0) * per) + 1, cols)
        y0, y1 = max(int((z1 - z - r) * per), 0), min(int((z1 - z + r) * per) + 1, rows)
        for y in range(y0, y1):
            for x in range(x0, x1):
                ds, dz = s0 + (x + .5) / per - s, z1 - (y + .5) / per - z
                u, v = ds * ca + dz * sa, dz * ca - ds * sa
                t = u / (l / 2)
                if t <= -1 or t >= 1:
                    continue
                v -= bow * (1 - t * t) + wave * w * np.sin(4.6 * t + ph)
                wide = w / 2 * (1 - t * t) ** .38
                c = v / wide
                if c <= -1 or c >= 1:
                    continue
                h = lev + (1 - c * c) ** .5 * w * 4
                if h > H[y, x]:
                    H[y, x] = h
                    if dot > .5:
                        g = .6 * np.sin(u * 420 + ph) * np.sin(v * 420 + 2 * ph)
                    else:
                        fine = w * min(330., per * .95)                  # the fibers in a bundle, about 0.01 mm wide, or as fine as the picture shows them
                        g = np.sin(c * (3 + fine) + 1.5 * np.sin(u * 11 + ph) + ph) * .75 + .55 * np.sin(c * (2 + fine * .43) + ph * 3 + 1.1 * np.sin(u * 6))
                    C[y, x] = shade
                    K[y, x] = g * (1 - .5 * abs(c))


def strokes(shape, s0, z1, per, q):
    H, C, K = np.full(shape, -9., np.float64), np.zeros(shape), np.zeros(shape)
    _strokes(H, C, K, s0, z1, per, np.asarray(q, float))
    return H, C, K


# ------------------------------------------------------------------ fields: cells of many sides, each with its own stretch and turn
def patches(S, Z, seeds, long=1., tilt=0., k=9, block=400000):
    """For each pixel: its cell, how far it is from the cell's wall and from its middle (both in cell sizes)."""
    p = np.stack([S.ravel(), Z.ravel()], 1)
    tree = cKDTree(seeds[:, :2])
    size = seeds[:, 2]
    who, wall, mid = np.empty(len(p), int), np.empty(len(p)), np.empty(len(p))
    long, tilt = np.broadcast_to(long, len(seeds)), np.broadcast_to(tilt, len(seeds))
    for a in range(0, len(p), block):
        q = p[a:a + block]
        d, i = tree.query(q, k=min(k, len(seeds)))
        r = q[:, None] - seeds[i, :2]
        c, s = np.cos(tilt[i]), np.sin(tilt[i])
        u, v = (r[..., 0] * c + r[..., 1] * s) / long[i], (r[..., 1] * c - r[..., 0] * s) * long[i]
        d = np.sqrt(u * u + v * v) / size[i]
        o = np.argpartition(d, 1, axis=1)[:, :2]
        d2 = np.take_along_axis(d, o, 1)
        first = d2.argmin(1)
        n = np.arange(len(q))
        who[a:a + block] = i[n, o[n, first]]
        mid[a:a + block] = d2[n, first]
        wall[a:a + block] = d2[n, 1 - first] - d2[n, first]
    return who.reshape(S.shape), wall.reshape(S.shape), mid.reshape(S.shape)


def throw(rng, n, box, size, keep=None):
    """Points thrown at random that keep their distance; size(s, z) gives it. Returns s, z, size."""
    p = np.stack([rng.uniform(box[0], box[1], n), rng.uniform(box[2], box[3], n)], 1)
    if keep is not None:
        p = p[keep(p[:, 0], p[:, 1])]
    r = np.broadcast_to(size(p[:, 0], p[:, 1]), len(p)).copy()
    grid, cell, out = {}, r.min(), []
    top = int(np.ceil(r.max() / cell))
    for i, (a, b) in enumerate(p):
        u, v = int(a // cell), int(b // cell)
        ok = True
        w = int(np.ceil(r[i] / cell))
        for du in range(-w, w + 1):
            for dv in range(-w, w + 1):
                for j in grid.get((u + du, v + dv), ()):
                    if (p[j, 0] - a) ** 2 + (p[j, 1] - b) ** 2 < (min(r[i], r[j])) ** 2:
                        ok = False
        if ok:
            grid.setdefault((u, v), []).append(i); out.append(i)
    return np.column_stack([p[out], r[out]])


# ------------------------------------------------------------------ what a cut face shows
HORN, LIVING, BASE = {'A': rgb('#c79a74'), 'B': rgb('#e9bfa6')}, {'A': rgb('#e3b27f'), 'B': rgb('#f0c596')}, {'A': rgb('#6f442b'), 'B': rgb('#b27a50')}
CREAM, STONE, GAP = rgb('#f2dfc2'), rgb('#d9c8aa'), rgb('#86593f')


class Face:
    """One cut face in a picture: its pixels in millimetres, and the layers there."""

    def __init__(self, key, more=0):
        self.key, self.a = key, ATLAS[key]
        a, side = self.a, key[2]
        self.block, self.per = a['block'], a['per']
        cols, rows = int(round((a['s1'] - a['s0']) * a['per'])), int(round((a['z1'] - a['z0']) * a['per']))
        self.s, self.z = a['s0'] + (np.arange(cols) + .5) / a['per'], a['z1'] - (np.arange(rows) + .5) / a['per']
        self.S, self.Z = np.meshgrid(self.s, self.z)
        axis, way = SIDES['right' if side == 'onion' else side]
        t = self.s * (1 if side in ('front', 'right', 'onion') else -1)
        edge = HALF * way
        self.x, self.y = (t, np.full(cols, edge)) if axis == 0 else (np.full(cols, edge), t)
        self.P = np.stack([np.broadcast_to(self.x, self.S.shape), np.broadcast_to(self.y, self.S.shape), self.Z], -1)
        self.edge = {k: at(F[f'{self.block}/{k}'], self.x, self.y) for k in ('top', 'horn', 'pap', 'mid', 'fat')}
        self.img = np.ones((*self.S.shape, 3)) * CREAM
        self.seed = sum(map(ord, ''.join(key)))
        self.shape = self.S.shape

    def between(self, up, low):
        return (self.Z <= self.edge[up]) & (self.Z > self.edge[low])


def dermis(f):
    """Felt on top, crossing white bundles below: the strokes grow with depth, so that there is no border to be seen. The bundles wave, run side by side in patches
    that cross at about 60 degrees, and in some patches they are cut across."""
    seed = sum(map(ord, ''.join(f.key[1:])))                                 # the same strokes on every picture of a face, so that they meet where two layers do
    rng = np.random.default_rng(seed + 1)
    b, per = f.block, f.per
    zone, s0, s1 = {'A': (-1.80, .05), 'B': (-1.40, .02)}[b], -HALF, HALF
    if f.z[-1] > zone[1] or f.z[0] < zone[0]:
        return
    down = {'A': (.06, .20, .42, 1.1, 1.6), 'B': (.34, .56, .72, 1.0, 1.25)}[b]
    wide = lambda z: np.interp(-z, down, (.0085, .012, .050, .110, .135))    # 0.05 mm near the top, 0.14 in the depth
    area = (s1 - s0) * (zone[1] - zone[0])
    z = rng.uniform(*zone, int(area * 26000))
    z = z[rng.random(len(z)) < (.0085 / wide(z)) ** 2 * 1.35]               # as many as cover the face a few times over
    w = wide(z) * rng.uniform(.45, 1.35, len(z))
    s = rng.uniform(s0 - .1, s1 + .1, len(z))
    deep = ease(wide(z), .012, .045)                                         # 0 felt, 1 bundles
    patch = throw(rng, 6000, (s0 - .3, s1 + .3, 2 * zone[0] - .3, 2 * zone[1] + .3), lambda s, z: np.interp(-z / 2, down, (.10, .13, .20, .36, .46)))      # flat patches: depth counts double
    mine = cKDTree(patch[:, :2]).query(np.stack([s, 2 * z], 1))[1]
    kind = rng.random(len(patch))
    lie = np.where(kind < .40, rng.normal(.05, .10, len(patch)), np.where(kind < .62, rng.normal(.62, .10, len(patch)), np.where(kind < .82, rng.normal(-.55, .10, len(patch)), rng.normal(0, .3, len(patch)))))
    dot = (kind[mine] > .82) & (deep > .5) & (rng.random(len(z)) < .85)      # cut across
    steep = lie[mine] + rng.normal(0, .13, len(z))
    pap = np.interp(s, f.s, f.edge['pap'])
    up = ease(z - (pap - .16), 0, .12) if b == 'B' else ease(z - (pap - .06), 0, .05)
    felt = rng.normal(0, .9, len(z)) + np.where(rng.random(len(z)) < .55 * up, np.pi / 2, 0)
    a = felt * (1 - deep) + steep * deep
    l = w * np.where(dot, rng.uniform(1.0, 1.7, len(z)), rng.uniform(8, 17, len(z)))
    shade = rng.normal(0, .8, len(z)) + rng.normal(0, .8, len(patch))[mine]
    shade[dot] = shade[dot].clip(-1, .1)
    lev = rng.uniform(0, .55, len(z)) + .35 * dot
    q = np.stack([s, z, a, l, w * np.where(dot, .8, 1), rng.normal(0, .10, len(z)) * w * 2.2 * (1 - dot), lev, shade, dot * 1., rng.uniform(0, 6.28, len(z)), np.where(dot, 0, .10 + .55 * deep)], 1)
    q = q[(s > f.s[0] - l) & (s < f.s[-1] + l) & (z > f.z[-1] - l) & (z < f.z[0] + l)]
    H, C, K = strokes(f.shape, f.s[0], f.z[0], per, q)
    bare = H < -5
    H[bare] = -.25
    here = (f.Z <= f.edge['pap'] + .01) & (f.Z > f.edge['fat'] - .012)
    d = f.edge['pap'] - f.Z
    blood = np.exp(-(d.clip(0) / (.16 if b == 'A' else .22)))                # pinker where the vessels are thickest
    far = ease(-f.Z, down[1], down[3])
    col = mix(np.broadcast_to(CREAM, f.img.shape), STONE, (.40 + .30 * C).clip(0, 1) * ease(-f.Z, .1, .5))
    col = col * (1 + (.045 + .030 * far) * C + (.045 + .035 * far) * K)[..., None]
    col = mix(col, rgb('#e39a86'), .42 * blood)
    low = ease(-(H - nd.gaussian_filter(H, per * .026)), .03, .62)           # shade in the clefts between bundles
    col = mix(col, GAP, (.55 + .10 * far) * low)
    col[bare] = GAP * .88
    col *= relief(nd.gaussian_filter(H, .8), .80 if per >= 300 else .6)[..., None].clip(.66, 1.2)
    col *= (1 + .07 * nd.map_coordinates(cloud((100, 170), 20, seed + 5), [(.1 - f.Z) * 40, (f.S + 2) * 40], order=1, mode='nearest'))[..., None]
    f.img[here] = col[here]


def living(f):
    """The living epidermis: a row of upright cells at its base with the brown of the pigment, many-sided cells, flat ones on top."""
    b, per, rng = f.block, f.per, np.random.default_rng(f.seed + 2)
    here = f.between('horn', 'pap')
    if not here.any():
        return
    up, low = f.Z > f.edge['horn'], f.Z <= f.edge['pap']
    far_low = nd.distance_transform_edt(~low) / per
    far_up = nd.distance_transform_edt(~up) / per
    q = far_low / (far_low + far_up + 1e-9)
    gz, gs = np.gradient(nd.gaussian_filter(q, 2.5))
    lean = np.arctan2(gs, -gz)                                               # which way the layers lie here
    pick = lambda a, s, z: a[np.clip(((f.z[0] - z) * per).astype(int), 0, f.shape[0] - 1), np.clip(((s - f.s[0]) * per).astype(int), 0, f.shape[1] - 1)]
    inside = lambda s, z: pick(here, s, z)
    size = lambda s, z: np.where(pick(far_low, s, z) < .011, .0068, np.interp(pick(q, s, z), [0, .55, .8, 1], [.0098, .0118, .0108, .0085]))
    box = (f.s[0], f.s[-1], f.z[np.flatnonzero(here.any(1)).max()], f.z[np.flatnonzero(here.any(1)).min()])
    area = (box[1] - box[0]) * (box[3] - box[2])
    seeds = throw(rng, int(area * 60000), box, size, inside)
    fl, qq = pick(far_low, *seeds[:, :2].T), pick(q, *seeds[:, :2].T)
    base = fl < .0115
    long = np.where(base, .72, np.interp(qq, [0, .6, .82, 1], [1, 1.05, 1.6, 2.1]))
    who, wall, mid = patches(f.S, f.Z, seeds, long, pick(lean, *seeds[:, :2].T))
    tone = rng.normal(0, 1, len(seeds))[who]
    col = mix(np.broadcast_to(LIVING[b], f.img.shape), rgb('#f7dcb4') if b == 'A' else rgb('#fbe0c0'), ease(q, .1, .7) * .55)
    col = col * (1 + .045 * tone)[..., None]
    col = mix(col, rgb('#a8653f') if b == 'A' else rgb('#c98a5c'), .50 * (1 - ease(mid, .22, .40)) * (1 - ease(q, .82, .95)))        # nuclei
    col = mix(col, rgb('#fbe9cf'), .42 * (1 - ease(wall, .02, .16)))          # walls
    col = mix(col, rgb('#b98457') if b == 'A' else rgb('#d9a27c'), .30 * ease(q, .80, .93) * (.6 + .4 * np.sin(f.S * 5200) * np.sin(f.Z * 5000)))     # the grainy rows
    dark = np.where(base[who], (.80 if b == 'A' else .34), 0) * (.75 + .25 * tone.clip(-1, 1))
    dark = np.maximum(dark, (.40 if b == 'A' else .10) * np.exp(-far_low / .016))
    col = mix(col, BASE[b], dark.clip(0, 1) * (1 - .35 * (1 - ease(wall, .02, .14))))
    cells = np.flatnonzero(base)                                             # pigment cells: one basal cell in ten on the arm, one in fifty on the finger
    mark = np.zeros(len(seeds), bool); mark[rng.permutation(cells)[:len(cells) // (10 if b == 'A' else 50)]] = True
    col = mix(col, rgb('#3b2114'), np.where(mark[who], .85 * (1 - ease(mid, .30, .55)), 0))
    f.img[here] = col[here]
    rim = (abs(far_low) < 1.6 / per) & here
    f.img[rim] = mix(f.img[rim], BASE[b], np.full(rim.sum(), .55 if b == 'A' else .25))


def horn(f):
    """The horny layer: a few loose wavy sheets on the arm; dense stripes on the finger, with the ducts winding through."""
    b, per = f.block, f.per
    here = f.between('top', 'horn')
    if not here.any():
        return
    hi, lo = f.edge['top'], f.edge['horn']
    t = ((f.Z - lo) / (hi - lo)).clip(0, 1)
    if b == 'A':
        wave = .10 * cloud(f.shape, per * .11, f.seed + 11, (.05, 1)) + .05 * cloud(f.shape, per * .03, f.seed + 12, (.15, 1))
        sheets = (t + wave) * 5.5
        line = abs(sheets - np.round(sheets))
        col = mix(np.broadcast_to(HORN['A'], f.img.shape), rgb('#efd2ae'), (.55 + .5 * cloud(f.shape, per * .08, f.seed + 13, (.1, 1))).clip(0, 1))
        col = mix(col, rgb('#8a5a3c'), .72 * (1 - ease(line, .05, .20)))
        f.img[here] = col[here]
        return
    wave = .016 * cloud(f.shape, per * .55, f.seed + 11, (.25, 1)) + .006 * cloud(f.shape, per * .12, f.seed + 12, (.25, 1)) + .0022 * cloud(f.shape, per * .04, f.seed + 14, (.3, 1))
    d = lo + (f.Z - lo) * (1 - .35 * t * ease(hi - f.Z, 0, .2))
    lay = (f.Z - lo + .20 * (nd.gaussian_filter1d(hi, per * .02) - hi.max()) * t * -1 + wave) / .0085
    n = np.floor(lay).astype(int)
    tone = np.random.default_rng(5).normal(0, 1, 400)[(n + 100).clip(0, 399)]
    line = abs(lay - np.round(lay))
    col = mix(np.broadcast_to(HORN['B'], f.img.shape), rgb('#fae3cd'), (.42 + .20 * tone + .22 * cloud(f.shape, per * .4, f.seed + 15, (.2, 1))).clip(0, 1))
    col = mix(col, rgb('#cd9a7c'), (.62 * (1 - ease(line, .04, .24)) * (.55 + .45 * cloud(f.shape, per * .2, f.seed + 16, (.2, 1)))).clip(0, 1))
    loose = ease(t, .82, 1)                                                  # flakes coming off at the top
    col = mix(col, rgb('#b98468'), loose * .55 * (cloud(f.shape, per * .07, f.seed + 17, (.10, 1)) > .15))
    above = (f.Z - lo)
    col = mix(col, rgb('#fff0d8'), .75 * np.exp(-((above - .016) / .006) ** 2))      # a bright line at its base, a dark one under it
    col = mix(col, rgb('#a4684a'), .62 * np.exp(-((above - .003) / .0042) ** 2))
    f.img[here] = col[here]


def ducts(f):
    """The sweat ducts and fine vessels that this face opens: a groove with a pale lining, where they themselves have been lifted out."""
    axis, way = SIDES[f.key[2]]
    turn = 1 if f.key[2] in ('front', 'right') else -1
    for b, kind, of, p, w in LINES:
        if b != f.block or kind not in ('sweat duct', 'sweat coil', 'artery loop', 'vein loop', 'touch'):
            continue
        off = (p[:, 1 - axis] - HALF * way) * -way                            # how far behind the face
        reach = .040 if kind == 'sweat duct' else .004
        open_ = abs(off) < .75 * w if kind == 'sweat coil' else off < reach
        if not open_.any():
            continue
        s, grow = p[:, axis] * turn, 1.12
        near, r_at = np.full(f.shape, 9.), None
        for i in range(len(p) - 1):
            if not (open_[i] and open_[i + 1]):
                continue
            r = w[i] * grow
            c0, c1 = int((min(s[i], s[i + 1]) - 3 * r - f.a['s0']) * f.per), int((max(s[i], s[i + 1]) + 3 * r - f.a['s0']) * f.per) + 1
            r0, r1 = int((f.a['z1'] - max(p[i, 2], p[i + 1, 2]) - 3 * r) * f.per), int((f.a['z1'] - min(p[i, 2], p[i + 1, 2]) + 3 * r) * f.per) + 1
            c = np.s_[max(r0, 0):max(r1, 0), max(c0, 0):max(c1, 0)]
            if not f.S[c].size:
                continue
            ds, dz = s[i + 1] - s[i], p[i + 1, 2] - p[i, 2]
            t = (((f.S[c] - s[i]) * ds + (f.Z[c] - p[i, 2]) * dz) / (ds * ds + dz * dz + 1e-12)).clip(0, 1)
            near[c] = np.minimum(near[c], np.hypot(f.S[c] - s[i] - t * ds, f.Z[c] - p[i, 2] - t * dz) / r)
        c = near < 2.5
        d = near[c]
        tint = {'sweat duct': rgb('#9c5f40'), 'sweat coil': rgb('#a8694c')}.get(kind, rgb('#9a4b3c'))
        f.img[c] = mix(f.img[c], tint, (1 - ease(d, .55, 1.0)) * {'sweat duct': .66, 'sweat coil': .70}.get(kind, .5))
        f.img[c] = mix(f.img[c], rgb('#fbe6cc'), .6 * np.exp(-((d - 1.10) / .20) ** 2) * (kind == 'sweat duct'))


TINT = [(rgb('#e98540'), rgb('#f7a65c')), (rgb('#f0964a'), rgb('#f9b873')), (rgb('#dd7633'), rgb('#ec9450')), (rgb('#e39355'), rgb('#f2b07a'))]       # within what was measured in a living finger: #d78c61 to #f4904b


def bead(f, seeds, wall, mid, who, S, Z, tint=TINT[0]):
    """Fat cells as clear drops: light gathered at the lower right, a thin pale skin between them. The lamp's own glints come from the viewer."""
    ds, dz = (S - seeds[who, 0]) / seeds[who, 2], (Z - seeds[who, 1]) / seeds[who, 2]
    tone = np.random.default_rng(3).normal(0, 1, len(seeds))[who]
    col = mix(np.broadcast_to(tint[0], (*S.shape, 3)), tint[1], (.5 + .28 * tone).clip(0, 1))
    glow = (ds * .55 - dz * .83)                                             # lower right
    col = mix(col, rgb('#ffc97f'), (.42 * ease(glow, .02, .6)))
    col = mix(col, rgb('#c55f26'), .34 * ease(-glow, .05, .65))
    col = mix(col, rgb('#b8561f'), .42 * (1 - ease(wall, .04, .17)))
    return mix(col, rgb('#ffdcae'), .50 * (1 - ease(wall, .0, .055)))


def fat(f):
    """Rounded lobules of clear orange-yellow cells between pale sheets of fiber."""
    b, per, rng = f.block, f.per, np.random.default_rng(f.seed + 3)
    here = f.Z <= f.edge['fat']
    g, own = plan.lobule(f.P, b)
    if b == 'B':
        g = plan.beds(f.P, g, [p[:-1].mean(0) for k, kind, _, p, _ in LINES if k == 'B' and kind == 'sweat coil'])
    # the sheets: fibers along the walls of the lobules
    gz, gs = np.gradient(nd.gaussian_filter(g, per * .02))
    lie = np.arctan2(gs, gz)
    n = int((f.s[-1] - f.s[0]) * (f.edge['fat'].max() - f.z[-1]) * 5200)
    s, z = rng.uniform(f.s[0], f.s[-1], n), rng.uniform(f.z[-1], f.edge['fat'].max(), n)
    i, j = ((f.z[0] - z) * per).astype(int).clip(0, f.shape[0] - 1), ((s - f.s[0]) * per).astype(int).clip(0, f.shape[1] - 1)
    ok = (g[i, j] > -.02)
    s, z, a = s[ok], z[ok], lie[i, j][ok] + rng.normal(0, .16, ok.sum())
    w = rng.uniform(.010, .030, ok.sum())
    q = np.stack([s, z, a, w * rng.uniform(6, 14, ok.sum()), w, rng.normal(0, .25, ok.sum()) * w, rng.uniform(0, .3, ok.sum()), rng.normal(0, 1, ok.sum()), 0 * w, rng.uniform(0, 6.28, ok.sum()), 0 * w + .22], 1)
    H, C, K = strokes(f.shape, f.s[0], f.z[0], per, q)
    bare = H < -5
    H[bare] = -.15
    col = mix(np.broadcast_to(rgb('#e6d8c0'), f.img.shape), rgb('#c9b79c'), (.40 + .30 * C).clip(0, 1)) * (1 + .06 * K)[..., None]
    low = ease(-(H - nd.gaussian_filter(H, per * .02)), .02, .35)
    col = mix(col, rgb('#9c7a5e'), .55 * low)
    col[bare] = rgb('#a98768')
    col *= relief(nd.gaussian_filter(H, .6), 1.1)[..., None].clip(.65, 1.3)
    f.img[here] = col[here]
    # the cells
    seeds = throw(rng, int((f.s[-1] - f.s[0]) * (f.edge['fat'].max() - f.z[-1]) * 1500), (f.s[0] - .05, f.s[-1] + .05, f.z[-1] - .05, f.edge['fat'].max() + .05), lambda s, z: rng.uniform(.060, .094, len(s)))
    seeds[:, 2] = .078 * (seeds[:, 2] / .078) ** .5
    who, wall, mid = patches(f.S, f.Z, seeds)
    tints = np.array(TINT)[plan.tint_of(own)]
    col = bead(f, seeds, wall, mid, who, f.S, f.Z, (tints[..., 0, :], tints[..., 1, :]))
    rim = ease(-g, 0, .055)                                                  # darker where a lobule turns away under its sheet
    col = mix(rgb('#b4541f') * np.ones_like(col), col, .35 + .65 * rim)
    col *= (1 + .10 * cloud(f.shape, per * .45, f.seed + 7))[..., None]
    inside = here & (g < 0)
    f.img[inside] = col[inside]
    thin = here & (g >= 0) & (g < .012)
    f.img[thin] = mix(f.img[thin], rgb('#c98a5c'), .5 * (1 - g[thin] / .012))


def roots(f):
    """Hair roots this face opens: sleeve within sleeve round the hair, the bulb with its papilla, the oil gland full of pale cells."""
    if f.block != 'A' or f.key[2] not in ('front', 'left', 'right'):
        return
    who = f.key[2]
    per, P = f.per, f.P
    near = (f.S > -1.6)
    q, way = plan.root(who)
    d_out, sacs = plan.follicle(P, who), plan.gland(P, who)
    flat = who == 'front'
    dist, s = plan.along(P, q, way)
    wide = np.interp(s, *plan.WIDE.T)
    rng = np.random.default_rng(9)
    # the oil gland
    m = (sacs < 0) & (d_out > 0)
    if m.any():
        box = (f.S[m].min(), f.S[m].max(), f.Z[m].min(), f.Z[m].max())
        seeds = throw(rng, 9000, box, lambda s, z: np.full(len(s), .0235))
        c, wall, mid = patches(f.S[m], f.Z[m], seeds)
        col = mix(np.broadcast_to(rgb('#f3e8cf'), (m.sum(), 3)), rgb('#e3d2ae'), (.4 + .3 * rng.normal(size=len(seeds))[c]).clip(0, 1))
        col = mix(col, rgb('#fffaf0'), .55 * (.5 + .5 * np.sin(f.S[m] * 2100) * np.sin(f.Z[m] * 2300)) * ease(wall, .1, .3))      # foamy with drops of oil
        col = mix(col, rgb('#b59468'), .75 * (1 - ease(wall, .02, .15)))
        col = mix(col, rgb('#a98556'), .60 * (1 - ease(mid, .10, .22)))
        col = mix(col, rgb('#c08d5b'), .75 * (1 - ease(-sacs[m], .003, .011)))        # small dark cells along its wall
        f.img[m] = col
    # the follicle
    m = d_out < 0
    if not m.any():
        return
    size = .0085
    box = (f.S[m].min(), f.S[m].max(), f.Z[m].min(), f.Z[m].max())
    seeds = throw(rng, 120000 if per > 400 else 40000, box, lambda s, z: np.full(len(s), size if per > 400 else .012))
    c, wall, mid = patches(f.S[m], f.Z[m], seeds)
    r, depth, ss, ww = dist[m], -d_out[m], s[m], wide[m]
    tone = rng.normal(0, 1, len(seeds))[c]
    col = mix(np.broadcast_to(rgb('#e8bd88'), (m.sum(), 3)), rgb('#f6dcb2'), (.5 + .18 * tone).clip(0, 1))      # outer sheath: cells as in the epidermis
    col = mix(col, rgb('#a9693f'), .50 * (1 - ease(mid, .20, .42)))
    col = mix(col, rgb('#fbeacd'), .35 * (1 - ease(wall, .02, .15)))
    col = mix(col, rgb('#9a5f3c'), .50 * np.exp(-(depth / .0065) ** 2))
    col = mix(col, rgb('#fff3dc'), .55 * np.exp(-((depth - .0035) / .0022) ** 2))                               # the glassy skin round it
    below = ease(ss, .46, .60) * (1 - ease(ss, 2.02, 2.16))
    inner = np.exp(-((r - .0285) / .0050) ** 2) * below                                                       # inner sheath: a clear, bright sleeve
    col = mix(col, rgb('#fff1cf'), .85 * inner)
    col = mix(col, rgb('#8f5a3a'), .55 * np.exp(-((r - .0365) / .0022) ** 2) * below)
    col = mix(col, rgb('#2d211b'), (1 - ease(r, .020, .0225)) * (1 - ease(ss, 1.98, 2.16)))                     # the hair
    bulb = ease(ss, 2.02, 2.18)                                                                             # the bulb: small crowded cells, brown over the papilla
    col = mix(col, mix(np.broadcast_to(rgb('#d99f78'), col.shape), rgb('#8d5134'), (.45 + .25 * tone).clip(0, 1) * (.4 + .6 * (1 - ease(mid, .2, .5)))), bulb * (1 - ease(r, .070, .088)))
    pap = plan.chain(P[m], *plan.pocket(who))
    col = mix(col, rgb('#4a2b1d'), .75 * np.exp(-(pap / .016) ** 2) * (pap > 0) * ease(q[-1, 2] + .16 - f.Z[m], 0, .16) * bulb)
    inside = 1 - ease(pap, -.002, .001)
    col = mix(col, rgb('#e58d78') * (1 + .05 * tone[:, None]), inside)
    col = mix(col, rgb('#a83a30'), inside * .7 * np.exp(-(abs(np.sin((f.S[m] + f.Z[m] * .3) * 170)) / .28) ** 2) * (pap < -.006))
    f.img[m] = col


def onion(f):
    """The pressure corpuscle cut lengthwise: thin shells with clear fluid between them, wider apart outside; in the middle the core with the nerve."""
    a, b = f.S / plan.ONION[1][1], (f.Z - plan.ONION[0][2]) / plan.ONION[1][2]
    p = np.stack([0 * f.S, f.S, f.Z - plan.ONION[0][2]], -1)
    t = np.hypot(a, b) / (1 + .012 * plan.lumps(p, .35, 51))
    t = t + .0045 * cloud(f.shape, 60, 3) + .002 * cloud(f.shape, 22, 4)
    n = 30
    lay = n * (t.clip(.12, 1.2) - .12) / .88
    lay = n * ((lay / n) ** .80)                                             # closer together inside
    line = abs(lay - np.round(lay))
    k = np.round(lay).astype(int)
    tone = np.random.default_rng(4).normal(0, 1, 60)[k.clip(0, 59)]
    col = mix(np.broadcast_to(rgb('#f3cdbd'), f.img.shape), rgb('#fdeae0'), (.45 + .25 * tone + .2 * cloud(f.shape, 90, 5)).clip(0, 1))
    col = mix(col, rgb('#c77f6e'), .72 * (1 - ease(line, .05, .22)))
    ang = np.arctan2(b, a)
    dots = np.exp(-((np.sin(ang * (11 + k % 7) + k * 2.4) - 1) / .012) ** 2) * (1 - ease(line, .08, .22))
    col = mix(col, rgb('#8c4a44'), .8 * dots)
    col = mix(col, rgb('#fff6ee'), .5 * np.exp(-((lay - np.floor(lay) - .72) / .12) ** 2) * ease(t, .2, .5))
    core = 1 - ease(t, .115, .15)
    col = mix(col, rgb('#e9b58f') * (1 + .08 * np.sin(f.Z * 900 + 2 * cloud(f.shape, 40, 6)))[..., None], core)
    col = mix(col, rgb('#b36a5c'), .75 * ease(t, .955, .985))
    col = mix(col, rgb('#e2c5ae'), ease(t, .998, 1.010))                      # the fiber round it
    f.img[:] = col


def sheet(name, more=None):
    w, h = SIZE_OF[name]
    page = np.ones((h, w, 3)) * CREAM * .9
    for key in [k for k in ATLAS if k[0] == name]:
        f = Face(key)
        if key[2] == 'onion':
            onion(f)
        else:
            dermis(f)
            if name != 'cuts-deep' or f.z[0] > f.edge['pap'].min():
                living(f); horn(f)
            if f.z[-1] < f.edge['fat'].max():
                fat(f)
            ducts(f)
            roots(f)
            if name != 'unit':                                               # carry the colors on past the edges of the layers, so that no rim shows
                top = f.Z > f.edge['top']
                near = nd.distance_transform_edt(top, return_distances=False, return_indices=True)
                f.img[top] = f.img[tuple(near)][top]
                f.img[f.Z > f.edge['top'] + 7 / f.per] = HORN[f.block]
        a = f.a
        r, c = f.shape
        page[a['y']:a['y'] + r, a['x']:a['x'] + c] = f.img[:h - a['y'], :w - a['x']]
    save(name, page)


def save(name, page):
    Image.fromarray((page.clip(0, 1) * 255 + .5).astype(np.uint8)).save(f'{plan.TMP}/{name}.png')
    print('painted', name, page.shape)


# ------------------------------------------------------------------ surfaces seen from above
class Top:
    def __init__(self, n):
        q = (np.arange(n) + .5) / n * 2 * HALF - HALF
        self.X, self.Y = np.meshgrid(q, q[::-1])
        self.n, self.per, self.shape = n, n / 3, (n, n)

    def of(self, key):
        return at(F[key], self.X, self.Y)


def flakes(t, size, seed):
    rng = np.random.default_rng(seed)
    q = plan.scatter(1 / size ** 2 * 1.1, 1.56, seed, jitter=.28, rounds=4)
    who, wall, mid = patches(t.X, t.Y, np.column_stack([q, np.full(len(q), size)]), k=5)
    return rng.normal(0, 1, len(q))[who], wall


def arm():
    t = Top(1024)
    z = t.of('A/top')
    hollow = ease(nd.gaussian_filter(z, t.per * .07) - z, .001, .022)
    rise = ease(z - nd.gaussian_filter(z, t.per * .07), .000, .010)
    tone, wall = flakes(t, .034, 2)
    col = np.broadcast_to(rgb('#a98570'), (*t.shape, 3)).copy()
    col = mix(col, rgb('#8a5c48'), .42 * hollow)
    col = mix(col, rgb('#c7a48c'), .40 * rise)
    col = mix(col, rgb('#b06f5c'), (.20 * cloud(t.shape, t.per * .6, 1)).clip(0, 1))
    col = mix(col, rgb('#7d533d'), (.24 * cloud(t.shape, t.per * .28, 2) + .10 * cloud(t.shape, t.per * .07, 3)).clip(0, 1))
    col *= (1 + .030 * tone + .035 * cloud(t.shape, 5, 4))[..., None]
    col = mix(col, rgb('#dcc0a8'), .30 * (1 - ease(wall, .02, .16)) * (1 - hollow) * (.5 + .5 * cloud(t.shape, t.per * .15, 5)).clip(0, 1))      # the lifted edges of flakes
    save('arm', col)


def pad():
    t = Top(1024)
    z, hump = t.of('B/top'), t.of('B/hump')
    tone, wall = flakes(t, .036, 3)
    col = mix(np.broadcast_to(rgb('#cf8f80'), (*t.shape, 3)), rgb('#e9bfae'), ease(hump, .05, .75))
    col = mix(col, rgb('#d98676'), (.28 * cloud(t.shape, t.per * .7, 6)).clip(0, 1))
    col *= (1 + .022 * tone + .025 * cloud(t.shape, t.per * .05, 7, (.35, 2.4)) + .02 * cloud(t.shape, 4, 8))[..., None]
    col = mix(col, rgb('#f8ded0'), .26 * (1 - ease(wall, .02, .15)) * (.5 + .6 * cloud(t.shape, t.per * .2, 9)).clip(0, 1))
    for x, y in L['pores_b']:
        r = np.hypot(t.X - x, (t.Y - y) * .85)
        col = mix(col, rgb('#f6dccd'), .55 * np.exp(-((r - .062) / .018) ** 2))
        col = mix(col, rgb('#7c3f36'), .90 * np.exp(-(r / .027) ** 2.4))
    save('pad', col)


def papillae(b):
    """The top of the dermis: pink from the blood in it, a red hairpin under the tip of every papilla."""
    t = Top(1024)
    z = t.of(f'{b}/pap')
    seeds = L['pa'] if b == 'A' else L['pb'][:, :2]
    wide = nd.gaussian_filter(z, t.per * .10)
    rise = ease(z - wide, *((-.020, .022) if b == 'A' else (-.06, .07)))
    grain = cloud(t.shape, 6, 21) * .5 + cloud(t.shape, 14, 22, (1.8, .6)) * .5
    col = mix(np.broadcast_to(rgb('#dcae94'), (*t.shape, 3)), rgb('#f0c9b4'), rise)
    col = mix(col, rgb('#f3dcc0'), (.35 * (1 - rise) * (.5 + cloud(t.shape, t.per * .2, 23))).clip(0, 1))
    col *= (1 + .05 * grain)[..., None]
    red = np.zeros(t.shape); glow = np.zeros(t.shape)
    rng = np.random.default_rng(24)
    size = .036 if b == 'A' else .050
    for k, (x, y) in enumerate(seeds):
        c0, c1 = ((np.array([x - .13, x + .13]) + HALF) * t.per).astype(int).clip(0, t.n)
        r0, r1 = ((HALF - np.array([y + .13, y - .13])) * t.per).astype(int).clip(0, t.n)
        if c1 - c0 < 2 or r1 - r0 < 2:
            continue
        w = np.s_[r0:r1, c0:c1]
        a = rng.normal(.5, .5) if b == 'A' else rng.normal(1.57, .35)
        dx, dy = t.X[w] - x, t.Y[w] - y
        u, v = dx * np.cos(a) + dy * np.sin(a), dy * np.cos(a) - dx * np.sin(a)
        u = u + size * .35
        bend = np.where(u < size, abs(abs(v) - .0095), abs(np.hypot(u - size, v) - .0095))                        # two limbs and the turn between them
        line = np.exp(-(bend / .0048) ** 2) * ease(u, -size * 1.0, -size * .1)
        red[w] = np.maximum(red[w], line * rng.uniform(.72, 1))
        glow[w] = np.maximum(glow[w], np.exp(-(dx ** 2 + dy ** 2) / (.040 if b == 'A' else .048) ** 2))
    col = mix(col, rgb('#d9705c'), .42 * glow)
    col = mix(col, rgb('#a8281f'), .82 * nd.gaussian_filter(red, .8))
    if b == 'B':
        for x, y in L['pores_b']:                                            # the mouths where the ducts came up, between the two rows
            r = np.hypot(t.X - x, t.Y - y)
            col = mix(col, rgb('#5b2a20'), .92 * np.exp(-(r / .021) ** 3))
            col = mix(col, rgb('#fbe3c8'), .55 * np.exp(-((r - .032) / .008) ** 2))
    else:
        for x, y in F['ducts_a']:
            col = mix(col, rgb('#5b2a20'), .9 * np.exp(-(np.hypot(t.X - x, t.Y - y) / .016) ** 3))
    save('papillae' if b == 'A' else 'papillae-pad', col)


def pits(b):
    """The underside of the epidermis: crowded lowest cells, brown with pigment on the arm; the pits that held the papillae a little lighter."""
    t = Top(1024 if b == 'A' else 896)
    z = t.of(f'{b}/pap')
    pit = ease(z - nd.gaussian_filter(z, t.per * .10), *((-.020, .022) if b == 'A' else (-.06, .07)))
    tone, wall = flakes(t, .0125, 5)
    lo, hi, dark = (rgb('#8a5636'), rgb('#c08e62'), rgb('#5c3520')) if b == 'A' else (rgb('#d39c72'), rgb('#efc79c'), rgb('#a86c48'))
    col = mix(np.broadcast_to(lo, (*t.shape, 3)), hi, pit)
    col *= (1 + .075 * tone + .05 * cloud(t.shape, t.per * .12, 31))[..., None]
    col = mix(col, dark, .45 * (1 - ease(wall, .02, .22)))
    if b == 'B':
        for x, y in L['pores_b']:
            r = np.hypot(t.X - x, t.Y - y)
            col = mix(col, rgb('#6b3422'), .9 * np.exp(-(r / .018) ** 3))
    save('pits' if b == 'A' else 'pits-pad', col)


def beads():
    """Fat cells side by side, for the rounded faces of the lobules: four squares 1.7 mm across, one for each tint."""
    n, span = 512, 1.7
    q = (np.arange(n) + .5) / n * span
    S, Z = np.meshgrid(q, q[::-1])
    page = np.ones((2 * n, 2 * n, 3))
    for tint in range(plan.TINTS):
        r, c = n * (1 - tint // 2), n * (tint % 2)
        page[r:r + n, c:c + n] = _beads(n, span, S, Z, tint)
    save('beads', page)


def _beads(n, span, S, Z, tint):
    rng = np.random.default_rng(6 + tint)
    seeds = throw(rng, 6000, (-.1, span + .1, -.1, span + .1), lambda s, z: rng.uniform(.062, .098, len(s)))
    seeds[:, 2] = .080 * (seeds[:, 2] / .080) ** .5
    who, wall, mid = patches(S, Z, seeds)
    col = bead(None, seeds, wall, mid, who, S, Z, TINT[tint])
    vein = np.zeros((n, n))                                                  # fine red threads between them
    for k in range(7):
        a, p = rng.uniform(0, 6.28), rng.uniform(.1, span - .1, 2)
        path = [p]
        for _ in range(26):
            a += rng.normal(0, .35); path.append(path[-1] + .06 * np.array([np.cos(a), np.sin(a)]))
        for a0, a1 in zip(path, path[1:]):
            t = ((S - a0[0]) * (a1 - a0)[0] + (Z - a0[1]) * (a1 - a0)[1]) / .0036
            d = np.hypot(S - a0[0] - t.clip(0, 1) * (a1 - a0)[0], Z - a0[1] - t.clip(0, 1) * (a1 - a0)[1])
            vein = np.maximum(vein, np.exp(-(d / .0065) ** 2))
    return mix(col, rgb('#b3291f'), .62 * vein)


ALL = {'cuts-top': lambda: sheet('cuts-top'), 'cuts-deep': lambda: sheet('cuts-deep'), 'unit': lambda: sheet('unit'), 'arm': arm, 'pad': pad, 'papillae': lambda: papillae('A'), 'papillae-pad': lambda: papillae('B'),
       'pits': lambda: pits('A'), 'pits-pad': lambda: pits('B'), 'beads': beads}
if __name__ == '__main__':
    for name in sys.argv[1:] or ALL:
        ALL[name]()
