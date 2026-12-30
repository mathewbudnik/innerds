"""The pictures that are laid over the eye. The iris and the middle of the retina are photographs (see CREDIT in parts.py);
the rest is drawn: vessels grow by a rule, so they are nobody's own, but the widths, places and colours follow sources
(see SIZE in parts.py and COLOUR here).

    python3 -I models/inside/eye/paint.py [iris] [choroid] [fundus] [white] [film] [ciliary] [mesh] [nerve] [muscles]        writes models/inside/eye/tmp/*.png
"""
import os, sys
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, gaussian_filter1d, label, map_coordinates
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import parts as E  # noqa: E402
from shapes import unit  # noqa: E402

COLOUR = {  # sRGB, with where it comes from: a patch in research/inside/eye/swatches.json, or by eye
    'far': ('#8f3b29', 'by eye, after fundus-200deg'), 'band': ('#ef6c52', 'fundus-200deg: veins of the choroid seen through the retina'), 'patch': ('#5c2a20', 'by eye, after fundus-200deg'),
    'choroid deep': ('#3a231a', 'by eye: its lining, #2d1912 in fundus-200deg, a little lighter'), 'choroid vessel': ('#4b2c20', 'by eye: Gray 1918, page 1009, has it dark brown or chocolate'),
    'crest': ('#8d6b69', 'the folds in front-half-from-behind, #583f3f to #825d52, lighter'), 'flat': ('#5f4643', 'the same, flat zone, #472a26, lighter'), 'pigment': ('#17110f', 'the same, #0d0c09, a little lighter'), 'plain': ('#2a1b18', 'by eye'),
    'sheath': ('#dccab4', 'by eye'), 'gap': ('#4a3129', 'by eye'), 'bundle': ('#ecdcc2', 'by eye'), 'between bundles': ('#b08f7a', 'by eye'), 'nerve artery': ('#b23a2c', 'by eye'), 'nerve vein': ('#5a2530', 'by eye'),
    'flesh': ('#ab564e', "by eye: on the page it comes out half way from the kit's red to the two patches of muscle-living, #a2625c and #9f5c5b"), 'flesh film': ('#c08d84', 'by eye, after muscle-living'), 'hair vessel': ('#a02a26', 'the same'),
    'tendon': ('#dccfb6', 'the kit: tissue.js'), 'tendon end': ('#e9e5e1', 'by eye: nearly the white'),
    'beam': ('#dcc9ad', 'by eye'), 'pore': ('#4a372b', 'by eye'),
    'white': ('#e3e5e2', 'by eye: the neutral tint of the patches #c8c8c4 to #d6dbd8, lighter'), 'white edge': ('#708087', 'iris-features: half way through the fade in a green eye'), 'white near': ('#9fc2d4', 'iris-blue-and-white'), 'white lids': ('#c6ac9e', 'eye-front'),
    'film vessel': ('#b9574b', 'by eye: the patches, #bc826e and #c18477, are paled by coarse pixels'), 'deep vessel': ('#ab7f92', 'by eye: paler and more violet than those of the film'),
}
rgb = lambda name: np.array([int(COLOUR[name][0][i:i + 2], 16) for i in (1, 3, 5)], float)
os.makedirs(f'{HERE}/tmp', exist_ok=True)
smooth = E.smooth
INNER = E.INNER  # mm on the retina for one radian
REFS = os.path.join(HERE, '../../../research/inside/eye/references')


def load(path, mode='RGB'):
    return np.asarray(Image.open(f'{REFS}/{path}').convert(mode), np.float32)


def look(picture, x, y):
    """The colours of a picture at places given in pixels from its upper left corner."""
    return np.stack([map_coordinates(picture[..., k], [y, x], order=1, mode='nearest') for k in range(picture.shape[-1])], -1)


def save(name, picture):
    Image.fromarray(picture.clip(0, 255).round().astype(np.uint8)).save(f'{HERE}/tmp/{name}.png')
    print('PAINTED', name, picture.shape)


def pixels(n, pole, far):
    """For every pixel of a picture centred on a pole: its angle from the pole and its direction in space."""
    g = (np.arange(n) + .5) / n * 2 - 1
    x, y = np.meshgrid(g, -g)
    c = np.hypot(x, y)
    a = c.clip(0, 1) / (2 - c.clip(0, 1)) * far
    e1, e2 = E.frame(pole)
    way = np.stack([x, y], -1) / c.clip(1e-9)[..., None]
    return a, np.cos(a)[..., None] * pole + np.sin(a)[..., None] * (way[..., :1] * e1 + way[..., 1:] * e2), c


def cloud(n, size, seed):
    """Soft noise with a grain of `size` pixels, from about -1 to 1."""
    g = gaussian_filter(np.random.default_rng(seed).standard_normal((n, n)), size, mode='wrap')
    return g / g.std() / 2


def grow(trunks, targets, step, near, rng, wobble=.25, stages=(1,), keep=.7, rounds=900):
    """A tree of vessels that grows from its trunks until it has come near every target (space colonization, Runions
    and others, 2007). `stages` hands out the targets in shares, a few first, so that long branches form before the
    fine ones that fork from them. Gives back the points and, for each, the point it grew from."""
    points, parent = [], []
    for trunk in trunks:
        for i, p in enumerate(trunk):
            parent.append(len(points) - 1 if i else -1)
            points.append(p)
    points, parent = np.array(points), np.array(parent)
    way = unit(np.where((parent >= 0)[:, None], points - points[parent], 0))
    targets = np.array(targets)
    for stage in np.split(targets, [int(len(targets) * s) for s in stages[:-1]]):
        left = stage
        for _ in range(rounds):
            far, who = cKDTree(points).query(left)
            left, who = left[far > near], who[far > near]
            if not len(left):
                break
            pull = np.zeros_like(points)
            np.add.at(pull, who, unit(left - points[who]))
            grows = np.unique(who)
            new = unit(unit(pull[grows]) + keep * way[grows] + wobble * rng.standard_normal((len(grows), 2)))
            at = points[grows] + step * new
            fresh = cKDTree(points).query(at)[0] > step * .35
            if not fresh.any():
                break
            points, parent, way = np.concatenate([points, at[fresh]]), np.concatenate([parent, grows[fresh]]), np.concatenate([way, new[fresh]])
    return points, parent


def widths(parent, tip, power=2.7):
    """How thick a tree is at each point: at every fork the thick branch carries what its two thinner ones do (Murray)."""
    flow = np.zeros(len(parent))
    for i in range(len(parent) - 1, -1, -1):
        flow[i] = max(flow[i], tip ** power)
        if parent[i] >= 0:
            flow[parent[i]] += flow[i]
    return flow ** (1 / power)


def draw(n, at, parent, thick):
    """A tree as a mask, 0 to 1: `at` in pixels, `thick` the full width in pixels at each point."""
    im = Image.new('L', (n, n), 0)
    pen = ImageDraw.Draw(im)
    order = np.argsort(thick)
    for i in order:
        if parent[i] >= 0:
            w = max(thick[i], 1)
            pen.line([tuple(at[parent[i]]), tuple(at[i])], fill=int(255 * min(1, thick[i])), width=int(round(w)))
            if w > 3:
                pen.ellipse([at[i][0] - w / 2, at[i][1] - w / 2, at[i][0] + w / 2, at[i][1] + w / 2], fill=255)
    return np.asarray(im, float) / 255


def iris():
    """A living iris, photographed from the front. Its strong colours are toned down to what the close-ups in iris-features
    show; what is light in it stands out a little, what is dark lies deep, and its zigzag ridge is the highest."""
    im = load('iris-green/Green_iris.jpg')
    grey = im @ np.float32([.3, .59, .11])
    im = grey[..., None] + (im - grey[..., None]) * .62                      # toned down, then lighter in the shadows
    im = 255 * (im.clip(0, 255) / 255) ** .80 * np.float32([1.06, 1.04, 1.08])
    pupil, root, (ax, ay) = E.S['pupil'] / 2, E.S['iris width'] / 2 - .1, E.S['pupil aside']
    place = lambda k, t: ((2657 - 5 * k) + (528 + 1160 * k) * np.cos(t), (1916 + 2 * k) - (528 + 1160 * k) * np.sin(t))   # in the photograph, a share k of the way out
    n = 2048                                                                # a round picture 12.6 mm wide
    g = ((np.arange(n) + .5) / n * 2 - 1) * 6.3
    x, y = np.meshgrid(g, -g)
    k = 0 * x
    for _ in range(12):                                                     # the pupil sits a little to one side
        k = ((np.hypot(x - ax * (1 - k), y - ay * (1 - k)) - pupil) / (root - pupil)).clip(-.5, 1.08)
    t = np.arctan2(y - ay * (1 - k), x - ax * (1 - k))
    soft = gaussian_filter(im, (.8, .8, 0))
    px, py = place(k.clip(-.02, 1), t)
    save('iris', look(soft, px, py) * ((1 - .55 * smooth(-k, .004, .03)) * (1 - .45 * smooth(k, .84, 1)))[..., None])   # darker toward the edge, where the photographer cut the soft gray rim away
    out, around = 150, 1200                                                 # the relief: rows from the pupil outward, columns round it
    kk, tt = np.linspace(0, 1, out)[:, None], np.arange(around) / around * 2 * np.pi
    strip = look(im, *np.broadcast_arrays(*place(kk, tt)))
    light = strip @ np.float32([.3, .59, .11])
    fine = gaussian_filter(light, (1, 1.5), mode=('nearest', 'wrap')) - gaussian_filter(light, (9, 14), mode=('nearest', 'wrap'))
    orange = gaussian_filter(strip[..., 0] - strip[..., 2], (3, 8), mode=('nearest', 'wrap'))     # the ridge is where the orange is strongest
    ridge = kk[:, 0][np.argmax(orange * np.exp(-((kk - .28) / .13) ** 2), 0)]
    ridge = gaussian_filter1d(ridge, 9, mode='wrap')
    print('  ridge', ridge.min().round(2), 'to', ridge.max().round(2), 'of the way out; middle', (pupil + ridge.mean() * (root - pupil)).round(2), 'mm from the middle (2.85 in Edwards 2016)')
    relief = .085 * np.exp(-((kk - ridge) / .05) ** 2) - .05 * (1 - smooth(kk, ridge - .05, ridge + .02)) + .045 * (fine / fine.std()).clip(-2.2, 1.6)     # mm, by eye
    np.save(f'{HERE}/tmp/iris-relief.npy', relief.astype(np.float32))


def photograph():
    """The retina as photographed: a healthy left eye. Its light is evened out and its colours drawn half way to those of
    an evenly lit one. Gives back the picture, its traced vessels, and the function from mm (from the fovea: temple, up) to its pixels."""
    im, field, lines = load('fundus-left-hrf12/12_h.jpg'), load('fundus-left-hrf12/12_h-field.png', 'L') > 127, load('fundus-left-hrf12/12_h-vessels.png', 'L') / 255
    small = field[::8, ::8].astype(np.float32)
    light = gaussian_filter(im[::8, ::8] * small[..., None], (30, 30, 0)) / gaussian_filter(small, 30)[..., None].clip(1e-3)
    y, x = np.indices(field.shape, np.float32)
    im = im / (look(light, x / 8, y / 8) / light[small > 0].mean(0)) ** .7
    like = load('fundus-left-cc0/Fundus_photograph_of_normal_left_eye.jpg')
    like, steps = like[like.sum(-1) > 90], np.linspace(0, 100, 201)
    im = np.stack([im[..., k] / 2 + np.interp(im[..., k], np.percentile(im[..., k][field], steps), np.percentile(like[:, k], steps)) / 2 for k in range(3)], -1).astype(np.float32)
    ring = np.hypot(x - 1901.5, y - 1157)                                   # a glint of the camera's lamp lies on the fovea: paint it out with what lies round it
    glint = 1 - smooth(ring, 26, 44)
    around = im[(ring > 40) & (ring < 60)].mean(0)
    im = im * (1 - glint[..., None]) + around * .93 * glint[..., None]
    turn = np.radians(3)
    pixel = lambda p: (1901.5 + 193.4 * (np.cos(turn) * p[..., 0] + np.sin(turn) * p[..., 1]), 1157 - 193.4 * (np.cos(turn) * p[..., 1] - np.sin(turn) * p[..., 0]))
    back = lambda u, v: (lambda a, b: np.stack([np.cos(turn) * a - np.sin(turn) * b, np.sin(turn) * a + np.cos(turn) * b], -1))((u - 1901.5) / 193.4, (1157 - v) / 193.4)
    return im.astype(np.float32), lines, pixel, back


INSIDE = lambda u, v: np.minimum(1630.3 - np.hypot(u - 1759.5, v - 1165.6), np.minimum(v, 2335 - v)) / 193.4   # mm from the edge of the photograph


def crossings(im, lines, back):
    """The vessels that leave the photograph, met one millimetre inside its edge: place, way out, width, and vein or artery."""
    t = np.linspace(0, 2 * np.pi, 9000, endpoint=False)
    far = np.minimum(1630.3 - 193.4, np.where(np.sin(t) > 0, 1165.6 - 193.4, 2335 - 193.4 - 1165.6) / abs(np.sin(t)).clip(1e-6))
    u, v = 1759.5 + far * np.cos(t), 1165.6 - far * np.sin(t)
    on = map_coordinates(lines, [v, u], order=1) > .5
    on = np.roll(on, -int(np.argmin(on)))                                   # begin between two vessels
    shift = int(np.argmin(map_coordinates(lines, [v, u], order=1) > .5))
    edges = np.flatnonzero(np.diff(np.concatenate([[0], on.astype(int), [0]])))
    found = []
    for a, b in zip(edges[::2], edges[1::2]):
        i = ((a + b) // 2 + shift) % len(t)
        cu, cv = int(round(u[i])), int(round(v[i]))
        box = (slice(max(cv - 34, 0), cv + 35), slice(max(cu - 34, 0), cu + 35))
        mine, _ = label(lines[box] > .5)
        me = mine[min(cv, 34), min(cu, 34)]
        if not me or (mine == me).sum() < 60:
            continue
        q = np.argwhere(mine == me) - [min(cv, 34), min(cu, 34)]
        size, axes = np.linalg.eigh(np.cov(q.T))
        way = axes[:, 1][::-1]                                              # (across, down) in the picture
        way = way * np.sign(way @ [cu - 1759.5, cv - 1165.6])
        wide = len(q) / max(np.ptp(q @ axes[:, 1]), 1) / 193.4
        inner, outer = im[box][mine == me].mean(0), im[box][mine == 0].mean(0)
        here = back(float(u[i]), float(v[i]))
        found.append((here, unit(back(u[i] + way[0], v[i] + way[1]) - here), wide, inner[0] / outer[0], inner))
    dark = np.array([f[3] for f in found])
    split = (dark[dark < np.median(dark)].mean() + dark[dark >= np.median(dark)].mean()) / 2    # veins are darker
    return [(p, w, wide, 'vein' if d < split else 'artery', c) for p, w, wide, d, c in found]


def carry_on(starts, stop, rng, step=.12):
    """Vessels carried on from where the photograph ends. Each runs outward, wavers and thins, forks at a sharp angle into
    a thicker and a thinner one (what they carry stays the same, Murray), and keeps clear of the others of its kind.
    `starts`: place, way, width. Gives back the points, for each the point it came from, and its width."""
    points, parent, wide = [], [], []
    cells = {}                                                              # which points lie where, half a mm a side
    cell = lambda p: (int(np.floor(p[0] * 2)), int(np.floor(p[1] * 2)))
    turned = lambda way, a: np.array([way[0] * np.cos(a) - way[1] * np.sin(a), way[0] * np.sin(a) + way[1] * np.cos(a)])

    def add(p, before, w, stem):
        points.append(p), parent.append(before), wide.append(w)
        cells.setdefault(cell(p), []).append((p, stem))
        return len(points) - 1
    tips = [[p, w, size, add(p, add(p - .15 * w, -1, size, i), size, i), i, rng.uniform(.4, 2.6), -1, 9.] for i, (p, w, size) in enumerate(starts)]
    stems = len(tips)
    while tips:
        tips = sorted((t for t in tips if t[2]), key=lambda t: -t[2])
        for t in tips[:]:                                                   # all grow together, the thickest first
            p, way, size, last, stem, until, mother, born = t
            born += step
            young = born < .9                                               # it has only just left the one it forked from
            cx, cy = cell(p)
            off, nearest = np.zeros(2), 9.
            for i in (-1, 0, 1):
                for j in (-1, 0, 1):
                    for q, other in cells.get((cx + i, cy + j), ()):
                        d = p - q
                        far = np.hypot(*d)
                        if other != stem and 0 < far < .7 and not (young and other == mother):
                            off += d / far * (.7 - far) ** 2
                            nearest = min(nearest, far)
            out = unit(p - np.array([-1.6, .3]))
            way = unit(way + .035 * out + .22 * off.clip(-1, 1) + rng.normal(0, .085, 2))
            p = p + step * way
            size *= .9965
            if stop(p) or size < .013 or nearest < .10 + 3 * (.035 - size).clip(0, .02):   # vessels of one kind never cross: the thin one gives way
                t[2] = 0                                                    # it ends here
                continue
            last = add(p, last, size, stem)
            until -= step
            if until < 0 and size > .014:
                share = rng.uniform(.12, .5)
                side, sharp = rng.choice((-1, 1)), np.radians(rng.uniform(50, 78))
                tips.append([p, turned(way, side * sharp * (1 - share * .6)), size * share ** (1 / 2.7), last, stems, rng.uniform(.5, 1.6), stem, 0.])
                stems += 1
                way, size, until = turned(way, -side * sharp * share * .6), size * (1 - share) ** (1 / 2.7), rng.uniform(.7, 2.6)
            t[:] = [p, way, size, last, stem, until, mother, born]
    return np.array(points), np.array(parent), np.array(wide)


def fundus():
    """The back of the eye: in the middle the photograph; beyond its edge its vessels are carried on by rule, thinner and
    thinner, over a darker ground through which the veins of the choroid show (needs choroid() to have run)."""
    n = 4096
    rng = np.random.default_rng(5)
    im, lines, pixel, back = photograph()
    for name, u, v in (('between vessels', 2350, 1500), ('fovea', 1901, 1157), ('hollow of the disc', 1030, 1000)):
        print('  photograph,', name, '#%02x%02x%02x' % tuple(int(c) for c in im[v - 12:v + 12, u - 12:u + 12].mean((0, 1)).clip(0, 255)))
    ends = crossings(im, lines, back)
    tone = {kind: np.mean([c for *_, k, c in ends if k == kind], 0) for kind in ('artery', 'vein')}
    print('  vessels leaving the photograph:', {k: sorted(round(float(e[2]), 3) for e in ends if e[3] == k)[::-1] for k in tone}, {k: '#%02x%02x%02x' % tuple(int(x) for x in c) for k, c in tone.items()})
    edge = lambda t: E.until(E.fovea, lambda q: E.ora(q, 0), t) * INNER - .6
    scale = lambda p: n / (1 + np.linalg.norm(p, axis=1) / INNER / E.MAP_BACK) ** 2 / (INNER * E.MAP_BACK)       # pixels for a mm, outward from the fovea

    def spot(p):
        r = np.linalg.norm(p, axis=1).clip(1e-9)
        q = .5 + .5 * E.crowd((r / INNER / E.MAP_BACK).clip(0, 1))[:, None] * p / r[:, None]
        return np.stack([q[:, 0] * n, (1 - q[:, 1]) * n], 1)
    trees = []
    for kind in ('vein', 'artery'):
        points, parent, wide = carry_on([(p, w, size) for p, w, size, k, _ in ends if k == kind], lambda p: np.hypot(*p) > edge(np.arctan2(p[1:], p[:1]))[0], rng)
        trees.append((kind, draw(n, spot(points), parent, wide * scale(points)).astype(np.float32), draw(n, spot(points), parent, wide * scale(points) * .28).astype(np.float32)))
        print(' ', kind, len(points), 'points')
    g = ((np.arange(n) + .5) / n * 2 - 1).astype(np.float32)
    x, y = np.meshgrid(g, -g)
    c = np.hypot(x, y)
    r = c.clip(0, 1) / (2 - c.clip(0, 1)) * E.MAP_BACK * INNER               # mm from the fovea
    p = np.stack([x, y], -1) / c.clip(1e-9)[..., None] * r[..., None]
    del x, y
    u, v = pixel(p)
    keep = smooth(INSIDE(u, v), .25, 1.5).astype(np.float32)[..., None]
    # the ground beyond: the colour the photograph has at its edge, darker outward, with bands of the choroid
    bare = (gaussian_filter(lines, 4) < .08).astype(np.float32)[::8, ::8] * (INSIDE(*np.meshgrid(np.arange(0, 3504, 8.), np.arange(0, 2336, 8.))) > .3)
    ground = gaussian_filter(im[::8, ::8] * bare[..., None], (16, 16, 0)) / gaussian_filter(bare, 16)[..., None].clip(1e-3)
    inside = INSIDE(*np.meshgrid(np.arange(0, 3504, 8.), np.arange(0, 2336, 8.)))
    mean = ground[(inside > .8) & (inside < 2)].mean(0)
    rim = (1 - smooth(inside, 1.2, 3.4)).astype(np.float32)[..., None] * .75
    calm = 1 + (mean / ground.clip(1) - 1) * rim                            # what to multiply the photograph by
    ground = ground * calm
    share = np.minimum(1, (1630.3 - 190) / np.hypot(u - 1759.5, v - 1165.6).clip(1))
    ground = look(ground, (1759.5 + (u - 1759.5) * share) / 8, (1165.6 + (v - 1165.6) * share).clip(190, 2145) / 8)
    bands = np.repeat(np.repeat(np.load(f'{HERE}/tmp/whirls.npy'), 4, 0), 4, 1)[..., None]
    bands = gaussian_filter(bands[..., 0], 14)[..., None]
    outward = smooth(-INSIDE(u, v), -.6, 7)[..., None].astype(np.float32)   # from the edge of the photograph on
    ground = ground * (1 - .62 * outward) + rgb('far').astype(np.float32) * .62 * outward
    ground = ground * (1 - .22 * outward * bands) + rgb('band').astype(np.float32) * .22 * outward * bands
    ground = ground * (1 - .16 * outward * (1 - bands)) + rgb('patch').astype(np.float32) * .16 * outward * (1 - bands)
    ground = ground * (1 + .035 * (cloud(n // 2, 1.6, 1) + .8 * cloud(n // 2, 30, 3)).repeat(2, 0).repeat(2, 1)[..., None])
    for kind, mask, core in trees:
        ground = ground * (1 - .15 * (gaussian_filter(mask, 4) * (1 - mask))[..., None])
        k = (mask * .92)[..., None]
        ground = ground * (1 - k) + tone[kind].astype(np.float32) * k + (core * (20 if kind == 'artery' else 8))[..., None] * np.float32([1, .75, .6])
    whole = look(im, u, v) * look(calm.astype(np.float32), u / 8, v / 8) * keep + ground * (1 - keep)
    save('fundus', whole.reshape(n // 2, 2, n // 2, 2, 3).mean((1, 3)))


def choroid():
    """Large veins that sweep together into four whirls, one in each quarter."""
    n = 1024
    a, d, c = pixels(n, E.fovea, E.MAP_BACK)
    e1, e2 = E.frame(E.fovea)
    whirl = [unit(np.cos(np.radians(t)) * E.fovea + np.sin(np.radians(t)) * (np.cos(np.radians(w)) * e1 + np.sin(np.radians(w)) * e2)) for t, w in ((88, 40), (84, 142), (90, 222), (86, 318))]
    q = np.stack([E.chart(w[None], E.fovea, E.MAP_BACK)[0] for w in whirl]) * [n, -n] + [0, n]
    y, x = np.mgrid[:n, :n].astype(float)
    pull = np.zeros((n, n, 2))
    for cx, cy in q:
        v = np.stack([cx - x, cy - y], -1)
        r = np.linalg.norm(v, axis=-1, keepdims=True).clip(1)
        turn = .25 + 1.0 * np.exp(-r / 70)
        v = v / r
        v = v * np.cos(turn) + np.stack([-v[..., 1], v[..., 0]], -1) * np.sin(turn)
        pull += v * np.exp(-r / 150)
    stray = np.stack([cloud(n, 34, 31), cloud(n, 34, 32)], -1) * .55 + np.stack([cloud(n, 12, 33), cloud(n, 12, 34)], -1) * .22
    pull = unit(unit(pull) * smooth(np.linalg.norm(pull, axis=-1), 0, .25)[..., None] + stray)
    noise = gaussian_filter(np.random.default_rng(8).standard_normal((n, n)), 1.7)
    total = noise.copy()
    for sign in (1, -1):
        px, py = x.copy(), y.copy()
        for _ in range(22):
            vx, vy = (map_coordinates(pull[..., k], [py, px], order=1, mode='nearest') for k in (0, 1))
            px, py = px + sign * 1.6 * vx, py + sign * 1.6 * vy
            total += map_coordinates(noise, [py, px], order=1, mode='wrap')
    total = total / total.std()
    k = smooth(total, -.7, 1.1) * (.7 + .3 * smooth(cloud(n, 40, 4), -1, 1))
    np.save(f'{HERE}/tmp/whirls.npy', k.astype(np.float32))                  # they show through the retina
    save('choroid', rgb('choroid deep') + (rgb('choroid vessel') - rgb('choroid deep')) * k[..., None] * (1 + .08 * cloud(n, 2, 9))[..., None])


def front_net(n, seed, trunk_many, spots_many, tip, near, loops):
    """Vessels that run forward to the edge of the cornea, as a mask n pixels wide; `loops` ties their ends to their neighbours."""
    rng = np.random.default_rng(seed)
    trunks, spots = [], []
    for middle, spread, share in ((0, 42, 1), (180, 42, 1.5), (90, 34, .5), (270, 34, .55)):   # temple, nose (densest), top, bottom
        for t in np.radians(middle + rng.uniform(-spread, spread, int(trunk_many * share))):
            start = rng.uniform(11.0, 13.5)
            trunks.append(np.array([[start * np.cos(t), start * np.sin(t)], [(start - .1) * np.cos(t), (start - .1) * np.sin(t)]]))
        t = np.radians(middle + rng.normal(0, spread * .7, int(spots_many * share)))
        r = E.at_front * E.MM + .12 + 6.2 * rng.random(len(t)) ** 1.5
        spots.extend(np.stack([r * np.cos(t), r * np.sin(t)], 1))
    points, parent = grow(trunks, rng.permutation(spots), .09, near, rng, .55, stages=(.03, .15, .5, 1))
    wide = widths(parent, tip, 2.9)
    if loops:
        root = np.arange(len(points))
        for i in range(len(points)):
            root[i] = root[parent[i]] if parent[i] >= 0 else i
        ends = np.setdiff1d(np.arange(len(points)), parent)
        gap, who = cKDTree(points).query(points[ends], 24, distance_upper_bound=.55)
        for e, gaps, others in zip(ends, gap, who):
            other = next((o for d, o in zip(gaps, others) if d < .55 and o < len(points) and root[o] != root[e]), None)
            if other is not None and rng.random() < loops:                  # a short wavy bridge
                a, b = points[e], points[other]
                mid = (a + b) / 2 + rng.normal(0, .06, 2)
                at = len(points)
                points = np.concatenate([points, [mid, b]])
                parent, wide, root = np.concatenate([parent, [e, at]]), np.concatenate([wide, [tip, tip]]), np.concatenate([root, [root[e]] * 2])
    back = lambda p: (lambda r: np.cos(r / E.MM)[:, None] * E.AHEAD + np.sin(r / E.MM)[:, None] * np.concatenate([p, 0 * p[:, :1]], 1) / r[:, None])(np.linalg.norm(p, axis=1).clip(1e-9))
    q = E.chart(back(points), E.AHEAD, E.MAP_FRONT)
    ang = np.linalg.norm(points, axis=1) / E.MM / E.MAP_FRONT
    m = 2 * n
    mask = draw(m, np.stack([q[:, 0] * m, (1 - q[:, 1]) * m], 1), parent, wide * m / (1 + ang) ** 2 / (E.MM * E.MAP_FRONT))
    print('  vessels', wide.min().round(3), 'to', wide.max().round(3), 'mm wide, half of them under', np.median(wide).round(3), '(0.02 to 0.05 in two photographs)')
    return mask.reshape(n, 2, n, 2).mean((1, 3))


def white():
    """The white itself: neutral, bluish beside the cornea, pinker toward the lids, with a few pale, blurred vessels."""
    n = 1024
    a, d, c = pixels(n, E.AHEAD, E.MAP_FRONT)
    r = a * E.MM - E.at_front * E.MM
    base = np.broadcast_to(rgb('white'), (n, n, 3)) * (1 + .014 * (cloud(n, 15, 6) + .6 * cloud(n, 3, 7))[..., None] * np.array([.7, 1, 1.4]))
    for name, k in (('white near', .22 * np.exp(-(r.clip(0) / 1.1) ** 2)), ('white edge', .66 * np.exp(-(r.clip(0) / .38) ** 2)), ('white lids', .30 * smooth(r, 3, 9)), ('deep vessel', .42 * gaussian_filter(front_net(n, 33, 8, 130, .022, .5, 0), 1.3))):
        base = base * (1 - k[..., None]) + rgb(name) * k[..., None]
    plain = smooth(a, np.radians(95), np.radians(115))[..., None]           # behind, one even colour: the picture cannot close up there
    even = rgb('white') * .70 + rgb('white lids') * .30
    save('white', base * (1 - plain) + even * plain)


def film():
    """The film over the white: clear (white here), with a net of fine vessels, densest toward the nose."""
    n = 2048
    k = gaussian_filter(front_net(n, 21, 13, 560, .014, .19, .85), .55)[..., None] * .55
    save('film', 255 * (1 - k) + rgb('film vessel') * k)


def ciliary():
    """The inner side of the ciliary body: folds with pale crests, dark in between; behind them a lilac brown zone with ragged patches of dark pigment."""
    n = 1024
    a, d, c = pixels(n, E.AHEAD, E.MAP_FOLDS)
    turn, s = np.arctan2(d[..., 1], d[..., 0]), (a - E.CILIARY) * E.MM       # round it, and mm back from its front edge
    rows, cols = np.linspace(-1, 8, 180), 2400
    noise = lambda size, long, seed: (lambda g: g / g.std())(gaussian_filter(np.random.default_rng(seed).standard_normal((len(rows), cols)), (long * 20, size * 45), mode=('nearest', 'wrap')))   # grains of so many mm across and along
    at = lambda g: map_coordinates(g, [(s + 1) * 20, turn / 2 / np.pi % 1 * cols], order=1, mode='grid-wrap')
    blot = at(noise(.7, 1.3, 1) + .5 * noise(.14, .4, 2) + .35 * noise(.05, .15, 3))
    long = E.S['folds long']
    fold = smooth(s, .02, .3) * (1 - smooth(s, long * .8, long * 1.3))
    dark = smooth(blot, np.interp(s, [1.7, 2.6, 5], [-1.3, -.7, .8]), np.interp(s, [1.7, 2.6, 5], [-1, -.4, 1.1])) * smooth(s, long * .85, long * 1.2)
    off = E.off_crest(turn)
    k = lambda x: x[..., None]
    im = rgb('flat') * (1 + .10 * k(at(noise(.05, .5, 4)))) * np.ones(3)
    im = im * (1 - k(fold)) + rgb('crest') * k(fold * (1 + .08 * at(noise(.04, .2, 5))))
    im = im * (1 - k(fold * smooth(off, .55, .95))) + rgb('pigment') * k(fold * smooth(off, .55, .95))
    im = im * (1 - k(.94 * dark)) + rgb('pigment') * k(.94 * dark)
    front = k(1 - smooth(s, 0, .35))
    im = im * (1 - front) + rgb('plain') * front
    save('ciliary', np.where(k(s) > 7.5, rgb('flat'), im))                  # what lies beyond is not used


def muscles():
    """The muscles side by side, each from its end on the eyeball (below) to its start: tendon that whitens over the last 2 mm, red flesh with
    paler streaks along its fibers, and a few hair vessels."""
    E.make(lambda *a, **k: None)
    n, rng, columns, trees = 1024, np.random.default_rng(7), [], []
    for i, (broad, left, pale, ends) in enumerate(E.COURSE.values()):
        cols, long = np.flatnonzero(np.arange(n) * 7 // n == i), left.max()
        here = ((np.arange(n) + .5) / n * long)[::-1, None]                 # mm from that end
        grain = lambda across, along: (lambda g: g / g.std())(gaussian_filter(rng.standard_normal((n, len(cols))), (along * n / long, across * n / 7 / broad)))
        fibres = grain(.2, 3) + .6 * grain(.07, 2)
        film = .7 * smooth(grain(.3, 5) + .6 * grain(.09, 3), .4, 2.4)[..., None]
        tendon = np.interp(here, left, pale)
        tendon = smooth(tendon + (.5 * fibres + .5 * grain(.045, 2.5) + .4 * grain(.5, 2)) * tendon * (1 - tendon), .15, .85)[..., None]
        white = ends * (1 - smooth(here + .3 * grain(.25, 1), .3, 2))[..., None]
        columns.append((rgb('flesh') * (1 + .08 * fibres[..., None]) * (1 - film) + rgb('flesh film') * film, tendon, white))
        red = left[pale < .4]
        spots = np.stack([rng.uniform(-.46, .46, 90) * broad, rng.uniform(red.min(), red.max(), 90) / 4], 1)      # a vessel runs along the fibers: it grows in a space four times as short
        trunks = [np.array([[x, y], [x, y + .05]]) for x, y in spots[rng.integers(90, size=4)]]
        p, parent = grow(trunks, spots, .1, .12, rng, .4)
        trees.append((np.stack([(i + .5 + .94 * p[:, 0] / broad) / 7, 1 - p[:, 1] * 4 / long], 1) * 2 * n, parent, widths(parent, .03) * 2 * n / 7 / broad))
    flesh, tendon, white = (np.concatenate(c, 1) for c in zip(*columns))
    net = .8 * np.max([draw(2 * n, *tree) for tree in trees], 0).reshape(n, 2, n, 2).mean((1, 3))[..., None]
    im = flesh * (1 - net) + rgb('hair vessel') * net
    im = im * (1 - tendon) + rgb('tendon') * tendon
    save('muscles', im * (1 - white) + rgb('tendon end') * white)


def cells(x, y, seeds):
    """How far each pixel is from the wall between the two nearest of some seeds, in the units of x and y."""
    d, _ = cKDTree(seeds).query(np.stack([x, y], -1), 2)
    return (d[..., 1] - d[..., 0]) / 2


def mesh():
    """The sieve of the drainage ring, a piece 2.56 mm long and .64 mm wide that is laid down over and over: nets of beams, one behind the other."""
    long, wide = 512, 128
    x, y = np.meshgrid((np.arange(long) + .5) / 200, (np.arange(wide) + .5) / 200)
    rng, im = np.random.default_rng(6), np.zeros((wide, long, 3)) + rgb('pore')
    for shade, size, beam in ((.45, .055, .007), (.7, .07, .008), (1, .09, .010)):     # from the deepest net to the one on top
        nx, ny = round(2.56 / size / 1.35), round(.8 / size)                # pores longer along the ring than across it
        s = np.stack(np.meshgrid((np.arange(nx) + .5) / nx * 2.56, (np.arange(ny) + .5) / ny * .8 - .08), -1).reshape(-1, 2) + rng.uniform(-.42, .42, (nx * ny, 2)) * [size * 1.35, size]
        s = np.concatenate([s - [2.56, 0], s, s + [2.56, 0]])               # it closes on itself
        k = (1 - smooth(cells(x / 1.35, y, s / [1.35, 1]), beam * .6, beam * 1.4))[..., None]
        im = im * (1 - k) + (rgb('pore') + (rgb('beam') - rgb('pore')) * shade) * k
    save('mesh', im)


def nerve():
    """The two cut ends of the optic nerve, side by side: a sheath, a thin dark gap, and bundles of fibers. At the eye, on the left, the artery and the
    vein of the retina lie in the middle; behind there are none, for they enter the nerve only about 12 mm behind the eye (E11 in research/inside/eye.json)."""
    n = 384
    g = (np.arange(n) + .5) / n * 2 - 1
    x, y = np.meshgrid(g, -g)
    r, ends = np.hypot(x, y), []
    for seed, count, vessels in ((1, 700, True), (2, 700, False)):          # about as many bundles as a real one has, by eye
        rng = np.random.default_rng(seed)
        k = np.arange(count) + .5
        s = np.sqrt(k / count) * .79
        s = np.stack([s * np.cos(k * 2.39996), s * np.sin(k * 2.39996)], 1) + rng.normal(0, .009, (count, 2))
        tone = (1 + .07 * rng.normal(0, 1, count))[cKDTree(s).query(np.stack([x, y], -1))[1]][..., None]
        k = smooth(cells(x, y, s), .001, .007)[..., None]
        im = rgb('between bundles') * (1 - k) + rgb('bundle') * tone * k
        if vessels:
            for name, at, size in (('nerve vein', .055, .060), ('nerve artery', -.055, .045)):
                far = np.hypot(x - at, y - .3 * at)
                for colour, k in ((rgb('sheath'), 1 - smooth(far, size * 1.35, size * 1.6)), (rgb(name), 1 - smooth(far, size * .95, size * 1.1))):
                    im = im * (1 - k[..., None]) + colour * k[..., None]
        k = smooth(r, .79, .81)[..., None]
        im = im * (1 - k) + rgb('gap') * k
        k = smooth(r + .012 * np.sin(5 * np.arctan2(y, x) + seed), .84, .86)[..., None]
        ends.append(im * (1 - k) + rgb('sheath') * (1 + .03 * cloud(n, 3, seed)[..., None]) * k)
    save('nerve', np.concatenate(ends, 1))


for job in sys.argv[1:] or ('iris', 'choroid', 'fundus', 'white', 'film', 'ciliary', 'mesh', 'nerve', 'muscles'):
    globals()[job]()
