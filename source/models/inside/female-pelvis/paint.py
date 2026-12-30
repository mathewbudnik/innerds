"""The pictures of this page: python3 models/inside/female-pelvis/paint.py [names]   writes models/inside/female-pelvis/tmp/*.png

parts.py runs it while it builds: the outlines of the cut in the middle come from there (tmp/middle.npz), so that picture and shape always fit.
Colors, vessels and grain are those of the spread page (models/inside/female/paint.py), whose skin of the ovaries is used as it is.
"By eye" stands beside every color that has no photograph behind it; the patterns are drawn by rule.
"""
import importlib.util, os, sys
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pose  # noqa: E402,F401
import walls  # noqa: E402
from walls import NECK_TOP, OS, curve, noise, smooth, unit  # noqa: E402

spec = importlib.util.spec_from_file_location('spread_paint', f'{pose.FEMALE}/paint.py')
spread = importlib.util.module_from_spec(spec)
spec.loader.exec_module(spread)
spread.HERE = HERE                                                           # its pictures land here
C, blend, save, strokes, threads, grow = spread.C, spread.blend, spread.save, spread.strokes, spread.threads, spread.grow


class Sheet:
    """A picture of the cut: y to the right, z up, `px` pixels to a millimetre, and the fields that parts.py measured there."""
    def __init__(self, first, size, px):
        self.d = np.load(f'{HERE}/tmp/middle.npz')
        self.px, self.size = px, (int(size[0] * px), int(size[1] * px))
        row, col = np.mgrid[0:self.size[1], 0:self.size[0]]
        self.y, self.z = first[0] + (col + .5) / px, first[1] + size[1] - (row + .5) / px
        self.at = [(self.y - first[0]) / .25, (self.z - first[1]) / .25]

    def field(self, name):
        return map_coordinates(self.d[name].astype(np.float32), self.at, order=1, mode='nearest')

    def rough(self, *of):
        return sum(k * noise(0 * self.y, self.y, self.z, size, seed) for k, size, seed in of)

    def edge(self, field, soft=.09):
        """1 inside a field, 0 outside it."""
        return smooth(-field, -soft, soft)


def along(share):
    """The way the layers of a wall run, from how far through it each point lies: radians, rows down."""
    down, across = np.gradient(gaussian_filter(share, 6))
    return np.arctan2(across, -down)


def within(where, make_):
    """A pattern drawn only round where it is needed: make_ gets that window of the picture."""
    rows, cols = (np.flatnonzero(where.any(k)) for k in (1, 0))
    cut = slice(max(0, rows[0] - 24), rows[-1] + 24), slice(max(0, cols[0] - 24), cols[-1] + 24)
    out = np.zeros(where.shape + (3,))
    out[cut] = make_(cut)
    return out


def muscle(way, seed, S, dark, pale, where):
    """Long bundles of muscle that follow a wall and interlace, without outlines."""
    lean, weave = .55 * S.rough((1, 5, seed)), smooth(S.rough((1, 4.0, seed + 3)), -.30, .30)

    def bundles(cut):
        over = threads((way + .30 + lean)[cut], 30, seed + 1, 3.0), threads((way - .34 + lean)[cut], 30, seed + 2, 3.0)
        return blend(dark, pale, np.clip(.5 + .26 * (over[0] * weave[cut] + over[1] * (1 - weave[cut])) + .10 * threads((way + lean)[cut], 12, seed + 4), 0, 1))
    return within(where, bundles)


def sponge(S, seed, mesh, hollow, where):
    """Spongy tissue: many small dark slits, every which way, in a lighter mesh, with soft borders."""
    way = 5 * S.rough((1, 2.6, seed))
    return within(where, lambda cut: blend(mesh, hollow, .75 * smooth(np.maximum(threads(way[cut], 5, seed + 1, .9), threads(way[cut] + 1.3, 4, seed + 2, .9) - .2), .15, 1.9)))


def middle():
    """All soft parts the midline meets, and the disc between the pubic bones."""
    S = Sheet((-4., -42.), (156, 146), 8)
    y, z, px, rough, edge = S.y, S.z, S.px, S.rough, S.edge
    W, H = S.size
    rng = np.random.default_rng(701)
    im = np.ones(y.shape + (3,)) * C('#caa193')
    grain = 1 + rough((.030, .8, 700))
    # ---------------------------------------------------------------- rectum and anal canal, from outside in: thin coat, two layers of muscle, pale soft layer, lining. By eye
    def bowel(im, out, gut, low):
        deep = np.maximum(gut, 0) / (np.maximum(out, 0) + np.maximum(gut, 0) + .1)       # 0 at the lining, 1 at the coat
        way = along(1 - deep)
        fibres = threads(way + .25 * rough((1, 4, 703)), 14, 704)
        wall = blend(C('#c98d80'), C('#b9776b'), smooth(rough((1, 2.4, 705)), -.6, .6)) * (1 + .05 * fibres)[..., None]
        wall = blend(wall, C('#e2c3b4'), .75 * np.exp(-((out - 1.15 + rough((.18, 2, 706))) / .13) ** 2))      # a pale line parts the two layers of muscle
        wall = blend(wall, C('#e6cbbb'), smooth(-gut + rough((.22, 1.5, 707)), -1.55, -1.15))            # soft layer under the lining
        outer = muscle(way, 712, S, C('#8f4c44'), C('#b26d60'), (out > 0) & (low > 0)) if low.max() > 0 else C('#8f4c44')              # low down lie its two ring muscles, the inner one pale, the outer one red
        inner = blend(C('#d9b2a2'), C('#c99a8a'), np.clip(.5 + .25 * fibres, 0, 1))
        parting = deep + rough((.05, 2.2, 708))
        ring = blend(inner, outer, smooth(parting, .54, .62))
        ring = blend(ring, C('#e3cdbd'), .7 * np.exp(-((parting - .56) / .030) ** 2))
        ring = blend(ring, C('#e2c0b0'), smooth(-gut + rough((.3, 1.5, 707)), -2.1, -1.5))
        wall = blend(wall, ring, low)
        wall = blend(wall, blend(C('#c8605a'), C('#a9423f'), np.clip(.45 + rough((.7, .9, 710)), 0, 1)), smooth(-gut + rough((.2, 1.1, 711)), -.85, -.55))
        wall = blend(wall, C('#dcb8a6'), .8 * smooth(-out, -.55, -.15))
        return blend(blend(im, wall * grain[..., None], edge(-out)), C('#7c3230'), edge(gut))
    l = pose.flat(pose.RECTUM, y, z)[1]
    im = bowel(im, -S.field('bowel'), S.field('gut'), 1 - smooth(l + rough((2, 5, 702)), 19, 29))
    for end, (cy, cz), low in (('low', pose.LOW_END, 1.), ('high', pose.HIGH_END, 0.)):       # across, at both ends: seen from the end, front to back lies upright
        at = [(y - cy + 17) / .25, (z - cz + 17) / .25]
        out, gut = (map_coordinates(S.d[f'{end} {k}'].astype(np.float32), at, order=1, mode='nearest') for k in ('bowel', 'gut'))
        im = bowel(im, np.where(np.hypot(y - cy, z - cz) < 16.5, -out, -9), gut, low + 0 * y)
    # ---------------------------------------------------------------- the perineal body: firm crossing fibers with some muscle between them. By eye
    out = -S.field('knot')
    im = blend(im, muscle(np.full(y.shape, -.9) + .8 * rough((1, 6, 780)), 781, S, C('#a96a5e'), C('#dcb9a8'), out > 0) * grain[..., None], edge(-out))
    # ---------------------------------------------------------------- bladder and urethra: coat, a mesh of muscle, soft layer, lining. By eye
    out, bore, foot = -S.field('water'), S.field('bore'), S.field('foot')
    way = along(np.maximum(out, 0) / (np.maximum(out, 0) + np.maximum(bore, 0) + .1))
    fibres = threads(way + .3 * rough((1, 2.6, 720)), 12, 721)
    wall = muscle(way, 722, S, C('#a8675a'), C('#d3a08d'), out > 0)
    wall = blend(wall, C('#e4b5a4'), smooth(-bore + rough((.25, 1.6, 724)), -1.15, -.75))
    tube = sponge(S, 731, C('#c98f88'), C('#7f3a45'), (out > 0) & (foot < 1))                        # round the urethra a bed of small veins
    tube = blend(tube, blend(C('#c98f80'), C('#ab6a5a'), np.clip(.5 + .35 * fibres, 0, 1)), smooth(bore + rough((.3, 1.5, 727)), 1.3, 2.3))
    tube = blend(tube, C('#97503f'), .60 * smooth(-out + rough((.25, 2, 728)), -1.7, -.9) * smooth(z, -22, -17) * smooth(-z, 3, 8))        # the outer ring muscle, round its middle
    wall = blend(wall, tube, smooth(-foot, -.8, .8))
    wall = blend(wall, C('#efc6bb'), smooth(-bore + rough((.10, .8, 729)), -.55, -.30))
    wall = blend(wall, C('#e0b69c'), .8 * smooth(-out, -.45, -.15))
    im = blend(im, wall * grain[..., None], edge(-out))
    im = blend(im, C('#7c4238'), edge(bore))
    # ---------------------------------------------------------------- vagina: thin coat, muscle that runs mostly lengthwise, a bed of small vessels, the pale lining
    out, space = np.minimum(-S.field('vagina'), S.field('water') - .05), S.field('space')       # the urethra lies in its front wall
    womb = S.field('uterus')
    way = along(np.maximum(out, 0) / (np.maximum(out, 0) + np.maximum(space, 0) + .1))
    fibres = threads(way + .3 * rough((1, 3, 740)), 14, 741)
    wall = blend(C('#c57f78'), C('#d99c90'), np.clip(.5 + .22 * fibres + rough((.5, 1.8, 742)), 0, 1))
    wall = blend(wall, C('#c4656a'), .85 * smooth(-space + rough((.2, 1.4, 743)), -1.35, -.9))
    wall = blend(wall, C('#9e3f49'), .6 * smooth(rough((1, .55, 744), (.4, .3, 745)), .30, .55) * smooth(-space, -1.6, -1.2))
    wall = blend(wall, C('#efc3b9'), smooth(-space + rough((.12, .8, 746)), -.55, -.32))
    wall = blend(wall, C('#dfb3a3'), .7 * smooth(-out, -.4, -.1))
    im = blend(im, wall * grain[..., None], edge(-out))
    im = blend(im, C('#5e1f24'), edge(space))
    # ---------------------------------------------------------------- uterus and neck, as on the spread page
    n, s = S.field('n'), S.field('s')
    h, a = s - OS, abs(n)
    skin, canal = -womb, walls.canal(s)
    thick = 5 * np.sqrt(1 - np.clip((h - 57) / 5.5, 0, 1) ** 2) * (.22 + .78 * smooth(s, NECK_TOP, NECK_TOP + 11))             # each layer of the lining, as the shape has it
    lin = np.where(h > 62.5, -np.hypot(a, h - 62.5), np.where(h > 25, thick - a, -9.))
    core = np.maximum(np.maximum(-lin, 0) * (h > 25) + np.maximum(a - canal, 0) * (h <= 25), 0)
    round_ = along(np.maximum(skin, 0) / (np.maximum(skin, 0) + core + .1))
    over = threads(round_ + .42 + .45 * rough((1, 6, 302)), 20, 320), threads(round_ - .50 + .45 * rough((1, 6, 303)), 20, 321)
    weave = smooth(rough((1, 3.4, 304)), -.35, .35)
    bundles = over[0] * weave + over[1] * (1 - weave)
    wall = blend(spread.WALL_OUT, spread.WALL, smooth(skin + rough((2.6, 6, 305), (1.0, 1.9, 306)), .5, 10))
    wall = blend(wall, C('#d9a79f'), np.clip(.9 * rough((1, 8, 316), (.5, 2.4, 317)) - .15, 0, .5))
    wall = blend(wall, spread.NECK, .55 * (1 - smooth(h + rough((3, 6, 318)), 14, 40)))
    wall = wall * (1 + .046 * bundles + .030 * rough((1, .8, 319)))[..., None]
    wall = blend(wall, C('#efddd2'), .30 * np.clip(bundles - .7, 0, 1))
    wall = blend(wall, C('#c98a86'), .6 * (1 - smooth(skin + rough((.5, 1.4, 322)), .2, 1.6)))
    arcs, rims, holes = [], [], []                                           # vessels cut along, aslant and across, most of them in the outer half of the wall
    inside = np.argwhere((skin > 1.2) & (skin < 11.5) & (h > 16) & (core > 1.6))
    for i, j in inside[rng.permutation(len(inside))[:26000]]:
        if rng.random() > np.exp(-((skin[i, j] - 5.2) / 2.8) ** 2) or rng.random() < .55 - .9 * noise(y[i, j], 0, z[i, j], 5, 323):
            continue
        if len(arcs) > 190:
            break
        across = rng.random() < .46
        long, wide = (rng.uniform(.25, .8) if across else rng.gamma(2, 1.1) + .5) * px, rng.uniform(.10, .36) * px * (1.4 if across else 1)
        p, line, turn, sense = np.array([j, i], float), [], rng.normal(0, .35), rng.uniform(-.09, .09)
        for m in range(max(2, int(long))):
            t = round_[int(np.clip(p[1], 0, H - 1)), int(np.clip(p[0], 0, W - 1))] + turn + sense * m + .5 * noise(*p, 0, 14, 324)
            p = p + [np.cos(t), np.sin(t)]
            line.append((*p, wide * np.sin(np.pi * (m + .5) / max(2, int(long))) ** .4))
        arcs.append((line, rng.uniform(.25, 1) ** 1.3))
        if across and wide > .22 * px:
            rims.append(([(p, q, w * 1.9) for p, q, w in line], 1))
            holes.append(([(p, q, w * .9) for p, q, w in line], 1))
    wall = blend(wall, C('#c9827c'), .55 * strokes((W, H), arcs, 2.0))
    wall = blend(wall, C('#ae403c'), .85 * strokes((W, H), arcs, .5))
    wall = blend(wall, C('#e6c3b6'), .85 * strokes((W, H), rims, .5))
    wall = blend(wall, C('#6e1f24'), .90 * strokes((W, H), holes, .4))
    # the lining, cut from front to back: two layers whose free surfaces touch in a slit; glands and small vessels run from the wall toward it
    glands = threads(round_ + np.pi / 2 + .55 * rough((1, 1.6, 350)), 11, 351, .8)
    free = 1 - smooth(a, .2, 2.4)
    soft = blend(blend(spread.LINING_CUT, spread.LINING, np.clip(.62 + .35 * free + .30 * rough((1, 2.6, 352)), 0, 1)), spread.LIT, np.clip(.16 * glands + .22 * free, 0, .6))
    soft = blend(soft, C('#7a2b38'), np.clip(-.20 * glands - .06, 0, .45))
    soft = blend(soft, spread.DOT, .8 * smooth(rough((1, .62, 353), (.45, .34, 354)), .50, .72) * smooth(a, .8, 2.2))
    soft = soft * (1 + rough((.05, .4, 355)))[..., None]
    slit = np.exp(-((n + .30 * noise(0 * s, 0 * s, s, 4.2, 356) + .10 * noise(0 * s, 0 * s, s, 1.1, 357)) / .20) ** 2) * (1 - smooth(h, 58, 60.5))
    ragged = lin + rough((.7, 3.4, 328), (.40, 1.2, 329), (.16, .5, 330))
    wall = blend(wall, C('#c68b86'), .55 * np.exp(-np.maximum(-ragged, 0) / 1.1) * smooth(h, 22, 30))         # the wall beside it is stained by it
    # the canal of the neck: pale folds like a palm leaf, slimy, redder in the furrows
    leaf = walls.palm(n, s)
    inner = blend(C('#d3a294'), C('#ded7be') * 1.06, np.clip(.25 + 1.0 * leaf + .2 * rough((1, 1.2, 334)), 0, 1))       # on a fresh cut they are pale, #ded7be
    inner = blend(inner, C('#c98480'), smooth(h, 20, 27) * .6)
    wall = blend(wall, C('#c07a70'), .8 * np.exp(-((a - canal - .25) / .32) ** 2) * smooth(h, 1, 4) * (1 - smooth(h, 24, 27)))
    wall = blend(wall, inner, (1 - smooth(a + rough((.12, .6, 335)), canal - .1, canal + .25)) * smooth(h, .1, 1.2) * (1 - smooth(h, 25, 27)))
    wall = blend(wall, spread.NECK_RING, .6 * (1 - smooth(h + rough((.8, 1.8, 336)), .2, 3.6)) * (1 - smooth(a, 1.5, 6.5)))
    wall = blend(wall, C('#ecc6ba'), .85 * smooth(-skin + rough((.1, .9, 358)), -.55, -.30) * (1 - smooth(h, 9, 17)))        # the thin pale lining on the part that stands in the vagina
    wall = blend(wall, blend(soft, C('#4d141d'), .92 * slit), smooth(ragged, -.45, .40) * smooth(s + rough((1.2, 1.5, 332)), NECK_TOP - 1.8, NECK_TOP + 1.8))
    im = blend(im, wall, edge(womb))
    # ---------------------------------------------------------------- body of the clitoris: spongy tissue in a white coat. By eye
    out = -S.field('clitoris')
    core = sponge(S, 760, C('#c4928c'), C('#6b2a37'), out > 0)
    core = blend(C('#e6d6c6'), core, smooth(out + rough((.12, 1.1, 763)), .35, .95))
    im = blend(im, core * grain[..., None], edge(-out))
    # ---------------------------------------------------------------- pelvic floor behind the bowel: bundles of muscle cut across, with a pale seam of tendon on top. By eye
    out = -S.field('floor')
    meat = muscle(np.full(y.shape, .62) + .4 * rough((1, 5, 790)), 791, S, C('#96493f'), C('#c78273'), out > 0)
    meat = blend(meat, C('#e6cdbb'), .85 * (1 - smooth(out + rough((.2, 1.6, 794)), .25, .8)))
    im = blend(im, meat * grain[..., None], edge(-out))
    # ---------------------------------------------------------------- the disc between the pubic bones: tough fibers, firmer and whiter at its rim. By eye
    out = -S.field('disc')
    fibres = threads(np.full(y.shape, .72) + .55 * rough((1, 6, 770)), 18, 771), threads(np.full(y.shape, -.55) + .55 * rough((1, 5, 772)), 18, 773)
    pale = blend(C('#b7c6c5'), C('#cdd3ca'), np.clip(.5 + rough((.8, 5, 774)) + .10 * fibres[0] + .10 * fibres[1], 0, 1)) * (1 + .030 * (fibres[0] + fibres[1]))[..., None]
    pale = blend(pale, C('#e4e4da'), .85 * (1 - smooth(out + rough((.5, 2.2, 775)), .7, 2.4)))
    im = blend(im, pale, edge(-out))
    save('middle', im)


def bone():
    """Sacrum and tailbone, cut: a dense pale rim, thin struts with red marrow between them inside. By eye."""
    S = Sheet((76., 14.), (108, 122), 8)
    y, z, rough, edge = S.y, S.z, S.rough, S.edge
    deep = -S.field('bone')
    c, s = np.cos(-.75), np.sin(-.75)                                        # the struts are drawn out along the sacrum
    u, v = (c * (y - 130) + s * (z - 80)), (-s * (y - 130) + c * (z - 80))
    wall = lambda size, seed, thin, more=1.35: np.exp(-(noise(0 * u, u / more, v, size, seed) / thin) ** 2)
    struts = np.maximum.reduce([wall(1.9, 801, .13), .95 * wall(1.35, 802, .15), .8 * wall(.95, 803, .17, 1.1)])
    marrow = blend(C('#a4584a'), C('#c07c62'), np.clip(.5 + rough((.8, 7, 804), (.4, 1.2, 805)), 0, 1))
    im = blend(marrow, blend(C('#e8d6b2'), C('#dcc296'), np.clip(.5 + rough((.9, 4, 806)), 0, 1)), np.clip(struts * (.80 + .25 * rough((1, 6, 807))), 0, 1))
    near = deep + rough((.35, 3.1, 808), (.25, 1.0, 809))
    im = blend(im, C('#e6d3ac'), .55 * (1 - smooth(near, 1.0, 4.0)))         # finer and denser toward the rim
    im = blend(im, blend(C('#efe2c4'), C('#e3d0a8'), np.clip(.5 + rough((.8, 2.0, 810)), 0, 1)), 1 - smooth(near, .75, 1.25))
    im = im * (1 + rough((.030, .6, 811)))[..., None]
    joint = np.minimum(S.field('sacrum'), S.field('coccyx'))                 # between the two bones lies a thin disc
    im = blend(im, C('#c3cdc6'), smooth(joint + rough((.15, 1, 812)), -.15, .25) * edge(-deep, .3) * (z < 50))
    save('bone', im)


def outside():
    """The skin of the uterus with its neck, laid out as on the spread page: the back in the left half, the front in the right, each unrolled from its middle.
    Redder than there and with more small vessels, as in the photographs of living ones (swatches #d68b7f to #d57e70)."""
    W, H = 600, 1000
    row, col = np.mgrid[0:H, 0:W]
    qx, qy = (col + .5) / W * 2 - 1, 1 - (row + .5) / H * 2
    r = np.hypot(qx, qy).clip(1e-6)
    a = r * 1.06 * np.pi / 2
    halves = []
    for side in (1, -1):
        d = np.stack([np.sin(a) * qx / r, side * np.cos(a), np.sin(a) * qy / r], -1)
        u, n, s = np.moveaxis(d * [25, 20, 41] + [0, 0, OS + 38], -1, 0)
        rough = lambda *of: sum(k * noise(u, n, s, size, seed) for k, size, seed in of)
        im = blend(C('#c2776d'), C('#d5988f'), np.clip(.45 + rough((.55, 11, 201), (.45, 4.5, 202)), 0, 1))
        im = blend(im, C('#a9504f'), np.clip(rough((-.8, 7, 203)) - .22, 0, .35))
        im = blend(im, C('#ad4d4c'), .32 * smooth(.8 * noise(u / 2, n / 1.4, s, .95, 204) + .8 * noise(u / 1.7, n / 1.3, s, .5, 212), -.3, 1.1))          # small sharp mottling
        im = blend(im, C('#e6b3ab'), .24 * smooth(rough((.8, .9, 213), (.8, .5, 214)), -.1, 1.0))
        net = 0
        for size, wide, seed, part in ((4.6, .85, 220, .80), (2.9, .70, 221, .75), (1.8, .60, 222, .65)):       # a net of fine vessels, drawn out from side to side; here and there it sinks from sight
            q = noise(u / 2.8 + rough((1.0, 3, seed + 10)), n / 1.5, s + rough((.7, 2.6, seed + 11)), size, seed)
            line = np.exp(-(q / np.hypot(*np.gradient(q)).clip(.004) / wide) ** 2)
            net = np.maximum(net, line * part * smooth(rough((1, 9, seed + 20), (.4, 3, seed + 21)), -.35, .30))
        im = blend(im, C('#9c2a2c'), .62 * net)
        root = np.arccos(np.clip(abs(d[..., 0]) * .868 + d[..., 2] * .496, -1, 1))        # toward each tube it takes on the tube's color
        im = blend(im, C('#b0646a'), .95 * (1 - smooth(root, .06, .34)))
        for cord, color in ((spread.plan.round_ligament, '#c98a86'), (spread.plan.ovarian_ligament, '#cd868c')):        # and toward each ligament that of the ligament
            c = curve(cord(1), 240)[:, :3]
            way = unit((spread.plan.LINE.straight(c[np.linalg.norm(c - c[0], axis=1) < 14]) - [0, 0, OS + 38]) / [25, 20, 41])[::6]
            root = np.min([np.arccos(np.clip(abs(d[..., 0]) * w[0] + d[..., 1] * w[1] + d[..., 2] * w[2], -1, 1)) for w in way], 0)
            im = blend(im, C(color), .85 * (1 - smooth(root, .08, .24)))
        px, rng, deep = W / 80., np.random.default_rng(210), []
        for k in range(34):                                                  # the larger ones come in from both sides; the same ones in front and behind, so that none breaks off at the edge
            e, up = 1 - 2 * (k % 2), rng.uniform(-30, 34)
            grow(rng, (e * 39 * np.sqrt(max(0, 1 - (up / 66) ** 2)), up), (0 if e < 0 else np.pi) + rng.normal(0, .35), rng.uniform(10, 32), rng.uniform(.18, .34), .10, deep, wild=.32, twigs=.12, strength=rng.uniform(.25, .65))
        place = lambda more: [([((p + 40) * px, H / 2 - q * px * 1.02, max(.8, w * px * more)) for p, q, w in line], k) for line, k in deep]
        im = blend(im, C('#96404a'), .28 * strokes((W, H), place(1.7), 1.6))
        im = blend(im, C('#a52a2b'), .75 * strokes((W, H), place(1.), .25))
        low = 1 - smooth(s + 2.5 * noise(u, n, s, 7, 207), NECK_TOP - 9, NECK_TOP + 9)        # little by little it turns into the pale neck
        neck = blend(spread.NECK, C('#e2bcb3'), np.clip(.55 + rough((.7, 6, 205), (.3, 2, 206)), 0, 1))
        neck = blend(neck, C('#c3706a'), .34 * np.clip(rough((1.3, .8, 208), (.9, 3.5, 209)) - .40, 0, 1))
        neck = blend(neck, C('#b8544f'), .30 * net)
        mouth = np.hypot(u, n) + 1.2 * noise(u, n, s, 2.5, 211)
        neck = blend(neck, spread.NECK_RING, (1 - smooth(mouth, 2.4, 7.5)) * (1 - smooth(s, OS - 2, OS + 3)) * .85)
        halves.append(blend(im, neck, low * .92))
    save('outside', np.concatenate(halves, 1))


def on_clear(name, ground, mark, lines):
    """A picture for a clear tissue: what is drawn on white shows, white is clear. The page mixes in linear light, so it is mixed that way here too."""
    line = lambda c: np.where(c > .04045, ((c + .055) / 1.055) ** 2.4, c / 12.92)
    im = 1 - ground[..., None] * (1 - line(C(mark)))
    for ink, color in lines:
        im = im * (1 - ink[..., None]) + line(C(color)) * ink[..., None]
    save(name, np.where(im > .0031308, 1.055 * im.clip(0) ** (1 / 2.4) - .055, im * 12.92))


def bladder():
    """The outside of the bladder, each half unrolled from its side, the left one in the left half of the picture: interlaced bundles of muscle that run
    over the roof and down the front, under a thin wet coat with small vessels. By eye."""
    S = 640
    row, col = np.mgrid[0:S, 0:S]
    qx, qy = (col + .5) / S * 2 - 1, 1 - (row + .5) / S * 2
    r = np.hypot(qx, qy).clip(1e-6)
    a, px, halves = r * 1.06 * np.pi / 2, S / 118., []
    for k, side in enumerate((1, -1)):
        x, y, z = (np.stack([side * np.cos(a), np.sin(a) * qx / r, np.sin(a) * qy / r]) * np.array(pose.BLADDER_ROOM)[:, None, None])
        rough = lambda *of: sum(k * noise(x, y, z, size, seed) for k, size, seed in of)
        im = blend(C('#b97c6e'), C('#cb9484'), np.clip(.5 + rough((.6, 13, 801), (.4, 5, 802)), 0, 1))
        light = dark = 0
        for lean, seed in ((0, 810), (.5, 811), (-.5, 812)):
            way = np.arctan2(-qy, qx) + np.pi / 2 + lean + .5 * rough((1, 14, seed + 10))
            strand = .30 * threads(way, 40, seed + 20 * k, 1.5) + .95 * threads(way, 40, seed + 20 * k + 40, 3.6)
            where = smooth(rough((1, 9, seed + 60), (.5, 4, seed + 61)), -.5, .45) * smooth(r, .06, .30) * (1 - smooth(r, .74, .92))         # not across the middle, where the two halves meet
            light, dark = np.maximum(light, where * smooth(strand, .0, 1.9)), np.maximum(dark, where * smooth(-strand, .2, 2.0))
        im = blend(blend(im, C('#9a594f'), .30 * dark), C('#dfb3a4'), .34 * light)
        net = 0
        for size, wide, seed, part in ((6.5, 1.0, 830, .8), (3.6, .75, 831, .6)):
            q = noise(x + rough((1.2, 4, seed + 10)), y + rough((1.2, 4, seed + 11)), z, size, seed)
            net = np.maximum(net, part * np.exp(-(q / np.hypot(*np.gradient(q)).clip(.004) / wide) ** 2) * smooth(rough((1, 11, seed + 20), (.4, 3, seed + 21)), -.15, .45))
        im = blend(im, C('#a2403e'), .46 * net)
        rng, deep = np.random.default_rng(840 + k), []
        for j in range(13):                                                  # the larger ones come in from the side and end before the middle
            t = (j + rng.uniform(-.3, .3)) / 13 * 2 * np.pi
            grow(rng, (7 * np.cos(t), 7 * np.sin(t)), t, rng.uniform(16, 36), rng.uniform(.26, .5), .16, deep, wild=.28, twigs=.12, strength=rng.uniform(.35, .8))
        im = blend(im, C('#a03c3a'), .62 * strokes((S, S), [([(S / 2 + p * px, S / 2 + q * px, max(.8, w * px)) for p, q, w in line], v) for line, v in deep], .3) * (1 - smooth(r, .72, .90)))
        halves.append(im)
    save('bladder', np.concatenate(halves, 1))


def skin():
    """The clear lining: a faint rosy tint, and a net of fine red vessels. It goes on at its edges, since it is laid down again and again."""
    px, rng = 8, np.random.default_rng(900)
    T, size = pose.TILE, int(pose.TILE * px)
    cloud = lambda mm, seed: (lambda q: q / q.std())(gaussian_filter(np.random.default_rng(seed).normal(size=(size, size)), mm * px, mode='wrap'))
    thick, fine = [], []
    for k in range(15):
        grow(rng, rng.uniform(0, T, 2), rng.uniform(0, 2 * np.pi), rng.uniform(26, 60), rng.uniform(.26, .46), .05, thick, wild=.26, twigs=.16, strength=rng.uniform(.55, 1))
    for k in range(230):
        grow(rng, rng.uniform(0, T, 2), rng.uniform(0, 2 * np.pi), rng.uniform(4, 13), rng.uniform(.13, .22), .02, fine, wild=.42, twigs=.10, strength=rng.uniform(.3, .8))
    round_ = lambda lines, more=1.: [([((p + i * T) * px, (q + j * T) * px, w * px * more) for p, q, w in line], k) for line, k in lines for i in (-1, 0, 1) for j in (-1, 0, 1)
                                     if min(p for p, *_ in line) + i * T < T and max(p for p, *_ in line) + i * T > 0 and min(q for _, q, _ in line) + j * T < T and max(q for _, q, _ in line) + j * T > 0]
    on_clear('skin', np.clip(.115 + .035 * cloud(3.5, 901) + .02 * cloud(.8, 902), .03, .24), '#d8564f',
             [(.10 * strokes((size, size), round_(thick, 3.5), 3.0), '#c0504e'), (.42 * strokes((size, size), round_(fine), .35), '#b33a38'), (.66 * strokes((size, size), round_(thick), .35), '#a92c2c')])


def web():
    """The loose tissue round the vessels beside the neck, two webs one above the other: a faint tint and fine crossing fibers that run out from the neck. By eye."""
    W, H = 640, 512
    row, col = np.mgrid[0:H, 0:W]
    rough = lambda *of: sum(k * noise(col / 10, row / 11, 0 * row, size, seed) for k, size, seed in of)
    lean = .9 * rough((1, 7, 920)) + .4 * rough((1, 2.6, 921))
    fibres = [threads(np.full((H, W), slant) + lean, 46, seed, thick) for slant, seed, thick in ((.10, 922, 1.2), (.62, 923, 1.2), (-.45, 924, 1.0))]
    at = (row % 256) / 256.
    on_clear('web', np.clip(.16 + rough((.10, 5, 925), (.05, 1.6, 926)), .04, .34) * (1 - .35 * at), '#cf7a6a',
             [(np.clip(sum(k * smooth(q, .5, 2.4) for k, q in zip((.34, .26, .20), fibres)), 0, .6) * (1 - .3 * at), '#b9604f')])


ALL = dict(outside=outside, bladder=bladder, ovaries=spread.ovaries, middle=middle, bone=bone, skin=skin, web=web)
if __name__ == '__main__':
    for name in sys.argv[1:] or ALL:
        ALL[name]()
