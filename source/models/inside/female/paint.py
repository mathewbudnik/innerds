"""The pictures of this organ: python3 models/inside/female/paint.py [names]   writes models/inside/female/tmp/*.png

Every color was measured on a photograph (research/inside/female/swatches.json, listed in look.md) unless "by eye" stands
beside it. The patterns (vessels, folds, grain) are drawn by rule, from the same formulas as the shapes (walls.py).
"""
import os, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.ndimage import gaussian_filter, map_coordinates

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import plan, walls  # noqa: E402
from walls import CORNER, NECK_TOP, OS, curve, least, noise, ring, smooth, unit  # noqa: E402

C = lambda h: np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], float) / 255
WALL, WALL_OUT, RED = C('#dfc3ba'), C('#e0aeac'), C('#a83a3a')                 # the wall #d9cac4 and #e0b4b6, warmed a little (by eye) beside living colors
OUTSIDE, LIGHT, SHADE = C('#d68b7f'), C('#da9a9b'), C('#b45c5e')
LINING, LIT, LINING_CUT, DOT = C('#bd494b'), C('#cc6362'), C('#8f4a54'), C('#9d202f')
NECK, NECK_RING = C('#d2aa99'), C('#ae685e')
VAGINA, V_LIT, V_SHADE = C('#de9798'), C('#eea9a4'), C('#c96f73')
blend = lambda a, b, k: a + (b - a) * np.asarray(k)[..., None]


def save(name, a):
    Image.fromarray((np.clip(a, 0, 1) * 255 + .5).astype(np.uint8)).save(f'{HERE}/tmp/{name}.png')
    print(name, a.shape[:2])


def strokes(size, lines, soft=0., over=3):
    """Lines of (x, y, width) in pixels, as a layer of 0 to 1."""
    im = Image.new('L', (size[0] * over, size[1] * over))
    pen = ImageDraw.Draw(im)
    for line, strength in lines:
        for (x0, y0, w0), (x1, y1, w1) in zip(line, line[1:]):
            w = (w0 + w1) / 2 * over
            pen.line([(x0 * over, y0 * over), (x1 * over, y1 * over)], fill=int(255 * strength), width=max(1, int(round(w))))
            if w > 3:
                pen.ellipse([x1 * over - w / 2, y1 * over - w / 2, x1 * over + w / 2, y1 * over + w / 2], fill=int(255 * strength))
    if soft:
        im = im.filter(ImageFilter.GaussianBlur(soft * over))
    return np.asarray(im.resize(size, Image.BOX), float) / 255


def threads(way, long, seed, thick=1.1):
    """Fine threads that run along a field of directions (radians, rows down): random dust, smeared along it. About -2 to 2."""
    rng = np.random.default_rng(seed)
    dust = gaussian_filter(rng.normal(size=way.shape), thick)
    start = np.mgrid[0:way.shape[0], 0:way.shape[1]].astype(float)
    total = dust.copy()
    for sense in (1, -1):
        p = start.copy()
        for _ in range(long):
            a = map_coordinates(way, p, order=0, mode='nearest')
            p += sense * np.stack([np.sin(a), np.cos(a)])
            total += map_coordinates(dust, p, order=1, mode='nearest')
    total -= gaussian_filter(total, 14)
    return (total / total.std()).clip(-2.5, 2.5)


def grow(rng, at, way, long, wide, pull=0., out=None, step=.6, wild=.22, twigs=.055, strength=1.):
    """A vessel that wanders and branches: steps of (x, y, width) in mm. `pull` bends it back toward its first direction."""
    out = [] if out is None else out
    p, first, line = np.array(at, float), way, []
    turn = 0.
    n = max(2, int(long / step))
    for k in range(n):
        line.append((*p, wide * (1 - .75 * k / n)))
        turn = .8 * turn + rng.normal(0, wild * .5)
        way = way + turn * .5 + pull * np.sin(first - way)
        p = p + step * np.array([np.cos(way), np.sin(way)])
        if rng.random() < twigs and k > 1 and long - k * step > 1.5:
            side = rng.choice([-1, 1])
            grow(rng, p, way + side * rng.uniform(.4, 1.0), (long - k * step) * rng.uniform(.35, .8), wide * (1 - .75 * k / n) * rng.uniform(.5, .75), 0, out, step, wild, twigs, strength)
    out.append((line, strength))
    return out


def outside():
    """The skin of the uterus with its neck: the back in the left half, the front in the right, each unrolled from its middle."""
    W, H = 470, 780
    y, x = np.mgrid[0:H, 0:W]
    qx, qy = (x + .5) / W * 2 - 1, 1 - (y + .5) / H * 2
    a = np.hypot(qx, qy) * 1.06 * np.pi / 2
    r = np.hypot(qx, qy).clip(1e-6)
    halves = []
    for side in (1, -1):
        d = np.stack([np.sin(a) * qx / r, side * np.cos(a), np.sin(a) * qy / r], -1)
        u, n, s = np.moveaxis(d * [25, 20, 41] + [0, 0, OS + 38], -1, 0)
        patches = noise(u, n, s, 11, 201) * .6 + noise(u, n, s, 4.5, 202) * .4
        im = blend(OUTSIDE, LIGHT, np.clip(.45 + .8 * patches, 0, 1))
        im = blend(im, SHADE, np.clip(-.30 - .9 * noise(u, n, s, 7, 203), 0, .35) + .10 * np.clip(noise(u, n, s, 1.7, 204), 0, 1))
        root = np.arccos(np.clip(abs(d[..., 0]) * .868 + d[..., 2] * .496, -1, 1))        # toward each tube it takes on the tube's color
        im = blend(im, C('#b0646a'), .95 * (1 - smooth(root, .06, .34)))
        for cord, color in ((plan.round_ligament, '#c98a86'), (plan.ovarian_ligament, '#cd868c')):        # and toward each ligament that of the ligament
            c = curve(cord(1), 240)[:, :3]
            way = unit((plan.LINE.straight(c[np.linalg.norm(c - c[0], axis=1) < 14]) - [0, 0, OS + 38]) / [25, 20, 41])[::6]
            root = np.min([np.arccos(np.clip(abs(d[..., 0]) * w[0] + d[..., 1] * w[1] + d[..., 2] * w[2], -1, 1)) for w in way], 0)
            im = blend(im, C(color), .85 * (1 - smooth(root, .08, .24)))
        px = W / 80.                                                         # about so many pixels to a mm of skin
        rng = np.random.default_rng(210)
        deep, fine = [], []
        for k in range(46):                                                  # they come in from both sides and run mostly across; the same ones in front and behind, so that none breaks off at the edge
            e = 1 - 2 * (k % 2)
            z = rng.uniform(-30, 34)
            edge = 39 * np.sqrt(max(0, 1 - (z / 66) ** 2))
            grow(rng, (e * edge, z), (0 if e < 0 else np.pi) + rng.normal(0, .35), rng.uniform(12, 38), rng.uniform(.20, .46), .10, deep if k % 5 == 0 else fine, wild=.30, twigs=.06, strength=rng.uniform(.30, .85))
        rng = np.random.default_rng(212 + side)
        for k in range(120):
            at = np.array([rng.uniform(-30, 30), rng.uniform(-38, 48)])
            if np.hypot(at[0] / 33, at[1] / 55) < 1:
                grow(rng, at, rng.choice([0, np.pi]) + rng.normal(0, .6), rng.uniform(3, 9), rng.uniform(.12, .24), .06, fine, wild=.34, twigs=.10, strength=rng.uniform(.35, .75))
        place = lambda lines, more=1.: [([((p + 40) * px, H / 2 - q * px * 1.02, max(.8, w * px * more)) for p, q, w in line], k) for line, k in lines]
        low = 1 - smooth(s + 2.5 * noise(u, n, s, 7, 207), NECK_TOP - 9, NECK_TOP + 9)        # little by little it turns into the pale neck
        red = strokes((W, H), place(fine + deep), .25)
        im = blend(im, C('#9c4a55'), .55 * strokes((W, H), place(deep, 1.6), 1.6))
        im = blend(im, C('#a8302f'), .80 * red)
        neck = blend(NECK, C('#e2bcb3'), np.clip(.55 + .7 * noise(u, n, s, 6, 205) + .3 * noise(u, n, s, 2, 206), 0, 1))
        speck = np.clip(1.3 * noise(u, n, s, .8, 208) + .9 * noise(u, n, s, 3.5, 209) - .40, 0, 1)
        neck = blend(neck, C('#c3706a'), .34 * speck)
        neck = blend(neck, C('#b8544f'), .35 * red)
        mouth = np.hypot(u, n) + 1.2 * noise(u, n, s, 2.5, 211)
        neck = blend(neck, NECK_RING, (1 - smooth(mouth, 2.4, 7.5)) * (1 - smooth(s, OS - 2, OS + 3)) * .85)
        halves.append(blend(im, neck, low * .92))
    save('outside', np.concatenate(halves, 1))


def face():
    """What the cut shows: wall, lining and canal of the uterus, wall and inside of the vagina. From u -34 to 34, s -2 to 145."""
    px = 9
    W, H = 68 * px, 147 * px
    s, u = np.mgrid[0:H, 0:W]
    u, s = -34 + (u + .5) / px, 145 - (s + .5) / px
    h, a, o = s - OS, abs(u), 0 * u
    rng = np.random.default_rng(301)
    rough = lambda *of: sum(k * noise(u, o, s, size, seed) for k, size, seed in of)
    skin = -ring(u, h, walls.mirrored(curve(walls.PEAR, 90)))                # how deep below the outside
    lin = -walls.outline(walls.LINING, u, s)
    slit = -walls.outline(walls.SLIT, u, s)
    c = walls.canal(s)
    # ---- wall and neck: pale, pinker outward, of fine bundles of muscle that run round the cavity and cross one another
    core = np.minimum(np.maximum(-lin, 0), np.hypot(np.maximum(a - c, 0), np.maximum(h - 27, 0)))      # how far from the hollow
    share = gaussian_filter(np.maximum(skin, 0) / (np.maximum(skin, 0) + core + .1), 6)
    down, across = np.gradient(share)
    round_ = np.arctan2(across, -down)                                       # along the wall
    over = threads(round_ + .42 + .45 * rough((1, 6, 302)), 22, 320), threads(round_ - .50 + .45 * rough((1, 6, 303)), 22, 321)
    weave = smooth(rough((1, 3.4, 304)), -.35, .35)
    bundles = over[0] * weave + over[1] * (1 - weave)
    im = blend(WALL_OUT, WALL, smooth(skin + rough((2.6, 6, 305), (1.0, 1.9, 306)), .5, 10))
    im = blend(im, C('#d9a79f'), np.clip(.9 * rough((1, 8, 316), (.5, 2.4, 317)) - .15, 0, .5))       # blotches of more and less blood
    im = blend(im, NECK, .55 * (1 - smooth(h + rough((3, 6, 318)), 14, 40)))      # downward it grows into the neck
    im = im * (1 + .042 * bundles + .030 * rough((1, .8, 319)))[..., None]
    im = blend(im, C('#efddd2'), .30 * np.clip(bundles - .7, 0, 1))
    im = blend(im, C('#c98a86'), .6 * (1 - smooth(skin + rough((.5, 1.4, 322)), .2, 1.6)))            # the thin skin outside
    # vessels: cut lengthwise, aslant and across, in loose clusters, most of them in the outer half
    arcs, walls_, holes = [], [], []
    for k in range(12000):
        i, j = rng.integers(0, H), rng.integers(0, W)
        deep = skin[i, j]
        if not (1.2 < deep < 11 and h[i, j] > 16 and lin[i, j] < -1.8) or rng.random() > np.exp(-((deep - 4.4) / 2.6) ** 2) or rng.random() < .55 - .9 * noise(u[i, j], 0, s[i, j], 5, 323):
            continue
        if len(arcs) > 210:
            break
        across_ = rng.random() < .42
        long, wide = (rng.uniform(.25, .8) if across_ else rng.gamma(2, 1.15) + .5) * px, rng.uniform(.10, .36) * px * (1.4 if across_ else 1)
        p, line, at, sense = np.array([j, i], float), [], rng.normal(0, .35), rng.uniform(-.09, .09)
        for m in range(max(2, int(long))):
            way = round_[int(np.clip(p[1], 0, H - 1)), int(np.clip(p[0], 0, W - 1))] + at + sense * m + .5 * noise(*p, 0, 14, 324)
            p = p + [np.cos(way), np.sin(way)]
            line.append((*p, wide * np.sin(np.pi * (m + .5) / max(2, int(long))) ** .4))
        arcs.append((line, rng.uniform(.25, 1) ** 1.3))
        if across_ and wide > .22 * px:                                      # cut across: a pale ring with a dark hole
            walls_.append(([(x, y, w * 1.9) for x, y, w in line], 1))
            holes.append(([(x, y, w * .9) for x, y, w in line], 1))
    for k in range(34):                                                      # thin ones wind inward to the lining
        i, j = rng.integers(0, H), rng.integers(0, W)
        if 4 < skin[i, j] < 7 and h[i, j] > 24 and lin[i, j] < -3:
            grow(rng, (j, i), round_[i, j] + np.pi / 2 * (1 if np.sin(round_[i, j]) * across[i, j] < np.cos(round_[i, j]) * down[i, j] else -1), rng.uniform(30, 70), .16 * px, .08, arcs, 1.5, .3, 0, rng.uniform(.3, .6))
    im = blend(im, C('#c9827c'), .55 * strokes((W, H), arcs, 2.0))
    im = blend(im, C('#ae403c'), .85 * strokes((W, H), arcs, .5))
    im = blend(im, C('#e6c3b6'), .85 * strokes((W, H), walls_, .5))
    im = blend(im, C('#6e1f24'), .90 * strokes((W, H), holes, .4))
    # ---- the lining: its cut edge, uneven where it grows into the wall, and its velvety free surface
    folds = walls.low_folds(u, s)
    velvet = blend(LINING, LIT, np.clip(.15 + .75 * folds + .35 * rough((1, 1.3, 305)), 0, 1))
    velvet = blend(velvet, DOT, np.clip(.8 * rough((1, 3.1, 325), (.6, 1.1, 326)) - .25, 0, .45))
    velvet = velvet * (1 + rough((.08, .5, 306), (.05, .28, 307)))[..., None]
    rim = blend(blend(LINING_CUT, LINING, smooth(-slit + rough((.9, 1.7, 327)), 2.2, .1)), C('#74384a'), np.clip(rough((.9, 1.9, 308), (.5, .6, 309)) - .15, 0, .5))
    ragged = lin + rough((1.0, 4, 328), (.45, 1.3, 329), (.16, .5, 330))
    soft = blend(rim, velvet, smooth(slit + rough((.3, .8, 331)), -.45, .45))
    im = blend(im, C('#c68b86'), .55 * np.exp(-np.maximum(-ragged, 0) / 1.1) * smooth(h, 22, 30))         # the wall beside it is stained by it
    im = blend(im, soft, smooth(ragged, -.75, .55) * smooth(s + rough((1.4, 1.5, 332)), NECK_TOP - 2.5, NECK_TOP + 2.5))
    for e in (-1, 1):                                                        # the way into the tube, through the wall
        far, q, line = 99., np.array(CORNER) * [e, 1], curve([CORNER, (19, 62.3), (23.2, 62.1), (26.1, 62.6), (29.1, 63.3), (36, 64.6)], 24) * [e, 1]
        for p, d in zip(line, np.diff(line, axis=0)):
            t = np.clip(((u - p[0]) * d[0] + (h - p[1]) * d[1]) / (d @ d), 0, 1)
            far = np.minimum(far, np.hypot(u - p[0] - t * d[0], h - p[1] - t * d[1]))
        far = far + rough((.15, 1.2, 333))
        im = blend(im, C('#d99895'), smooth(e * u + rough((.9, 1.6, 342)), 20.5, 26.5) * (h > 50))     # its wall goes over into that of the tube
        im = blend(im, C('#dfaea6'), .7 * (1 - smooth(far, .6, 1.9)))
        im = blend(im, blend(DOT, C('#c9757a'), smooth(a, 19, 27)), 1 - smooth(far, .25, .70))        # it takes on the color of the tube's inside
        im = blend(im, DOT * .8, 1 - smooth(np.hypot(u - q[0] + e * .6, h - q[1] + .3), .5, 1.7))
    # ---- the canal of the neck: pale folds like a palm leaf, slimy, redder in the furrows
    leaf = walls.palm(u, s)
    inner = blend(blend(C('#c08d7c'), C('#e6d2c0'), np.clip(.25 + .85 * leaf + .3 * rough((1, 1.2, 334)), 0, 1)), C('#a8655c'), .45 * (1 - smooth(a, c * .4, c * 1.2)) * (1 - leaf))
    inner = blend(inner, C('#b3696a'), smooth(h, 20, 27) * .6)               # it changes into the lining of the uterus
    im = blend(im, inner, (1 - smooth(a + rough((.35, 1.6, 311), (.2, .6, 335)), c + .5, c + 1.7)) * smooth(h, .2, 2.0) * (1 - smooth(h, 25, 29)))
    im = blend(im, NECK_RING, .6 * (1 - smooth(h + rough((.8, 1.8, 336)), .2, 3.6)) * (1 - smooth(a, 1.5, 6.5)))
    # ---- the vagina: outside the neck, below its vaults
    half = walls.half_gap(s)
    high = walls.rugae(u, s, 1)
    slope_s = np.gradient(gaussian_filter(high, .8), axis=0)
    wet = blend(blend(VAGINA, V_SHADE, np.clip(.55 - .62 * high, 0, 1)), V_LIT, np.clip(.75 * high - .55, 0, 1))
    wet = blend(wet, C('#c9686c'), np.clip(rough((.8, 9, 337), (.5, 3, 338)) - .15, 0, .4))
    wet = wet * (1 + rough((.05, .9, 312), (.08, 7, 313)) - .6 * np.clip(slope_s, -.1, .1))[..., None]
    along_ = threads(np.pi / 2 + .5 * rough((1, 5, 339)), 16, 340)
    side = blend(C('#cf9189'), C('#dcaaa0'), np.clip(.5 + rough((.7, 2.2, 314)), 0, 1)) * (1 + .026 * along_)[..., None]
    side = blend(side, C('#ecc4ba'), .75 * (1 - smooth(a - half + rough((.3, 1.3, 341)), .5, 1.6)))        # the pale lining on it
    low = blend(wet, side, smooth(a - half, -.2, .25))
    im = blend(im, low, np.where(h < 0, 1, smooth(np.maximum(-skin, 0), .0, .25)) * (1 - smooth(h, 17, 19)))
    save('face', im)


def ovary_field(x, z):
    """The outline of the cut left ovary, how far its follicles are, and how deep a point lies in the yellow body, all in the cut."""
    egg = plan.egg(x, 0, z)
    sacs = np.min([plan.sac(x, 0 * x, z, c, w, i) for i, (*c, w) in enumerate(plan.FOLLICLES) if abs(c[1]) < 1], 0)
    outer, inner, lobe = plan.folded(x, z)
    gold = np.hypot(x - plan.YELLOW[0], z - plan.YELLOW[2]) - plan.YELLOW_WIDE / 2
    return least(least(egg, sacs - .75, 2.0), gold - .9, 2.5), sacs, outer, inner, lobe


def ovary_face():
    px = 16
    W, H = 42 * px, 26 * px
    z, x = np.mgrid[0:H, 0:W]
    x, z = -21 + (x + .5) / px, 13 - (z + .5) / px
    o = 0 * x
    rng = np.random.default_rng(401)
    rough = lambda *of: sum(k * noise(x, o, z, size, seed) for k, size, seed in of)
    edge, sacs, outer, inner, lobe = ovary_field(x, z)
    deep = -edge
    down, across = np.gradient(gaussian_filter(np.minimum(np.minimum(deep, sacs), -outer), 3))
    whorl = threads(np.arctan2(across, -down) + .9 * rough((1, 2.6, 417)), 16, 418, .9)              # its tissue runs in whorls round whatever lies in it
    core = blend(C('#94594c'), C('#b0766a'), np.clip(.5 + rough((.8, 2.2, 402), (.5, .7, 419)), 0, 1))
    zone = blend(C('#ad8478'), C('#c8a596'), np.clip(.5 + rough((.7, 1.6, 403), (.35, .5, 404)), 0, 1))
    im = blend(zone, core, smooth(deep + rough((1.3, 3, 405), (.6, 1.1, 420)), 1.8, 4.6)) * (1 + .055 * whorl)[..., None]
    im = blend(im, C('#e0cbbe'), .92 * (1 - smooth(deep + rough((.35, 1.4, 416), (.15, .5, 421)), .55, 1.35)))      # the white skin, 1 mm
    im = blend(im, C('#b4685c'), .65 * np.exp(-((sacs - .55 + rough((.25, 1.0, 422))) / .28) ** 2) * smooth(deep, .4, .9))      # small vessels round each follicle
    # vessels of the core: large and small, cut across and aslant, each with its wall; most toward the attached edge
    ways, bore, taken = [], [], [(99, 99, 0)]
    for k in range(1500):
        c, q = rng.uniform(-14, 3.5), rng.uniform(-4, 9.4)
        e, f, g, *_ = ovary_field(np.array([c]), np.array([q]))
        if rng.random() > smooth(q, -5, 7) or e[0] > -1.5 or g[0] > -1.0 or f[0] < .9 or len(ways) > 44:
            continue
        r, way, long = rng.gamma(2.2, .075) + .06, rng.uniform(0, np.pi), rng.choice([0, 0, .5, 1.2]) * rng.uniform(.6, 1.6)
        if min(np.hypot(c - i, q - j) - k for i, j, k in taken) < r + .35 + .5 * long:
            continue
        taken.append((c, q, r + .5 * long))
        line = [np.array([c, q])]
        for m in range(12):
            way += rng.normal(0, .25)
            line.append(line[-1] + (long + .02) / 12 * np.array([np.cos(way), np.sin(way)]))
        place = lambda wide: [((p[0] + 21) * px, (13 - p[1]) * px, max(1., wide * px)) for p in line]
        ways.append((place(2 * r + .22 + .25 * r), 1))
        bore.append((place(2 * r), rng.uniform(.7, 1)))
    im = blend(im, C('#c7988b'), .85 * strokes((W, H), ways, .6))
    im = blend(im, C('#5a2224'), .95 * strokes((W, H), bore, .5))
    # an old scar: a pale body, soft at its lobed edge, with a few fine creases
    p, q = (x - plan.SCAR[0]) / 1.3, z - plan.SCAR[2]
    turn = np.arctan2(q, p)
    f = np.hypot(p, q) - 1.7 - .22 * abs(np.sin(3.5 * turn + 1.2 * np.sin(turn))) - rough((.40, 1.6, 406), (.16, .6, 423))
    crease = 1 - smooth(abs(rough((1, 1.7, 407), (.4, .8, 408))), .02, .16)
    pale = blend(C('#c79a88'), C('#d9b8a4'), np.clip(.5 + rough((1, .9, 409)), 0, 1)) * (1 + .03 * whorl)[..., None]
    im = blend(im, blend(pale, C('#a87a68'), .6 * crease * smooth(-f, .1, .6)), .88 * (1 - smooth(f, -.35, .35)))
    # the yellow body: a folded band round a dark core
    ray = threads(np.arctan2(-(z - plan.YELLOW[2]), x - plan.YELLOW[0]) + .5 * rough((1, 1.6, 424)), 12, 425, .8)
    band = blend(C('#c2a05e'), C('#b9785a'), np.clip(.32 + rough((.7, 1.8, 410), (.35, .7, 413)), 0, 1)) * (1 + .05 * ray)[..., None]
    band = blend(band, C('#8f3f35'), np.clip(.75 * (1 - lobe) * smooth(outer, .1, .9) + .28 * np.clip(ray - .8, 0, 1), 0, .8))       # thin septa with vessels run in between the folds
    clot = blend(C('#6c352c'), C('#8b6333'), np.clip(.22 + rough((.7, 1.7, 412), (.45, .6, 414)), 0, 1)) * (1 + rough((.08, .4, 426)))[..., None]
    clot = blend(clot, C('#d2b48c'), .55 * np.exp(-((inner - .30 + rough((.35, 1.1, 427))) / .24) ** 2))      # a pale seam where the band ends
    im = blend(im, blend(band, clot, smooth(inner + rough((.25, .7, 428)), -.18, .18)), smooth(outer, -.08, .12))
    save('ovary-face', im)


def ovaries():
    """The skin of the ovaries, both sides of each beside one another."""
    W, H = 420, 260
    y, x = np.mgrid[0:H, 0:W]
    qx, qy = (x + .5) / W * 2 - 1, 1 - (y + .5) / H * 2
    r = np.hypot(qx, qy).clip(1e-6)
    a = r * 1.06 * np.pi / 2
    for left in (1, 0):
        halves = []
        for side in (1, -1):
            d = np.stack([np.sin(a) * qx / r, side * np.cos(a), np.sin(a) * qy / r], -1)
            p, t, q = np.moveaxis(d * plan.HALF_OVARY, -1, 0)
            seed = 500 + 20 * left
            rough = lambda *of: sum(k * noise(p, t, q, size, seed + n) for k, size, n in of)
            im = blend(C('#d3c6c0'), C('#f0dcd2'), np.clip(.5 + rough((.8, 5, 0), (.3, 1.8, 1)), 0, 1))
            im = blend(im, C('#ccb1ab'), np.clip(.1 + rough((.9, 3.2, 2), (.35, 1.1, 5)), 0, .7))
            im = blend(im, C('#fbeee4'), .45 * np.clip(rough((1, 1.5, 6), (.8, .7, 7)) - .2, 0, 1))        # pearly patches
            rng = np.random.default_rng(seed + side)
            lines = []
            for k in range(8):                                               # a few soft vessels, from the attached edge down
                grow(rng, (rng.uniform(-15, 15), 11.5), -np.pi / 2 + rng.normal(0, .5), rng.uniform(5, 13), rng.uniform(.22, .38), .05, lines, wild=.42, twigs=.10, strength=rng.uniform(.35, .8))
            place = lambda ls: [([((u + 28) * W / 56, H / 2 - v * W / 56, max(.8, w * W / 56)) for u, v, w in line], k) for line, k in ls]
            im = blend(im, C('#b98482'), .45 * strokes((W, H), place(lines), 1.8))
            im = blend(im, C('#b0605c'), .38 * strokes((W, H), place(lines), .6))
            if left:                                                         # the dome of the yellow body
                g = np.linalg.norm(np.stack([p, t, q], -1) - [plan.YELLOW[0], 8 * side, plan.YELLOW[2]], axis=-1)
                im = blend(im, C('#a67871'), .75 * (1 - smooth(g + rough((.8, 2.5, 4), (.5, 1.1, 8)), 3.0, 7.0)))
                im = blend(im, C('#b98d55'), .35 * (1 - smooth(g + rough((1.2, 2.2, 9)), 1.0, 4.6)))
                im = blend(im, C('#8f3a3a'), .5 * strokes((W, H), place(grow(np.random.default_rng(3), (3, 5.5), -.6, 12, .4, .1, None, wild=.3, twigs=.14)), .7))
            for i, (c, e, f, w) in enumerate(plan.FOLLICLES):
                if not left:
                    c, e, f = -c * .9 + (3 if i % 2 else -1), -e * .9 + 2 * (-1) ** i, f * .8
                g = np.linalg.norm(np.stack([p, t, q], -1) - plan.HALF_OVARY * unit(np.array([c, e, f]) / plan.HALF_OVARY), axis=-1)
                near = 1 - np.linalg.norm(np.array([c, e, f]) / plan.HALF_OVARY)
                im = blend(im, C('#a99aa0'), .60 * (1 - smooth(g + .3 * noise(p, t, q, 1.4, seed + 11), w * .08, w * .60)) * np.clip(1.25 - 2 * near, .25, 1))
            im = blend(im, C('#c98a86'), .65 * smooth(qy + .05 * rough((1, 2, 10)), .58, .88))           # where the glossy skin of the pelvis stops
            halves.append(im)
        save('ovary-left' if left else 'ovary-right', np.concatenate(halves, 1))


def sheet():
    """The broad ligament: fine vessels and a little fat, drawn on white, which the viewer takes for clear. x 5 to 120, z 28 to 128."""
    px = 7
    W, H = 115 * px, 100 * px
    z, x = np.mgrid[0:H, 0:W]
    x, z = 5 + (x + .5) / px, 128 - (z + .5) / px
    rng = np.random.default_rng(601)
    lines, fine = [], []
    for k in range(20):                                                      # from the foot and the side of the uterus up and out
        t = k / 20
        at = (24 + 62 * t, 45 + 26 * t ** 1.6) if k % 2 else (15 + 9 * t, 61 + 36 * t)
        grow(rng, at, rng.uniform(.35, 1.4), rng.uniform(12, 34), rng.uniform(.14, .30), .05, lines, wild=.22, twigs=.07, strength=rng.uniform(.35, .7))
    for k in range(170):
        grow(rng, (rng.uniform(12, 108), rng.uniform(41, 117)), rng.uniform(0, 7), rng.uniform(3, 10), rng.uniform(.08, .16), 0, fine, wild=.36, twigs=.13, strength=rng.uniform(.25, .55))
    place = lambda ls: [([((u - 5) * px, (128 - v) * px, max(.7, w * px)) for u, v, w in line], k) for line, k in ls]
    im = np.ones((H, W, 3))
    fat = np.clip(noise(x, 0 * x, z, 5, 602) * .8 + .5 * noise(x, 0 * x, z, 2, 603) + .15, 0, 1) * (1 - smooth(z, 47, 73))
    im = blend(im, C('#dba05a'), .30 * fat)
    im = blend(im, C('#c0504a'), .55 * strokes((W, H), place(lines), .8))
    im = blend(im, C('#b02c2a'), .75 * strokes((W, H), place(lines + fine), .2))
    save('sheet', im)


ALL = dict(outside=outside, face=face, ovary_face=ovary_face, ovaries=ovaries, sheet=sheet)
if __name__ == '__main__':
    os.makedirs(f'{HERE}/tmp', exist_ok=True)
    for name in sys.argv[1:] or ALL:
        ALL[name]()
