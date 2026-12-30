"""The parts under the cortex: nuclei, bridges and cables, fluid spaces, the white middle of each half, the stem of the cerebellum.

    python3 models/inside/brain/deep.py        reads tmp/vox, tmp/folds-*.npz, writes tmp/deep.npz

The nuclei keep the atlas's shape and size, only smoothed. Drawn by rule, because the atlas stops short or lacks them:
  the olfactory bulb and its tract (the atlas has 8 triangles for the bulb), along the groove they lie in;
  the pituitary, 13 mm wide and 5 high (PubMed 31106844), on a stalk below the hypothalamus, about 10 mm under the crossing of
    the optic nerves (StatPearls NBK542287);
  the upper part of the third ventricle: in the atlas the two thalami run together over 12 x 9 mm. Here a slit parts them up to a
    roof just under their upper edge, and a bridge of 7 x 4 mm is left, 22 mm2 (22.7 +-11 in life, PMC13009120);
  the last stretch of the optic tract, the optic radiation and the fornix, up to the parts they run to, 2 to 13 mm, and 10 mm
    of the optic nerves in front of the crossing;
  the two mammillary bodies, white and round like small peas (Gray 1918, 813); the toothed outer side of the dentate nucleus.
"""
import sys, time
import numpy as np
from scipy import ndimage as nd
import blocks as B
from blocks import blur, ease, melted, rope, rounded
from mesh import thin, used

sys.path.insert(0, f'{B.HERE}/..')
from shapes import smooth_path  # noqa: E402

t0 = time.time()
say = lambda *a: print(f'DEEP {time.time() - t0:5.1f} s', *a, flush=True)
h = .3
ONE = ('third-ventricle', 'fourth-ventricle', 'cerebral-aqueduct', 'pineal-gland', 'corpus-callosum', 'fornix', 'anterior-commissure', 'optic-chiasm')  # across the midline
PAIR = ('caudate-nucleus', 'putamen', 'globus-pallidus', 'nucleus-accumbens', 'claustrum', 'amygdala', 'basal-forebrain', 'thalamus', 'hypothalamus', 'subthalamic-nucleus', 'hippocampus', 'lateral-ventricle', 'optic-radiation', 'deep-cerebellar-nuclei')
THIN = ('fornix', 'caudate-nucleus', 'lateral-ventricle', 'optic-radiation', 'claustrum', 'optic-chiasm', 'fourth-ventricle')   # smoothed shape by shape, each at its own volume, so that thin ends do not melt away
SOFT = {'claustrum': .3, 'optic-radiation': .4, 'lateral-ventricle': .6, 'third-ventricle': .45, 'fornix': .4}
FINE = ('nucleus-accumbens', 'subthalamic-nucleus', 'pineal-gland', 'cerebral-aqueduct', 'deep-cerebellar-nuclei')
MORE = {'third-ventricle': ([0, 0, 0], [0, 0, 14]), 'fourth-ventricle': ([0, 0, 8], [0, 0, 0]), 'optic-chiasm': ([0, 36, 24], [0, 16, 8])}   # steps of room for what is added
out = {}


def keep(name, box, f, error, bend):
    hole = nd.label(f >= 0)[0]                                      # without bubbles inside
    f = np.where((f >= 0) & (hole != hole[0, 0, 0]), -.2, f)
    piece = nd.label(f < 0)[0]                                      # and without crumbs
    size = np.bincount(piece.ravel())
    f = np.where((f < 0) & (size[piece] < .02 * size[1:].max()), .2, f)
    v, t = B.surface(f)
    grad = np.stack([B.sample(f, v + d) - B.sample(f, v - d) for d in np.eye(3) * .8], 1)
    n = grad / np.linalg.norm(grad, axis=1, keepdims=True).clip(1e-9)
    v = ((v + box.lo) * box.h).astype(np.float32)
    t = thin(name, v, n, [t], np.zeros(len(v), bool), error, bend)[0]
    out[f'{name}.v'], out[f'{name}.f'], out[f'{name}.n'] = used(v, t, n)
    say(f'{name}: {(f < 0).sum() * box.h ** 3 / 1000:.2f} cm3 in {nd.label(f < 0)[1]}, {len(t)} triangles')


def true(box, shapes, soft, whole):
    """Some shapes smoothed together, and each by itself as well: there it keeps its volume, and loses only its own crumbs."""
    f = blur(box.load(shapes, whole=whole), soft, h)
    for s in shapes:
        a = box.load([s], whole=whole)
        piece = nd.label(a < 0)[0]
        size = np.bincount(piece.ravel())
        a = np.where((a < 0) & (size[piece] < .1 * size[1:].max()), .2, a).astype(np.float32)
        b = blur(a, soft, h)
        b -= np.partition(b.ravel(), (a < 0).sum())[(a < 0).sum()]
        f = np.minimum(f, b)
    return blur(f, .8 * soft, h)


# ---- the slit between the two thalami, with the bridge through it; it is hollow in the thalamus and full in the ventricle
ROOF = np.array([(-22, 1), (-18, 5), (-14.5, 6.6), (-10, 8.2), (-4, 9), (1, 8), (6, 4.8), (9.5, 1.4), (12, -2)])
FLOOR = np.array([(-17, 3.5), (-13, 3), (-10, -1), (-5, -3), (0, -2.5), (4, -.5), (10, -2)])    # a little under the upper edge of the atlas's ventricle


def slit(box):
    x, y, z = (box.axis(k) for k in range(3))
    gap = rounded(rounded(np.abs(x) - 1.45, np.abs(y + 3.5) - 13.5, 1.2), np.interp(y, *FLOOR.T).astype(np.float32) - z, 1.4)
    bridge = (np.sqrt(((y + 4.2) / 3.6) ** 2 + ((z - 4) / 2) ** 2) - 1) * 2.4 - .22 * np.square(x)     # a little wider at its two ends
    return rounded(gap, -bridge, .8), z - np.interp(y, *ROOF.T).astype(np.float32)


for key in ONE + PAIR:
    whole = key in ONE
    shapes = B.shapes_of(key)
    box = B.Box.of(shapes, h, 3, whole)
    box = B.Box(h, box.lo - MORE.get(key, [[0] * 3])[0], box.hi + MORE.get(key, [[0] * 3] * 2)[1])
    x, y, z = (box.axis(k) for k in range(3))
    if key == 'fourth-ventricle':                                   # with the canal
        f = melted(true(box, ['fourth_ventricle'], .45, True), rounded(B.channel(box)[1], -73.7 - z, .3), .8)
    elif key == 'cerebral-aqueduct':
        f = B.channel(box)[0]
    elif key in THIN:
        f = true(box, shapes, SOFT.get(key, .5), whole)
    else:
        f = box.load(shapes, whole=whole)
        if key == 'thalamus':                                       # without the clefts between its nuclei
            f = np.minimum(f, B.closing(f < 0, 1.4, h))
        f = blur(f, SOFT.get(key, .5), h)
    if key == 'third-ventricle':
        gap, top = slit(box)
        f = melted(blur(box.load(shapes, whole=True), .45, h), rounded(gap, top, .8), 1.)
        f = np.maximum(f, .25 - blur(box.load(B.shapes_of('fornix'), whole=True), .3, h))
    if key == 'thalamus':
        f = rounded(f, .15 - slit(box)[0], .5)
    both = lambda *ways: [np.array(w, float) * [s, 1, 1] for w in ways for s in (1, -1)]
    if key == 'fornix':                                             # to the hippocampus behind, to the mammillary bodies in front, where the second tract starts
        f = melted(f, rope(box, both([[13.6, 18.2, 4], [15.2, 19.4, 2], [16.6, 19.8, .2], [17.4, 19.6, -2.4]], [[11.4, 18, 5], [13.4, 19.6, 3], [15.4, 20.4, .8], [16.4, 20.4, -2]]), [.8, .9, .95, .8]), 1.2)
        f = melted(f, rope(box, both([[1.9, -16.9, 2], [2.6, -16.3, -1], [3.4, -16, -4], [3.9, -15.5, -7], [3.9, -14.7, -9], [3.2, -13.3, -12]]), 1.), .8)
        f = blur(melted(f, rope(box, both([[2.2, -9, -7.6], [2.4, -10.2, -10], [2.8, -12, -12.4]]), .8), .5), .25, h)
    if key == 'lateral-ventricle':                                  # the hind horn runs out thin; in the atlas it ends in a bead
        way = [[32, 30, -6], [28.6, 38, -8.4], [26.1, 44, -9.8], [23.9, 48, -10.8], [21.1, 52, -11.9], [19, 57.5, -13.6]]
        f = np.where(y > 38, rounded(f, rope(box, way, [9, 5, 3, 2.3, 1.7, .9]), .5), f)
    if key == 'optic-chiasm':
        f = melted(f, rope(box, both([[22.6, -3, -10], [22.9, -1, -10.3], [22.4, 1.6, -10.2]]), [1.2, 1.2, 1.1]), 1.)
        nerve = rope(box, both([[4.6, -32.6, -16.3], [6.1, -35.4, -17.1], [8, -39, -18], [9.6, -43, -18.7]]), 2.05)
        f = melted(f, rounded(nerve, -43.4 - y + .3 * (np.abs(x) - 9.6), .7), 1.8)
    if key == 'optic-radiation':                                    # a fan from the outer side of the lateral geniculate nucleus over the lower horn and the tail of the caudate
        fan = [[[23, a, -8.6], [26.5, .5 * (a + b) - .4, -7.4], [31, .25 * a + .75 * b, -6.9], [35, b, c + 1.7], [e, b, c - .6]] for a, b, c, e in zip(np.linspace(2.6, 7, 21), np.linspace(-.5, 14, 21), np.interp(np.linspace(-.5, 14, 21), (0, 4, 6, 10, 14), (-12.6, -10.5, -9.9, -8.4, -6.9)), np.linspace(38.3, 36, 21))]
        f = melted(f, blur(rope(box, fan, 1.), .5, h) - .1, 1.5)
    if key == 'deep-cerebellar-nuclei':
        g = np.stack(np.gradient(blur(f, .8, h), h))
        outer = ease((g[0] * .66 + g[2] * .75) / np.linalg.norm(g, axis=0).clip(1e-6), -.25, .35) * ease(x, 6.5, 9)
        f = blur(f + 1.05 * outer * (.5 + .5 * np.cos(2 * np.pi * (x * .75 - z * .66 + .5 * np.sin(y / 2.2)) / 2.5)) ** 3, .2, h)
    keep(key, box, f, .05 if key in FINE else .09 if (f < 0).sum() * h ** 3 < 2500 else .13, .05)

# the two mammillary bodies: a part of the hypothalamus, but white
b = B.Box(h, np.array([-1, -17, -19]) / h // 1, np.array([7, -8, -9]) / h // 1)
b = B.Box(h, b.lo.astype(int), b.hi.astype(int))
x, y, z = (b.axis(k) for k in range(3))
keep('mammillary-body', b, (np.sqrt((x - 2.9) ** 2 + (y + 12.2) ** 2 + (z + 13.9) ** 2) - 2.6).astype(np.float32), .03, .05)

# ---- the white middle of each half: what the folds leave, without what lies in it
for side in ('left', 'right'):
    z = np.load(f'{B.HERE}/tmp/folds-{side}.npz')
    box = B.Box(.5, z['lo'], z['lo'] + z['kind'].shape)
    f = B.distance((z['kind'] == 255) & ~nd.binary_dilation(z['deep'], iterations=1), .5) + .25
    f = blur(np.maximum(f, 1. - box.axis(0)), .7, .5)
    keep(f'{side}-white-matter', box, f, .55, .12)
    # the olfactory bulb and tract under the frontal lobe, on the membrane that closes their groove
    film = B.membrane(z['pial'].astype(np.float32), .5)[0]
    under = lambda x, y: (np.flatnonzero(film[int(x / .5 - box.lo[0]), int(y / .5 - box.lo[1])] < 0).min() + box.lo[2]) * .5
    way = smooth_path(np.array([[x, y, max(under(x - 1, y), under(x, y), under(x + 1, y)) - .3] for x, y in ((5.6, -57), (6.6, -52), (7.8, -46), (9, -40), (10.2, -34), (11.5, -30))]), 24)
    bulb = way[0] + [-.5, -5.2, -.6]
    cortex = ['lateral_olfactory_gyrus', 'piriform_region', 'anterior_olfactory_nucleus']       # the smell cortex that the tract runs to
    b = B.Box(h, np.floor((bulb - 9) / h).astype(int), np.array([33, -17, -3]) / h // 1)
    b = B.Box(h, b.lo, b.hi.astype(int))
    p = np.stack(np.meshgrid(*(b.axis(k).ravel() for k in range(3)), indexing='ij'), -1)
    f = (np.linalg.norm((p - bulb) / [2.35, 5.3, 1.25], axis=-1) - 1).astype(np.float32) * 1.25
    d = np.min([np.linalg.norm((p - c) / [1.35, 1, .8], axis=-1) - 1 for c in smooth_path(np.r_[(bulb + [0, 3, .2])[None], way], 60)], 0).astype(np.float32)
    f = melted(melted(f, d, 1.), blur(B.closing(b.load(cortex) < 0, 1.5, h), .7, h), 1.5)
    keep(f'{side}-olfactory-bulb', b, blur(f, .3, h), .08, .08)

# ---- the white stem of the cerebellum
z = np.load(f'{B.HERE}/tmp/folds-cerebellum.npz')
keep('cerebellar-peduncles', B.Box(float(z['h']), z['lo'], z['lo'] + z['kind'].shape), z['tree'].astype(np.float32), .13, .1)

# ---- pituitary
b = B.Box(.25, np.array([-9, -30, -34]) * 4, np.array([9, -8, -10]) * 4)
x, y, zz = (b.axis(k) for k in range(3))
f = (np.sqrt((x / 6.5) ** 2 + ((y + 23) / 4.6) ** 2 + ((zz + 28.6) / 2.5) ** 2) - 1) * 2.5
stalk = np.sqrt(x ** 2 + (y + 15.9 - .49 * (zz + 14.5)) ** 2) - 1.2 - .25 * np.clip(zz + 19, 0, 4)
keep('pituitary-gland', b, blur(melted(f, np.maximum(stalk, np.maximum(-28 - zz, zz + 14.5)), 1.2).astype(np.float32), .3, .25), .06, .1)
np.savez(f'{B.HERE}/tmp/deep.npz', one=[*ONE, 'cerebellar-peduncles', 'pituitary-gland'], pair=PAIR, own=['white-matter', 'olfactory-bulb'], **out)
say('written', sum(len(a) for k, a in out.items() if k.endswith('.f')), 'triangles')
