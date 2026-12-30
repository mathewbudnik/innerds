"""The cerebellum: the atlas's lobules and furrows, its white tree with the three pairs of stalks, and the fine leaves it lacks.

    python3 models/inside/brain/cerebellum.py        reads tmp/vox, writes tmp/folds-cerebellum.npz (as folds.py does)

A real leaf is 0.9 mm wide and runs mostly from side to side (PMC9470778, Fig. 1 caption; PMC7431020, Results). In the
photographs one can count lines about 2 mm apart, hair-thin between flat leaves, and that is what is made here, by rule: sheets
that fan out from a line between the roots of the two middle peduncles, evened out to one width (Swift-Hohenberg), which makes
them fork and end as real ones do. They go into the picture (paint.py). Only the furrows between the lobules are cut into the
shape: where the atlas has a notch, 3 mm deep, and by rule two more on the underside, where the atlas is bare.
"""
import time
import numpy as np
import scipy.fft as fft
from scipy import ndimage as nd
import blocks as B
import leaves
from blocks import blur, closing, distance, ease, rounded

t0 = time.time()
say = lambda *a: print(f'CEREBELLUM {time.time() - t0:5.1f} s', *a, flush=True)
h, WIDE = .4, 2.05                          # mm: a step, from leaf to leaf
KEYS = ['left-cerebellar-hemisphere', 'vermis', 'right-cerebellar-hemisphere']
STALKS = [s for s in B.shapes_of('cerebellar-peduncles') if s != 'white_matter_of_hindbrain']
coarse = B.Box(.5, np.round(np.array([-60, -6, -78]) / .5).astype(int), np.round(np.array([60, 66, -2]) / .5).astype(int))
box = B.Box(h, np.round(np.array([-58, -3, -76]) / h).astype(int), np.round(np.array([58, 64, -4]) / h).astype(int))
at = np.stack(np.meshgrid(*(((np.arange(n) + l) * h / .5 - c) for n, l, c in zip(box.n, box.lo, coarse.lo)), indexing='ij')).astype(np.float32)
shape = lambda shapes, soft=.4: nd.map_coordinates(blur(coarse.load(shapes, whole=True), soft, .5), at, order=1)

# the two halves of the atlas are mirror copies: push the whole about by up to 1.5 mm so that they are not
rng = np.random.default_rng(5)
for k in range(3):
    a = nd.gaussian_filter(rng.standard_normal([n // 25 + 5 for n in box.n]), 1.3, mode='wrap')
    at[k] += (nd.zoom(a / a.std(), [n / m for n, m in zip(box.n, a.shape)], order=1)[:box.n[0], :box.n[1], :box.n[2]] * .55 / .5 * ease(box.axis(1), 14, 34)).astype(np.float32)
gray = shape(B.shapes_of('cerebellar-hemisphere'))
x = (at[0] + coarse.lo[0]) * .5
at[0] = np.where(np.abs(x) < 2, np.where(x < 0, -2, 2), x) / .5 - coarse.lo[0]    # the atlas's halves of the vermis and the white do not quite meet: along the middle, what lies 2 mm beside it
vermis, nuclei = (shape(B.shapes_of(k)) for k in ('vermis', 'deep-cerebellar-nuclei'))
white, stalk = shape(['white_matter_of_hindbrain'], .3), shape(STALKS)
x, y, z = (box.axis(k) for k in range(3))
body = np.min([gray, vermis, white, nuclei, stalk], 0)
front = ease(-y, -18, -8)                                           # the small hollows beside the middle peduncles: filled
crest = ease(-np.abs(x), -17, -9) * ease(z, -40, -34) * ease(-z, 15, 20) * ease(y, 33, 38)     # and the pit that the atlas has behind the top of the vermis
full = blur(np.min([body, closing(body < 0, 2.2, h), closing(body < 0, 3.8, h) + 4 * (1 - front), closing(body < 0, 8., h) + 40 * (1 - crest)], 0), .6, h)
side = np.abs(x)
full = blur(rounded(full, np.minimum(np.minimum(1.2 - side, vermis - .4), (-46 - z) * .6), 1.), .35, h)     # below the vermis the two halves do not touch: a cleft leads up to it
fan, r = (a.astype(np.float32) for a in leaves.fan(x, y, z))
a = nd.gaussian_filter(rng.standard_normal([n // 12 + 5 for n in box.n]), 1.2, mode='wrap')
wander = nd.zoom(a / a.std(), [n / m for n, m in zip(box.n, a.shape)], order=1)[:box.n[0], :box.n[1], :box.n[2]].astype(np.float32)
fan = fan + .035 * wander


flat = blur(full, .5, h)


def feet(where, times=3):
    """For points in the block, in steps: the nearest place on the outside, and the way out there."""
    foot = np.stack(where).astype(np.float32)
    for _ in range(times):
        g = np.stack([B.sample(flat, foot.T + d) - B.sample(flat, foot.T - d) for d in np.eye(3)]) / (2 * h)
        foot -= B.sample(flat, foot.T) * g / (g ** 2).sum(0).clip(.3) / h
    return foot, g / np.linalg.norm(g, axis=0).clip(.1)


def middle(gap):
    """Of a gap that is wide, only the middle."""
    much = blur(gap.astype(np.float32), 2.5, h)
    return gap & (np.abs(fan - blur(np.where(gap, fan, 0).astype(np.float32), 2.5, h) / much.clip(1e-3)) * r < .5)


# ---- the furrows between the lobules: under every notch of the atlas's surface, and two of ours on the underside
band = np.nonzero(np.abs(full) < 4.4)
foot, up = feet(band)
at_foot = lambda a: B.sample(np.broadcast_to(a, box.n).astype(np.float32), foot.T)
far_back = (foot[1] + box.lo[1]) * h > 14
notch, ours = np.zeros(box.n, bool), np.zeros(box.n, bool)
notch[band] = (B.sample(blur(body, .3, h), (foot - .55 / h * up).T) > .02) & (full[band] < -.3) & (full[band] > -3) & far_back
out = at_foot(side)
for a in (-64, -93):
    ours[band] |= (np.abs(at_foot(fan) - np.radians(a)) * at_foot(r) < .4) & (full[band] < -.3) & (full[band] > -3 * ease(out, 11, 20) * ease(-out, -44, -36)) & (up[2] < 0) & far_back
air = middle(notch) | middle((body > .05) & (full < -.45) & (y > 12)) | ours
air &= (full > -1.5 - 2.5 * ease(side, 8, 11)) & (crest < .3)        # beside the vermis only a shallow line
air = closing(air, 3., h) < 0
piece = nd.label(air)[0]
air &= np.bincount(piece.ravel())[piece] * h ** 3 > 25
furrow = blur(distance(air, h), .5, h)
runs = ease(blur(air.astype(np.float32), 1.6, h) / blur((full < -.3).astype(np.float32), 1.6, h).clip(.1), .1, .26)     # toward its ends a furrow gets shallow
pial = blur(rounded(full, .25 - furrow - 1.3 * (1 - runs), 1.), .3, h)
piece = nd.label(pial < 0)[0]
main = np.bincount(piece.ravel())[1:].argmax() + 1
pial[(piece != main) & (pial < 0)] = .2
hole = nd.label(pial >= 0)[0]
pial[(hole != hole[0, 0, 0]) & (pial >= 0)] = -.2
inside = pial < 0
say('body', round(inside.sum() * h ** 3 / 1000), 'cm3, furrows', round(air.sum() * h ** 3 / 1000, 1))

# ---- leaves
turns = 2 * np.pi * 40 / WIDE
level = np.log2(40 / r.clip(2.5)) + .22 * wander
low = np.floor(level)
wave = lambda n: np.cos(fan * np.round(turns / 2 ** n))
t = ease(level - low, .35, .65)
u = ((1 - t) * wave(low) + t * wave(low + 1)).astype(np.float32)
near = ease(-np.abs(full), -4.4, -3.)
k2 = sum(np.square(f.reshape([-1 if i == k else 1 for i in range(3)])) for k, f in enumerate((fft.fftfreq(box.n[0], h), fft.fftfreq(box.n[1], h), fft.rfftfreq(box.n[2], h)))).astype(np.float32) * (2 * np.pi) ** 2
pull = 1 / (1 + 3.6 * (k2 / (2 * np.pi / WIDE) ** 2 - 1) ** 2)
run = leaves.along(((np.stack(band, 1) + box.lo) * h).astype(np.float32), up.T).T.astype(np.float32)
run = np.stack([blur(np.bincount(np.ravel_multi_index(band, box.n), weights=r_, minlength=np.prod(box.n)).reshape(box.n).astype(np.float32), 1.6, h)[band] for r_ in run])
run *= 1.6 / h / np.linalg.norm(run, axis=0).clip(1e-6)
for i in range(61):
    if i % 3 == 0:                                                   # the same all the way down, so that every leaf stands upright on the surface; and drawn out along the leaves, so that they do not break up
        now = sum(w * nd.map_coordinates(u, foot + t_ * run, order=1) for w, t_ in ((.25, -1), (.5, 0), (.25, 1)))
        u[:] = 0
        u[band] = now
        u *= near
    u = fft.irfftn(fft.rfftn(u + 1.2 * (.35 * u - u ** 3), workers=6) * pull, s=u.shape, workers=6).astype(np.float32)
much = np.sqrt(2 * blur(u * u, 1.6, h))
u /= 1.1 * np.maximum(much, .85 * np.median(much[np.abs(full) < .5]))        # where the leaves are at odds, the lines between them fade
band = np.nonzero(np.abs(pial) < 1.4)
now = nd.map_coordinates(u, feet(band, 6)[0], order=3).astype(np.float32)                         # the sides of a furrow go with the leaf at its edge
u[:] = 0
u[band] = now
say('leaves')

# ---- parts: the two hemispheres, the vermis, the white stem
name = np.where((gray > vermis) & (side < 9), 2, np.where(x > 0, 1, 3)).astype(np.uint8)
votes = [blur((name == k).astype(np.float32), 1., h) for k in (1, 2, 3)]
name = (np.argmax(votes, 0) + 1).astype(np.uint8)
depth = nd.distance_transform_edt(inside, sampling=h).astype(np.float32)
sheets = ((1 - t) * wave(low + 2) + t * wave(low + 3)) > .82         # white sheets under every fourth leaf, which join toward the middle: what one sees where the gray is cut
pale = blur(np.maximum(np.where(sheets & (white < 9), np.clip(depth - 1.7, -2, .8), -2), np.minimum(np.clip(depth - 1.6, -2, 2), np.clip(-white + .6, -2, 2))), .3, h)
thick = nd.distance_transform_edt(white < 0, sampling=h)
core = nd.distance_transform_edt(~(thick > 2.6), sampling=h) - 2.6 < 0
kind = np.where(~inside, 0, np.where(core | (nuclei < .3) | (stalk < .2), 255, np.where(pale > 0, name + 100, name))).astype(np.uint8)
crumb = nd.label(kind == 255)[0]
size = np.bincount(crumb.ravel())
lost = (kind == 255) & (size[crumb] < .1 * size[1:].max())           # what hangs together with the core or a stalk stays, crumbs do not
kind[lost] = (name + 100)[lost]
# the white part itself: the whole tree of the atlas, thin sheets and all, one piece across the midline, never closer than 0.6 mm to the outside of the gray
tree = np.minimum(white, stalk)
tree = np.minimum(tree, np.minimum(closing(tree < 0, .9, h), np.maximum(closing(tree < 0, 2.4, h), side - 3)))
leafy = blur((np.minimum(gray, vermis) < np.minimum(white, stalk) + .3).astype(np.float32), .6, h)
tree = np.where(leafy > .5, rounded(tree, pial + .6, .4), tree)
tree = blur(np.minimum(tree, distance(kind == 255, h) - .35), .35, h)
say({k: round(((kind == i + 1) | (kind == i + 101)).sum() * h ** 3 / 1000, 1) for i, k in enumerate(KEYS)}, 'hollow', round((kind == 255).sum() * h ** 3 / 1000, 1), 'tree', round((tree < 0).sum() * h ** 3 / 1000, 1), 'cm3 in', nd.label(tree < 0)[1])
np.savez(f'{B.HERE}/tmp/folds-cerebellum.npz', kind=kind, pial=pial.astype(np.float16), cover=full.astype(np.float16), leaf=u.astype(np.float16), tree=tree.astype(np.float16), keys=KEYS, lo=box.lo, h=h)
say('written')
