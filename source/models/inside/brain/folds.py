"""Step 2 of the brain: the folds of one half of the cerebrum.

    python3 models/inside/brain/folds.py left|right        reads tmp/vox, writes tmp/folds-<side>.npz

In the atlas most grooves are shut: the gray of two folds runs together. Its white matter does have every valley. So the
grooves are opened again where a point of the gray is as far from the white on one side as on the other: 1.3 to 1.5 mm
wide (Results, Sulcal Width: PMC6240579), narrower and shallower where the valley under them runs out. The crowns get the
height of a smooth cover over the whole, with rounded shoulders, so that they are full instead of beaded.

Both halves are worked on as if they were the left one. The atlas's halves are mirror copies, which no two halves are in
life: the right one is pushed about by up to a few mm, and in both the shallow grooves are let run out in different places.
That is a rule of ours (a soft random field), not a measurement.
"""
import sys, time
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree
import blocks as B
from blocks import blur, closing, ease, rounded

side = sys.argv[1]
t0 = time.time()
say = lambda *a: print(f'FOLDS {side} {time.time() - t0:5.1f} s', *a, flush=True)
H = .5
CORTEX = [k for k, g in B.GROUP.items() if g in ('Frontal lobe', 'Parietal lobe', 'Temporal lobe', 'Occipital lobe', 'Hidden cortex') and k not in ('hippocampus', 'olfactory-bulb')]
STEM = ('midbrain', 'colliculi', 'substantia-nigra', 'red-nucleus', 'cerebral-peduncle', 'pons', 'medulla', 'inferior-olive', 'cerebellar-hemisphere', 'vermis', 'deep-cerebellar-nuclei', 'cerebellar-peduncles', 'fourth-ventricle', 'cerebral-aqueduct', 'olfactory-bulb', 'optic-chiasm')
DEEP = [k for k in B.GROUP if k not in CORTEX and k not in STEM and k != 'white-matter']

GROOVE = 1.44       # mm wide
SHOULDER = 3.3      # mm, how the crowns bend down into the grooves
OPENS = (46, 92)    # degrees between the ways to the two banks: below the first no groove, above the second a full one
APART = (3.4, 6.5)  # and mm between the two banks, in the same way
SHIFT = 24          # degrees by which the first two wander from place to place
PUSH = 3.8 if side == 'right' else 0.  # mm
THICKEST = 5.6      # mm from the outside to the white of the atlas, where two folds stand far apart
BARK = (3.1, 2.4)   # mm of gray on the crowns and at the floor of the grooves: 1.8 to 4.5 in life (PMC7159250)
CORE = 4.2          # mm: white that is thinner than twice this belongs to a fold, the rest to the middle
FLOOR = 1.7         # and mm of white that every fold keeps under its gray
FLAP = 2.2          # mm: what is thinner than twice this at the border of a fold goes to the neighbor
GAP = .3            # mm from the middle plane to each half

box = B.Box.of([s for s in B.KEY if B.KEY[s] not in STEM], H, 7)
gray, white, deep = box.load(B.shapes_of(*CORTEX)), box.load(B.shapes_of('white-matter')), box.load(B.shapes_of(*DEEP))
name = np.zeros(box.n, np.uint8)
best = np.full(box.n, 9., np.float32)     # to the nearest fold of the atlas
second = np.full(box.n, 9., np.float32)
for i, key in enumerate(CORTEX):
    a = box.load(B.shapes_of(key))
    mine = a < best
    second = np.where(mine, best, np.minimum(second, a))
    best = np.where(mine, a, best)
    name[mine & (a < 0)] = i + 1

rng = np.random.default_rng({'left': 11, 'right': 12}[side])


def field(over):
    """Soft noise that changes over so many mm: about -1 to 1, on a coarse block, and how to look it up."""
    step = max(int(over / H / 2.5), 2)
    n = [int(np.ceil(k / step)) + 3 for k in box.n]
    a = nd.gaussian_filter(rng.standard_normal(n), over / (step * H), mode='wrap')
    a = (a / a.std() / 1.6).clip(-1.2, 1.2).astype(np.float32)
    return lambda p: nd.map_coordinates(a, [q / step + 1 for q in p], order=1)


if PUSH:
    far_in = nd.zoom(ease(nd.distance_transform_edt(deep[::4, ::4, ::4] > 0, sampling=4 * H), 3, 24).astype(np.float32), 1, order=1)
    here = np.meshgrid(*(np.arange(k, dtype=np.float32) for k in box.n), indexing='ij')
    much = nd.map_coordinates(far_in, [q / 4 for q in here], order=1) * ease(box.axis(0), 2, 16) * PUSH / H
    there = [q + much * field(15.)(here) for q in here]
    pushed = lambda a, order=1: nd.map_coordinates(a, there, order=order, mode='nearest')
    gray, white, deep, best, second, name = pushed(gray), pushed(white), pushed(deep), pushed(best), pushed(second), pushed(name, 0)
    del here, there, much
    say('pushed about')
solid = np.minimum(np.minimum(gray, white), deep) < 0
cover = blur(closing(solid, 4., H), 2., H)
say('cover over', [int(k) for k in box.n])

# ---- the middle of every groove
inner = np.minimum(white, deep) < 0
d, foot = nd.distance_transform_edt(~inner, sampling=H, return_indices=True)
d = d.astype(np.float32)
place, count = B.feet_apart(d, foot.astype(np.int16), H, np.cos(np.radians(OPENS[0] - SHIFT)), 1.5, 14.)
place = np.concatenate([place[i, :n] for i, n in enumerate(count)])
wander = SHIFT * field(6.)(place[:, :3].T)
half = GROOVE / 2 * ease(np.degrees(np.arccos(place[:, 3].clip(-1, 1))) + wander, *OPENS) * ease(place[:, 4], *APART)
place, half = place[half > .02], half[half > .02]
between = B.sample(second - best, place[:, :3]) < 1.2
half[between] = half[between].clip(.45 * GROOVE)                 # between two folds that come apart a groove has no bridges
half -= .55 * (1 - ease(half, .12, .5))                           # elsewhere it runs out quickly: no long clefts that are neither open nor shut
say(len(place), 'points in the middle of grooves')
near = np.argwhere((cover < 1.5) & (d > .9))
far = SHOULDER + 1.2
way, who = cKDTree(place[:, :3]).query(near, k=4, distance_upper_bound=far / H, workers=6)
found = np.isfinite(way)
groove = np.full(box.n, far, np.float32)
groove[tuple(near.T)] = np.where(found, way * H - np.append(half, 0)[np.where(found, who, len(half))], far).min(1)
del foot, way, who, near
pial = rounded(cover, -groove, SHOULDER)
pial = rounded(pial, d - THICKEST, 1.5)
pial = rounded(pial, GAP - box.axis(0), 1.8)
uneven = lambda over: nd.zoom(field(over)(np.meshgrid(*(np.arange(0, k + 4, 4, dtype=np.float32) for k in box.n), indexing='ij')), 4, order=1)[:box.n[0], :box.n[1], :box.n[2]]
pial += .24 * uneven(5.) * ease(cover, -5, -1.5)  # crowns in life are not as smooth as a ball
pial = blur(np.clip(pial, -6, 6), .5, H)
piece, n = nd.label(pial < 0)
main = np.bincount(piece.ravel())[1:].argmax() + 1
pial[(piece != main) & (pial < 0)] = .3
hole = nd.label(pial >= 0)[0]
pial[(hole != hole[0, 0, 0]) & (pial >= 0)] = -.3  # bubbles that lead nowhere
inside = pial < 0
say('outside', round(inside.sum() * H ** 3 / 1000), 'cm3')

# ---- which fold each point belongs to: the nearest one on a way inside the brain, so that no groove is crossed
sure = (name > 0) & inside & (second > 1.9)
label = np.where(sure, name, 0).astype(np.uint8)
reach = np.where(sure, 0, 1e6).astype(np.float32)
r = B.spread(inside, label, reach, 12)
votes, most = np.zeros(box.n, np.float32), np.zeros(box.n, np.uint8)
for i in range(1, len(CORTEX) + 1):       # crumbs and frayed borders: the majority around decides
    a = blur((label == i).astype(np.float32), 1.8, H)
    mine = a > votes
    votes[mine], most[mine] = a[mine], i
label = np.where(inside, most, 0).astype(np.uint8)
inner, top = (CORTEX.index(k) + 1 for k in ('precuneus', 'superior-parietal-lobule'))    # the precuneus is a fold of the inner face; in the atlas it takes in 11 mm of the top
label[(label == inner) & (box.axis(0) > 4.5 + .6 * np.clip(-cover, 0, 11) + 1.3 * np.clip(45 - box.axis(2), 0, None))] = top
isle = label == CORTEX.index('insula') + 1
tail = isle & (box.axis(2) < -13)                                # a thin tail of the insula goes to its neighbors
near = nd.distance_transform_edt(~((label > 0) & ~isle), return_distances=False, return_indices=True)
label[tail] = label[tuple(near[:, tail])]
skin = inside & nd.binary_dilation(~inside, iterations=2)
for step in range(2):
    for i, at in enumerate(nd.find_objects(label), 1):
        at = tuple(slice(max(c.start - 8, 0), c.stop + 8) for c in at)
        mine = label[at] == i
        if step == 0:                                              # every fold in one piece, without flaps and tails
            solid = mine & (nd.distance_transform_edt(~(inside[at] & ~mine), sampling=H) > FLAP)
            piece = nd.label(mine & (nd.distance_transform_edt(~solid, sampling=H) < FLAP + .2))[0]
            label[at][mine & (piece != np.bincount(piece.ravel())[1:].argmax() + 1)] = 0
        else:                                                       # and showing outside in one patch: what it has elsewhere at the floor of a groove goes to the fold around it, 2.5 mm deep
            piece = nd.label(mine & skin[at], np.ones((3, 3, 3)))[0]
            size = np.bincount(piece.ravel())
            label[at][mine & (nd.distance_transform_edt(~((piece > 0) & (size[piece] < .25 * size[1:].max())), sampling=H) < 2.5)] = 0
    r += B.spread(inside, label, np.where(label > 0, 0, 1e6).astype(np.float32), 24)
label[~inside] = 0
del votes, most, reach
say('folds told apart, rounds', r, 'left over', (inside & (label == 0)).sum())

# ---- gray and white
depth = nd.distance_transform_edt(inside, sampling=H).astype(np.float32) - H / 2
depth = np.where(depth < 1.2, np.maximum(-pial, .01), depth)
low = np.maximum(-blur(np.clip(cover, -12, 3), .5, H), 0)     # how far under the cover
bark = BARK[0] + (BARK[1] - BARK[0]) * ease(low, 4, 11)
pale = blur(np.clip(depth - bark, -3, 3), .45, H)              # > 0: white
pale = np.maximum(pale, np.minimum(-deep, 1.))
isle = nd.label(pale > 0)[0]
size = np.bincount(isle.ravel())
pale[(size[isle] < 400) & (pale > 0)] = -.1
thick = nd.distance_transform_edt(pale > 0, sampling=H)
core = blur((nd.distance_transform_edt(~(thick > CORE), sampling=H) - CORE).astype(np.float32), 1.2, H)  # < 0 in the middle
kind = np.where(~inside, 0, np.where(core < -FLOOR, 255, np.where(pale > 0, label + 100, label))).astype(np.uint8)
kind[inside & (deep < np.minimum(best, np.where(box.axis(0) < 12, 4, .6)))] = 255    # beside the deep parts there is no gray; toward the midplane the atlas has gaps there
say('white', round((kind > 100).sum() * H ** 3 / 1000), 'of which in the middle', round((kind == 255).sum() * H ** 3 / 1000), 'cm3')
np.savez(f'{B.HERE}/tmp/folds-{side}.npz', kind=kind, pial=pial.astype(np.float16), cover=cover.astype(np.float16), deep=(deep < 0), keys=CORTEX, lo=box.lo, h=H)
say('written')
