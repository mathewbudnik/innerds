"""The brain stem: the atlas's pieces as one smooth body, told apart inside, with real hollows where nuclei and fluid lie.

    python3 models/inside/brain/stem.py        reads tmp/vox and tmp/folds-cerebellum.npz, writes tmp/folds-stem.npz (as folds.py does)

Ours, by eye after look.md: the shallow groove for the basilar artery down the pons (Gray 1918, 785), 4 mm more of the
medulla below, which the atlas cuts short (30 mm long: Gray 1918, 767), and the cross-shaped groove that parts the four bumps
on the back of the midbrain (Gray 1918, 805): the atlas tells the two pairs apart, but its surface runs straight across. Where the
pons goes on into the thickest stalk of the cerebellum, the atlas has a sharp crease, and here a soft one.
"""
import numpy as np
from scipy import ndimage as nd
import blocks as B
from blocks import blur, closing, distance, ease, melted, rounded

h = .3
ONE, PAIR = ('midbrain', 'colliculi', 'pons', 'medulla'), ('cerebral-peduncle', 'substantia-nigra', 'red-nucleus', 'inferior-olive')
KEYS = [*ONE, *(f'{s}-{k}' for k in PAIR for s in ('left', 'right'))]
box = B.Box.of(B.shapes_of(*ONE, *PAIR), h, 4, True)
low = 20                                                        # steps more below
box = B.Box(h, box.lo - [14, 0, low], box.hi + [14, 0, 0])
x, y, z = (box.axis(k) for k in range(3))


def load(*parts):
    """With the end of the medulla drawn out downward."""
    a = box.load(B.shapes_of(*parts), whole=True)
    k = int(round(-69.6 / h - box.lo[2]))
    a[:, :, :k] = a[:, :, k:k + 1]
    return a


shapes = {k: load(k) for k in (*ONE, *PAIR)}
fluid = np.minimum(box.load(['fourth_ventricle'], whole=True), np.minimum(*B.channel(box)))
body = np.min(list(shapes.values()), 0)
body = np.minimum(body, closing(body < 0, 1.6, h))
body = blur(body, .55, h)
body += .9 * np.exp(-(x / 2.3) ** 2) * ease(-y, 2, 7) * ease(-np.abs(z + 35), -14, -10)      # groove for the basilar artery
body += .7 * np.exp(-(x / .8) ** 2) * ease(-y, -3, 0) * ease(-z, 50, 53)                      # and down the front of the medulla
back = ease(y, 10.5, 12.5)
body += 1.4 * np.maximum(np.exp(-((z + 13.2 + .06 * np.abs(x)) / 1.25) ** 2) * ease(-np.abs(x), -9.5, -6.5), np.exp(-(x / 1.) ** 2) * ease(-np.abs(z + 13.4), -8.5, -6)) * back   # the cross between the colliculi
body = rounded(body, .1 - fluid, .4)
body = rounded(body, -73.6 - z, .5)
z2 = np.load(f'{B.HERE}/tmp/folds-cerebellum.npz')                # the crease beside the cerebellum
other = nd.map_coordinates(np.minimum(z2['pial'], z2['tree']).astype(np.float32), [a * h / z2['h'] - lo for a, lo in zip(np.meshgrid(*(np.arange(n) + l for n, l in zip(box.n, box.lo)), indexing='ij'), z2['lo'])], order=1, cval=9.)
whole = np.minimum(body, other)
filled = closing(whole < 0, 4., h)
crease = (whole - filled > .3) & (np.abs(x) > 12) & (z > -48) & (z < -26) & (y > -1) & (y < 13)
body = np.minimum(body, blur(np.max([filled + .05, distance(crease, h) - 1.5, -1.5 - blur(other, 1.5, h), distance(body < 0, h) - 6], 0), .7, h))
body = blur(body, .3, h)
piece = nd.label(body < 0)[0]
main = np.bincount(piece.ravel())[1:].argmax() + 1
body[(piece != main) & (body < 0)] = .2
name = np.zeros(box.n, np.uint8)
best = np.full(box.n, 99., np.float32)
for i, key in enumerate(KEYS):
    part = key.split('-', 1)[1] if key.startswith(('left-', 'right-')) else key
    a = blur(shapes[part], .35, h)
    if part in ('substantia-nigra', 'red-nucleus', 'inferior-olive'):
        a = np.where(a < 0, a - 50, 99)                             # they lie inside other pieces, which are not hollow in the atlas
    a = np.where((x > 0) == key.startswith('left-'), a, 99) if part != key else a
    mine = a < best
    best = np.where(mine, a, best)
    name[mine] = i + 1
votes = np.zeros(box.n, np.float32)
for i in range(1, len(KEYS) + 1):                                   # slivers and frayed borders: the majority around decides
    a = blur((name == i).astype(np.float32), .4, h)
    mine = a > votes
    votes[mine], best[mine] = a[mine], i
kind = np.where(body < 0, best, 0).astype(np.uint8)
print('STEM', {k: round((kind == i + 1).sum() * h ** 3 / 1000, 2) for i, k in enumerate(KEYS)}, 'cm3', flush=True)
np.savez(f'{B.HERE}/tmp/folds-stem.npz', kind=kind, pial=body.astype(np.float16), cover=body.astype(np.float16), line=np.zeros(box.n, np.float16), keys=KEYS, lo=box.lo, h=h)
