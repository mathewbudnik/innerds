"""Step 2 of the lungs: the room of each lobe and each segment, as blocks of signed distances.

    python3 models/inside/lungs/lobes.py [step in mm, .8]        writes tmp/room-<side>.npz

The lobes are those of the body map (models/body/organs/tmp/lungs.npz, read anew each time). Their coarse surface is
evened out, their fissures stay where they are, and the great vessels beside them (BodyParts3D) leave their print. Each lobe
is then divided: every point goes to the segment whose bronchus or artery is nearest, with a head start for some, so that
each segment has the share of its lobe that was measured in people.
"""
import sys
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from blocks import Box, TMP, HERE, blur, ease, far, fill, mix, soft
sys.path.insert(0, f'{HERE}/../../../tools')
import bp3d  # noqa: E402

LOBES = {'right': ['right-upper-lobe', 'right-middle-lobe', 'right-lower-lobe'], 'left': ['left-upper-lobe', 'left-lower-lobe']}
LOWER = ['superior', 'medial-basal', 'anterior-basal', 'lateral-basal', 'posterior-basal']
PARTS = {'right-upper-lobe': ['apical', 'posterior', 'anterior'], 'right-middle-lobe': ['lateral', 'medial'], 'right-lower-lobe': LOWER,
         'left-upper-lobe': ['apical', 'posterior', 'anterior', 'superior-lingular', 'inferior-lingular'], 'left-lower-lobe': LOWER}
SIZE = {'right-upper-lobe': [250, 248, 347], 'right-middle-lobe': [176, 187], 'right-lower-lobe': [257, 92, 233, 172, 235],
        'left-upper-lobe': [178, 178, 332, 178, 130], 'left-lower-lobe': [216, 242, 174, 243]}      # ml, from the sheets (R15); on the left the first two of the upper lobe halved, the medial with the anterior basal one
COARSE = 2.
PRESS = {'left': [('FJ1931', 12.5, 5), ('FJ3411', 12.5, 5), ('FJ3479', 5, 3)], 'right': [('FJ3416', 4.5, 3), ('FJ3645', 9.5, 3.5)]}      # aorta, its arch, left subclavian artery; azygos vein, upper hollow vein: half width, depth of the groove


def branches(side):
    """Points along the bronchi and arteries of each segment, leaving out what lies near the main and lobar bronchi."""
    z = np.load(f'{TMP}/pieces.npz')
    s = z['start']
    of = np.repeat(np.arange(len(s) - 1), np.diff(s))
    stem = cKDTree(z['p'][np.isin(z['shape'][of], ['FJ2539', 'FJ2450'])])
    ok = (z['side'][of] == side) & (z['tree'][of] != 'vein') & (z['seg'][of] != '')
    ok &= stem.query(z['p'])[0] > 10
    return z['p'][ok], z['seg'][of][ok]


def pressed(box, W, side):
    """The grooves that the great vessels leave on the inner side: soft channels in the surface along the line where each lies nearest. Not at the
    root, and not in the thin front border."""
    z, h = np.load(f'{TMP}/pieces.npz'), box.h
    p = z['p'][z['r'] > 3]
    root = cKDTree(p[box.at(W, p) > -2])
    out = np.zeros(box.n, np.float32)
    for shape, r, deep in PRESS[side]:
        v, f = bp3d.arrays(shape)
        v = np.asarray(v, float) * 1000
        lo, hi = (np.clip(((e - box.lo) / h).astype(int), 0, box.n) for e in (v.min(0) - 3 * r - 8, v.max(0) + 3 * r + 8))
        cut = tuple(slice(a, b) for a, b in zip(lo, hi))
        w, d = blur(W[cut], 1.5, h), blur(far(fill(box, v, np.asarray(f))[cut], h), 2, h)
        meet = blur(-sum(a * b for a, b in zip(np.gradient(w, h), np.gradient(d, h))), 2, h)      # only the side that looks at the vessel
        gap = np.where((np.abs(w) < 1) & (meet > .3), d, 40)
        gap = blur(nd.minimum_filter(gap, 2 * int((r + 4) / h) + 1), 4, h)   # how far it lies from the lung here
        e = d + w                                                            # as seen from the surface
        off = np.sqrt(np.maximum(e - gap, 0) * np.maximum(e + gap + 2 * r, 0))      # how far to the side of the line
        wide = .75 * r + 1
        print_ = np.exp(-(off / wide) ** 2) - .25 * np.exp(-((off - 1.9 * wide) / (.7 * wide)) ** 2)      # a channel between two low shoulders
        thick = blur(-nd.minimum_filter(w, 2 * int(5 / h) + 1), 2, h)
        print_ *= deep * ease(meet, -.1, .5) * ease(gap, 11, 6) * ease(thick, 3, 8)
        out[cut] = np.where(np.abs(print_) > np.abs(out[cut]), print_, out[cut])
    i = np.argwhere(np.abs(out) > .03)
    out[tuple(i.T)] *= ease(root.query(box.lo + i * h)[0], 9, 18)
    W = mix(W, blur(W, 1.6, h), ease(np.abs(W), 1.2, 2.6)) + blur(out, 2.6, h)      # the deeper layers without the steps of the grid, for the surface now comes to lie there
    return np.where(np.abs(W) < 2, W, far(W < 0, h))


def fair(D, here, size):
    """The distances to the branches, less a head start for each segment that gives it its share of the lobe."""
    d, w = D[:, here], np.zeros(len(D), np.float32)
    for i in range(200):
        have = np.bincount((d - w[:, None]).argmin(0), minlength=len(D)) / d.shape[1]
        w += (30 * .97 ** max(i - 50, 0) * (np.array(size) / sum(size) - have)).astype(np.float32)
    return D - w[:, None, None, None]


def rounded(D, here):
    """The same, once every lump that hangs on a segment by a neck, and lies against others with most of its surface, has gone to those."""
    who = np.where(here, D.argmin(0), -1)
    for j in range(len(D)):
        core, n = nd.label(nd.distance_transform_edt(who == j, sampling=COARSE) > 4)
        if n < 2:
            continue
        core = core[tuple(nd.distance_transform_edt(core == 0, return_indices=True)[1])] * (who == j)
        for k in set(range(1, n + 1)) - {np.bincount(core.ravel())[1:].argmax() + 1}:
            skin = nd.binary_dilation(core == k) & (core != k)
            if ((who[skin] >= 0) & (who[skin] != j)).sum() > 2 * (who[skin] == j).sum():
                print('   a lump of', round((core == k).sum() * COARSE ** 3 / 1000, 1), 'ml leaves piece', j, flush=True)
                D[j] += 40 * (core == k)
    return D


def main(h):
    z = np.load(f'{HERE}/../../body/organs/tmp/lungs.npz')
    for side, lobes in LOBES.items():
        v = np.concatenate([z[f'{k}|v'] for k in lobes])
        box = Box(v.min(0) - 7, v.max(0) + 7, h)
        inside = [fill(box, z[f'{k}|v'], z[f'{k}|f']) for k in lobes]
        d = np.stack([far(a, h) for a in inside])
        whole = far(d.min(0) < 1.2, h) + 1.2 < 0                             # the fissures and the grooves over them closed
        fat = nd.distance_transform_edt(~(nd.distance_transform_edt(whole, sampling=h) > 2.2), sampling=h) < 2.2
        foil = whole & ~fat
        foil &= nd.distance_transform_edt(~(foil & (nd.distance_transform_edt(~fat, sampling=h) > 3.5)), sampling=h) < 4.5      # the edge of a wedge is no foil
        deep = nd.distance_transform_edt(whole, sampling=h)
        middle = foil & (deep > nd.maximum_filter(deep, 3) - .4 * h)
        whole |= nd.distance_transform_edt(~middle, sampling=h) < 2.2        # a border thinner than 4 mm is made 4 mm thick: the lungs' own ends are not foil
        foil = nd.distance_transform_edt(~foil, sampling=h)
        whole |= (far(far(whole, h) < 9, h) < -9) & (foil < 6)               # and the dents behind its rim are filled
        near, even = soft(whole, 1.1, h), soft(whole, 3.2, h)
        near = mix(near, soft(whole, 1.5, h), 1 - ease(blur(foil, 1.5, h), 1, 3))      # its rim is round
        apart = np.abs(near.clip(-4, 4) - even.clip(-4, 4))
        W = mix(even.clip(-5, 5), near.clip(-5, 5), np.maximum(ease(blur(apart, 1.5, h), .8, 1.8), 1 - ease(foil, 3, 6)))      # evened out where that moves it little; thin edges stay
        W = pressed(box, np.where(np.abs(W) < 3, W, far(W < 0, h)), side)
        out = {'lo': box.lo, 'h': h, 'n': box.n, 'whole': W.astype(np.float16)}
        d = np.stack([blur(a, 1.2, h) for a in d])
        small = Box(box.lo, box.lo + np.array(box.n) * h, COARSE)
        spots = np.stack(np.meshgrid(*[small.axis(k).ravel() for k in range(3)], indexing='ij'), -1)
        p, seg = branches(side)
        report = []
        for i, k in enumerate(lobes):
            other = np.min(np.delete(d, i, 0), 0)
            phi = (d[i] - other) / 2
            out[k] = phi.astype(np.float16)
            own = np.maximum(W, phi) < 0
            grid = np.stack(np.meshgrid(*[small.axis(a).ravel() for a in range(3)], indexing='ij'), -1)
            mine = box.at(np.maximum(W, phi), p) < 3
            D = []
            for name in PARTS[k]:
                q = p[mine & (seg == name)]
                D.append(cKDTree(q).query(grid.reshape(-1, 3), workers=3)[0].reshape(small.n).astype(np.float32))
            joint = k == 'left-lower-lobe'                                   # there the medial and the anterior basal hang on one shared branch: one room
            if joint:
                D[1:3] = [np.minimum(*D[1:3])]
            here = small.like(np.maximum(W, phi), box) < 0
            D = fair(np.stack([blur(a, 3.5, COARSE) for a in D]), here, SIZE[k])      # evens out the faces between them
            D = fair(np.stack([blur(a, 3.5, COARSE) for a in rounded(D, here)]), here, SIZE[k])
            if joint:                                                        # parted by an upright plane from front to back: the medial one lies on the inner side, as large a part as on the right
                x = small.axis(0) - np.quantile(np.broadcast_to(small.axis(0), small.n)[here & (D.argmin(0) == 1)], 92 / (92 + 233))
                D = np.stack([D[0], D[1] + x.clip(0), D[1] + (-x).clip(0), *D[2:]])
            for _ in range(2):                                               # crumbs go to the neighbor
                who = np.where(here, D.argmin(0), -1)
                for j in range(len(D)):
                    part, n = nd.label(who == j)
                    if n > 1:
                        D[j] += 40 * nd.binary_dilation((part > 0) & (part != np.bincount(part.ravel())[1:].argmax() + 1))
            who = np.argmin([box.like(a, small) for a in D], 0)
            for j, name in enumerate(PARTS[k]):
                part, n = nd.label(own & (who == j))
                size = np.bincount(part.ravel())[1:]
                report.append((k, name, round(float(size.sum() * h ** 3 / 1e6), 3), n, [int(x) for x in np.sort(size)[::-1][1:4]]))
            out[f'{k}|D'] = D.astype(np.float16)
        out['small'] = np.r_[small.lo, small.h, small.n]
        np.savez_compressed(f'{TMP}/room-{side}.npz', **out)
        print(side, box.n, 'liters', round(float((W < 0).sum() * h ** 3 / 1e6), 3), 'before', round(float(np.any(inside, 0).sum() * h ** 3 / 1e6), 3), flush=True)
        for r in report:
            print('  ', *r)


if __name__ == '__main__':
    main(float(sys.argv[1]) if len(sys.argv) > 1 else .8)
