"""The frayed ends of the short thumb muscles: each strip ends in one line and dips into the near bone of the thumb there; the
sesamoid bone lies covered in the deep strip. Run after models/body/muscle-mends/ends.py, on the shapes as the map shows them (now).
    python3 models/body/last-mends/leftovers/thumb.py <out.npz>"""
import sys
sys.path[:0] = ['models/body/muscle-mends', 'models/body/last-mends/leftovers']
import kit as K, numpy as np
from tendons import seated

TIP = np.array([308., -155., 762.])
new = {}
for side in ('left',):  # the hands are mirror images: the right one takes the same strips
    S = K.Side(side)
    bones = [S.solid(b, .6) for b in ('proximal-phalanx-of-{s}-thumb', '{s}-first-metacarpal-bone')]
    seed = S.solid('{s}-hand-sesamoids', .5)
    for ids, back in ((('FJ1469M', 'FJ1469'), 3.), (('FJ1514M', 'FJ1514'), 2.5), (('FJ1483M', 'FJ1483'), 2.5)):
        v0, f0 = K.weld(*S.shape(*ids))
        near = np.linalg.norm(v0 - TIP, axis=1)
        axis = K.unit(v0[near < 5].mean(0) - v0[(near > 14) & (near < 20)].mean(0))
        end = (v0[near < 14] @ axis).max() - back
        line = lambda p: np.where(np.linalg.norm(p - TIP, axis=1) < 25, end - p @ axis, 99.)
        v, f = seated(v0, f0, bones, line, .6, .9, .5, reach=6., down=8., soft=1.2, smooth=3)
        for _ in range(4):  # over the sesamoid
            d, way = seed(v)
            out = (K.normals(v, f) * way).sum(1) > .3
            v = v + way * np.where(out & (d > -4), (.45 - d).clip(0, 1.5), 0)[:, None]
            v = K.taubin(v, f, 2, (d < 2.5) * .6)
        some = lambda v, f: K.compact(v, f[(np.linalg.norm(v - TIP, axis=1) < 25)[f].any(1)])
        print(side, ids[0], len(f0), '->', len(f), 'triangles; moved by up to', K.Solid(v0, f0, .6)(v)[0].__abs__().max().round(1), 'mm; edges through itself', K.crossings(*some(v0, f0))[1].sum(), '->', K.crossings(*some(v, f))[1].sum(), 'axis', axis.round(2))
        for k, (v, f) in zip(ids, ((v, f), K.mirrored(v, f))):
            new[k + '|v'], new[k + '|f'] = (v / 1000).astype('<f4'), f.astype('<i4')
np.savez_compressed(sys.argv[1], **new)
