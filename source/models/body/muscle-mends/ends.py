"""A last step after build.py, from the audit of 29 December 2026: python3 models/body/muscle-mends/ends.py
The rear rim of platysma, which stood off the neck like a collar, laid down on the muscles beside it, and the lumpy ends of the
short thumb muscles made into flat strips on the bone. It works on the shapes as build.py left them (last-mends/muscles/before-ends.npz,
kept on the first run) and writes them back into reshaped.npz. After a new run of build.py delete before-ends.npz first.
"""
import os
import sys

import kit as K
import numpy as np
from kit import ease

TIP = np.array([308., -155., 762.])  # the end of the short thumb muscles on the near bone of the left thumb
HERE = os.path.dirname(os.path.abspath(__file__))
KEPT = f'{K.ROOT}/models/body/last-mends/muscles/before-ends.npz'
THUMB = ('FJ1469', 'FJ1514', 'FJ1483')  # the deep one first
SHEETS = {'left': 'FJ1558', 'right': 'FJ1587'}


def rim_laid_down(v, f, name):
    """The free rear edge of platysma, from behind the angle of the jaw to the top of the shoulder, brought to 0.5 mm over what lies beside it"""
    bed = K.Solid(*K.joined([K.part(f'{name}-{p}') for p in ('trapezius', 'sternocleidomastoid', 'levator-scapulae', 'scalenes', 'external-jugular-vein', 'omohyoid', 'clavicle', 'deltoid')]), 1.)
    beds = [K.solid(f'{name}-{p}') for p in ('trapezius', 'sternocleidomastoid', 'external-jugular-vein', 'glenohumeral-capsule', 'coracohumeral-ligament', 'coracoacromial-ligament', 'coracoclavicular-ligament', 'acromioclavicular-ligament', 'cervical-plexus', 'neck-lymph-nodes', 'deltoid', 'omohyoid', 'clavicle', 'face-veins', 'facial-artery')]
    skin = K.solid('skin')
    side = 1 if name == 'left' else -1
    face = np.sign((K.normals(v, f) * -skin.near(v)[0] + K.normals(v, f) * v).sum(1))  # which face of the sheet: 1 toward the skin
    e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    lip = np.unique(e[face[e[:, 0]] != face[e[:, 1]]])
    q = v[lip]
    lip = lip[(q[:, 1] > -98) & (q[:, 2] > 1352) & (q[:, 2] < 1432) & (q[:, 0] * side > 38)]
    far = K.cKDTree(v[lip]).query(v)[0]
    w = ease(-far, -24, -7) * ease(v[:, 2], 1346, 1358) * ease(-v[:, 2], -1440, -1426)
    near = K.cKDTree(v)
    pairs = near.sparse_distance_matrix(near, 11., output_type='coo_matrix')

    def even(wide):
        """evened out over the sheet, both faces together"""
        M = K.coo_matrix((np.exp(-(pairs.data / wide) ** 2), (pairs.row, pairs.col)), pairs.shape).tocsr() + K.identity(len(v))
        return K.diags(1 / np.asarray(M.sum(1)).ravel()) @ M
    fine, broad = even(2.), even(4.5)
    outward = lambda p: K.unit(fine @ (K.normals(p, f) * face[:, None]))
    half = np.empty(len(v))
    for k in (1, -1):
        half[face == k] = K.cKDTree(v[face == -k]).query(v[face == k])[0] / 2
    half = (fine @ half).clip(.3, .7)
    way0 = outward(v)
    middle = start = v - way0 * (face * half)[:, None]  # the middle of the sheet, which is laid down; then it gets its two faces again
    for _ in range(14):
        d, way = bed(middle)
        middle = middle + broad @ (way * ((.85 - d) * np.where(d > .85, w, ease(w, 0, .3)))[:, None])
    for _ in range(3):
        d, way = bed(middle)
        middle = middle + fine @ (way * ((.75 - d).clip(0) * ease(w, 0, .3))[:, None])
    for _ in range(8):  # clear of each of them by itself, also where one lies in another
        middle = middle + fine @ (K.push_out(middle, beds, half + .45) * ease(w, 0, .15)[:, None])
    out = v + middle - start
    for _ in range(3):
        out = middle + outward(out) * (face * half)[:, None]
    out = v + (out - v) * ease(w, 0, .15)[:, None]
    close = pairs.data < 2.5
    many = f[ease(w, 0, .1)[f].max(1) > 0]
    mix = np.array([(i, j, 7 - i - j) for i in range(8) for j in range(8 - i)]) / 7
    spots, parts = np.repeat(many, len(mix), 0), np.tile(mix, (len(many), 1))
    inside = lambda p: np.max([-F((p[spots] * parts[..., None]).sum(1), 6.)[0] for F in beds], 0)
    was, laid, share = inside(v).clip(.1), out, np.ones(len(v))
    for _ in range(40):  # where it would now stand deeper in a neighbour than before, on the triangles between the points too, it goes back part of the way
        out = v + (laid - v) * share[:, None]
        worse = inside(out) > was + .03
        if not worse.any():
            break
        back = np.zeros(len(v), bool)
        back[spots[worse]] = True
        back[pairs.row[close][back[pairs.col[close]]]] = True
        share = np.minimum(share, fine @ np.where(back, share * .8, share))
    out = K.untangled(out, f, only=w > .01)
    gap = lambda p: np.abs(bed(p[lip])[0])
    print(f'  {name} platysma: rim {len(lip)} points, off its bed (middle, most) {np.median(gap(v)):.1f} {gap(v).max():.1f} before, {np.median(gap(out)):.1f} {gap(out).max():.1f} after; moved by up to {np.linalg.norm(out - v, axis=1).max():.1f} mm; edges through itself {K.crossings(v, f)[1].sum()} before, {K.crossings(out, f)[1].sum()} after')
    return out, f


def tapered(v, f, bed, hold, long=23., thin=.6):
    """The lumpy last `long` mm of a small muscle smoothed and made to thin out evenly to its end on the bone. The end stays where it is."""
    v, f = K.finer(v, f, lambda p: np.linalg.norm(p - TIP, axis=1) < long + 6, 1.3)
    near = np.linalg.norm(v - TIP, axis=1)
    axis = K.unit(v[near < 4].mean(0) - v[(near > long) & (near < long + 8)].mean(0))
    s = v @ axis
    s = s.max() - s  # mm from the end
    L = K.links(f, len(v))
    for _ in range(70):  # its knobs melt down
        v = v + .5 * (L @ v - v) * (ease(-s, -long, -long * .7) * ease(s, 0, 3))[:, None]
    at = np.arange(0, long + 6, 1.)
    even = lambda x: np.stack([np.convolve(np.pad(c, 2, 'edge'), np.ones(5) / 5, 'valid') for c in np.atleast_2d(x.T)], -1)
    line = even(np.stack([v[abs(s - x) < 1.8].mean(0) for x in at]))
    c = np.stack([np.interp(s, at, line[:, k]) for k in range(3)], 1)
    off = v - c
    off -= (off @ axis)[:, None] * axis
    d, way = bed(c)
    way = K.unit(way - (way @ axis)[:, None] * axis)
    h = (off * way).sum(1)  # height over the bone, from the middle line
    tall = even(np.array([np.percentile(abs(h[abs(s - x) < 1.8]), 85) for x in at]))[:, 0]
    goal = np.minimum(tall, np.interp(at, [0, long], [thin, tall[int(long)]]))
    share = np.interp(s, at, goal / tall)
    lie = ease(-s, -long - 2, -long * .7)
    v = v - way * (h * (1 - share) * lie)[:, None]
    sink = np.interp(s, at, tall - goal) * lie * .8  # what became thinner goes down to the bone, not up
    v = v - way * np.minimum(sink, (np.interp(s, at, bed(line)[0]) - np.interp(s, at, goal) - .3).clip(0))[:, None]
    for _ in range(6):
        d, way = hold(v)
        v = v + way * ((.15 - d).clip(0, .6) * lie)[:, None]
        v = K.taubin(v, f, 3, lie)
    return K.untangled(v, f, only=lie > .01), f


if __name__ == '__main__':
    path = f'{HERE}/reshaped.npz'
    all_ = dict(np.load(path))
    keys = [k + s for k in THUMB for s in ('', 'M')] + list(SHEETS.values())
    if not os.path.exists(KEPT):
        np.savez_compressed(KEPT, **{f'{k}|{c}': all_[f'{k}|{c}'] for k in keys for c in 'vf'})
    old = np.load(KEPT)
    get = lambda k: (old[k + '|v'] * 1000., old[k + '|f'].astype(np.int64))
    new = {}
    for name, sid in SHEETS.items():
        v, f = get(sid)
        new[sid] = rim_laid_down(v, f, name)
    for tail, name in (('M', 'left'), ('', 'right')):
        S = K.Side(name)
        turn = (lambda m: m) if name == 'left' else (lambda m: K.mirrored(*m))
        bed = [S.part([f'{name}-first-metacarpal-bone', f'proximal-phalanx-of-{name}-thumb', f'{name}-hand-sesamoids'])]
        rest = S.part([f'{name}-flexor-pollicis-longus', f'{name}-median-nerve'])
        for k in THUMB:
            v, f = turn(get(k + tail))
            flesh = K.Solid(*K.joined(bed + [rest]), .8)
            v2, f2 = tapered(v, f, K.Solid(*K.joined(bed), .8), flesh)
            bed.append((v2, f2))
            d = flesh(v2)[0]
            print(f'  {name} {k}{tail}: {len(f)} triangles before, {len(f2)} after; deepest in bone, tendon or strips {-flesh(v)[0].min():.2f} before, {-d.min():.2f} after; edges through itself {K.crossings(v, f)[1].sum()} before, {K.crossings(v2, f2)[1].sum()} after')
            new[k + tail] = turn((v2, f2))
    if '--try' in sys.argv:
        np.savez(sys.argv[-1], **{f'{k}|{c}': a for k, m in new.items() for c, a in zip('vf', m)})
        sys.exit()
    for k, (v, f) in new.items():
        all_[k + '|v'], all_[k + '|f'] = (v / 1000).astype(all_[k + '|v'].dtype), f.astype(all_[k + '|f'].dtype)
    np.savez_compressed(path, **all_)
    print(f'  {len(new)} shapes written to reshaped.npz')
