"""The rear edge of external oblique, led in one smooth line from the tip of rib 12 to rib 9 and in under latissimus, so that
ribs 10 to 12 no longer show as white chips between the two (Gray 1918, pages 409 and 410: its lower slips take processes of
latissimus between them; the lowest arises from the tip of rib 12).
    python3 models/body/last-mends/leftovers/flank.py <out.npz>        keys muscles:left-external-oblique, muscles:right-external-oblique
A sheet that lies on the ribs is added on the inner side of that line and made one with the muscle on a grid."""
import os, sys
sys.path[:0] = ['models/body/muscle-mends', 'models/body/last-mends/leftovers']

import kit as K, numpy as np
from scipy import ndimage as nd
from tendons import sewn
C, R = np.array([15., -85.]), 100.  # the flank unrolled about an upright axis: u = angle * R, z, distance from the axis
LINE = [(-3, 1000), (-3, 1084), (2, 1097), (9, 1104), (17, 1106), (24, 1100), (29, 1086), (33, 1068), (36.5, 1050), (39, 1032), (39.3, 1026), (34, 1010), (30, 1000)]  # degrees, mm


def unrolled(v):
    d = v[:, :2] - C
    return np.stack([np.arctan2(d[:, 1], d[:, 0]) * R, v[:, 2], np.linalg.norm(d, axis=1)], 1)


def made(side):
    S = K.Side(side)
    lo, n = np.array([-60., 985.]), (150, 150)
    h = lambda ids: K.heights(*(lambda v, f: (lambda q: (q, f[np.ptp(q[f][:, :, 0], axis=1) < 90]))(unrolled(v)))(*S.part([f'{{s}}-{i}' if i[:5] != 'outer' else i for i in ids])), (0, 1), lo, 1., n)
    v0, f0 = S.part('{s}-external-oblique')
    top, low = h(['external-oblique'])
    bed = np.fmax(np.nan_to_num(h(['rib-08', 'rib-09', 'rib-10', 'rib-11', 'rib-12', 'internal-oblique', 'transversus-abdominis', 'serratus-posterior-inferior'])[0], nan=-1), np.nan_to_num(h(['outer-intercostal-muscles'])[0], nan=-1))
    lid = np.fmin(np.nan_to_num(h(['latissimus-dorsi'])[1], nan=999), np.nan_to_num(h(['serratus-anterior'])[1], nan=999))
    u, z = np.meshgrid(lo[0] + np.arange(n[0]), lo[1] + np.arange(n[1]), indexing='ij')
    from PIL import Image, ImageDraw
    im = Image.new('L', (n[0] * 4, n[1] * 4)); ImageDraw.Draw(im).polygon([((np.radians(a) * R - lo[0]) * 4 + 2, (b - lo[1]) * 4 + 2) for a, b in LINE], fill=1)
    m = np.array(im).T
    far = ((nd.distance_transform_edt(m) - nd.distance_transform_edt(1 - m)) / 4)[1::4, 1::4]  # mm inside the new outline
    far = nd.gaussian_filter(far, 2)
    # the bed, evened out: gaps between the ribs filled, then a little smoothed
    ok = bed > 0
    i = nd.distance_transform_edt(~ok, return_distances=False, return_indices=True)
    bed = bed[tuple(i)]
    bed = np.maximum(nd.gaussian_filter(nd.grey_closing(bed, 15), 3), nd.gaussian_filter(nd.grey_dilation(bed, 3), 1)) + .1
    # the outer face: that of the muscle where it is 9 mm from its old edge or more, 1.2 mm over the bed at the new edge, harmonic between
    inside = nd.distance_transform_edt(np.isfinite(top))
    known = inside > 9
    edge = far < 1.5
    out = np.where(known, np.nan_to_num(top) - .25, bed + 1.3)
    free = ~known & ~edge
    for _ in range(4000):
        p = np.pad(out, 1, 'edge')
        out = np.where(free, (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]) / 4, out)
        out = np.where(free, np.maximum(out, bed + 1.3), out)
    roof = np.where(lid < 900, lid - .5, 999)
    out = np.where(free | edge, np.minimum(out, roof), out)
    for _ in range(40):  # it sinks in under latissimus as a slope: a step there, steeper than the sheet is thick, would tear it
        out = np.where(free | edge, np.minimum(out, nd.grey_erosion(out, footprint=nd.generate_binary_structure(2, 1)) + .7), out)
    inn = np.where(known, np.nan_to_num(low) + .25, np.minimum(bed, out - 1.4))
    ease = K.ease(inside, 6, 12)
    inn = inn * (1 - ease) + ease * np.nan_to_num(low + .25, nan=0)
    inn = np.where(np.isfinite(top) & known, np.nan_to_num(low) + .25, inn)
    # one with the muscle, on a grid near its surface
    step = .7
    w = unrolled(v0); part = v0[(w[:, 0] > -25) & (w[:, 1] > 988) & (w[:, 1] < 1126)]  # only the rear part
    a, k, g = K.grid(part.min(0) - 4, np.maximum(part.max(0) + 4, [0, 5, 0]), step)
    F = np.full(k, 9., np.float32)
    q = K.dots(v0, f0, .5); q = q[((q > a) & (q < a + (k - 1) * step)).all(1)]
    near = np.zeros(k, bool)
    near[tuple(((q - a) / step).round().astype(int).T)] = True
    near = nd.binary_dilation(near, iterations=6)
    idx = np.flatnonzero(near)
    field = K.Solid(v0, f0, 1.)
    P = g.reshape(-1, 3)
    d = np.concatenate([field(P[j])[0] for j in np.array_split(idx, 60)])
    F.reshape(-1)[idx] = d
    w = unrolled(P)
    box = np.flatnonzero((w[:, 0] > lo[0] + 2) & (w[:, 0] < lo[0] + n[0] - 3) & (w[:, 1] > lo[1] + 2) & (w[:, 1] < lo[1] + n[1] - 3) & (w[:, 2] > 60))
    c = (w[box, :2] - lo).T
    get = lambda G: nd.map_coordinates(G, c, order=1)
    r = w[box, 2]
    patch = np.maximum(np.maximum(r - get(out), get(inn) - r), -get(far))
    fl = F.reshape(-1)
    # a soft union, so that no groove is left where the old edge was
    s = 1.2
    x, y = fl[box], patch
    t = np.clip(.5 + .5 * (y - x) / s, 0, 1)
    fl[box] = y * (1 - t) + x * t - s * t * (1 - t)
    for ax in range(3):
        for end in (0, -1): F[(slice(None),) * ax + (end,)] = 9.
    v, f = K.drawn(F, a, step)
    own = K.pieces(f, len(v)); big = np.bincount(own[f[:, 0]]).argmax(); v, f = K.compact(v, f[own[f[:, 0]] == big])
    v = K.taubin(v, f, 12)
    there = lambda p: (p[:, 1] > 990) & (p[:, 1] < 1125) & (p[:, 0] > -35)
    beside = [S.solid(b, 1.) for b in ('{s}-rib-09', '{s}-rib-10', '{s}-rib-11', '{s}-rib-12', 'diaphragm', '{s}-serratus-posterior-inferior')]
    for _ in range(3):  # out of the ribs, but where it was in them before
        i = np.flatnonzero(there(unrolled(v)))
        i = i[np.abs(field(v[i])[0]) > .15]
        v[i] += K.push_out(v[i], beside, .25, reach=4.) * .8
    v = K.taubin(v, f, 3, (lambda q: K.ease(q[:, 0], -8, 0))(unrolled(v)))
    v, f = K.thinned(v, f, 24000)[:2]
    # only the rear part is new; the rest, with its thin front edge, stays the very shape it was
    rear = lambda p: (lambda q: 20 - np.linalg.norm(np.clip([8 - q[:, 0], np.abs(q[:, 1] - 1058.5) - 35.5], 0, None), axis=0))(unrolled(p))  # with round corners
    v, f = sewn(v0, f0, v, f, rear)
    v = K.untangled(K.taubin(v, f, 15, K.ease(-abs(rear(v)), -7, -2)), f)  # and the seam evened out
    print(side, 'triangles', len(f0), '->', len(f), 'closed', K.closed(f), 'tunnels', 1 - (len(v) - len(f) // 2) // 2)
    return S.back(v, f)


if __name__ == '__main__':
    new = {}
    import json
    index, tint = json.load(open('models/body/tmp/welded.json')), np.memmap('models/body/tmp/t.bin', '<f4', 'r')
    for side in ('left', 'right'):
        v, f = made(side)
        new[f'muscles:{side}-external-oblique|v'], new[f'muscles:{side}-external-oblique|f'] = (v / 1000).astype('<f4'), f.astype('<i4')
        k = next(k for k, s in index.items() if s['part'] == f'{side}-external-oblique'); a, n = index[k]['v']  # flesh and tendon as they were painted
        far, i = K.cKDTree(K.shape(k)[0]).query(v); new[f'muscles:{side}-external-oblique|t'] = np.where(far < 6, tint[a:a + n][i], 0).astype('<f4')
    np.savez_compressed(sys.argv[1], **new)
