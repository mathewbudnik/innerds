"""The bends of the ascending branch of the lateral circumflex femoral artery over the hip capsule rounded: python3 hip.py <out.npz>
Its keys belong to joints-lower, so the result is handed over in for-the-team.npz."""
import sys

sys.path.insert(0, 'models/body/muscle-mends')
import kit as K
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree


def made(sid, name):
    v0, f = K.mirrored(*K.shape('FJ2195'))  # the right one for both sides: the left is its mirror image, with points in worse places
    print(name, 'off its own surface by up to', np.abs(K.Solid(v0, f, 1.)(K.shape(sid)[0] * [1 if name == 'left' else -1, 1, 1])[0]).max().round(2), 'mm')
    beds = [K.solid(f'{name}-{b}') for b in ('rectus-femoris', 'iliacus', 'vastus-lateralis', 'hip-ligaments')]
    flip = np.array([-1 if name == 'right' else 1, 1, 1.])
    v, z = v0.copy(), v0[:, 2]
    up = (z > 777) | (z > 769.5) & (v[:, 0] > 88) & (v[:, 1] > -98) & (v[:, 0] < 118)  # this branch climbs all the way
    at = np.arange(770, 835, .5)
    c = np.array([v[up & (abs(z - h) < 1.2)].mean(0) for h in at])
    r = np.array([np.linalg.norm((v[up & (abs(z - h) < 1.2)] - m), axis=1).min() for h, m in zip(at, c)])
    r = gaussian_filter1d(r, 6)
    hold = K.ease(at, 771, 779) * K.ease(-at, -833, -824)
    line = c.copy()
    was = [np.minimum(b(line * flip, 12.)[0], r + .6) for b in beds]
    line = line + (gaussian_filter1d(line, 14, axis=0, mode='nearest') - line) * hold[:, None]
    for _ in range(12):
        for b, d0 in zip(beds, was):  # no deeper in what lies beside it than it was
            d, way = b(line * flip, 12.)
            line += (way * flip) * ((d0 - d).clip(0) * hold)[:, None]
        line = line + (gaussian_filter1d(line, 5, axis=0, mode='nearest') - line) * hold[:, None]
    shift = line - c
    # the branch drawn anew as a round tube along this course, one with the rest of the vessel, which stays
    wide = np.array([np.median(np.linalg.norm(np.cross(v[up & (abs(z - h) < 1.5)] - m, w), axis=1)) for h, m, w in zip(at, c, K.unit(np.gradient(gaussian_filter1d(c, 3, axis=0, mode='nearest'), axis=0)))])
    wide = gaussian_filter1d(wide, 8, mode='nearest').clip(.6)
    down = K.unit(line[0] - line[4]) * np.arange(8, 0, -1)[:, None] * .5  # its root, led on into the vessel it leaves
    tube, wide = np.vstack([line[0] + down, line]), np.append(np.full(8, wide[0]), wide)
    long = np.append(0, np.cumsum(np.linalg.norm(np.diff(tube, axis=0), axis=1))); even = np.arange(0, long[-1], .25)
    tube, wide = np.stack([np.interp(even, long, x) for x in tube.T], 1), np.interp(even, long, wide)
    step = .35
    a, k, g = K.grid(v.min(0) - 2, v.max(0) + 2, step)
    P, F = g.reshape(-1, 3), np.full(int(np.prod(k)), 9., np.float32)
    way = cKDTree(tube)
    near = np.flatnonzero((cKDTree(K.dots(v, f, .5)).query(P, distance_upper_bound=1.6)[0] < 1.6) | (way.query(P, distance_upper_bound=3.6)[0] < 3.6))
    old = np.concatenate([K.Solid(v, f, 1.)(q)[0] for q in np.array_split(P[near], 20)])
    old = np.where((cKDTree(c).query(P[near])[0] < 5) & (P[near][:, 0] < 122) & (P[near][:, 0] > 88), np.maximum(old, P[near][:, 2] - 770), old)
    far, s = way.query(P[near])
    new = far - wide[s]
    F[near] = np.minimum(old, new) - (1.2 - abs(old - new)).clip(0) ** 2 / 4.8  # with a small round fillet
    n = len(f)
    v, f = K.drawn(F.reshape(k), a, step)
    own = K.pieces(f, len(v)); v, f = K.compact(v, f[own[f[:, 0]] == np.bincount(own[f[:, 0]]).argmax()])[:2]
    v, f = K.thinned(K.taubin(v, f, 6), f, 6000)[:2]
    print(name, 'triangles', n, '->', len(f), 'closed', K.closed(f), 'radius', wide[::60].round(2))
    def bend(x):  # the sharpest turn within 6 mm of its course
        a, b = K.unit(x[6:-6] - x[:-12]), K.unit(x[12:] - x[6:-6]); return np.degrees(np.arccos((a * b).sum(1).clip(-1, 1))).max().round()
    print(name, 'moved up to', np.linalg.norm(shift, axis=1).max().round(1), 'mm; sharpest turn', bend(c), '->', bend(line), 'degrees')
    return K.mirrored(v, f) if name == 'right' else (v, f)


if __name__ == '__main__':
    new = {}
    for sid, name in (('FJ2091', 'left'), ('FJ2195', 'right')):
        v, f = made(sid, name)
        new[f'{sid}|v'], new[f'{sid}|f'] = (v / 1000).astype('<f4'), f.astype('<i4')
    np.savez_compressed(sys.argv[1], **new)
