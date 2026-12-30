"""V18: the basilic vein out of the medial epicondyle. Another piece (joints-upper) holds FJ2218 and FJ2270, so the bent shapes are not part of this piece: they lie ready in for-the-team.npz (same keys, equal points welded, metres), with the inferior epigastric arteries that pelvis-vessels holds."""
from kit import *


def run(W0):
    LIMIT[0] = '~'; W = current(W0); v, f = source('FJ2218'); P, r = middle(v, f, (182, -65, 1096), (178.5, -74, 1012)); P, r = (P, r) if P[0, 2] > P[-1, 2] else (P[::-1], r[::-1])
    C = way([P[0], (182.6, -65.4, 1086), (183.4, -68.6, 1074), (183.4, -72.6, 1062), (180.6, -76.6, 1050), (177.6, -76.6, 1040), (177.4, -74.6, 1028), P[-1]]); T = np.stack([np.interp(-P[:, 2], -C[:, 2], C[:, j]) for j in range(3)], 1); own = [s.key for s in W.values() if s.part == 'left-basilic-vein']
    R = Room(W, (150, -125, 1000), (225, -25, 1110), skip=own, both=True); rules = {'muscle': (0, 3.), 'nerve': (.2, 8.)}; n = len(P); g = np.interp(P[:, 2], [1014, 1030, 1066, 1090], [1, .84, .84, 1]); X = G.settle(T, 9., beside(R, r * g, rules, [], 0, .2, 1.2), [0, 1, 2, 3, n - 4, n - 3, n - 2, n - 1], 24); R.report('basilic vein before', P, r, .5); R.report('basilic vein bent', X, r * g, .4); out = {}
    for keys in ('FJ2218 FJ2270', 'FJ2234 FJ2286', 'FJ2235 FJ2287'):
        for k, s in zip(keys.split(), (1, -1)):
            key_own = k in ('FJ2218', 'FJ2270'); v, f = source(k); w = bend(v * (s, 1, 1), P, X, r, 25., g if key_own else None) * (s, 1, 1); print('  ', k, 'held by', held_by(k), 'moved', np.linalg.norm(w - v, axis=1).max().round(1), 'crossings', crossings(w, f), 'before', crossings(v, f), sound(w, f)); out[k + '|v'], out[k + '|f'] = (w / 1000).astype(np.float32), f.astype(np.int32)
    out.update(np.load(HERE + '/tmp/team.npz'))      # the inferior epigastric arteries (held by pelvis-vessels), laid by s_second.py beside their veins
    np.savez_compressed(HERE + '/for-the-team.npz', **out)


if __name__ == '__main__': run(world())
