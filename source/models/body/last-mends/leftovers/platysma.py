"""The free rim of platysma, slightly scalloped, made to run in one line: python3 platysma.py <out.npz>"""
import sys

sys.path.insert(0, 'models/body/muscle-mends')
import kit as K
import numpy as np
from scipy.ndimage import gaussian_filter1d

BEDS = 'trapezius deltoid cephalic-vein external-jugular-vein shoulder-ligaments'.split()  # it lies half sunk in these: not deeper than it did


def rims(v, f, skin):
    """The lines along which the face toward the skin meets the face toward the body, as chains of points"""
    n = K.normals(v, f)
    c = (n * -skin.near(v)[0] + n * v).sum(1) > 0
    tri = c[f].sum(1) >= 2
    e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    side = np.tile(tri, 3)
    on = {tuple(x) for x in e[~side]}
    after = {}
    for a, b in e[side]:
        if (b, a) in on:
            after.setdefault(a, []).append(b)
    chains = []
    while after:
        a = next(iter(after)); line = [a]
        while after.get(line[-1]):
            b = after[line[-1]].pop()
            line.append(b)
        for k in [k for k, x in after.items() if not x]:
            del after[k]
        chains.append(np.array(line))
    return sorted(chains, key=len, reverse=True)


def made(sid, name):
    v, f = K.shape(sid)
    side = 1 if name == 'left' else -1
    skin = K.solid('skin')
    line = rims(v, f, skin)[0]
    p = v[line[:-1]]
    step = np.linalg.norm(np.roll(p, -1, 0) - p, axis=1)
    s = np.concatenate([[0], np.cumsum(step)]); at = np.linspace(0, s[-1], int(s[-1] / .5), endpoint=False)
    even = np.stack([np.interp(at, s, np.append(p[:, k], p[0, k])) for k in range(3)], 1)
    smooth = gaussian_filter1d(even, 7 / .5, axis=0, mode='wrap')
    smooth = smooth + (gaussian_filter1d(even - smooth, 7 / .5, axis=0, mode='wrap'))  # gives back what a curve loses by smoothing
    w = K.ease(-even[:, 2], -1425, -1405) * K.ease(even[:, 0] * side, 9, 16)  # not at the jaw and not at the midline
    move = (smooth - even) * w[:, None]
    d, i = K.cKDTree(even).query(v, k=8)
    k = np.exp(-(d / 2.) ** 2) + 1e-9
    fall = K.ease(-d[:, 0], -9, -1)
    shift = (move[i] * k[..., None]).sum(1) / k.sum(1)[:, None] * fall[:, None]
    out, on = v + shift, fall > .02
    for _ in range(3):
        out = K.untangled(out, f, only=on)
        for bed in [K.solid(f'{name}-{b}') for b in BEDS]:
            d0, _ = bed(v[on]); d, way = bed(out[on])
            out[on] += way * (np.minimum(d0, .3) - d).clip(0)[:, None]
    print(name, 'rim', round(s[-1]), 'mm; off its even line (middle, 95 %, most)', np.percentile(np.linalg.norm(move, axis=1)[w > .5], [50, 95, 100]).round(2),
          '; edges through itself', K.crossings(v, f)[1].sum(), '->', K.crossings(out, f)[1].sum(), '; moved up to', np.linalg.norm(shift, axis=1).max().round(2))
    return out, f


if __name__ == '__main__':
    new = {}
    for sid, name in (('FJ1558', 'left'), ('FJ1587', 'right')):
        v, f = made(sid, name)
        new[f'{sid}|v'], new[f'{sid}|f'] = (v / 1000).astype('<f4'), f.astype('<i4')
    np.savez_compressed(sys.argv[1], **new)
