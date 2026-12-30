"""The nerves: hearing and balance nerve in the inner ear canal, the facial nerve and its taste branch. Drawn anew along the guide
lines and the canals seen in the scan. Writes tmp/nerves.npz. Run after soft.py and middle.py: python3 models/inside/ear/nerves.py"""
import json, os, sys
import numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spiral as sp
from contour import Box, normals, volume
from rods import carried, flow, rod, unit

HERE = os.path.dirname(os.path.abspath(__file__))
g = json.load(open('research/inside/ear/shapes/guide-lines.json'))
L = g.get('lines', g)
ENDS = json.load(open(f'{HERE}/tmp/nerve-ends.json'))
out = {}


def keep(part, tissue, v, f, d=None):
    key = f'{part}|{tissue}'
    while f'{key}|v' in out:
        key += '+'
    out[f'{key}|v'], out[f'{key}|f'], out[f'{key}|n'] = np.asarray(v, np.float32), np.asarray(f, np.int32), normals(np.asarray(v, float), f).astype(np.float32)
    if d is not None:
        out[f'{key}|d'] = np.asarray(d, np.float32)


def nerve(part, points, wide, high=None, up=(0, 0, 1), steps=3.2, around=20, cut=(False, False), strands=5, seed=1):
    """A nerve with its strands showing through the sheath; where it is cut across, the bundles stand out of the sheath."""
    points = np.asarray(points, float)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    path, k = flow(points, max(8, int(s[-1] * steps)), .002 * len(points))
    w = np.interp(k / k[-1], s / s[-1], np.broadcast_to(wide, len(points)))
    h = w if high is None else np.interp(k / k[-1], s / s[-1], np.broadcast_to(high, len(points)))
    rng = np.random.default_rng(seed)
    p1, p2 = rng.uniform(0, 6.3, 2)
    lump = lambda i, t: 1 + .035 * np.cos(strands * t + p1 + .05 * i) + .02 * np.cos((2 * strands + 1) * t + p2 - .07 * i)
    v, f, d = rod(path, w, h, up, around, bumps=lump)
    keep(part, 'nerve', v, f, d)
    t, a, u = carried(path, up)
    for end, i in enumerate((0, -1)):
        if not cut[end]:
            continue
        out_ = t[i] * (1 if i else -1)
        spots, r = [(0, 0)], .30                                            # bundles packed in the cut end
        spots += [(.62 * np.cos(q), .62 * np.sin(q)) for q in np.arange(6) * np.pi / 3 + p1]
        for x, y in spots:
            c = path[i] + a[i] * x * w[i] + u[i] * y * h[i]
            line = np.array([c - out_ * .05, c + out_ * .05, c + out_ * .085, c + out_ * .10])
            rr = r * min(w[i], h[i]) * np.array([1, 1, .85, .45])
            v, f, d = rod(line, rr, rr, a[i], 10)
            keep(part, 'nerve cut', v, f)
    return path, w


base = sp.O - sp.AX * 1.42                                                   # where the hearing nerve enters the core of the cochlea
hear = nerve('hearing-nerve', [[15.6, 2.25, .15], [11, 1.15, .15], [8, .35, .05], [5, -.62, -.2], [3.7, -1.2, -.42], base, sp.O - sp.AX * 1.24], [.65, .65, .65, .66, .70, .84, .86], [.53, .53, .53, .54, .60, .80, .84], cut=(True, False), strands=6, seed=3)
for key in [k for k in out if k.startswith('hearing-nerve|nerve|v')]:        # where it enters the core it is cut by the same plane as the cochlea
    v = out[key].astype(float)
    r_ = v - sp.O
    most = np.interp(r_ @ sp.AX, [-3.6, -1.5], [.9, .015])
    v += sp.U * np.minimum(most + r_ @ sp.U, 0)[:, None] * -1 * (r_ @ sp.AX > -3.6)[:, None]
    out[key], out[key[:-1] + 'n'] = v.astype(np.float32), normals(v, out[key[:-1] + 'f']).astype(np.float32)
E = {k: np.array(v['wall']) for k, v in ENDS.items()}
into = {k: np.array(v['wall']) + .55 * np.array(v['out']) for k, v in ENDS.items()}
room = json.load(open(f'{HERE}/tmp/hollow.json'))
box = Box(room['low'], room['high'], room['step'])
deep, shell = np.load(f'{HERE}/tmp/hollow.npy'), np.load(f'{HERE}/tmp/shell.npy')      # how far from the hollow of the inner ear; below zero inside its bony form


def twig(start, end, wide, seed):
    """From the trunk to a crest: it goes in through the bone on the near side and runs on in the thickness of its wall, so that nothing comes out on the far side."""
    p = np.linspace(start, end, 60)
    into_ = np.argmax(box.at(shell, p) < -.12)
    for _ in range(60):
        g = np.stack([box.at(deep, p + e * .06) - box.at(deep, p - e * .06) for e in np.eye(3)], 1)
        g /= np.linalg.norm(g, axis=1, keepdims=True).clip(1e-6)
        q = p + g * np.clip(.19 - box.at(deep, p), -.06, .06)[:, None]
        p[into_:-6] = q[into_:-6]
        p[1:-1] = p[1:-1] * .4 + .3 * (p[2:] + p[:-2])
    path, w = nerve('balance-nerve', p[::4], wide, strands=4, seed=seed, around=12)
    over = box.at(shell, path) + w
    print('twig', seed, 'enters at', p[into_].round(1), '; farthest out beyond that', over[len(over) * (into_ + 6) // 60:].max().round(2))


# each half swells where its nerve cells sit, the knot in the inner ear canal [G 1058]
upper = nerve('balance-nerve', [[15.6, 3.6, 1.25], [12.6, 2.9, 1.42], [10.4, 2.35, 1.55], [8.0, 1.8, 1.8], [6.4, 1.4, 1.95], [5.4, 1.15, 2.05], [4.2, .93, 2.18], [3.1, .75, 2.3], [1.5, .55, 2.5]], [.50, .50, .46, .47, .62, .60, .42, .40, .36], cut=(True, False), strands=5, seed=6)
lower = nerve('balance-nerve', [[15.6, 3.75, .55], [12.6, 3.05, .74], [10.4, 2.45, .82], [8.0, 1.85, .62], [6.4, 1.52, .4], [5.4, 1.35, .25], [4.4, 1.3, .05], [3.4, 1.25, -.15], [2.3, 1.2, -.3]], [.48, .48, .44, .42, .54, .52, .37, .33, .28], cut=(True, False), strands=5, seed=7)
hub, hub2 = np.array([1.75, .57, 2.46]), np.array([2.6, 1.22, -.24])
twig(hub, E['front'], .14, 8)
twig(hub, E['side'], .14, 9)
nerve('balance-nerve', [hub, [.9, .45, 2.1], into['utricle'], E['utricle']], [.24, .20, .20, .20], strands=4, seed=10, around=12)
nerve('balance-nerve', [hub2, into['saccule'], E['saccule']], [.22, .20, .20], strands=4, seed=11, around=12)
nerve('balance-nerve', [hub2, [1.7, 1.9, -1.0], [.9, 3.1, -1.9], into['back'], E['back']], [.20, .15, .14, .15, .15], strands=4, seed=12, around=12)
F = np.array(L['facial-nerve']['points'], float)
first = np.array([[15.6, 2.0, 1.95], [11, 1.0, 2.35], [8, .4, 2.6], [5, -.15, 2.95], [3, -.55, 3.25], [1.7, -1.1, 3.5], [1.0, -2.0, 3.62], [.75, -3.0, 3.58], [.55, -3.75, 3.35]])
path = np.vstack([first, F[2::2]])
path = path[path[:, 2] > -13.6]
path[:, 1] += .24 * np.exp(-((path[:, 2] + 3.4) / 1.6) ** 2)                # clear of the muscle of the stirrup
r = np.interp(np.arange(len(path)), [0, 3, 5, 7, 8.5, 10, 14, len(path) - 1], [.50, .50, .35, .36, .56, .60, .66, .70])      # narrowest, .7 across, before its first bend [J70]
face = nerve('facial-nerve', path, r, cut=(True, True), strands=6, seed=13, around=22)
C = np.array(L['chorda-tympani']['points'], float)
near = face[0][cKDTree(face[0]).query(C[0])[1]]
# from the facial nerve up behind the drum, between the long leg of the anvil and the neck of the hammer, over the tendon of the hammer's muscle, out in front
way = np.vstack([near + [0, 0, -.9], C[0] * .8 + near * .2, C[1:14:2], [[-8.75, -.8, -1.3], [-8.15, -1.62, -.72], [-7.3, -2.22, -.22], [-6.42, -2.75, .12], [-6.25, -3.6, .16], [-5.95, -4.6, -.12], [-5.1, -6.0, -1.15], [-3.8, -7.4, -2.45]]])
taste = nerve('chorda-tympani', way, np.interp(np.arange(len(way)), [0, 2, len(way) - 1], [.26, .22, .20]), strands=3, seed=14, around=12)
np.savez(f'{HERE}/tmp/nerves.npz', **out)
M = np.load(f'{HERE}/tmp/middle.npz')
for name in ('hammer|ear bone', 'anvil|ear bone', 'stirrup|ear bone', 'eardrum|drum', 'tensor-tympani|muscle', 'stapedius|muscle'):
    d, i = cKDTree(M[name + '|v']).query(taste[0])
    d2, _ = cKDTree(M[name + '|v']).query(face[0])
    print(f'{name}: taste branch {d.min() - .2:.2f} clear at {taste[0][d.argmin()].round(1)}, facial nerve {(d2 - face[1]).min():.2f} clear')
print('nerves', sum(len(out[k]) for k in out if k.endswith('|f')), 'triangles')
