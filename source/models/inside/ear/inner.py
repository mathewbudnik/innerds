"""The inner ear: its bony form in two halves, the soft canals and sacs in it, and the ducts of the cochlea.
Writes tmp/inner.npz (one entry for each shape: part/tissue/v, f, n) and tmp/hollow.npy, the room inside the bone.
Run from the project folder: python3 models/inside/ear/inner.py [step in mm]"""
import json, os, sys, time
import numpy as np
from scipy import ndimage as nd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spiral as sp
from contour import Box, contour, distance, divide, line_distance, normals, pack, pieces
from frame import kidney
from thin import together

HERE = os.path.dirname(os.path.abspath(__file__))
SHAPES = 'research/inside/ear/shapes'
STEP = float(sys.argv[1]) if len(sys.argv) > 1 else .1
THICK = .4                                                                   # the bony form (look.md)
t0 = time.time()
say = lambda *a: print(f'{time.time() - t0:5.0f} s', *a, flush=True)
g = json.load(open(f'{SHAPES}/guide-lines.json'))
L = g.get('lines', g)
line = lambda name: np.array(L[name]['points'], float)
unit = lambda q: np.asarray(q, float) / np.linalg.norm(q)
towards = lambda az, el: np.array([np.cos(np.radians(el)) * np.sin(np.radians(az)), -np.cos(np.radians(el)) * np.cos(np.radians(az)), np.sin(np.radians(el))])
VIEW = towards(32, 18)                                                       # where the page looks from while the inner ear lies open
box = Box((-8.8, -8.6, -6.4), (6.4, 11.4, 10.2), STEP)
P = box.points()
smooth_min = lambda a, b, k: np.minimum(a, b) - np.maximum(k - abs(a - b), 0) ** 2 / (4 * k)
ramp = lambda x, a, b: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))

# ---------------------------------------------------------------- the room inside the bone
KEPT = f'{HERE}/tmp/room.npz'                                                 # kept from the last run; delete it after a change above this line or in spiral.py
s = np.load(f'{SHAPES}/openear-zeta/labyrinth.npz')
v, f = s['v'].astype(float), s['f'].astype(int)
part = pieces(f, len(v))
if not os.path.exists(KEPT):
    cast = smooth_min(*[distance(*pack(v, f[part == k]), box, 1.2) for k in range(2)], .3)
    turn, al, be = sp.locate(P)
    tube = sp.tube(turn, al, be).astype(np.float32)
    mix = ramp(turn, .03, .15)
    near = 1 - ramp(tube, .55, .9)                                               # in the turns the rule holds, elsewhere the cast
    hollow = cast * (1 - mix * near) + np.minimum(tube, 1.2) * mix * near
    r = P - sp.O
    high, wide = r @ sp.AX, np.hypot(r @ sp.U, r @ sp.W)
    hollow = np.where((high > -.75) & (wide < 3.2) & (turn > .28), np.minimum(tube, 1.2), hollow)      # nothing of the blurred tip of the cast
    hollow = nd.gaussian_filter(hollow.astype(np.float32), .05 / STEP + .4)
    hv, hf, _ = contour([hollow], box)
    k = np.bincount(pieces(hf, len(hv)))
    hv, hf = pack(hv, hf[pieces(hf, len(hv)) == k.argmax()])
    deep = distance(hv, hf, box, 1.4)                                            # true distance from its wall
    np.save(f'{HERE}/tmp/hollow.npy', deep)
    np.savez(KEPT, deep=deep, turn=turn.astype(np.float32), al=al.astype(np.float32), be=be.astype(np.float32), tube=tube)
    json.dump({'low': box.low.tolist(), 'high': box.high.tolist(), 'step': STEP}, open(f'{HERE}/tmp/hollow.json', 'w'))
room = np.load(KEPT)
deep, turn, al, be, tube = (room[k] for k in ('deep', 'turn', 'al', 'be', 'tube'))
r = P - sp.O
high, wide = r @ sp.AX, np.hypot(r @ sp.U, r @ sp.W)
say('room', deep.shape)
# ---------------------------------------------------------------- the bony form: where it is cut, and what belongs to which part
hoops = {'front': ('front-duct', 1), 'back': ('back-duct', 1), 'side': ('side-duct', 1)}
to_hoop, cut_hoop = [], []
for name, (key, _) in hoops.items():
    q = line(key)
    q = np.concatenate([[2 * q[0] - q[3]], q, [2 * q[-1] - q[-4]]])
    c = q.mean(0)
    n = np.linalg.svd(q - c)[2][2]
    n *= np.sign(n @ VIEW) if abs(n @ VIEW) > .1 else np.sign(n[2])
    from scipy.interpolate import splprep, splev
    fine = np.array(splev(np.linspace(0, 1, 200), splprep(q.T, s=0)[0])).T
    to_hoop.append(line_distance(fine, box, 6))
    cut_hoop.append(((P - c) @ n).astype(np.float32))
VEST = np.array([-1.35, 2.1, .1])                                            # middle of the vestibule
to_vest = 1.5 * (np.sqrt((((P - VEST) @ np.stack([unit([.86, -.5, 0]), unit([.5, .86, .1]), unit([0, 0, 1])]).T / [1.7, 2.7, 2.7]) ** 2).sum(-1)) - 1).astype(np.float32)
cut_coch = (-(P - sp.O) @ sp.U).astype(np.float32)
to_coch = np.where(turn > .02, tube, 3).astype(np.float32) + .9 * (1 - ramp(turn, .02, .12)).astype(np.float32)
R = {'cochlea': np.maximum(to_coch, -.6) - .35, 'vestibule': to_vest, 'semicircular-canals': np.min(to_hoop, axis=0) - .45}
D = np.stack([R['cochlea'], np.minimum(to_vest, to_hoop[0] - .45), to_hoop[1] - .45, to_hoop[2] - .45])      # the plane of the front hoop also opens the vestibule, whose middle it passes by half a millimeter
W = np.exp(-np.clip(D - D.min(0), 0, 8) / .16)
W /= W.sum(0)
cut = nd.gaussian_filter((W * np.stack([cut_coch, *cut_hoop])).sum(0), .8)
for i, plane in enumerate([cut_coch, *cut_hoop]):
    cut = np.where(np.delete(D, i, 0).min(0) - D[i] > .7, plane, cut)        # true planes, but for where one passes into the next
core = np.maximum.reduce([wide - np.interp(high, [-1.45, -.9, .3, 2.0, 2.5], [2.0, 1.9, 1.1, .5, .3]), -1.32 - high, high - 2.35]).astype(np.float32)
R['cochlea'] = np.minimum(R['cochlea'], np.where(high < 2.6, core - .3, 9))
shell = smooth_min(deep - THICK, core, .25)
shell = nd.gaussian_filter(shell, .06 / STEP + .3)
np.save(f'{HERE}/tmp/shell.npy', shell.astype(np.float32))                   # below zero inside the bony form: its bed in the block

# windows: the oval one holds the plate of the stirrup, the round one a skin
WINDOW = {'oval': ([-1.99, .42, .17], [-.926, -.209, -.313], [.23, -.973, -.031], 1.56, .81), 'round': ([-1.51, .94, -2.66], [-.32, .74, -.59], [.9, .43, .05], .85, .58)}
holes = []
for c, n, a, p, q in WINDOW.values():
    c, n = np.array(c), unit(n)
    a = unit(np.array(a) - n * (np.array(a) @ n))
    b = np.cross(n, a)
    d = P - c
    outline = kidney(d @ a, d @ b, p, q) if p > 1 else (np.sqrt((d @ a / p) ** 2 + (d @ b / q) ** 2) - 1) * q
    holes.append(np.maximum(outline, abs(d @ n + .1) - .9).astype(np.float32))
hole = np.minimum(*holes)

out = {}


def keep(name, tissue, v, f, n):
    out[f'{name}|{tissue}|v'], out[f'{name}|{tissue}|f'], out[f'{name}|{tissue}|n'] = v.astype(np.float32), f.astype(np.int32), n.astype(np.float32)


def slope(field, v):
    h = np.eye(3) * STEP * .6
    n = np.stack([box.at(field, v + h[k]) - box.at(field, v - h[k]) for k in range(3)], 1)
    return n / np.linalg.norm(n, axis=1, keepdims=True).clip(1e-12)


# The bony form is drawn as one and then divided among the parts, and thinned as one: so the parts share the points of their borders.
names, inside_wall = list(R), -deep
KINDS = ('capsule', 'hollow', 'cut', 'rim')
soft = {k: nd.gaussian_filter(q, .8) for k, q in R.items()}
for half, side in (('', cut), ('-front', -cut)):
    fields = [shell + .035 * ramp(side, -.3, 0).astype(np.float32), inside_wall, side - .03, -hole]                         # the halves reach a hair into each other, so that no gap shows while they are closed
    v, f, label = contour(fields, box)
    piece = pieces(f, len(v))
    whole = np.bincount(piece)[piece] > 1200                                 # crumbs go
    f, label = f[whole], label[whole]
    q = [box.at(soft[k], v) for k in names]
    v, f, not_coch, label = divide(v, f, q[0] - np.minimum(q[1], q[2]), label)
    q = [box.at(soft[k], v) for k in names]
    v, f, hoop, not_coch, label = divide(v, f, q[1] - q[2], not_coch, label)
    owner = np.where(~not_coch, 0, np.where(hoop, 2, 1))
    for _ in range(3):                                                       # a scrap that hangs on a neighbor goes to it
        for i in range(3):
            mine = np.flatnonzero(owner == i)
            piece = pieces(f[mine], len(v))
            size = np.bincount(piece)
            for q in np.flatnonzero((size > 0) & (size < 4000) & (size < size.max())):
                scrap = mine[piece == q]
                touch = np.isin(f, np.unique(f[scrap])).any(1) & (owner != i)
                if touch.any():
                    owner[scrap] = np.bincount(owner[touch]).argmax()
    t, *_ = sp.locate(v[f].mean(1))
    shapes = []
    for i, name in enumerate(names):
        for k in range(4):
            some = (owner == i) & (label == k)
            if k == 1 and i == 0:                                            # the ducts' own walls cover it
                some &= t < .12
            if some.sum() > 3:
                a, b = pack(v, f[some])
                shapes.append((name, KINDS[k], a, b, slope(fields[k], a)))
        say(name + half, np.bincount(label[owner == i], minlength=4))
    for (name, tissue, a, _, nn), (kept, b, lock) in zip(shapes, together([q[2:] for q in shapes], .006)):
        keep(name + half, tissue, a[kept], b, nn[kept])
        out[f'{name + half}|{tissue}|s'] = lock

# ---------------------------------------------------------------- the thin skin that closes the round window, hollow toward the middle ear [Gray p. 1040]
c, n, a, p, q = WINDOW['round']
c, n = np.array(c), unit(n)
a = unit(np.array(a) - n * (np.array(a) @ n))
b = np.cross(n, a)
th = np.arange(64) / 64 * 2 * np.pi
reach = np.linspace(-.9, .8, 341)
edge = np.stack([np.cos(th) * p, np.sin(th) * q], 1) * 1.04
rim = c + edge[:, :1] * a + edge[:, 1:] * b
level = np.array([reach[np.argmax(box.at(deep, w + reach[:, None] * n) > .26)] for w in rim])      # it springs from the middle of the thickness of the bone
wave = np.fft.rfft(level)
wave[4:] = 0
level = np.fft.irfft(wave, 64)
s = np.linspace(0, 1, 13)[1:, None]
high_ = level.mean() * (1 - s ** 2) + level * s ** 2 - .06 * (1 - s ** 2)
grid = np.vstack([[c + n * (level.mean() - .06)], (c + (s[..., None] * edge[None]) @ np.stack([a, b]) + high_[..., None] * n).reshape(-1, 3)])
i, j = np.meshgrid(np.arange(11), np.arange(64), indexing='ij')
k0, k1 = 1 + i * 64 + j, 1 + i * 64 + (j + 1) % 64
sheet = np.vstack([np.stack([np.zeros(64, int), 1 + np.arange(64), 1 + (np.arange(64) + 1) % 64], 1), np.stack([k0, k0 + 64, k1 + 64], -1).reshape(-1, 3), np.stack([k0, k1 + 64, k1], -1).reshape(-1, 3)])
nn = normals(grid, sheet)
if (nn @ n).sum() < 0:
    sheet, nn = sheet[:, ::-1], -nn
both = np.vstack([sheet, sheet[:, ::-1] + len(grid)])
keep('cochlea' if box.at(cut.astype(np.float32), c[None])[0] < 0 else 'cochlea-front', 'window skin', np.vstack([grid + nn * .02, grid - nn * .02]), both, np.vstack([nn, -nn]))
say('skin of the round window at', level.round(2).min(), level.round(2).max(), 'nearest to the hollow', round(float(box.at(deep, grid).min()), 2), 'and to the outside', round(float(box.at(shell, grid).max()), 2))
np.savez(f'{HERE}/tmp/inner-bone.npz', **out)
