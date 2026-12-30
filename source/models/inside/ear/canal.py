"""The hollow of the ear canal: the lump of the scan inside, an oval tube outside, ending on the ring of the drum.
Writes tmp/canal.npz, read by bone.py and outer.py. Run after middle.py: python3 models/inside/ear/canal.py"""
import json, os, sys
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from contour import Box, distance
from rods import carried, flow, unit

HERE = os.path.dirname(os.path.abspath(__file__))
SHAPES = 'research/inside/ear/shapes'
g = json.load(open(f'{SHAPES}/guide-lines.json'))
L = g.get('lines', g)
ramp = lambda x, a, b: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
line = np.array(L['ear-canal']['points'], float)
C = np.load(f'{SHAPES}/openear-zeta/ear-canal.npz')
cb = Box((-36, -10.5, -13), (-1.6, 8, 7.4), .17)
lump = distance(C['v'].astype(float), C['f'].astype(int), cb, 3.2)
lump = nd.gaussian_filter(lump, .45 / cb.step)
path, k = flow(np.vstack([line, line[-1] + (line[-1] - line[-2]) * .6]), 160)
t, a, u = carried(path, (0, .28, 1))                                         # its longer way across stands nearly upright
P = cb.points()
_, i = cKDTree(path).query(P.reshape(-1, 3), workers=3)
d = P.reshape(-1, 3) - path[i]
x_at = path[i, 0]
tall, broad = np.interp(x_at, [-36, -31.5, -25, -20], [5.4, 4.4, 4.3, 5.2]), np.interp(x_at, [-36, -31.5, -25, -20], [4.6, 3.4, 3.1, 3.3])
q = np.sqrt((np.einsum('ij,ij->i', d, u[i]) / tall) ** 2 + (np.einsum('ij,ij->i', d, a[i]) / broad) ** 2)
oval = ((q - 1) * np.sqrt(tall * broad)).reshape(cb.shape)
mix = ramp(P[..., 0], -18.5, -23.5)
lumen = lump * (1 - mix) + oval * mix                                        # below zero inside the canal as the bone leaves it
lumen = nd.gaussian_filter(lumen.astype(np.float32), .25 / cb.step)
ring = np.load(f'{HERE}/tmp/middle.npz')['ring'].astype(float)
OUT = unit([-.67, -.47, -.58])
UP = unit(np.array([0, 0, 1]) - OUT * OUT[2])
RIGHT = np.cross(UP, OUT)
M = np.array([-6.25, -2.81, -4.31])
r = ring - M
angle = np.arctan2(r @ UP, r @ RIGHT)
o = np.argsort(angle)
R = P - M
th = np.arctan2(R @ UP, R @ RIGHT)
height = R @ OUT - np.interp(th, angle[o], (r @ OUT)[o], period=2 * np.pi)   # how far out from the ring of the drum
round_ = np.hypot(R @ RIGHT, R @ UP) - np.interp(th, angle[o], np.hypot(r @ RIGHT, r @ UP)[o], period=2 * np.pi)
close = 1 - ramp(height, .3, 2.2)
lumen = np.where(abs(height) < 3.5, lumen * (1 - close) + round_ * close, lumen).astype(np.float32)      # it ends on the ring
side = np.degrees(np.arctan2(np.einsum('ij,ij->i', d, u[i]), np.einsum('ij,ij->i', d, a[i]))).reshape(cb.shape)
if (a[80] @ [0, -1, 0]) < 0:
    side = (180 - side + 180) % 360 - 180                                    # 0 in front, 90 above, 180 behind, -90 below
along = k[np.linalg.norm(path - line[-1], axis=1).argmin()] - k[i].reshape(cb.shape)      # how far in from the floor of the bowl
np.savez(f'{HERE}/tmp/canal.npz', low=cb.low, high=cb.high, step=cb.step, lumen=lumen, height=height.astype(np.float32), side=side.astype(np.float32), along=along.astype(np.float32))
print('canal', cb.shape, 'length', round(float(k[np.linalg.norm(path - line[-1], axis=1).argmin()]), 1))
