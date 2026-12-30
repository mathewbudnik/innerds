"""Measure what was built, for the notes on the page: python3 models/inside/stomach/check.py (after make.sh). Prints sizes in mm."""
import numpy as np
from scipy.spatial import cKDTree
from mesh import TMP, loops
from skin import FRAME, MIDDLE

z, F, W, B, V = (np.load(f'{TMP}/{k}.npz') for k in ('skin', 'fields', 'wall', 'bodies', 'vessels'))
P, f, zone, way, cardia = W['P'], z['f'], z['zone'], W['way'], F['from_cardia']


def inside(shell):
    """What a border holds between the inlet and the outlet, in ml."""
    g, v = f[(zone[f] == 0).all(1)], shell - shell.mean(0)
    out = np.einsum('ij,ij->', v[g[:, 0]], np.cross(v[g[:, 1]], v[g[:, 2]])) / 6
    for ring in loops(g):                                                    # two flat lids
        out += np.einsum('ij,ij->', np.broadcast_to(v[ring].mean(0), (len(ring), 3)), np.cross(v[np.roll(ring, -1)], v[ring])) / 6
    return abs(out) / 1000


body = zone == 0
print('holds (ml): outline', round(inside(P[0])), 'lining without folds', round(inside(P[6])))
q = (P[0][body] - MIDDLE) @ FRAME.T
print('stomach alone, square on: wide', np.ptp(q[:, 0]).round(), 'high', np.ptp(q[:, 1]).round(), 'deep', np.ptp(q[:, 2]).round(), '; upright', np.ptp(P[0][body][:, 2]).round())
far = P[0][body][::60]
print('longest straight line', np.linalg.norm(far[:, None] - far[None], axis=2).max().round())
top = P[0][body][:, 2].max()
notch = P[0][(cardia < 1) & body][:, 2]
print('top of the dome above the middle of the rim of the inlet', (top - np.median(notch)).round(1))
for name, lo, hi in (('dome', 25, 50), ('body', 80, 115), ('before the outlet', 165, 185)):
    m = body & (way > lo) & (way < hi) & (F['room'] > 0)
    d = np.linalg.norm(np.diff(P[:, m], axis=0), axis=2)
    d = np.median(d, axis=1)
    print(f'{name:18} coat {d[0]:.2f} lengthwise {d[1]:.2f} circular+oblique {d[2] + d[3]:.2f} submucosa {d[4]:.2f} lining {d[5]:.2f} all {np.median(np.linalg.norm(P[0, m] - P[6, m], axis=1)):.2f}')
for k in ('lesser', 'greater'):
    print(k, 'curve', round(float(np.linalg.norm(np.diff(V[f'{k}-c'], axis=0), axis=1).sum()), 1))
skin = cKDTree(P[0])
for i in V['ids']:
    p = V[f'path{i}']
    if p[:, 3].max() > 1.0:
        d = skin.query(p[:, :3])[0]
        print('vessel', i, V['kinds'][list(V['ids']).index(i)], V['wheres'][list(V['ids']).index(i)], 'wide', (2 * p[:, 3].max()).round(2), 'to', (2 * p[:, 3].min()).round(2), 'long', np.linalg.norm(np.diff(p[:, :3], axis=0), axis=1).sum().round(), 'off the wall', np.percentile(d, [5, 50, 95]).round(1).tolist())
