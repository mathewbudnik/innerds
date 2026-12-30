"""What the finished model measures: how far parts sink into one another, thickness of the cartilage by place, order of the vessels. Run after finish.py."""
import numpy as np
from scipy.spatial import cKDTree
from ligaments import Things
from mesh import TMP, Box, far, fill

z = np.load(f'{TMP}/final.npz')
raw = {n: np.load(f'{TMP}/{n}.npz') for n in ('ligaments', 'sheets', 'vessels', 'menisci', 'cartilage')}
T = Things()
shapes = {}
for src in raw.values():
    for k in src.files:
        if k.endswith('|f'):
            shapes[k[:-2]] = (src[k[:-2] + '|v'].astype(float), src[k])
blocks = {}
for k, (v, f) in shapes.items():
    b = Box(v.min(0) - 2, v.max(0) + 2, .5)
    blocks[k] = (b, far(fill(b, v, f), .5))
bones = ['femur bone', 'tibia bone', 'fibula', 'patella bone']
rows = []
for k, (v, f) in shapes.items():
    for b in bones:
        rows.append((-(T.d(v, [b]).min()), k, b))
    for o, (b, d) in blocks.items():
        if o == k:
            continue
        hi = b.lo + b.h * (np.array(b.n) - 1)
        m = ((v > b.lo) & (v < hi)).all(1)
        if m.any():
            e = -b.at(d, v[m]).min()
            if e > .3:
                rows.append((e, k, o))
for e, k, o in sorted(rows, reverse=True):
    if e > .3:
        print(f'{e:5.2f} mm: {k} in {o}')
C = raw['cartilage']
F, t = C['femoral-cartilage|v'], C['femoral-cartilage|thick']
def at(part, p):
    v, t = C[part + '|v'], C[part + '|thick']
    return round(float(t[cKDTree(v).query(np.array(p, float))[1]]), 2)
print('cartilage: femur bearing medial', at('femoral-cartilage', (-52, -80, 374)), 'lateral', at('femoral-cartilage', (-96, -80, 374)), 'groove', at('femoral-cartilage', (-80, -112, 392)), 'behind', at('femoral-cartilage', (-50, -48, 392)),
      'tibia medial', at('medial-tibial-cartilage', (-52, -80, 370)), 'lateral', at('lateral-tibial-cartilage', (-92, -78, 370)), 'patella most', round(float(C['patellar-cartilage|thick'].max()), 2))
