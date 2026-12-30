"""What this model measures, for the notes on the page: python3 check.py"""
import numpy as np
from scipy.spatial import cKDTree
from gland import AXES, block
from lines import load
from mesh import TMP, run

L, z = load()
b, d, sheet = block()
for k, (p, r, part) in L.items():
    s = run(p); m = len(r)
    print(f'{k:24}{part:30} long {s[-1]:6.1f}  wide {2*r[m//10]:5.2f} {2*np.median(r):5.2f} {2*r[-m//10]:5.2f}')
duct, r, _ = L['pancreatic duct']
s = run(duct)
t = np.gradient(duct, axis=0); t /= np.linalg.norm(t, axis=1)[:, None]
print('gland: front to back (y), and across, along the duct')
for x in (-35, -25, -12, -6, 0, 6, 15, 25, 35, 45, 55, 65, 75, 85):
    i = np.argmin(np.abs(duct[:, 0] - x)); c = duct[i]
    y = np.arange(-30, 30, .25); q = c + np.outer(y, [0, 1, 0]); inn = b.at(d, q) < 0
    def span(way):
        q = b.at(d, c + np.outer(y, way)) < 0; m = len(y) // 2; lo = hi = m
        while lo > 0 and q[lo - 1]: lo -= 1
        while hi < len(y) - 1 and q[hi + 1]: hi += 1
        return (hi - lo) * .25
    up = np.cross(t[i], [0, 1, 0]); up /= np.linalg.norm(up); back = np.cross(up, t[i])
    print(f'  x {x:4} along {s[i]:5.0f}  y {span(np.array([0,1.,0])):5.1f}  square to the duct {span(back):5.1f}  high {span(up):5.1f}')
G = np.load(f'{TMP}/gland.npz')
V = {k.split('/')[0]: G[k] for k in G.files if k.endswith('/v')}
allv = np.concatenate(list(V.values())); print('whole gland box', np.ptp(allv, axis=0).round())
def volume(k):
    v, f = V[k].astype(float) - V[k].mean(0), G[f'{k}/f']
    return np.einsum('ij,ij->', v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])) / 6000
print('volume of the gland, its nine finished pieces added up:', round(sum(volume(k) for k in V), 1), 'cm3   (the smooth body before the lobules are cut in:', round((d < 0).sum() * b.h ** 3 / 1000, 1), ')')
h = np.concatenate([V[k] for k in ('head', 'head-front', 'uncinate-process')]); print('head box', np.ptp(h, axis=0).round())
n = np.concatenate([V[k] for k in ('neck', 'neck-front')]); print('neck box', np.ptp(n, axis=0).round())
B = np.load(f'{TMP}/bowel.npz'); v = np.concatenate([B[k] for k in B.files if k.endswith('/v')]); print('duodenum box', np.ptp(v, axis=0).round())
C = np.load(f'{TMP}/bowel_line.npz'); print('duodenum: widest', round(2 * C['R'].max(), 1), 'median', round(2 * np.median(C['R']), 1))
# overlaps of the finished tubes with each other, and with the bowel
ks = list(L); from itertools import combinations
for a, c in combinations(ks, 2):
    dd, j = cKDTree(L[c][0]).query(L[a][0]); o = (L[a][1] + L[c][1][j] - dd).max()
    if o > .05 and dd.min() > 0: print('meets', a, '/', c, round(float(o), 2))
