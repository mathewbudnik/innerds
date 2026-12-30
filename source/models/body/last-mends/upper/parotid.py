"""The left parotid gland, evened out for 9 mm round the place at the front edge of its front lobe where a crease in the skin turned the light over by 78 degrees between two triangles that are nearly flat to each other (audit of 2026-12-29, head-nerves new 2).
python3 models/body/last-mends/upper/parotid.py [--write]"""
from forks import *
sid = of('left-parotid-gland')[0]; v, f = full(sid); at = np.array((62.2, -118.3, 1481.5)); far = np.linalg.norm(v - at, axis=1); w = 1 - ramp(far, 4., 9.)
e = np.unique(np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0); n = np.bincount(e.ravel(), minlength=len(v))[:, None]; q = v.copy()
for i in range(60):
    s = np.zeros_like(q); np.add.at(s, e[:, 0], q[e[:, 1]]); np.add.at(s, e[:, 1], q[e[:, 0]]); q = q + (s / n - q) * w[:, None] * (.5 if i % 2 == 0 else -.51)
print('moved by up to', np.linalg.norm(q - v, axis=1).max().round(2), 'mm; points', int((w > .01).sum())); compare((v, f), (q, f), skip=('left-parotid-gland',))
t = thinned({sid: ('left-parotid-gland', 'gland', q, f)}, 'pa')[sid]; way = np.cross(t[0][t[1][:, 1]] - t[0][t[1][:, 0]], t[0][t[1][:, 2]] - t[0][t[1][:, 0]]); flat = unit(way); d = np.einsum('tcx,tx->tc', t[2][t[1]], flat)
for a, c in np.argwhere(d < .2): print('  askew', t[0][t[1][a, c]].round(1), flat[a].round(2))
c = {sid: ('gland', t)}; render([('shots/up/pa2.png', scene((), c), (60, 0, .08, .062, -.105, 1.482))], 560)
if '--write' in sys.argv:
    P = f'{ROOT}/models/body/organs/reshaped.npz'; held = dict(np.load(P)) if os.path.exists(P) else {}; held['organs:left-parotid-gland|v'], held['organs:left-parotid-gland|f'] = q / 1000, f.astype(np.int32); np.savez_compressed(P, **held); print('wrote', P)
