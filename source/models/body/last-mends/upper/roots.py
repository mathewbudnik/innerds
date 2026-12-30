"""The right common carotid and both internal jugulars are laid into the great vessel that they spring from by the same step that joins the great vessels of the source (TRUNKS in prepare.py): the shape that head-vessels made goes
in the place of the source's own one, so that trunk and branch come out as one smooth skin. Run from the project root:  python3 models/body/last-mends/upper/roots.py"""
from kit import *
P = f'{ROOT}/models/body/head-vessels/reshaped.npz'; held = dict(np.load(P)); none = np.zeros((0, 3))
for part, own, rest in (('right-carotid-artery', 'FJ3564', ['FJ1682']), ('right-jugular-vein', 'FJ3585', []), ('left-jugular-vein', 'FJ3485', [])):
    v, f = full([s for s in of(part) if s.startswith('head-vessels:')][0]); held[f'{own}|v'], held[f'{own}|f'] = (v / 1000).astype('f8'), f.astype(np.int32)
    for k in rest + [f'head-vessels:{part}']: held[f'{k}|v'], held[f'{k}|f'] = none.astype('f8'), none.astype(np.int32)
np.savez_compressed(P, **held); print(sorted({k[:-2] for k in held}))

# The external jugulars end as wide as the vein that they run into, so that their rim came out of it as a ragged foot: their last 9 mm narrow to 0.55 and end inside it
new = {}
for side, x, axis, top, low in (('left', 48, (48.4, -109.7), 1354., 1346.), ('right', -49, (-49.5, -112.6), 1351.5, 1343.4)):
    sid = [s for s in of(f'{side}-external-jugular-vein') if s.startswith('head-vessels:')][0]; v, f = full(sid); near = (abs(v[:, 0] - x) < 7) & (abs(v[:, 1] - axis[1]) < 7) & (v[:, 2] < top)
    t = np.clip((top - v[:, 2]) / (top - low), 0, 1) * near; t = t * t * (3 - 2 * t); q = v.copy(); mid = np.array([v[near & (v[:, 2] < top - 2)][:, :2].mean(0)])
    q[:, :2] += ((mid - v[:, :2]) * .45 + (np.array(axis) - mid)) * t[:, None]; new[sid] = q, f; held[f'head-vessels:{side}-external-jugular-vein|v'], held[f'head-vessels:{side}-external-jugular-vein|f'] = q / 1000, f.astype(np.int32)
    vein = field(*full([s for s in of(f'{side}-subclavian-vein')][0])); d = lambda p: vein(p)[0]; end = lambda p: p[near & (v[:, 2] < low + .6)]; print(side, 'end in the vein by', (-d(end(v))).min().round(2), '->', (-d(end(q))).min().round(2), 'mm at its worst point')
np.savez_compressed(P, **held)
