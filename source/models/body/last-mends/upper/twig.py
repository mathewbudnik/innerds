"""The twig of the anterior circumflex humeral artery that goes into the head of the humerus at the upper end of the groove came out of the bone again as a loose crumb: from the place where it enters, it now stays in the bone, both sides
(audit of 2026-12-29, vessels-limbs new 11).  python3 models/body/last-mends/upper/twig.py [--write]"""
from forks import *
new = {}
for side, sid, m in (('left', 'FJ2212', 1), ('right', 'FJ2264', -1)):
    v, f = full(sid); H = field(*full(of(f'{side}-humerus')[0])); up = ramp(v[:, 2], 1325.5, 1328.5) * (v[:, 1] > -96); q = v.copy()
    i = np.flatnonzero((v[:, 2] > 1322) & (v[:, 1] > -98) & (H(v, reach=9.)[0] < 6)); D2 = ((v[i][:, None] - v[i][None]) ** 2).sum(2); near = D2 < 2.2 ** 2; w = np.exp(-D2 / 2 / 1.5 ** 2)
    for _ in range(6): d, g = H(q[i], reach=9.); need = np.where(near, (np.maximum(0, d + .9) * up[i])[None], 0).max(1); q[i] -= w @ (g * need[:, None]) / w.sum(1)[:, None]     # whole rings move together, so that the twig is not folded
    n = lambda x: np.cross(x[f[:, 1]] - x[f[:, 0]], x[f[:, 2]] - x[f[:, 0]]); m0, m1 = n(v), n(q); print('  triangles turned over', int(((m0 * m1).sum(1) < 0).sum()), 'volume %.2f -> %.2f mm3' % (G.volume(v, f), G.volume(q, f)))
    top = up > .5; print(side, 'highest over the bone', H(v[top])[0].max().round(2), '->', H(q[top])[0].max().round(2), 'mm; moved by up to', np.linalg.norm(q - v, axis=1).max().round(2)); new[sid] = q, f; compare((v, f), (q, f), skip=(f'{side}-shoulder-arteries', f'{side}-humerus'))
t = thinned({k: (WELDED[k]['part'], 'artery', *s) for k, s in new.items()}, 'twig'); S = scene([k for k in of('right-humerus', 'right-scapula', 'right-shoulder-arteries') if k not in t], {'FJ2264': ('artery', t['FJ2264'])})
L = scene([k for k in of('left-humerus', 'left-scapula', 'left-shoulder-arteries') if k not in t], {'FJ2212': ('artery', t['FJ2212'])})
render([('shots/up/s3.png', S, (-20, 5, .07, -.172, -.098, 1.322)), ('shots/up/s4.png', L, (20, 5, .07, .172, -.098, 1.322))], 520)
if '--write' in sys.argv:
    P = f'{ROOT}/models/body/joints-upper/reshaped.npz'; held = dict(np.load(P))
    for k, (v, f) in new.items(): held[f'{k}|v'], held[f'{k}|f'] = v / 1000, f.astype(np.int32)
    np.savez_compressed(P, **held); print('wrote', P)
