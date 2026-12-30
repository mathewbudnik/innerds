"""The lower end of the pharynx a little further out where two chips of the cricoid cartilage came through it, at (+-.015, -.095, 1.40) (audit of 2026-12-29, organs-chest new 6).  python3 models/body/last-mends/upper/pharynx.py [--write]"""
from kit import *
FAR = float(os.environ.get('FAR', 2.0)); new = {}
for k in ('FJ2740', 'FJ2752'):     # the outer layer only: the inner one and the seam keep their thinning
    v, f = full(k); q = v.copy()
    for m in (1, -1): r = ((v - (14.8 * m, -94.8, 1399.5)) / (4, 4, 5)) ** 2; q += np.maximum(0, np.exp(-r.sum(1) / 2) - .05)[:, None] * FAR * np.array((.6 * m, .8, 0)) * (v[:, 0] * m > 5)[:, None]
    new[k] = q, f; print(k, 'moved by up to', np.linalg.norm(q - v, axis=1).max().round(2)); compare((v, f), (q, f), skip=('pharynx',))
t = thinned({k: ('pharynx', 'muscle', *s) for k, s in new.items()}, 'pharynx'); S = scene([k for k, x in WELDED.items() if x['part'] in ('pharynx', 'larynx') and k not in t], {k: ('muscle', s) for k, s in t.items()})
render([('shots/up/pd0.png', S, (180, 5, .1, 0, -.09, 1.40)), ('shots/up/pd1.png', S, (215, 5, .06, .015, -.095, 1.40)), ('shots/up/pd2.png', S, (145, 5, .06, -.015, -.095, 1.40))], 560)
if '--write' in sys.argv:
    P = f'{ROOT}/models/body/joints-upper/reshaped.npz'; held = dict(np.load(P))
    for k, (v, f) in new.items(): held[f'{k}|v'], held[f'{k}|f'] = v / 1000, f.astype(np.int32)
    np.savez_compressed(P, **held); print('wrote', P)
