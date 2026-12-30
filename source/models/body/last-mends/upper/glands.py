"""The submandibular glands without the crater that was cut round a lymph node, and that node beside its gland (audit of 2026-12-29, head-nerves new 1). The gland gets back, round the crater only, the outline that head-mends drew for it
(routes.GLAND); the other neighbours are kept clear as before.  python3 models/body/last-mends/upper/glands.py [--write]"""
import re
from forks import *
sys.path.insert(1, f'{ROOT}/models/body/head-mends')
import routes as R
AVOID = re.compile(R.GLAND_AVOID.replace('|lymph', '')); new = {}


def outline(p, m):
    B = np.array(R.GLAND); B[:, 0] = B[:, 0] if m > 0 else 2 * R.MID - B[:, 0]; d = np.full(len(p), 1e3)
    for a, b in zip(R.GLAND_LINKS[0], R.GLAND_LINKS[1]): u = B[b, :3] - B[a, :3]; t = np.clip(((p - B[a, :3]) @ u) / (u @ u), 0, 1); d = smin(d, np.linalg.norm(p - B[a, :3] - t[:, None] * u, axis=1) - (B[a, 3] + (B[b, 3] - B[a, 3]) * t), 2.)
    return d


def around(p, lo, hi, skip, match=AVOID):
    """distance to the nearest neighbour"""
    d = np.full(len(p), 9.)
    for sid, s in WELDED.items():
        if s['part'] in skip or not match.search(f"{s['part']} {s['material']} {sid}"): continue
        v, f = full(sid)
        if (v.min(0) < hi + 4).all() and (v.max(0) > lo - 4).all(): f = f[((v[f].max(1) > lo - 9) & (v[f].min(1) < hi + 9)).all(1)]; d = np.minimum(d, field(v, f)(p, reach=9.)[0]) if len(f) else d
    return d


def cut_out(D, lo, st):
    """the surface D = 0 as a closed skin, thinned to a tenth of a millimetre"""
    a, b = nets(D, lo, st); a, b = largest(a, b); look = lambda s: map_coordinates(D, ((s - lo) / st).T, order=1, mode='nearest'); G_ = np.stack(np.gradient(D, st), -1); g = lambda s: unit(np.stack([map_coordinates(G_[..., j], ((s - lo) / st).T, order=1) for j in range(3)], 1))
    for _ in range(3): a = a - g(a) * look(a)[:, None]
    a, b, _ = thinned({'x': ('p', 'gland', a, b)}, 'gl', {'p': .12})['x']; times = np.unique(np.sort(np.vstack([b[:, [0, 1]], b[:, [1, 2]], b[:, [2, 0]]]), 1), axis=0, return_counts=True)[1]; assert (times == 2).all(), 'gland not closed'
    return a, b


for side, m, own in (('left', 1, 'FJ2766'), ('right', -1, 'FJ2768')):
    v, f = full(own); lymph = of(f'{side}-neck-lymph-nodes')[0]; lv, lf = full(lymph); node = np.array((30.6 * m - .3, -119.7, 1437.2)); st = .6; lo, hi = v.min(0) - 5, v.max(0) + 5; n = np.ceil((hi - lo) / st).astype(int) + 1; X = lo + np.stack(np.meshgrid(*(np.arange(q) for q in n), indexing='ij'), -1).reshape(-1, 3) * st
    F = field(v, f); d = F(X)[0]; far = np.linalg.norm((X - node) * (1, .75, 1), axis=1); w = 1 - ramp(far, 8.5, 13); near = w > 0; e = np.full(len(X), 9.); q = X[near]
    e[near] = np.maximum(outline(q, m), 1. - around(q, lo, hi, (f'{side}-submandibular-gland',))) + 6 * (1 - w[near]); D = gaussian_filter(smin(d, e, 1.5).reshape(n), 1.)
    a, b = cut_out(D, lo, st)
    # the node, and the lymph vessels at it, straight out of the filled gland
    N = field(a, b); close = np.linalg.norm(lv - node, axis=1); share = 1 - ramp(close, 6.5, 15); at = lv.copy()
    for _ in range(40):
        s = N(at, reach=9.); deep = np.minimum(s[0] - .1, 0) * (close < 15); i = deep.argmin()
        if deep[i] > -.05: break
        body = close < 6; way = unit((s[1][body] * (deep[body] < 0)[:, None]).sum(0) + 1e-9) if (deep[body] < -.05).any() else None
        if way is not None: at = at + way * share[:, None] * min(.3, -deep[body].min())
        else: k = np.exp(-(np.linalg.norm(at - at[i], axis=1) / 5) ** 2) * (close < 22); at = at + s[1][i] * k[:, None] * min(.3, -deep[i])
    # the room between the gland and the platysma is 4 mm: the nodes there lie flat on the gland, 0.55 of their thickness; 1.7 mm into it; the gland keeps the shallow bed that is left under them
    near_ = 1 - ramp(np.minimum(close, np.linalg.norm(lv - (26.5 * m - .3, -130, 1435.3), axis=1)), 7, 13); h, way = N(at, reach=9.); at = at - way * (np.clip(h, 0, 8) * .45 * near_)[:, None]; at = at - unit((at - lv)[close < 5].mean(0)) * 1.7 * near_[:, None]
    bed = np.full(len(X), 9.); bed[near] = field(at, lf)(q0 := X[near], reach=9.)[0]; D2 = D.ravel(); c = .1 - bed; k = 3.; w2 = np.clip(.5 + .5 * (c - D2) / k, 0, 1); D2 = np.where(near, D2 * (1 - w2) + c * w2 + k * w2 * (1 - w2) * w, D2)
    a, b = cut_out(gaussian_filter(D2.reshape(n), .8), lo, st); print(side, 'gland', len(f), '->', len(b), 'triangles; cubic cm', round(G.volume(v, f) / 1000, 2), '->', round(G.volume(a, b) / 1000, 2), '; grew by up to', round(float(F(a)[0].max()), 1), 'mm'); new[own] = a, b
    print(side, 'node moved by', np.round((at - lv)[close.argmin()], 1), 'most', round(float(np.linalg.norm(at - lv, axis=1).max()), 1), 'mm'); new[lymph] = at, lf
np.savez(f'{TMP}/glands.npz', **{f'{k}|{c}': q for k, s in new.items() for c, q in zip('vf', s)})
for k, s in new.items(): print(k, WELDED[k]['part']); compare(solids(k), s, skip=(WELDED[k]['part'],), over_new=new)
if '--write' in sys.argv:
    for piece in ('head-mends', 'head-vessels'):
        P = f'{ROOT}/models/body/{piece}/reshaped.npz'; held = dict(np.load(P))
        for k, (v, f) in new.items():
            key = ':'.join(k.split(':')[:2])
            if f'{key}|v' in held: held[f'{key}|v'], held[f'{key}|f'] = v / 1000, f.astype(np.int32); print('wrote', key, 'in', piece)
        np.savez_compressed(P, **held)
