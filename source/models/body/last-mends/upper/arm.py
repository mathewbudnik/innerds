"""The medial cutaneous nerve of the forearm beside the basilic vein instead of inside it, 7 cm round the elbow, both sides (audit of 2026-12-29, vessels-limbs new 4 and V18). The shape belongs to vessel-mends, so it goes into for-the-team.npz here.
python3 models/body/last-mends/upper/arm.py"""
from forks import *
sys.path.insert(1, TMP)
from nv import cut


def sliced(v, f, who, z):
    """rows of points put into the triangles `who` where they cross the height z, so that they can bend there"""
    v, new, F = list(v), {}, []
    def on(a, b):
        k = (min(a, b), max(a, b))
        if k not in new: a, b = k; t = (z - v[a][2]) / (v[b][2] - v[a][2]); new[k] = len(v); v.append(v[a] + (v[b] - v[a]) * t)
        return new[k]
    for t, w in zip(f.tolist(), who):
        s = [v[i][2] > z for i in t]
        if not w or all(s) or not any(s): F.append(t); continue
        k = next(i for i in range(3) if s[i] != s[i - 1] and s[i] != s[(i + 1) % 3]); a, b, c = t[k], t[(k + 1) % 3], t[(k + 2) % 3]; p, q = on(a, b), on(a, c); F += [[a, p, q], [p, b, c], [p, c, q]]
    return np.array(v), np.array(F)


Z = np.arange(1090, 964, -4.)


def way(side, m, old):
    """the middle of the nerve at each height: clear of the vein, the muscles, the bone and the skin (whose triangles face inward), as near to its old place and as straight as that allows"""
    lo, hi = np.array((min(166 * m, 196 * m), -95, 960.)), np.array((max(166 * m, 196 * m), -60, 1095.)); near = lambda sid: near_all([sid], lo, hi)
    touch = lambda sid: (full(sid)[0].min(0) < hi).all() and (full(sid)[0].max(0) > lo).all()
    vein = near_all([k for k in of(f'{side}-basilic-vein') if touch(k)], lo, hi); skin = near([k for k, x in WELDED.items() if x['part'] == 'skin'][0]); flesh = [near(k) for k, x in WELDED.items() if (x['material'] == 'muscle' or x['part'] == f'{side}-humerus') and x['part'].startswith(side) and touch(k)]
    c = np.stack(np.meshgrid(np.arange(-6, 6.1, .5), np.arange(-7, 7.1, .5), indexing='ij'), -1).reshape(-1, 2); K = []; short = lambda d, want: np.maximum(0, want - d) ** 2
    for z, o in zip(Z, old): p = np.c_[c + o, np.full(len(c), z)]; K.append(40 * short(vein(p, reach=9.)[0], 1.3) + .8 * short(np.min([q(p, reach=9.)[0] for q in flesh], 0), .6) + 40 * short(skin(p, reach=20.)[0], 1.35) + .01 * (c ** 2).sum(1))
    for i in (0, 1, -1, -2): K[i] = np.where((c ** 2).sum(1) < .1, 0, 1e6)
    step = ((c[:, None] - c[None]) ** 2).sum(2) * .5; best, back = K[0], []
    for k in K[1:]: t = best[:, None] + step; j = t.argmin(0); back.append(j); best = t[j, np.arange(len(c))] + k
    i = [best.argmin()]
    for j in back[::-1]: i.append(j[i[-1]])
    go = c[np.array(i[::-1])]; print('  cost of the way', best.min().round(2), 'with the old one', sum(k[((c) ** 2).sum(1).argmin()] for k in K).round(2)); go[1:-1] = .25 * go[:-2] + .5 * go[1:-1] + .25 * go[2:]; return go


def near_all(ids, lo, hi):
    v, f = join([full(k) for k in ids]); f = f[((v[f].max(1) > lo - 9) & (v[f].min(1) < hi + 9)).all(1)]; return field(v, f) if len(f) else (lambda p, reach: (np.full(len(p), reach), None))

out, new, path = {}, {}, None
for side, m in (('right', -1), ('left', 1)):     # the left one takes the mirror image of the way found on the right, where the two arms are alike to a millimetre
    sid = of(f'{side}-brachial-plexus')[0]; v, f = full(sid); vein = field(*join([full(k) for k in of(f'{side}-basilic-vein')])); old = np.array([np.mean([c[0] for c in cut(v, f, z, 180 * m)], 0) for z in Z]); go = way(side, m, old) if path is None else (path * (-1, 1) - old) * np.minimum(1, np.minimum(np.arange(len(Z)), np.arange(len(Z))[::-1]) / 4)[:, None]; path = old + go
    q, g = v, f; here = lambda q, g: (abs(q[g][:, :, 0] - 181 * m) < 14).all(1) & (q[g][:, :, 1] < -60).all(1) & (q[g][:, :, 2].max(1) > 962) & (q[g][:, :, 2].min(1) < 1092)
    for z in np.arange(964.3, 1091, 3.4): q, g = sliced(q, g, here(q, g), z)
    i = (abs(q[:, 0] - 181 * m) < 14) & (q[:, 1] < -60) & (q[:, 2] > 962) & (q[:, 2] < 1092); from scipy.interpolate import PchipInterpolator; P = PchipInterpolator(Z[::-1], go[::-1]); w = q.copy(); w[i, :2] += P(np.clip(q[i, 2], Z[-1], Z[0]))
    new[sid] = w, g; e = np.unique(np.sort(np.vstack([g[:, [0, 1]], g[:, [1, 2]], g[:, [2, 0]]]), 1), axis=0, return_counts=True)[1]; print(side, 'points', len(v), '->', len(w), 'closed', (e == 2).all() == (np.unique(np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0, return_counts=True)[1] == 2).all(), 'moved by up to', np.linalg.norm(go, axis=1).max().round(1), 'mm; into the vein', (-vein(v[(v[:, 2] < 1092) & (abs(v[:, 0]) < 193)], reach=9.)[0].min()).round(2), '(points only) ->', (-vein(w[i], reach=9.)[0].min()).round(2))
    compare((q, g), (w, g), skip=(f'{side}-brachial-plexus',)); key = ':'.join(sid.split(':')[:2]); out[f'{key}|v'], out[f'{key}|f'] = w / 1000, g.astype(np.int32)
P = f'{HERE}/for-the-team.npz'; held = dict(np.load(P)) if os.path.exists(P) else {}; held.update(out); np.savez_compressed(P, **held); print('wrote', sorted(out))
t = thinned({k: (WELDED[k]['part'], 'nerve', *s) for k, s in new.items()}, 'arm')
jobs = []
for side, m in (('left', 1), ('right', -1)):
    k = of(f'{side}-brachial-plexus')[0]; rest = of(f'{side}-basilic-vein', f'{side}-humerus', f'{side}-ulna', f'{side}-radius'); cam = (-10 * m - 20 * m, 5, .13, .18 * m, -.076, 1.03); jobs += [(f'shots/up/n{side}0.png', scene(rest + [k]), cam), (f'shots/up/n{side}1.png', scene(rest, {k: ('nerve', t[k])}), cam)]
render(jobs, 560)
