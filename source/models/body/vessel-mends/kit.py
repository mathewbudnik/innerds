"""What the stages of build.py share: keep a result for both sides, take shapes along with a line that is bent, say how a line lies."""
from look import *
TWIN = {}                                                                                  # left shape id: right shape id, filled by the stages


def bend(x, P, Q, r, reach=25., scale=None):
    """points x moved with the line P (half-widths r) when it is bent into Q. What stands off the line, such as a branch, follows less and less, over `reach` mm"""
    y, at = carried(x, P, Q, scale); k = np.arange(len(P)); C = np.stack([np.interp(at, k, P[:, j]) for j in range(3)], 1); off = np.linalg.norm(x - C, axis=1) - np.interp(at, k, np.broadcast_to(r, (len(P),))) * 1.15; return x + (y - x) * (1 - ease(off, .3, reach))[:, None]


def store(stage, key, v, f, kind, part): keep('reshaped' if not key.startswith('new:') else 'new', f'{stage}~{key.replace(":", "+").replace("*", "-")}', **{key + '|v': v, key + '|f': f, key + '|kind': kind, key + '|part': part})


def pair(stage, keys, part, kind, make, after=None):
    """make(v, f) on the left shape and on the mirrored right one. keys: 'left right'; part: with $ for the side; after: the earlier stage whose result is taken up"""
    out = []
    for key, side, s in zip(keys.split(), ('left', 'right'), (1, -1)):
        v, f = source(key) if after is None else (lambda z: (z[key + '|v'], z[key + '|f']))(np.load(f'{HERE}/tmp/reshaped/{after}~{key}.npz')); a, b = make(v * [s, 1, 1], f[:, ::s]); store(stage, key, a * [s, 1, 1], b[:, ::s], kind, part.replace('$', side)); out.append((a, b)); q = sound(a, b); move = f'moved {np.linalg.norm(a - v * [s, 1, 1], axis=1).max():.1f}' if len(a) == len(v) else f'{len(f)} -> {len(b)} faces'
        print(f'  {key} {side}: {move}', {k: w for k, w in q.items() if w and k != 'volume'}, 'volume', round(G.volume(v, f)), '->', round(q['volume']), 'crossings', crossings(a, b))
    return out


def new(stage, name, part, kind, v, f, mirrored=True):
    """a new object for the left side, and its mirror image; name: shown in the pieces' list"""
    v, f = weld(v, f)
    if G.volume(v, f) < 0: f = f[:, ::-1]
    print(f'  new {name}: {len(f)} faces', sound(v, f), 'crossings', crossings(v, f))
    for side, s in (('left', 1), ('right', -1))[:2 if mirrored and '$' in part else 1]: store(stage, f'new:{side}-{name}' if '$' in part else f'new:{name}', v * [s, 1, 1], f[:, ::s], kind, part.replace('$', side))


def crossings(v, f, which=False):
    """number of pairs of edge and face of one mesh that cut one another; which: their corners"""
    e = np.unique(np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0); T = v[f]; c = T.mean(1); R = np.linalg.norm(T - c[:, None], axis=2).max(1); a, b = v[e[:, 0]], v[e[:, 1]]; m = (a + b) / 2; L = np.linalg.norm(b - a, axis=1) / 2; tr = cKDTree(c); n = 0; hit = []; big = np.percentile(R, 99.5)
    for S in np.array_split(np.arange(len(e)), max(1, len(e) // 4000)):
        for big_, idx in ((False, None),):
            near = tr.query_ball_point(m[S], L[S] + R.max() if R.max() < 6 else L[S] + big); I = np.repeat(S, [len(x) for x in near]); J = np.concatenate([np.array(x, int) for x in near]) if len(near) else np.zeros(0, int)
            ok = (np.linalg.norm(m[I] - c[J], axis=1) < L[I] + R[J]) & (e[I, 0][:, None] != f[J]).all(1) & (e[I, 1][:, None] != f[J]).all(1); I, J = I[ok], J[ok]
            if not len(I): continue
            o, d = a[I], b[I] - a[I]; p = T[J, 0]; e1, e2 = T[J, 1] - p, T[J, 2] - p; h = np.cross(d, e2); det = (e1 * h).sum(1); det = np.where(np.abs(det) < 1e-12, 1e-12, det); s = o - p; u = (s * h).sum(1) / det; q = np.cross(s, e1); w = (d * q).sum(1) / det; t = (e2 * q).sum(1) / det; x = (u > 1e-6) & (w > 1e-6) & (u + w < 1 - 1e-6) & (t > 1e-6) & (t < 1 - 1e-6); n += int(x.sum()); hit += [e[I[x]].ravel(), f[J[x]].ravel()]
    return np.unique(np.concatenate([np.zeros(0, int), *hit])) if which else n


def slot(T, places):
    """indices of the places nearest to some points on a line"""
    return [G.nearest(T, p)[0] for p in places]


def way(pts, step=1.): return G.spline(np.asarray(pts, float), step)


def blended(P, Q, a, b, soft):
    """the line P with Q in its place between a and b (indices), eased over `soft` places at both ends; same number of places"""
    i = np.arange(len(P)); w = ease(i, a, a + soft) * (1 - ease(i, b - soft, b)); return P + (Q - P) * w[:, None]


def drawn(P, r, n=8, step=None, start='flat', end='round'):
    """a tube whose sections stand closer where the line bends or the width changes; step: farthest apart, mm"""
    P = np.asarray(P, float); s = G.arc(P); t = G.tangent(G.soften(P, 2)); kap = np.linalg.norm(np.gradient(t, axis=0), axis=1) / np.maximum(np.gradient(s), 1e-6); r = np.broadcast_to(r, (len(P),)).astype(float); far = step or 3.2 * r.max() + 3.; want = np.minimum(far, np.sqrt(8 * .07 * np.maximum(r, .5) / np.maximum(kap, 1e-4))); want = np.maximum(want, r * .9)
    g = np.r_[0, np.cumsum(np.diff(s) / ((want[1:] + want[:-1]) / 2))]; m = max(3, int(np.ceil(g[-1])) + 1); return tube(P, r, n, np.interp(np.linspace(0, g[-1], m), g, np.arange(len(P))), start, end)


def joined(parts):
    V, F, n = [], [], 0
    for v, f in parts: V.append(v); F.append(f + n); n += len(v)
    return np.vstack(V), np.vstack(F)


def below_skin(R, P, depth, turns=10):
    """points moved until they lie at the given depth under the outer face of the skin"""
    P = np.array(P, float); depth = np.broadcast_to(depth, (len(P),))
    for _ in range(turns): d, g = R.under(P); P += g * np.clip(depth - d, -4, 4)[:, None]
    return P


def run_on(v, f, X, r, cap=5, sides=12, ref=None):
    """the tube v, f cut where the line X begins and led on along it: the first places of X slide onto the middle and the width that the tube has there"""
    P = np.asarray(X, float).copy(); r = np.broadcast_to(r, (len(P),)).astype(float); t = unit(P[1] - P[0]); c = min(cuts(v, f, P[0], t), key=lambda c: np.linalg.norm(c[1] - P[0])); s = G.arc(P); w = ease(s, 0, 8); P += np.outer(1 - w, c[1] - P[0]); r0 = (c[0] / np.pi) ** .5; return lengthened(v, f, P[0], t, P, r0 * (1 - w) + r * w, cap, sides=sides, ref=ref)


def each(stage, key, make):
    """make(v, f) on one shape as it stands after the stages before (or as the source has it)"""
    M = made(); v, f = M[key][:2] if key in M else source(key); part, kind = where(key); a, b = make(v, f); store(stage, key, a, b, kind, part); q = sound(a, b)
    print(f'  {key} {part}:', f'moved {np.linalg.norm(a - v, axis=1).max():.1f}' if len(a) == len(v) else f'{len(f)} -> {len(b)} faces', {k: w for k, w in q.items() if w and k != 'volume'}, 'volume', round(G.volume(v, f)), '->', round(q['volume']), 'crossings', crossings(a, b), 'before', crossings(v, f)); return a, b


def where(key):
    """(part, kind) of a source shape on the page"""
    if ':' in key: return key.split(':')[1], 'nerve'
    return next((q, kind) for q, p in bp3d_parts().items() for s, kind in p['shapes'] if s == key)


def now(key):
    """a shape as it stands after the stages before"""
    M = made(); return M[key][:2] if key in M else source(key)


def redraw(stage, key, tubes):
    """a source shape drawn anew as [(line, half-widths, corners, start, end)]"""
    v, f = joined([drawn(P, r, n, start=a, end=b) for P, r, n, a, b in tubes]); old = now(key); part, kind = where(key); store(stage, key, v, f, kind, part); q = sound(v, f); print(f'  {key} {part}: drawn anew, {len(old[1])} -> {len(f)} faces', {k: w for k, w in q.items() if w and k != 'volume'}, 'volume', round(G.volume(*old)), '->', round(q['volume']), 'crossings', crossings(v, f))


def redrawn(v, f, n=9, soft=2):
    """separate tubes of a shape that have come to fold over themselves in a bend are drawn anew along their middle, with the widths they have"""
    b = bodies(v, f); out, told = [], []
    for u in np.unique(b[f[:, 0]]):
        a = compact(v, f[b[f[:, 0]] == u])
        if len(a[0]) > 60 and crossings(*a):
            L = G.centre_line(a, step=1.); P, r = middle(*a, L[0], L[-1]); s = G.arc(P); r = np.maximum(r, np.interp(s, [0, 2, s[-1] - 2, s[-1]], [r[3], 0, 0, r[-4]])); P, r = G.soften(P, soft), G.soften(r[:, None], 3)[:, 0]; a = drawn(P, r, n); told.append((P[len(P) // 2].round(0).tolist(), crossings(*a)))
        out.append(a)
    return joined(out), told


def unfolded(stage, key, n=9, soft=2):
    w, told = redrawn(*now(key), n, soft)
    if told: print('   drawn anew, tubes at and crossings left', told); each(stage, key, lambda *_: w)


def unflat(v, f):
    """the shortest edges of faces without an area are closed up"""
    v, f = v.copy(), f.copy()
    while True:
        a = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1); i = int(a.argmin())
        if a[i] > 1e-5: return compact(v, f)
        t = f[i]; e = [np.linalg.norm(v[t[n]] - v[t[n - 1]]) for n in range(3)]; n = int(np.argmin(e)); f[f == t[n]] = t[n - 1]; f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]


def end_of(P, V):
    """true end and direction of a tube with the points V: the last places of a middle line curl up inside a blunt end"""
    k = min(5, len(P) // 3); o = P[-1 - k]; t = unit(o - P[max(0, len(P) - 1 - k - 7)]); x = V - o; h = x @ t; m = (h < 9) & (np.linalg.norm(x - h[:, None] * t, axis=1) < 6); return o + t * h[m].max(), t


def beside(R, r, rules, others, keep=0, room=.35, cover=1.):
    """pushes for geom.settle: everything in the room R, and other lines [(points, half-widths)] that are not in it yet; nothing for the first `keep` places"""
    def near(P):
        C = [c[:4] for c in R.touching(P, r, rules)]
        d, g = R.under(P); x = r + cover - d; m = x > 0
        if m.any(): C.append((np.nonzero(m)[0], x[m], g[m], np.full(m.sum(), 14.)))
        for L, q in others:
            d, k = cKDTree(L).query(P); x = r + q[k] + room - d; m = x > 0
            if m.any(): C.append((np.nonzero(m)[0], x[m], unit(P[m] - L[k[m]]), np.full(m.sum(), 9.)))
        C = [tuple(y[c[0] >= keep] for y in c) for c in C]; C = [c for c in C if len(c[0])]
        return tuple(np.concatenate([c[j] for c in C]) for j in range(4)) if C else (np.zeros(0, int), np.zeros(0), np.zeros((0, 3)), np.zeros(0))
    return near
