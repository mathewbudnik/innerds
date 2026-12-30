"""Ligaments and discs of the spine, shoulder, elbow, wrist and jaw, with the band at the back of the wrist, the two small bones of the thumb and a tendon end that holds one of them.

    python3 models/body/joints-upper/build.py                 builds everything and writes joints-upper.glb (Blender only writes the file) and reshaped.npz
    python3 models/body/joints-upper/bands.py                 builds the ligaments that were added on 2026-12-29 (canal, dens, jaw, rim of the socket, bursa)
    python3 models/body/joints-upper/build.py shoulder wrist  builds only these and writes the files with the others as last built (kept in tmp/pieces and tmp/moved)

How: a ligament is a sheet of fibres between two lines of attachment on this body's own bones. The lines were chosen on the bones after the sources and are
snapped to the surface and sunk a little into it; between them the sheet is pulled taut and pushed clear of whatever it runs over (exact distances to the
bones, tendons and nerves), then it gets its thickness, thin at the edges. Each side is fitted to its own bones: the right body is mirrored, fitted with
the same design, and mirrored back. Where the source leaves no room for a ligament or runs through it, the shape in the way gives way softly (`yields`).
Millimetres, the body's frame (+X its left, -Y its front, +Z up).
"""
import functools, glob, json, os, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE))); OUT = f'{HERE}/joints-upper.glb'; TMP = f'{HERE}/tmp/pieces'
try: import bpy
except ImportError: bpy = None

CUT = json.load(open(f'{HERE}/cut.json'))     # new part: the lump it is cut from and its bands there


def kept(pid):
    """a part as last built: a file of its own, or the bands of a lump that make it up. The bands were closed skins of their own from the start, so nothing is cut through"""
    s, b = pid.split('-', 1) if pid.startswith(('left-', 'right-')) else ('', pid); lump, bands = CUT.get(b, (b, None)); q = f"{TMP}/{s}{'-' * bool(s)}{lump}.npz"
    if not os.path.exists(q): return None
    d = np.load(q); f = d['f'] if bands is None else d['f'][np.isin(d['piece'], bands)]; i, f = np.unique(f, return_inverse=True); return d['v'][i], f.reshape(-1, 3).astype(int)


if bpy:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    for p in json.load(open(f'{HERE}/parts.json')):
        v, f = kept(p['id']); me = bpy.data.meshes.new(p['id']); me.from_pydata((v / 1000).tolist(), [], f.tolist()); assert not me.validate(), p['id']; me.shade_smooth()
        ob = bpy.data.objects.new(p['id'], me); ob['part'] = p['id']; ob['kind'] = p['kind']; bpy.context.scene.collection.objects.link(ob)
    bpy.ops.export_scene.gltf(filepath=OUT, export_format='GLB', export_yup=True, export_extras=True, export_texcoords=False, export_normals=True, export_animations=False)
    sys.exit(0)

os.environ.setdefault('NUMBA_NUM_THREADS', '3'); os.environ.setdefault('NUMBA_CACHE_DIR', f'{HERE}/tmp/numba'); sys.dont_write_bytecode = True
sys.path[:0] = [f'{ROOT}/tools', f'{ROOT}/models/body/nerves']
import body_now as now, bp3d, geom as G  # noqa: E402
from scipy.interpolate import CloughTocher2DInterpolator, PchipInterpolator, RegularGridInterpolator  # noqa: E402
from scipy.ndimage import distance_transform_edt, gaussian_filter, gaussian_filter1d, grey_closing, map_coordinates, maximum_filter, minimum_filter  # noqa: E402
from scipy.sparse import coo_matrix, diags  # noqa: E402
from scipy.sparse.csgraph import connected_components  # noqa: E402
from scipy.sparse.linalg import spsolve  # noqa: E402
from scipy.spatial import Delaunay, cKDTree  # noqa: E402
A = lambda *p: np.array(p, float)
unit = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True).clip(1e-12)


# ---------------------------------------------------------------- the body
SIDES = ('left', 1), ('right', -1)
KEPT = f'{HERE}/tmp/moved'; NEW = {}     # shapes that other pieces have changed since the snapshot was taken, then those moved here (kept in tmp/moved, all written to reshaped.npz at the end)
for q in sorted(glob.glob(f'{ROOT}/models/body/*/reshaped.npz')):
    if os.path.dirname(q) != HERE: d = np.load(q); NEW.update({k[:-2]: (d[k] * 1000, d[k[:-1] + 'f']) for k in d.files if k.endswith('|v')})
OWN = {k[:-4].replace('+', ':'): tuple(np.load(f'{KEPT}/{k}')[x] for x in 'vf') for k in (os.listdir(KEPT) if os.path.isdir(KEPT) else []) if k.endswith('.npz')}
key = lambda k: ':'.join(k.split(':')[:2])     # an object of a finished piece carries a number in the snapshot


@functools.lru_cache(None)
def solid(part, m=1):
    """points (mm, welded) and triangles of a part (or several) as the map will show it; m = -1: its mirror image"""
    v, f = join([OWN.get(key(k)) or NEW.get(key(k)) or (lambda v, f: (v * 1000, f))(*now.shape(k)) for k, s in now.SHAPES.items() if s['part'] in part.split()]); v = v * (m, 1, 1); f = f[:, ::m]; k = np.round(v / .01).astype(np.int64); _, first, inv = np.unique(k, axis=0, return_index=True, return_inverse=True)
    f = inv.ravel()[f]; f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]; return v[first], f


@functools.lru_cache(None)
def field(part, m=1, box=None):
    """its distance field (positive outside); box ((x0, y0, z0), (x1, y1, z1)): only the surface in there, for heavy shapes"""
    v, f = solid(part, m)
    if box: c = v[f]; f = f[((c.max(1) > box[0]) & (c.min(1) < box[1])).all(1)]
    return surface(v, f)


def surface(v, f):
    a = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1) / 2; f, a = f[a > 1e-7], a[a > 1e-7]
    p, i = G.scatter(v, f, a, 1.); F = G.Field.__new__(G.Field); F.names = ['']; F.load((p, i, v[f], G.pseudo_normals(v, f), np.zeros(len(f), int))); return F


def moved(k, v, f):
    """keeps a shape of the body that was moved a little to make room; everything built after it meets it in its new place"""
    os.makedirs(KEPT, exist_ok=True); np.savez(f"{KEPT}/{k.replace(':', '+')}.npz", v=v, f=f); OWN[k] = v, f; solid.cache_clear(); field.cache_clear()


def afresh(*parts):
    """forgets where an earlier build moved the shapes of these parts, so that every build starts from the body as it is"""
    for k in [key(k) for k, s in now.SHAPES.items() if s['part'] in parts]:
        if OWN.pop(k, None): os.remove(f"{KEPT}/{k.replace(':', '+')}.npz")
    solid.cache_clear(); field.cache_clear()


def origin(k):
    """the same shape as the source or the finished piece has it, in full detail"""
    v, f = now.shape(next(q for q in now.SHAPES if key(q) == k)) if ':' in k else bp3d.arrays(k); return v * 1000, f


def finer(v, f, where, longest):
    """edges longer than this halved, in the part of a mesh where where(points) holds, so that it can bend there; it stays closed"""
    for _ in range(5):
        u, i = np.unique(np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0, return_inverse=True); mid = v[u].mean(1); cut = (np.linalg.norm(v[u[:, 0]] - v[u[:, 1]], axis=1) > longest) & where(mid)
        if not cut.any(): break
        new = np.full(len(u), -1); new[cut] = len(v) + np.arange(cut.sum()); v = np.vstack([v, mid[cut]]); out = []
        for (a, b, c), (p, q, r) in zip(f.tolist(), new[i.ravel()].reshape(3, -1).T.tolist()):
            n = (p >= 0) + (q >= 0) + (r >= 0)
            while n in (1, 2) and not (p >= 0 and (n == 1 or q >= 0)): a, b, c, p, q, r = b, c, a, q, r, p
            out += [[(a, b, c)], [(a, p, c), (p, b, c)], [(p, b, q), (a, p, q), (a, q, c)], [(a, p, r), (p, b, q), (r, q, c), (p, q, r)]][n]
        f = np.array(out)
    return v, f


def yields(p, push, fade, near=4., turns=120):
    """points of a shape that gives way: push(points) says how far each one still has to go; each step is shared with the points around it (near: mm), so that the shape bends softly, and fades out where fade is 0"""
    K = np.exp(-((p[:, None] - p[None]) ** 2).sum(2) / (2 * near ** 2)); K /= K.sum(1, keepdims=True); q = p.copy()
    for _ in range(turns): q = q + (K @ push(q)) * fade[:, None]
    return q


def tube_of(k, m, a, b, strand=None):
    """a vessel or nerve of the body made fine enough to bend between the places a and b: its points and triangles, the middle line there (a point every mm) and its radius; strand: only one strand of a nerve, by a place on it"""
    v, f = OWN[k] if strand is not None and k in OWN else origin(k); v = v * (m, 1, 1); mine = np.ones(len(v), bool)
    if strand is not None: n, l = connected_components(coo_matrix((np.ones(2 * len(f)), (np.r_[f[:, 0], f[:, 1]], np.r_[f[:, 1], f[:, 2]])), (len(v),) * 2), directed=False); mine = l == l[np.linalg.norm(v - strand, axis=1).argmin()]
    lo, hi = np.minimum(a, b) - 14, np.maximum(a, b) + 14; own = f[mine[f[:, 0]]]; rest = f[~mine[f[:, 0]]]; v, own = finer(v, own, lambda q: ((q > lo) & (q < hi)).all(1), 2.5); mine = np.r_[mine, np.ones(len(v) - len(mine), bool)]
    used, near = np.unique(own[((v[own] > lo) & (v[own] < hi)).all((1, 2))], return_inverse=True); C, r = G.centre_line((v[used], near.reshape(-1, 3)), a, b, step=1., radius=True); return v, np.vstack([rest, own]), mine, G.resample(C, 1.), r


def carried(k, m, tube, P, width=None):
    """moves the tube so that its middle line becomes P; every cross-section goes with it and turns with it, so that the tube stays round; width: how wide it becomes along the line, as a share"""
    v, f, mine, C, r = tube; n = len(C); width = np.ones(n) if width is None else width; T0, T1 = G.tangent(C), G.tangent(P); d, j = cKDTree(C).query(v); i = np.nonzero(mine & (d < 4 * r))[0]; w = v[i]; j = j[i].clip(1, n - 2); on = (j + ((w - C[j]) * T0[j]).sum(1)).clip(0, n - 1)
    at = lambda X: np.stack([np.interp(on, np.arange(n), X[:, c]) for c in range(X.shape[1])], 1); c0, c1, t0, t1 = at(C), at(P), unit(at(T0)), unit(at(T1)); y = (w - c0) * at(width[:, None]); ax = np.cross(t0, t1)
    v[i] = c1 + y * (t0 * t1).sum(1, keepdims=True) + np.cross(ax, y) + ax * (ax * y).sum(1, keepdims=True) / (1 + (t0 * t1).sum(1, keepdims=True)); moved(k, v * (m, 1, 1), f); print(f'  {k} led round by up to {np.linalg.norm(P - C, axis=1).max():.1f} mm over {G.arc(C)[-1]:.0f} mm, {2 * r * width.min():.1f} mm wide where narrowest')


def least(target, push, hold, soft, turns=1500, taut=0.):
    """the line nearest in shape to the target (its shift bends as little as possible over `soft` places) that push(line) leaves alone; hold: the places that stay; taut: how much it also shuns a longer way"""
    n = len(target); D2 = np.diff(np.eye(n), 2, axis=0); D1 = np.diff(np.eye(n), axis=0); M = np.linalg.inv(np.diag(1. + 1e4 * hold) + soft ** 4 * D2.T @ D2 + taut * soft ** 2 * D1.T @ D1); z = target.copy(); e = 0 * z
    for _ in range(turns): x = target + M @ (z - e - target); z = push(x + e); z[hold] = target[hold]; e += x - z
    return x


def rerouted(k, m, sheet, hub, a, b, keep, gap=.15):
    """leads a vessel round a sheet that it ran through, seen from an upright axis under it, and round the shapes of the fields `keep`, as far as it was clear of them before"""
    tube = tube_of(k, m, a, b); C, r = tube[3:]; r = 1.06 * r; up = layer(sheet, 0., hub, 45); there = [(surface(*sheet), r + gap)] + [(q, np.minimum(q(C)[0], r + gap)) for q in keep]
    def push(q):
        q = up(q, 0, 0)
        for K, c in there: d, g = K(q, reach=20.); q = q + g * np.maximum(0, c - d)[:, None]
        return q
    carried(k, m, tube, least(C, push, np.isin(np.arange(len(C)), [0, 1, len(C) - 2, len(C) - 1]), 7.))


near_line = lambda k, m, z: (lambda p: p[(abs(p[:, 2] - z) < 1.) & (np.linalg.norm(p[:, :2] - (240, -115), axis=1) < 30)].mean(0))(origin(k)[0] * (m, 1, 1))     # the middle of a vessel at a height, near the wrist
DEBUG = 'JOINTS_DEBUG' in os.environ
def draped(k, m, over, under, axis, a, b, zone, shift=(0., 0.), strand=None, slim=(), gap=.08, soft=8.):
    """leads a vessel or nerve along between two layers: over the shape `over` and under the shape `under` (the skin), both seen from an upright axis. Where the space at its place is too low for it, it passes farther round the axis (to greater angles),
    to where there is room; then it settles between the two. Its ends stay; shift: that of the strand from which it springs, at its first end; b None: its last end is free. slim: (heights, shares of its width); zone: the heights between which the two layers count"""
    free = isinstance(b, tuple); b = b[0] if free else b; tube = tube_of(k, m, a, b, strand); C, r = tube[3:]; n = len(C); width = np.interp(C[:, 2], *slim) if slim else np.ones(n); r = 1.05 * r * width; x = C[:, :2] - axis; R, W = np.linalg.norm(x, axis=1), np.degrees(np.arctan2(x[:, 1], x[:, 0])); hold = np.zeros(n, bool); hold[:2] = True; hold[-2:] = not free
    turn = np.arange(W.min() - 12, W.max() + 40, 1.); z = np.arange(C[:, 2].min() - 4, C[:, 2].max() + 4, .7); Z, Q = (g.ravel() for g in np.meshgrid(z, np.radians(turn), indexing='ij')); o, e = np.c_[np.repeat(axis[None], len(Z), 0), Z], np.c_[np.cos(Q), np.sin(Q), 0 * Q]
    hit, t = G.rays(*over, o + e * 48, -e); low = np.where(hit > 0, 48 - t, 5.).reshape(len(z), -1); hit, t = G.rays(*under, o, e); top = np.where(hit > 0, t, 48.).reshape(len(z), -1); lo, hi = [], []
    for i in range(n):     # how near the axis, and how far from it, the middle of the tube may be at each place round it
        q = np.radians(turn[:, None] - turn[None]) * R[i]; s = np.sqrt(q[None] ** 2 + (z - C[i, 2])[:, None, None] ** 2); h = np.where(s < r[i], np.sqrt(np.maximum(r[i] ** 2 - s ** 2, 0)), np.nan); lo.append(np.nanmax(low[:, :, None] + h, (0, 1)) + gap); hi.append(np.nanmin(top[:, :, None] - h, (0, 1)) - gap)
    lo, hi = np.array(lo), np.array(hi); out = (C[:, 2] < zone[0]) | (C[:, 2] > zone[1]); lo[out], hi[out] = 0, 99; fits = hi - lo; least_turn = np.full(n, -999.)
    for i in range(n):
        here = np.interp(W[i], turn, fits[i])
        if here < 0: g = np.nonzero((turn > W[i]) & (fits[i] >= 0))[0]; g = g if len(g) else [np.argmax(np.where(turn > W[i], fits[i], -99))]; least_turn[i] = turn[g[0]]
    dW, dR = shift; ease = (1 - np.linspace(0, 1, n)) ** 2
    W1 = least(W + dW * ease, lambda q: np.maximum(q, least_turn), hold, soft, taut=1.5); at = lambda X: np.array([np.interp(W1[i], turn, X[i]) for i in range(n)]); l, h = at(lo), at(hi); mid = (l + h) / 2
    R1 = least(R + dR * ease, lambda q: np.where(l > h, mid, np.clip(q, np.minimum(l, mid), np.maximum(h, mid))), hold, soft * .8); w = np.radians(W1); P = np.c_[axis + np.c_[np.cos(w), np.sin(w)] * R1[:, None], C[:, 2]]
    carried(k, m, tube, P, width); print(f'    turned by up to {(W1 - W).max():.0f} degrees; room to spare at its narrowest {np.min(h - l):.2f}, to the shape below {np.min((R1 - l)[~hold]):.2f}, to the skin {np.min((h - R1)[~hold]):.2f}')
    if DEBUG: [print('     z%.0f turn %.0f -> %.0f (at least %.0f) r %.1f -> %.1f' % (C[i, 2], W[i], W1[i], least_turn[i], R[i], R1[i]), ' '.join('%.1f' % fits[i][np.argmin(abs(turn - g))] for g in range(0, 70, 5))) for i in range(0, n, 4)]
    return C, P, W1 - W, R1 - R


def snap(F, p, deep=0.):
    """the places on a bone nearest to p, moved this deep into it"""
    p = np.atleast_2d(p).astype(float)
    for _ in range(3): d, g = F(p); p = p - g * d[:, None]
    return p - F(p + F(p)[1] * .3)[1] * deep


# ---------------------------------------------------------------- sheets
def line(points, n):
    """n places evenly along a smooth curve through the points"""
    p = np.asarray(points, float); return np.repeat(p, n, 0) if len(p) == 1 else G.resample(p if len(p) == 2 else G.spline(p, .2), n=n)


def lay(rows, n, m, ring=False):
    """a grid n x m through rows of points ({how far along the fibres: points across}); a ring's rows are closed curves"""
    at = sorted(rows); R = np.stack([line(rows[u], m) if not ring else line(np.vstack([rows[u], rows[u][:1]]), m + 1)[:-1] for u in at]); u = np.linspace(0, 1, n)
    return (PchipInterpolator(at, R, 0) if len(at) > 2 else lambda q: R[0] + (R[1] - R[0]) * q[:, None, None])(u)


def taut(P, push, soft=6., across=4., ring=False, keep=0., reach=3., turns=150, pinned=(0, -1), even=0.):
    """the grid with its fibres (first direction) pulled tight between its two pinned rows, bent no more sharply than needed, and moved where push(points, u, v) allows it.
    soft, across: stiffness along and across the fibres in mm; keep: how strongly it holds on to the shape it was given; even: smooths the result over so many nodes. Solved by splitting (ADMM)."""
    n, m = P.shape[:2]; N = n * m; du = np.linalg.norm(np.diff(P, axis=0), axis=2).mean(); dv = np.linalg.norm(np.diff(P, axis=1), axis=2).mean() if m > 1 else 1.; I = np.eye
    D1 = np.diff(I(n), axis=0) / du; D2 = np.diff(I(n), 2, axis=0) / du ** 2; V2 = (np.roll(I(m), 1, 0) + np.roll(I(m), -1, 0) - 2 * I(m) if ring else np.diff(I(m), 2, axis=0)) / dv ** 2
    w = 1 / reach ** 2; keep = np.broadcast_to(keep, (n, m)).ravel(); hold = np.zeros((n, m)); hold[list(pinned)] = 1e4 * w; hold = hold.ravel()
    K = np.kron(D1.T @ D1 + soft ** 2 * D2.T @ D2, I(m)) + np.kron(I(n), across ** 2 * V2.T @ V2); M = np.linalg.inv(K + np.diag(w + keep + hold)); q0 = P.reshape(N, 3); u, v = (x.ravel() for x in np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, m, endpoint=not ring), indexing='ij'))
    z, d = q0.copy(), np.zeros((N, 3)); base = q0 * (keep + hold)[:, None]; fixed = hold > 0
    for _ in range(turns): x = M @ (w * (z - d) + base); z = push(x + d, u, v); z[fixed] = q0[fixed]; d += x - z
    z = push(x, u, v); z[fixed] = q0[fixed]
    for _ in range(3 if even else 0): z = push(gaussian_filter(z.reshape(n, m, 3), (even, even, 0), mode=('nearest', 'wrap' if ring else 'nearest', 'nearest')).reshape(N, 3), u, v); z[fixed] = q0[fixed]
    return z.reshape(n, m, 3)


def hug(P, F, a=0., b=0., c=.9, deep=.6):
    """lets the ends of a sheet follow the bone over their whole width: it rises evenly out of it over the first part a and the last part b of its length"""
    q = P.reshape(-1, 3); u = np.repeat(np.linspace(0, 1, P.shape[0]), P.shape[1]); d, g = F(q)
    for x, e in ((u, a), (1 - u, b)):
        if e: w = ramp(x / e, 0, 1); k = c * w - deep * (1 - w) - d; q = q + g * np.where(k < 0, k * (1 - w), np.where(x < e, k, 0))[:, None]
    return q.reshape(P.shape)


def clear(F, c):
    """a push that keeps points at least c mm (a number or a function of u, v) from the shapes of a field; c < 0 lets them in so far"""
    def push(q, u, v):
        d, g = F(q, reach=25.); return q + g * np.maximum(0, (c(u, v) if callable(c) else c) - d)[:, None]
    return push


def layer(shape, c, hub, far, above=True):
    """a push that keeps the sheet c mm above (or beneath) a shape, seen from a place inside, no farther than `far` from it: over a tendon that must stay under the sheet, beneath a ligament that crosses it.
    hub: that place; without a height it is an upright axis"""
    v, f = shape; k = len(hub); f = f[(np.linalg.norm(v[f].mean(1)[:, :k] - hub, axis=1) < far)]
    def push(q, u, w):
        h = np.hstack([np.repeat(hub[None], len(q), 0), q[:, k:]]); d = unit(q - h); r = np.linalg.norm(q - h, axis=1); e = c(u, w) if callable(c) else c; hit, t = G.rays(v, f, h + d * far if above else h, -d if above else d)
        lim = np.where(hit > 0, far - t + e if above else t - e, r); return h + d * (np.maximum(r, lim) if above else np.minimum(r, lim))[:, None]
    return push


def beneath(shape, c, hub, far, slack=1., above=False):
    """a push that keeps the sheet c mm under a vessel or nerve, seen from a place inside (hub, as in `layer`): a ceiling that is lowest under it and rises evenly beside it, so that the sheet gets no step;
    above: a floor over a tendon instead, highest on top of it"""
    p = shape[0]; k = len(hub); s0 = -1 if above else 1; r = np.linalg.norm(p[:, :k] - hub, axis=1); p, r = p[r < far], r[r < far]; w = unit(p[:, :k] - hub)
    def push(q, u, v):
        s = q[:, :k] - hub; t = np.linalg.norm(s, axis=1); d = s / t[:, None]; side = np.sqrt(np.maximum(2 - 2 * d @ w.T, 0) * r ** 2 + (0 if k == 3 else (q[:, 2:] - p[:, 2]) ** 2)); lim = (s0 * r - c + np.maximum(side - slack, 0)).min(1)
        return np.hstack([hub + d * (s0 * np.minimum(s0 * t, lim))[:, None], q[:, k:]])
    return push


def squared(P, e):
    """the same sheet, evened a little, with its rows square to the fibres, for a sheet that ends on a slanting line: its first edge runs on along that line up to the part e of it, and only the rest of the line stays its end.
    The new coordinates are two smooth functions on the sheet, each rising evenly from one border to the opposite one"""
    n, m = P.shape[:2]; i = np.arange(n * m).reshape(n, m); V = P.reshape(-1, 3); a, b, c, d = (x.ravel() for x in (i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:])); T = np.vstack([np.c_[a, b, c], np.c_[a, c, d]]); W = 0
    for k in range(3): p, q, r = T[:, k], T[:, k - 2], T[:, k - 1]; x, y = V[p] - V[r], V[q] - V[r]; w = (x * y).sum(1) / np.linalg.norm(np.cross(x, y), axis=1); W = W + coo_matrix((np.r_[w, w], (np.r_[p, q], np.r_[q, p])), (n * m, n * m))
    K = (diags(np.asarray(W.sum(1)).ravel()) - W).tocsr(); j = int(round(e * (m - 1)))
    def rise(low, high): x = np.zeros(n * m); x[high] = 1; free = np.setdiff1d(i, np.r_[low, high]); x[free] = spsolve(K[free][:, free], -(K[free] @ x)); return x
    s, t = rise(i[0], i[-1, j:]), rise(np.r_[i[:, 0], i[-1, :j + 1]], i[:, -1]); Q = CloughTocher2DInterpolator(np.round(np.c_[s, t], 9), V)(*(x.clip(1e-9, 1 - 1e-9) for x in np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, m), indexing='ij')))
    return gaussian_filter(np.pad(Q, ((8, 8), (8, 8), (0, 0)), mode='reflect', reflect_type='odd'), (2.5, 1.5, 0))[8:-8, 8:-8]


def feet(shape, P, *ends, over=3.2, first=.9):
    """draws the skin of a thick band (made on the grid P) near its first end, or both, down onto the bones there, the more the nearer to the end, so that it spreads out on them without a ledge; only for ends that meet the bone steeply"""
    v, f = shape; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=2).mean(1))]; s = s[cKDTree(P.reshape(-1, 3)).query(v)[1] // P.shape[1]]
    for F, x in zip(ends, (s, s.max() - s)): d, g = F(v, reach=12.); v = v - g * (np.maximum(d + .35, 0) * ramp(over - x, 0, over - first))[:, None]
    return v, f


def sunk(shape, *fields, most=.9):
    """lets the buried ends of a finished skin lie no deeper than this in their bones"""
    v, f = shape
    for _ in range(3):
        for F in fields: d, g = F(v, reach=12.); v = v + g * np.where(d < -.4 * most, -.4 * most - .6 * most * (1 - np.exp(np.minimum(d + .4 * most, 0) / (.6 * most))) - d, 0)[:, None]     # evenly slower beyond the first 0.4 of it, so that nothing folds
    return v, f


def proud(shape, F, c, outward):
    """lifts the outer face of a finished thin skin where the bone under it would show through the middle of a triangle; outward(points): the direction to lift in"""
    v, f = shape; o = outward(v); f1 = f[(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]) * o[f].mean(1)).sum(1) > 0]; W = np.array([(i, j, 6 - i - j) for i in range(7) for j in range(7 - i)]) / 6
    for _ in range(6):
        lack = np.maximum(0, c - F(np.einsum('kj,ijd->ikd', W, v[f1]).reshape(-1, 3), reach=6.)[0]).reshape(len(f1), -1); up = np.zeros(len(v)); np.maximum.at(up, f1.ravel(), np.max(lack[:, :, None] * (W > .1), 1).ravel()); v = v + o * up[:, None] * .7
    return v, f


off = lambda F, c, a=0., b=0., deep=.6: clear(F, lambda u, v: -deep + (c + deep) * ramp(np.minimum(u / a if a else 1, (1 - u) / b if b else 1), 0, 1))     # clear of a bone by c, except where it leaves it (first part a, last part b of its length)
chain = lambda *steps: lambda q, u, v: functools.reduce(lambda x, s: s(x, u, v), steps, q)
ramp = lambda x, a, b: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
table = lambda T, u, v: RegularGridInterpolator([np.linspace(0, 1, k) for k in np.shape(T)], np.asarray(T, float), method='linear')(np.stack([u, v], -1))


def normals(P, ring=False):
    du = np.gradient(P, axis=0); dv = (np.roll(P, -1, 1) - np.roll(P, 1, 1)) if ring else np.gradient(P, axis=1); return unit(np.cross(du, dv))


def zipper(a, b, pa, pb, V, end=None):
    """triangles between two rows of points with different counts; end 'a' or 'b': that row is an end of the sheet, whose triangles must all reach the other row. The outermost strips are closed point to point, so that the rounded edges stay smooth"""
    i = j = 0; out = []; na, nb = len(a) - 1, len(b) - 1
    while i < na or j < nb:
        go = 'b' if i == na else 'a' if j == nb else None
        if j == 0 and (end == 'a' or i == na - 1) or end == 'b' and i == na - 1 and j < nb: go = 'b'
        if i == 0 and (end == 'b' or j == nb - 1) or end == 'a' and j == nb - 1 and i < na: go = 'a'
        if end is None and min(na, nb) > 2: go = 'b' if (i, j) == (1, 0) or i == na - 1 and j < nb - 1 else 'a' if (i, j) == (0, 1) or j == nb - 1 and i < na - 1 else go
        if go is None: go = 'a' if np.linalg.norm(V[a[i + 1]] - V[b[j]]) - np.linalg.norm(V[a[i]] - V[b[j + 1]]) + .5 * abs(pa[i + 1] - pb[j]) - .5 * abs(pb[j + 1] - pa[i]) < 0 else 'b'
        if go == 'a': out.append((a[i], b[j], a[i + 1])); i += 1
        else: out.append((a[i], b[j], b[j + 1])); j += 1
    return out


def closed(P, up, down=None, step=2.5, wide=None, rim=1.5, ring=False, ends=(0, 0), waist=.12, N=None, least=3):
    """A closed skin round the middle surface P (grid): up, down: how far each of its faces lies from it (arrays like P); the free edges are rounded over the last `rim` mm.
    The two faces share the points of the border, so that the edge is thin. step, wide: size of the triangles along and across the fibres (at least `least` points across); waist: how much narrower the sheet is half way;
    ends: over how many mm the sheet thins out at its two ends, with rounded corners, where it runs out flat on a bone (0: it goes straight into the bone)."""
    n, m = P.shape[:2]; wide = wide or step; down = up if down is None else down; N = normals(P, ring) if N is None else N; mode = 'grid-wrap' if ring else 'nearest'
    get = lambda X, u, v: np.stack([map_coordinates(X[..., k], [u * (n - 1), v * (m if ring else m - 1)], order=1, mode=mode) for k in range(X.shape[2])], 1)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=2).mean(1))]; L = s[-1]; grow = lambda e: np.array([0, .25, .6, 1]) * e if e else np.array([0, .6 * step]); a, b = grow(ends[0]), L - grow(ends[1])[::-1]
    t = np.r_[a, np.linspace(a[-1], b[0], max(2, int(round((b[0] - a[-1]) / step)) + 1))[1:-1], b]; rows = len(t); V, top, bot, par = [], [], [], []; count = 0
    for i, (x, u) in enumerate(zip(t, np.interp(t, s, np.linspace(0, 1, n)))):
        thin, q = 1., np.linspace(0, 1, 201); w = get(P, np.full(201, u), q); a = G.arc(w); cut = 0 if ring else waist * 2 * u * (1 - u) * a[-1]
        for y, e in ((x, ends[0]), (L - x, ends[1])):
            if e: thin *= (1 - (1 - min(y / e, 1)) ** 2) ** .6; c = min(e, .3 * a[-1]); cut += 0 if ring else c - (c * c - (c - min(y, c)) ** 2) ** .5
        W = a[-1] - 2 * cut; k = W / wide + (0 if ring else 1); k = last if i and abs(k - last) < .85 else max(least if not ring else 6, int(round(k))); last = k
        if ring: d = (np.arange(k) + .5 * (i % 2)) * W / k
        else:
            d = np.linspace(0, W, k)
            if k > 3: e = min(rim * .55, d[1]); d = np.r_[0, np.linspace(e, W - e, k - 2), W]
        v = np.interp(d + cut, a, q); c = get(P, np.full(k, u), v); o = unit(get(N, np.full(k, u), v)); h = np.concatenate([get(X[..., None], np.full(k, u), v) for X in (up, down)], 1) * thin
        if not ring: h *= np.sqrt(1 - (1 - np.clip(np.minimum(d, W - d) / min(rim, W / 2), 0, 1)) ** 2)[:, None]
        if i in (0, rows - 1): h[:] = 0
        same = (h.sum(1) < 1e-9); ia = count + np.arange(k); V.append(c + o * h[:, :1]); count += k; ib = ia.copy(); ib[~same] = count + np.arange((~same).sum()); V.append((c - o * h[:, 1:])[~same]); count += (~same).sum()
        top.append(ia); bot.append(ib); par.append(d / W)
    V = np.vstack(V); F = []
    for i in range(rows - 1):
        end = 'a' if i == 0 else 'b' if i == rows - 2 else None; pa, pb = par[i], par[i + 1]
        for T, flip in ((top, 1), (bot, -1)):
            a, b = T[i], T[i + 1]
            if ring: a, b, qa, qb = np.r_[a, a[0]], np.r_[b, b[0]], np.r_[pa, pa[0] + 1], np.r_[pb, pb[0] + 1]; z = zipper(a, b, qa, qb, V)
            else: z = zipper(a, b, pa, pb, V, end)
            F += [x[::flip] for x in z]
    F = np.array(F)
    return V, F if G.volume(V, F) > 0 else F[:, ::-1]


def border(D, level):
    """the longest closed line of a level in a raster (row, column)"""
    h, w = D.shape; i, j = np.mgrid[:h - 1, :w - 1].reshape(2, -1); k = i * w + j; T = np.vstack([np.c_[k, k + 1, k + w + 1], np.c_[k, k + w + 1, k + w]]); d = D.ravel() - level; d = np.where(d == 0, 1e-9, d); T = T[(d[T] > 0).sum(1) % 3 > 0]; to = {}
    for t in T:
        e = [(min(a, b), max(a, b)) for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])) if (d[a] > 0) != (d[b] > 0)]; to.setdefault(e[0], []).append(e[1]); to.setdefault(e[1], []).append(e[0])
    at = lambda e: (lambda a, b, x: np.array([a // w + (b // w - a // w) * x, a % w + (b % w - a % w) * x], float))(*e, d[e[0]] / (d[e[0]] - d[e[1]])); lines = []; left = set(to)
    while left:
        e = left.pop(); run = [e]
        while (go := [x for x in to[run[-1]] if x in left]): run.append(go[0]); left.discard(go[0])
        lines.append(np.array([at(e) for e in run]))
    return max(lines, key=lambda q: G.arc(q)[-1])


def within(q, line):
    """which points lie inside a closed flat line (a ray along the first axis crosses it an odd number of times)"""
    a, b = line[None], np.roll(line, -1, 0)[None]; x, y = q[:, None, 0], q[:, None, 1]; over = (a[..., 1] > y) != (b[..., 1] > y)
    return (over & (x < a[..., 0] + (y - a[..., 1]) / np.where(over, b[..., 1] - a[..., 1], 1) * (b[..., 0] - a[..., 0]))).sum(1) % 2 == 1


def patch(P, up, down, inside, step, rim, N=None, px=.2):
    """like `closed`, for a sheet of any outline: inside is positive where there is sheet (array like P). The outline and two lines beside it are followed exactly, the rest is filled evenly."""
    n, m = P.shape[:2]; a, b = (np.linalg.norm(np.diff(P, axis=k), axis=2).mean() for k in (0, 1)); N = normals(P) if N is None else N; h, w = int((n - 1) * a / px) + 7, int((m - 1) * b / px) + 7; g = np.mgrid[:h, :w].astype(float) - 3
    on = map_coordinates(inside, [g[0] * px / a, g[1] * px / b], order=1, mode='constant', cval=-9.) > 0; D = gaussian_filter((distance_transform_edt(on) - distance_transform_edt(~on)) * px, .35 / px)
    ring = lambda level, gap: (lambda q: G.resample(np.c_[np.vstack([q, q[:1]]), np.zeros(len(q) + 1)], n=max(6, int(round(G.arc(q)[-1] / gap))) + 1)[:-1, :2])(border(D, level) * px); e1, e2 = .5 * rim, .5 * rim + .75 * step; edge = ring(0, step * .8); near = [ring(e1, step * .9), ring(e2, step)]
    depth = lambda q: map_coordinates(D, (q / px).T, order=1); y, x = np.mgrid[0:h * px:step * .866, 0:w * px:step]; x = x + step / 2 * (np.arange(len(x)) % 2)[:, None]; fill = np.c_[y.ravel(), x.ravel()]; near.append(fill[depth(fill) > e2 + .6 * step])
    inner = np.vstack(near); inner = inner[depth(inner) > .6 * e1]
    while True:     # until the outline is followed by edges of triangles, and no triangle lies on it with all three corners
        k = len(edge); q = np.vstack([edge, inner]); T = Delaunay(q).simplices; T = T[within(q[T].mean(1), edge)]; e, used = np.unique(np.sort(np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1), axis=0, return_counts=True); there = set(map(tuple, e[used == 1].tolist()))
        lost = [a for a in range(k) if tuple(sorted((a, (a + 1) % k))) not in there]; gap = e[:, 1] - e[:, 0]; e = e[(e < k).all(1) & (gap != 1) & (gap != k - 1)]
        if lost: edge = np.insert(edge, [a + 1 for a in lost], (edge[lost] + edge[[(a + 1) % k for a in lost]]) / 2, 0); continue
        if not len(e): break
        inner = np.vstack([inner, q[e].mean(1)])
    x, y = q[T[:, 1]] - q[T[:, 0]], q[T[:, 2]] - q[T[:, 0]]; c = x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0]; T[c < 0] = T[c < 0][:, ::-1]; at = ((q / px - 3) * px / (a, b)).T; get = lambda X: map_coordinates(X, at, order=1, mode='nearest'); C, O = (np.stack([get(X[..., i]) for i in range(3)], 1) for X in (P, N)); O = unit(O)
    f = np.sqrt(1 - (1 - np.clip(depth(q) / rim, 0, 1)) ** 2)[:, None]; f[:k] = 0; f[k:] = f[k:].clip(.25); V = np.vstack([C + O * get(up)[:, None] * f, (C - O * get(down)[:, None] * f)[k:]]); under = np.r_[np.arange(k), np.arange(k, len(q)) + len(q) - k]; F = np.vstack([T, under[T][:, ::-1]])
    return V, F if G.volume(V, F) > 0 else F[:, ::-1]


def made(v, f, what):
    """stops the build if a skin is not closed or has a triangle without area"""
    e = np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1); a = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1) / 2
    assert (np.unique(e, axis=0, return_counts=True)[1] == 2).all(), f'{what} is not closed'; assert a.min() > 1e-4, f'{what} has an empty triangle {a.min()}'; assert G.volume(v, f) > 0; return v, f


def join(shapes):
    V, F, at = [], [], 0
    for v, f in shapes: V.append(v); F.append(f + at); at += len(v)
    return np.vstack(V), np.vstack(F)


def save(part, shapes, m=1):
    """keeps the shapes of a part, mirrored back to its own side; {name: (points, triangles)}"""
    v, f = join([made(*s, f'{part} {k}') for k, s in shapes.items()]); os.makedirs(TMP, exist_ok=True); names = np.repeat(list(shapes), [len(s[1]) for s in shapes.values()]); np.savez_compressed(f'{TMP}/{part}.npz', v=v * (m, 1, 1), f=f[:, ::m], piece=names)
    print(f'{part:28s}{len(f):6d} triangles  ' + '  '.join(f'{k} {len(s[1])}' for k, s in shapes.items()), flush=True)


rounded = lambda P, a, b: (lambda u, v: 1.001 - np.maximum(np.maximum(1 - u / a, 0) if a else 0, np.maximum(1 - (1 - u) / b, 0) if b else 0) ** 2.5 - abs(2 * v - 1) ** 2.5 * (np.minimum(u, 1 - u) < max(a, b)))(*np.meshgrid(np.linspace(0, 1, P.shape[0]), np.linspace(0, 1, P.shape[1]), indexing='ij'))     # the outline of a sheet with rounded corners at its first or last end
half = lambda T, P: table(np.asarray(T) / 2, *np.meshgrid(np.linspace(0, 1, P.shape[0]), np.linspace(0, 1, P.shape[1]), indexing='ij'))     # a small table of thickness (along x across) spread over the grid of a sheet


# ---------------------------------------------------------------- the shoulder
BALL, ROUND = A(162.07, -75.77, 1314.62), 21.9     # the head of the humerus as a ball


def roomy(side, m):
    """the inner face of the skin over the joint of clavicle and acromion. It all but touches the front upper corner of the end of the clavicle, which would leave no room for a ligament: that corner is lowered until there is"""
    v, f = solid('skin', m); c = v[f].mean(1); f = f[(np.linalg.norm(c - (145, -66, 1350), axis=1) < 45) & (((A(145, -66, 1325) - c) * np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])).sum(1) > 0)]; K = surface(v, f)
    k = 'FJ3237' if m > 0 else 'FJ3362'; v, f = origin(k); v = v * (m, 1, 1); i = np.nonzero(np.linalg.norm(v - (142, -76, 1352), axis=1) < 26)[0]; p = v[i]
    def push(q): d, g = K(q, reach=12.); return g * np.where(d > -6, np.maximum(0, 1.3 - d), 0)[:, None]
    v[i] = yields(p, push, ramp(p[:, 0], 126, 137)); moved(k, v * (m, 1, 1), f); return K


def sleeve(side, m, K):
    """the ligament round the joint of clavicle and acromion: an even ring from the last 4 to 5 mm of the clavicle, its front corner too, to the border of the acromion, strongest on top"""
    S, C = field(f'{side}-scapula', m), field(f'{side}-clavicle', m); flat = lambda F, q: snap(F, gaussian_filter1d(snap(F, q), 1.6, axis=0, mode='wrap'), .4)
    a = flat(C, line(np.array([(139, -67, 1355), (139.4, -74.3, 1353.6), (138.2, -79.3, 1350.6), (137, -75.5, 1346.5), (138, -67, 1345), (137, -60.5, 1342.5), (136.5, -57, 1346), (137.5, -59.5, 1351.5), (139, -67, 1355)]), 41)[:-1])
    b = flat(S, line(np.array([(150, -65, 1349.4), (150, -71.5, 1349), (149.5, -75, 1346.5), (149.5, -72, 1342.4), (149.5, -66, 1341), (147.5, -57.5, 1339.6), (144.2, -52, 1344), (147, -56, 1348), (150, -65, 1349.4)]), 41)[:-1])
    mid = (a + b) / 2; T = [[.7] * 5, [.9, .8, 1., 1.1, .9], [1.5, 1.1, 1., 1.2, 1.5], [1.2, 1., 1., 1.1, 1.2], [.7] * 5]; h = lambda u, v: table(T, u, v) / 2; low = lambda u, v: -.4 + (.65 + h(u, v)) * ramp(np.minimum(u, 1 - u), 0, .14)
    P = taut(lay({0: a, .5: mid + unit(mid - mid.mean(0)) * 3, 1: b}, 25, 40, ring=True), chain(clear(S, low), clear(C, low), clear(K, lambda u, v: h(u, v) + .2)), ring=True, soft=6., across=9., reach=1., turns=400)
    v, f = sunk(closed(P, half(T, P), step=2.2, wide=2.1, ring=True, ends=(1.6, 1.6)), S, C); return clear(K, .06)(v, 0, 0), f


def capsule(side, m):
    """from the neck of the socket, just outside its rim, to the neck of the humerus, under the muscles that cover it; the tendon of the biceps leaves under its front upper edge"""
    S, H, B, HB = (field(' '.join(f'{side}-{x}' for x in b.split()), m) for b in ('scapula', 'humerus', 'biceps-brachii', 'humerus biceps-brachii')); ball, R = BALL, ROUND
    socket, axis = A(142.6, -66.9, 1308.7), A(.853, -.439, .281); e1 = unit(A(0, 0, 1) - axis * axis[2]); e2 = np.cross(e1, axis); k = 60; f = np.linspace(0, 2 * np.pi, k, endpoint=False)[:, None]
    e2 = e2 * np.sign(e2 @ A(0, -1, 0)); d = np.cos(f) * e1 + np.sin(f) * e2; o = np.repeat((socket - axis * 4)[None], k, 0); a = o + d * G.rays(*solid(f'{side}-scapula', m), o, d)[1][:, None]; deg = np.degrees(f[:, 0]); over = (deg > 5) & (deg < 70)
    neck = line(np.array([a[deg <= 5][-1], (133.4, -71, 1330.5), (133.8, -75.3, 1326), (134, -76, 1320), a[deg >= 70][0]]), 60); a[over] = neck[np.interp(deg[over], [5, 70], [0, 59]).round().astype(int)]     # over the neck where the coracoid springs from it, so that the origin of the tendon of the biceps lies inside
    a = snap(S, a, 0); a = gaussian_filter1d(a, 1.3, axis=0, mode='wrap'); a = snap(S, a, .45); tendon = groove(side, m)
    b = np.array([(170, -75, 1335.5), (168.5, -88, 1331.5), (160.5, -91, 1328.4), (154.5, -94.2, 1323), (151.5, -94, 1314.5), (148.5, -90, 1307), (151, -75, 1296.5), (156, -58, 1303.5), (164, -54.7, 1318), (172, -61, 1329), (170, -75, 1335.5)]); b = line(np.vstack([(q := layer(tendon, .3, ball, R + 13)(snap(H, line(b, k + 1)[:-1], .45), 0, 0)), q[:1]]), k + 1)[:-1]
    cuff = [solid(f'{side}-{x}', m) for x in ('subscapularis', 'supraspinatus', 'infraspinatus', 'teres-minor')]
    def roof(q):     # how far from the middle of the head the outer faces of those muscles are, in the direction of each point
        d = unit(q - ball); hits = [G.rays(*x, ball + d * 45, -d) for x in cuff]; return np.min([np.where((h % 2 == 0) & (t < 30), 45 - t, 99) for h, t in hits], 0)
    def under(q, u, v): r = np.linalg.norm(q - ball, axis=1); return ball + (q - ball) * (np.minimum(r, roof(q) - .7) / r)[:, None]
    on = lambda F, x, y, c: clear(F, lambda u, v: -.45 + (.45 + c) * ramp(u if x == 0 else 1 - u, .02, y)); P = lay({0: a, .5: ball + unit(unit(a - ball) + unit(b - ball)) * (R + 8), 1: b}, 33, k, ring=True)
    P = taut(P, chain(under, layer(tendon, .9, ball, R + 13), clear(B, .8), on(H, 1, .12, .6), on(S, 0, .15, .5)), ring=True, soft=4., across=5., even=1.1); P = hug(hug(P, S, a=.12, c=.5, deep=.45), HB, b=.08, c=.6, deep=.45)
    T = half([[1.1, 1.1, 1.1, 1.1, .9, 1.1, 1.1, 1.1, 1.1], [1.1, 1.2, 1.3, 1.3, .9, 1.2, 1.2, 1.1, 1.1], [1.1] * 9], P); q = P.reshape(-1, 3); room = roof(q) - .12 - np.linalg.norm(q - ball, axis=1)
    return sunk(closed(P, gaussian_filter(np.minimum(T, room.reshape(T.shape)), .7, mode=('nearest', 'wrap')).clip(.12), T, step=2.9, ring=True, ends=(3., 3.5)), S, H, most=1.)


def groove(side, m):
    """the tendon of the long head of the biceps, from over the head of the humerus into its groove (not the short head, which springs from the tip of the coracoid)"""
    v, f = solid(f'{side}-biceps-brachii', m); q = v[f].mean(1); return v, f[(q[:, 2] > 1326) & ((q[:, 0] > 150) | (q[:, 1] > -90)) | (q[:, 0] > 167)]


def lowered(side, m, bag):
    """the axillary nerve ran through the floor of the capsule: it is laid under it, with its branch to the skin, and settles between the nerve and the vessels beside it"""
    k = f'nerves:{side}-axillary-nerve'; v, f = origin(k); v, f = finer(v * (m, 1, 1), f, lambda q: (q[:, 0] > 124) & (q[:, 0] < 170) & (q[:, 2] > 1280), 3.); x = v[:, 0].clip(128, 170); at = [128, 138, 142, 146, 150, 154, 158, 164, 170]
    v = v + np.stack([0 * x, PchipInterpolator(at, [0, 0, -.2, -1., -.8, 0, .2, .1, 0])(x), PchipInterpolator(at, [0, -.6, -2.4, -3.8, -3.8, -2.6, -1.3, -.3, 0])(x)], 1) * ramp(v[:, 2:], 1268, 1284); i = np.nonzero((v[:, 0] > 126) & (v[:, 0] < 172) & (v[:, 2] > 1280))[0]; p = v[i]
    rooms = [(surface(*bag), lambda x: .8 + 1.5 * ramp(x, 138, 143.5)), (field(f'{side}-radial-nerve', m), lambda x: -.8 + 1.1 * ramp(x, 134, 139)), *((field(f'{side}-shoulder-{w}', m), lambda x: .4) for w in ('arteries', 'veins'))]
    def push(q): return sum(g * np.where(d > -4, np.maximum(0, c(q[:, 0]) - d), 0)[:, None] for (d, g), c in ((F(q, reach=12.), c) for F, c in rooms))
    v[i] = yields(p, push, np.minimum(ramp(p[:, 0], 128, 138), ramp(-p[:, 0], -170, -160))); moved(k, v * (m, 1, 1), f)


HOOD_END = [(166.2, -97.9, 1321.3), (169.8, -97.9, 1321.8), (172.2, -94.7, 1322.9), (175.0, -92.9, 1325.4), (178.2, -90.7, 1328.6), (179.7, -88.5, 1330.6), (179.3, -86.1, 1333.4), (176.0, -84.4, 1333.5)]     # from the lesser tubercle over the upper end of the groove, where it is narrow, to the front of the greater one


def hood(side, m, bag, roof):
    """the ligament from the coracoid to the humerus: a broad root along the side of the coracoid, and a band whose fibres are strings pulled tight from there over the front and top of the capsule, in the gap between two muscles of the cuff, to the lesser
    and the greater tubercle. Its borders and its end dive into the capsule and the bone, so that it is blended with them; only over the tendon in the groove its end is a free edge. All of it is seen from the middle of the head of the humerus"""
    S, H = field(f'{side}-scapula', m), field(f'{side}-humerus', m); ball, far = BALL, 60.; near = lambda s: (s[0], s[1][((s[0][s[1]].mean(1) > (122, -108, 1300)) & (s[0][s[1]].mean(1) < (186, -58, 1352))).all(1)])
    rest, cord = join([bag, near(solid(f'{side}-humerus', m))]), groove(side, m); n, k = 61, 41; u, v = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, k), indexing='ij'); size = lambda q: np.linalg.norm(q, axis=-1)
    T = np.array([[1., 1.7, 2., 1.7, 1.], [1.1, 1.8, 2.2, 1.8, 1.1], [1.1, 1.8, 2.3, 1.8, 1.1], [1.1, 1.7, 2.1, 1.7, 1.1], [1., 1.5, 1.8, 1.5, 1.], [.9, 1.2, 1.3, 1.2, .9], [.8, 1., 1., 1., .8], [.7, .8, .8, .8, .7], [.7] * 5]); thick = half(T, u[..., None])
    wide = lambda q, *s: gaussian_filter(np.pad(q, ((12, 12), (12, 12)), mode='reflect', reflect_type='odd'), s)[12:-12, 12:-12]
    seen = lambda shape, d: (lambda hit, t: np.where(hit > 0, far - t, 0.))(*G.rays(*shape, ball + d.reshape(-1, 3) * far, -d.reshape(-1, 3))).reshape(d.shape[:-1])
    a = snap(S, line([(133.6, -93.6, 1324.2), (131.4, -91.4, 1325.5), (129, -87.8, 1326.4), (126.9, -82, 1327.2), (128.6, -76.8, 1327.4)], k), .6) - ball; b = unit(line(HOOD_END, k) - ball)
    e = unit(a); turn = np.arccos((e * b).sum(1)); side_ = unit(b - e * (e * b).sum(1)[:, None]); w = u * turn; d = e * np.cos(w)[..., None] + side_ * np.sin(w)[..., None]     # the directions of a fan of straight strings
    low, top = seen(rest, d), seen(cord, d); rise = np.maximum(top + .6 - low, 0) * (top > 0) * (u > .4); rise = wide(maximum_filter(rise, (3, 3)), 1.6, .7); base = wide(low, 1.2, 1.2) + rise
    lies = base + thick + .05; lies[0] = size(a); r = lies.copy()
    for j in range(k):     # each string, in its own plane, pulled tight over what lies under it
        x, y = lies[:, j] * np.sin(w[:, j]), lies[:, j] * np.cos(w[:, j]); hull = [0]
        for i in range(1, n):
            if 0 < i < n - 1 and w[i, j] < .12: continue     # not over the side of the coracoid itself
            while len(hull) > 1 and (x[hull[-1]] - x[hull[-2]]) * (y[i] - y[hull[-2]]) - (y[hull[-1]] - y[hull[-2]]) * (x[i] - x[hull[-2]]) >= 0: hull.pop()
            hull.append(i)
        for p, q in zip(hull, hull[1:]):
            for i in range(p + 1, q): s = np.sin(w[i, j]), np.cos(w[i, j]); A_ = np.array([[s[0], x[p] - x[q]], [s[1], y[p] - y[q]]]); r[i, j] = np.linalg.solve(A_, (x[p], y[p]))[0]
    r = np.maximum(wide(r, 1.5, 1.5), 0); free = ramp(rise, .3, 1.8); close = ramp(-(r - lies), -4.5, -2.); rim = 1 - (1 - ramp(abs(2 * v - 1), .8, .98)) * (1 - ramp(u, .91, .99)); rim = rim * ramp(u, .2, .4) * close
    first = lambda shape: (lambda hit, t: np.where(hit > 0, t, far))(*G.rays(*shape, np.repeat(ball[None], n * k, 0), d.reshape(-1, 3))).reshape(n, k); lid = np.minimum(first(roof), first(near(solid(f'{side}-deltoid', m)))) - thick - .4; lid = np.minimum(lid, minimum_filter(lid, 3) + .1)
    for _ in range(3): r = np.where(u > .06, np.minimum(r, lid), r); r = np.where((u > .06), wide(r, 1., 1.), r)     # under the deltoid and the roof of the joint
    r = r + ((base - .9) * (1 - free) + (base + thick - .1) * free - r) * rim; r = np.where(u > .06, wide(r, .7, .7), r); P = ball + d * r[..., None]; P[0] = ball + a
    P = hug(P, S, a=.1, c=.9, deep=.5); return sunk(sunk(patch(P, thick, thick, rounded(P, .04, .1), 2., 1.4, unit(gaussian_filter(normals(P), (3, 3, 0), mode='nearest'))), H), S, most=.6)


def shoulder(side, m):
    out = {}; K = roomy(side, m); S, C = field(f'{side}-scapula', m), field(f'{side}-clavicle', m)
    # the roof: a triangle from the whole outer border of the coracoid to the tip of the acromion
    a = snap(S, line([(137.6, -98.5, 1325.5), (134.5, -92, 1327.5), (130, -86, 1329.5), (128.5, -79, 1331)], 25), .6); b = snap(S, line([(158, -77.6, 1345), (154, -78, 1345.2), (148, -74.4, 1344.2)], 25), .6)
    P = taut(lay({0: a, .5: (a + b) / 2 + (0, 0, 3), 1: b}, 41, 25), clear(S, lambda u, v: np.where((u < .12) | (u > .88), -1, .8)))
    out['coracoacromial'] = closed(P, half([[1.6, 1.4, 1.2, 1.2, 1.4], [1.3, 1.1, .9, 1., 1.2], [1.6, 1.5, 1.4, 1.4, 1.4]], P), step=2.5); out['coracoacromial'] = sunk(out['coracoacromial'], S)
    # the two parts of the ligament from the coracoid to the clavicle: a broad sheet in front and outside, a cone standing on its point behind and inside
    grip = lambda F, end: clear(F, lambda u, v: np.where((u < .3) if end == 0 else (u > .7), -1, .3))
    a = snap(S, line([(125.5, -83.5, 1335.8), (120, -79, 1337.3), (114, -72.8, 1336.4)], 21), .8); b = snap(C, line([(127, -75.5, 1345.8), (120.6, -71.2, 1344.6), (114.5, -65.8, 1342)], 21), .8)
    P = taut(lay({0: a, 1: b}, 25, 21), chain(grip(S, 0), grip(C, 1))); out['trapezoid'] = sunk(feet(closed(P, half([[7.2, 7.6, 7.2], [5.3, 5.8, 5.3], [4.2, 4.6, 4.2], [3.9, 4.2, 3.9], [3.8, 4., 3.8], [4., 4.3, 4.], [4.5, 4.9, 4.5], [5.6, 6., 5.6], [7.6, 8., 7.6]], P), step=1.35, wide=1.8, rim=2.6, waist=.08), P, S, C), S, C, most=.6)
    a = snap(S, line([(106.5, -75.5, 1329.3), (109.4, -73.2, 1331.6), (113, -70.8, 1334.4), (116.4, -68.3, 1336.4), (118.7, -66.5, 1337.4)], 21), .8); b = snap(C, line([(99, -63, 1337.4), (107, -62.2, 1338.5), (116.5, -63.5, 1341.3)], 21), .8)
    P = taut(lay({0: a, 1: b}, 25, 21), chain(grip(S, 0), grip(C, 1))); out['conoid'] = sunk(feet(closed(P, half([[5.4, 5.8, 5.4], [4.7, 5.1, 4.7], [4.4, 4.8, 4.4], [4.5, 4.9, 4.5], [5.6, 6., 5.6]], P), step=1.35, wide=1.8, rim=2.6, waist=.06), P, S, C), S, C, most=.75)
    out['acromioclavicular'] = sleeve(side, m, K); out['capsule'] = capsule(side, m); lowered(side, m, out['capsule']); out['coracohumeral'] = hood(side, m, out['capsule'], out['coracoacromial'])
    save(f'{side}-shoulder-ligaments', out, m)


# ---------------------------------------------------------------- the elbow
def elbow(side, m):
    H, U, R, N = (field(f'{side}-{b}', m) for b in ('humerus', 'ulna', 'radius', 'ulnar-nerve')); out = {}; ends = lambda F, c, a=.2, b=.2: off(F, c, a, b); head = A(230.7, -71.6); vessel = lambda name, c: beneath((lambda p: (p[(p[:, 2] > 1005) & (p[:, 2] < 1055)], 0))(solid(f'{side}-{name}', m)[0]), c, head, 22)
    # inner side: a fan from under the inner epicondyle to the inner edge of the socket of the ulna, thick in front and behind; a band along that edge
    a = snap(H, line([(187, -73.5, 1041), (185.5, -70, 1040), (187, -65, 1041)], 33), .6); b = snap(U, line([(201.5, -79, 1025.5), (198, -71, 1021.5), (199, -64, 1025.5), (200.5, -59.5, 1030.5), (199.5, -57, 1037), (199.5, -57, 1043)], 33), .6)
    P = taut(lay({0: a, .5: (a + b) / 2 + (-4, 0, 0), 1: b}, 31, 33), chain(clear(N, 1.2), ends(U, .9, 0, .25), ends(H, .9, .2, 0)), soft=5.); P = hug(hug(P, U, b=.15), H, a=.12, c=1.1, deep=.4)
    out['ulnar collateral'] = closed(P, half([[2.4, 2.6, 2., 1.4, 1.6, 1.8, 1.6], [2.4, 3., 2., 1., 1.2, 2., 1.6], [1.6, 2.2, 1.6, 1., 1.2, 1.6, 1.4]], P), step=2., wide=1.9, rim=1.4, waist=.03, ends=(0, 2.4), least=5); out['ulnar collateral'] = sunk(feet(out['ulnar collateral'], P, H), H, U)
    a = snap(U, line([(200.5, -56, 1036.5), (201.5, -56.5, 1031)], 9), .5); b = snap(U, line([(198.2, -70.5, 1023), (199.5, -69.5, 1018.5)], 9), .5)
    P = taut(lay({0: a, .5: (a + b) / 2 + (-4, 0, 0), 1: b}, 25, 9), ends(U, .8, .12, .12), reach=1., turns=400); P = hug(P, U, .12, .12, c=.7, deep=.5); T = [[1.1] * 3, [1.6] * 3, [1.1] * 3]; out['ulnar transverse'] = sunk(patch(P, half(T, P), half(T, P), rounded(P, .2, .2), 1.7, 1.1), U)
    # outer side: the ring round the head of the radius, from the front to the back margin of its notch on the ulna, wider above than round the neck
    c = A(230.7, -71.6, 0); way = np.array([(-9.6, -5.6, 1024), (-4.5, -11, 1026.5), (4, -11.8, 1028), (10.5, -6.5, 1028.5), (12.2, 0, 1028.5), (9.5, 7.6, 1028), (3, 11.6, 1026.8), (-3, 12, 1025), (-7.4, 11, 1022.5)]); u = np.linspace(0, 1, len(way)); high = np.interp(u, [0, .2, .8, 1], [7, 9.5, 9, 7.5])
    P = lay({x: line([c + w + (0, 0, h / 2), c + w - (0, 0, h / 2)], 11) for x, w, h in zip(u, way, high)}, 61, 11); P[0], P[-1] = snap(U, P[0], .6), snap(U, P[-1], .6)
    level = P[..., 2].ravel().copy(); P = taut(P, chain(vessel('radial-nerve', .9), ends(U, .7, .06, .06), clear(R, .9), lambda q, u, v: np.c_[q[:, :2], level]), soft=3., across=5.); out['annular'] = sunk(closed(P, half([[1.4] * 3, [1.3, 1.5, 1.2], [1.4, 1.7, 1.3], [1.4, 1.7, 1.3], [1.4] * 3], P), step=2.4, wide=2.2, rim=1., waist=0), U, most=.7); ring = P
    # the outer ligament: a fan from the pit below the outer epicondyle that spreads out on the outer face of the ring, and a band behind it that lies on the ring too and widens into a long foot on the crest of the ulna below it
    hoop = lambda T: layer(out['annular'], lambda u, v: table(T, u, v) / 2 - .1, head, 22); on = lambda x, y: np.stack([ring[int(round(q * 60)), y] for q in x])
    a = snap(H, line([(239.3, -69, 1051), (240.3, -65, 1050.3), (240, -61.5, 1050)], 17), .6); at = np.linspace(.32, .66, 17); T = [[1.8, 2.2, 1.8], [1.5, 1.8, 1.5], [1.1, 1.4, 1.1], [.9, 1.1, .9], [.8, .9, .8]]
    P = taut(lay({0: a, .65: on(at, 0) + unit((on(at, 0) - c) * (1, 1, 0)) * 1.5, 1: hoop(T)(on(at, 8), 1 + 0 * at, np.linspace(0, 1, 17))}, 31, 17), chain(clear(R, .7), hoop(T), ends(H, .9, .2, 0)), reach=1., turns=600); down = unit((P - c) * (1, 1, 0)); P = P - down * (.55 * ramp(np.linspace(0, 1, 31), .82, 1))[:, None, None]     # its end is sunk into the ring
    P = hug(P, H, a=.2); out['radial collateral'] = sunk(patch(P, half(T, P), half(T, P), rounded(P, .2, .2), 1.9, 1.7, unit(gaussian_filter(normals(P), (2, 2, 0), mode='nearest'))), H)
    a = snap(H, line([(239.7, -61.9, 1049.5), (238.5, -59, 1048.9)], 13), .6); b = snap(U, line([(223.9, -61.6, 1010.4), (223, -61, 1016.4), (222.2, -60.5, 1021.4)], 13), .6); T = [[1.5] * 3, [1.4, 1.7, 1.4], [1.1, 1.3, 1.1], [1., 1.2, 1.], [1.2] * 3]
    P = lay({0: a, .45: line([(234.6, -58.6, 1033), (230.6, -58, 1035)], 13), .72: line([(228.4, -59, 1023), (225, -59, 1027)], 13), 1: b}, 41, 13); P = taut(P, chain(clear(R, .7), hoop(T), ends(H, .9, .18, 0), ends(U, .7, 0, .25)), soft=6., across=4., reach=1., turns=600, keep=.02)
    out['radial collateral to the ulna'] = sunk(patch(hug(hug(P, H, a=.15), U, b=.2, c=.7, deep=.5), half(T, P), half(T, P), rounded(P, 0, .16), 2., 1.3), H, U)
    sheet = join([out[x] for x in ('annular', 'radial collateral', 'radial collateral to the ulna')]); bones = [field(f'{side}-{x}', m) for x in ('radius', 'humerus', 'ulna')]     # the two small arteries that climb past the joint run over these ligaments
    for q, a, b in zip(('FJ2243', 'FJ2245') if m > 0 else ('FJ2295', 'FJ2297'), (A(231, -92.7, 1002.5), A(222.8, -72.8, 995)), (A(229.6, -53.2, 1073.5), A(221.6, -54.2, 1047))): rerouted(q, m, sheet, head, a, b, bones)
    save(f'{side}-elbow-ligaments', out, m)


# ---------------------------------------------------------------- the wrist and the base of the thumb
def bead(c, axes, n=3):
    """a rounded bead (geodesic sphere on three axes of half length)"""
    g = (1 + 5 ** .5) / 2; p = unit(np.array([(x, y, z) for a, b in ((1, g), (-1, g), (1, -g), (-1, -g)) for x, y, z in ((0, a, b), (a, b, 0), (b, 0, a))], float)); d = np.linalg.norm(p[:, None] - p[None], axis=2)
    t = [(i, j, k) for i in range(12) for j in range(i) for k in range(j) if max(d[i, j], d[j, k], d[i, k]) < 1.1]; V, F = [], []
    for i, j, k in t:
        at = {(a, b): len(V) + q for q, (a, b) in enumerate((a, b) for a in range(n + 1) for b in range(n + 1 - a))}; V += [unit(p[i] * (n - a - b) + p[j] * a + p[k] * b) for a, b in at]
        T = [(at[a, b], at[a + 1, b], at[a, b + 1]) for a, b in at if a + b < n] + [(at[a + 1, b], at[a + 1, b + 1], at[a, b + 1]) for a, b in at if a + b < n - 1]; F += T if np.cross(p[j] - p[i], p[k] - p[i]) @ p[i] > 0 else [x[::-1] for x in T]
    V, q = np.unique(np.round(V, 9), axis=0, return_inverse=True); return c + V @ np.asarray(axes), q.ravel()[np.array(F)]


def wrist(side, m):
    T = lambda *names: [field(f'{side}-{b}', m) for b in names]; U, R, L, Q, Z = T('ulna', 'radius', 'lunate', 'triquetral', 'pisiform')
    # the disc: a triangle from the edge of the radius to the pit at the root of the styloid process of the ulna; hollow on both faces, thick at its two free edges
    a = snap(R, line([(250.3, -107.3, 811.8), (250.4, -111.5, 810.8), (251, -116.5, 812), (250, -122.3, 814)], 21), .5); b = snap(U, line([(237.3, -110.8, 808.8), (237.8, -112.6, 809.9), (238.1, -114, 810.6)], 21), .5)
    P = lay({0: a, .5: line([(244, -109, 810), (244.3, -114.5, 809.6), (244, -121.3, 811.6)], 21), 1: b}, 25, 21); h = half([[1.6, 1.4, 1.2, 1.4, 1.6], [2.2, 1.3, 1., 1.3, 2.4], [2.4, 1.6, 1.2, 1.6, 2.6], [2.2, 2.2, 2.2, 2.2, 2.2]], P)
    P = taut(P, chain(*(clear(F, lambda u, v: np.where(u > .86, -1, .75)) for F in (L, Q)), clear(U, lambda u, v: np.where(u > .8, -1, .75)), clear(R, lambda u, v: np.where(u < .12, -1, .7))), soft=3.); save(f'{side}-wrist-disc', {'disc': closed(P, h, step=1.5, wide=1.6, rim=1.1, waist=.03, ends=(0, 1.2))}, m)
    # the band: from the outer edge of the radius round the back of the wrist, over all the tendons there and over the end of the ulna with the groove for the last of them, to the inner side of the triquetral and pisiform bones;
    # it slants: its upper edge from 23 mm above the tip of the radius to 3 mm above the tip of the ulna, its lower edge from 4 mm to 15 mm beyond them. Seen from an axis in the middle of the wrist each point of it moves in and out only
    over = ('extensor-carpi-ulnaris', 'extensor-digiti-minimi', 'extensor-digitorum', 'extensor-indicis', 'extensor-pollicis-longus', 'extensor-pollicis-brevis', 'extensor-carpi-radialis-longus', 'extensor-carpi-radialis-brevis', 'abductor-pollicis-longus')
    axis = A(254, -117); near = lambda v, f, a, b: (v, f[(v[f][:, :, 2].max(1) > a) & (v[f][:, :, 2].min(1) < b) & (np.linalg.norm(v[f].mean(1)[:, :2] - axis, axis=1) < 45)]); n, k = 91, 21; u, w = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, k), indexing='ij')
    turn = np.interp(w, [0, .5, 1], [-1, -6, -12]) * (1 - u) + np.interp(w, [0, 1], [193, 214]) * u; way = np.array([-10, 10, 36, 62, 90, 129, 145, 163, 182, 200, 214]); high = np.interp(turn, way, [828.5, 829, 829, 828, 826, 821.5, 816.5, 808.7, 805.2, 801.5, 800]); low = np.interp(turn, way, [808, 803, 801.5, 799.8, 798, 795.5, 793.5, 791.5, 790, 789.8, 790.2])
    high, low = (gaussian_filter1d(x, 5, axis=0, mode='nearest') for x in (high, low)); z = high + (low - high) * w; d = np.stack([np.cos(np.radians(turn)), np.sin(np.radians(turn))], -1).reshape(-1, 2); hand = field(f'{side}-triquetral {side}-pisiform', m)
    v, f = solid('skin', m); c = v[f].mean(1); f = f[(abs(c - A(254, -117, 810)) < 45).all(1) & (((A(254, -117, 0) - c * A(1, 1, 0)) * np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])).sum(1) > 0)]; skin = v, f     # its inner face
    T = np.minimum(1.5 * (.38 + .62 * np.sin(np.pi * w) ** .8) * np.interp(u, [0, .08, .3, .4, .7, .8, .95, 1], [.7, .75, .75, 1, 1, .72, .72, .7]), 1.4); t = T.ravel() / 2; o, e = np.c_[np.repeat(axis[None], n * k, 0), z.ravel()], np.c_[d, 0 * t]; free = ramp(np.minimum(u / .05, (1 - u) / .07), 0, 1).ravel()
    top = lambda shape: (lambda hit, x: np.where(hit > 0, 45 - x, -99.))(*G.rays(*near(*shape, 780, 842), o + e * 45, -e)); tendons = join([solid(f'{side}-{b}', m) for b in over + ('ulna',)])
    floor = np.maximum(top(tendons) + t + .1, np.maximum(top(solid(f'{side}-radius', m)), top(solid(f'{side}-triquetral {side}-pisiform', m))) + (t + .25) * free - .4 * (1 - free)); lid = np.minimum(G.rays(*skin, o, e)[1] - t - .4, np.linalg.norm(beneath(near(*solid(f'{side}-basilic-vein', m), 806, 830), .5, axis, 40, 1.)(o + e * 60, 0, 0)[:, :2] - axis, axis=1))
    narrow = gaussian_filter(np.minimum(T, 2 * np.maximum(.3, t - np.maximum(floor - lid, 0) / 1.5).reshape(n, k)), 1.2); floor = floor - t + narrow.ravel() / 2; lid = lid + t - narrow.ravel() / 2; T = narrow     # thinner where the skin leaves no more room
    P = np.c_[axis + d * 27, z.ravel()].reshape(n, k, 3); P[0], P[-1] = (snap(F, gaussian_filter1d(snap(F, p), 3, axis=0, mode='nearest'), .35) for F, p in ((R, P[0]), (hand, P[-1])))
    P = taut(P, lambda q, a, b: o + e * np.maximum(np.minimum(((q - o) * e).sum(1), lid), floor)[:, None], soft=7., across=9., reach=.7, turns=3000)
    P = hug(hug(P, R, a=.035, c=.8, deep=.35), hand, b=.045, c=.7, deep=.45); band = sunk(closed(P, T / 2, T / 2, step=3., wide=2.6, rim=1.8, waist=0, ends=(4, 4)), R, hand); save(f'{side}-extensor-retinaculum', {'band': band}, m)
    # the great vein of the thumb side and the skin branch of the radial nerve run over the band. The skin all but touches it over the tendon of the short extensor of the thumb, so they pass a little farther toward the back of the wrist, where there is room
    bed = join([band, near(*tendons, 765, 890), near(*solid(f'{side}-radius', m), 765, 890)]); nerve = f'nerves:{side}-radial-nerve'; route = lambda k, a, b, **o: draped(k, m, bed, skin, axis, a, b, **{'zone': (801.5, 833), **o})
    route('FJ2220' if m > 0 else 'FJ2272', A(273, -94, 868), A(277.3, -114, 779), slim=([782, 798, 814, 836], [1, .76, .76, 1]), gap=.05, soft=7.)
    q = 'FJ2218' if m > 0 else 'FJ2270'; C, P, *_ = route(q, near_line(q, m, 850), (near_line(q, m, 790.),), zone=(789, 815), gap=.05, soft=7.)     # the one of the little finger's side ran through the band and through the tendon under it; the arch of the hand in which it begins goes with it
    q = 'FJ2228' if m > 0 else 'FJ2280'; v, f = origin(q); at = lambda x: np.linalg.norm(x - C[-1], axis=1); v, f = finer(v * (m, 1, 1), f, lambda x: at(x) < 32, 2.5); moved(q, (v + np.outer(1 - ramp(at(v), 1, 30), P[-1] - C[-1])) * (m, 1, 1), f)
    C, P, W, R = route(nerve, A(267.4, -98.6, 868.6), (A(282.4, -110, 800.4),), strand=A(126.9, -85.3, 1313.8)); go = lambda p: (lambda i: (W[i], R[i]))(np.linalg.norm(C - p, axis=1).argmin())
    for top, end, tip in ((A(276.7, -106, 825), A(283.4, -114.2, 779), A(306.4, -152.3, 689.9)), (A(278.3, -107.2, 819.8), A(313, -146, 764), A(318.7, -155, 751.4))): route(nerve, top, end, shift=go(top), strand=tip)


def thumb(side, m):
    """the two beads at the palm side of the base joint of the thumb, against the head of the metacarpal, each in a tendon that leaves only the face toward the bone free: the outer one lies in the end of the short flexor of the body,
    the inner one gets an end of its own, which carries it from the adductor to the first bone of the thumb; the nerve to the outer side of the thumb, which ran through the tendon there, gives way to the palm side"""
    M, H, F = (field(x, m) for x in (f'{side}-first-metacarpal-bone', f'proximal-phalanx-of-{side}-thumb', f'{side}-flexor-pollicis-longus')); keep = [F, field(f'{side}-hand-arteries', m, ((280, -175, 740), (325, -125, 790)))]; along = A(.574, -.423, -.702)
    at = lambda o, x, y: A(x, y, 766 + (o - .574 * (x - 298.5) + .423 * (y + 150)) / -.702); beads = {}     # a place o mm along the thumb
    B = field(f'{side}-flexor-pollicis-brevis', m); ball = bead(0, np.eye(3))[0]; near = np.random.default_rng(1)
    for name, target, size in (('inner', at(0, 296.6, -145.4), A(4.9, 4., 2.9)), ('outer', A(297.8, -151.9, 766.8), A(4.8, 3.3, 2.5))):
        spread, lift = (1.6, 0) if name == 'inner' else (1.1, near.uniform(0, .9, (600, 1))); q = snap(M, target + np.random.default_rng(1).normal(0, spread, (600, 3))); n = M(q + M(q)[1] * .3)[1]; c = q + n * (size[2] / 2 + .25 + lift); cost = np.linalg.norm(c - target, axis=1) + 3 * sum(np.maximum(0, size[1] / 2 + .3 - F(c)[0]) for F in keep) + 3 * np.maximum(0, size[2] / 2 + .2 - M(c)[0])
        if name == 'outer':     # the place where the most of it lies in the tendon and it stays free of the bones and of the long tendon beside it
            x = unit(along - n * (n @ along)[:, None]); w = c[:, None] + np.einsum('kj,njd->nkd', ball * size / 2, np.stack([x, np.cross(n, x), n], 1)); d = [K(w.reshape(-1, 3), reach=9.)[0].reshape(len(c), -1) for K in (B, M, F, H)]; cost = -(d[0] < .05).mean(1) + 9 * sum(np.maximum(0, .2 - e.min(1)) for e in d[1:])
        i = cost.argmin()
        z = n[i]; x = unit(along - z * (along @ z)); y = np.cross(z, x); c = c[i]; beads[name] = bead(c, np.stack([x * size[0], y * size[1], z * size[2]]) / 2)
        if name == 'outer': continue
        row = lambda p, w: line([p - y * w, p + y * w], 13); P = lay({0: row(at(-8, 293.2, -142.3), 1.9), .28: row(at(-4.5, 295.3, -143.6), 2.3), .58: row(c - z * .2 * size[2], size[1] / 2 + 1.), 1: snap(H, row(at(6, 301.4, -146.2), 2.), .35)}, 31, 13)
        P = taut(P, chain(clear(M, .55), off(H, .5, 0, .15, .5), clear(F, .2)), soft=2., across=2., reach=1., keep=.1, pinned=(0, 17, 18, -1)); P[1:-1] = gaussian_filter(P, (1.6, 1., 0), mode='nearest')[1:-1]; s = (P - c) @ np.stack([x, y, z], 1); r = np.minimum((2 * s[..., 0] / (size[0] + 1.8)) ** 2 + (2 * s[..., 1] / (size[1] + 1.8)) ** 2, 1)
        up = gaussian_filter(np.maximum(half([[.9] * 3, [1.3] * 3, [1.2] * 3, [1.1] * 3, [1.] * 3], P), (size[2] / 2 + .85) * np.sqrt(1 - r) - s[..., 2]), 1.5); low = half([[.9] * 3, [.8] * 3, [.3] * 3, [.8] * 3, [.9] * 3], P); N = normals(P); N = N if (N[17, 6] @ z) > 0 else -N
        save(f'{side}-adductor-pollicis', {'end': sunk(closed(P, up, low, step=1.15, wide=1., rim=1., waist=0, N=N, ends=(2., 1.5), least=5), H)}, m)
    save(f'{side}-hand-sesamoids', beads, m)
    k = f'nerves:{side}-median-nerve'; mid, palm = at(1, 298, -152), A(-.78, -.55, -.31); v, f = origin(k); v, f = finer(v * (m, 1, 1), f, lambda q: np.linalg.norm(q - mid, axis=1) < 14, 3.); i = np.nonzero(np.linalg.norm(v - mid, axis=1) < 24)[0]; p = v[i]
    T = [surface(*x) for x in (solid(f'{side}-flexor-pollicis-brevis', m), solid(f'{side}-abductor-pollicis-brevis', m), beads['outer'])]
    def push(q): D = [t(q, reach=9.) for t in T]; w = np.stack([np.where(d > -2.5, np.maximum(0, .35 - d), 0) for d, _ in D]); k = w.argmax(0), np.arange(len(q)); return unit(palm + .6 * np.stack([g for _, g in D])[k]) * w[k][:, None]
    v[i] = yields(p, push, ramp(-np.linalg.norm(p - mid, axis=1), -22, -12), near=3.5, turns=200); moved(k, v * (m, 1, 1), f)


# ---------------------------------------------------------------- the jaw
def heads():
    """the two heads of the jaw, which run up to 1.5 mm into the bone of the temple in the source, give way until the space of a healthy joint is free: about 2.5 mm above, 2 mm behind and in front; the ridge that this leaves on top is rounded"""
    v, f = finer(*origin('FJ3289'), lambda q: (abs(q[:, 0]) > 30) & (q[:, 2] > 1496.5) & (q[:, 1] > -110), 2.2); out = v.copy()
    for side, m in SIDES:
        w = v * (m, 1, 1); i = np.nonzero((w[:, 0] > 30) & (w[:, 2] > 1465) & (w[:, 1] > -118))[0]; p = w[i]; S, W = field(f'{side}-temporal-bone', m), field('sphenoid-bone', m); n = np.zeros_like(w); c = np.cross(w[f[:, 1]] - w[f[:, 0]], w[f[:, 2]] - w[f[:, 0]]) * m
        for k in range(3): np.add.at(n, f[:, k], c)
        space = 2. + .5 * ramp(unit(n[i])[:, 2], .2, .8); front = ramp(p[:, 1], -113, -104)
        def push(q): d, g = S(q, reach=12.); e, h = W(q, reach=12.); return g * np.maximum(0, space - d)[:, None] + h * np.maximum(0, 1 - e)[:, None]
        q = yields(p + A(.8, -1.2, -.6) * (front * ramp(p[:, 2], 1489, 1499))[:, None], push, front * ramp(p[:, 2], 1478, 1490))
        for w in (1., -.85): K = np.exp(-((q[:, None] - q[None]) ** 2).sum(2) / (2 * 1.4 ** 2)); q = q + w * (K @ q / K.sum(1, keepdims=True) - q) * (front * ramp(q[:, 2], 1493, 1497))[:, None]     # there and most of the way back, so that only what is sharp goes and the head does not shrink
        out[i] = q * (m, 1, 1)
    moved('FJ3289', out, f)


def jaw(side, m):
    """the disc: a cap over the head of the jaw from one end to the other, seen from an axis inside the head; it lies on the head and leaves the skull free, thin in the middle, thicker in front and behind, and thickest at its inner end"""
    M, S = solid('mandible', m), solid(f'{side}-temporal-bone', m); top = M[0][(M[0][:, 0] > 30) & (M[0][:, 2] > 1490) & (M[0][:, 1] > -104)]; a, b = top[top[:, 0].argmin()], top[top[:, 0].argmax()]; p, q = a + (1.9, 0, 0), b + (-2.9, 0, 0); n, k = 33, 33; u, v = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, k), indexing='ij')
    hub = p + (q - p) * v[..., None]; d = unit(q - p); up = unit(A(0, 0, 1) - d * d[2]); front = np.cross(up, d); front *= np.sign(front @ A(0, -1, 0)); t = np.radians(76 - 114 * u); way = unit(np.cos(t)[..., None] * up + np.sin(t)[..., None] * front + d * (.55 * (2 * v - 1) ** 3)[..., None])
    near = G.rays(*M, hub.reshape(-1, 3), way.reshape(-1, 3))[1].reshape(n, k); skull = G.rays(*S, hub.reshape(-1, 3), way.reshape(-1, 3))[1].reshape(n, k); near = np.minimum(near, 14); room = np.maximum(np.minimum(skull, 40) - near, 0)
    T = half([[2.3, 2.2, 1.6], [2.5, 2.3, 1.7], [1.9, 1.6, 1.2], [1.3, 1.1, .8], [1.8, 1.5, 1.1], [2.9, 2.6, 1.8], [2.8, 2.6, 1.8]], hub); T = np.clip(np.minimum(T, gaussian_filter(room, 1.5) / 2 - .2), .3, None); mid = gaussian_filter(near + np.minimum(T + .2, np.maximum(room / 2, .1)), 1.5); P = hub + way * mid[..., None]
    save(f'{side}-jaw-disc', {'disc': patch(P, T, T, 1 - abs(2 * u - 1) ** 2.5 - abs(2 * v - 1) ** 2.5, 1.4, 1.7)}, m)


# ---------------------------------------------------------------- the spine and the nape
MID = -.65; NECK = ('atlas', 'axis', 'third', 'fourth', 'fifth', 'sixth', 'seventh'); TEN = ('first', 'second', 'third', 'fourth', 'fifth', 'sixth', 'seventh', 'eighth', 'ninth', 'tenth', 'eleventh', 'twelfth')
SPINE = list(NECK[:2]) + [f'{x}-cervical-vertebra' for x in NECK[2:]] + [f'{x}-thoracic-vertebra' for x in TEN] + [f'{x}-lumbar-vertebra' for x in TEN[:5]]


def first_hit(shape, o, d, reach=60.):
    """how far each ray runs until it meets a shape of very many triangles (rays in order, so that neighbors share the triangles near them)"""
    v, f = shape; c = v[f]; lo, hi = c.min(1), c.max(1); out = np.full(len(o), np.inf); d = np.broadcast_to(d, o.shape)
    for i in range(0, len(o), 400): a, b = o[i:i + 400], o[i:i + 400] + d[i:i + 400] * reach; q = np.vstack([a, b]); g = f[((hi > q.min(0)) & (lo < q.max(0))).all(1)]; out[i:i + 400] = G.rays(v, g, a, d[i:i + 400])[1] if len(g) else np.inf
    return np.where(out > reach, np.inf, out)


def relief(shape, z, way, wide, smooth):
    """the front (way = -1) or back (+1) of a column as a landscape: a smooth guide line along it, the direction outward, and the height of the surface above the guide at x = -wide .. wide"""
    k = len(z); t = first_hit(shape, np.c_[np.full(k, MID), np.full(k, way * 200.), z], A(0, -way, 0), 330); y = way * (200 - t); ok = np.isfinite(y); y = np.interp(-z, -z[ok], y[ok])
    y = way * grey_closing(way * y, size=61); g = np.c_[np.full(k, MID), gaussian_filter1d(y, smooth, mode='nearest'), z]; g = G.resample(g, n=int(G.arc(g)[-1]) + 1); n = np.cross(G.tangent(g), A(1, 0, 0)); n *= np.sign(n[:, 1:2]) * way; x = np.arange(-wide, wide + 1.)
    o = (g[:, None] + x[None, :, None] * A(1, 0, 0) + n[:, None] * 22).reshape(-1, 3); H = 22 - first_hit(shape, o, np.repeat(-n, len(x), 0)).reshape(len(g), -1); return g, n, x, np.where(np.isfinite(H), H, -20.)


def rolled(H, R, reach=15):
    """the landscape with its hollows filled as far as a ball of this radius cannot follow them (looking `reach` mm along and up to 15 across)"""
    i, j = np.mgrid[-reach:reach + 1, -min(reach, 15):min(reach, 15) + 1]; q = i * i + j * j; b = np.where(q <= reach ** 2, np.sqrt(np.maximum(R * R - q, 0)) - R, -99.); w = ((reach, reach), (15, 15)); return grey_closing(np.pad(H, w, mode='edge'), structure=b)[reach:-reach, 15:-15]


def spine():
    out = {}; v, f = join([solid(p) for p in SPINE + ['spinal-discs', 'sacrum', 'occipital-bone']]); heads = v, f[(abs(v[f][:, :, 0] - MID).min(1) < 16) & (v[f][:, :, 1].min(1) < -30)]
    # in front: from the skull before its great opening to the upper part of the sacrum; it fills the hollows of the vertebral bodies, spans the gaps above and below the atlas, runs out thin at its edges and spreads out thin on the sacrum
    g, n, x, H = relief(heads, np.arange(1497, 875, -.5), -1, 16, 14); h = g[:, 2]; w = ramp(h, 1438, 1462)[:, None]; C = rolled(H, 45); C += (rolled(H, 200, 26) - C) * w; low = gaussian_filter(H, .7); peak = gaussian_filter(maximum_filter(H, (7, 3)), .7); far = np.maximum(gaussian_filter(C + (H - C) * .2 * (1 - w), 1.2), low)
    hollow = np.maximum(C - low, 0); base = np.maximum(C - gaussian_filter(np.where(hollow < 2.4, hollow, np.maximum(1.1, 2.4 - .5 * (hollow - 2.4))), 1), low); m = 25
    v, f = join([solid(p) for p in ('aorta', 'inferior-vena-cava', 'left-iliac-veins', 'right-renal-artery', 'azygos-veins', 'esophagus', 'thoracic-duct')]); f = f[(abs(v[f][:, :, 0] - MID).min(1) < 18) & (v[f][:, :, 2].min(1) < 1365)]; o = (g[:, None] + x[None, :, None] * A(1, 0, 0) + n[:, None] * (low - 8)[..., None]).reshape(-1, 3)
    lid = low - 8 + np.minimum(first_hit((v, f), o, np.repeat(n, len(x), 0), 30).reshape(low.shape), 40); lid = gaussian_filter(minimum_filter(lid, (5, 3)), (2, 1)); n = gaussian_filter1d(n, 6, axis=0, mode='nearest')     # the great vessels and the gullet, which lie on it
    W = np.interp(h, [881, 881.8, 883.5, 886.5, 891, 900, 950, 1060, 1120, 1290, 1345, 1365, 1400, 1425, 1440, 1462, 1480, 1497], [9, 13.5, 18, 21.5, 23, 23, 22.5, 21.5, 19.5, 18, 10.5, 8, 7.5, 6.4, 5, 4.4, 5.5, 8]); T = np.interp(h, [880, 900, 1000, 1080, 1130, 1372, 1384, 1424, 1434, 1497], [1.2, 1.8, 1.3, 1.2, .8, .8, .3, .3, .8, .9]); X = np.linspace(-.5, .5, m) * W[:, None]
    at = lambda F: map_coordinates(F, [np.repeat(np.arange(len(g))[:, None], m, 1), X + 16], order=1, mode='nearest'); bone = at(np.maximum(low, base - .6)); edge = W[:, None] / 2 - abs(X); base = bone + (at(base) - bone) * ramp(edge, .5, 3.5); full = np.maximum(np.minimum(at(far) + T[:, None], np.maximum(at(lid) - .15, at(peak) + .35)), base + .35)
    top = bone + (full - bone) * ramp(edge, .07 * W[:, None] * (1 - w), (.4 - .2 * w) * W[:, None]) * ramp(h, 878, 903)[:, None]; low = ramp(-h, -925, -908)[:, None]; even = gaussian_filter1d(top, 7, axis=0, mode='nearest'); even += gaussian_filter1d(maximum_filter(np.maximum(0, bone + .1 + .4 * ramp(h, 884, 896)[:, None] - even), (13, 1)), 4, axis=0, mode='nearest'); top += (even - top) * low; put = lambda t: g[:, None] + X[..., None] * A(1, 0, 0) + n[:, None] * t[..., None]; F = surface(*heads)
    for _ in range(3): top += np.maximum(0, .1 - F(put(top).reshape(-1, 3), reach=6.)[0]).reshape(top.shape)     # its thin edge stays just in sight, so that its outline is even; where it bends over the edge of the sacrum its face is rounded, and it gets evenly thinner from there to its end
    P = put(base - .35); row = h < 905; q = P[row].reshape(-1, 3); d, k = field('sacrum')(q, reach=12.); P[row] = (q - k * ((d + .35) * np.repeat(ramp(-h[row], -903, -896), m))[:, None]).reshape(-1, m, 3); keep = h > 881     # its last part lies on the sacrum all over
    band = sunk(closed(P[keep], np.maximum(((put(top) - P) * n[:, None]).sum(2), .4)[keep], np.full(P.shape[:2], .15)[keep], step=3.5, wide=3.5, rim=1.8, waist=0, N=np.repeat(n[keep][:, None], m, 1), ends=(5, 2), least=5), *(field(p) for p in (' '.join(SPINE), 'spinal-discs', 'sacrum', 'occipital-bone')), most=.6)
    out['anterior longitudinal'] = proud(band, F, .06, lambda v: n[cKDTree(g).query(v)[1]])
    # behind: a cord that grows out of the thick edge of the nuchal ligament above the seventh neck vertebra, caps the tips of the spinous processes down to the fourth lumbar one and runs straight from tip to tip, broader and thicker in the loins
    d = np.load(f'{TMP}/nuchal-ligament.npz'); v, f = join([solid(p) for p in SPINE[6:23]] + [(d['v'], d['f'])]); tips = v, f[(abs(v[f][:, :, 0] - MID).min(1) < 8) & (v[f][:, :, 1].max(1) > -50)]
    g, n, x, H = relief(tips, np.arange(1399, 949.5, -.5), 1, 3, 10); h = g[:, 2]; m = 17; tip = H[:, 1:6].max(1); E = rolled(np.repeat(tip[:, None], 31, 1), 500, 45)[:, 15]; E = gaussian_filter1d(E + (np.minimum(tip, E) - E) * ramp(h, 1376, 1386), 1.5, mode='nearest'); n = gaussian_filter1d(n, 4, axis=0, mode='nearest')
    E -= 1.1 * np.exp(-((h - 998) / 7) ** 2)     # the tip of the second lumbar spine is set back by about 1 mm, and the cord dips to it
    W = np.interp(h, [950, 1040, 1090, 1150, 1330, 1362, 1371, 1380, 1390, 1399], [9.6, 9.4, 8.4, 6., 6., 6.2, 5.7, 4.6, 3.7, 3.2]); T = np.interp(h, [950, 1040, 1100, 1330, 1370, 1380, 1390, 1399], [2.4, 2.4, 1.6, 1.5, 1.7, 1.1, .6, .5]); r = np.interp(h, [1040, 1105, 1140, 1350, 1362, 1372, 1384, 1399], [9.5, 8., 3.8, 3.8, 12, 10, 2.6, 2.2])[:, None]; X = np.linspace(-.5, .5, m) * W[:, None]
    d = G.arc(g); sink = np.maximum(.9 * (1 - ramp(d, 0, 9)), .4 * (1 - ramp(d[-1] - d, 0, 3))); P = g[:, None] + (r * np.sin(X / r))[..., None] * A(1, 0, 0) + n[:, None] * (E[:, None] - r * (1 - np.cos(X / r)) - sink[:, None])[..., None]
    out['supraspinous'] = closed(P, np.repeat((T - .4)[:, None], m, 1), np.full(P.shape[:2], .4), step=3.1, wide=2.1, rim=1.8, waist=0, N=np.repeat(n[:, None], m, 1), ends=(3, 5), least=5); save('spine-ligaments', out); throat(out['anterior longitudinal'])


def throat(band):
    """The back wall of the throat, and of the uppermost gullet, ran through the vertebral bodies of the lower neck. Both are laid in front of them, of their ligament and of the muscles beside it, by one and the same smooth shift, so that what lay
    in front of or behind the other stays so: the empty space before the wall gives way first, and only where the larynx leaves no more room the wall gets thinner. Every point moves only forward, in order, so that nothing folds"""
    x, z = np.arange(-20, 19.1, .5), np.arange(1288, 1450, .75); X, Z = np.meshgrid(x, z); box = lambda s: (s[0], s[1][(abs(s[0][s[1]][:, :, 0] - MID).min(1) < 21) & (s[0][s[1]][:, :, 2].max(1) > 1286) & (s[0][s[1]][:, :, 2].min(1) < 1452) & (s[0][s[1]][:, :, 1].max(1) > -108)])
    def meet(shape, y, way, none): hit, t = G.rays(*box(shape), np.stack([X.ravel(), np.broadcast_to(y, X.shape).ravel(), Z.ravel()], 1), A(0, way, 0)); return np.where(hit > 0, np.broadcast_to(y, X.shape).ravel() + way * t, none).reshape(X.shape)
    soft = lambda q, w: gaussian_filter(q, (w / .75, w / .5)); near = lambda q: q[tuple(distance_transform_edt(np.isnan(q), return_distances=False, return_indices=True))]; behind = np.minimum(meet(join([band, *(solid(p) for p in SPINE[1:12] + ['spinal-discs'])]), -130, 1, 0), meet(join([solid(f'{s}-deep-neck-flexors') for s, _ in SIDES]), -130, 1, 0))
    rear = near(meet(solid('pharynx esophagus'), -70, -1, np.nan)); voice = meet(join([solid('larynx'), solid('larynx-muscles')]), -70, -1, -np.inf); rear = soft(maximum_filter(rear, (3, 5)), 1.2); wall_ = near(meet(solid('pharynx'), np.maximum(voice, rear - 9), 1, np.nan)); D = soft((rear - wall_).clip(1.5, 5.), 2.5)
    S = soft(np.maximum(0, rear - soft(minimum_filter(np.minimum(behind, rear + 3), (3, 5)), 1.2) + .1) * ramp(-abs(X - MID), -17, -13) * ramp(Z, 1296, 1310) * ramp(-Z, -1446, -1434), 1.); low = ramp(-Z, -1392, -1382); S = S * (1 - low) + soft(maximum_filter(S, (5, 9)), 3.) * low; front = soft(np.maximum(maximum_filter(voice, 3), rear - 9), 1.2)
    span = np.maximum(rear - front - .1, D + .2); room = np.maximum(span - S, .8); N = np.minimum(D, room * .7); look = lambda F, q: map_coordinates(F, [(q[:, 2] - z[0]) / .75, (q[:, 0] - x[0]) / .5], order=1, mode='nearest')
    for part in ('pharynx', 'esophagus'):
        for k in [k for k, q in now.SHAPES.items() if q['part'] == part]:
            v, f = origin(key(k)); here = lambda q: (abs(q[:, 0] - MID) < 17) & (q[:, 2] > 1296) & (q[:, 2] < 1446) & (q[:, 1] > -112)
            if part == 'esophagus': v, f = finer(v, f, here, 8.); v, f = finer(v, f, lambda q: q[:, 2] > 1368, 3.)
            i = np.nonzero(here(v))[0]
            if not len(i): continue
            p = v[i]; t = look(rear, p) - p[:, 1]; s, d, n, l, r = (look(q, p) for q in (S, D, N, span, room))
            w = np.where(t < l, t - s - np.where(t <= 0, t, np.where(t < d, t * n / d, n + (t - d) * (r - n) / (l - d))), 0)
            if abs(w).max() > .05: v[i, 1] += w; moved(key(k), v, f); print(f'  {part} {k} moves by up to {abs(w).max():.1f} mm')


def nuchal():
    """a sheet in the midline of the nape: above along the ridge on the back of the skull, in front to the arch of the atlas and the spines of the neck vertebrae and in between them, with a thick free edge behind"""
    z, y = np.arange(1370, 1508, .4), np.arange(-54, 1, .4); Y, Z = np.meshgrid(y, z); q = np.stack([np.full(Y.size, MID), Y.ravel(), Z.ravel()], 1); bone = lambda parts: np.min([field(p)(q, reach=12.)[0] for p in parts], 0).reshape(Y.shape)
    edge = np.array([(1366, -21.6), (1376, -22), (1385, -23), (1390, -24.4), (1395, -26.2), (1402, -29.2), (1410, -31.8), (1418, -32.8), (1426, -32.6), (1434, -31.9), (1442, -30.8), (1450, -29.1), (1458, -27.4), (1466, -25.8), (1474, -23.2), (1482, -19.4), (1490, -15), (1496, -11.2), (1501, -7), (1510, 0)]); back = PchipInterpolator(edge[:, 0], edge[:, 1])(z)
    front = PchipInterpolator([1366, 1379, 1386, 1397.7, 1409.9, 1420, 1436.4, 1452, 1468, 1487, 1510], [-24, -27, -37, -45.5, -48.5, -47, -45, -43, -41.5, -38, -36])(z); skull = bone(['occipital-bone']); off = back[:, None] - Y; crest = Z < 1440 + first_hit(solid('occipital-bone'), np.c_[np.full(len(y), MID), y, np.full(len(y), 1440.)], A(0, 0, 1), 90) + 2
    inside = np.min([off, Y - front[:, None], bone(SPINE[:7]) + .55, skull + .7, Z - 1374.2, np.where(crest, 9, -9)], 0); P = np.stack([np.full(Y.shape, MID), Y, Z], -1); slope = np.gradient(back, z)[:, None]; d = np.maximum(off / np.sqrt(1 + slope ** 2), 0)
    save('nuchal-ligament', {'sheet': patch(P, *[(1.1 + 3. * np.exp(-(np.maximum(d - 2, 0) / 2) ** 2)) / 2] * 2, inside, 2.6, 1.9)})


BUILD = {'nuchal': nuchal, 'spine': spine, 'shoulder': lambda: [shoulder(*s) for s in SIDES], 'elbow': lambda: [elbow(*s) for s in SIDES], 'wrist': lambda: [wrist(*s) for s in SIDES], 'thumb': lambda: [thumb(*s) for s in SIDES], 'jaw': lambda: [heads(), *(jaw(*s) for s in SIDES)]}
GIVE = {'spine': ['pharynx', 'esophagus'], 'shoulder': [f'{s}-{x}' for s, _ in SIDES for x in ('clavicle', 'axillary-nerve', 'deltoid')], 'elbow': [], 'wrist': [f'{s}-radial-nerve' for s, _ in SIDES], 'thumb': [f'{s}-median-nerve' for s, _ in SIDES], 'jaw': ['mandible']}     # the parts of the body that make room in each


def build(k): afresh(*GIVE.get(k, [])); BUILD[k]()


if __name__ == '__main__':
    for k in sys.argv[1:] or BUILD: build(k)
    todo = [p['id'] for p in json.load(open(f'{HERE}/parts.json')) if kept(p['id']) is None]
    if todo: sys.exit(f"kept in tmp/; the file is written once these are built too: {', '.join(todo)}")
    twice = OWN.keys() & NEW.keys(); assert not twice, f'also reshaped by another piece: {twice}'
    np.savez_compressed(f'{HERE}/reshaped.npz', **{f'{k}|{x}': a / 1000 if x == 'v' else a.astype(np.int32) for k, s in sorted(OWN.items()) for x, a in zip('vf', s)})     # metres
    subprocess.run([f'{ROOT}/tools/blender-run.sh', '-P', f'{HERE}/build.py'], check=True, stdout=subprocess.DEVNULL); print(f'wrote {OUT}')
