"""What the new vessels have to find their way through: every shape of the head and neck, from the source and from the finished pieces, as an exact distance (millimetres);
and `course`, which lays a springy line along its landmarks and lets it settle between them."""
import re, sys
import numpy as np
from geom import *
from geom import _closest, scatter
from sect import NAMED, SKIP, moved, pieces
from tubes import Vessel

LOW = 1290.
KINDS = [  # name of the kind, pattern, room to keep (mm), how hard it is
    ('vessel', r'arter|vein$|vein of|aorta|venous|brachiocephalic trunk|branch of|costocervical|thyrocervical trunk', .35, 9.), ('nerve', r'nerve|(?<!choroid )plexus|vagus|sympathetic|gangli|spinal cord|spinal-cord|medulla|pons$|midbrain|peduncle|optic (tract|chiasm)', .25, 8.),
    ('node', r'lymph|duct', .15, 1.5), ('ear', r'external ear', .2, 2.), ('cartilage', r'cartilage|cricoid|trachea|ring', .3, 8.), ('bone', r'bone$|vertebra$|^atlas$|^axis$|mandible|maxilla$|rib$|clavicle|sternum|manubrium|vomer|scapula|ethmoid|sphenoid|concha|styloid process', .3, 18.),
    ('tooth', r'incisor|canine|molar|tooth', .3, 14.), ('brain', r'gyrus|lobule|occipital lobe$|insula|cerebell|callosum|pituitary|pineal|choroid plexus|white matter|hippocampus|amygdala|thalamus|geniculate body|colliculus|fornix|commissure|habenula|terminalis|telencephalon|cinereum|mammillary|caudate|putamen|pallidus|internal capsule', .1, 1.), ('organ', r'gland|tonsil|thyroid-gland|eyeball|sclera|esophag|oesophag|tongue$', .1, .9), ('disk', r'disk', .2, 3.), ('soft', r'', 0., .6)]

def cuts(v, f, o, t):
    """the loops in which a plane cuts a mesh: middle and mean half-width of each"""
    s = (v - o) @ t; a = s[f]; hit = (a.min(1) < 0) & (a.max(1) >= 0); T, s, F = v[f[hit]], a[hit], f[hit]; seg, key = [], []
    for x, y in ((0, 1), (1, 2), (2, 0)):
        z = (s[:, x] < 0) != (s[:, y] < 0); w = np.where(z, s[:, x] / np.where(z, s[:, x] - s[:, y], 1), 0)[:, None]; seg.append((z, T[:, x] + (T[:, y] - T[:, x]) * w)); key.append(np.sort(np.stack([F[:, x], F[:, y]], 1), 1) @ [len(v), 1])
    Z, X, K = np.stack([a[0] for a in seg], 1), np.stack([a[1] for a in seg], 1), np.stack(key, 1); ok = Z.sum(1) == 2; S, K = X[ok][Z[ok]].reshape(-1, 2, 3), K[ok][Z[ok]].reshape(-1, 2)
    if not len(S): return []
    u, inv = np.unique(K, return_inverse=True); inv = inv.reshape(-1, 2); l = connected_components(coo_matrix((np.ones(len(inv)), (inv[:, 0], inv[:, 1])), (len(u),) * 2), directed=False)[1][inv[:, 0]]; out = []
    for k in set(l): U = S[l == k]; m = U.mean((0, 1)); ar = np.abs(np.cross(U[:, 0] - m, U[:, 1] - m) @ t) / 2; out.append((((U.sum(1) + m) / 3 * ar[:, None]).sum(0) / max(ar.sum(), 1e-9), (ar.sum() / np.pi) ** .5))
    return out


def profile(i, step=1.):
    """centre line of a vessel of the source and its half-width (that of a circle of the same area), from true cross-sections; upwards"""
    def make():
        v, f = mesh(i); p = resample(centre_line((v, f), step=step), step)
        for it in range(4):
            t = tangent(soften(p, 3)); q = p.copy(); R = np.zeros(len(p))
            for k in range(len(p)):
                L = cuts(v, f, p[k], t[k])
                if L:
                    c = min(L, key=lambda c: np.linalg.norm(c[0] - p[k]))
                    if np.linalg.norm(c[0] - p[k]) < 4: q[k], R[k] = c
            p = q if it == 3 else resample(soften(q, 1), step)
        return (p, R) if p[0, 2] < p[-1, 2] else (p[::-1], R[::-1])
    return cached('profile-' + i, make)


class Shape:
    """one closed shape: signed distance (outside positive) and the direction away from it"""
    def __init__(s, name, box, load, src): s.name, s.box, s._load, s.src, s._f = name, box, load, src, None; s.kind, s.room, s.hard = next((k, m, h) for k, p, m, h in KINDS if re.search(p, name, re.I))
    @property
    def vf(s): return s._load()
    @property
    def F(s):
        if s._f is None:
            v, f = s._load(); f = f[:, ::-1] if volume(v, f) < 0 else f; ar = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1) / 2; f, ar = f[ar > 1e-7], ar[ar > 1e-7]; p, i = scatter(v, f, ar, 1.2)
            s._f = Field.__new__(Field); s._f.names = [s.name]; s._f.load((p, i, v[f], pseudo_normals(v, f), np.zeros(len(f), np.int32)))
        return s._f
    def __call__(s, q, reach=12.):
        d, g = s.F(q, reach)
        if s.kind in ('nerve', 'vessel', 'node', 'soft', 'organ'):                                       # at the tip of a thin branch or the edge of a thin sheet the nearest face can give the wrong side: rays decide
            w = np.nonzero(d < -.5)[0]
            if len(w): w = w[~inside(*s.vf, np.atleast_2d(q)[w])]; d[w], g[w] = -d[w], -g[w]
        return d, g


def load(own=True):
    """every shape of the head and neck as the page shows it; own: with those that this piece moves itself (left out while they are being laid)"""
    out = []; seen = set(); M = moved(own)
    for e in bp3d.CATALOG:
        if e['id'] in M and not len(M[e['id']][1]): continue     # taken out by a piece
        n = NAMED[e['id']]; v, f = weld(*M[e['id']]) if e['id'] in M else (None, None); b = np.array(e['bounds'], float) if v is None else np.array([v.min(0), v.max(0)]); key = (n, tuple(np.round(b.ravel(), 1)))
        if not n or b[1][2] < LOW or SKIP.search(n) or key in seen: continue
        seen.add(key); out.append(Shape(n, b, (lambda e: lambda: mesh(e))(e) if v is None else (lambda v, f: lambda: (v, f))(v, f), e['id']))
    for (p, k), (v, f) in pieces(own).items():
        if len(v) and v[:, 2].max() > LOW: out.append(Shape(k, np.array([v.min(0), v.max(0)]), (lambda v, f: lambda: (v, f))(*weld(v, f)), p))
    return out


class Cover(Field):
    """the outer face of the skin; inside the body the distance is negative"""
    def __init__(s, data): s.names = ['skin']; s.load(data)
    def __call__(s, p, reach=np.inf):
        sd, g = super().__call__(p, reach); m = sd > 12; return np.where(m, -sd, sd), np.where(m[:, None], -g, g)


def cover():
    """the skin of the source is a shell with two walls that meet in sharp folds round the eyes; cut there, the larger of its two sheets is the outer face"""
    def make():
        v, f = mesh('FJ2810'); n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); ar = np.linalg.norm(n, axis=1) / 2; n /= 2 * ar[:, None] + 1e-12
        e = np.sort(np.vstack([f[:, :2], f[:, 1:], f[:, ::2]]), 1); t = np.tile(np.arange(len(f)), 3); o = np.lexsort((e[:, 1], e[:, 0])); e, t = e[o], t[o]
        same = (e[1:] == e[:-1]).all(1); a, b = t[:-1][same], t[1:][same]; k = (n[a] * n[b]).sum(1) > .8
        l = connected_components(coo_matrix((np.ones(k.sum()), (a[k], b[k])), (len(f),) * 2), directed=False)[1]; out = (l == np.bincount(l, ar).argmax()) & (ar > 1e-7) & (v[f][:, :, 2].max(1) > LOW)
        p, i = scatter(v, f[out], ar[out], 1.5); return p, i, v[f[out]], pseudo_normals(v, f[out]), np.zeros(out.sum(), np.int32)
    return Cover(cached('skin', make))


OURS = re.compile(r'vagus-nerve|neck-lymph-nodes|superficial cervical artery|inferior thyroid artery', re.I)                      # what mends.py lays round the new vessels


class Scene:
    def __init__(s, own=False): s.shapes = [k for k in load(own) if own or not OURS.search(k.name)]; s.skin = cover(); s.laid = {}; s.log = {}

    def under(s, p, depth):
        """moves points straight in (or out) until they lie at the given depth under the outer face of the skin"""
        p = np.atleast_2d(np.asarray(p, float)).copy(); depth = np.broadcast_to(depth, (len(p),))
        for _ in range(12): sd, g = s.skin(p); p += g * np.clip(-depth - sd, -4, 4)[:, None]
        return p

    def spot(s, view, a, b, depth, sd=1):
        """the point that lies `depth` under the skin where a straight look at the body meets it: 'side' (a, b = y, z), 'front' or 'back' (a, b = x, z)"""
        if not hasattr(s, 'shell'): s.shell = mesh('FJ2810')
        o, d = {'side': ([140. * sd, a, b], [-1. * sd, 0, 0]), 'front': ([a, -260., b], [0, 1., 0]), 'back': ([a, 90., b], [0, -1., 0])}[view]; t = rays(*s.shell, np.array([o]), np.array([d]))[1][0]
        return s.under(np.array([o]) + np.array([d]) * (t + depth), depth)[0]

    def rest(s, p, gap, on, turns=8):
        """moves points until they lie at the distance `gap` from the nearest of the shapes `on`"""
        p = np.atleast_2d(np.asarray(p, float)).copy(); gap = np.broadcast_to(gap, (len(p),)); near = [k for k in on if ((k.box[0] < p.max(0) + 14) & (k.box[1] > p.min(0) - 14)).all()]
        for _ in range(turns):
            q = [k(p) for k in near]; d = np.array([x[0] for x in q]); j = d.argmin(0); i = np.arange(len(p)); p = p + np.array([x[1] for x in q])[j, i] * np.clip(gap - d[j, i], -4, 4)[:, None]
        return p

    def skull(s):
        if not hasattr(s, 'bones'): s.bones = [k for k in s.shapes if re.search('^(left |right )?(parietal|temporal) bone$|^frontal bone$|^sphenoid bone$|^occipital bone$', k.name, re.I)]
        return s.bones

    def inner(s, y, z, gap, sd=1):
        """the point that lies `gap` inside the inner face of the skull at this height and depth of the head (looking from the side)"""
        x = np.arange(90, 0, -.25); p = np.stack([x * sd, np.full(len(x), y), np.full(len(x), z)], 1); d = np.min([k(p)[0] for k in s.skull()], 0); i = np.nonzero(d < 0)[0][0]; j = next(j for j in range(i, len(x) - 4) if (d[j:j + 4] > 0).all())
        return s.rest(p[j:j + 1], gap, s.skull())[0]

    def cortex(s, sd):
        """the convolutions of one half of the brain"""
        n = 'left' if sd > 0 else 'right'; return [k for k in s.shapes if k.kind == 'brain' and n in k.name.lower() and not re.search('cerebell', k.name, re.I)]

    def seen(s, o, d, on):
        """where a straight look meets the first of the shapes `on`"""
        t = min(rays(*k.vf, np.array([o], float), np.array([d], float))[1][0] for k in on); return np.array(o, float) + np.array(d, float) * t

    def touching(s, P, r, skip=(), room=None):
        """every contact of a line of half-width r with the shapes round it: place, how far too close, direction away, hardness, name"""
        P = np.atleast_2d(P); r = np.broadcast_to(r, (len(P),)); lo, hi = (P - r[:, None] - 1).min(0), (P + r[:, None] + 1).max(0); out = []
        for k in s.shapes:
            if (k.box[1] < lo).any() or (k.box[0] > hi).any(): continue
            room_k, hard = k.room, k.hard
            for pat, val in dict(skip).items():
                if re.search(pat, k.name, re.I) or pat == k.kind: room_k, hard = (0, 0) if val is None else val
            if hard <= 0: continue
            i = np.nonzero(((P > k.box[0] - r[:, None] - 1) & (P < k.box[1] + r[:, None] + 1)).all(1))[0]
            if not len(i): continue
            sd, g = k(P[i]); x = r[i] + room_k - sd; m = x > 0
            if m.any(): out.append((i[m], x[m], g[m], np.full(m.sum(), hard), [k.name] * m.sum()))
        return out

    def course(s, name, pts, r, stiff=5., hold=(), skip={}, parent=None, other=(), clear=3., depth=None, step=1.2, turns=16, keep=1., spl=True, near_r=None):
        """lays a line through the landmarks pts, of half-width r (number, or [(fraction of length, value) ..]), and lets it settle. parent: name of the vessel it springs from, which it may touch near its start;
        other: further vessels that it may touch; clear: how far from its ends that holds, in half-widths of the parent; depth: least cover of skin over the vessel; hold: landmarks (by index) that do not give way."""
        pts = np.asarray(pts, float); T = spline(pts, step) if spl else resample(pts, step); n = len(T); u = arc(T) / arc(T)[-1]; R = np.interp(u, *zip(*r)) if isinstance(r, (list, tuple)) else np.full(n, float(r)); H = [nearest(T, pts[h])[0] for h in hold]
        def near(P):
            C = s.touching(P, R, skip); a = arc(P)
            for k, v in s.laid.items():
                if (v.hi < P.min(0) - R.max()).any() or (v.lo > P.max(0) + R.max()).any(): continue
                d, g, _ = v.near(P); x = R + .4 - d
                if k == parent or k in other: w = max(v.r.max(), R.max()) * clear; m0 = (a > w) & ((a[-1] - a > w) if k in other else True); x = np.where(m0, x, 0)
                m = x > 0
                if m.any(): C.append((np.nonzero(m)[0], x[m], g[m], np.full(m.sum(), 14.), None))
            if depth is not None or True:
                d, g = s.skin(P); x = d + R + (depth if depth is not None else 1.5); m = x > 0
                if m.any(): C.append((np.nonzero(m)[0], x[m], -g[m], np.full(m.sum(), 5.), None))
            if not C: return np.zeros(0, int), np.zeros(0), np.zeros((0, 3)), np.zeros(0)
            i, x, g, k = (np.concatenate([c[j] for c in C]) for j in range(4)); return i, x, g, k / keep
        P = settle(T, stiff, near, H, turns); v = Vessel(name, '', P, R, dense=.8); s.laid[name] = v; s.log[name] = dict(pts=pts, r=R, move=np.linalg.norm(P - T, axis=1)); return P, R

    def report(s, name, least=.5, skip={}):
        v = s.laid[name]; P, r = v.p, v.r; rows = {}
        for i, x, g, k, nm in s.touching(P, r, {**{q: (0, 1) for q in ('bone', 'nerve', 'vessel', 'node', 'organ', 'soft', 'cartilage', 'brain', 'ear', 'tooth', 'disk')}, **skip}): rows[nm[0]] = (round(float(x.max()), 1), P[i[x.argmax()]].round(0).tolist(), round(float(len(i) * .8), 0))
        for k, w in s.laid.items():
            if k == name: continue
            d = w.near(P)[0]; x = r - d; i = int(x.argmax())
            if x[i] > .2: rows['~' + k] = (round(float(x[i]), 1), P[i].round(0).tolist(), round(float((x > 0).sum() * .8), 0))
        a = s.skin(P)[0]; t = tangent(P); kap = np.linalg.norm(np.gradient(t, v.s, axis=0), axis=1); z = [(k, w) for k, w in sorted(rows.items(), key=lambda q: -q[1][0]) if w[0] >= least]
        print(f'{name}: {v.L:.0f} mm, skin over it {(-a - r).min():.1f}..{(-a - r).max():.1f}, tightest bend {1 / max((kap * r)[4:-4].max(), 1e-3):.1f} half-widths at {P[4:-4][(kap * r)[4:-4].argmax()].round(0).tolist()}, moved {s.log.get(name, dict(move=np.zeros(1)))["move"].max():.1f} |', '; '.join(f'{k} {w[0]} @{w[1]} {w[2]:.0f}mm' for k, w in z[:9]))
