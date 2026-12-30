"""The soft organs BodyParts3D lacks: lungs (five lobes), thyroid, parotids, tonsils and the lymph system, in its own frame.

    python3 models/body/organs/build.py            everything (14 minutes on a busy machine), from the project root
    python3 models/body/organs/build.py lungs      one stage: chest, space, warp, lungs, glands, lymph, export

Stages up to `export` run in plain Python (numpy, scipy, numba) and leave meshes in tmp/<stage>.npz; `export` calls Blender
through tools/blender-run.sh, which runs this same file to write organs.glb. Lengths are in mm until the export.
"""
import functools, hashlib, heapq, json, os, re, struct, subprocess, sys, time
import numpy as np
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE))); TMP = f'{HERE}/tmp'
sys.path.insert(0, f'{ROOT}/tools')
import bp3d
IN_BLENDER = 'bpy' in sys.modules or os.path.basename(sys.executable).lower().startswith('blender')
if not IN_BLENDER:
    from numba import njit
    from scipy import ndimage as ndi, sparse
    from scipy.sparse import csgraph, linalg as splinalg
    from scipy.interpolate import CubicSpline, PchipInterpolator as Pchip
    from scipy.spatial import cKDTree
else:
    njit = lambda *a, **k: (a[0] if a and callable(a[0]) else (lambda f: f))


# ---------------------------------------------------------------- voxels
class Grid:
    """A box of cubic voxels: org is the centre of voxel 0, h the spacing (mm)."""
    def __init__(s, lo, hi, h): s.org = np.asarray(lo, float); s.h = float(h); s.dim = tuple(int(np.ceil((b - a) / h)) + 1 for a, b in zip(lo, hi))
    def axes(s): return [s.org[k] + s.h * np.arange(s.dim[k]) for k in range(3)]
    def mesh(s): x, y, z = s.axes(); return x[:, None, None].astype(np.float32), y[None, :, None].astype(np.float32), z[None, None, :].astype(np.float32)
    def at(s, F, p, order=1): return ndi.map_coordinates(F, ((np.asarray(p) - s.org) / s.h).T, order=order, mode='nearest')
    def grad(s, F, p, e=1.0): return np.stack([(s.at(F, p + d) - s.at(F, p - d)) / (2 * e) for d in np.eye(3) * e], 1)


@njit
def _columns(tri, org, h, nx, ny, nz, W):
    for t in range(len(tri)):
        a, b, c = (tri[t, 0] - org) / h, (tri[t, 1] - org) / h, (tri[t, 2] - org) / h
        det = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
        if det == 0: continue
        for i in range(max(0, int(np.ceil(min(a[0], b[0], c[0])))), min(nx - 1, int(np.floor(max(a[0], b[0], c[0])))) + 1):
            for j in range(max(0, int(np.ceil(min(a[1], b[1], c[1])))), min(ny - 1, int(np.floor(max(a[1], b[1], c[1])))) + 1):
                u = ((i - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (j - a[1])) / det
                v = ((b[0] - a[0]) * (j - a[1]) - (i - a[0]) * (b[1] - a[1])) / det
                if u < 0 or v < 0 or u + v > 1: continue
                k = max(0, int(np.ceil(a[2] + u * (b[2] - a[2]) + v * (c[2] - a[2]))))
                if k < nz: W[i, j, k] += -1 if det > 0 else 1


@njit
def _skin(tri, org, h, nx, ny, nz, M):
    for t in range(len(tri)):
        a, b, c = tri[t, 0], tri[t, 1], tri[t, 2]
        n = int(np.sqrt(max(((b - a) ** 2).sum(), ((c - a) ** 2).sum(), ((c - b) ** 2).sum())) / (h * 0.5)) + 1
        for i in range(n + 1):
            for j in range(n + 1 - i):
                p = (a + (b - a) * (i / n) + (c - a) * (j / n) - org) / h
                x, y, z = int(np.rint(p[0])), int(np.rint(p[1])), int(np.rint(p[2]))
                if 0 <= x < nx and 0 <= y < ny and 0 <= z < nz: M[x, y, z] = True


def solid(g, v, f, skin=True):
    """Voxels inside a closed surface (signed crossings along z) and, with skin, those its triangles pass through."""
    W = np.zeros(g.dim, np.int16); _columns((v + [1.2345e-4, 2.3456e-4, 0])[f], g.org, g.h, *g.dim, W); M = np.cumsum(W, axis=2) != 0
    if skin: _skin(v[f], g.org, g.h, *g.dim, M)
    return M


def body(shapes):
    v, f = bp3d.arrays(shapes); return v * 1000, f


def fill(g, shapes, skin=True, plug=None):
    """Voxels inside the given shapes. For names that match `plug` (vessels whose meshes have open ends) the holes that remain in any slice are filled too."""
    M = np.zeros(g.dim, bool)
    for e in shapes:
        a, b = [np.array(q, float) for q in e['bounds']]; a = np.maximum(np.floor((a - g.org) / g.h).astype(int) - 1, 0); b = np.minimum(np.ceil((b - g.org) / g.h).astype(int) + 2, g.dim)
        if (b <= a).any(): continue
        q = Grid(g.org + g.h * a, g.org + g.h * b, g.h); q.dim = tuple(int(k) for k in b - a); m = solid(q, *body([e]), skin)
        if plug and re.search(plug, e['name'], re.I):
            for k in range(3): m |= ndi.binary_fill_holes(m, np.moveaxis(np.pad(np.array([[[0, 1, 0], [1, 1, 1], [0, 1, 0]]], bool), ((1, 1), (0, 0), (0, 0))), 0, k))
        M[tuple(slice(i, j) for i, j in zip(a, b))] |= m
    return M


def dist(g, M): return ndi.distance_transform_edt(~M).astype(np.float32) * g.h      # mm to a set of voxels
def sdf(g, M): return np.where(M, ndi.distance_transform_edt(M) - 0.5, 0.5 - ndi.distance_transform_edt(~M)).astype(np.float32) * g.h      # above 0 inside
def S(pattern): return bp3d.search(pattern)
def ids(*a): return [e for e in bp3d.CATALOG if e['id'] in a]


# ---------------------------------------------------------------- the chest: what the lungs must keep clear of
CHEST = Grid((-150, -225, 1020), (155, 14, 1389), 1.0)
WALL = S(r'^(left|right) .* rib$') + S('costal cartilage$') + S('^(manubrium|body of sternum|xiphoid)') + S('thoracic vertebra$') + S('^seventh cervical vertebra$') \
    + S('disk of .*(thoracic|seventh cervical)')
INNER = ids('FJ1451', 'FJ1451M', 'FJ1454', 'FJ1454M', 'FJ1455', 'FJ1455M', 'FJ1461', 'FJ1461M') + S('^posterior intercostal arteries$') + S('set of anterior intercostal veins') \
    + S('internal thoracic (artery|vein)') + S('(first|second) posterior intercostal') + ids('FJ1986', 'FJ1991')      # intercostal muscles, transversus thoracis and the vessels on the wall
DIAPHRAGM = S('^diaphragm$')
HEART = [e for e in S('^(wall|cavity) of ') + S('coronary (artery|sinus)') + S('(cardiac|marginal|interventricular) vein') + S('posterior vein of left ventricle')
         if e['bounds'][0][2] > 1150 and e['bounds'][1][2] < 1300]
VESSELS = S('^(arch of aorta|ascending aorta|descending thoracic aorta|descending aorta|superior vena cava|inferior vena cava|pulmonary trunk|brachiocephalic artery'
            '|(left|right) brachiocephalic vein|azygos vein|hemiazygos vein|accessory hemiazygos vein|(left|right) subclavian (artery|vein)|(left|right) common carotid artery'
            '|(left|right) internal jugular vein)$')
MIDDLE, THYMUS, NECK = S('^(esophagus|trachea)$'), S('lobe of thymus'), S('scalenus (anterior|medius)$')
ROOTS = S('^(right|left) main bronchus') + S('^(right|left) pulmonary artery$') + S('(right|left) (superior|inferior) pulmonary vein$')      # enter the lung at its root


def lobe_of(name):
    n = name.lower()
    if re.search('hepat|portal|liver|renal|kidney|duct|biliar', n) or not re.search('segmental|lingular', n): return None
    for lobe, pat in (('right-lower-lobe', 'right .*basal|right superior segmental'), ('left-lower-lobe', 'left .*basal|left superior segmental'),
                      ('right-upper-lobe', 'right (apical|posterior|anterior) segmental'), ('left-upper-lobe', 'left (apical|posterior|anterior) segmental|lingular'),
                      ('right-middle-lobe', '(^| )(lateral|medial) segmental')):
        if re.search(pat, n): return lobe


def trees():
    """This body's bronchi, arteries and veins of each lobe, by the names of the segments they serve."""
    T = {}
    for e in bp3d.CATALOG:
        lo, hi = e['bounds']; lobe = lobe_of(e['name'])
        if lobe and hi[2] > 1110 and lo[2] < 1370 and hi[1] > -190 and lo[1] < 0 and lo[0] > -125 and hi[0] < 130:
            T.setdefault(lobe, {}).setdefault('bronchi' if 'bronchial' in e['name'] else 'arteries' if 'artery' in e['name'] else 'veins', []).append(e)
    return T


def both(a, b, k):
    """The smaller of two fields, with the corner where they cross rounded over k mm."""
    h = np.maximum(k - np.abs(a - b), 0) / k; return np.minimum(a, b) - h * h * k / 4


def rolled(M, a):
    """Distance (mm) from shape M, with every hollow of its surface bridged that a ball of radius a cannot roll into."""
    d = ndi.distance_transform_edt(~M); far = d >= a; return np.where(far, d, a - ndi.distance_transform_edt(~far)).astype(np.float32)


def stage_chest():
    """Distances from everything the lungs must keep clear of."""
    g = CHEST; y = g.mesh()[1]; D = {}; soft = lambda M, s=1.0: ndi.gaussian_filter(-sdf(g, M), s); D['ribs'] = rolled(fill(g, WALL + INNER) | solid(g, *part(NERVES, 'intercostal')), 14)
    # The wall of the left atrium runs out along the lung veins. Those sleeves belong to the lung root; the auricle, a thin pocket in front of the veins (y below -103), belongs to the heart.
    atrium = fill(g, S('^wall of left atrium$')); core = dist(g, ndi.distance_transform_edt(atrium | fill(g, S('^cavity of left atrium$'))) >= 9) <= 9; sleeve = atrium & ~core & (y > -103)
    phrenic = solid(g, *part(NERVES, 'phrenic')); under = phrenic & (dist(g, fill(g, DIAPHRAGM)) < 6)      # its branches on the diaphragm leave no groove
    D['heart'] = ndi.gaussian_filter(rolled(fill(g, [e for e in HEART if 'left atrium' not in e['name']] + VESSELS + THYMUS) | core | (atrium & ~sleeve) | (phrenic & ~under), 12), 1.0)
    D['phrenic'] = soft(phrenic & ~under, 0.7); D['nerves'] = soft(under | solid(g, *part(NERVES, 'vagus|sympathetic|brachial|thoracic-spinal')), 0.7)
    for n, s in (('diaphragm', DIAPHRAGM), ('neck', NECK), ('middle', MIDDLE)): D[n] = soft(fill(g, s))
    D['roots'] = -sdf(g, fill(g, ROOTS) | sleeve); np.savez(f'{TMP}/chest.npz', **{k: v.astype(np.float16) for k, v in D.items()}); say('distances in the chest done')


# The front borders of the lungs, seen from the front: mm from the midline at each height. They run together behind the breastbone from its angle (z 1285 here) to the 4th cartilages (1211 to 1236); there the
# left one swings out to 3.5 cm from the edge of the breastbone, and comes back in at the 6th cartilage as the lingula (Gray p. 1310; the depth of the notch from Complete Anatomy).
FRONT = {'right': ([1150, 1165, 1176, 1186, 1197, 1210, 1238, 1262, 1284, 1293, 1301, 1309, 1318, 1332, 1345, 1390], [48, 27, 15, 8.5, 5, 3.4, 3, 4, 8, 12, 18, 25, 31, 38, 48, 60]),
         'left': ([1140, 1160, 1167, 1174, 1182, 1191, 1200, 1209, 1218, 1226, 1235, 1246, 1262, 1284, 1293, 1301, 1309, 1318, 1332, 1345, 1390], [33, 33, 35, 40, 46, 48.5, 47, 41, 30, 18, 9.5, 7, 6.5, 8, 12, 18, 25, 31, 38, 48, 60])}
# The lower borders at the end of a quiet breath out: height by the angle round the chest from the front (0) to the back (180 degrees). In front they start at the 6th cartilage and behind they end at the 10th
# thoracic spine (Gray p. 1311). At the side Gray's line runs over the 8th rib (z 1105 to 1124 here), but this diaphragm leaves less than 4 mm to the ribs below z 1155 (right) and 1130 (left), so the border ends there.
LOW = {'right': ([0, 18, 36, 54, 72, 90, 104, 114, 124, 134, 141, 148, 155, 162, 170, 180], [1186, 1184, 1177, 1172, 1166, 1160, 1156, 1147, 1132, 1118, 1114, 1116, 1123, 1130, 1139, 1149]),
       'left': ([0, 9, 18, 27, 36, 45, 54, 72, 90, 104, 117, 126, 135, 144, 153, 162, 180], [1182, 1179, 1174, 1167, 1156, 1149, 1144, 1136, 1130, 1127, 1121, 1116, 1115, 1118, 1126, 1134, 1150])}
least = lambda *a: functools.reduce(np.minimum, a)


def lining(g, ribs, s, tips):
    """The inner face of the chest wall round one lung, like a skin stretched over the ribs: distance inwards from it (mm). Seen from the middle of the lung its radius in every direction is evened out, further
    up and down than sideways, and allowed no further out than the ribs, the muscles between them and, above the first ribs, a dome over the apex. Where points `tips` of the bronchi and vessels would stick
    out of it, it swells softly round them, as far as the ribs leave room."""
    rib = np.concatenate([body(S(f'^{k} first rib$'))[0] for k in ('left', 'right')]); c = np.linalg.lstsq(np.c_[np.ones(len(rib)), rib[:, 1]], rib[:, 2], rcond=None)[0]      # the plane of the first ribs
    C = np.array([s * 62, -95, 1232.0]); A, E = np.meshgrid(np.radians(np.arange(0, 360, 1.5)), np.radians(np.arange(-64, 89.5, 1.0)), indexing='ij'); d = np.stack([np.cos(E) * np.sin(A), -np.cos(E) * np.cos(A), np.sin(E)], -1); r = np.arange(24, 236, 0.75)
    def out(P):      # below 0 behind the wall
        x, y, z = P.T; dome = 34 * (1 - np.sqrt(((s * x - 33) / 34) ** 2 + ((y + 82) / 42) ** 2 + ((z - 1322) / 36) ** 2)); return least(g.at(ribs, P), np.maximum(c[0] + c[1] * y - z - 2, dome + 1), s * x + 26)
    V = np.stack([out(C + d.reshape(-1, 3) * q) for q in r], 1); i = np.arange(len(V))
    def upto(gap):      # the radius at which `gap` mm are left to the wall
        k = np.where((V < gap).any(1), (V < gap).argmax(1), len(r) - 1); a, b = V[i, np.maximum(k - 1, 0)] - gap, V[i, k] - gap; return (r[k] - 0.75 * np.where(k > 0, np.clip(b / np.minimum(b - a, -1e-6), 0, 1), 0)).reshape(A.shape)
    R0, R1 = upto(1.0), upto(0.3); soft = np.clip((np.degrees(np.arccos(np.clip(d @ unit(np.array([[s * -29, 13, 118.0]]))[0], -1, 1))) - 14) / 20, 0.08, 1)      # less over the apex, which is more curved: evening it out would flatten it
    def even(R, up, side, top=None):
        """Spreads the radius out by `up` mm along the meridians and `side` mm across them, never above `top`. At the top every meridian runs on into the one opposite."""
        for _ in range(int(up ** 2 / 0.5)):
            q = np.pad(R, ((0, 0), (1, 1)), mode='edge'); q[:, 0] = 2 * R[:, 0] - R[:, 1]; q[:, -1] = (R[:, -1] + np.roll(R[:, -1], len(R) // 2)) / 2; hE, hA = R * np.radians(1.0), np.maximum(R * np.cos(E), 5) * np.radians(1.5)
            R = R + soft * (0.25 / np.maximum(hE, 1.0) ** 2 * (q[:, 2:] + q[:, :-2] - 2 * R) + np.minimum(0.25 * (side / up) ** 2 / hA ** 2, 0.2) * (np.roll(R, 1, 0) + np.roll(R, -1, 0) - 2 * R)); R = R if top is None else np.minimum(R, top)
        return R
    R = even(even(R0, 18, 9, R0), 20, 20); patch = lambda F, wide=16: even(ndi.maximum_filter(np.maximum(F, 0), (9, 13), mode=('wrap', 'nearest')), wide, wide)
    for _ in range(4): R = R - patch(R - R0)      # and back in where the last round pushed it out: over a width of 16 mm, so that no rib leaves a dent of its own
    q = tips - C; n = np.linalg.norm(q, axis=1); need = np.zeros_like(R); np.maximum.at(need, (np.round(np.degrees(np.arctan2(q[:, 0], -q[:, 1])) / 1.5).astype(int) % len(R), np.clip(np.round(np.degrees(np.arcsin(q[:, 2] / n)) + 64).astype(int), 0, R.shape[1] - 1)), n + 2)
    for _ in range(3): R = R + patch(np.minimum(need, R1) - R)
    for _ in range(4): R = R - patch(R - R1)
    R = R - 1.2 * patch(R - R1, 7)
    h = Grid(g.org, g.org + g.h * (np.array(g.dim) - 1), 2.0); q = np.stack(np.meshgrid(*h.axes(), indexing='ij'), -1) - C; n = np.linalg.norm(q, axis=-1); a = np.degrees(np.arctan2(q[..., 0], -q[..., 1])) % 360 / 1.5
    e = np.degrees(np.arcsin(q[..., 2] / np.maximum(n, 1e-6))) + 64; wrap = lambda F: np.pad(F, ((4, 4), (0, 0)), mode='wrap'); at = lambda F: ndi.map_coordinates(wrap(np.c_[F, np.full(len(F), F[:, -1].mean())]), [a + 4, np.clip(e, 0, A.shape[1])], order=1)
    gE = np.gradient(R, np.radians(1.0), axis=1) / R; gA = np.gradient(wrap(R), np.radians(1.5), axis=0)[4:-4] / (R * np.maximum(np.cos(E), 0.1)); W = (at(R) - n) * at(1 / np.sqrt(1 + np.minimum(gE ** 2 + gA ** 2, 8)))
    return ndi.affine_transform(W, np.full(3, g.h / h.h), 0, output_shape=g.dim, order=1, mode='nearest').astype(np.float32)


def opened(g, F, R, seed=None):
    """What a ball of radius R can sweep inside F > 0 without leaving it (with seed: without leaving the part round that voxel), as a distance field (mm, above 0 inside) finer than the voxels."""
    far = lambda M: ndi.distance_transform_edt(M) * g.h; to = lambda q, at: cKDTree(zero_points(g, q)).query(g.org + g.h * np.argwhere(at), workers=-1)[0]
    e = far(F > 0); d = np.where(F > 0, e, -1).astype(np.float32); m = (F > 0) & (e < R + 4); d[m] = to(F, m); core = d >= R      # d: true distance to the edge
    if seed is not None: l, _ = ndi.label(core); core = l == l[seed]
    c = np.where(core, d - R, np.minimum(d - R, -0.01)); m = ~core & (far(~core) < R + 4); out = np.where(core, d, -4).astype(np.float32); out[m] = R - to(c, m); return out


def stage_space():
    """The room each lung fills, as a distance field (above 0 inside)."""
    g = CHEST; x, y, z = g.mesh(); D = {k: v.astype(np.float32) for k, v in np.load(f'{TMP}/chest.npz').items()}; line = lambda at, val, q: Pchip(at, val)(q).astype(np.float32); seen = {}
    angle = np.clip(np.degrees(np.arctan2(np.abs(x), -(y + 100))), 0, 180); front = np.clip((-135 - y) / 8, 0, 1)
    for side, s in (('right', -1), ('left', 1)):
        sx = s * x; tips = tree_points(side, 1.5)[0]; W = lining(g, D['ribs'], s, tips[tips[:, 0] * s > 45]); seed = tuple(np.round(np.array([s * 75, -80, 1230]) - g.org).astype(int))
        # room for the pleura, the pericardium and a little fat
        free = least(W, D['diaphragm'] - 1.0, D['heart'] - 1.5 + 0.7 * front, D['neck'] - 1.0, D['nerves'] - np.clip(W / 4, 0, 1), D['phrenic'] - 2.0)
        free = np.where((y < -130) & (z > 1195) & (z < 1315) & (W < 9), np.maximum(free, 1.5 - np.abs(W + 0.8 - D['heart']) / 2), free)      # in front of the heart the lung is a thin sheet, 3 mm at least
        a = both(free, (z - (line(*LOW[side], angle) + 1.0 * np.minimum(W, 13))) / 1.4, 3)      # the lower border is a wedge against the ribs
        a = both(a, (z - line([0, 22, 34, 44, 56, 70, 160], [1145, 1145, 1137, 1125, 1105, 1080, 1000], sx)) / 1.6, 6)      # and beside the spine it climbs back to the 10th thoracic spine
        a = both(a, D['middle'] - line([1000, 1262, 1292, 1400], [1.3, 1.3, 6.5, 6.5], z), 6)      # beside the windpipe and gullet, room for the nodes and the thoracic duct
        a = both(a, D['roots'] - 1.0 + np.maximum(sx - 27, 0), 4)      # vessels and bronchus enter the lung at its root, in a hollow
        # behind the heart both come near the midline in front of the gullet; in front of the spine they leave room for the thoracic duct and azygos vein
        back = np.maximum(line([-240, -104, -86, 20], [5, 5, 11, 11], y), line([1000, 1300, 1322, 1400], [0, 0, 20, 21], z)); t = np.clip((y - line([1000, 1290, 1320, 1345, 1400], [-135, -135, -124, -114, -114], z)) / 26, 0, 1); t = t * t * (3 - 2 * t)
        zz = np.arange(1000, 1400, 0.25); f = Pchip(*FRONT[side])(np.clip(zz, FRONT[side][0][0], 1390)); q = np.stack(np.meshgrid(sx.ravel(), z.ravel(), indexing='ij'), -1).reshape(-1, 2)
        E = (cKDTree(np.stack([f, zz], 1)).query(q, workers=-1)[0] * np.sign(q[:, 0] - np.interp(q[:, 1], zz, f))).reshape(g.dim[0], 1, g.dim[2]).astype(np.float32)      # distance from the front border, seen from the front
        a = both(a, (1 - t) * E + t * (sx - back), 3); a = both(a, (2.4 + 1.5 * E - np.minimum(W, 40)) / 1.8 + 60 * t, 3)      # a thin edge that lies against the chest wall
        # smooth, and closed to gaps narrower than a ball of 9 mm; thinner edges only near that shape, at the front and lower borders
        big = opened(g, a, 9, seed); near = dist(g, big > 0); rim = opened(g, least(a - 3.5 * np.clip((z - 1310) / 28, 0, 1), line([1000, 1318, 1350, 1400], [-116, -116, -76, -76], z) - y, 40 - W, 70 - near, 95 - E), 1.0), opened(g, least(a, 1192 - z, 28 - W, 45 - near, np.maximum(sx - 30, y + 62)), 1.6)
        F = np.maximum(big, np.maximum(*rim)); F = np.maximum(F, np.minimum(-opened(g, -F, 2.5), a)); F = ndi.gaussian_filter(F, 0.9); l, _ = ndi.label(F > 0);      # the second step fills pits narrower than 5 mm
        F = np.where((l == l[seed]) | (F <= 0), F, -0.5)
        q = sdf(g, F > 0); seen[side] = np.where(np.abs(q) < 2, np.clip(F, -2.5, 2.5), q).astype(np.float32); say(side, 'pleural space cm3', round(float((F > 0).sum()) / 1000))
    np.savez(f'{TMP}/space.npz', **seen)


# ---------------------------------------------------------------- the lungs: the atlas lobes, scaled and turned, then warped into this chest
ATLAS = f'{ROOT}/research/body/atlas/lung-male/3d-vh-m-lung.glb'
LOBES = {'left': {'left-upper-lobe': range(1, 7), 'left-lower-lobe': range(7, 13)},
         'right': {'right-upper-lobe': range(23, 27), 'right-middle-lobe': range(14, 17), 'right-lower-lobe': range(17, 23)}}      # mesh numbers in the atlas file


def glb_meshes(path, which):
    """Some meshes of a .glb file (their numbers, or a function of the file's contents that gives them) joined, in mm and in the body's axes (the file is Y up)."""
    raw = open(path, 'rb').read(); n = struct.unpack('<I', raw[12:16])[0]; js = json.loads(raw[20:20 + n]); data = raw[28 + n:]; which = which(js) if callable(which) else which
    def read(i):
        a = js['accessors'][i]; b = js['bufferViews'][a['bufferView']]; t = {5123: np.uint16, 5125: np.uint32, 5126: np.float32}[a['componentType']]
        assert not b.get('byteStride') or b['byteStride'] == t().itemsize * {'SCALAR': 1, 'VEC3': 3}[a['type']]
        return np.frombuffer(data, t, a['count'] * {'SCALAR': 1, 'VEC3': 3}[a['type']], b.get('byteOffset', 0) + a.get('byteOffset', 0))
    vs, fs, at = [], [], 0
    for k in which:
        for p in js['meshes'][k]['primitives']:
            v = read(p['attributes']['POSITION']).reshape(-1, 3).astype(float) * 1000; vs.append(np.c_[v[:, 0], -v[:, 2], v[:, 1]]); fs.append(read(p['indices']).reshape(-1, 3).astype(np.int64) + at); at += len(v)
    v, i = np.unique(np.round(np.concatenate(vs), 3), axis=0, return_inverse=True); f = i.ravel()[np.concatenate(fs)]
    return v, f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]


def part(path, pattern):
    """The parts of a neighbour's file whose names match, as one shape."""
    return glb_meshes(path, lambda js: [n['mesh'] for n in js['nodes'] if re.search(pattern, n['name'])])


def similarity(p, q):
    """Scale, rotation and shift that take points p nearest to points q (Umeyama)."""
    a, b = p.mean(0), q.mean(0); u, d, vt = np.linalg.svd((q - b).T @ (p - a) / len(p)); e = np.diag([1, 1, np.sign(np.linalg.det(u @ vt))]); R = u @ e @ vt
    c = np.trace(np.diag(d) @ e) / ((p - a) ** 2).sum(1).mean(); return c, R, b - c * R @ a


def zero_points(g, F, step=1):
    """Points on the surface F = 0, one for every voxel edge it crosses."""
    out = []
    for k in range(3):
        a = np.moveaxis(F, k, 0); i = np.argwhere((a[:-1] > 0) != (a[1:] > 0))[::step]; u, w = a[tuple(i.T)], a[tuple((i + [1, 0, 0]).T)]
        p = i.astype(float); p[:, 0] += u / (u - w); out.append(np.stack(np.insert([p[:, 1], p[:, 2]], k, p[:, 0], axis=0), 1))
    return g.org + g.h * np.concatenate(out)


def register(side, F):
    """Where each point of this chest lies in the atlas lung: a similarity transform first, then a smooth warp (demons on distance maps)."""
    lobes = {n: glb_meshes(ATLAS, k) for n, k in LOBES[side].items()}; allv = np.concatenate([v for v, _ in lobes.values()])
    A = Grid(allv.min(0) - 30, allv.max(0) + 30, 1.5); inside = {n: solid(A, v, f, skin=False) for n, (v, f) in lobes.items()}
    d_lobe = {n: -sdf(A, m) for n, m in inside.items()}      # below 0 inside the lobe
    whole = sdf(A, dist(A, dist(A, np.any(list(inside.values()), axis=0)) > 3) > 3)      # the lobes with the cracks between them filled
    q, p = zero_points(CHEST, F, 7), zero_points(A, whole, 3)
    c, R, t = 1.0, np.eye(3), q.mean(0) - p.mean(0); tq = cKDTree(q); gaps = []
    for _ in range(60):      # nearest points both ways
        w = c * p @ R.T + t; e, i = tq.query(w); e2, j = cKDTree(w).query(q); gaps.append(np.r_[e, e2].mean())
        c, R, t = similarity(np.r_[p, p[j]], np.r_[q[i], q])
    lo, hi = q.min(0) - 24, q.max(0) + 24; g = Grid(lo, hi, 2.5); X = np.stack(np.meshgrid(*g.axes(), indexing='ij'), -1).astype(np.float32); pts = X.reshape(-1, 3)
    T = np.clip(CHEST.at(F, pts).reshape(g.dim), -20, 20); back = lambda P: (P - t) @ R / c
    look = lambda P: np.clip(A.at(whole, back(P)), -20 / c, 20 / c) * c; u = np.zeros(g.dim + (3,), np.float32)
    for sig in [14] * 25 + [10] * 30 + [7] * 40 + [5.5] * 60:      # stiff to supple, in mm
        M = look(pts + u.reshape(-1, 3)).reshape(g.dim); e = T - M; G = np.stack(np.gradient(M, g.h), -1)
        u += (e / ((G ** 2).sum(-1) + 0.4 + e ** 2 / 60))[..., None] * G
        for k in range(3): u[..., k] = ndi.gaussian_filter(u[..., k], sig / g.h)
    J = np.linalg.det(np.eye(3) + np.stack([np.stack(np.gradient(u[..., k], g.h), -1) for k in range(3)], -2)); M = look(pts + u.reshape(-1, 3)).reshape(g.dim)
    near = np.abs(T) < 2; res = np.abs(M - T)[near]; w = np.linalg.norm(u, axis=-1)[T > 0]
    info = {'scale': round(float(c), 4), 'turned_degrees': round(float(np.degrees(np.arccos((np.trace(R) - 1) / 2))), 2), 'mean_gap_after_similarity_mm': round(float(gaps[-1]), 2),
            'warp_mean_mm': round(float(w.mean()), 2), 'warp_p95_mm': round(float(np.percentile(w, 95)), 2), 'warp_max_mm': round(float(w.max()), 2),
            'mean_gap_after_warp_mm': round(float(res.mean()), 2), 'p95_gap_after_warp_mm': round(float(np.percentile(res, 95)), 2),
            'volume_change_min_max': [round(float(J[T > 0].min()), 2), round(float(J[T > 0].max()), 2)]}
    say(side, info); return g, u, back, A, d_lobe, info


MISNAMED = ('FJ2939', 'FJ2940', 'FJ2941', 'FJ2942', 'FJ2943')      # "Left posterior segmental vein", but they lie 2 cm deep in the lower lobe, where its superior segment has no vein of its own


def tree_points(side, step=2.0):
    """Points of this body's bronchi and lung vessels with the lobe each belongs to and a weight."""
    P, L, W = [], [], []
    for lobe, kinds in trees().items():
        for kind, es in kinds.items():
            for e in es:
                own = 'left-lower-lobe' if e['id'] in MISNAMED else lobe
                if not own.startswith(side): continue
                p = body([e])[0]; p = p[np.unique(np.round(p / step), axis=0, return_index=True)[1]]
                P.append(p); L += [own] * len(p); W += [0.5 if kind == 'veins' else 1.0] * len(p)
    return np.concatenate(P), np.array(L), np.array(W)


def bspline_rows(g, p):
    """Sparse matrix that evaluates a cubic B-spline field with its knots on grid g at points p."""
    q = (p - g.org) / g.h; i = np.floor(q).astype(int); t = q - i; rows, cols, vals = [], [], []
    w = [np.stack([(1 - x) ** 3, 3 * x ** 3 - 6 * x ** 2 + 4, -3 * x ** 3 + 3 * x ** 2 + 3 * x + 1, x ** 3]) / 6 for x in t.T]
    for a in range(4):
        for b in range(4):
            for c in range(4):
                j = [np.clip(i[:, k] + o - 1, 0, g.dim[k] - 1) for k, o in enumerate((a, b, c))]
                rows.append(np.arange(len(p))); cols.append(np.ravel_multi_index(j, g.dim)); vals.append(w[0][a] * w[1][b] * w[2][c])
    return sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), (len(p), int(np.prod(g.dim))))


def settle_fissures(side, g, d, stiff=4.0, margin=5.0):
    """Shift the warped fissures as little and as smoothly as possible so that this body's bronchi and vessels fall in their own lobes.
    d: distance to each lobe on grid g (below 0 inside). Returns the same fields with a smooth correction added; the lobe at a point is the one with the least."""
    names = list(d); P, L, W = tree_points(side); C = Grid(g.org - 12, g.org + g.h * np.array(g.dim) + 12, 12.0); n = int(np.prod(C.dim)); B = bspline_rows(C, P)
    v = np.stack([g.at(d[k], P) for k in names]); own = np.array([names.index(k) for k in L]); rows, rhs, wt = [], [], []
    for m in range(len(names)):
        i = np.where(own != m)[0]; full = []
        for k in range(len(names)):      # c_m - c_own at each point
            full.append(B[i] * 1.0 if k == m else sparse.diags(-(own[i] == k).astype(float)) @ B[i])
        rows.append(sparse.hstack(full)); rhs.append(margin - (v[m, i] - v[own[i], i])); wt.append(W[i])
    A = sparse.vstack(rows).tocsr(); b = np.concatenate(rhs); w = np.concatenate(wt); one = [sparse.diags([1.0, -2.0, 1.0], [-1, 0, 1], (k, k)) for k in C.dim]; I = [sparse.eye(k) for k in C.dim]
    lap = sum(sparse.kron(sparse.kron(one[0] if k == 0 else I[0], one[1] if k == 1 else I[1]), one[2] if k == 2 else I[2]) for k in range(3)); reg = sparse.block_diag([stiff * lap.T @ lap + 0.02 * sparse.eye(n)] * len(names)).tocsr()
    c = np.zeros(n * len(names))
    for _ in range(25):      # only points on the wrong side, or too near the fissure, pull
        on = (A @ c < b).astype(float) * w; H = A.T @ sparse.diags(on) @ A + reg; c, _ = splinalg.cg(H, A.T @ (on * b), c, rtol=1e-4, maxiter=400)
    X = np.stack(np.meshgrid(*g.axes(), indexing='ij'), -1).reshape(-1, 3); out = {}
    for k, name in enumerate(names):
        f = np.concatenate([bspline_rows(C, q) @ c[k * n:(k + 1) * n] for q in np.array_split(X, 20)]).reshape(g.dim); out[name] = ndi.gaussian_filter(d[name] + f, 2.5 / g.h).astype(np.float32)
    return out


def stage_warp():
    z = np.load(f'{TMP}/space.npz')
    for side in ('left', 'right'):
        g, u, back, A, d_lobe, info = register(side, z[side])
        P = np.stack(np.meshgrid(*g.axes(), indexing='ij'), -1).reshape(-1, 3) + u.reshape(-1, 3); at = back(P)
        np.savez(f'{TMP}/reg_{side}.npz', org=g.org, h=g.h, dim=g.dim, info=json.dumps(info), **{n: A.at(d, at).reshape(g.dim).astype(np.float32) for n, d in d_lobe.items()})


# ---------------------------------------------------------------- from fields to meshes
def net(g, L):
    """Surface net of a labelled volume: one point per mixed cell, one quad per voxel edge between two labels. Quads carry the pair of labels their normal runs between."""
    L = L.astype(np.int16); quads, pairs = [], []; dim = np.array(L.shape)
    for k in range(3):
        a = np.moveaxis(L, k, 0); i = np.argwhere(a[:-1] != a[1:]); i = i[np.all((i[:, 1:] > 0) & (i[:, 1:] < np.array(a.shape[1:]) - 1), axis=1)]
        pairs.append(np.stack([a[tuple(i.T)], a[tuple((i + [1, 0, 0]).T)]], 1)); u, v = (k + 1) % 3, (k + 2) % 3
        full = np.empty((len(i), 3), int); full[:, k] = i[:, 0]; rest = [r for r in range(3) if r != k]; full[:, rest[0]], full[:, rest[1]] = i[:, 1], i[:, 2]
        q = []
        for du, dv in ((-1, -1), (0, -1), (0, 0), (-1, 0)): c = full.copy(); c[:, u] += du; c[:, v] += dv; q.append(np.ravel_multi_index(c.T, dim))
        quads.append(np.stack(q, 1))
    quads, pairs = np.concatenate(quads), np.concatenate(pairs); cells, inv = np.unique(quads, return_inverse=True); c = np.stack(np.unravel_index(cells, dim), 1)
    corner = np.stack([L[tuple((c + o).T)] for o in np.ndindex(2, 2, 2)], 1)
    at = np.zeros((len(c), 3)); cnt = np.zeros(len(c)); O = np.array(list(np.ndindex(2, 2, 2)))
    for p in range(8):
        for q in range(p + 1, 8):
            if np.abs(O[p] - O[q]).sum() == 1: m = corner[:, p] != corner[:, q]; at[m] += (O[p] + O[q]) / 2; cnt[m] += 1
    return g.org + g.h * (c + at / cnt[:, None]), inv.reshape(-1, 4), pairs, corner


def tidy(L, rounds=40):
    """Relabel single voxels until, in every block of eight, each label and its surroundings hang together by faces: then no edge of the net is shared by four quads."""
    O = np.array(list(np.ndindex(2, 2, 2))); near = [[j for j in range(8) if np.abs(O[i] - O[j]).sum() == 1] for i in range(8)]
    def joined(s):
        if not s: return True
        seen, todo = {min(s)}, [min(s)]
        while todo: todo += [j for j in near[todo.pop()] if j in s and j not in seen and not seen.add(j)]
        return len(seen) == len(s)
    fine = np.array([joined({i for i in range(8) if b >> i & 1}) and joined({i for i in range(8) if not b >> i & 1}) for b in range(256)]); L = L.copy(); n = L.max() + 1
    for turn in range(rounds):
        bad = np.zeros(tuple(np.array(L.shape) - 1), bool)
        for a in range(n):
            M = (L == a).astype(np.int16); bad |= ~fine[sum(M[tuple(slice(o[k], L.shape[k] - 1 + o[k]) for k in range(3))] << i for i, o in enumerate(O))]
        for k in range(3):      # nor may a label touch itself across the corner of a square of four with two others between
            A = np.moveaxis(L, k, 2); p, q, r, t = A[:-1, :-1], A[1:, :-1], A[1:, 1:], A[:-1, 1:]; x = ((p == r) & (q != p) & (t != p)) | ((q == t) & (p != q) & (r != q)); bad |= np.moveaxis(x[:, :, :-1] | x[:, :, 1:], 2, k)
        bad = np.argwhere(bad)
        if not len(bad): break
        for c in bad:
            pick = []
            for o in O: p = c + o; b = L[tuple(slice(max(0, k - 1), k + 2) for k in p)]; cnt = np.bincount(b.ravel(), minlength=n); own = cnt[L[tuple(p)]]; cnt[L[tuple(p)]] = 0; pick.append((own, tuple(p), cnt.argmax()))
            _, p, l = sorted(pick)[turn // 5 % 8]; L[p] = l      # the voxel with the fewest of its kind around it; later the next, so as not to go round in circles
    return L


def single_corners(L):
    """Where three lobes meet the surface one cell should hold all four labels. Two side by side would fall on the same spot, so one voxel there changes its label."""
    full = lambda M: np.argwhere(np.bitwise_or.reduce([1 << M[tuple(slice(o[k], M.shape[k] - 1 + o[k]) for k in range(3))] for o in np.ndindex(2, 2, 2)]) == 15)
    L = L.copy(); c = full(L)
    for p in [p for i, p in enumerate(c) if any(np.abs(p - q).max() == 1 for q in c[:i])]:
        box = tuple(slice(k - 4, k + 6) for k in p); B = L[box]; tries = []
        for x in np.ndindex(4, 4, 4):
            x = tuple(np.array(x) + 3); near = np.bincount(B[tuple(slice(k - 1, k + 2) for k in x)].ravel(), minlength=4)
            for l in np.where(near)[0]:
                M = B.copy(); M[x] = l
                if l != B[x] and len(full(M)) < len(full(B)) and (tidy(M) == M).all(): tries.append((near[l] - near[B[x]], x, l))
        if tries: _, x, l = max(tries); B[x] = l
    return L


def triangles(v, quads, pairs):
    """Quads cut along the shorter diagonal, or along the other where only that one leaves both halves facing the same way, unless that line is already an edge or the diagonal of another quad."""
    a, b, c, d = (v[quads[:, k]] for k in range(4)); s = np.linalg.norm(a - c, axis=1) <= np.linalg.norm(b - d, axis=1); q = quads; key = lambda x, y: np.minimum(x, y) * len(v) + np.maximum(x, y)
    n = lambda x, y, z: (lambda m: m / np.maximum(np.linalg.norm(m, axis=1), 1e-12)[:, None])(np.cross(y - x, z - x)); ac, bd = (n(a, b, c) * n(a, c, d)).sum(1), (n(a, b, d) * n(b, c, d)).sum(1); s = np.where((ac > 0.3) != (bd > 0.3), ac > bd, s)
    rim = np.unique(np.concatenate([key(q[:, k], q[:, (k + 1) % 4]) for k in range(4)]))
    for _ in range(6):
        k = np.where(s, key(q[:, 0], q[:, 2]), key(q[:, 1], q[:, 3])); _, i, n = np.unique(k, return_inverse=True, return_counts=True); s[np.isin(k, rim)] ^= True; twin = np.where((n[i] > 1) & ~np.isin(k, rim))[0]
        if not len(twin): break
        first = np.unique(k[twin], return_index=True)[1]; s[twin[first]] ^= True
    t = np.where(s[:, None, None], np.stack([q[:, [0, 1, 2]], q[:, [0, 2, 3]]], 1), np.stack([q[:, [0, 1, 3]], q[:, [1, 2, 3]]], 1)); return t.reshape(-1, 3), np.repeat(pairs, 2, axis=0)


def edges_of(f): return np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)


@njit
def _try(a, b, V, Q, kind, F, VF, nf, out):
    """Cost and best place for joining a and b; below 0 if not allowed."""
    shared = 0
    for i in range(nf[a]):
        f = F[VF[a, i]]
        if f[0] == b or f[1] == b or f[2] == b: shared += 1
    if kind[a] and kind[b] and (shared == 2 or (kind[a] == 2 and kind[b] == 2)): return -1.0
    q = Q[a] + Q[b]; best = 1e30; P = np.zeros((4, 3)); n = 0
    if kind[a] > kind[b]: P[0] = V[a]; n = 1
    elif kind[b] > kind[a]: P[0] = V[b]; n = 1
    else:
        P[0] = (V[a] + V[b]) / 2; P[1] = V[a]; P[2] = V[b]; n = 3
        if kind[a] == 0:
            M = np.array([[q[0], q[1], q[2]], [q[1], q[4], q[5]], [q[2], q[5], q[7]]]); d = np.linalg.det(M); s = q[0] + q[4] + q[7]
            if d > 1e-4 * s ** 3: P[3] = np.linalg.solve(M, -np.array([q[3], q[6], q[8]])); n = 4
            if n == 4 and ((P[3] - P[0]) ** 2).sum() > ((V[a] - V[b]) ** 2).sum(): n = 3
    for k in range(n):
        x, y, z = P[k]; c = q[0]*x*x + 2*q[1]*x*y + 2*q[2]*x*z + 2*q[3]*x + q[4]*y*y + 2*q[5]*y*z + 2*q[6]*y + q[7]*z*z + 2*q[8]*z + q[9]
        if c < best: best = c; out[:] = P[k]
    L2 = ((V[a] - V[b]) ** 2).sum(); return max(best, 0.0) + 2e-4 * L2 * L2


@njit
def _collapse(V, F, kind, weight, target, curve):
    """Quadric edge collapse on sheets that may meet three at an edge. kind: 0 inside a sheet, 1 on the line where sheets meet, 2 where such lines meet."""
    n, m = len(V), len(F); K = 64; VF = np.full((n, K), -1); nf = np.zeros(n, np.int64); Q = np.zeros((n, 10)); live = np.ones(m, np.bool_); stamp = np.zeros(n, np.int64); out = np.zeros(3)
    def add(v, p, d, w):
        x, y, z = p; Q[v] += w * np.array([x*x, x*y, x*z, x*d, y*y, y*z, y*d, z*z, z*d, d*d])
    for i in range(m):
        a, b, c = V[F[i, 0]], V[F[i, 1]], V[F[i, 2]]; N = np.cross(b - a, c - a); A = np.sqrt((N ** 2).sum())
        for k in range(3): VF[F[i, k], nf[F[i, k]]] = i; nf[F[i, k]] += 1
        if A < 1e-12: continue
        N /= A
        for k in range(3): add(F[i, k], N, -(N * a).sum(), A / 6)
        for k in range(3):      # hold the line where sheets meet
            p, q = F[i, k], F[i, (k + 1) % 3]
            if kind[p] and kind[q] and curve[i, k]:
                e = V[q] - V[p]; w = np.cross(N, e); l = np.sqrt((w ** 2).sum())
                if l > 1e-9: w /= l; add(p, w, -(w * V[p]).sum(), l * l); add(q, w, -(w * V[p]).sum(), l * l)
    heap = [(0.0, 0, 0, 0, 0)]; heap.pop()
    def push(a, b):
        c = _try(a, b, V, Q, kind, F, VF, nf, out)
        if c >= 0: heapq.heappush(heap, (c, a, b, stamp[a], stamp[b]))
    for i in range(m):
        for k in range(3):
            a, b = F[i, k], F[i, (k + 1) % 3]
            if a < b or curve[i, k]: push(min(a, b), max(a, b))
    total = weight.sum(); nb = np.zeros(4 * K, np.int64)
    while total > target and len(heap):
        c, a, b, sa, sb = heapq.heappop(heap)
        if stamp[a] != sa or stamp[b] != sb: continue
        if _try(a, b, V, Q, kind, F, VF, nf, out) < 0: continue
        # the two rings may meet only at the triangles that share the edge
        na = 0; shared = 0; common = 0
        for i in range(nf[a]):
            f = F[VF[a, i]]; hit = False
            for k in range(3): hit |= f[k] == b
            shared += hit
            for k in range(3):
                if f[k] != a and f[k] != b:
                    seen = False
                    for j in range(na): seen |= nb[j] == f[k]
                    if not seen: nb[na] = f[k]; na += 1
        cnt = np.zeros(na, np.bool_)
        for i in range(nf[b]):
            f = F[VF[b, i]]
            for k in range(3):
                for j in range(na):
                    if nb[j] == f[k]: cnt[j] = True
        common = cnt.sum()
        if common != shared or nf[a] + nf[b] - 2 * shared > (14 if kind[a] + kind[b] == 0 else 30): continue
        good = True
        for v in (a, b):
            for i in range(nf[v]):
                f = F[VF[v, i]]; both = 0
                for k in range(3): both += f[k] == a or f[k] == b
                if both > 1: continue
                p = [V[f[0]], V[f[1]], V[f[2]]]; N0 = np.cross(p[1] - p[0], p[2] - p[0]); s1 = ((p[1] - p[0]) ** 2).sum() + ((p[2] - p[1]) ** 2).sum() + ((p[0] - p[2]) ** 2).sum()
                for k in range(3):
                    if f[k] == v: p[k] = out.copy()
                N1 = np.cross(p[1] - p[0], p[2] - p[0]); l0, l1 = np.sqrt((N0 ** 2).sum()), np.sqrt((N1 ** 2).sum())
                s2 = ((p[1] - p[0]) ** 2).sum() + ((p[2] - p[1]) ** 2).sum() + ((p[0] - p[2]) ** 2).sum()
                if (l0 > 0.02 and (N0 * N1).sum() < 0.6 * l0 * l1) or (l1 * 3.46 < 0.22 * s2 and l1 * s1 <= l0 * s2 * 1.05): good = False; break      # no face may turn over, or become a sliver
            if not good: break
        if not good: continue
        V[a] = out; Q[a] += Q[b]; kind[a] = max(kind[a], kind[b]); keep = 0
        for i in range(nf[a]):
            t = VF[a, i]; f = F[t]
            if f[0] == b or f[1] == b or f[2] == b:
                live[t] = False; total -= weight[t]
                for k in range(3):
                    w = f[k]
                    if w != a and w != b:
                        j = 0
                        while VF[w, j] != t: j += 1
                        nf[w] -= 1; VF[w, j] = VF[w, nf[w]]
            else: VF[a, keep] = t; keep += 1
        for i in range(nf[b]):
            t = VF[b, i]
            if live[t]:
                for k in range(3):
                    if F[t, k] == b: F[t, k] = a
                VF[a, keep] = t; keep += 1
        nf[a] = keep; nf[b] = 0; stamp[a] += 1; stamp[b] += 1; na = 0
        for i in range(keep):
            for k in range(3):
                w = F[VF[a, i], k]
                if w != a:
                    seen = False
                    for j in range(na): seen |= nb[j] == w
                    if not seen: nb[na] = w; na += 1
        for j in range(na): push(min(a, nb[j]), max(a, nb[j]))
    return live


def simplify(v, f, kind, weight, target):
    """Fewer triangles, keeping the lines where sheets meet. Returns points, triangles and which triangles stayed."""
    e = edges_of(f); _, i, c = np.unique(e, axis=0, return_inverse=True, return_counts=True); curve = (c[i.ravel()] != 2).reshape(3, -1).T
    v, f = v.astype(np.float64).copy(), f.astype(np.int64).copy(); live = _collapse(v, f, kind.astype(np.int64).copy(), weight.astype(np.float64), float(target), curve)
    f = f[live]; u, i = np.unique(f, return_inverse=True); return v[u], i.reshape(-1, 3), live


def no_slivers(v, f, pr, thin=0.15, short=0.4):
    """Points less than `short` mm from the next one go into that one; those on a line where sheets meet only along it. Triangles less than `thin` mm high, left over beside these lines, pass their long side on to the triangle beyond it."""
    face = lambda f: np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); more = True
    while more:
        e, c = np.unique(edges_of(f), axis=0, return_counts=True); deg = np.bincount(e[c != 2].ravel(), minlength=len(v)); l = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1); more = False
        for k in np.argsort(l)[:(l < short).sum()]:
            own = 2 * (c[k] != 2); a, b = e[k] if deg[e[k, 0]] == own else e[k, ::-1]; ha, hb = (f == a).any(1), (f == b).any(1); g = np.where(f == a, b, f); m = ha & ~hb; x, y = face(f[m]), face(g[m])
            if deg[a] == own and len(np.intersect1d(f[ha], f[hb])) == 2 + (ha & hb).sum() and ((x * y).sum(1) > 0.3 * np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)).all(): f, pr, more = g[~(ha & hb)], pr[~(ha & hb)], True; break
    f, pr = np.where(pr[:, :1] > pr[:, 1:], f[:, ::-1], f), np.sort(pr, 1); height = lambda t: np.linalg.norm(np.cross(v[t[1]] - v[t[0]], v[t[2]] - v[t[0]])) / max(np.linalg.norm(v[t[i]] - v[t[i - 1]]) for i in range(3))
    for _ in range(50):
        at = {(*pr[t], q[i - 1], q[i]): t for t, q in enumerate(f.tolist()) for i in range(3)}; low = sorted((h, t) for t, h in enumerate(map(height, f)) if h < thin)
        for h, t in low:
            q = f[t].tolist(); i = max(range(3), key=lambda i: np.linalg.norm(v[q[i]] - v[q[i - 1]])); a, b, m = q[i - 1], q[i], q[i - 2]; u = at.get((*pr[t], b, a))
            if u is None: continue      # its long side lies on the line itself
            x = next(k for k in f[u].tolist() if k not in (a, b)); new = [a, x, m], [x, b, m]
            if not any((*s, m, x) in at or (*s, x, m) in at for s in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))) and min(map(height, new)) > min(h, height(f[u])): f[t], f[u] = new; break
        else: break
    return f, pr, len(low)


def lung_meshes(side, F, g, q, target):
    """Closed meshes of the lobes of one side that share the points of their fissures, then the thin gap between them."""
    names = list(LOBES[side]); lo = zero_points(CHEST, F, 5); fine = Grid(lo.min(0) - 6, lo.max(0) + 8, 1.0); Y = np.stack(np.meshgrid(*fine.axes(), indexing='ij'), -1).reshape(-1, 3)
    pre = {n: ndi.spline_filter(q[n], 3) for n in names}; cub = lambda n, p: ndi.map_coordinates(pre[n], ((p - g.org) / g.h).T, order=3, mode='nearest', prefilter=False)
    qf = np.stack([np.concatenate([cub(n, c) for c in np.array_split(Y, 40)]).reshape(fine.dim) for n in names]).astype(np.float32)
    for shift in (0, 0.35, 0.7, 1.0):      # now and then the relabelling in tidy() goes round in circles; on a grid moved a little it does not
        G = Grid(lo.min(0) - 6 + shift, lo.max(0) + 6, 1.3); X = np.stack(np.meshgrid(*G.axes(), indexing='ij'), -1).reshape(-1, 3)
        inside = CHEST.at(F, X).reshape(G.dim) > 0; l, n = ndi.label(inside); inside = ndi.binary_fill_holes(l == 1 + np.argmax(ndi.sum(inside, l, range(1, n + 1))))
        L = np.where(inside, 1 + np.argmin(np.stack([fine.at(a, X).reshape(G.dim) for a in qf]), 0), 0)
        for k in range(1, len(names) + 1):      # each lobe in one piece
            l, n = ndi.label(L == k); size = ndi.sum(L == k, l, range(1, n + 1))
            for j in np.argsort(size)[:-1]:
                m = l == j + 1; ring = ndi.binary_dilation(m) & ~m & (L > 0) & (L != k); L[m] = np.bincount(L[ring]).argmax() if ring.any() else 0
        L = single_corners(tidy(L))
        if (tidy(L, 1) == L).all(): break
    v, quads, pairs, corner = net(G, L); has = np.stack([(corner == k).any(1) for k in range(len(names) + 1)], 1)
    def settle(v, steps):
        """Move points onto the surfaces they belong to: the pleural surface, the fissures, or where these meet."""
        start = v.copy()
        for _ in range(steps):
            R = np.zeros((len(v), 3)); J = np.zeros((len(v), 3, 3)); R[:, 0] = np.where(has[:, 0], CHEST.at(F, v), 0); J[:, 0] = CHEST.grad(F, v) * has[:, [0]]
            val = np.stack([fine.at(a, v) for a in qf], 1); gr = np.stack([fine.grad(a, v) for a in qf], 1); hv = np.where(has[:, 1:], val, 1e9); order = np.argsort(np.where(has[:, 1:], np.arange(len(names)), 99), 1); r = np.arange(len(v)); cnt = has[:, 1:].sum(1)
            for j in (1, 2):
                if len(names) > j: on = cnt > j; o, m = order[:, 0], order[:, j]; R[:, j] = np.where(on, (val[r, m] - val[r, o]) / 2, 0); J[:, j] = np.where(on[:, None], (gr[r, m] - gr[r, o]) / 2, 0)
            JJ = J @ J.transpose(0, 2, 1) + np.eye(3) * 0.02; d = -np.einsum('nji,nj->ni', J, np.linalg.solve(JJ, R[..., None])[..., 0]); l = np.linalg.norm(d, axis=1, keepdims=True); v = v + d * np.minimum(1, 0.8 / np.maximum(l, 1e-9))
        d = v - start; l = np.linalg.norm(d, axis=1, keepdims=True); return start + d * np.minimum(1, 3.0 / np.maximum(l, 1e-9))
    v = settle(v, 6); f, pr = triangles(v, quads, pairs); e = np.unique(edges_of(f), axis=0); _, cnt = np.unique(edges_of(f), axis=0, return_counts=True); line = e[cnt != 2]
    kind = np.zeros(len(v), int); deg = np.bincount(line.ravel(), minlength=len(v)); kind[deg > 0] = 1; kind[(deg > 0) & (deg != 2)] = 2
    for _ in range(90):      # even out the points along the surfaces, then back onto them
        same = kind[e[:, 0]] == kind[e[:, 1]]; use = np.concatenate([e[same & (kind[e[:, 0]] == 0)], line[(kind[line] == 1).all(1)]]); near = e[(kind[e] == 0).sum(1) == 1]
        S_ = np.zeros_like(v); c = np.zeros(len(v))
        for a, b in ((0, 1), (1, 0)): np.add.at(S_, use[:, a], v[use[:, b]]); np.add.at(c, use[:, a], 1)
        for a, b in ((0, 1), (1, 0)): m = kind[near[:, a]] == 0; np.add.at(S_, near[m, a], v[near[m, b]]); np.add.at(c, near[m, a], 1)
        mv = (c > 1) & (kind < 2); v[mv] += 0.5 * (S_[mv] / c[mv, None] - v[mv]); v = settle(v, 2)
    f, pr = triangles(v, quads, pairs)      # cut the quads again, now that the points lie where they belong
    say(side, 'net', len(v), 'points', len(f), 'triangles', 'corners', int((kind == 2).sum()))
    v, f, live = simplify(v, f, kind, np.where((pr > 0).all(1), 2, 1), target); f, pr, n = no_slivers(v, f, pr[live]); say(side, n, 'slivers left'); return names, v, f, pr


def split_lobes(names, v, f, pr, gap=0.06, lip=0.9):
    """One closed mesh per lobe. The faces in the fissures step back by `gap`; where a fissure reaches the surface both lobes have their edge cut off
    over `lip` mm (less where the edge bends so sharply that this would fold it over), so that the fissure shows as a fine groove and shading stays clean on either side of it."""
    out = {}; unit = lambda a: a / np.maximum(np.linalg.norm(a, axis=1), 1e-9)[:, None]
    for k, name in enumerate(names, 1):
        t = np.concatenate([f[pr[:, 0] == k], f[pr[:, 1] == k][:, ::-1]]); fis = np.concatenate([(pr[pr[:, 0] == k] > 0).all(1), (pr[pr[:, 1] == k] > 0).all(1)])
        N = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]); nf, no = np.zeros_like(v), np.zeros_like(v)
        for j in range(3): np.add.at(nf, t[fis, j], N[fis]); np.add.at(no, t[~fis, j], N[~fis])
        nf, no = unit(nf), unit(no); e = np.concatenate([t[~fis][:, [j, (j + 1) % 3]] for j in range(3)]); back = {tuple(x) for x in np.concatenate([t[fis][:, [(j + 1) % 3, j]] for j in range(3)])}
        rim = np.array([x for x in e if tuple(x) in back])      # edges with the surface on one side and a fissure on the other
        on = np.zeros(len(v), bool); on[rim.ravel()] = True
        for _ in range(3):      # steady directions along the edge
            for d in (nf, no): m = d.copy(); np.add.at(m, rim[:, 0], d[rim[:, 1]]); np.add.at(m, rim[:, 1], d[rim[:, 0]]); d[on] = unit(m)[on]
        dot = (nf * no).sum(1, keepdims=True); t = np.where(fis[:, None], t + len(v), t); a, b = rim.T; t = np.concatenate([t, np.c_[b, a, a + len(v)], np.c_[b, a + len(v), b + len(v)]]); cut = np.where(on, lip, 0.0)[:, None]
        for _ in range(8):
            w = np.concatenate([v - cut * unit(nf - dot * no), v - gap * nf - cut * unit(no - dot * nf)]); bad = folds(w, t)
            if not len(bad): break
            cut[np.unique(t[bad.ravel()] % len(v))] *= 0.7
        u, i = np.unique(t, return_inverse=True); out[name] = (w[u], i.reshape(-1, 3))
    return out


def volume(v, f): a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]; return float(np.einsum('ij,ij->i', a, np.cross(b, c)).sum() / 6)


def folds(v, f):
    """Pairs of neighbouring triangles of a closed mesh that meet at more than 120 degrees."""
    N = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); N = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12); two = (np.lexsort(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1).T) % len(f)).reshape(-1, 2); return two[(N[two[:, 0]] * N[two[:, 1]]).sum(1) < -0.5]


def sound(v, f):
    """Checks that a mesh is closed, in one piece, faces outward, has no slivers of no area and is nowhere folded back on itself (two faces that meet at more than 120 degrees)."""
    e, c = np.unique(edges_of(f), axis=0, return_counts=True); d = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]); G = sparse.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (len(v), len(v)))
    A = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1) / 2
    return {'triangles': len(f), 'edges_not_shared_by_two': int((c != 2).sum()), 'edges_run_twice_one_way': int(len(d) - len(np.unique(d, axis=0))), 'pieces': int(csgraph.connected_components(G)[0]),
            'folded_edges': len(folds(v, f)) if (c == 2).all() else -1, 'smallest_triangle_mm2': round(float(A.min()), 5), 'volume_ml': round(volume(v, f) / 1000, 3)}


def save(stage, meshes): np.savez(f'{TMP}/{stage}.npz', **{f'{n}|v': v for n, (v, f) in meshes.items()}, **{f'{n}|f': f for n, (v, f) in meshes.items()})
def load(stage): z = np.load(f'{TMP}/{stage}.npz'); return {n[:-2]: (z[n], z[n[:-1] + 'f']) for n in z.files if n.endswith('|v')}


def stage_lungs():
    space = np.load(f'{TMP}/space.npz'); out = {}
    for side, target in (('left', 6500), ('right', 8000)):
        z = np.load(f'{TMP}/reg_{side}.npz'); g = Grid(z['org'], z['org'], float(z['h'])); g.dim = tuple(int(k) for k in z['dim'])
        q = settle_fissures(side, g, {n: z[n] for n in LOBES[side]}); np.savez(f'{TMP}/fis_{side}.npz', org=g.org, h=g.h, dim=g.dim, **q); say(side, 'fissures settled')
        m = split_lobes(*lung_meshes(side, space[side], g, q, target)); out.update(m)
        for n in m: say(n, sound(*m[n]))
    save('lungs', out)


# ---------------------------------------------------------------- glands
AXIS = -0.75      # the head and neck of this body mirror about x = -0.75 mm, not 0
MUSCLES, NERVES = (f'{ROOT}/models/body/{k}/{k}.glb' for k in ('muscles', 'nerves'))      # made for this body next door; used where they exist


def around(g, but='', extra=()):
    """Distance (mm) from every voxel of g to the nearest shape of the body, leaving out names that match `but`."""
    hi = g.org + g.h * np.array(g.dim); M = np.zeros(g.dim, bool)
    es = [e for e in bp3d.CATALOG if e['name'] != 'Skin' and not (but and re.search(but, e['name'], re.I)) and all(e['bounds'][1][k] > g.org[k] and e['bounds'][0][k] < hi[k] for k in range(3))]
    for v, f in extra: M |= solid(g, v, f)
    return dist(g, M | fill(g, es))


def closed_mesh(g, F, target, h=None, even=8):
    """The surface F = 0 (F above 0 inside) as one closed mesh of about `target` triangles."""
    h = h or g.h; G = Grid(g.org, g.org + g.h * (np.array(g.dim) - 1), h); X = np.stack(np.meshgrid(*G.axes(), indexing='ij'), -1).reshape(-1, 3); L = g.at(F, X).reshape(G.dim) > 0
    L[[0, -1]] = L[:, [0, -1]] = L[:, :, [0, -1]] = False; l, n = ndi.label(L); L = tidy((l == 1 + np.argmax(ndi.sum(L, l, range(1, n + 1)))).astype(int)); v, quads, pairs, _ = net(G, L)
    def settle(v, steps):
        for _ in range(steps): d = g.grad(F, v, g.h); v = v - np.clip(g.at(F, v) / np.maximum((d ** 2).sum(1), 0.05), -h / 2, h / 2)[:, None] * d
        return v
    v = settle(v, 5); f, pr = triangles(v, quads, pairs); f = np.where((pr[:, 0] == 0)[:, None], f[:, ::-1], f); e = np.unique(edges_of(f), axis=0); c = np.bincount(e.ravel(), minlength=len(v))[:, None]
    for _ in range(even): m = np.zeros_like(v); np.add.at(m, e[:, 0], v[e[:, 1]]); np.add.at(m, e[:, 1], v[e[:, 0]]); v = settle(v + 0.5 * (m / c - v), 1)
    v, f, _ = simplify(v, f, np.zeros(len(v), int), np.ones(len(f)), target); return v, f


def bumps(g, size, seed):
    """Smooth noise of about unit height with features of `size` mm: the faint lobules of a gland."""
    n = ndi.gaussian_filter(np.random.default_rng(seed).standard_normal(g.dim).astype(np.float32), size / 2.5 / g.h); return n / n.std()


def level(z, at, val): return Pchip(at, val)(np.clip(z, at[0], at[-1])).astype(np.float32)      # a value that changes smoothly with height, or along any other axis


# The lobes of the thyroid at each height: z, mm from the midline to the middle, y, half width, half depth, degrees by which the front is turned in. Apex at the junction of the middle and lower thirds of the
# thyroid cartilage, base at the 5th to 6th ring of the windpipe (Gray p. 1270). The ovals follow the back of the strap muscles, so that the front face stays round.
LOBE = np.array([(1357, 11.6, -101.6, 0.3, 0.4, 40), (1358.5, 12.0, -101.4, 1.9, 2.6, 40), (1361, 13.0, -100.8, 3.7, 5.4, 40), (1365, 14.7, -99.4, 5.6, 7.9, 40), (1370, 16.0, -97.9, 6.7, 9.2, 42), (1376, 16.5, -96.9, 7.0, 9.6, 42),
                 (1384, 16.5, -96.4, 6.3, 8.0, 42), (1391, 16.7, -96.9, 4.8, 5.6, 34), (1398, 17.3, -97.1, 3.7, 4.4, 24), (1404, 17.9, -97.3, 2.7, 3.2, 20), (1407.5, 18.3, -97.5, 1.5, 1.8, 20), (1409, 18.5, -97.5, 0.3, 0.4, 20)])


def thyroid():
    """Two lobes and the isthmus over rings 2 to 4 of the windpipe. Volume near the middle of the range for men measured by ultrasound (Lin 2023: median 9 ml, 3.9 to 19.1)."""
    g = Grid((-36, -124, 1348), (36, -72, 1418), 0.5); x, y, z = g.mesh(); mid = np.abs(x - AXIS); wind = dist(g, fill(g, S('^(trachea|cricoid cartilage)$'))); nerve = solid(g, *part(NERVES, 'vagus')); lobes = []
    front = around(g, 'thyroid (artery|vein)|platysma|^trachea$|cricoid|cricothyroid|esophagus|constrictor|crico-aryt|^thyroid cartilage'); trunk = dist(g, nerve | solid(g, *part(NERVES, 'sympathetic')))
    free = np.minimum(around(g, 'thyroid (artery|vein)|platysma') - 0.45, trunk - 1.0); outer = ndi.gaussian_filter(np.minimum(front - 0.55, trunk - 1.05), 1.0)      # the muscles, vessels and nerve trunks in front and at the sides
    for s in (-1, 1):
        cx, cy, a, b, q = (level(z, LOBE[:, 0], LOBE[:, k]) for k in range(1, 6)); q = np.radians(q); X, Y = (x - AXIS) * s, y - cy; u, v = ((X - cx) * np.cos(q) - Y * np.sin(q)) / a, ((X - cx) * np.sin(q) + Y * np.cos(q)) / b
        F = np.where((z > 1357) & (z < 1409), (1 - np.sqrt(u * u + v * v + 1e-6)) * a, -5)
        # the recurrent nerve climbs in the groove beside windpipe and gullet, so the inner back border of the lobe is hollowed out round it up to where the nerve enters the larynx
        M = nerve & (X > 0) & (X < 17.5) & (y > -98.5) & (z < 1393); k = np.where(M.any((0, 1)))[0]; top = z.ravel()[k[-1]]; nx, ny = (ndi.gaussian_filter1d(np.interp(z.ravel(), z.ravel()[k], q), 4)[None, None] for q in
                                                                       (np.where(M, X, 0).max((0, 1))[k], np.where(M, y, 0).min((0, 1))[k]))
        F = both(F, np.maximum(X - nx - 1.2, ny - 1.2 - y + 1.2 * np.maximum(z - top, 0)), 2.5).astype(np.float32); lobes.append(both(F, outer + 0.2, 3.5))
    bridge = both(1.6 - np.abs(wind - 2.1), both(5.6 + 0.012 * mid ** 2 - np.abs(z - 1374.5 - 0.008 * mid ** 2), both(21 - mid, -96 - y, 4), 4), 2.5)      # 3 mm thick across the front of the windpipe
    F = -both(both(-lobes[0], -lobes[1], 1), -bridge, 6)      # joined softly
    F = both(both(F + 0.2 * bumps(g, 6, 1), outer + 0.5, 2.5), free, 1.2); F = np.minimum(ndi.gaussian_filter(F, 1.4), free + 0.05); return closed_mesh(g, ndi.gaussian_filter(F, 0.7), 1900, 0.7)


def outline(g, edge):
    """Distance inside a smooth closed line through points (y, z), as seen from the side."""
    t = np.linspace(0, 1, 241)[:-1]; a = np.stack([ndi.map_coordinates(np.array(edge, float)[:, c], [t * len(edge)], order=3, mode='grid-wrap') for c in (0, 1)], 1); b = np.roll(a, -1, 0); q = np.stack(np.meshgrid(g.axes()[1], g.axes()[2], indexing='ij'), -1).reshape(-1, 2)
    d, _ = cKDTree(a).query(q); cross = ((a[:, 1] <= q[:, None, 1]) != (b[:, 1] <= q[:, None, 1])) & (q[:, None, 0] < (b[:, 0] - a[:, 0]) * (q[:, None, 1] - a[:, 1]) / np.where(b[:, 1] == a[:, 1], 1e-9, b[:, 1] - a[:, 1]) + a[:, 0])
    return np.broadcast_to(np.where(cross.sum(1) % 2, d, -d).reshape(1, *g.dim[1:]).astype(np.float32), g.dim)


# The parotid from the side, as points (y, z): the body in the hollow behind the jaw, and the lip over the rear of the chewing muscle. Broad above, close under the cheek arch (z 1497 here), tapering to the line
# from the mastoid tip to the angle of the jaw (Gray p. 1132). Its duct (x, y, z) leaves the front border 2 to 2.5 cm below the arch (Erbil 2007: 14 to 28 mm), crosses the muscle, turns in round its front edge,
# pierces the cheek muscle and opens opposite the second upper molar (Gray p. 1134).
BODY = [(-112, 1483), (-103, 1488), (-95, 1494), (-86, 1494), (-78, 1489), (-74, 1479), (-76, 1467), (-81.5, 1455), (-90, 1447), (-99, 1445), (-107, 1450), (-113, 1461), (-116, 1473)]
LIP = [(-119, 1489), (-114, 1494.5), (-107, 1494.5), (-102, 1489), (-98, 1478), (-96, 1465), (-99, 1455), (-105, 1452), (-111, 1461), (-117, 1475)]
DUCT = [(54.5, -102, 1476), (58.5, -110, 1474.3), (59.9, -118, 1472.6), (59.6, -127, 1471.4), (57.8, -135, 1470.9), (54.3, -142.5, 1470.4), (47.5, -146.8, 1469.6), (40.5, -146, 1468.4), (35, -142.5, 1467.2), (31.6, -140, 1466.4)]


def parotid(side):
    """Fills the hollow between the jaw, the ear canal and the neck muscle, laps over the rear of the chewing muscle, and sends its duct forward to the mouth."""
    s = 1 if side == 'left' else -1; lo, hi = (26, -152, 1424), (74, -58, 1512); g = Grid(lo, hi, 0.6) if s > 0 else Grid((-hi[0], lo[1], lo[2]), (-lo[0], hi[1], hi[2]), 0.6); x, y, z = g.mesh(); X = (x - AXIS) * s
    skin = fill(g, S('^skin$')); within = (np.cumsum(skin[::-1], 0)[::-1] if s > 0 else np.cumsum(skin, 0)) > 0; skin = ndi.gaussian_filter(np.where(within, dist(g, skin), sdf(g, within)).astype(np.float32), 1.2)      # depth below the skin
    chew = -sdf(g, solid(g, *part(MUSCLES, f'{side}-masseter'))); near = [part(MUSCLES, f'{side}-(medial-pterygoid|temporalis|buccinator|zygomaticus)')]
    room = least(around(g, 'external ear|platysma', near) - 0.3, dist(g, fill(g, S('external ear'))) - 2.0, dist(g, solid(g, *part(NERVES, f'{side}-accessory'))) - 2.0)
    # inwards it reaches behind the jaw towards the styloid process, but not in under the neck muscle; clefts narrower than 4.4 mm stay empty
    at = [1424, 1452, 1470, 1486, 1512]; under = 0.577 * (X - level(z, at, [50, 46, 39, 41, 47])) - 0.817 * (y - level(z, at, [-93, -92, -90, -88, -88])) + 2; deep = X - level(z, [1424, 1446, 1462, 1478, 1487, 1495, 1512], [49, 46, 40, 38, 42, 46, 51])
    F = opened(g, both(both(both(least(room, skin - 0.6, chew - 0.3), outline(g, BODY), 4), under, 4), deep, 4), 2.2); l, n = ndi.label(F > 0); F = np.where((l == 1 + np.argmax(ndi.sum(F > 0, l, range(1, n + 1)))) | (F <= 0), F, -0.5)
    lip = both(least(1.0 - np.abs(skin - 1.35), room), 0.45 * outline(g, LIP), 1.0)      # over the chewing muscle there are only 1 to 3 mm below the skin: a lip 2 mm thick, sunk a little into the muscle
    F = least(ndi.gaussian_filter(-both(-F, -lip, 2.5) + 0.12 * bumps(g, 7, 2), 0.9), room + 0.3, skin - 0.7)
    t = np.linspace(0, 1, 400); p = Pchip(np.linspace(0, 1, len(DUCT)), DUCT)(t) * [s, 1, 1] + [0 if s > 0 else 2 * AXIS, 0, 0]; r = np.interp(t, [0, 0.93, 1], [1.25, 1.1, 0.5])
    for _ in range(3): p = p + g.grad(skin, p) * np.maximum(r + 0.7 - g.at(skin, p), 0)[:, None]      # clear of the skin
    p = ndi.gaussian_filter1d(p, 12, axis=0, mode='nearest'); d, i = cKDTree(p).query(np.stack(np.meshgrid(*g.axes(), indexing='ij'), -1).reshape(-1, 3), workers=-1)
    v, f = closed_mesh(g, -both(-F, -(r[i] - d).reshape(g.dim).astype(np.float32), 2.0), 1400, 0.6)
    # in places the chewing muscle comes within half a millimetre of the skin: there the outer face of the gland is set by exact distances, midway between the two, so that neither shows through
    t = (lambda a, b: a[b])(*part(MUSCLES, f'{side}-masseter')); chewing = t, unit(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])), cKDTree(t.mean(1))
    for _ in range(3):
        n = np.zeros_like(v); t = v[f]; np.add.at(n, f.ravel(), np.repeat(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), 3, 0)); way = -unit(g.grad(skin, v)); d = to_skin(v); gap = d + to_skin(v, to=chewing)
        v = v + way * np.where(((unit(n) * way).sum(1) > 0.3) & (d < 2) & (gap > 0.2) & (gap < 1.4), d - np.clip(gap / 2, 0.2, 0.7), 0)[:, None]
    return v, f


def tonsil(side):
    """A disk 12 mm thick against the inner face of the upper throat muscle, between the folds of the palate, at the level of the angle of the jaw; 3.0 +- 1.7 ml (Mao 2025), about 20 mm at its longest (Fenech 2026)."""
    s = 1 if side == 'left' else -1; g = Grid((min(s * 2, s * 34), -130, 1436), (max(s * 2, s * 34), -92, 1488), 0.4); x, y, z = g.mesh(); X = (x - AXIS) * s; D = around(g)
    a = np.radians(40); u, v, w = -(X - 14.6) * np.cos(a) - (y + 112.3) * np.sin(a), (X - 14.6) * np.sin(a) - (y + 112.3) * np.cos(a), z - 1461; size = (6.3, 10.4, 10.6)      # u: inwards from the muscle, v: forwards along it
    q = np.sqrt((u / size[0]) ** 2 + (v / size[1]) ** 2 + (w / size[2]) ** 2 + 1e-6); F = (1 - q) * size[0]
    rng = np.random.default_rng(5)      # the crypts: shallow pits on the free, inner face
    for _ in range(9):
        a, b = 0.65 * rng.uniform(-1, 1, 2); c = np.array([np.sqrt(1 - a * a - b * b), a, b]) * size; F = F - 1.3 * np.exp(-((u - c[0]) ** 2 + (v - c[1]) ** 2 + (w - c[2]) ** 2) / (2 * 1.3 ** 2))
    F = both(F + 0.12 * bumps(g, 4, 3), D - 0.45, 1.5); return closed_mesh(g, ndi.gaussian_filter(F, 0.9), 600, 0.6)


def stage_glands():
    out = {'thyroid-gland': thyroid()}; say('thyroid', sound(*out['thyroid-gland']))
    for side in ('left', 'right'):
        for n, make in (('parotid-gland', parotid), ('palatine-tonsil', tonsil)): out[f'{side}-{n}'] = make(side); say(side, n, sound(*out[f'{side}-{n}']), 'size', np.ptp(out[f'{side}-{n}'][0], 0).round(1))
    save('glands', out)


# ---------------------------------------------------------------- the lymph system: how vessels and nodes are laid into the room between the body's shapes
def centreline(shapes, a, b, step=4.0, join=6.0):
    """Middle line of a vessel from near a to near b: the rings of its mesh at equal walking distance from a, joined into the shortest chain."""
    v, f = body(shapes); v, i = np.unique(np.round(v, 2), axis=0, return_inverse=True); e = np.unique(edges_of(i.ravel()[f]), axis=0); e = e[e[:, 0] != e[:, 1]]; n = len(v); t = cKDTree(v)
    graph = lambda w, e, n: sparse.coo_matrix((w, (e[:, 0], e[:, 1])), shape=(n, n)).tocsr(); long = lambda e: np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1) + 1e-6
    k, l = csgraph.connected_components(graph(long(e), e, n), directed=False)
    if k > 1: p = t.query_pairs(join, output_type='ndarray'); e = np.concatenate([e, p[l[p[:, 0]] != l[p[:, 1]]]])
    s = t.query(a)[1]; d = csgraph.dijkstra(graph(long(e), e, n), directed=False, indices=s); q = (np.where(np.isfinite(d), d, -step) // step).astype(int); same = q[e[:, 0]] == q[e[:, 1]]
    m, c = csgraph.connected_components(graph(np.ones(same.sum()), e[same], n), directed=False); C = np.stack([np.bincount(c, v[:, k], minlength=m) for k in range(3)], 1) / np.bincount(c, minlength=m)[:, None]
    x = np.unique(np.sort(c[e[~same]], 1), axis=0); _, back = csgraph.dijkstra(graph(np.linalg.norm(C[x[:, 0]] - C[x[:, 1]], axis=1) + 1e-6, x, m), directed=False, indices=c[s], return_predecessors=True)
    out = [c[t.query(b)[1]]]
    while out[-1] != c[s] and back[out[-1]] >= 0: out.append(back[out[-1]])
    return C[out[::-1]]


def arc(p): return np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
def along(p, s): t = arc(p); return np.stack([np.interp(s, t, p[:, k]) for k in range(3)], 1)
def unit(v): return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def under_skin():
    """The whole body on a coarse grid: distance (mm) inwards from the inner side of the skin, below 0 in the skin and outside. Then the same for the parts that are mirrored: the lesser of the two sides."""
    v = body(S('^skin$'))[0]; g = Grid(v.min(0) - 4, v.max(0) + 4, 2.0); shell = fill(g, S('^skin$')); M = np.stack([ndi.binary_fill_holes(shell[:, :, k]) for k in range(g.dim[2])], 2) & ~shell
    D = (2 * (ndi.distance_transform_edt(M) - np.maximum(ndi.distance_transform_edt(~M) - 1, 0))).astype(np.float32); return (g, D), (g, np.minimum(D, ndi.affine_transform(D, [-1, 1, 1], [-2 * g.org[0] / g.h, 0, 0], order=1, mode='nearest')))


@functools.lru_cache(None)
def skin_lining():
    """The triangles of the inner face of the skin, the way each one faces (inwards) and a search tree of their middles."""
    v, f = body(S('^skin$')); t = v[f]; n = unit(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])); c = t.mean(1); g, D = under_skin()[0]; k = g.at(D, c + 2.5 * n) > g.at(D, c - 2.5 * n); return t[k], n[k], cKDTree(c[k])


def to_skin(p, tries=12, to=None):
    """Exact distance (mm) from points to the inner face of the skin (below 0 for a point that has gone into the skin), or to another surface given in the same way (below 0 inside it)."""
    lining, face, middles = to or skin_lining(); i = middles.query(p, k=tries)[1]; best = np.full(len(p), np.inf); sign = np.ones(len(p)); dot = lambda x, y: (x * y).sum(1)
    for j in range(tries):
        a, b, c = lining[i[:, j]].transpose(1, 0, 2); n = face[i[:, j]]; flat = p - n * dot(p - a, n)[:, None]; within = np.all([dot(np.cross(y - x, flat - x), n) >= 0 for x, y in ((a, b), (b, c), (c, a))], 0)
        edge = np.min([np.linalg.norm(p - x - (y - x) * np.clip(dot(p - x, y - x) / np.maximum(dot(y - x, y - x), 1e-12), 0, 1)[:, None], axis=1) for x, y in ((a, b), (b, c), (c, a))], 0); d = np.where(within, np.abs(dot(p - a, n)), edge)
        closer = d < best - 1e-9; best[closer] = d[closer]; sign[closer] = np.sign(dot(p - a, n))[closer]
    return best * sign


class Room:
    """The gaps of a region: at(p) is the distance (mm) from p to the nearest shape of the body or to the skin, below 0 inside a shape."""
    def __init__(s, skin, lo, hi, h=1.0, but='', extra=()):
        s.g = g = Grid(lo, hi, h); top = g.org + g.h * np.array(g.dim); M = np.zeros(g.dim, bool); sg, D = skin
        for v, f in [*extra, *(glb_meshes(p, lambda js: range(len(js['meshes']))) for p in (MUSCLES, NERVES) if os.path.exists(p))]: M |= solid(g, v, f)
        M |= fill(g, [e for e in bp3d.CATALOG if e['name'] != 'Skin' and not (but and re.search(but, e['name'], re.I)) and all(e['bounds'][1][k] > g.org[k] and e['bounds'][0][k] < top[k] for k in range(3))], plug='vein|artery|aorta|vena cava|trunk')
        s.skin = ndi.affine_transform(D, np.full(3, h / sg.h), (g.org - sg.org) / sg.h, output_shape=g.dim, order=1); s.F = np.minimum(-sdf(g, M), np.where(s.skin < 0, 3 * s.skin, s.skin))      # outside the skin is worse than inside a muscle
    def at(s, p): return s.g.at(s.F, p)
    def grad(s, p): return unit(s.g.grad(s.F, p, s.g.h))
    def near(s, lo, hi): i, j = (np.clip(np.round((np.asarray(q) - s.g.org) / s.g.h).astype(int), 0, s.g.dim) for q in (lo, hi)); return i, tuple(slice(a, max(a, b)) for a, b in zip(i, j))
    def block(s, p, r):
        """Fills the room round a new vessel: a path and its radius."""
        i, box = s.near(p.min(0) - r - 6, p.max(0) + r + 6); M = np.zeros(s.F[box].shape, bool); k = np.round((along(p, np.arange(0, arc(p)[-1], 0.5)) - s.g.org) / s.g.h).astype(int) - i; M[tuple(k[np.all((k >= 0) & (k < M.shape), 1)].T)] = True; s.F[box] = np.minimum(s.F[box], dist(s.g, M) - r)
    def out(s, p): return -unit(s.g.grad(s.skin, p, 3.0))      # towards the skin
    def wall(s, nodes, gap):
        """Fills the room where nodes lie, `gap` mm wider than they are. Returns what is needed to take that back."""
        old = []
        for n in nodes:
            m = n['size'][0] / 2 + gap + 4; i, box = s.near(n['c'] - m, n['c'] + m); F = s.F[box]; old.append((box, F.copy())); p = s.g.org + s.g.h * (np.indices(F.shape).reshape(3, -1).T + i); s.F[box] = np.minimum(F, ((1 - 1 / np.maximum(inside(n, p), 0.05)) * np.linalg.norm(p - n['c'], axis=1) - gap).reshape(F.shape))
        return old[::-1]


@njit
def _walk(W, start, goal):
    """Cheapest way through voxels from start to goal (Dijkstra, 26 neighbours); W is the price of a millimetre in each voxel, infinite where it may not go."""
    nx, ny, nz = W.shape; best = np.full(W.size, np.inf); back = np.full(W.size, -1); s = (start[0] * ny + start[1]) * nz + start[2]; t = (goal[0] * ny + goal[1]) * nz + goal[2]; best[s] = 0.0; heap = [(0.0, s)]
    while heap:
        c, k = heapq.heappop(heap)
        if k == t: break
        if c > best[k]: continue
        x, y, z = k // (ny * nz), (k // nz) % ny, k % nz
        for i in range(-1, 2):
            for j in range(-1, 2):
                for l in range(-1, 2):
                    a, b, d = x + i, y + j, z + l
                    if 0 <= a < nx and 0 <= b < ny and 0 <= d < nz:
                        e = c + np.sqrt(float(i * i + j * j + l * l)) * (W[a, b, d] + W[x, y, z]) / 2; q = (a * ny + b) * nz + d
                        if e < best[q]: best[q] = e; back[q] = k; heapq.heappush(heap, (e, q))
    out = [t]
    while out[-1] != s and back[out[-1]] >= 0: out.append(back[out[-1]])
    return np.array(out[::-1])


def route(guide, room, clear, deep, wide):
    """The way from the first to the last point of a guide line that stays within `wide` mm of it and in the gaps between the body's shapes, crossing a shape only where there is no gap, and then where it is thin.
    `deep` (optional) is how far under the skin it should stay at most."""
    g = room.g; i = (guide - g.org) / g.h; lo = np.maximum(np.floor(i.min(0) - wide / g.h).astype(int), 0); hi = np.minimum(np.ceil(i.max(0) + wide / g.h).astype(int) + 1, g.dim); box = tuple(slice(a, b) for a, b in zip(lo, hi)); F = room.F[box]
    M = np.zeros(F.shape, bool); d = along(guide, np.arange(0, arc(guide)[-1], g.h / 2)); k = np.clip(np.round((d - g.org) / g.h).astype(int) - lo, 0, np.array(F.shape) - 1); M[tuple(k.T)] = True; far = dist(g, M)
    W = np.where(F >= clear, 1.0, np.where(F > 0, 1 + 6 * (1 - F / clear), 14 - 4 * F)) * (1 + 1.5 * (far / wide) ** 2); W = W * (1 + 3 * np.maximum(room.skin[box] - (deep or 1e3), 0)); W[far > wide] = np.inf; ends = [np.clip(np.round((q - g.org) / g.h).astype(int) - lo, 0, np.array(F.shape) - 1) for q in (guide[0], guide[-1])]
    k = _walk(W.astype(np.float64), *ends); assert k[0] == np.ravel_multi_index(ends[0], F.shape), 'no way found'; p = g.org + g.h * (np.stack([k // (F.shape[1] * F.shape[2]), (k // F.shape[2]) % F.shape[1], k % F.shape[2]], 1) + lo); return np.concatenate([guide[:1], p[1:-1], guide[-1:]])


def thread(points, room, clear=1.0, fixed=(), step=3.0, rounds=250, pull=0.02, calm=6, deep=None, wide=14.0):
    """A smooth path near the given points that keeps `clear` mm away from the body's shapes where there is room; its two ends and the `fixed` points stay where they are."""
    q = np.asarray(points, float); t = arc(q); keep = sorted({0, len(q) - 1, *[i % len(q) for i in fixed]}); c = [Pchip(t, q[:, k]) for k in range(3)] if len(q) > 2 else [lambda x, k=k: np.interp(x, t, q[:, k]) for k in range(3)]; p, stay = [q[:1]], [0]
    for a, b in zip(keep[:-1], keep[1:]):
        w = route(np.stack([f(np.linspace(t[a], t[b], max(2, int((t[b] - t[a]) / 2)))) for f in c], 1), room, clear, deep, wide); w = along(w, np.linspace(0, arc(w)[-1], max(2, int(np.ceil(arc(w)[-1] / step)) + 1))); p.append(w[1:]); stay.append(stay[-1] + len(w) - 1)
    return ease(np.concatenate(p), room, clear, stay, rounds, pull, calm)


def ease(p, room, clear, stay, rounds, pull, calm):
    """Smooths a path and moves it off the body's shapes; the points numbered in `stay` do not move."""
    free = np.ones(len(p), bool); free[stay] = False; near = np.abs(arc(p)[:, None] - arc(p)[stay][None]).min(1); ramp = np.minimum(near / (2 * clear + 2), 1) * clear
    for i in range(rounds + calm):      # first settle the staircase of the voxels, then hold to that line; the last rounds only smooth
        if i <= 8: q0 = p
        m = np.zeros_like(p); m[1:-1] = (p[:-2] + p[2:]) / 2 - p[1:-1]; p = p + free[:, None] * (0.45 * m + (8 < i < rounds) * (pull * (q0 - p) + 0.7 * np.clip(ramp - room.at(p), 0, 1)[:, None] * room.grad(p)))
    return p


def beads(p, narrow, wide, longest=12, shortest=7, sag=0.17, seed=0, through=(), full=False):
    """Where the rings of a lymph vessel go and how wide they are: narrow at each valve, wide beyond it (with full=True a third ring keeps the bead wide for most of its length); closer together where the path bends
    (at most about `sag` mm off it). `through`: the places along the path of the nodes it runs through; each hides one valve."""
    t = arc(p); T = t[-1]; rng = np.random.default_rng(seed); d = unit(np.gradient(p, t, axis=0)); k = 2 + full; c = ndi.gaussian_filter1d(np.linalg.norm(np.gradient(d, t, axis=0), axis=1), 2); c = np.clip(np.sqrt(c / (8 * sag)) / k, 1 / longest, 1 / shortest)
    q = np.r_[0, np.cumsum((c[1:] + c[:-1]) / 2 * np.diff(t))]; stops = [0, *(u for u in through if 2 < u < T - 2), T]; s, r = [], []
    for a, b in zip(stops[:-1], stops[1:]):
        u, w = np.interp([a, b], t, q); n = max(1, int(round(w - u))); v = np.interp(np.linspace(u, w, n + 1), q, t)
        for i in range(n):
            if v[i]: s.append(v[i]); r.append(narrow)
            for at, size in ((0.24, 1), (0.68, 0.94)) if full else ((0.42, 1),): s.append(v[i] + at * (v[i + 1] - v[i])); r.append(size * wide * (1 + 0.1 * rng.uniform(-1, 1)))
    e = min(1.8, 0.3 * s[0], 0.3 * (T - s[-1])); return np.array([0, e, *s, T - e, T]), np.array([0, 0.75 * narrow, *r, 0.75 * narrow, 0])


def tube(p, s, r, sides):
    """A closed tube along a dense path with rings at the lengths s, r wide, and pointed ends."""
    c = along(p, s); t = unit(np.gradient(c, axis=0)); u = np.zeros_like(c); u[0] = unit(np.cross(t[0], np.eye(3)[np.argmin(np.abs(t[0]))]))
    for i in range(1, len(c)): u[i] = unit(u[i - 1] - t[i] * (u[i - 1] @ t[i]))
    a = np.arange(sides) * 2 * np.pi / sides; w = np.cross(t, u); m = len(c) - 2
    rings = c[1:-1, None] + r[1:-1, None, None] * (np.cos(a)[None, :, None] * u[1:-1, None] + np.sin(a)[None, :, None] * w[1:-1, None]); v = np.concatenate([rings.reshape(-1, 3), c[:1], c[-1:]])
    i, j = np.meshgrid(np.arange(m - 1), np.arange(sides), indexing='ij'); A, B = i * sides + j, i * sides + (j + 1) % sides; C, D = A + sides, B + sides; j = np.arange(sides); q = (j + 1) % sides
    return v, np.concatenate([np.stack([A, B, D], -1).reshape(-1, 3), np.stack([A, D, C], -1).reshape(-1, 3), np.stack([np.full(sides, m * sides), q, j], 1), np.stack([np.full(sides, m * sides + 1), (m - 1) * sides + j, (m - 1) * sides + q], 1)])


def bean(rings, sides):
    """A bean of unit half-length: rings round its long axis x and a point at either end, bent, with a dent (the hilum) in the middle of its +y side."""
    th = np.pi * np.arange(1, rings + 1) / (rings + 1); ph = 2 * np.pi * np.arange(sides) / sides; x = np.repeat(np.cos(th), sides); r = np.repeat(np.sin(th) ** 0.85, sides); y, z = r * np.tile(np.cos(ph), rings), r * np.tile(np.sin(ph), rings)
    x, y, z = np.r_[x, 1, -1], np.r_[y, 0, 0], np.r_[z, 0, 0]; v = np.stack([x, y - 0.6 * np.exp(-(x / 0.5) ** 2 - (z / 0.6) ** 2) * (y > 0) + 0.24 * (x ** 2 - 0.33), z], 1)
    i, j = np.meshgrid(np.arange(rings - 1), np.arange(sides), indexing='ij'); A, B = i * sides + j, i * sides + (j + 1) % sides; C, D = A + sides, B + sides; j = np.arange(sides); q = (j + 1) % sides; n = rings * sides
    f = np.concatenate([np.stack([A, D, B], -1).reshape(-1, 3), np.stack([A, C, D], -1).reshape(-1, 3), np.stack([np.full(sides, n), j, q], 1), np.stack([np.full(sides, n + 1), n - sides + q, n - sides + j], 1)]); return v, f if volume(v, f) > 0 else f[:, ::-1]


BALL = None
def seat(room, target, size, way, placed, reach=11.0, seed=0):
    """Where a node of this size (length, width, thickness in mm) fits nearest to a target point, lying along `way` where it can: its centre and its three axes."""
    global BALL
    if BALL is None: i = np.arange(26) + 0.5; z = 1 - 2 * i / 26; a = np.pi * (1 + 5 ** 0.5) * i; BALL = np.stack([np.sqrt(1 - z ** 2) * np.cos(a), np.sqrt(1 - z ** 2) * np.sin(a), z], 1)
    rng = np.random.default_rng(seed); half = np.array(size) / 2; target = np.asarray(target, float); way = unit(np.asarray(way, float)); near = [q for q in placed if np.linalg.norm(q['c'] - target) < reach + 22]
    def cost(c, R):      # R: (m, 3, 3), its rows the long, the middle and the thin axis
        p = c[:, None] + np.einsum('kj,mji->mki', BALL * half, R); out = (np.clip(0.35 - room.at(p.reshape(-1, 3)), 0, None) ** 2).reshape(len(c), -1).sum(1)
        for q in near: out += (np.clip(1.12 - np.linalg.norm(((p - q['c']) @ q['R'].T) / (np.array(q['size']) / 2), axis=2), 0, None) ** 2).sum(1) * q['size'][1] ** 2 / 4
        return 3 * out + 1.2 * (np.linalg.norm(c - target, axis=1) / reach) ** 2 + 0.5 * (1 - np.abs(R[:, 0] @ way))
    def frames(u, w): u = unit(u); w = unit(w - u * (u * w).sum(1, keepdims=True)); return np.stack([u, w, np.cross(u, w)], 1)
    x = np.arange(-reach, reach + 0.1, 1.4); c = np.stack(np.meshgrid(x, x, x, indexing='ij'), -1).reshape(-1, 3); c = target + c[np.linalg.norm(c, axis=1) <= reach]
    k = np.argsort(1.2 * (np.linalg.norm(c - target, axis=1) / reach) ** 2 + 2.0 * np.clip(half[2] + 0.35 - room.at(c), 0, None) ** 2, kind='stable')[:90]; c = np.repeat(c[k], 14, 0); R = frames(way + rng.normal(0, 0.55, (len(c), 3)), rng.normal(size=(len(c), 3))); e = cost(c, R); k = np.argsort(e, kind='stable')[:12]; c, R, e = c[k], R[k], e[k]
    for t in range(14):      # small shifts and turns, kept when they help
        w = 1.2 * 0.8 ** t; cc = np.repeat(c, 10, 0) + rng.normal(0, w, (10 * len(c), 3)); RR = frames(np.repeat(R[:, 0], 10, 0) + rng.normal(0, 0.3 * w, (10 * len(c), 3)), np.repeat(R[:, 1], 10, 0) + rng.normal(0, 0.3 * w, (10 * len(c), 3)))
        cc, RR, ee = np.concatenate([c, cc]), np.concatenate([R, RR]), np.concatenate([e, cost(cc, RR)]); k = np.argsort(ee, kind='stable')[:12]; c, R, e = cc[k], RR[k], ee[k]
    return dict(c=c[0], R=R[0], size=tuple(size), cost=float(e[0]), target=target)


class Part:
    """One part of the lymph system: its nodes, its vessels and the numbers behind them."""
    def __init__(s): s.nodes, s.lines, s.mesh = [], [], []
    def node(s, room, target, size, way, placed, seed): q = seat(room, target, size, way, placed, seed=seed); placed.append(q); s.nodes.append(q); return q
    def line(s, p, sides=5, profile=None, **look):
        """A vessel along p; `look` goes to beads(), profile (optional) scales its width along its length (0 to 1)."""
        q, r = beads(p, seed=len(s.lines), **{**dict(narrow=0.42, wide=0.74), **look}); s.lines.append(dict(p=p, s=q, r=r * (profile(q / q[-1]) if profile else 1), sides=sides)); return p
    def slimmed(s):
        """Vessels close under the skin, of either side of the body, are made as thin as it takes to stay 0.4 mm clear of it."""
        for l in s.lines: p = along(l['p'], l['s']); l['r'] = np.minimum(l['r'], np.maximum(np.minimum(to_skin(p), to_skin(p * [-1, 1, 1])) - 0.5, 0.42))
        return s
    def mirrored(s):
        o = Part(); m = np.array([-1, 1, 1]); o.nodes = [dict(q, c=q['c'] * m, R=q['R'] * m) for q in s.nodes]; o.lines = [dict(l, p=l['p'] * m) for l in s.lines]; o.mesh = [(v * m, f[:, ::-1]) for v, f in s.build().mesh]; return o
    def build(s):
        if s.mesh: return s
        for i, q in enumerate(s.nodes):
            rng = np.random.default_rng(i + 7); L = q['size'][0]; v, f = bean(*((7, 10) if L >= 13 else (6, 9)))
            s.mesh.append((q['c'] + (v * [1, 1 + 0.12 * rng.uniform(-1, 1), 1] * (1 + 0.1 * v[:, :1] * rng.uniform(-1, 1)) * np.array(q['size']) / 2) @ q['R'], f))
        s.mesh += [tube(l['p'], l['s'], l['r'], l['sides']) for l in s.lines]; return s
    def joined(s):
        s.build(); vs, fs, n = [], [], 0
        for v, f in s.mesh: vs.append(v); fs.append(f + n); n += len(v)
        return np.concatenate(vs), np.concatenate(fs)


inside = lambda n, p: np.linalg.norm(((p - n['c']) @ n['R'].T) / (np.array(n['size']) / 2), axis=1)      # below 1 inside the ellipsoid round a node


def calmed(p, room, clear, nodes):
    """A path drawn as a smooth sweep: smoothed as much as it can be while it still runs through its nodes and comes no closer to the body's shapes."""
    p = along(p, np.linspace(0, arc(p)[-1], max(5, int(arc(p)[-1]) + 1))); n = len(p); had = ndi.minimum_filter1d(np.minimum(room.at(p), clear), 9) - 0.15; long = np.concatenate([2 * p[0] - p[:0:-1], p, 2 * p[-1] - p[-2::-1]])      # carried on beyond both ends, which so stay where they are
    for w in (12, 9, 7, 5.5, 4, 3, 2):
        q = ndi.gaussian_filter1d(long, w, axis=0, mode='nearest')[n - 1:2 * n - 1]
        if (room.at(q) >= had)[2:-2].all() and all(inside(k, q).min() < 0.5 for k in nodes): return q
    return p


def chain(part, room, placed, targets, seed, start=None, end=None, clear=0.9, wide=14.0, **look):
    """Nodes seated near the targets (x, y, z, length, width, thickness) along one vessel; start and end are points on the vessels or nodes it comes from and goes to. The vessel runs through some of the nodes; those where it
    would have to turn, and every third of the others, lie beside it if they are near enough: a short branch brings lymph to them and another takes it back from the hilum."""
    c = np.array([t[:3] for t in targets], float); q = np.concatenate([c[:0] if start is None else [start], c, c[:0] if end is None else [end]]); k0 = int(start is not None); n = len(q); is_node = lambda i: k0 <= i < k0 + len(targets)
    way = np.gradient(q, axis=0) if n > 1 else np.array([[0, 0, 1.0]]); out = [part.node(room, t[:3], t[3:], way[i + k0], placed, seed + i) for i, t in enumerate(targets)]; pts = [out[i - k0]['c'] if is_node(i) else q[i] for i in range(n)]
    if n < 2: return out
    on = list(range(n)); rng = np.random.default_rng(seed + 77)
    def at(k):      # how much the vessel would turn at a node, how far beside a straight one the node would lie, and the least room between the two
        a, b, d = (pts[on[on.index(k) + e]] for e in (-1, 0, 1)); s = d - a; o = a + s * np.clip((b - a) @ s / (s @ s), 0, 1) - b; return np.degrees(np.arccos(np.clip(unit(b - a) @ unit(d - b), -1, 1))), np.linalg.norm(o), room.at(b + o * np.linspace(0, 1, 15)[:, None]).min()
    inner = lambda turn: [k for k in on[1:-1] if is_node(k) and at(k)[0] >= turn and at(k)[1] < 9 and at(k)[2] > 0]
    while k := inner(32): on.remove(max(k, key=lambda k: at(k)[0]))
    for k in inner(0)[1::3]: on.remove(k)
    walls = room.wall([o for o in placed if inside(o, np.array([pts[i] for i in on])).min() > 0.6], 1.0); stops = [0, *(j for j in range(1, len(on) - 1) if at(on[j])[0] > 50), len(on) - 1]; lines = []      # where it still turns sharply one vessel ends in the node and the next begins there
    for i, j in zip(stops[:-1], stops[1:]):
        w = on[i:j + 1]; q = [pts[w[0]]]
        for a, b in zip(w[:-1], w[1:]): q += [(pts[a] + pts[b]) / 2 + np.cross(pts[b] - pts[a], unit(rng.normal(size=3))) * 0.12, pts[b]]      # a slight bow between two nodes
        p = calmed(thread(q, room, clear, fixed=range(0, len(q), 2), pull=0.05, wide=wide), room, clear, [out[k - k0] for k in w if is_node(k)]); s = arc(p); part.line(p, through=[s[np.argmin(inside(out[k - k0], p))] for k in w[1:-1]], **look); lines.append((p, s, unit(np.gradient(p, s, axis=0))))
    for box, old in walls: room.F[box] = old
    for p, _, _ in lines: room.block(p, 0.8)
    for i, o in enumerate(out):      # the hilum looks to where the lymph leaves
        p, s, d = min(reversed(lines), key=lambda l: np.linalg.norm(l[0] - o['c'], axis=1).min().round(1)); k = np.argmin(np.linalg.norm(p - o['c'], axis=1)); gap = np.linalg.norm(p[k] - o['c']); reach = o['size'][0] / 2 + 0.7 * gap; beside = o['beside'] = i + k0 not in on
        a, b = (np.argmin(np.abs(s - np.clip(s[k] + e * reach, 1.5, s[-1] - 1.5))) for e in (-1, 1)); to = p[b] if beside else p[min(k + 3, len(p) - 1)]
        if o['R'][1] @ (to - o['c']) < 0: o['R'] = o['R'] * np.array([[-1], [-1], [1]])
        if not beside: continue
        u, w, h = o['R'][0] * np.sign(o['R'][0] @ d[k] or 1), o['R'][1], np.array(o['size']) / 2
        for A, dA, B, dB in ((p[a], d[a], o['c'] - 0.6 * h[0] * u, unit(u + 0.4 * w)), (o['c'] + 0.1 * h[1] * w, unit(w + 0.5 * u), p[b], d[b])):
            m = np.linalg.norm(B - A) / 2.6; x = np.linspace(0, 1, 13)[:, None]; g = (1 - x) ** 3 * A + 3 * (1 - x) ** 2 * x * (A + m * dA) + 3 * (1 - x) * x ** 2 * (B - m * dB) + x ** 3 * B
            g = ease(g, room, 0.6, [0, 12], 40, 0.15, 6); off = np.linalg.norm(g[:, None] - p[None], axis=2).min(1) > 1.5
            if (room.at(g)[off] < -0.3).any(): g = thread([A, B], room, 0.6, wide=8)      # round what lies between the two
            part.line(g, narrow=0.34, wide=0.54)
    return out


def stage_lymph():
    skin, limb = under_skin(); say('room under the skin'); G = load('glands'); lungs = list(load('lungs').values()); V = lambda pat, a, b: centreline(S(f'^{pat}$'), a, b); parts = {}; X = lambda t, s: [(((q[0] - AXIS) * s + AXIS), *q[1:]) for q in t]
    P = lambda *n: [parts.setdefault(k, Part()) for k in n]; up = lambda line, z: line[np.argmin(np.abs(line[:, 2] - z))]; belly = Room(skin, (-78, -178, 792), (78, 12, 1125)); trunk = Room(skin, (-72, -150, 1000), (97, -38, 1396), extra=lungs + [G['thyroid-gland']]); spine = Room(skin, (-24, -138, 996), (42, -46, 1376), 0.6, extra=lungs + [G['thyroid-gland']]); say('rooms of the trunk')

    # ---- thoracic duct (Gray pp. 690-692): through the aortic opening of the diaphragm; up between aorta and azygos vein behind the gullet, right of the midline; across to the left at the 6th thoracic vertebra (Gray: the 5th, but there this gullet lies on the spine);
    # behind the arch, along the gullet's left side; an arch in the neck; down into the angle of the left neck and arm veins. It starts as the cisterna chyli at the 1st lumbar vertebra, where a cisterna is far more
    # often than at the 2nd (Plutecki 2024): the root of this body's right renal artery is sunk up to 7 mm into the disc between the two, so that nothing can pass behind it.
    duct, right = P('thoracic-duct', 'right-lymphatic-duct'); mouth = np.array([28.5, -114.5, 1346.0])
    q = [(-3, -111.2, 1050), (-3.2, -109.4, 1058), (-4, -108, 1067), (-4, -105, 1078), (-4, -99.8, 1090), (-3.5, -97.3, 1105), (-4, -89.7, 1120), (-4, -86, 1135), (-3.5, -82, 1150), (-3, -79, 1165), (-3, -76, 1180), (-4, -72.7, 1195), (-6.2, -73, 1204), (-5.5, -68.7, 1215),
         (-6.5, -67, 1228), (-3.5, -66, 1236), (0.5, -65.5, 1244), (5.5, -65.4, 1252), (7.8, -65, 1262), (8, -65.3, 1270), (9, -67, 1279), (9, -68.5, 1290), (10, -71.5, 1301), (12.5, -78, 1318), (16, -89, 1345)]
    loop = CubicSpline(np.arange(7), [(16, -89, 1345), (20, -94.5, 1357), (23.5, -99, 1367.5), (27.5, -104, 1370.5), (31, -108, 1364.5), (31.5, -111, 1354.5), mouth])(np.linspace(0, 6, 25)); up_ = thread(q, spine, 1.5, pull=0.02, wide=4)
    main = duct.line(ease(np.concatenate([up_[:-1], loop]), spine, 1.5, [0, len(up_) + 23], 60, 0.15, 6), narrow=0.95, wide=1.2, longest=13, shortest=6, sag=0.05, sides=8, full=True, profile=lambda t: 1 + 0.6 * np.exp(-((t - 0.03) / 0.022) ** 2) + 0.5 * np.exp(-((t - 0.97) / 0.05) ** 2) + 0.12 * (t < 0.2))
    for room in (belly, trunk, spine): room.block(main, 1.5)
    say('thoracic duct', round(arc(main)[-1]), 'mm')

    # ---- along the abdominal aorta (Panici 1992: median 26): left of it, between it and the great vein, in front, right of the vein, behind
    aorta = V('abdominal aorta', (10, -120, 949), (10, -90, 1136)); cava = V('inferior vena cava', (-14, -118, 951), (-20, -110, 1100)); A = lambda z, dx, dy: (*(up(aorta, z) + [dx, dy, 0])[:2], z); C = lambda z, dx, dy: (*(up(cava, z) + [dx, dy, 0])[:2], z)
    aortic, = P('aortic-lymph-nodes'); near = []; thin = dict(narrow=0.5, wide=0.72, longest=9); cist = lambda z: up(main, z)
    left = chain(aortic, belly, near, [(*A(958, 14, 3), 9, 6, 5), (*A(970, 14, -2), 11, 7, 6), (*A(983, 14, 5), 8, 5.5, 4.5), (*A(995, 14, 0), 12, 7, 6), (*A(1008, 14, 5), 9, 6, 5), (*A(1021, 15, -1), 10, 6, 5), (*A(1034, 15, 4), 8, 5.5, 4.5), (*A(1047, 14, 0), 10, 6, 5), (*A(1060, 14, 3), 9, 6, 5)], 10)
    duct.line(thread([left[-1]['c'], (9, -104, 1057), (1.6, -106.2, 1059), cist(1061)], spine, 0.8, wide=5), **thin)      # left lumbar trunk, behind the aorta
    chain(aortic, belly, near, [(*A(1072, 14, 2), 8, 5, 4.5)], 20, end=left[-1]['c'])
    mid = chain(aortic, belly, near, [(*A(956, -13, -3), 8, 6, 5), (*A(967, -14, -6), 11, 7, 5.5), (*A(979, -15, -2), 9, 6, 5), (*A(991, -15, -6), 12, 7, 5.5), (*A(1003, -12, -9), 8, 5.5, 4.5)], 30)
    lum = duct.line(thread([mid[-1]['c'], (-3.6, -126.5, 1022), (-3.2, -122.4, 1033), (-3.2, -122.4, 1048), (-2.8, -117.5, 1056), cist(1058)], spine, 0.8, wide=5), **thin)      # right lumbar trunk, between aorta and vein and before the renal artery
    chain(aortic, belly, near, [(33, -111, 1020, 9, 6.5, 5), (32, -115, 1003, 10, 6, 5)], 40, end=left[2]['c'])
    front = chain(aortic, belly, near, [(*A(962, -1, -13), 8, 6, 5), (*A(980, 1, -13), 10, 7, 5), (*A(1000, 2, -13), 9, 6, 5), (*A(1028, 3, -13), 9, 6.5, 5)], 50)
    duct.line(thread([front[-2]['c'], up(lum, 1024)], spine, 0.8), **thin)      # intestinal trunk
    chain(aortic, belly, near, [(-28, -110, 1026, 8, 5.5, 4.5), (-29, -116, 1009, 9, 6, 5), (*C(991, -13, 3), 8, 5, 4.5), (*C(972, -15, 0), 8, 5.5, 4.5), (*C(961, -2, 14), 8, 6, 4.5)], 60, end=mid[1]['c'])      # right of and behind the vein
    say('along the aorta', len(aortic.nodes), 'nodes')

    # ---- groin (de Carvalho 2011: 13.6 superficial, 1.7 deep), left side: two rows below the inguinal ligament, two along the great saphenous vein, two deep ones on the inner side of the femoral vein; the
    # gut and the spermatic cord reach further down on the right, so the nodes keep clear of both sides
    thigh, twin = (Room(limb, (a, -205, 690), (a + 108, -75, 900)) for a in (2, -110)); thigh.F = np.minimum(thigh.F, twin.F[::-1]); groin, = P('left-groin-lymph-nodes'); nl = []
    deep = chain(groin, thigh, nl, [(29, -141, 786, 10, 7, 5.5), (29, -134, 806, 12, 7, 6)], 100)
    im = chain(groin, thigh, nl, [(30, -139, 752, 9, 5.5, 4.5), (29, -141, 768, 10, 6, 5), (31, -153, 787, 14, 8, 6)], 110, end=deep[0]['c'])
    top = chain(groin, thigh, nl, [(70, -147, 846, 9, 6, 5), (62, -151, 836, 12, 7, 6), (54, -155, 825, 15, 9, 7), (45, -159, 813, 14, 9, 7), (34, -161, 803, 14, 8.5, 7)], 130, end=im[-1]['c'])
    il = chain(groin, thigh, nl, [(56, -151, 752, 10, 6, 5), (59, -152, 769, 12, 7, 6), (54, -153, 787, 14, 8, 6.5)], 120, end=top[3]['c'])
    chain(groin, thigh, nl, [(58, -160, 811, 11, 7, 6)], 140, end=il[-1]['c']); chain(groin, thigh, nl, [(24, -165, 807, 10, 7, 5.5), (28, -167, 795, 9, 6, 5)], 145, end=im[-1]['c']); parts['right-groin-lymph-nodes'] = groin.mirrored(); say('groin', len(groin.nodes))

    # ---- along the iliac vessels, each side for itself (Tunksakul 2025: median 46 for both sides: outer iliac 12, obturator 18, inner 5, common 10, in front of the sacrum 2)
    for side, s, low in (('left', 1, left[0]['c']), ('right', -1, mid[0]['c'])):
        il_, = P(f'{side}-iliac-lymph-nodes'); ni = []; O = lambda l, f, d, *z: (*(along(l, [f * arc(l)[-1]])[0] + np.array(d) * [s, 1, 1]), *z); gate = deep[-1]['c'] * [s, 1, 1]
        outer = V(f'{side} external iliac vein', (s * 42, -145, 806), (s * 16, -75, 905)); common = V(f'{side} common iliac vein', (s * 24, -80, 901), (-12, -118, 965)); obt = V(f'{side} obturator vein', (s * 42, -92, 812), (s * 18, -55, 868)); inner = V(f'{side} internal iliac vein', (s * 24, -30, 856), (s * 15, -88, 914))
        com = chain(il_, belly, ni, [O(common, .02, (8, -8, 2), 9, 6, 5), O(common, .30, (9, -5, 3), 10, 6, 5), O(common, .62, (9, -6, 4), 9, 6, 5), O(common, .85, (10, 0, 8), 8, 5.5, 4.5)], 200, end=low); chain(il_, belly, ni, [(s * 7, -108, 934, 8, 6, 5)], 208, end=com[-1]['c'])
        chain(il_, belly, ni, [O(outer, .10, (-9, 0, 2), 10, 6, 5), O(outer, .27, (-9, 3, 0), 8, 5.5, 4.5), O(outer, .45, (-8, 2, -4), 9, 6, 5), O(outer, .62, (-5, 5, -6), 7, 5, 4), O(outer, .82, (-5, 6, 6), 8, 5, 4.5)], 210, start=gate, end=com[0]['c'])
        chain(il_, belly, ni, [O(outer, .16, (9, 1, 5), 9, 6, 5), O(outer, .48, (9, -5, 5), 8, 5.5, 4.5), O(outer, .74, (5, -9, 6), 8, 5, 4.5)], 220, start=gate, end=com[0]['c'])
        ob = chain(il_, belly, ni, [O(obt, f, d, *z) for f, d, z in ((.05, (-4, -3, 5), (8, 5, 4)), (.22, (-4, 3, 6), (7, 4.5, 4)), (.40, (-4, -3, 6), (9, 5.5, 4.5)), (.55, (-4, 4, 5), (6, 4, 3.5)), (.70, (-4, -3, 5), (7, 4.5, 4)), (.88, (-4, 3, 5), (6, 4, 3.5)))], 230, start=gate)
        inn = chain(il_, belly, ni, [O(inner, .15, (-5, -4, 3), 6, 4, 3.5), O(inner, .50, (-5, -4, 3), 7, 4.5, 4), O(inner, .85, (-5, -3, 4), 7, 5, 4)], 240, end=com[0]['c']); il_.line(thread([ob[-1]['c'], inn[1]['c']], belly, 0.8), longest=9)
        chain(il_, belly, ni, [(s * 9, -40, 902, 6, 4.5, 3.5)], 250, end=com[0]['c']); say(side, 'iliac', len(il_.nodes))

    # ---- behind the knee (Gray p. 717: 6 or 7), left side
    leg = Room(limb, (0, -190, -62), (152, 22, 760), 1.25); say('room of the leg'); knee, = P('left-knee-lymph-nodes'); nk = []; pop = V('left popliteal vein', (85, -60, 320), (65, -90, 496)); small = V('left small saphenous vein', (110, -50, -44), (80, -70, 410))
    kn = chain(knee, leg, nk, [(79, -43, 397, 9, 6.5, 5), (73, -55, 414, 9, 7, 5.5), (76, -57, 433, 10, 7, 6)], 300); chain(knee, leg, nk, [(91, -42, 404, 8, 6, 5), (89, -47, 421, 8, 6.5, 5)], 310, end=kn[-1]['c']); chain(knee, leg, nk, [(72, -70, 381, 7, 5, 4)], 320, end=kn[2]['c'], wide=25); parts['right-knee-lymph-nodes'] = knee.mirrored()

    # ---- collecting vessels of the leg, left side: two along the great saphenous vein, one from the outer front of the shin that crosses to the inner side below the knee and joins them, one behind the outer ankle along the
    # small saphenous vein to the nodes behind the knee, and the deep one that goes on from those along the femoral vein (Gray p. 721; Shinaoka 2022)
    look = dict(narrow=0.58, wide=1.08, longest=16, shortest=10, sag=0.12, full=True)
    def beside(room, vein, off, ref, z0, z1, step=30, wave=1.0, seed=0):
        """Points beside a vein, at its own depth: `off` mm to the side that faces ref, wandering a little."""
        v = vein if vein[0, 2] < vein[-1, 2] else vein[::-1]; q = along(v, np.arange(0, arc(v)[-1], step)); w = unit(np.cross(np.gradient(q, axis=0), room.out(q))); w *= np.sign(w @ np.array(ref, float))[:, None]
        return (q + w * (off + wave * np.sin(np.arange(len(q)) * 1.9 + seed))[:, None])[(q[:, 2] >= z0) & (q[:, 2] <= z1)]
    def ray(room, axis, z, angle):
        """A point close under the skin, where the gap to the muscles is widest, at an angle (0 in front, 90 on the outer side) round the axis of the leg."""
        d = np.array([np.sin(np.radians(angle)), -np.cos(np.radians(angle)), 0]); r = np.arange(5, 90, 0.5); p = np.array([*axis, z]) + r[:, None] * d; D = room.g.at(room.skin, p); out = r > r[D > 8].max(initial=0); return p[np.argmax(np.where(out, np.minimum(room.at(p), 2.5), -99))]
    def tip(room, *p):
        """Where a vessel can begin in the foot or hand: the place nearest to p with 2 mm of room round it, off the bones and tendons and under the skin."""
        x = np.arange(-9, 9.1, 0.75); c = np.array(p) + np.stack(np.meshgrid(x, x, x, indexing='ij'), -1).reshape(-1, 3); return c[np.argmax(np.minimum(room.at(c), 2.2) - 0.12 * np.linalg.norm(c - p, axis=1))]
    legv, = P('left-leg-lymph-vessels'); gsv = V('left great saphenous vein', (75, -150, -25), (45, -150, 796)); f1 = beside(leg, gsv, 5, (0, -1, 0), -10, 300); b1 = beside(leg, gsv, 5.5, (0, 1, 0), 25, 380, seed=2)
    f1 = [*f1, (32.5, -72, 335), (31.3, -80, 357), (30.6, -82.2, 369), (30.8, -83.6, 378), (31, -84.8, 388), (30.4, -86, 408), (30.5, -89, 422), (31.5, -92.3, 435), (31, -96, 464), (29.5, -98, 485), (29, -105, 525), (30, -111, 560), (32, -116, 592), (31, -119, 620), (27, -122.5, 660), *beside(leg, gsv, 5, (0, -1, 0), 690, 725)]      # before the gracilis muscle, which lies against the skin in this body, and over the tendon and behind the nerve of the inner knee (the points between z 365 and 440 stay)
    b1 = [*b1, (35, -41.5, 400), (33.5, -41, 415), (29, -46, 431), (28.5, -49, 450), (28, -48.5, 490), (27.5, -46.5, 530), (26, -45, 560), (23, -45, 590), (19, -49.5, 615), (15.5, -60, 645), (13, -78, 680), *beside(leg, gsv, 5.5, (0, 1, 0), 702, 725)]      # and behind it
    front1 = legv.line(thread([tip(leg, 84, -159, -30), tip(leg, 77, -140, -19), tip(leg, 72, -132, -12), *f1, im[0]['c']], leg, 1.3, fixed=[i + 3 for i, q in enumerate(f1) if 365 < q[2] < 440], pull=0.004, rounds=500, calm=30, deep=5), **look); legv.line(thread([ray(leg, (72, -72), -12, -112), ray(leg, (72, -76), 8, -105), *b1, im[1]['c']], leg, 1.3, pull=0.004, rounds=500, calm=30, deep=5), **look)
    axis = lambda z: (75, -80); meet = front1[np.argmin(np.abs(front1[:, 2] - 352))]
    legv.line(thread([tip(leg, 102, -157, -27), tip(leg, 100, -144, -22), ray(leg, (82, -95), 0, 25), *[ray(leg, axis(z), z, a) for z, a in ((40, 35), (90, 42), (140, 45), (190, 45), (225, 38), (258, 20), (285, -8), (308, -38), (327, -62))], meet], leg, 1.3, pull=0.004, rounds=500, calm=30, deep=5), **look)
    legv.line(thread([tip(leg, 100, -66, -40), *beside(leg, small, 4.5, (1, 0, 0), -30, 372, seed=1), kn[0]['c']], leg, 1.3, pull=0.004, rounds=500, calm=30), **look)
    fem = V('left femoral vein', (66, -90, 484), (45, -150, 807)); legv.line(thread([kn[-1]['c'], *beside(leg, pop, 7, (-1, 0, 0), 445, 480), *beside(leg, fem, 7, (0, 1, 0), 495, 770), deep[0]['c']], leg, 1.0, pull=0.004, rounds=500, calm=30, wide=22), **look)
    parts['right-leg-lymph-vessels'] = legv.slimmed().mirrored(); say('leg vessels', [round(arc(l['p'])[-1]) for l in legv.lines], 'mm')

    # ---- armpit (Gray p. 700: 20 to 30), left side: along the vein, along the outer chest vessels, along the shoulder blade's vessels, in the fat between, and up to the top behind the collar bone
    arm = Room(limb, (72, -172, 735), (302, -28, 1346), 1.0); say('room of the arm'); arm_, = P('left-armpit-lymph-nodes'); na = []
    lat = chain(arm_, arm, na, [(146, -88, 1228, 14, 8, 7), (142, -97, 1242, 11, 7, 6), (139, -89, 1255, 16, 9, 8), (137, -99, 1268, 10, 7, 6), (133, -92, 1281, 13, 8, 7), (124, -98, 1292, 11, 7, 6), (113, -93, 1301, 9, 6, 5), (106, -106, 1311, 10, 6.5, 5.5), (97, -105, 1317, 8, 6, 5), (88, -115, 1321, 9, 6, 5), (80, -117, 1326, 7, 5, 4.5)], 400)
    pec = chain(arm_, arm, na, [(131, -138, 1203, 10, 6, 5), (127, -137, 1221, 12, 7, 6), (130, -127, 1237, 9, 6, 5), (124, -121, 1253, 13, 8, 7), (128, -111, 1270, 11, 7, 6)], 420, end=lat[4]['c'])
    sub = chain(arm_, arm, na, [(136, -78, 1206, 10, 6, 5), (134, -80, 1222, 12, 7, 6), (133, -72, 1239, 10, 6.5, 5), (131, -80, 1256, 14, 8, 7), (130, -78, 1273, 9, 6, 5)], 430, end=lat[4]['c'])
    chain(arm_, arm, na, [(135, -109, 1247, 15, 9, 8)], 440, end=lat[3]['c']); delto = chain(arm_, arm, na, [(119, -124, 1311, 9, 6, 5)], 445, end=lat[8]['c'], wide=30); parts['right-armpit-lymph-nodes'] = arm_.mirrored(); say('armpit', len(arm_.nodes))

    # ---- elbow (Gray p. 699: one or two above the inner knob of the upper arm bone, on the inner side of the basilic vein), and the collecting vessels of the arm, left side
    elbow, = P('left-elbow-lymph-nodes'); bas = V('left basilic vein', (230, -70, 785), (155, -90, 1237)); el = chain(elbow, arm, na, [(178, -72, 1063, 10, 6, 5), (177, -67, 1080, 8, 5.5, 4.5)], 460); parts['right-elbow-lymph-nodes'] = elbow.mirrored()
    armv, = P('left-arm-lymph-vessels'); ceph = V('left cephalic vein', (200, -100, 770), (110, -100, 1327)); med = V('left median antebrachial vein', (250, -130, 812), (200, -80, 1014)); cub = V('left median cubital vein', (234, -90, 1024), (184, -80, 1064)); bra = V('left medial brachial vein', (218, -90, 1018), (150, -90, 1235))
    armv.line(thread([tip(arm, 242, -120.5, 755), (242, -115, 768), *beside(arm, bas, 4.5, (0, 1, 0), 795, 1040, seed=1), el[0]['c']], arm, 1.2, pull=0.004, rounds=500, calm=30), **look)      # little-finger side, along the basilic vein to the elbow nodes
    armv.line(thread([el[1]['c'], *beside(arm, bas, 5, (0, 1, 0), 1100, 1212), lat[0]['c']], arm, 1.2, pull=0.004, rounds=500, calm=30), **look)
    palm = armv.line(thread([tip(arm, 252, -138, 772), *beside(arm, med, 4, (1, 0, 0), 818, 995, seed=2), (183, -80, 1030), *beside(arm, bas, 4.5, (0, -1, 0), 1060, 1215, seed=3), lat[1]['c']], arm, 1.2, pull=0.004, rounds=500, calm=30), **look)      # from the palm side up the inner arm
    thumb = beside(arm, ceph, 4.5, (0, -1, 0), 785, 1010, seed=4); radial = armv.line(thread([tip(arm, 272, -119.5, 745), (272, -111, 766), *thumb, *beside(arm, cub, 4, (0, 0, 1), 1030, 1056), palm[np.argmin(np.abs(palm[:, 2] - 1085))]], arm, 1.2, pull=0.004, rounds=500, calm=30), **look)      # thumb side, along the cephalic vein, then across the elbow
    armv.line(thread([radial[np.argmin(np.abs(radial[:, 2] - 1000))], *beside(arm, ceph, 4.5, (0, 1, 0), 1040, 1290, seed=5), delto[0]['c']], arm, 1.2, pull=0.004, rounds=500, calm=30), **look)      # some go on with the cephalic vein to the nodes below the collar bone
    parts['right-arm-lymph-vessels'] = armv.slimmed().mirrored(); say('arm vessels', [round(arc(l['p'])[-1]) for l in armv.lines], 'mm')

    # ---- chest: along the windpipe, under its fork and at the lung roots (Ziyade 2013: median 23 in all, by station), each side for itself
    ct = []; cr, cl = P('right-chest-lymph-nodes', 'left-chest-lymph-nodes')
    r = chain(cr, trunk, ct, [(-10, -75, 1194, 8, 6, 5), (-13, -74, 1215, 9, 6, 5), (-15, -75, 1249, 14, 8, 7), (-5, -80.5, 1262, 24, 11, 8), (-16, -91, 1288, 8, 6, 4.5), (-9, -102, 1297, 17, 9, 7), (-9, -105, 1312, 12, 8, 6.5), (-11, -104, 1338, 10, 6.5, 5.5), (-17, -100, 1352, 9, 6.5, 5.5)], 500)
    chain(cr, trunk, ct, [(-20, -80, 1240, 8, 6, 4.5), (-23, -91, 1253, 10, 7, 5.5)], 515, end=r[4]['c']); chain(cr, trunk, ct, [(-13, -77, 1301, 10, 6, 5), (-13, -83, 1330, 9, 6, 5)], 520, end=r[8]['c'])
    chain(cl, trunk, ct, [(16, -50, 1219, 7, 5, 4), (16, -59, 1193, 7, 5, 4)], 525, end=up(main, 1180), wide=25)      # the ones behind the heart drain into the thoracic duct
    l = chain(cl, trunk, ct, [(9, -83, 1268, 19, 10, 8), (20, -89, 1287, 10, 7, 6), (13, -73, 1312, 10, 7, 6), (14, -88, 1333, 9, 6, 5), (17, -95, 1351, 10, 7, 6)], 530)
    chain(cl, trunk, ct, [(13, -76, 1263, 9, 7, 6), (22, -97, 1270, 9, 6, 5.5)], 545, end=l[1]['c']); chain(cl, trunk, ct, [(26, -112, 1318, 10, 6.5, 5.5), (32, -127, 1318, 9, 6, 5), (25, -124, 1326, 9, 6.5, 5.5), (36, -122, 1331, 10, 7, 6), (23, -108, 1335, 10, 7, 6)], 550, end=l[-1]['c']); say('chest', len(cr.nodes), len(cl.nodes))

    # ---- neck (Friedman 1999: 24 a side in levels I to V; and the ring round the head), each side for itself; the trunks that join the two ducts
    neck = Room(skin, (-80, -168, 1325), (80, 16, 1528), 0.8, 'parotid', list(G.values())); neck.block(main, 1.7); say('room of the neck')
    for side, s in (('left', 1), ('right', -1)):
        nn, = P(f'{side}-neck-lymph-nodes'); nd = []; T = lambda *t: [(*q, round(0.34 * q[3], 1)) for q in X(t, s)]
        deep_ = chain(nn, neck, nd, T((26, -91, 1471, 8, 5.5), (33, -93, 1449, 16, 9), (25, -98, 1432, 11, 7), (31, -99, 1417, 10, 6.5), (23, -95, 1403, 9, 6), (32, -100, 1388, 10, 6.5), (25, -103, 1372, 9, 6), (34, -107, 1357, 10, 6.5)), 600 + 50 * (s < 0))
        side_ = chain(nn, neck, nd, T((30, -84, 1456, 10, 6), (28, -86, 1439, 9, 6), (38, -86, 1426, 9, 6), (31, -84, 1408, 8, 5.5), (43, -91, 1394, 9, 6), (37, -101, 1374, 8, 6), (43, -109, 1354, 9, 6)), 610 + 50 * (s < 0), end=deep_[-1]['c'])
        back = np.array([s * 36, *(lambda y, D: (y[np.argmax(D < 3.5)], 1482))(np.arange(-40, 14, 0.5), neck.g.at(neck.skin, np.stack([np.full(108, s * 36.0), np.arange(-40, 14, 0.5), np.full(108, 1482.0)], 1)))])
        chain(nn, neck, nd, [(*back, 8, 6, 3), *T((47, -68, 1414, 8, 5.5), (51, -78, 1395, 9, 6), (54, -88, 1376, 8, 6), (55, -98, 1361, 8, 5.5))], 620 + 50 * (s < 0), end=side_[-1]['c'], clear=0.8)
        chain(nn, neck, nd, T((5, -153, 1426, 8, 5.5), (22, -143, 1434, 8, 5.5), (31, -133, 1437, 10, 6.5), (32, -121, 1437, 11, 7)), 630 + 50 * (s < 0), end=deep_[1]['c'], clear=0.8)
        say(side, 'neck', len(nn.nodes)); own = duct if s > 0 else right; end = main[-6] if s > 0 else None
        if s < 0: mouth_r = np.array([-29.5, -114.0, 1346.0]); trunk_r = right.line(thread([(-33, -103, 1356), (-32, -109, 1351), mouth_r], neck, 0.8), narrow=1.3, wide=1.75, longest=6, shortest=5, sides=8); end = trunk_r[1]
        look2 = dict(narrow=0.6, wide=0.95, longest=11); own.line(thread([deep_[-1]['c'], end], neck, 0.8), **look2)      # jugular trunk
        apex = lat[-1]['c'] * [s, 1, 1]; top = (l if s > 0 else r)[-1]['c']; big = Room(skin, (-97, -135, 1312), (97, -80, 1385), 0.8, extra=[G['thyroid-gland']])
        own.line(thread([apex, (s * 64, -105, 1345), (s * 46, -108, 1356), end], big, 1.0), **look2); own.line(thread([top, (s * 19, -99, 1360), end], big, 0.8), **look2)      # subclavian trunk; trunk from the windpipe nodes
    out = {k: p.joined() for k, p in parts.items()}
    for k, (v, f) in out.items(): q = parts[k]; c = sound(v, f); say(k, len(q.nodes), 'nodes', c['triangles'], 'triangles', 'open', c['edges_not_shared_by_two'], 'thin %.4f' % c['smallest_triangle_mm2'], 'worst seat %.2f' % max([n['cost'] for n in q.nodes], default=0))
    say('all', sum(len(f) for v, f in out.values()), 'triangles'); save('lymph', out)
    dots = lambda p: (lambda T: along(p, np.r_[np.arange(0, T - 0.7, 4 if T > 60 else 1.5), T]).round(2).tolist())(arc(p)[-1])      # for measure.py
    json.dump({k: {'nodes': [{'centre': n['c'].round(2).tolist(), 'size': list(n['size']), 'axes': n['R'].round(4).tolist(), 'beside': n.get('beside', False)} for n in p.nodes], 'vessels_mm': [round(float(arc(l['p'])[-1]), 1) for l in p.lines], 'paths': [dots(l['p']) for l in p.lines]} for k, p in parts.items()}, open(f'{TMP}/lymph.json', 'w'))


# ---------------------------------------------------------------- one .glb with every part
KINDS = {'lungs': 'lung', 'glands': 'gland', 'lymph': 'lymph'}


def stage_export():
    out = f'{HERE}/organs.glb'
    if os.path.exists(out): os.remove(out)
    subprocess.run([f'{ROOT}/tools/blender-run.sh', '-P', os.path.abspath(__file__), '--', 'export'], check=True, stdout=subprocess.DEVNULL, cwd=ROOT); assert os.path.exists(out), 'Blender wrote no file'
    js = json.loads(open(out, 'rb').read()[20:][:struct.unpack('<I', open(out, 'rb').read(16)[12:16])[0]]); say('organs.glb', os.path.getsize(out) // 1024, 'kB', len(js['nodes']), 'parts')


def write_glb():      # runs inside Blender
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True)
    for stage, kind in KINDS.items():
        for name, (v, f) in load(stage).items():
            m = bpy.data.meshes.new(name); m.from_pydata((v / 1000).tolist(), [], f.tolist()); m.polygons.foreach_set('use_smooth', np.ones(len(f), bool)); m.update(); assert not m.validate(), name
            if kind == 'lung':      # normals weighted by the size of the faces: the narrow cut-off edge beside a fissure then leaves no shadow on the broad faces next to it
                n = np.zeros_like(v); np.add.at(n, f.ravel(), np.repeat(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), 3, 0)); m.normals_split_custom_set_from_vertices(unit(n).tolist())
            o = bpy.data.objects.new(name, m); o['part'] = name; o['kind'] = kind; bpy.context.scene.collection.objects.link(o)
    bpy.ops.export_scene.gltf(filepath=f'{HERE}/organs.glb', export_format='GLB', export_yup=True, export_extras=True, export_normals=True, export_texcoords=False, export_materials='NONE', export_draco_mesh_compression_enable=False, export_animations=False)


T0 = time.time()
def say(*a): print(f'[{time.time() - T0:6.1f}s]', *a, flush=True)


if __name__ == '__main__' and not IN_BLENDER:
    os.makedirs(TMP, exist_ok=True)
    note = f'{TMP}/neighbours.json'; made = json.load(open(note)) if os.path.exists(note) else {}      # which versions of the neighbouring pieces each stage has seen
    for st in sys.argv[1:] or ['chest', 'space', 'warp', 'lungs', 'glands', 'lymph', 'export']:
        made[st] = {os.path.basename(p): hashlib.sha1(open(p, 'rb').read()).hexdigest() for p in (NERVES, MUSCLES) if os.path.exists(p)}; globals()[f'stage_{st}'](); json.dump(made, open(note, 'w'), indent=1)
if __name__ == '__main__' and IN_BLENDER: write_glb()
