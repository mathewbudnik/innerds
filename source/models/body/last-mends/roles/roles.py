"""The mends of December 30, 2026 after the audit by eight roles: ears, masseters, nose (the zygomatic
muscles and the parotid glands: cheek.py). Writes roles.npz, which
prepare.py puts in place of the shapes there are ('<key>|v', '|f', and '|t' for the share of tendon; metres).

    tools/blender-run.sh -P models/body/last-mends/roles/roles.py -- models/body/tmp

It starts from before.npz, the same shapes as they were, so a second run gives the same result. Bones and muscles round
about are read from the arrays of prepare.py in the folder named last.
"""
import json, os, sys
import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

ROOT, HERE = os.getcwd(), os.path.dirname(os.path.abspath(__file__))
TMP = sys.argv[sys.argv.index('--') + 1]
sys.path[:0] = [f'{ROOT}/models/body']
from arrays import meshes, weld  # noqa: E402
import mend  # noqa: E402

W = json.load(open(f'{TMP}/welded.json'))
V, F = np.memmap(f'{TMP}/v.bin', '<f4', 'r'), np.memmap(f'{TMP}/f.bin', '<u4', 'r')
ease = lambda x, a, b: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
unit = lambda a: a / np.linalg.norm(a, axis=-1, keepdims=True).clip(1e-12)
old, out = np.load(f'{HERE}/before.npz'), {}


def there(*pids):
    """Everything of some parts, as one tree to cast rays at."""
    v, f, n = [], [], 0
    for s in W.values():
        if s['part'] in pids:
            v.append(np.array(V[s['v'][0] * 3:sum(s['v']) * 3], float).reshape(-1, 3))
            f.append(np.array(F[s['f'][0] * 3:sum(s['f']) * 3], int).reshape(-1, 3) + n)
            n += len(v[-1])
    return BVHTree.FromPolygons(np.concatenate(v).tolist(), np.concatenate(f).tolist())


def keep(key, v, f, t=None):
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    assert (mend.edges(f)[1] == 2).all() and len(np.unique(e, axis=0)) == len(e), ('open, or turned over in places', key)
    out[f'{key}|v'], out[f'{key}|f'] = v.astype(np.float32), f.astype(np.int32)
    if t is not None:
        out[f'{key}|t'] = t.astype(np.float32)


# ------------------------------------------------------------------ the ears: the auricle of the Ear page, a right one
EAR = .94  # as high as the ear this body had: 57 mm (61 on the Ear page)
v, f = old['FJ2811|v'].astype(float), old['FJ2811|f'].astype(int)
right = v[v[:, 0] < 0]
tree = KDTree(len(right))
for i, p in enumerate(right):
    tree.insert(p, i)
tree.balance()
ear, tri = next(weld(a, b)[:2] for ob, a, b in meshes(f'{ROOT}/web/ear/model.glb') if ob.name == 'outer-ear')
new = mend.joined([mend.capped(ear, tri)], .0005, .0025)  # thin places closed, or they come out as pinholes
new = mend.calmed(*new, 16), new[1]
turn, at = np.eye(3), right.mean(0) - EAR * new[0].mean(0)
some = new[0][::7]
for _ in range(60):  # laid on the old one: the nearest points, again and again
    now = EAR * some @ turn.T + at
    near = np.array([tree.find(p)[0] for p in now])
    a, b = some - some.mean(0), near - near.mean(0)
    u, _, w = np.linalg.svd(a.T @ b)
    turn = (u @ np.diag([1, 1, np.sign(np.linalg.det(u @ w))]) @ w).T
    at = near.mean(0) - EAR * turn @ some.mean(0)
print('ROLES ear turned by', np.degrees(np.arccos((np.trace(turn) - 1) / 2)).round(1), 'degrees; off the old one by', (np.linalg.norm(near - now, axis=1).mean() * 1000).round(1), 'mm on average')
one = EAR * new[0] @ turn.T + at + (-.0025, -.0034, .005)  # so that its opening stands before the canal in the temporal bone, and the skin of the head does not cover its front edge
middle = (v[:, 0].min() + v[:, 0].max()) / 2
# The hollow at its upper front reached into the temporal muscle and bone, which showed through its floor as if it had a hole. The floor is
# moved outward there until it clears them on both sides of the head, and all that lies above it goes along by as much: so no fold is run through.
CLEAR, STEP = .0017, .001
across = lambda tree, out, y, z: (lambda h: np.nan if h is None else out * h.x)(tree.ray_cast(Vector((out * .2 + (middle if out > 0 else 0), y, z)), Vector((-out, 0, 0)), .2)[0])
Y, Z = np.arange(-.118, -.048, STEP), np.arange(1.466, 1.562, STEP)
own = BVHTree.FromPolygons(one.tolist(), new[1].tolist())
sides = {out: there(f'{side}-temporalis', f'{side}-temporal-bone') for side, out in (('right', -1), ('left', 1))}


def lowest(y, z):
    """The floor under a fold that hangs over it: the innermost surface that faces outward."""
    at, best = -.2, np.nan
    while (h := own.ray_cast(Vector((at, y, z)), Vector((1, 0, 0)), .2))[0]:
        if h[1].x < 0:
            best = -h[0].x
        at = h[0].x + 1e-5
    return best


floor = np.array([[lowest(y, z) for z in Z] for y in Y])  # how far out, in metres from the middle of the head
stands = np.fmax(np.array([[across(sides[-1], -1, y, z) for z in Z] for y in Y]), np.array([[across(sides[1], 1, y, z) - 2 * middle for z in Z] for y in Y]))
need = np.nan_to_num(np.clip(stands + CLEAR - floor, 0, None))


def spread(d, k, how):
    pad = np.pad(d, k)
    rolls = [np.roll(pad, (i, j), (0, 1))[k:-k, k:-k] * w for i in range(-k, k + 1) for j in range(-k, k + 1) if (w := how(np.hypot(i, j)))]
    return rolls


push = np.max(spread(need, 3, lambda r: float(r <= 3)), axis=0)
bell = lambda r: float(np.exp(-r * r / 18))
total = sum(bell(np.hypot(i, j)) for i in range(-9, 10) for j in range(-9, 10))
push = np.sum(spread(push, 9, bell), axis=0) / total


def at_place(grid, q):
    u, w = np.clip((q[:, 1] - Y[0]) / STEP, 0, len(Y) - 1.001), np.clip((q[:, 2] - Z[0]) / STEP, 0, len(Z) - 1.001)
    i, j = u.astype(int), w.astype(int)
    u, w = u - i, w - j
    return grid[i, j] * (1 - u) * (1 - w) + grid[i + 1, j] * u * (1 - w) + grid[i, j + 1] * (1 - u) * w + grid[i + 1, j + 1] * u * w


much = at_place(push, one)
one = one - much[:, None] * (1, 0, 0)
print('ROLES floor of the ear moved outward by up to', (much.max() * 1000).round(1), 'mm; needed', (need.max() * 1000).round(1))
other = one * (-1, 1, 1) + (2 * middle, 0, 0)
keep('skin-ears', np.concatenate([one, other]), np.concatenate([new[1], new[1][:, ::-1] + len(one)]))  # they belong to the skin, which has none

# Under it the cartilage: a little thinner, and without the lobe, which has none. Its lower rim after figures 904 and 905 of Gray's Anatomy, 1918:
# below the antitragus, a cleft, and the tail of the helix. (y, z) in mm, from front to back.
RIM = [(-112, 1501), (-99, 1500), (-96, 1498.2), (-93.5, 1495.6), (-90, 1494), (-86.8, 1494.6), (-84.4, 1497), (-83.4, 1500), (-82.4, 1500), (-81.6, 1496.5), (-80.2, 1492.4), (-78.4, 1491), (-76.6, 1492.4), (-74.5, 1496), (-60, 1499)]
SKIN, WALL = .0007, .0009  # what is taken off each side; how much must be left
tree = BVHTree.FromPolygons(one.tolist(), new[1].tolist())
n = mend.facing(one, new[1])
thick = np.array([(tree.ray_cast(Vector(p - m * 1e-5), Vector(-m), .02)[3] or .02) for p, m in zip(one, n)])
spare = ((thick - WALL) / 2).clip(0)[:, None]
deep = mend.eased(-n * np.minimum(np.minimum(SKIN, .22 * thick)[:, None], spare), new[1], 6)
bare = one + deep
me = bpy.data.meshes.new('ear')
me.from_pydata(bare.tolist(), [], new[1].tolist())
ob = bpy.data.objects.new('ear', me)
low = [(y, 1470) for y in (-60, -112)]
line = np.array(RIM)
for _ in range(3):  # its corners cut, again and again (Chaikin)
    line = np.concatenate([line[:1], np.stack([line[:-1] * .75 + line[1:] * .25, line[:-1] * .25 + line[1:] * .75], 1).reshape(-1, 2), line[-1:]])
ring = np.concatenate([line, low]) / 1000
k = len(ring)
bpy.context.scene.collection.objects.link(ob)
plain = np.array([(y, min(z, np.interp(-y, (.0785, .0865), (1.491, 1.4946)))) if -.0865 < y < -.0785 else (y, z) for y, z in ring])  # the rim without the cleft
for shape, x in ((plain, (-.13, -.03)), (ring, (-.13, -.0773))):  # the cleft goes through the rim only, not on through the floor of the bowl behind it
    box = bpy.data.meshes.new('lobe')
    box.from_pydata([(a, *p) for a in x for p in shape.tolist()], [], [list(range(k)), list(range(2 * k - 1, k - 1, -1))] + [[(i + 1) % k, i, i + k, (i + 1) % k + k] for i in range(k)])
    bm = bmesh.new()
    bm.from_mesh(box)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(box)
    cutter = bpy.data.objects.new('lobe', box)
    bpy.context.scene.collection.objects.link(cutter)
    cut = ob.modifiers.new('cut', 'BOOLEAN')
    cut.operation, cut.solver, cut.object = 'DIFFERENCE', 'MANIFOLD', cutter
done = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
done.calc_loop_triangles()
v = np.array([p.co for p in done.vertices], float)
f = np.array([t.vertices for t in done.loop_triangles], int)
v, f = mend.joined([weld(v, f)[:2]], .00025)  # finer than the thinnest wall, or it gets pinholes
rim = 1 - ease(np.min(np.linalg.norm(v[:, None, 1:] - np.concatenate([np.linspace(a, b, 5) for a, b in zip(ring[:-3], ring[1:-2])])[None], axis=2), axis=1), .001, .003)
v = mend.calmed(v, f, 10)
v = mend.calmed(v, f, 90, share=rim)  # the cut rim round, like the others
e, _ = mend.edges(f)
count = np.bincount(e.ravel(), minlength=len(v))[:, None]
tip = np.linalg.norm(v - (-.0755, -.096, 1.533), axis=1)  # a corner at the upper front, where the ear was cut from its head
inner = .5 * np.maximum(rim * ease(v[:, 0], -.0787, -.0773), 1 - ease(tip, .002, .005))[:, None]  # and behind the cleft the cut ran out into tatters: plain evening out draws both in
for _ in range(40):
    v = v + inner * (np.stack([np.bincount(e[:, 0], v[e[:, 1], c], len(v)) + np.bincount(e[:, 1], v[e[:, 0], c], len(v)) for c in range(3)], 1) / count - v)
piece = mend.loose(len(v), f)
main = np.bincount(piece).argmax()
v, f = mend.compact(v, f[piece[f[:, 0]] == main])
print('ROLES cartilage of the ear', (v.min(0) * 1000).round(1), (v.max(0) * 1000).round(1))
keep('FJ2811', np.concatenate([v, v * (-1, 1, 1) + (2 * middle, 0, 0)]), np.concatenate([f, f[:, ::-1] + len(v)]))
print('ROLES ears', (one.min(0) * 1000).round(1), (one.max(0) * 1000).round(1))


# ------------------------------------------------------------------ the masseter: only the uppermost part is sinew, and it runs out into the flesh in strands
for side in ('left', 'right'):
    key = next(k[:-2] for k in old.files if f'{side}-masseter' in k)
    v, f, t = old[f'{key}|v'].astype(float), old[f'{key}|f'].astype(int), old[f'{key}|t'].astype(float)
    e, back = np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0, return_inverse=True)
    a, b, c = back.reshape(3, -1) + len(v)  # every triangle in four, or the soft edge would have too few points to run over
    v, t = np.concatenate([v, v[e].mean(1)]), np.concatenate([t, t[e].mean(1)])
    f = np.concatenate([np.stack(x, 1) for x in ((f[:, 0], a, c), (f[:, 1], b, a), (f[:, 2], c, b), (a, b, c))])
    arch = there(f'{side}-zygomatic-bone', f'{side}-temporal-bone')
    far = np.array([arch.find_nearest(Vector(p))[3] for p in v])
    outer = mend.facing(v, f)[:, 0] * (1 if side == 'left' else -1) > -.2
    keep(key, v, f, np.where(outer & (v[:, 2] > 1.462), 1 - ease(far, .001, .017), t))


# ------------------------------------------------------------------ the cartilages of the nose: rounded rims in place of shards
for sid in ('FJ2554', 'FJ2555', 'FJ2556', 'FJ2557', 'FJ2558'):
    v, f = old[f'{sid}|v'].astype(float), old[f'{sid}|f'].astype(int)
    foot = None
    if sid in ('FJ2554', 'FJ2555'):  # the foot of the plate round the nostril ran out into a spike
        foot = v[v[:, 2].argmin()]
        v, f = mend.docked(v, f, foot, .0035)
    v, f = mend.joined([mend.rounded(v, f)], .00035)
    e, _ = mend.edges(f)
    count = np.bincount(e.ravel(), minlength=len(v))[:, None]
    w, much = v, np.full((len(v), 1), .5)
    for k in range(90 if foot is not None else 40):  # plain evening out: it draws in what is thin and pointed
        w = w + much * (np.stack([np.bincount(e[:, 0], w[e[:, 1], c], len(w)) + np.bincount(e[:, 1], w[e[:, 0], c], len(w)) for c in range(3)], 1) / count - w)
        if k == 39 and foot is not None:  # and the foot once more
            much = .5 * ease(-np.linalg.norm(v - foot, axis=1), -.006, -.003)[:, None]
    size = lambda x: np.einsum('ij,ij->', x[f[:, 0]], np.cross(x[f[:, 1]], x[f[:, 2]])) / 6
    area = np.linalg.norm(np.cross(w[f[:, 1]] - w[f[:, 0]], w[f[:, 2]] - w[f[:, 0]]), axis=1).sum() / 2
    w = w + mend.facing(w, f) * (size(v) - size(w)) / area  # as thick as before
    keep(sid, w, f)
    print('ROLES', sid, 'moved by up to', (np.linalg.norm(w - v, axis=1).max() * 1000).round(1), 'mm; bounds', (np.ptp(v, 0) * 1000).round(1), (np.ptp(w, 0) * 1000).round(1))

np.savez_compressed(f'{HERE}/roles.npz', **out)
print('ROLES written', len([k for k in out if k.endswith('|v')]), 'shapes', round(os.path.getsize(f'{HERE}/roles.npz') / 1e3), 'kB')
