"""Step 3 of a body or an organ: one object for every tappable part, painted, and written out for the web.

    tools/blender-run.sh -P models/body/build.py -- models/body/tmp web/body/model.glb models/body/measure.json
    ... --apart     for an organ whose parts come apart: each is painted as shaded by itself; how much darker it is
                    while its neighbours lie against it goes into _near, which the viewer clears as they part
    ... --reach 3   how near something must be to shade a point, in mm (30 when a part is shaded alone)

An organ may name tissues of its own in <first folder>/tissue.json: {name: [sRGB colour, roughness, opacity, image]}.
Tissues with an opacity under 1 throw no shade on others. An image is a file that is laid over the tissue by its u.

Every point is given:
  paint    a shade that multiplies the tissue's colour: how much open space is around it, and whether it lies in a
           crease or on a ridge of the finely sculpted original
  _fibre   on muscles and tendons, which way the fibres run (in glTF axes)
  _tendon  on the same, how far the muscle has become tendon here (0 to 1)
  _near    on organs that come apart, the share of light that is left while everything is in its place (0 to 1)
For an organ, _tendon is how far any tissue has turned into its second kind. The last two come from the step before
where it knows them. Where it does not, they follow rules, not a scan: fibres run the shortest way over the surface to the muscle's far end, and
a muscle turns to tendon where its cross-section has shrunk to a small share of the belly's.
"""
import json, os, re, sys, time
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

TMP, OUT, REPORT, *more = sys.argv[sys.argv.index('--') + 1:]
APART = '--apart' in more
REACH = float(more[more.index('--reach') + 1]) / 1000 if '--reach' in more else .03

t0 = time.time()
say = lambda *a: print(f'BUILD {time.time() - t0:5.1f} s', *a, flush=True)

# Tissue: sRGB colour, roughness. Approximate. Red, blue and violet on vessels are the usual code for oxygen-rich
# blood, oxygen-poor blood, and blood on its way from the gut to the liver; yellow on nerves is a convention too.
TISSUE = {
    'bone': ('#e6dcc4', .55), 'tooth': ('#f0ebdd', .22), 'cartilage': ('#b4c6cb', .42), 'muscle': ('#9c3f35', .42), 'tendon': ('#dccfb6', .4),
    'artery': ('#b8362f', .36), 'vein': ('#3c66a6', .38), 'portal': ('#7b5ea3', .38), 'heart': ('#9d4236', .36),
    'brain': ('#dbb0a4', .46), 'hypothalamus': ('#dbb0a4', .46), 'cerebellum': ('#cf9f92', .46), 'brainstem': ('#e0c9a8', .48), 'nerve': ('#e8cf82', .45), 'sclera': ('#ece7de', .12), 'iris': ('#6a5138', .55), 'pupil': ('#0c0b0c', .08), 'cornea': ('#dfe8ea', .12, .14), 'bursa': ('#d98f84', .2, .3),
    'airway': ('#d9b9a8', .45), 'lung': ('#cf9089', .5), 'tongue': ('#b9625c', .42),
    'liver': ('#833f3f', .3), 'bile': ('#6f7f3a', .34), 'stomach': ('#cf8f7a', .38), 'duodenum': ('#d29a80', .38), 'bowel': ('#d89a84', .38), 'bowel2': ('#c98672', .38), 'colon': ('#b97f62', .42), 'rectum': ('#b3705b', .42),
    'pancreas': ('#d28b76', .42), 'esophagus': ('#c07a68', .42), 'gland': ('#d6ab7e', .46), 'kidney': ('#86382c', .46), 'duct': ('#dcc592', .42), 'bladder': ('#d3a07f', .4), 'adrenal': ('#cf944b', .4),
    'thyroid': ('#7a4232', .4), 'tonsil': ('#d78f88', .34), 'salivary': ('#c98d70', .46), 'ureter': ('#d9ad9c', .36), 'gallbladder': ('#9a91a9', .27), 'ligament': ('#d3dbd8', .28),
    'thymus': ('#d8a99a', .5), 'spleen': ('#642737', .34), 'lymph': ('#8fae72', .46), 'skin': ('#c79d84', .5),
}
if os.path.exists(f'{TMP}/tissue.json'):
    TISSUE.update(json.load(open(f'{TMP}/tissue.json')))
SOFT = {'muscle', 'tendon', 'ligament'}

read = lambda name, kind: np.fromfile(f'{TMP}/{name}.bin', kind)
WAY, UV = read('d2', '<f4').reshape(-1, 3).astype(np.float64), read('u2', '<f4').reshape(-1, 2)
V, N, H, GIVEN, F = read('v2', '<f4').reshape(-1, 3).astype(np.float64), read('n2', '<f4').reshape(-1, 3).astype(np.float64), read('h2', '<f4'), read('t2', '<f4'), read('f2', '<u4').reshape(-1, 3).astype(np.int64)
index = json.load(open(f'{TMP}/simple.json'))
info = json.load(open(f'{TMP}/parts.json'))
slices = {sid: (slice(s['v'][0], sum(s['v'])), slice(s['f'][0], sum(s['f']))) for sid, s in index.items()}
for sid, (a, b) in slices.items():
    F[b] += a.start
parts = {}
for sid, s in index.items():
    parts.setdefault(s['part'], []).append(sid)
group = {pid: 'bursa' if pid.endswith('-bursa') else 'circulatory' if 'copy_of' in p else p['systems'][0] if p['systems'][0] in ('skeletal', 'muscular', 'circulatory', 'nervous', 'skin') else 'organs' for pid, p in info.items()}
part_of = np.empty(len(V), dtype=np.int64)
ids = list(parts)
for i, pid in enumerate(ids):
    for sid in parts[pid]:
        part_of[slices[sid][0]] = i
say(len(parts), 'parts,', len(V), 'points,', len(F), 'triangles')


# ---------------------------------------------------------------- shade: how much open space there is around a point
def surface(name, v, f):
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(v))
    me.vertices.foreach_set('co', v.astype(np.float32).ravel())
    me.loops.add(f.size)
    me.loops.foreach_set('vertex_index', f.astype(np.int32).ravel())
    me.polygons.add(len(f))
    me.polygons.foreach_set('loop_start', np.arange(0, f.size, 3, dtype=np.int32))
    me.update(calc_edges=True)
    return me


scene = bpy.context.scene
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
scene.render.engine = 'CYCLES'
scene.cycles.samples = 160
scene.cycles.device = 'CPU'  # the graphics chip is quicker, but when its memory is full (others are baking too) it hands back black and Blender goes on as if nothing had happened
scene.world = bpy.data.worlds.new('w')
scene.render.bake.target = 'VERTEX_COLORS'


_, first, copy = np.unique(np.column_stack([part_of, V.round(6), N.round(2)]), axis=0, return_index=True, return_inverse=True)  # the copies of a point along the border of two painted pieces are one point and see one light
copy = copy.ravel()


def openness(which, distance, apart=False):
    """For every point of some parts, how much open space it sees within a distance, 0 to 1. `apart` first moves the
    parts out of each other's way, so that each is only ever shaded by itself."""
    pick = np.isin(part_of[first], which)
    renumber = np.cumsum(pick) - 1
    f = copy[F]
    f = renumber[f[pick[f[:, 0]]]]
    v = V[first][pick].copy()
    if apart:
        k = part_of[first][pick]
        v += np.stack([k % 25, k // 25, np.zeros(len(k))], 1) * 2.5
    me = surface('shade', v, f)
    colours = me.color_attributes.new('shade', 'FLOAT_COLOR', 'POINT')
    me.color_attributes.active_color = colours
    me.materials.append(bpy.data.materials.new('shade'))
    ob = bpy.data.objects.new('shade', me)
    scene.collection.objects.link(ob)
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)
    scene.world.light_settings.distance = distance
    bpy.ops.object.bake(type='AO')
    out = np.empty(len(v) * 4, np.float32)
    me.attributes['shade'].data.foreach_get('color', out)
    assert out[::4].max() > .5, 'the light came back black: no point sees open space'
    bpy.data.objects.remove(ob)
    bpy.data.meshes.remove(me)
    full = np.ones(len(first))
    full[pick] = out[::4]
    return full[copy]


alone = openness(range(len(ids)), REACH, apart=True)
say('shaded alone; middle value', np.median(alone).round(3))
together = np.ones(len(V))
for name, reach in () if APART else (('skeletal', .03), ('muscular', .02), ('organs', .02)):
    mine = [i for i, pid in enumerate(ids) if group[pid] == name]
    seen = openness(mine + ([i for i, pid in enumerate(ids) if group[pid] == 'skeletal'] if name == 'muscular' else []), reach)
    pick = np.isin(part_of, mine)
    together[pick] = seen[pick]
    say(f'shaded together: {name}; middle value', np.median(seen[pick]).round(3))
opacity = {name: (list(t) + [1])[2] if len(t) < 3 else t[2] for name, t in TISSUE.items()}
near = None
if APART:
    solid = [i for i, pid in enumerate(ids) if all(opacity[index[s]['material']] == 1 for s in parts[pid])]
    size = float(np.linalg.norm(np.ptp(V, axis=0)))
    scene.cycles.samples = 64
    by_itself = openness(range(len(ids)), size, apart=True).clip(.02)
    near = openness(solid, size)
    for i in set(range(len(ids))) - set(solid):  # what is clear lets light through to the others, but stands in their shade itself
        mine = part_of == i
        near[mine] = openness(solid + [i], size)[mine]
    near = ((near / by_itself - .05) / .95).clip(0, 1)  # what gets a twentieth of the light looks black beside the rest
    near, f = near[first], copy[F]
    a, b = np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0).T
    for _ in range(4):  # the light is measured point by point, with some grain: even it out between neighbors, but not across the edge of a shadow
        w = np.exp(-((near[a] - near[b]) / .15) ** 2)
        near = (near + np.bincount(a, w * near[b], len(first)) + np.bincount(b, w * near[a], len(first))) / (1 + np.bincount(a, w, len(first)) + np.bincount(b, w, len(first)))
    near = near[copy]
    say('shaded while together; middle value', np.median(near).round(3))
smooth = lambda x, a, b: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
# A part that lies deep, covered all over by its neighbours, would come out black, though one sees it only once the
# neighbours are gone. The more of it is covered, the more its own shading counts instead.
shade = np.empty(len(V))
for i, pid in enumerate(ids):
    p = part_of == i
    bare = 0 if APART or pid == 'trachea' else smooth((together[p] > .35).mean(), .2, .6)  # the windpipe stands free in the neck, and all of it should look alike
    shade[p] = np.minimum(alone[p], 1) * (1 - bare) + np.minimum(together[p], alone[p]) * bare
crease = np.empty(len(V))
for i, pid in enumerate(ids):
    p = part_of == i
    crease[p] = H[p] / max(np.percentile(abs(H[p]), 95), .02) * (1.8 if pid == 'cerebellum' else 1)  # its fine leaves should show from afar
grey = (.34 + .66 * shade) * (1 - .3 * np.clip(crease, 0, 1.8) + .1 * np.clip(-crease, 0, 1))
paint = np.stack([grey ** .92, grey ** 1.06, grey ** 1.1, np.ones(len(V))], 1).clip(0, 1)  # shadows in tissue are warm
say('painted')


# ---------------------------------------------------------------- fibres
RANK = ((r'clavicle|scapula|hip-bone|mandible', 1), (r'humerus|femur', 2), (r'radius|ulna|tibia|fibula|patella', 3), (r'metacarpal|metatarsal', 5), (r'phalanx|sesamoid', 6),
        (r'calcaneus|talus|cuboid|navicular|cuneiform|scaphoid|lunate|triquetral|pisiform|trapezi|trapezoid|capitate|hamate', 4))
rank_of = {pid: next((r for pattern, r in RANK if re.search(pattern, pid)), 0) for pid in ids if group[pid] == 'skeletal'}
bones = np.isin(part_of, [i for i, pid in enumerate(ids) if pid in rank_of])
bone_f = F[bones[F[:, 0]]]
skeleton = BVHTree.FromPolygons(V.tolist(), bone_f.tolist(), all_triangles=True) if len(bone_f) else None
bone_rank = np.array([rank_of.get(pid, 0) for pid in ids])[part_of[bone_f[:, 0]]]


def solve(times, b, weight, start=None):
    """Conjugate gradients: x with times(x) = b."""
    x = np.zeros_like(b) if start is None else start
    r = b - times(x)
    z = r / weight
    d, rz, goal = z, (r * z).sum(), 1e-10 * np.sqrt((b * b).sum())
    for _ in range(1500):
        q = times(d)
        a = rz / max((d * q).sum(), 1e-300)
        x = x + a * d
        r = r - a * q
        if np.sqrt((r * r).sum()) < goal:
            break
        z = r / weight
        rz, was = (r * z).sum(), rz
        d = z + rz / was * d
    return x


RING = re.compile('orbicularis')  # muscles that run round an opening


def round_and_round(v, n, middle):
    """The way the fibres run in a ring: at right angles to the line from its middle."""
    d = np.cross(np.linalg.svd(v - v.mean(0), full_matrices=False)[2][2], v - middle)
    d -= n * np.einsum('ij,ij->i', d, n)[:, None]
    return d / np.linalg.norm(d, axis=1, keepdims=True).clip(1e-12)


def shells(n, f):
    """Which connected piece each point belongs to."""
    label = np.arange(n)
    while True:
        low = label[f].min(1)
        new = label.copy()
        np.minimum.at(new, f.ravel(), np.repeat(low, 3))
        new = new[new]
        if (new == label).all():
            return np.unique(label, return_inverse=True)[1].ravel()
        label = new


def fibres(v, f, n):
    """The way the fibres run at each point of one connected piece, and how far it has become tendon there."""
    count = len(v)
    near = [skeleton and skeleton.find_nearest(Vector(p), .005)[2] for p in v]
    rank = np.array([-1 if h is None else bone_rank[h] for h in near])
    middle = v.mean(0)
    axis = np.linalg.svd(v - middle, full_matrices=False)[2][0]
    along = (v - middle) @ axis
    touching = rank[rank >= 0]
    if len(touching) and touching.max() > touching.min():  # it ends on the bone farther out along the limb
        origin = v[rank == touching.min()].mean(0)
        far = np.linalg.norm(v - origin, axis=1)
        end = (rank == touching.max()) & (far > .75 * far[rank == touching.max()].max())
    else:
        if v[along.argmax()][2] > v[along.argmin()][2]:
            along = -along
        end = along > along.max() - .05 * np.ptp(along)
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    cross = np.cross(b - a, c - a)
    twice = np.linalg.norm(cross, axis=1).clip(1e-14)
    up = cross / twice[:, None]
    mass = np.bincount(f.ravel(), weights=np.repeat(twice / 6, 3), minlength=count).clip(1e-14)
    pairs, weights = [], []
    for i in range(3):
        o, p, q = v[f[:, i]], f[:, (i + 1) % 3], f[:, (i + 2) % 3]
        pairs.append(np.stack([p, q], 1))
        weights.append((np.einsum('ij,ij->i', v[p] - o, v[q] - o) / twice / 2).clip(1e-3, 50))
    e, w = np.concatenate(pairs), np.concatenate(weights)
    sum_at = lambda i, x: np.bincount(i, weights=x, minlength=count)
    pull = lambda x: (lambda d: sum_at(e[:, 0], d) - sum_at(e[:, 1], d))(w * (x[e[:, 0]] - x[e[:, 1]]))
    diagonal = sum_at(e[:, 0], w) + sum_at(e[:, 1], w)
    # Distance over the surface by the heat method (Crane and others, 2013): let warmth spread from the end for a
    # while, go straight uphill, and add up the way.
    t = (.12 * np.linalg.norm(np.ptp(v, axis=0))) ** 2
    heat = solve(lambda x: mass * x + t * pull(x), mass * end, mass + t * diagonal)
    slope = sum(heat[f[:, i]][:, None] * np.cross(up, v[f[:, (i + 2) % 3]] - v[f[:, (i + 1) % 3]]) for i in range(3))
    way = -slope / np.linalg.norm(slope, axis=1, keepdims=True).clip(1e-300)
    spread = np.zeros(count)
    for i in range(3):
        p, q, o = f[:, (i + 1) % 3], f[:, (i + 2) % 3], f[:, i]
        cot_q = np.einsum('ij,ij->i', v[o] - v[q], v[p] - v[q]) / twice
        cot_p = np.einsum('ij,ij->i', v[o] - v[p], v[q] - v[p]) / twice
        spread += np.bincount(o, weights=(cot_q * np.einsum('ij,ij->i', v[p] - v[o], way) + cot_p * np.einsum('ij,ij->i', v[q] - v[o], way)) / 2, minlength=count)
    length = solve(lambda x: pull(x) + 1e-7 * mass / mass.sum() * diagonal.sum() * x, -spread, diagonal)
    length = (length - length.min()) / max(np.ptp(length), 1e-9)
    # Direction at the points: the faces' mean, evened out along the surface.
    d = np.stack([np.bincount(f.ravel(), weights=np.repeat(way[:, k] * twice, 3), minlength=count) for k in range(3)], 1)
    for _ in range(12):
        d = d / np.linalg.norm(d, axis=1, keepdims=True).clip(1e-12)
        d = d + np.stack([sum_at(e[:, 0], d[e[:, 1], k]) + sum_at(e[:, 1], d[e[:, 0], k]) for k in range(3)], 1) / 4
        d -= n * np.einsum('ij,ij->i', d, n)[:, None]
    d /= np.linalg.norm(d, axis=1, keepdims=True).clip(1e-12)
    # Cross-section along the way: thickness times surface, in 24 slices.
    own = BVHTree.FromPolygons(v.tolist(), f.tolist(), all_triangles=True)
    thick = np.array([own.ray_cast(Vector(p - m * 2e-5), Vector(-m), .2)[3] or 0 for p, m in zip(v, n)])
    slot = np.clip((length * 24).astype(int), 0, 23)
    section = np.bincount(slot, weights=mass * thick, minlength=24)
    section = np.convolve(np.pad(section, 1, 'edge'), [.25, .5, .25], 'valid')
    share = np.interp(length * 24, np.arange(24) + .5, section / max(section.max(), 1e-18))
    return d, 1 - smooth(share, .07, .3), length


direction, tendon = np.zeros((len(V), 3)), np.zeros(len(V))
soft = [sid for sid, s in index.items() if s['material'] in SOFT]
for sid in soft:
    a, b = slices[sid]
    v, f, n = V[a], F[b] - a.start, N[a]
    piece = shells(len(v), f)
    for k in range(piece.max() + 1):
        mine = np.flatnonzero(piece == k)
        if len(mine) < 8:
            direction[a.start + mine] = (0, 0, 1)
            continue
        renumber = np.zeros(len(v), np.int64)
        renumber[mine] = np.arange(len(mine))
        d, share, _ = fibres(v[mine], renumber[f[piece[f[:, 0]] == k]], n[mine])
        direction[a.start + mine] = round_and_round(v[mine], n[mine], v[mine].mean(0) * (0 if 'oris' in sid else 1, 1, 1)) if RING.search(index[sid]['part']) else d
        tendon[a.start + mine] = 1 if index[sid]['material'] in ('tendon', 'ligament') else share
tendon = np.select([GIVEN >= 2, GIVEN >= 0, GIVEN <= -2], [np.maximum(tendon, GIVEN - 2), GIVEN, np.minimum(tendon, -2 - GIVEN)], tendon)  # where the step before says itself what is tendon: this much, at least (2 more) or at most (from -2 down)
known = np.linalg.norm(WAY, axis=1) > .5
direction[known] = WAY[known]
say('fibres laid in', len(soft), 'shapes, given at', known.sum(), 'points')


# ---------------------------------------------------------------- the objects
def linear(h):
    c = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return [v / 12.92 if v <= .04045 else ((v + .055) / 1.055) ** 2.4 for v in c]


def material(name):
    m = bpy.data.materials.get(name)
    if not m:
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        b = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
        colour, rough, _, image = (*TISSUE[name], *(1, None)[len(TISSUE[name]) - 2:])
        b.inputs['Base Color'].default_value = (*linear(colour), 1)
        b.inputs['Roughness'].default_value = rough
        b.inputs['Metallic'].default_value = 0
        b.inputs['Alpha'].default_value = opacity[name]
        if image:
            tex = m.node_tree.nodes.new('ShaderNodeTexImage')
            tex.image = bpy.data.images.load(image)
            m.node_tree.links.new(tex.outputs['Color'], b.inputs['Base Color'])
        m.use_backface_culling = False
    return m


def lit(v, f, n, least):
    """The way the surface faces at each corner of each triangle: that of its point, unless the triangle stands so askew to
    it (their product below `least`) that it would be lit from the wrong side, as in a narrow fold or at the edge of a
    sheet. There the triangles at the point that face about the same way as this one say it together."""
    way = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    flat = way / np.linalg.norm(way, axis=1, keepdims=True).clip(1e-15)
    corner = n[f]
    askew = np.argwhere(np.einsum('tcx,tx->tc', corner, flat) < least)
    order = np.argsort(f.ravel(), kind='stable')
    start = np.searchsorted(f.ravel()[order], np.arange(len(v) + 1))
    for t, c in askew:
        slot = order[start[f[t, c]]:start[f[t, c] + 1]]
        near = flat[slot // 3] @ flat[t] > .5
        total = way[slot[near] // 3].sum(0)
        if (size := np.linalg.norm(total)) > 1e-12:
            corner.reshape(-1, 3)[slot[near]] = total / size  # for all of them, or a line would show between the askew one and its neighbours
    return corner.reshape(-1, 3)


def turned(v, f, n, least):
    """Thinning leaves needles a hundredth as high as they are long. Where one stands askew to its points (see lit) it
    shows as a sliver, light or dark: the edge it shares with a neighbor is turned, if both then face as their points do."""
    f, unit = f.copy(), lambda a: a / max(np.linalg.norm(a), 1e-15)
    fit = lambda t: (n[list(t)] @ unit(np.cross(v[t[1]] - v[t[0]], v[t[2]] - v[t[0]]))).min()
    for _ in range(4):
        at = {(a, b): i for i, t in enumerate(f.tolist()) for a, b in zip(t, t[1:] + t[:1])}
        way = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        way /= np.linalg.norm(way, axis=1, keepdims=True).clip(1e-15)
        touched = set()
        for i in np.flatnonzero((np.einsum('tcx,tx->tc', n[f], way) < least).any(1)):
            best = None
            for k in range(3):
                a, b, c = np.roll(f[i], -k).tolist()
                j = at.get((b, a))
                if j is None or {i, j} & touched:
                    continue
                d = next(x for x in f[j].tolist() if x not in (a, b))
                if d == c or (c, d) in at or (d, c) in at:
                    continue
                new = (a, d, c), (d, b, c)
                much = min(map(fit, new))
                if much > max(min(fit(f[i]), fit(f[j])), least) and (best is None or much > best[0]):
                    best = much, j, new
            if best:
                f[i], f[best[1]] = best[2]
                touched |= {i, best[1]}
        if not touched:
            break
    return f


col = bpy.data.collections.new('Body')
scene.collection.children.link(col)
report = {'parts': {}}
for i, pid in enumerate(ids):
    sids = parts[pid]
    mats = list(dict.fromkeys(index[s]['material'] for s in sids))
    pick = np.concatenate([np.arange(slices[s][0].start, slices[s][0].stop) for s in sids])
    f = np.concatenate([F[slices[s][1]] for s in sids])
    renumber = np.zeros(pick.max() + 1 - pick.min(), np.int64)
    renumber[pick - pick.min()] = np.arange(len(pick))
    f = renumber[f - pick.min()]
    if pid == 'skin':
        f = turned(V[pick], f, N[pick], .2)
    me = surface(pid, V[pick], f)
    for m in mats:
        me.materials.append(material(m))
    if len(mats) > 1:
        me.polygons.foreach_set('material_index', np.concatenate([np.full(index[s]['f'][1], mats.index(index[s]['material']), np.int32) for s in sids]))
    me.shade_smooth()
    # (the rim of the lumbar fascia took the way of its hidden face and glared white, so it is held to a stricter limit)
    me.normals_split_custom_set(lit(V[pick], f, N[pick], .5 if pid == 'thoracolumbar-fascia' else 0 if SOFT & set(mats) else .2).tolist())
    colours = me.color_attributes.new('paint', 'FLOAT_COLOR', 'POINT')
    colours.data.foreach_set('color', paint[pick].astype(np.float32).ravel())
    me.color_attributes.active_color = colours
    if SOFT & set(mats) or known[pick].any():
        d = direction[pick]
        me.attributes.new('_fibre', 'FLOAT_VECTOR', 'POINT').data.foreach_set('vector', np.stack([d[:, 0], d[:, 2], -d[:, 1]], 1).astype(np.float32).ravel())
        me.attributes.new('_tendon', 'FLOAT', 'POINT').data.foreach_set('value', tendon[pick].astype(np.float32))
    if near is not None:
        me.attributes.new('_near', 'FLOAT', 'POINT').data.foreach_set('value', near[pick].astype(np.float32))
    if any(len(TISSUE[m]) > 3 for m in mats):
        corner = np.empty(len(me.loops), np.int32)
        me.loops.foreach_get('vertex_index', corner)
        me.uv_layers.new(name='UVMap').data.foreach_set('uv', UV[pick][corner].ravel())
    ob = bpy.data.objects.new(pid, me)
    ob['part'] = pid
    col.objects.link(ob)
    lo, hi = V[pick].min(0) * 1000, V[pick].max(0) * 1000
    longest = np.ptp((V[pick] - V[pick].mean(0)) @ np.linalg.svd(np.cov(V[pick].T))[0], axis=0) * 1000
    report['parts'][pid] = {'triangles': len(f), 'min_mm': lo.round(1).tolist(), 'max_mm': hi.round(1).tolist(), 'size_mm': (hi - lo).round(1).tolist(), 'length_mm': round(float(longest.max()), 1)}
report['triangles'] = len(F)
say('objects made')

os.makedirs(os.path.dirname(OUT) or '.', exist_ok=True)
bpy.ops.export_scene.gltf(
    filepath=OUT, export_format='GLB', collection='Body', use_visible=True, export_apply=False, export_yup=True, export_extras=True,
    export_cameras=False, export_lights=False, export_texcoords=True, export_image_format='JPEG', export_jpeg_quality=88, export_normals=True, export_tangents=False, export_attributes=True, export_vertex_color='ACTIVE',
    export_materials='EXPORT', export_animations=False, export_morph=False, export_skins=False,
    export_draco_mesh_compression_enable=True, export_draco_mesh_compression_level=6, export_draco_position_quantization=int(os.environ.get('POINT_BITS', 14 if APART else 12)), export_draco_normal_quantization=int(os.environ.get('NORMAL_BITS', 8)),
    export_draco_color_quantization=6, export_draco_generic_quantization=6,
    export_copyright=json.load(open(f'{TMP}/credit.json')) if os.path.exists(f'{TMP}/credit.json') else 'Shapes: BodyParts3D, (c) The Database Center for Life Science licensed under CC Attribution 4.0 International; joined, thinned and painted',
)
json.dump(report, open(REPORT, 'w'), indent=1)
say(f'written: {len(ids)} objects, {len(F)} triangles, {os.path.getsize(OUT) / 1e6:.2f} MB')
