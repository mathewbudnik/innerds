"""Step 1 of the body: weld every shape that is used, note for each point which way its finely sculpted surface faces
there and how hollow it is, mend what does not fit together in the source (mend.py), and make the skin a neutral figure. The pieces modelled for this body because the source
lacks them (PIECES below) join here. Writes arrays for step 2 (simplify.mjs).

    tools/blender-run.sh -P models/body/prepare.py -- models/body/tmp
"""
import json, os, re, sys
import bmesh, bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

ROOT = os.getcwd()
OUT = os.path.join(ROOT, sys.argv[sys.argv.index('--') + 1])
sys.path[:0] = [f'{ROOT}/tools', f'{ROOT}/models/body', f'{ROOT}/models/body/last-mends/muscles', f'{ROOT}/models/body/last-mends/roles']
import bp3d, parts as P  # noqa: E402
from arrays import Arrays, meshes, weld, without_crumbs  # noqa: E402
import mend, mends, tints as tissues  # noqa: E402

made, left_out, forgotten = P.parts()
assert not forgotten, [e['name'] for e in forgotten]

# A piece holds <piece>.glb with parts.json (new parts, or additions to parts there are) and, where it bends, moves or
# lengthens shapes there are, reshaped.npz: '<key>|v' in metres and '<key>|f' for each, the key being the source's shape id,
# or '<piece>:<part id>' for an object of an earlier piece ('<key>|t' may bring its share of tendon). No triangles: the shape is taken out.
PIECES = ['nerves', 'nerve-net', 'organs', 'muscles', 'head-vessels', 'pelvis-vessels', 'rib-cartilages', 'joints-lower', 'joints-upper', 'muscle-mends', 'vessel-mends', 'belly', 'head-mends']
PIECES = [p for p in PIECES if p not in os.environ.get('WITHOUT', '').split() and os.path.exists(f'{ROOT}/models/body/{p}/parts.json')]
reshaped, tints = {}, {}
for folder in PIECES:
    if os.path.exists(f'{ROOT}/models/body/{folder}/reshaped.npz'):
        d = np.load(f'{ROOT}/models/body/{folder}/reshaped.npz')
        for key in sorted({k.split('|')[0] for k in d.files}):
            assert key not in reshaped, ('two pieces reshape', key)
            reshaped[key] = d[key + '|v'], d[key + '|f']
            if key + '|t' in d.files:
                tints[key] = d[key + '|t']
        print('PIECE', folder, 'reshapes', len({k.split('|')[0] for k in d.files}), 'shapes')
for name in ('roles', 'cheek'):  # ears, masseters and nose; zygomatic muscles and parotid glands: made better after the pieces (roles.py and cheek.py there)
    d = np.load(f'{ROOT}/models/body/last-mends/roles/{name}.npz')
    reshaped.update({k[:-2]: (d[k], d[k[:-1] + 'f']) for k in d.files if k.endswith('|v')})
    tints.update({k[:-2]: d[k] for k in d.files if k.endswith('|t')})
skin_ears = reshaped.pop('skin-ears')  # the skin of the source has no ears
gone = {key for key, (_, f) in reshaped.items() if not len(f)}
reshaped = {key: made_new for key, made_new in reshaped.items() if key not in gone}


def neutral(v, f):
    """The skin as a shop-window figure: the points over the outer sex organs are drawn smooth, like a film across the gap."""
    organs = np.concatenate([bp3d.arrays(bp3d.search(p))[0] for p in (r'testis$|epididymis$', r'^glans penis$', r'corpus (?:cavernosum|spongiosum)')])
    organs = organs[organs[:, 1] < -.13]  # what lies in front of the body, not the roots inside it
    tree = KDTree(len(organs))
    for i, p in enumerate(organs):
        tree.insert(p, i)
    tree.balance()
    box = np.flatnonzero((abs(v[:, 0]) < .09) & (v[:, 2] > .62) & (v[:, 2] < .88) & (v[:, 1] < -.05))
    region = np.zeros(len(v), bool)
    region[[i for i in box if tree.find(v[i])[2] < .017]] = True
    edges = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    for _ in range(6):  # a margin, so that the seam lies on plain skin
        touching = edges[region[edges[:, 0]] | region[edges[:, 1]]]
        region[touching.ravel()] = True
    e = edges[region[edges[:, 0]]]
    count = np.bincount(e[:, 0], minlength=len(v))[:, None].clip(1)
    v = v.copy()
    for _ in range(6000):
        total = np.stack([np.bincount(e[:, 0], weights=v[e[:, 1], k], minlength=len(v)) for k in range(3)], 1)
        v[region] = (total / count)[region]
    print('SKIN points made neutral:', region.sum())
    # There is a deep fold in the sculpted left thigh, there by mistake, which cuts in behind the nerve. Its front takes the shape of the right thigh.
    # The skin is a shell 2 mm thick: its outer face follows the outer face there and its inner face the inner one, or the inside would show through.
    mirrored = BVHTree.FromPolygons((v * (-1, 1, 1)).tolist(), f[:, ::-1].tolist())
    outer = mend.facing(v, f)[:, 1] < 0
    front = np.flatnonzero((v[:, 0] > .015) & (v[:, 0] < .13) & (v[:, 2] > .43) & (v[:, 2] < .72) & (v[:, 1] < -.07))
    ease = lambda x, a, b: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
    share = ease(v[front, 2], .43, .48) * ease(-v[front, 2], -.72, -.67) * ease(-v[front, 1], .07, .11) * ease(v[front, 0], .015, .03) * ease(-v[front, 0], -.13, -.115)
    most = 0
    for i, much in zip(front, share):
        if much > 0:
            at, facing, *_ = mirrored.ray_cast((v[i, 0], -.4, v[i, 2]), (0, 1, 0), .5)
            while at is not None and (facing.y < 0) != outer[i]:
                at, facing, *_ = mirrored.ray_cast(at + Vector((0, 1e-6, 0)), (0, 1, 0), .5)
            if at is not None:
                most = max(most, abs(at.y - v[i, 1]) * much)
                v[i, 1] += (at.y - v[i, 1]) * much
    print(f'SKIN left thigh after the right one: {len(front)} points, moved by up to {most * 1000:.1f} mm')
    return v, f


def tendon(ob, count):
    """How far each point of a muscle has become tendon: the red of its colour attribute."""
    if ob['kind'] != 'muscle' or not ob.data.color_attributes:
        return None
    paint = ob.data.color_attributes[0]
    red = np.array([c.color[0] for c in paint.data])
    if paint.domain == 'POINT':
        return red
    corner = np.empty(len(ob.data.loops), np.int32)
    ob.data.loops.foreach_get('vertex_index', corner)
    return np.bincount(corner, weights=red, minlength=count) / np.bincount(corner, minlength=count).clip(1)


def chin(v):
    """The chin muscles end in the skin: their lower ends thin out onto the chin."""
    t = np.clip((1.4385 - v[:, 2]) / .0142, 0, 1)
    z = np.linspace(v[:, 2].min(), v[:, 2].max(), 12)
    rows = [v[np.clip(np.digitize(v[:, 2], z) - 1, 0, 10) == k] for k in range(11)]
    back, middle, wide = (np.interp(v[:, 2], [r[:, 2].mean() for r in rows if len(r)], [of(r) for r in rows if len(r)])
                          for of in (lambda r: r[:, 1].max(), lambda r: (r[:, 0].max() + r[:, 0].min()) / 2, lambda r: np.ptp(r[:, 0]) / 2))
    side = (v[:, 0] - middle) / wide
    return np.stack([middle + (v[:, 0] - middle) * (1 + .12 * np.sin(np.pi * t) - .15 * t ** 3), back + (v[:, 1] - back) * (1 - .8 * t ** 1.5) - .0006 * t, v[:, 2] + .0032 * side ** 2 * t ** 2], 1)


def on_chin(v, f):
    """The twigs of artery and nerve that climb the chin ended in the air, up to 12 mm before it: laid on the bone."""
    share = lambda v: eases(-v[:, 2], -1.446, -1.439) * eases(-v[:, 1], .15, .158) * eases(-abs(v[:, 0]), -.027, -.021)
    me = bpy.data.meshes.new('twigs')
    me.from_pydata(v.tolist(), [], f.tolist())
    bm = bmesh.new()
    bm.from_mesh(me)
    near = share(v) > 0  # more points there first, or a twig could not bend round the chin
    bmesh.ops.subdivide_edges(bm, edges=[e for e in bm.edges if near[[p.index for p in e.verts]].any() and e.calc_length() > .0015], cuts=5)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    bm.verts.index_update()
    v, f = np.array([p.co for p in bm.verts], float), np.array([[p.index for p in t.verts] for t in bm.faces])
    bm.free()
    bpy.data.meshes.remove(me)
    jaw = BVHTree.FromPolygons(*(a.tolist() for a in weld(*bp3d.arrays('FJ3289'))[:2]))
    at = np.flatnonzero(np.min(np.linalg.norm(v[:, None] - v[share(v) > 0][None, ::4], axis=2), 1) < .005)
    for _ in range(6):
        w = np.exp(-(np.linalg.norm(v[at][:, None] - v[at][None], axis=2) / .0015) ** 2)
        w /= w.sum(1, keepdims=True)
        core = w @ v[at]  # about the middle line: all round a twig the same way, so that it stays round
        way = np.array([np.array(jaw.find_nearest(p)[0]) - p for p in core])
        far = np.linalg.norm(way, axis=1, keepdims=True).clip(1e-9)
        v[at] += w @ (way * np.clip(1 - .0009 / far, 0, 1) * share(core)[:, None]) * .7
    return v, f


PLATE = [(252, 75), (285, 62), (322, 60), (360, 64), (390, 80), (397, 105), (385, 128), (400, 133), (430, 132), (462, 150), (490, 185), (508, 230), (515, 275), (505, 310), (480, 325), (455, 312), (435, 285), (420, 255),
         (405, 225), (385, 200), (365, 185), (352, 180), (335, 185), (318, 195), (300, 200), (285, 205), (262, 215), (248, 240), (240, 265), (232, 290), (215, 315), (185, 328), (150, 328), (128, 318), (122, 290), (128, 255),
         (145, 215), (170, 170), (200, 140), (225, 128), (245, 125), (240, 100)]  # the central tendon of the diaphragm in figure 391 of Gray's Anatomy, 1918, from below; the muscle fills x 62 to 582, y 35 to 400


def said(pid, v, f):
    """What is known of a muscle's tendon better than by the rule in build.py: 2 to 3, at least (that less 2); -3 to -2, at
    most (that less 2, the sign turned). None: leave it to the rule."""
    ramp = lambda x, a, b: np.clip((x - a) / (b - a), 0, 1)
    if re.search(r'-(extensor-digitorum|extensor-digiti-minimi)$', pid):  # flesh to 4 or 5 cm above the wrist, a little farther on its deep side
        back = .02 * np.clip(.5 + mend.facing(v, f)[:, 1], 0, 1)
        return 2 + ramp(-v[:, 2], -.845 - back, -.805 - back)
    if re.search(r'-(extensor-indicis|extensor-pollicis-longus|palmaris-longus)$', pid):
        return 2 + ramp(-v[:, 2], -.815, -.8)  # beyond the wrist
    if pid.endswith('-extensor-pollicis-brevis'):
        return 2 + ramp(-v[:, 2], -.83, -.815)
    if pid.endswith('-flexor-pollicis-brevis'):  # its tendon holds the outer sesamoid bone of the thumb (Gray 1918, page 461)
        return 2 + ramp(-np.linalg.norm(abs(v * (1, 0, 0)) + v * (0, 1, 1) - (.298, -.152, .7665), axis=1), -.009, -.0055)
    if re.search(r'-(extensor-hallucis-longus|fibularis-tertius|fibularis-brevis)$', pid):
        return 2 + ramp(-v[:, 2], -.035, -.02)  # beyond the ankle
    if re.search(r'-(extensor|flexor)-digitorum-longus$', pid):
        return 2 + ramp(-v[:, 2], -.05, -.035)
    if pid.endswith('-plantaris'):  # a short belly, then a thread of tendon down to the heel
        return 2 + ramp(-v[:, 2], -.33, -.31)
    if re.search(r'-(extensor-hallucis-brevis|flexor-digitorum-brevis)$', pid):  # toward the toes
        return 2 + ramp(-v[:, 1], .125, .14)
    if pid.endswith('-gastrocnemius'):  # flesh, and pale only where it meets the Achilles tendon in a jagged line
        return np.where(v[:, 2] < .33, ramp(-v[:, 2], -.162, -.146), -1)
    if pid.endswith('-gluteus-medius'):
        return -2 - ramp(-v[:, 2], -.9, -.88)
    if pid.endswith('-trapezius'):  # the oval of tendon at the root of the neck, between the two sides
        return ramp(-np.hypot(v[:, 0] / .032, (v[:, 2] - 1.345) / .045), -1.15, -.85)
    if pid.endswith('-platysma'):  # a thin sheet of flesh that has no tendon
        return np.full(len(v), -2.)
    if pid.endswith('-sartorius'):  # a flat tendon from the inner side of the knee down
        return 2 + ramp(-v[:, 2], -.4, -.37)
    if pid in ('outer-intercostal-muscles', 'inner-intercostal-muscles'):
        return np.full(len(v), -2.)
    if pid == 'pharynx':  # its thin lower end is flesh
        return -2 - ramp(v[:, 2], 1.395, 1.42)
    if pid.endswith('-pectoralis-major'):  # flesh up to the breastbone, but for the lowest slip
        return -2 - np.maximum(ramp(abs(v[:, 0]), .1, .13), ramp(-v[:, 2], -1.133, -1.123))
    if pid == 'diaphragm':
        p = np.array(PLATE, float)
        # sideways as in the plate; to the back so that the opening for the vena cava falls where it is in this body
        p = np.stack([-.0005 + .1215 * (p[:, 0] - 322) / 260, np.interp((p[:, 1] - 35) / 365, (0, .39, .79, 1), (-.205, -.118, -.066, -.026))], 1)
        a, b = p, np.roll(p, -1, 0)
        q = v[:, None, :2]
        t = np.clip(((q - a) * (b - a)).sum(2) / ((b - a) ** 2).sum(1), 0, 1)
        far = np.linalg.norm(q - a - t[..., None] * (b - a), axis=2).min(1)
        x, y = v[:, 0, None], v[:, 1, None]
        crossed = ((a[:, 1] > y) != (b[:, 1] > y)) & (x < (b[:, 0] - a[:, 0]) * (y - a[:, 1]) / np.where(b[:, 1] == a[:, 1], 1, b[:, 1] - a[:, 1]) + a[:, 0])
        far = np.where(crossed.sum(1) % 2 == 1, far, -far)
        far = np.where(v[:, 2] > 1.165, np.maximum(far, .023 - np.hypot(v[:, 0] + .0165, v[:, 1] + .115)), far)  # it runs all round the opening for the vena cava
        return 2 + ramp(far, -.004, .003) * (v[:, 2] > 1.09)
    return None


common = set()  # parts whose paint is only that: it has no drawn edge that simplify.mjs would have to keep


def painted(pid, v, f):
    """said(), over the share of tendon that both sides of a paired muscle have in common (paint.py in last-mends/muscles)."""
    t, both = said(pid, v, f), mends.alike(pid, v, f)
    if t is None and both is not None:
        common.add(pid)
    if t is None or both is None:
        return both if t is None else t
    return np.select([t >= 2, t <= -2, t >= 0], [np.maximum(both, t - 2), np.minimum(both, -2 - t), t], both)


# Organs the source has in pieces that show as cracks, torn joints or a slit down the middle: grid step, clefts filled up to
# this width, and where (mend.py).
ONE = {'brain-stem': (.0004, .0012), 'optic-nerves': (.0003, .0008), 'cerebellum': (.0003, .002, lambda x, y, z: abs(x + .001) < .0014),
       'liver': (.001, .012, lambda x, y, z: ~((abs(x - .006) < .01) & (y > -.15) & (z < 1.165)))}  # but not the cleft beside the caudate lobe
# Great vessels the source has in coarse lengths that end inside one another, with a collar at every joint: made to run on (mend.py).
GROIN = {'gap': .009, 'where': lambda x, y, z: (abs(z - .806) < .012) & (abs(x) > .025)}  # the vein from the thigh ends short of the one in the pelvis
SCIATIC = {'step': .0004, 'gap': .011, 'where': lambda x, y, z: abs(z - .468) < .012, 'rounds': 12}  # above the knee, where it forks
TRUNKS = [('FJ3411 FJ3413 FJ3427 FJ3417 FJ3479 FJ3579 FJ3483 FJ3564 FJ2216 FJ2268 FJ2219 FJ2271', {}), ('FJ2143 FJ2170 FJ2074 FJ2086 pelvis-vessels:left-iliac-arteries:3 pelvis-vessels:right-iliac-arteries:9 FJ2065 FJ2087 FJ2093 FJ2130 FJ2172 FJ2197', {}), ('FJ2924 FJ2966 FJ3019 FJ2973', {}),
          ('FJ3645 FJ3482 FJ3583 FJ3486 FJ3587 FJ3485 FJ3585 FJ2217 FJ2269 FJ2218 FJ2313 FJ2270 FJ2341', {}), ('FJ2220 FJ2228', {}), ('FJ2272 FJ2280', {}), ('FJ3577 FJ3578', {'step': .0003}),
          ('FJ3078 FJ3081 FJ3117 FJ3095 FJ3076 FJ3594', {}), ('FJ3079 FJ3123 FJ3096', {'step': .0004}),
          ('FJ1760 FJ1768 FJ1780 FJ1808 FJ1815 FJ1828 FJ1796', {'step': .0004, 'gap': .001, 'rounds': 12, 'reach': .002, 'near': .002}),  # the hypothalamus with the pituitary gland on its stalk
          ('FJ3441 FJ3659 FJ3477 FJ3465 FJ3566 FJ3484 FJ3568 FJ2102 FJ2144 FJ2117 FJ2171 FJ3469 FJ3470 FJ3471 FJ3522 FJ3523 FJ3524 FJ3531 FJ3570 FJ3571 FJ3572 FJ3607 FJ3608 FJ3609 FJ3616 FJ2118 FJ2183 FJ2187 FJ2173 FJ2193 FJ2200', GROIN),
          ('nerves:left-sciatic-nerve:22 nerves:left-tibial-nerve:26 nerves:left-common-fibular-nerve:6', SCIATIC), ('nerves:right-sciatic-nerve:51 nerves:right-tibial-nerve:55 nerves:right-common-fibular-nerve:35', SCIATIC)]
HELD = {sid: None for sids, _ in TRUNKS for sid in sids.split() if ':' in sid}  # those of them that come from a piece


def lung_root(low):  # on the side of the heart, where the airways and vessels of this body enter; the veins reach lowest
    return lambda p, facing: facing.x * (-1 if p[0] > 0 else 1) >= .35 and abs(p[0]) < .045 and -.112 < p[1] < -.068 and low < p[2] < 1.305


# Deep parts that come through the part above them as chips (tools/poke.py finds them), and what must cover them
TUCKED = {'outer-intercostal-muscles': ['left-external-oblique', 'right-external-oblique'], 'left-hip-bone': ['left-external-oblique'], 'right-hip-bone': ['right-external-oblique'], 'mandible': ['left-platysma', 'right-platysma'],
          'left-splenius': ['left-trapezius'], 'right-splenius': ['right-trapezius']}
# Great vessels in the systems whose own vessels hang on them: a second part with only the length that is needed there, cut
# like a vessel in an anatomy book. id: (of which part, the cuts (axis, where, which side falls away), systems)
COPIES = {
    'aorta-of-the-belly': ('aorta', [(2, .96, -1), (2, 1.115, 1)], ['digestive', 'urinary']), 'vena-cava-of-the-kidneys': ('inferior-vena-cava', [(2, .962, -1), (2, 1.115, 1)], ['urinary']),
    'vena-cava-of-the-liver': ('inferior-vena-cava', [(2, .962, -1), (2, 1.187, 1)], ['digestive']),
    'aorta-of-the-testes': ('aorta', [(2, .96, -1), (2, 1.06, 1)], ['reproductive']), 'vena-cava-of-the-testes': ('inferior-vena-cava', [(2, .962, -1), (2, 1.06, 1)], ['reproductive']),
    'aorta-of-the-chest': ('aorta', [(2, 1.2, -1), (2, 1.281, 1), (1, -.1, 1)], ['respiratory']), 'vena-cava-of-the-chest': ('superior-vena-cava', [(2, 1.3, 1)], ['respiratory'])}
eases = lambda x, a, b: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
moved = lambda way, much: lambda v, f: (v + np.outer(much(*v.T), way), f)
evened = lambda at, reach: lambda v, f: (mend.calmed(v, f, 40, eases(-np.linalg.norm(v - at, axis=1), -reach, 0)), f)


def slimmer(v, f):
    """The left renal artery, which leaves the aorta as wide as a box, about its own middle line."""
    r = mend.rounded(v, f)
    middle, at = mend.middles(*r)[0], np.linspace(v[:, 0].min(), v[:, 0].max(), 15)
    y, z = (np.interp(v[:, 0], at, [middle[abs(r[0][:, 0] - x) < .004, k].mean() for x in at]) for k in (1, 2))
    t = eases(-v[:, 0], -.036, -.031)
    return np.stack([v[:, 0], y + (v[:, 1] - y) * (1 - .3 * t), z + (v[:, 2] - z) * (1 - .15 * t)], 1), f


KIDNEY = lambda v, f: (lambda r: (mend.calmed(*r, 30), r[1]))(mend.rounded(v, f))  # coarse in the source: its corners showed in the outline and tore the shine
# Single shapes that miss what they run into, stand out of it by a hair, or have a pocket
AMENDED = {
    'FJ3477': moved((0, .008, 0), lambda x, y, z: eases(-x, -.002, .014)),  # the left renal vein: into the side of the vena cava, not along its front
    'FJ3476': slimmer, 'FJ3145': KIDNEY, 'FJ3147': KIDNEY,
    'FJ2103': moved((0, .0006, 0), lambda x, y, z: eases(z, .775, .785)), 'FJ3580': moved((0, .0005, 0), lambda x, y, z: eases(z, 1.083, 1.085)),
    **{sid: moved((0, -.001, 0), lambda x, y, z: eases(-x, -.052, -.047) * eases(z, 1.218, 1.223) * eases(-z, -1.24, -1.235)) for sid in ('FJ2950', 'FJ2955')},
    'FJ2455': lambda v, f: mends.squared(v, f, (-.0854, -.0652, 1.1749), (-.68, -.2, -.7)),  # cut short where it is still a round tube inside the lung
    'FJ1896': lambda v, f: mends.flush(v, f, whole('FJ1895'), lambda x, y, z: x < -.044),  # the ducts end in the head of the pancreas, not as pegs on it
    'FJ3005': lambda v, f: mend.docked(v, f, (-.1092, -.0544, 1.146), .0055),
    'FJ1437': evened((-.0577, -.08, .169), .018), 'FJ1437M': evened((.0577, -.08, .169), .018)}
FORKS = 'FJ3476 FJ3473 FJ3458 FJ3462 FJ3463 FJ3576 FJ3575 FJ3558 FJ3559 FJ3560'.split()  # the renal arteries as far as they fork
HALVES = {'orbicularis-oris': 'Orbicularis oris, {} half', 'epicranial-aponeurosis': 'Epicranial aponeurosis, {} half'}
body = Arrays()
listed = {pid: {'name': p['name'], 'systems': p['systems']} for pid, p in made.items()}
replaced = set()  # parts of the source that a piece does better
dropped = set(gone)  # single shapes of the source that a piece stands for, in parts it only completes, or that it takes out
lobes = []
fascia = None
for folder in PIECES:
    own = {p['id']: p for p in json.load(open(f'{ROOT}/models/body/{folder}/parts.json'))}
    count = 0
    for ob, v, f in meshes(f'{ROOT}/models/body/{folder}/{folder}.glb'):
        pid = ob['part']
        assert pid in own, (folder, pid)
        kind = 'bursa' if pid.endswith('-bursa') else ob['kind']  # clear, so that the bone behind it can be seen and tapped
        if f'{folder}:{pid}' in gone:
            continue
        if f'{folder}:{pid}' in reshaped:
            v, f, t = weld(*reshaped.pop(f'{folder}:{pid}'), tints.get(f'{folder}:{pid}'))
        else:
            v, f, t = weld(v, f, tendon(ob, len(v)))
        t = painted(pid, v, f) if t is None else t
        if pid.endswith(('-facial-artery', '-trigeminal-nerve')):
            v, f = on_chin(v, f)
        if pid.endswith('-mentalis'):
            v, f = mend.rounded(v, f)
            v, t = mend.calmed(chin(v), f, 6), None
        if pid in HALVES:  # it crosses the midline: the opening view shows the muscles of one side only
            for side, k in (('left', 1), ('right', -1)):
                *share, n = mend.half(v, f, t, k)
                body.add(f'{folder}:{side}-{pid}', f'{side}-{pid}', ob['kind'], *share, normal=n)
                listed[f'{side}-{pid}'] = {'name': HALVES[pid].format(side), 'systems': own[pid]['systems'], 'from': folder, 'half_of': pid}
            count += 1
            continue
        if pid == 'thoracolumbar-fascia':  # held back: it is laid over the finished muscles at the end
            fascia = f'{folder}:{pid}:{count}', ob['kind'], v, f, t
        elif f'{folder}:{pid}:{count}' in HELD:
            HELD[f'{folder}:{pid}:{count}'] = pid, ob['kind'], v, f
        else:
            if folder == 'joints-upper' and ob['kind'] != 'bone' and t is None:  # flat bands with square edges: shaded round the edge, it turns into a saw when thinned
                v, f = mend.creased(v, f, 50)
            body.add(f'{folder}:{pid}:{count}', pid, kind, v, f, t)
        if pid.endswith('-lobe'):
            lobes.append(BVHTree.FromPolygons(v.tolist(), f.tolist()))
        if pid in made and 'in_place_of' in own[pid]:  # a part of the source, only completed: the rest of it stays
            assert set(own[pid]['in_place_of']) <= {s for s, _ in made[pid]['shapes']} | P.DOUBLE, (pid, own[pid]['in_place_of'])
            dropped.update(own[pid]['in_place_of'])
            listed[pid].setdefault('completed_by', []).append(folder)
        else:
            if pid in made:
                replaced.add(pid)
            listed[pid] = {**{k: own[pid][k] for k in ('name', 'systems')}, 'from': folder}
        count += 1
    print('PIECE', folder, count, 'objects,', len(own), 'parts; in place of', sorted(replaced | dropped) or 'nothing')
poking = cut = 0
without = []
asked = set()


def whole(sid):
    asked.add(sid)
    v, f = without_crumbs(*weld(*reshaped.get(sid) or bp3d.arrays(sid)))
    return AMENDED[sid](v, f) if sid in AMENDED else (v, f)


trees = lambda *pids: [BVHTree.FromPolygons(*(a.tolist() for a in whole(sid))) for pid in pids for sid, _ in made[pid]['shapes'] if sid not in dropped]
shown = {sid for pid, p in made.items() if pid not in replaced for sid, _ in p['shapes'] if sid not in dropped}
of = {sid: pid for pid, p in made.items() for sid, _ in p['shapes']}
trunk = {}  # part: its share of the vessel that runs on through it
for sids, how in TRUNKS:
    sids = [sid for sid in sids.split() if sid in shown or sid in HELD]
    own = [HELD[sid][2:] if sid in HELD else whole(sid) for sid in sids]
    if 'FJ3484' in sids:  # at the left groin this vein comes down 5 mm in front of the one it runs on into
        v = own[sids.index('FJ3484')][0]
        t = np.clip((.832 - v[:, 2]) / .025, 0, 1)
        v[:, 1] += .005 * t * t * (3 - 2 * t)
    if how is SCIATIC:  # a tube of seven sides, whose corners would stand out of the round nerve
        own[0] = own[0][0] - .0004 * mend.facing(*own[0]), own[0][1]
    shares = mend.run_on(own, [HELD[sid][0] if sid in HELD else of[sid] for sid in sids], **how)
    assert not set(shares) & set(trunk), ('in two runs', set(shares) & set(trunk))
    trunk.update(shares)
    shown -= set(sids)
assert all(HELD.values()), ('no longer the name of a shape', [sid for sid, held in HELD.items() if not held])
for sid, held in HELD.items():
    v, f, rim, n = trunk.pop(held[0])
    body.add(sid, *held[:2], v, f, rim / 2 - 1, normal=n)
print('RUN ON through', len(trunk), 'parts: great vessels')
jaw = {}
for pid in ('left-maxilla', 'right-maxilla'):  # under the nose the source has a crater on one side and a slit on the other, down to the roots of the teeth
    v, f = mend.joined([mend.rounded(*whole(made[pid]['shapes'][0][0]))], .0004, .012, lambda x, y, z: (y < -.158) & (z > 1.4655) & (z < 1.4885) & (abs(x) < .026) & (abs(x) > .0025))
    jaw[pid] = mend.calmed(v, f, 25), f
for pid, p in made.items():
    if pid in replaced:
        continue
    shapes = [(sid, material) for sid, material in p['shapes'] if sid in shown]
    if pid in trunk:
        v, f, rim, n = trunk[pid]
        body.add(f'{pid}:trunk', pid, p['material'], v, f, rim / 2 - 1, normal=n)  # simplify.mjs leaves a rim as it is, so that the next part fits to it
        for copy, (own, cuts, systems) in COPIES.items():
            if own == pid:
                beside = mends.beside(v, f, trunk['pulmonary-trunk'][:2]) if copy == 'aorta-of-the-chest' else v
                a, b, n = mend.severed(beside, f, cuts)
                body.add(copy, copy, p['material'], a, b, normal=n)
                listed[copy] = {'name': p['name'], 'systems': systems, 'copy_of': pid}
                if copy == 'vena-cava-of-the-testes':  # with the start of the left renal vein, which takes the vein of the left testis
                    a, b, n = mend.severed(*mend.rounded(*whole('FJ3477')), [(1, -.108, 1)])
                    body.add(f'{copy}:side', copy, p['material'], a, b, normal=n)
    if pid in ONE:
        body.add(pid, pid, p['material'], *mend.joined([whole(sid) for sid, _ in shapes], *ONE[pid]))
        continue
    if pid in ('jejunum', 'ileum'):  # coarse sausages pushed into one another
        v, f = mend.joined([mend.rounded(*whole(sid)) for sid, _ in shapes], .0006)
        body.add(pid, pid, p['material'], mend.calmed(v, f, 80), f)
        continue
    if pid == 'spinal-discs':  # hollow above and below, with a frayed lip that shows along the edge of the vertebrae
        for sid, material in shapes:
            v, f = mend.joined([whole(sid)], .0005, .03)
            body.add(sid, pid, material, mend.calmed(v, f, 40), f)
        continue
    if pid in jaw:
        body.add(pid, pid, p['material'], *jaw[pid])
        continue
    if pid.endswith('-gluteus-maximus') and len(shapes) == 1:  # coarse, with a flap folded over at its upper inner corner
        v, f = mend.joined([mend.rounded(*whole(shapes[0][0]))], .0008, .006)
        v = mend.calmed(v, f, 40)
        body.add(pid, pid, p['material'], v, f, painted(pid, v, f))
        continue
    if pid.endswith('-trapezius'):  # three plates in the source, with a step where one lies on the next
        v, f = mend.joined([mend.rounded(*whole(sid)) for sid, _ in shapes], .0006, .004)
        v = mend.calmed(v, f, 40)
        body.add(pid, pid, p['material'], v, f, painted(pid, v, f))
        continue
    if pid == 'gums':
        bone = [BVHTree.FromPolygons(v.tolist(), f.tolist()) for v, f in (*jaw.values(), weld(*bp3d.arrays([sid for sid, _ in made['mandible']['shapes']])))]
        for sid, material in shapes:  # the lower one covers its bone as it is; of the upper one, not the side toward the nose
            body.add(sid, pid, material, *(mend.laid_over(*whole(sid), bone, .0007, lambda way: way.z < .5, soft=8) if sid == 'FJ1252' else whole(sid)))
        continue
    airway = lobes and re.search(r'-lung-(arteries|veins)$|-bronch', pid)
    if pid == 'right-bronchial-tree' and airway:  # this chest's lung does not reach where the source has the airway of the segment next to the heart
        root = np.array([-.0365, -.0755, 1.2445])
        turn, angle, _ = mend.swung(np.concatenate([whole(sid)[0] for sid in ('FJ2456', 'FJ2488')]), lobes, root, .003)
        print(f'SWUNG the medial basal bronchus by {angle:.0f} degrees')
    if pid in ('left-renal-artery', 'right-renal-artery'):
        kidney = [weld(*bp3d.arrays(k)) for k, _ in made[pid.split('-')[0] + '-kidney']['shapes']]
        middle = np.mean([abs(k[0][:, 0]).max() + abs(k[0][:, 0]).min() for k in kidney]) / 2
        kidney = [BVHTree.FromPolygons(k.tolist(), g.tolist()) for k, g, *_ in kidney]
    colon = trees('ascending-colon', 'transverse-colon', 'descending-colon') if pid == 'colon-bands' else None
    forks = []
    for sid, material in shapes:
        v, f = whole(sid)
        if airway and sid not in ('FJ2450', 'FJ2539', 'FJ3040'):  # the two main bronchi and one vein lie outside the lungs
            if sid in ('FJ2456', 'FJ2488'):
                v = (v - root) @ turn.T + root
            v, f, moved, lost = mend.drawn_in(v, f, lobes, lung_root(1.21 if 'veins' in pid else 1.24), .0005, .004)
        elif pid.endswith('-renal-artery'):
            v, f, moved, lost = mend.drawn_in(v, f, kidney, lambda p, _: abs(p[0]) < middle, .001, .004)
        else:
            moved = lost = 0
        poking, cut = poking + moved, cut + lost
        if not len(f):
            without.append(sid)
            continue
        if sid in FORKS:
            forks.append((v, f))
            continue
        if sid == 'FJ2570':  # the band on the front of the transverse colon has sunk into it in places
            v = mend.lifted(v, f, trees('transverse-colon')[0], .0008)
        if colon:
            v, f = mend.laid_over(v, f, colon, .0008)
        if sid == 'FJ3534':  # the artery along the colon, in five lengths: the two beside the descending colon belong to the lower of the two arteries of the gut
            lower = v[f][:, :, 0].mean(1) > .04
            body.add(f'{sid}:lower', 'inferior-mesenteric-artery', material, *mend.compact(v, f[lower]))
            v, f = mend.compact(v, f[~lower])
        if pid == 'skin':
            v, f = neutral(v, f)
            for side, k in (('left', 1), ('right', -1)):
                v, f = mends.loosened(v, f, [whole(s) for m in ('gastrocnemius', 'soleus') for s, _ in made[f'{side}-{m}']['shapes']], k)
            v, f, light, beside = mends.hollowed(v, f, skin_ears[0].astype(float), skin_ears[1])
        if pid.endswith('-eye'):
            v, f = mend.creased(v, f)
        way = None
        if pid.endswith('-pectoralis-major'):  # its fibres gather toward the arm; the rule would lay them another way in each of its three pieces
            way, n = np.array([.182 if pid.startswith('left') else -.182, -.085, 1.262]) - v, mend.facing(v, f)
            way -= n * np.einsum('ij,ij->i', way, n)[:, None]
            way /= np.linalg.norm(way, axis=1, keepdims=True).clip(1e-9)
        body.add(sid, pid, material, v, f, painted(pid, v, f), way, normal=light if pid == 'skin' else None)
        if pid == 'skin':
            body.h[-1][beside] = 0  # the edge lies hidden under the ear: no crease to paint darker
    if forks:
        v, f = mend.joined([mend.rounded(*s) for s in forks], .0003)
        body.add(f'{pid}:forks', pid, p['material'], mend.calmed(v, f, 20), f)
body.add('skin-ears', 'skin', 'skin', skin_ears[0].astype(float), skin_ears[1])
assert set(reshaped) <= asked, ('reshaped, but not in use', set(reshaped) - asked)
shapes_of = lambda want: [k for k, s in enumerate(body.index.values()) if s['part'] in want]
for deep, covers in TUCKED.items():
    covers = [BVHTree.FromPolygons(body.v[k].tolist(), body.f[k].tolist()) for k in shapes_of(covers)]
    for k in shapes_of([deep]):
        before, body.v[k] = body.v[k], mend.tucked(body.v[k], body.f[k], covers, .0015)
        far = np.linalg.norm(body.v[k] - before, axis=1) * 1000
        print(f'TUCKED {deep}: {(far > .01).sum()} points of {len(far)}, up to {far.max():.1f} mm')
covers = [BVHTree.FromPolygons(body.v[k].tolist(), body.f[k].tolist()) for k in shapes_of(['ears'])]
for k in shapes_of(['left-parotid-gland', 'right-parotid-gland']):  # their tops came up through the floor of the ear
    body.v[k] = mend.tucked(body.v[k], body.f[k], covers, .0008)
covers = [BVHTree.FromPolygons(body.v[k].tolist(), body.f[k].tolist()) for k in shapes_of(['pharynx'])]
for k in shapes_of(['larynx']):  # two corners of the cartilage came through the back wall of the throat
    body.v[k] = mends.tucked_at(body.v[k], body.f[k], covers, [((side * .0155, -.0925, z), (0, 1, 0)) for side in (1, -1) for z in (1.396, 1.402, 1.408, 1.414, 1.42, 1.429)])
if fascia:  # the white sheet of the back, over the long muscles and the ligaments between the spines, under the latissimus and the gluteus
    sid, kind, v, f, t = fascia
    under, over = shapes_of(['left-erector-spinae', 'right-erector-spinae', 'anterior-longitudinal-ligament', 'supraspinous-ligament']), shapes_of([f'{s}-{m}' for m in ('latissimus-dorsi', 'trapezius', 'gluteus-maximus') for s in ('left', 'right')])
    both = lambda which: [(body.v[k], body.f[k]) for k in which]
    sheet, pressed = mends.roofed((v, f, t), both(under), both(over))
    spines = [mends.tree(body.v[k], body.f[k]) for k in shapes_of(['fourth-lumbar-vertebra', 'fifth-lumbar-vertebra'])]
    for k, v in zip(under, pressed):
        body.v[k] = v if k in shapes_of(['anterior-longitudinal-ligament', 'supraspinous-ligament']) else mends.clear_of(v, spines)
    body.add(sid, 'thoracolumbar-fascia', kind, *sheet)
print('DRAWN IN', poking, 'points of vessels and airways,', cut, 'triangles cut off, twigs left out:', without)
for s in body.index.values():
    s['soft'] = s['part'] in common
    s['material'] = tissues.tissue(s['part'], s['material'])
body.save(OUT, listed)
