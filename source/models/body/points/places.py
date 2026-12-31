"""Where every joint, landmark and space of points.json lies, found on this body's own shapes (tools/body_now.py), in mm.

    from places import places        places() -> {id: (part it is on, [x, y, z] in mm, how it was found)}

The left side is written out; the right one goes through the same steps on the right bones, mirrored for the search and
mirrored back. Nothing is typed in as a coordinate: numbers here only say in which part of a bone to look.
"""
import os, pickle, sys

import numpy as np
from scipy.ndimage import grey_closing, label
from scipy.spatial import ConvexHull, cKDTree

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, f'{ROOT}/tools')
import body_now as now  # noqa: E402

unit = lambda d: np.asarray(d, float) / np.linalg.norm(d)


class Bone:
    """Points and triangles of a part (mm), as if it were on the left."""

    def __init__(self, ids, m=1, shape=False):
        v, f = now.shape(ids) if shape else now.part(ids)
        self.v, self.f = v * 1000 * [m, 1, 1], f
        t = self.v[f]
        some = np.concatenate([(t * w[:, None]).sum(1)[None] for w in np.array([[1, 1, 1], [4, 1, 1], [1, 4, 1], [1, 1, 4]]) / [[3], [6], [6], [6]]]).reshape(-1, 3)
        self.dense = np.vstack([self.v, some])  # the coarse bones have triangles of 5 mm: points inside them too

    def far(self, way, inside=None):
        """The surface point farthest that way, in the part of the bone that `inside` picks."""
        v = self.dense if inside is None else self.dense[inside(*self.dense.T)]
        top = v @ unit(way)
        return v[top > top.max() - .3].mean(0)

    def ray(self, start, way):
        """All hits of a ray, nearest first."""
        start, way = np.asarray(start, float), unit(way)
        a, b, c = (self.v[self.f[:, i]] for i in range(3))
        p = np.cross(way, c - a)
        det = ((b - a) * p).sum(1)
        ok = np.abs(det) > 1e-9
        s = start - a
        with np.errstate(all='ignore'):
            u = (s * p).sum(1) / det
            q = np.cross(s, b - a)
            w = q @ way / det
            t = ((c - a) * q).sum(1) / det
            ok &= (u >= -1e-6) & (w >= -1e-6) & (u + w <= 1 + 1e-6) & (t > 0)
        return start + np.sort(t[ok])[:, None] * way

    def cut(self, at, n):
        """The outline in a plane as pieces of line, joined into loops: [(area, middle, ends of the pieces)]."""
        n = unit(n)
        s = (self.v - at) @ n
        a = s[self.f]
        a = np.where(a == 0, 1e-9, a)
        hit = (a.min(1) < 0) & (a.max(1) > 0)
        t, a = self.v[self.f[hit]], a[hit]
        ends = []
        for i, j in ((0, 1), (1, 2), (2, 0)):
            z = (a[:, i] < 0) != (a[:, j] < 0)
            w = np.where(z, a[:, i] / np.where(z, a[:, i] - a[:, j], 1), 0)[:, None]
            ends.append(np.where(z[:, None], t[:, i] + (t[:, j] - t[:, i]) * w, np.nan))
        e = np.stack(ends, 1)
        seg = e[~np.isnan(e[:, :, 0])].reshape(-1, 2, 3)
        name = np.unique(seg.reshape(-1, 3).round(3), axis=0, return_inverse=True)[1].reshape(-1, 2)
        up = list(range(name.max() + 1)) if len(name) else []

        def root(i):
            while up[i] != i:
                i = up[i]
            return i
        for i, j in name:
            up[root(i)] = root(j)
        loop = np.array([root(i) for i, _ in name])
        out = []
        for k in set(loop.tolist()):
            q = seg[loop == k]
            c = q.reshape(-1, 3).mean(0)
            out.append((abs(self._area(q, c, n)), c, q))
        return sorted(out, key=lambda o: -o[0])

    @staticmethod
    def _area(q, c, n):
        return .5 * np.abs(np.cross(q[:, 0] - c, q[:, 1] - c) @ n).sum()  # seen from the middle of the loop; right for outlines without deep bays


def gap(a, b, reach, inside=None, snap=False):
    """The middle of the gap between two bones: halfway from a to the nearest point of b, wherever that is less than `reach` mm.
    snap: the point of that middle layer itself nearest to its own middle (a cup has its middle outside the layer)."""
    p = a.dense if inside is None else a.dense[inside(*a.dense.T)]
    d, i = cKDTree(b.dense).query(p)
    assert (d < reach).sum() > 5, 'the bones do not meet there'
    mid = ((p + b.dense[i]) / 2)[d < reach]
    c = (mid.min(0) + mid.max(0)) / 2
    return mid[np.linalg.norm(mid - c, axis=1).argmin()] if snap else c


def depths(bone, out, at, reach, step=.5, back=60):
    """How far the surface comes toward an eye on the side `out` (azimuth, elevation as in VIEW), mm from `at`, on a square field; nan where the rays meet nothing."""
    a, e = np.radians(out)
    d = np.array([np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e)])
    x = unit([np.cos(a), np.sin(a), 0])
    y = np.cross(d, x)
    tri = bone.v[bone.f] - at
    u, w = tri @ x, tri @ y
    near = Bone.__new__(Bone)
    near.v, near.f = bone.v, bone.f[(u.max(1) > -reach) & (u.min(1) < reach) & (w.max(1) > -reach) & (w.min(1) < reach)]
    n = np.arange(-reach, reach + step / 2, step)
    z = np.array([[(h[0] - at) @ d if len(h := near.ray(at + i * x + j * y + back * d, -d)) else np.nan for j in n] for i in n])
    return n, z, lambda i, j, k: at + i * x + j * y + k * d


def hole(bone, out, at, reach, step=.5, back=60):
    """The middle of an opening: the largest patch where one looks through the bone and that has bone all around it, level with its rim: (place, width, height)."""
    n, z, place = depths(bone, out, at, reach, step, back)
    lab, k = label(np.isnan(z))
    patch = max((q for q in (np.argwhere(lab == i) for i in range(1, k + 1)) if q.min() > 0 and q.max() < len(n) - 1), key=len)
    rim = [z[i + a, j + b] for i, j in patch for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1)) if not np.isnan(z[i + a, j + b])]
    return place(*n[patch].mean(0), np.median(rim)), *(np.ptp(patch, axis=0) + 1) * step


def pit(bone, out, at, reach, width, step=.4, back=60):
    """The middle of the mouth of a pit narrower than `width` mm: the deepest one seen from that side: (place, depth)."""
    n, z, place = depths(bone, out, at, reach, step, back)
    none = np.isnan(z)
    z = np.where(none, np.nanmedian(z), z)
    k = int(width / step) | 1
    disc = np.hypot(*np.mgrid[-(k // 2):k // 2 + 1, -(k // 2):k // 2 + 1]) <= k / 2
    lid = grey_closing(z, footprint=disc)
    deep = np.where(none, 0, lid - z)
    deep[[*range(k // 2), *range(-(k // 2), 0)]] = deep[:, [*range(k // 2), *range(-(k // 2), 0)]] = 0  # at the edge of the field there is no wall to see
    i = np.unravel_index(deep.argmax(), deep.shape)
    lab = label(deep > deep.max() / 3)[0]
    q = np.argwhere(lab == lab[i])
    return place(*n[q].mean(0), np.median(lid[tuple(q.T)])), deep.max()


def plexus(m, s):
    """The trunks and cords of the brachial plexus. Its strands were drawn one by one (models/body/nerves/routes.py) and their middle lines kept by name;
    models/body/vessel-mends/s_shoulder.py then moved the mesh aside for a vessel, so the lines are moved the same way. Each place is checked to lie inside the mesh."""
    tubes = pickle.load(open(f'{ROOT}/models/body/nerves/tmp/routes.pkl', 'rb'))['tubes']
    ease = lambda x, a, b: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
    mesh, out = Bone(f'{s}-brachial-plexus', m), {}
    for k, line in {'superior-trunk': 'C5 and upper trunk', 'middle-trunk': 'C7 and middle trunk', 'inferior-trunk': 'C8 and lower trunk', 'lateral-cord': 'lateral cord', 'posterior-cord': 'posterior cord', 'medial-cord': 'medial cord'}.items():
        i, t = next((i, t) for i, t in enumerate(tubes) if t['side'] == s and t['name'] == line)
        p = t['p'] * [m, 1, 1]
        p = p + (ease(p[:, 0], 56, 74) * (1 - ease(p[:, 0], 88, 106)))[:, None] * [0, 4.8, 3.2]
        along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(t['p'], axis=0), axis=1))]
        at = lambda end: [o for q in tubes for e, j, o in q['links'] if j == i and e == end and ('trunk' in q['name'] or 'cord' in q['name'] or 'cord' in line)]  # where the others run in (-1) and leave (0)
        there = min(at(0)) - 8 if 'trunk' in line else max(at(-1)) + .75 * (min(at(0)) - max(at(-1)))
        mid = np.array([np.interp(there, along, p[:, j]) for j in range(3)])
        assert len(mesh.ray(mid, [.3, .2, 1])) % 2, f'{s} {k}: not inside the plexus'
        a, e = np.radians(VIEW[k])
        out[k] = f'{s}-brachial-plexus', mesh.ray(mid, [np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e)])[0] * [m, 1, 1], f'front of the strand "{line}", {there:.0f} mm along it'
    return out


def one_side(m):
    """The places of one side; m = 1 the left, -1 the right."""
    s = 'left' if m > 0 else 'right'
    B = lambda *ids: Bone(list(ids), m)
    out = {}

    # ------------------------------------------------ vertebrae, rib, sternum
    l3, l4 = Bone('third-lumbar-vertebra', m), Bone('fourth-lumbar-vertebra', m)
    lo, hi = l3.v[l3.v[:, 1] < -85][:, 2].min(), l3.v[l3.v[:, 1] < -85][:, 2].max()  # the body: all that lies in front
    # Between the body and the joint processes the pedicle is thinnest: cuts across it, front to back.
    cuts = []
    for y in np.arange(-81, -69, .5):
        c = [k for k in l3.cut([0, y, 0], [0, 1, 0]) if k[1][0] > 5]
        if c:
            cuts.append((c[0][0], y, c[0][1]))
    thin = min(cuts)
    out['pedicle'] = 'third-lumbar-vertebra', l3.ray([80, thin[1], thin[2][2]], [-1, 0, 0])[0], f'outer side of L3 where the stalk is thinnest ({thin[0]:.0f} mm2 at y {thin[1]:.1f})'
    plate = [h[0] for z in np.arange(970, 1002, .5) if len(h := l3.ray([8, 50, z], [0, -1, 0])) and h[0][1] > -70]
    out['lamina'] = 'third-lumbar-vertebra', plate[len(plate) // 2], 'back of the plate of L3 between the spinous process and the joint processes, half its height, 8 mm from the middle'
    out['facet-joint'] = 'third-lumbar-vertebra', gap(l3, l4, 3, lambda x, y, z: (x > 6) & (y > -75), snap=True), 'middle of the gap between the lower joint process of L3 and the upper one of L4'

    rib, t5, t6 = B(f'{s}-rib-06'), Bone('fifth-thoracic-vertebra', m), Bone('sixth-thoracic-vertebra', m)
    head = rib.far([-1, 0, 0])
    knob = rib.far([-.6, .8, 0], lambda x, y, z: (x > 28) & (x < 50) & (y > -30))
    # The middle line of the rib: cuts square to the way it runs, from the tubercle outward.
    way, at, line = unit([1, .25, -.4]), knob + [3, -4, 0], []
    for _ in range(45):
        c = min(rib.cut(at, way), key=lambda k: np.linalg.norm(k[1] - at))[1]
        if line:
            way = unit(.5 * way + .5 * unit(c - line[-1])) if np.linalg.norm(c - line[-1]) > .5 else way
        line.append(c)
        at = c + 3 * way
    line = np.array(line)
    far = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    bend = []
    for i in range(5, 30):
        a, b = unit(line[i] - line[i - 5]), unit(line[i + 5] - line[i])
        bend.append((np.degrees(np.arccos(a @ b)), i))
    turn, i = max(bend)
    c = line[i]
    away = unit(unit(line[i] - line[i - 5]) - unit(line[i + 5] - line[i]))
    out['rib-angle'] = f'{s}-rib-06', rib.ray(c + 40 * away, -away)[0], f'outer side of the sixth rib where it bends most, {far[i]:.0f} mm beyond the tubercle ({turn:.0f} degrees over 30 mm)'
    free = rib.dense[(cKDTree(t6.dense).query(rib.dense)[0] > 3.5) & (rib.dense[:, 0] > 28) & (rib.dense[:, 0] < 46)]
    out['rib-tubercle'] = f'{s}-rib-06', free[np.linalg.norm(free - knob, axis=1).argmin()], 'the knob on the back of the sixth rib, on its rough part just beside the joint with the transverse process of T6'
    half = (head + knob) / 2
    c = min((k for k in rib.cut(half, knob - head)), key=lambda k: np.linalg.norm(k[1] - half))
    out['rib-neck'] = f'{s}-rib-06', rib.ray(c[1] + [-20, 30, 20], [20, -30, -20])[0], 'back of the sixth rib halfway between head and tubercle'
    joint = gap(rib, Bone(['fifth-thoracic-vertebra', 'sixth-thoracic-vertebra'], m), 4, lambda x, y, z: x < head[0] + 6)
    out['costovertebral-joint'] = f'{s}-rib-06', joint, 'middle of the gap between the head of the sixth rib and the bodies of T5 and T6'
    c = rib.dense[(rib.dense[:, 0] < head[0] + 8)].mean(0)
    out['rib-head'] = f'{s}-rib-06', rib.ray(c + [0, 25, 25], [0, -1, -1])[0], 'top of the inner end of the sixth rib, 4 mm from its tip'

    cart = Bone('FJ3254' if m > 0 else 'FJ3343', m, shape=True)
    out['sternocostal-joint'] = 'sternum', gap(cart, Bone('sternum', m), 3), 'middle of the gap between the sixth costal cartilage and the sternum'

    # ------------------------------------------------ skull
    temple, jaw, top = B(f'{s}-temporal-bone'), Bone('mandible', m), B(f'{s}-parietal-bone')
    tip = temple.far([0, 0, -1], lambda x, y, z: (y > -72) & (y < -45) & (x > 45))
    out['mastoid-process'] = f'{s}-temporal-bone', temple.ray([120, tip[1], tip[2] + 5], [-1, 0, 0])[0], 'outer side of the temporal bone behind the ear canal, 5 mm above its lowest point'
    disc = B(f'{s}-jaw-disc').dense
    out['temporomandibular-joint'] = 'mandible', disc[np.linalg.norm(disc - (disc.min(0) + disc.max(0)) / 2, axis=1).argmin()], 'middle of the disc, which fills the gap between the head of the mandible and the temporal bone'
    wing = Bone('sphenoid-bone', m)
    grid = [(x, y) for x in np.arange(14, 36, .5) for y in np.arange(-112, -94, .5)]
    open_ = {(x, y) for x, y in grid if not len(wing.ray([x, y, 1400], [0, 0, 1]))}
    seen, best = set(), []
    for g in open_:  # the opening is the largest patch without bone that does not reach the edge of the field
        if g in seen:
            continue
        patch, todo = [], [g]
        while todo:
            q = todo.pop()
            if q in seen or q not in open_:
                continue
            seen.add(q)
            patch.append(q)
            todo += [(q[0] + dx, q[1] + dy) for dx, dy in ((.5, 0), (-.5, 0), (0, .5), (0, -.5))]
        patch = np.array(patch)
        if len(patch) > 8 and patch[:, 0].min() > 14 and patch[:, 0].max() < 35.5 and patch[:, 1].min() > -112 and patch[:, 1].max() < -94.5:
            best.append((len(patch), patch))
    patch = max(best, key=lambda b: b[0])[1]
    x, y = patch.mean(0)
    rim = [h[0][2] for a in np.arange(0, 2 * np.pi, .3) for r in [max(np.ptp(patch, axis=0)) / 2 + 2] if len(h := wing.ray([x + r * np.cos(a), y + r * np.sin(a), 1400], [0, 0, 1]))]
    out['foramen-ovale'] = 'sphenoid-bone', np.array([x, y, np.median(rim)]), f'middle of the opening ({np.ptp(patch[:, 0]):.1f} x {np.ptp(patch[:, 1]):.1f} mm seen from below), level with its lower rim'
    q = gap(temple, top, 1.5, lambda x, y, z: (z > temple.v[:, 2].max() - 5) & (x > 55), snap=True)
    edge = temple.dense[np.abs(temple.dense[:, 1] - q[1]) < 2]
    edge = edge[edge[:, 2] > edge[:, 2].max() - 1].mean(0)  # the temporal bone lies over the parietal there: its edge is the seam that one sees
    out['squamous-suture'] = f'{s}-temporal-bone', temple.ray([120, edge[1], edge[2] - .7], [-1, 0, 0])[0], 'upper edge of the temporal bone, where it lies on the parietal bone, at the top of its arch'

    # ------------------------------------------------ shoulder and arm
    blade, collar, arm = B(f'{s}-scapula'), B(f'{s}-clavicle'), B(f'{s}-humerus')
    out['acromion'] = f'{s}-scapula', blade.ray([*blade.dense[(blade.dense[:, 0] > 146) & (blade.dense[:, 2] > 1330)][:, :2].mean(0), 1400], [0, 0, -1])[0], 'top of the acromion, in the middle of the plate'
    crest = [blade.far([0, 1, .6], lambda x, y, z: abs(x - X) < 1) for X in np.arange(64, 146, 3)]  # its back edge, from the root to the angle of the acromion
    out['spine-of-scapula'] = f'{s}-scapula', crest[len(crest) // 2], 'edge of the ridge, halfway from its root to the acromion'
    out['shoulder-joint'] = f'{s}-humerus', gap(arm, blade, 6, lambda x, y, z: (x < 165) & (z < 1332), snap=True), 'middle of the gap between the head of the humerus and the socket'
    out['acromioclavicular-joint'] = f'{s}-clavicle', gap(collar, blade, 6, lambda x, y, z: x > 135), 'middle of the gap between the outer end of the clavicle and the acromion'
    out['sternoclavicular-joint'] = f'{s}-clavicle', gap(collar, Bone('sternum', m), 9, lambda x, y, z: x < 30), 'middle of the gap between the inner end of the clavicle and the sternum'
    areas = {z: arm.cut([0, 0, z], [0, 0, 1])[0] for z in range(1220, 1316)}
    shaft = min(a[0] for a in areas.values())
    z = next(z for z in sorted(areas) if areas[z][0] > 1.4 * shaft)
    out['surgical-neck'] = f'{s}-humerus', arm.ray(areas[z][1] + [60, -60, 0], [-1, 1, 0])[0], f'front and outer side of the humerus where the shaft begins to widen to the head (cut {areas[z][0]:.0f} mm2, shaft {shaft:.0f})'
    out['medial-epicondyle-of-humerus'] = f'{s}-humerus', arm.far([-1, 0, 0], lambda x, y, z: z < 1080), 'point of the lower end that stands out most to the inner side'
    out['lateral-epicondyle-of-humerus'] = f'{s}-humerus', arm.far([1, 0, 0], lambda x, y, z: z < 1080), 'point of the lower end that stands out most to the outer side'
    ulna, rad = B(f'{s}-ulna'), B(f'{s}-radius')
    tip = ulna.far([0, 1, 1])
    c = ulna.dense[ulna.dense[:, 2] > tip[2] - 8]
    out['olecranon'] = f'{s}-ulna', ulna.ray([(c[:, 0].min() + c[:, 0].max()) / 2, tip[1] + 40, tip[2] + 40], [0, -1, -1])[0], 'upper back corner of the ulna, in the middle of its width'
    c = rad.dense[rad.dense[:, 2] > rad.dense[:, 2].max() - 6]
    mid = (c.min(0) + c.max(0)) / 2
    out['head-of-radius'] = f'{s}-radius', rad.ray(mid + [40, 0, 0], [-1, 0, 0])[0], 'outer rim of the disc at the upper end of the radius'
    out['proximal-radioulnar-joint'] = f'{s}-radius', gap(rad, ulna, 4, lambda x, y, z: z > 1024, snap=True), 'middle of the gap between the rim of the head of the radius and the notch of the ulna'
    a = gap(arm, ulna, 5, lambda x, y, z: z < 1050, snap=True)
    b = gap(arm, rad, 6, lambda x, y, z: z < 1050, snap=True)
    out['elbow-joint'] = f'{s}-humerus', (a + b) / 2, 'halfway between the middles of its two gaps, humerus to ulna and humerus to radius'
    a, b = (gap(B(f'{s}-{k}'), rad, 7, lambda x, y, z: z > 800, snap=True) for k in ('scaphoid', 'lunate'))
    out['wrist-joint'] = f'{s}-radius', (a + b) / 2, 'halfway between the middles of its two gaps, radius to scaphoid and radius to lunate'

    # ------------------------------------------------ hip and leg
    hip, thigh, shin = B(f'{s}-hip-bone'), B(f'{s}-femur'), B(f'{s}-tibia')
    ball = thigh.v[(thigh.v[:, 0] < 85) & (thigh.v[:, 2] > 800)]
    q = np.linalg.lstsq(np.c_[2 * ball, np.ones(len(ball))], (ball ** 2).sum(1), rcond=None)[0]
    centre, r = q[:3], np.sqrt(q[3] + q[:3] @ q[:3])
    knee = np.array([118, -76, 780.])  # inside the bone below the greater trochanter: only gives the search its first direction
    cuts = [(k[0], t) for t in np.arange(r * .75, r * 1.9, .5) for k in thigh.cut(centre + t * unit(knee - centre), knee - centre)[:1]]
    narrow = min(cuts)[0]
    t = np.mean([t for a, t in cuts if a < 1.15 * narrow])  # the middle of the thin stretch
    c = thigh.cut(centre + t * unit(knee - centre), knee - centre)[0][1]
    out['neck-of-femur'] = f'{s}-femur', thigh.ray(c + [0, -60, 0], [0, 1, 0])[0], f'front of the neck, middle of its thin stretch (thinnest cut {narrow:.0f} mm2, {t:.0f} mm from the centre of the head, whose radius is {r:.1f})'
    out['hip-joint'] = f'{s}-femur', gap(thigh, hip, 6, lambda x, y, z: np.linalg.norm(np.c_[x, y, z] - centre, axis=1) < r + 2, snap=True), 'middle of the gap between the head of the femur and the socket'
    out['greater-trochanter'] = f'{s}-femur', thigh.far([1, 0, 0], lambda x, y, z: z > 750), 'point of the upper end that stands out most to the outer side'
    out['lateral-epicondyle-of-femur'] = f'{s}-femur', thigh.far([1, 0, 0], lambda x, y, z: z < 420), 'point of the lower end that stands out most to the outer side'
    out['medial-epicondyle-of-femur'] = f'{s}-femur', thigh.far([-1, 0, 0], lambda x, y, z: z < 420), 'point of the lower end that stands out most to the inner side'
    out['adductor-tubercle'] = f'{s}-femur', thigh.far([-.5, .5, .7], lambda x, y, z: (z > 406) & (z < 425) & (x < 50)), 'corner above the medial epicondyle where the inner edge of the back of the shaft ends on the condyle'
    a, b = gap(thigh, shin, 8, lambda x, y, z: (z < 390) & (x < 75), snap=True), gap(thigh, shin, 8, lambda x, y, z: (z < 390) & (x > 75), snap=True)
    out['knee-joint'] = f'{s}-femur', (a + b) / 2, 'halfway between the middles of its inner and outer gap, femur to tibia'
    out['tibial-tuberosity'] = f'{s}-tibia', shin.far([0, -1, 0], lambda x, y, z: (z > 325) & (z < 356)), 'point of the upper front of the tibia that stands out most'
    out['ischial-tuberosity'] = f'{s}-hip-bone', hip.far([0, 1, -1], lambda x, y, z: (z < 800) & (x > 35)), 'point of the ischium that stands out most back and down'
    tal, heel, boat = B(f'{s}-talus'), B(f'{s}-calcaneus'), B(f'navicular-bone-of-{s}-foot')
    out['ankle-joint'] = f'{s}-talus', gap(tal, shin, 6, lambda x, y, z: z > -8, snap=True), 'middle of the gap between the tibia and the top of the talus'
    out['subtalar-joint'] = f'{s}-talus', gap(tal, heel, 4, lambda x, y, z: y > -80, snap=True), 'middle of the gap between the rear joint surfaces of talus and calcaneus'
    out['calcaneal-tuberosity'] = f'{s}-calcaneus', heel.far([0, 1, 0]), 'point of the heel that stands out most backward'
    out['tuberosity-of-navicular'] = f'navicular-bone-of-{s}-foot', boat.far([-1, 0, -.2]), 'point of the navicular that stands out most to the inner side'
    out |= more_marks(s, B, m, centre, r)
    out |= spaces(s, B, m)
    return {k: (on, p * [m, 1, 1], how) for k, (on, p, how) in out.items()}


def more_marks(s, B, m, centre, r):
    """The other paired landmarks of the bones; centre and r: the ball of the femur."""
    out = {}
    hip, thigh, shin, calf = (B(f'{s}-{k}') for k in ('hip-bone', 'femur', 'tibia', 'fibula'))
    out['iliac-crest'] = f'{s}-hip-bone', hip.far([0, 0, 1]), 'highest point of the crest'
    out['anterior-superior-iliac-spine'] = f'{s}-hip-bone', hip.far([0, -1, 0], lambda x, y, z: (z > 860) & (x > 100)), 'front end of the crest, the point that stands out most to the front'
    out['anterior-inferior-iliac-spine'] = f'{s}-hip-bone', hip.far([0, -1, -.5], lambda x, y, z: (z > 838) & (z < 866) & (x > 80)), 'bulge of the front edge below the upper spine, above the socket'
    out['ischial-spine'] = f'{s}-hip-bone', hip.far([-.6, .8, 0], lambda x, y, z: (z > 805) & (z < 832) & (y > -60)), 'point of the back edge that stands out most back and inward, between the two notches'
    out['pubic-tubercle'] = f'{s}-hip-bone', hip.far([.3, -1, .7], lambda x, y, z: (z < 830) & (x < 45)), 'corner on the upper front of the pubis, where the inguinal ligament of this body ends'
    cup = hip.dense[np.abs(np.linalg.norm(hip.dense - centre, axis=1) - r - 3) < 4]
    out['acetabulum'] = f'{s}-hip-bone', hip.ray(centre, cup.mean(0) - centre)[0], 'middle of the socket: from the centre of the head of the femur straight into it'
    p, a, b = hole(hip, (60, 0), np.array([45, -85, 787.]), 45, 1.)
    out['obturator-foramen'] = f'{s}-hip-bone', p, f'middle of the opening ({a:.0f} x {b:.0f} mm seen from the front and side), level with its rim'
    edge = [max(hip.dense[np.abs(hip.dense[:, 2] - z) < 1], key=lambda q: q[1]) for z in range(838, 868)]
    out['greater-sciatic-notch'] = f'{s}-hip-bone', min(edge, key=lambda q: q[1]), 'deepest point of the notch in the back edge, above the ischial spine'

    out['lesser-trochanter'] = f'{s}-femur', thigh.far([-1, .6, 0], lambda x, y, z: (z > 735) & (z < 760)), 'point of the knob on the back and inner side of the upper shaft'
    out['linea-aspera'] = f'{s}-femur', thigh.far([0, 1, 0], lambda x, y, z: np.abs(z - (thigh.v[:, 2].min() + thigh.v[:, 2].max()) / 2) < 1), 'back edge of the shaft, halfway along the bone'
    out['medial-condyle-of-femur'] = f'{s}-femur', thigh.far([0, 1, -1], lambda x, y, z: (x < 72) & (z < 420)), 'back and lower side of the inner condyle'
    out['lateral-condyle-of-femur'] = f'{s}-femur', thigh.far([0, 1, -1], lambda x, y, z: (x > 85) & (z < 420)), 'back and lower side of the outer condyle'
    out['medial-condyle-of-tibia'] = f'{s}-tibia', shin.far([-1, 0, 0], lambda x, y, z: z > 340), 'point of the upper end that stands out most to the inner side'
    out['lateral-condyle-of-tibia'] = f'{s}-tibia', shin.far([1, -.5, 0], lambda x, y, z: z > 340), 'point of the upper end that stands out most to the outer side and front'
    out['head-of-fibula'] = f'{s}-fibula', calf.far([1, 0, 0], lambda x, y, z: z > 320), 'point of the upper end that stands out most to the outer side'
    tip = shin.far([0, 0, -1], lambda x, y, z: x < 65)
    out['medial-malleolus'] = f'{s}-tibia', shin.ray([0, tip[1], tip[2] + 8], [1, 0, 0])[0], 'inner side of the lower end, 8 mm above its tip'
    out['lateral-malleolus'] = f'{s}-fibula', calf.far([1, 0, 0], lambda x, y, z: z < 15), 'point of the lower end that stands out most to the outer side'

    blade, arm, ulna, rad = (B(f'{s}-{k}') for k in ('scapula', 'humerus', 'ulna', 'radius'))
    out['coracoid-process'] = f'{s}-scapula', blade.far([.3, -1, 0], lambda x, y, z: z > 1310), 'tip of the beak, the point that stands out most to the front'
    head = arm.v[(arm.v[:, 0] < 160) & (arm.v[:, 2] > 1305)]
    q = np.linalg.lstsq(np.c_[2 * head, np.ones(len(head))], (head ** 2).sum(1), rcond=None)[0]
    c = q[:3]
    cup = blade.dense[cKDTree(arm.dense).query(blade.dense)[0] < 6]
    cup = cup[(cup[:, 2] < 1330) & (cup[:, 0] < 150)]
    out['glenoid-cavity'] = f'{s}-scapula', blade.ray(c, cup.mean(0) - c)[0], 'middle of the socket: from the centre of the head of the humerus straight into it'
    out['greater-tubercle'] = f'{s}-humerus', arm.far([1, 0, 0], lambda x, y, z: z > 1319), 'point of the upper end that stands out most to the outer side'
    # The groove: where the outline of the upper end lies deepest under a string pulled around it, in front.
    line = arm.cut([0, 0, 1319], [0, 0, 1])[0][2].reshape(-1, 3)
    hull = line[ConvexHull(line[:, :2]).vertices]
    best = (0, None, None, None)
    for a, b in zip(hull, np.roll(hull, -1, 0)):
        n = unit(np.cross(b - a, [0, 0, 1]))
        if (a + b)[1] / 2 > c[1] - 5:  # in front only
            continue
        t = (line - a) @ unit(b - a)
        k = line[(t > 0) & (t < np.linalg.norm(b - a)) & (np.abs((line - a) @ n) < 9)]
        if len(k) and (d := np.abs((k - a) @ n)).max() > best[0]:
            best = d.max(), k[d.argmax()], *sorted((a, b), key=lambda p: p[0])
    out['intertubercular-groove'] = f'{s}-humerus', best[1], f'bottom of the groove on the front of the upper end, {best[0]:.1f} mm deep there'
    out['lesser-tubercle'] = f'{s}-humerus', best[2], 'crest on the inner side of the groove, at the same height'
    mid = gap(arm, ulna, 5, lambda x, y, z: z < 1050, snap=True)
    out['trochlea-of-humerus'] = f'{s}-humerus', arm.ray([mid[0], -200, mid[2] + 5], [0, 1, 0])[0], 'front of the spool that the ulna grips'
    out['capitulum-of-humerus'] = f'{s}-humerus', arm.far([.35, -1, 0], lambda x, y, z: (x > 222) & (z < 1060)), 'front of the small ball beside the trochlea, on which the radius turns'
    out['radial-tuberosity'] = f'{s}-radius', rad.far([-.5, -1, 0], lambda x, y, z: (z > 988) & (z < 1012)), 'swelling on the front and inner side below the neck'
    out['styloid-process-of-radius'] = f'{s}-radius', rad.far([.3, 0, -1], lambda x, y, z: z < 830), 'tip on the outer side of the lower end'
    out['styloid-process-of-ulna'] = f'{s}-ulna', ulna.far([0, 0, -1]), 'tip of the lower end'
    out['coronoid-process-of-ulna'] = f'{s}-ulna', ulna.far([0, -1, 1], lambda x, y, z: (z > 1015) & (y < -65)), 'tip of the beak in front of the notch'

    # ------------------------------------------------ skull
    temple, jaw, wing, back, atlas = B(f'{s}-temporal-bone'), B('mandible'), B('sphenoid-bone'), B('occipital-bone'), B('atlas')
    out['styloid-process-of-temporal-bone'] = f'{s}-temporal-bone', temple.far([0, 0, -1], lambda x, y, z: x < 50), 'tip of the thin spike below the ear canal'
    out['zygomatic-arch'] = f'{s}-temporal-bone', temple.far([1, 0, 0], lambda x, y, z: (y < -112) & (z < 1520)), 'outer side of the arch, on the part that the temporal bone gives'
    p, deep = pit(temple, (-140, 10), np.array([26, -82, 1511.]), 9, 8, back=20)
    out['internal-acoustic-meatus'] = f'{s}-temporal-bone', p, f'middle of the mouth of the canal on the back of the petrous part ({deep:.0f} mm deep here)'
    p, a, b = hole(wing, (0, 5), np.array([20, -112, 1528.]), 15)
    out['superior-orbital-fissure'] = 'sphenoid-bone', p, f'middle of the slit between the two wings ({a:.0f} x {b:.0f} mm seen from the front)'
    p, a, b = hole(wing, (0, 0), np.array([16.5, -114, 1520.]), 4, .25)
    out['foramen-rotundum'] = 'sphenoid-bone', p, f'middle of the opening below the slit ({a:.1f} x {b:.1f} mm seen from the front)'
    nerve, p = B('optic-nerves'), None
    for y in np.arange(-130, -112, .5):  # along the middle of the optic nerve from the front, up to where it goes into the bone
        q = max((k for k in nerve.cut([0, y, 0], [0, 1, 0]) if 2 < k[1][0] < 25), key=lambda k: k[0])[1]
        if len(wing.ray(q, [.01, 1, .02])) % 2:
            break
        p = q
    out['optic-canal'] = 'sphenoid-bone', p, 'its front part, at the back of the orbit: on the middle line of the optic nerve, just before the bone closes'
    p, deep = pit(back, (45, 0), np.array([20, -78, 1493.]), 10, 9, back=15)
    out['hypoglossal-canal'] = 'occipital-bone', p, f'middle of its outer mouth, above the condyle ({deep:.0f} mm deep here, closed behind)'
    both, skull = B(f'{s}-temporal-bone', 'occipital-bone'), B(f'{s}-temporal-bone', 'occipital-bone', 'sphenoid-bone')
    p, a, b = hole(both, (0, -50), np.array([32, -72, 1495.]), 14)
    out['jugular-foramen'] = f'{s}-temporal-bone', p, f'middle of the gap between the two bones ({a:.0f} x {b:.0f} mm seen from below and in front); the jugular vein of this body runs through it'
    p, deep = pit(temple, (0, -89), np.array([33, -85, 1488.]), 8, 9, back=20)
    out['carotid-canal'] = f'{s}-temporal-bone', p, f'middle of its outer mouth ({deep:.0f} mm deep here, closed behind), where the carotid artery of this body goes into the bone'
    p, deep = pit(temple, (0, -80), np.array([47, -78, 1488.]), 6, 6, back=20)
    out['stylomastoid-foramen'] = f'{s}-temporal-bone', p, f'pit between the styloid and the mastoid process ({deep:.0f} mm deep here, closed behind), where the facial nerve of this body comes out'
    p, deep = pit(wing, (0, -75), np.array([29, -98, 1500.]), 3.5, 5, .25, back=20)
    out['foramen-spinosum'] = 'sphenoid-bone', p, f'pit behind the foramen ovale ({deep:.0f} mm deep here, closed above), where the middle meningeal artery of this body goes into the bone'
    p, a, b = hole(skull, (0, -89), np.array([13.5, -98, 1495.]), 6, .25)
    out['foramen-lacerum'] = f'{s}-temporal-bone', p, f'middle of the gap at the tip of the petrous part ({a:.1f} x {b:.1f} mm seen from below)'
    q = gap(back, atlas, 5, lambda x, y, z: (x > 5) & (z < 1490), snap=True)
    out['occipital-condyle'] = 'occipital-bone', back.ray(q - [0, 0, 30], [0, 0, 1])[0], 'lower side of the bone, in the middle of where it rests on the atlas'
    out['condylar-process-of-mandible'] = 'mandible', jaw.far([0, 0, 1], lambda x, y, z: (x > 20) & (y > -110)), 'top of the head behind the notch'
    out['coronoid-process-of-mandible'] = 'mandible', jaw.far([0, 0, 1], lambda x, y, z: (x > 20) & (y < -118)), 'tip in front of the notch'
    p, deep = pit(jaw, (45, 0), np.array([24, -157, 1436.]), 6, 4, back=15)
    out['mental-foramen'] = 'mandible', p, f'middle of the small opening on the outer side of the body, below the premolars ({deep:.0f} mm deep here)'

    # ------------------------------------------------ vertebrae
    l3 = B('third-lumbar-vertebra')
    out['transverse-process'] = 'third-lumbar-vertebra', l3.far([1, 0, 0]), 'tip of the side wing of L3'
    out['superior-articular-process'] = 'third-lumbar-vertebra', l3.far([.3, .5, 1], lambda x, y, z: (x > 5) & (y > -80) & (z > 995)), 'top of the upper joint process of L3'
    out['inferior-articular-process'] = 'third-lumbar-vertebra', l3.far([0, .3, -1], lambda x, y, z: (x > 9) & (y > -75) & (y < -45)), 'lower end of the lower joint process of L3'
    p, a, b = hole(B('third-lumbar-vertebra', 'fourth-lumbar-vertebra', 'spinal-discs'), (90, 0), np.array([15, -78, 976.]), 16)
    out['intervertebral-foramen'] = 'third-lumbar-vertebra', p, f'middle of the opening between L3 and L4 ({a:.0f} x {b:.0f} mm seen from the side), level with its rim'
    return out


def spaces(s, B, m):
    """The paired spaces: the middle between their walls, taken at the height of their own middle."""
    out = {}
    at = lambda b, z: b.dense[np.abs(b.dense[:, 2] - z) < 2]
    hit = lambda b, start, way: b.ray(start, way)[0]

    roof, floor = B(f'{s}-flexor-retinaculum'), B(*[f'{s}-{k}' for k in ('scaphoid', 'lunate', 'capitate', 'hamate', 'trapezoid')])
    c = (roof.v.min(0) + roof.v.max(0)) / 2
    a = hit(roof, c - [0, 60, 0], [0, 1, 0])
    b = roof.ray(c - [0, 60, 0], [0, 1, 0])
    b = b[b[:, 1] < a[1] + 6][-1]  # its inner face
    d = hit(floor, b, [0, 1, 0])
    out['carpal-tunnel'] = f'{s}-flexor-retinaculum', (b + d) / 2, f'halfway between the flexor retinaculum and the wrist bones behind its middle ({d[1] - b[1]:.0f} mm apart)'

    ribs, arm, chest, small, back = B(*[f'{s}-rib-{k:02}' for k in range(2, 7)], f'{s}-serratus-anterior'), B(f'{s}-humerus', f'{s}-coracobrachialis'), B(f'{s}-pectoralis-major', f'{s}-pectoralis-minor'), B(f'{s}-pectoralis-minor'), B(f'{s}-subscapularis')
    z = (small.v[:, 2].min() + small.v[:, 2].max()) / 2
    y = (at(small, z)[:, 1].max() + at(back, z)[:, 1].min()) / 2
    row = lambda b: at(b, z)[np.abs(at(b, z)[:, 1] - y) < 8][:, 0]
    x = (row(ribs).max() + row(arm).min()) / 2
    f, g = chest.ray([x, y, z], [0, -1, 0]), back.ray([x, y, z], [0, 1, 0])
    f, g = f[0][1] if len(f) else y, g[0][1] if len(g) else y
    out['axilla'] = f'{s}-pectoralis-minor', np.array([x, (f + g) / 2, z]), f'middle between ribs and humerus and between the chest muscles and the subscapularis, level with the middle of the pectoralis minor (front to back {g - f:.0f} mm)'

    tailor, long, deep = B(f'{s}-sartorius'), B(f'{s}-adductor-longus'), B(f'{s}-iliacus', f'{s}-psoas-major', f'{s}-pectineus')
    apex = next(z for z in range(790, 640, -2) if at(long, z)[:, 0].max() > at(tailor, z)[:, 0].min())
    spine, knob = tailor.far([0, 0, 1]), long.far([0, 0, 1])
    z = min(((spine + knob)[2] + apex) / 3, knob[2] - 5)
    x = (at(tailor, z)[:, 0].min() + at(long, z)[:, 0].max()) / 2
    f = (at(tailor, z)[:, 1].min() + at(long, z)[:, 1].min()) / 2
    g = hit(deep, [x, f - 5, z], [0, 1, 0])[1]
    out['femoral-triangle'] = f'{s}-sartorius', np.array([x, (f + g) / 2, z]), f'middle between sartorius and adductor longus at the height of the middle of the triangle (its tip lies at z {apex}), halfway to the muscles of the floor ({g - f:.0f} mm deep)'

    outer, inner, calf, bone = B(f'{s}-biceps-femoris'), B(f'{s}-semimembranosus', f'{s}-semitendinosus'), B(f'{s}-gastrocnemius'), B(f'{s}-femur')
    top = next(z for z in range(420, 560, 2) if at(outer, z)[:, 0].min() <= at(inner, z)[:, 0].max())
    X = (at(outer, 420)[:, 0].min() + at(inner, 420)[:, 0].max()) / 2
    low = next(z for z in range(420, 300, -2) if len(q := at(calf, z)[np.abs(at(calf, z)[:, 0] - X) < 4]) and np.ptp(q[:, 1]) > 6)
    z = (top + low) / 2
    x = (at(outer, z)[:, 0].min() + at(inner, z)[:, 0].max()) / 2
    g, f = hit(bone, [x, 0, z], [0, -1, 0])[1], (at(outer, z)[:, 1].max() + at(inner, z)[:, 1].max()) / 2
    out['popliteal-fossa'] = f'{s}-popliteus', np.array([x, (f + g) / 2, z]), f'middle between the hamstrings, halfway between where they part (z {top}) and where the heads of the gastrocnemius meet (z {low}), {f - g:.0f} mm deep'

    side, turn, floor = B(f'{s}-brachioradialis'), B(f'{s}-pronator-teres'), B(f'{s}-brachialis')
    lower = B(f'{s}-humerus').dense
    lower = lower[lower[:, 2] < 1080]
    top = (lower[lower[:, 0].argmin()] + lower[lower[:, 0].argmax()])[2] / 2
    low = next(z for z in range(int(top), 960, -1) if at(turn, z)[:, 0].max() >= at(side, z)[:, 0].min())
    z = (2 * top + low) / 3  # the triangle is wide above
    x = (at(side, z)[:, 0].min() + at(turn, z)[:, 0].max()) / 2
    f, g = (at(side, z)[:, 1].min() + at(turn, z)[:, 1].min()) / 2, hit(floor, [x, -200, z], [0, 1, 0])[1]
    out['cubital-fossa'] = f'{s}-brachialis', np.array([x, (f + g) / 2, z]), f'middle between brachioradialis and pronator teres, a third of the way from the line between the epicondyles (z {top:.0f}) to where the two muscles meet (z {low}), halfway to the brachialis ({g - f:.0f} mm deep)'

    hip, front, wall = B(f'{s}-hip-bone'), B(f'{s}-external-oblique'), B(f'{s}-transversus-abdominis', f'{s}-internal-oblique')
    spine = hip.far([0, -1, 0], lambda x, y, z: (z > 860) & (x > 100))
    knob = hip.far([0, -1, .7], lambda x, y, z: (z < 830) & (x > 15) & (x < 45))
    c = knob + (spine - knob) / 4 + [0, 0, 4]  # the canal runs along the inner half of the inguinal ligament, just above it
    q = front.ray([c[0], -300, c[2]], [0, 1, 0])
    f = q[q[:, 1] < q[0][1] + 6][-1][1]
    g = hit(wall, [c[0], f, c[2]], [0, 1, 0])[1] if len(wall.ray([c[0], f, c[2]], [0, 1, 0])) else f
    out['inguinal-canal'] = f'{s}-external-oblique', np.array([c[0], (f + g) / 2, c[2]]), f'above the inner half of the line from the front spine of the hip bone {spine.round()} to the pubic tubercle {knob.round()}, behind the external oblique, halfway to the next muscle ({g - f:.1f} mm)'

    # The spaces of the linings are slits: the middle between the organ and the wall over it.
    lung, wall = B(f'{s}-lower-lobe', f'{s}-upper-lobe'), B(*[f'{s}-rib-{k:02}' for k in range(1, 13)])
    c = (lung.v.min(0) + lung.v.max(0)) / 2
    q = lung.dense[(np.abs(lung.dense[:, 1] - c[1]) < 25) & (np.abs(lung.dense[:, 2] - c[2]) < 25) & (lung.dense[:, 0] > c[0])]
    d, i = cKDTree(wall.dense).query(q)
    k = d.argmin()
    low = B(f'{s}-lower-lobe').dense
    near = 'lower' if np.linalg.norm(low - q[k], axis=1).min() < 1 else 'upper'
    out['pleural-cavity'] = f'{s}-{near}-lobe', (q[k] + wall.dense[i[k]]) / 2, f'on the side of the chest at half the height of the lung, halfway between lung and nearest rib ({d[k]:.1f} mm apart)'

    rope, cape, jaw, collar = B(f'{s}-sternocleidomastoid'), B(f'{s}-trapezius'), B('mandible'), B(f'{s}-clavicle')
    strap = B(f'{s}-sternohyoid', f'{s}-sternothyroid', f'{s}-thyrohyoid', f'{s}-omohyoid', f'{s}-digastric', f'{s}-mylohyoid', 'thyroid-gland', 'larynx')
    chin, notch = jaw.far([0, 0, -1], lambda x, y, z: abs(x) < 4), B('sternum').far([0, 0, 1], lambda x, y, z: abs(x) < 4)
    z = notch[2] + .75 * (chin - notch)[2]  # the triangle is wider above
    x = at(rope, z)[:, 0].min() / 2
    near = strap.dense[(np.abs(strap.dense[:, 0] - x) < 2.5) & (np.abs(strap.dense[:, 2] - z) < 3)]
    out['anterior-triangle-of-neck'] = f'{s}-sternocleidomastoid', near[near[:, 1].argmin()], f'halfway between the midline and the front edge of the sternocleidomastoid ({2 * x:.0f} mm), three quarters of the way up from the jugular notch to the chin, on the front of what lies there'
    # behind: along the clavicle from the sternocleidomastoid to the trapezius, and up to where the two muscles meet
    a = rope.far([1, 0, 0], lambda x, y, z: z < collar.v[:, 2].max() + 12)
    b = cape.far([0, -1, 0], lambda x, y, z: (z < collar.v[:, 2].max() + 12) & (x < 140))
    gaps = [(z, at(cape, z)[:, 1].min() - at(rope, z)[:, 1].max()) for z in range(1380, 1500, 2) if len(at(cape, z)) and len(at(rope, z))]
    z = next((z for z, g in gaps if g <= 0), gaps[-1][0])
    c1 = at(rope, z)
    c1 = c1[c1[:, 1].argmax()]
    z = (a + b + c1)[2] / 3
    u, w = at(rope, z), at(cape, z)
    u, w = u[u[:, 1] > u[:, 1].max() - 2].mean(0), w[w[:, 1] < w[:, 1].min() + 2].mean(0)
    out['posterior-triangle-of-neck'] = f'{s}-sternocleidomastoid', (u + w) / 2, f'halfway between the back edge of the sternocleidomastoid and the front edge of the trapezius ({np.linalg.norm(u - w):.0f} mm apart), at the height of the middle of the triangle (z {a[2]:.0f} at the clavicle to {c1[2]:.0f} where they meet)'
    return out


def middle():
    """The places in the midline."""
    out = {}
    l3 = Bone('third-lumbar-vertebra')
    front = l3.v[l3.v[:, 1] < -85]
    z = (front[:, 2].min() + front[:, 2].max()) / 2
    c = l3.cut([0, 0, z], [0, 0, 1])[0][2].reshape(-1, 3)
    c = c[c[:, 1] < -80]
    c = (c.min(0) + c.max(0)) / 2
    a = np.radians(40)
    out['vertebral-body'] = 'third-lumbar-vertebra', l3.ray(c + 80 * np.array([np.sin(a), -np.cos(a), 0]), [-np.sin(a), np.cos(a), 0])[0], 'front of the body of L3 at half its height, 40 degrees to the left'
    p = l3.far([0, 1, 0])
    out['spinous-process'] = 'third-lumbar-vertebra', l3.ray([0, 50, p[2]], [0, -1, 0])[0], 'tip of the spinous process of L3'
    disc = [k for k, q in now.SHAPES.items() if q['part'] == 'spinal-discs' and 966 < 1000 * np.mean(now.shape(k)[0][:, 2]) < 982]
    d = np.vstack([now.shape(k)[0] for k in disc]) * 1000
    out['intervertebral-symphysis'] = 'third-lumbar-vertebra', (d.min(0) + d.max(0)) / 2, f'middle of the disc between L3 and L4 ({len(disc)} shapes)'
    ster = Bone('sternum')
    top = ster.dense[(np.abs(ster.dense[:, 0]) < 2) & (ster.dense[:, 2] > 1310)]
    out['jugular-notch'] = 'sternum', top[top[:, 2] > top[:, 2].max() - .6].mean(0), 'upper edge of the sternum in the midline'
    back = Bone('occipital-bone')
    line = np.array([h[0] for z in np.arange(1484, 1540, .5) if len(h := back.ray([.0, 60, z], [0, -1, 0]))])
    slope = lambda a, b: np.degrees(np.arctan2(b[2] - a[2], b[1] - a[1]))
    step = 10  # 5 mm of height either way
    turn = [slope(line[i], line[i + step]) - slope(line[i - step], line[i]) for i in range(step, len(line) - step)]
    i = int(np.argmax(turn)) + step
    out['external-occipital-protuberance'] = 'occipital-bone', line[i], f'corner in the midline of the occipital bone where the neck side turns up into the back of the head ({max(turn):.0f} degrees)'
    pad = now.part('pubic-symphysis')[0] * 1000
    out['pubic-symphysis-joint'] = 'pubic-symphysis', (pad.min(0) + pad.max(0)) / 2, 'middle of the disc between the two pubic bones'

    lungs = [Bone([f'{s}-{k}-lobe' for k in ks], m) for s, m, ks in (('left', 1, ('upper', 'lower')), ('right', -1, ('upper', 'middle', 'lower')))]
    dome = Bone('diaphragm')
    low = dome.ray([0, -110, 1400], [0, 0, -1])[0][2]
    z = (top[:, 2].max() + low) / 2
    spine = Bone([k for k in now.PARTS if k.endswith('-thoracic-vertebra')])
    f, g = ster.ray([0, 0, z], [0, -1, 0])[0][1], spine.ray([0, -140, z], [0, 1, 0])[0][1]
    y = (f + g) / 2
    a, b = (q.ray([0, y, z], [1, 0, 0])[0][0] for q in lungs)
    out['mediastinum'] = 'sternum', np.array([(a - b) / 2, y, z]), f'middle between the lungs ({-b:.0f} to {a:.0f}), between sternum ({f:.0f}) and spine ({g:.0f}), and between the jugular notch and the diaphragm (z {low:.0f})'

    heart, gut = Bone('heart'), Bone(['ileum', 'jejunum', 'transverse-colon'])
    c = (heart.v.min(0) + heart.v.max(0)) / 2
    f, g = heart.ray([0, -300, c[2]], [0, 1, 0])[0], ster.ray([0, -300, c[2]], [0, 1, 0])
    out['pericardial-cavity'] = 'heart', f - [0, .5, 0], 'half a millimeter in front of the heart, in the midline at half its height'
    belly = Bone([f'{s}-rectus-abdominis' for s in ('left', 'right')] + ['linea-alba'])
    c = (gut.v.min(0) + gut.v.max(0)) / 2
    f, g = gut.ray([0, -300, c[2]], [0, 1, 0])[0], belly.ray([0, c[1], c[2]], [0, -1, 0])[0]
    out['peritoneal-cavity'] = 'jejunum', (f + g) / 2, f'in the midline at half the height of the intestines, halfway between them and the wall of the abdomen ({f[1] - g[1]:.1f} mm apart)'

    # ------------------------------------------------ more landmarks of the midline
    out['manubrium'] = 'sternum', ster.ray([0, -300, 1303], [0, 1, 0])[0], 'front of the upper piece of the sternum, in its middle'
    out['xiphoid-process'] = 'sternum', ster.ray([0, -300, (ster.v[:, 2].min() + 1183) / 2], [0, 1, 0])[0], 'front of the small lowest piece of the sternum, in its middle'
    line = np.array([h[0] for z in np.arange(1270, 1300, .5) if len(h := ster.ray([0, -300, z], [0, 1, 0]))])
    corner = [slope(line[i - 12], line[i]) - slope(line[i], line[i + 12]) for i in range(12, len(line) - 12)]
    out['sternal-angle'] = 'sternum', line[int(np.argmax(np.abs(corner))) + 12], f'bend in the front of the sternum between manubrium and body ({max(np.abs(corner)):.0f} degrees)'
    p, a, b = hole(back, (0, -80), np.array([0, -58, 1485.]), 30, 1.)
    out['foramen-magnum'] = 'occipital-bone', p, f'middle of the opening ({a:.0f} x {b:.0f} mm seen from below), level with its rim'
    p, a, b = hole(l3, (0, 89), np.array([0, -70, 990.]), 20)
    out['vertebral-foramen'] = 'third-lumbar-vertebra', p, f'middle of the opening ({a:.0f} x {b:.0f} mm seen from above), level with its upper rim'
    wing, sieve = Bone('sphenoid-bone'), Bone('ethmoid')
    line = np.array([wing.ray([0, y, 1600], [0, 0, -1])[0] for y in np.arange(-118, -92, .5)])
    dip = [min(line[:i + 1, 2].max(), line[i:, 2].max()) - line[i, 2] for i in range(len(line))]
    out['sella-turcica'] = 'sphenoid-bone', line[int(np.argmax(dip))], f'lowest point of the saddle in the midline ({max(dip):.0f} mm below its lower rim)'
    out['cribriform-plate'] = 'ethmoid', sieve.ray([3.5, -138, 1600], [0, 0, -1])[0], 'upper side of the plate, just left of the crista galli'

    # Seams of the skull, on the outside: halfway between the two bones, which lie less than a millimeter apart.
    front, left, right = Bone('frontal-bone'), Bone('left-parietal-bone'), Bone('right-parietal-bone')
    core = np.array([0, -70, 1550.])

    def seam(a, b, want):
        d, i = cKDTree(b.dense).query(a.dense)
        mid = ((a.dense + b.dense[i]) / 2)[d < 1.2]
        way = unit(want)
        dirs = (mid - core) / np.linalg.norm(mid - core, axis=1)[:, None]
        k = np.degrees(np.arccos((dirs @ way).clip(-1, 1)))
        near = mid[k < k.min() + 2]
        return near[np.linalg.norm(near - core, axis=1).argmax()]
    out['sagittal-suture'] = 'left-parietal-bone', seam(left, right, [0, 0, 1]), 'middle of the seam between the parietal bones, at the top of the head'
    out['coronal-suture'] = 'frontal-bone', seam(front, left, [.55, -.6, .75]), 'middle of the seam between the frontal and the left parietal bone, halfway down the left side'
    out['lambdoid-suture'] = 'occipital-bone', seam(back, left, [.42, .9, .05]), 'middle of the seam between the occipital and the left parietal bone, halfway down the left side'
    return out


# The side each one is best seen from: degrees round from the front toward the body's left, and up. The right side has them mirrored.
VIEW = {
    'vertebral-body': (40, 5), 'spinous-process': (150, 10), 'intervertebral-symphysis': (60, 0), 'lamina': (155, 10), 'pedicle': (80, 0), 'facet-joint': (160, 5),
    'rib-head': (170, 30), 'rib-neck': (170, 35), 'rib-tubercle': (155, 15), 'rib-angle': (160, 0), 'costovertebral-joint': (160, 30), 'sternocostal-joint': (0, 0), 'jugular-notch': (0, 15),
    'external-occipital-protuberance': (180, 0), 'mastoid-process': (110, -5), 'temporomandibular-joint': (90, 0), 'foramen-ovale': (0, -70), 'squamous-suture': (90, 15),
    'sagittal-suture': (180, 60), 'coronal-suture': (45, 35), 'lambdoid-suture': (155, 10),
    'acromion': (120, 50), 'spine-of-scapula': (175, 15), 'shoulder-joint': (-20, 0), 'acromioclavicular-joint': (0, 40), 'sternoclavicular-joint': (0, 10), 'surgical-neck': (45, 0),
    'medial-epicondyle-of-humerus': (-20, 0), 'lateral-epicondyle-of-humerus': (100, 0), 'olecranon': (170, 10), 'head-of-radius': (90, 0), 'proximal-radioulnar-joint': (0, 0), 'elbow-joint': (0, 0), 'wrist-joint': (0, 0),
    'neck-of-femur': (10, 0), 'hip-joint': (10, 0), 'greater-trochanter': (90, 0), 'lateral-epicondyle-of-femur': (90, 0), 'medial-epicondyle-of-femur': (-50, 0), 'adductor-tubercle': (-130, 10), 'knee-joint': (165, 20),
    'carpal-tunnel': (0, 0), 'mediastinum': (0, 0), 'axilla': (20, 0), 'femoral-triangle': (30, 10), 'popliteal-fossa': (180, 0), 'cubital-fossa': (0, 0), 'inguinal-canal': (40, 15),
    'anterior-triangle-of-neck': (25, 0), 'posterior-triangle-of-neck': (90, 10),
    'tibial-tuberosity': (10, 0), 'ischial-tuberosity': (170, 0), 'pubic-symphysis-joint': (0, 20), 'ankle-joint': (-20, 0), 'subtalar-joint': (-60, 0), 'calcaneal-tuberosity': (170, 0), 'tuberosity-of-navicular': (-75, 25),
    'iliac-crest': (90, 15), 'anterior-superior-iliac-spine': (30, 5), 'anterior-inferior-iliac-spine': (40, 0), 'ischial-spine': (-120, 10), 'pubic-tubercle': (15, 15), 'acetabulum': (60, -10),
    'obturator-foramen': (50, 0), 'greater-sciatic-notch': (110, 0), 'lesser-trochanter': (-135, 0), 'linea-aspera': (180, 0), 'medial-condyle-of-femur': (180, -20), 'lateral-condyle-of-femur': (180, -20),
    'medial-condyle-of-tibia': (-50, 10), 'lateral-condyle-of-tibia': (45, 10), 'head-of-fibula': (90, 0), 'medial-malleolus': (-60, 0), 'lateral-malleolus': (90, 0),
    'coracoid-process': (0, 5), 'glenoid-cavity': (75, 0), 'greater-tubercle': (90, 0), 'lesser-tubercle': (20, 0), 'intertubercular-groove': (45, 0), 'trochlea-of-humerus': (0, 0), 'capitulum-of-humerus': (20, 0),
    'radial-tuberosity': (-45, 0), 'styloid-process-of-radius': (60, -10), 'styloid-process-of-ulna': (180, -10), 'coronoid-process-of-ulna': (20, 0),
    'styloid-process-of-temporal-bone': (90, 0), 'zygomatic-arch': (90, 0), 'internal-acoustic-meatus': (-140, 20), 'superior-orbital-fissure': (0, 0), 'foramen-rotundum': (0, 0), 'optic-canal': (25, 5),
    'jugular-foramen': (0, -50), 'carotid-canal': (0, -80), 'stylomastoid-foramen': (30, -70), 'foramen-spinosum': (0, -75), 'foramen-lacerum': (0, -85),
    **dict.fromkeys(['superior-trunk', 'middle-trunk', 'inferior-trunk', 'lateral-cord', 'posterior-cord', 'medial-cord'], (10, 0)),
    'hypoglossal-canal': (45, 0), 'occipital-condyle': (20, -60), 'condylar-process-of-mandible': (90, 10), 'coronoid-process-of-mandible': (90, 0), 'mental-foramen': (50, 0),
    'transverse-process': (90, 15), 'superior-articular-process': (150, 25), 'inferior-articular-process': (160, -10), 'intervertebral-foramen': (90, 0),
    'manubrium': (0, 0), 'xiphoid-process': (0, 0), 'sternal-angle': (30, 0), 'foramen-magnum': (180, -50), 'vertebral-foramen': (0, 75), 'sella-turcica': (30, 60), 'cribriform-plate': (0, 75),
    'pleural-cavity': (90, 0), 'pericardial-cavity': (0, 0), 'peritoneal-cavity': (0, 0),
}


def view(pid):
    az, el = VIEW[pid.replace('left-', '').replace('right-', '')]
    return (-az if pid.startswith('right-') and az != 180 else az), el


def places():
    out = dict(middle())
    for m, s in ((1, 'left'), (-1, 'right')):
        out |= {f'{s}-{k}': v for k, v in {**one_side(m), **plexus(m, s)}.items()}
    return out


if __name__ == '__main__':
    for k, (on, p, how) in places().items():
        print(f'{k:44}{on:30}', *(f'{x:7.1f}' for x in p), ' ', how)
