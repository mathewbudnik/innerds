"""The block of temporal bone in two halves, out of the scan of OpenEar specimen ZETA (0.15 mm), and the net of fine vessels
on the skin that lines its hollows. Writes tmp/bone.npz and tmp/walls.npz. Run from the project folder: python3 models/inside/ear/bone.py [step in mm]"""
import json, os, sys, time
import numpy as np
from scipy import ndimage as nd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from contour import Box, contour, distance, divide, line_distance, normals, pack, pieces
from thin import together
from vessels import vessels  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SHAPES = 'research/inside/ear/shapes'
STEP = float(sys.argv[1]) if len(sys.argv) > 1 else .3
from frame import SPLIT  # noqa: E402
BONE = 139                                                                   # what is bone in the 8-bit scan
t0 = time.time()
say = lambda *a: print(f'{time.time() - t0:5.0f} s', *a, flush=True)

scan = np.load(f'{SHAPES}/openear-zeta/scan-0.15mm.npz')
raw, low, h = scan['zyx'].transpose(2, 1, 0), scan['origin'], float(scan['spacing'])
box = Box((-31, -13.2, -13.6), (17.4, 24.6, 13.6), STEP)
grid = np.stack(np.meshgrid(*[(box.axes[k] - low[k]) / h for k in range(3)], indexing='ij'))
fine = nd.gaussian_filter(raw.astype(np.float32), .55 * max(1, STEP / h * .8))
ct = nd.map_coordinates(fine, grid, order=1, mode='nearest').astype(np.float32)
del fine, grid
wide = nd.gaussian_filter(ct, 1.0 / STEP)
ct += .45 * np.clip(ct - wide, 0, 60) * (ct < 175)                           # thin walls came out too faint in the scan: help them
say('scan read', box.shape)

g = json.load(open(f'{SHAPES}/guide-lines.json'))
L = g.get('lines', g)
canal = line_distance(L['ear-canal']['points'], box, 9)
K = np.load(f'{HERE}/tmp/canal.npz')
at = (np.stack(np.meshgrid(*box.axes, indexing='ij')).reshape(3, -1) - K['low'][:, None]) / float(K['step'])
lumen, height = (nd.map_coordinates(K[q], at, order=1, mode='constant', cval=9.).reshape(box.shape).astype(np.float32) for q in ('lumen', 'height'))
R = json.load(open(f'{HERE}/tmp/hollow.json'))
at = (np.stack(np.meshgrid(*box.axes, indexing='ij')).reshape(3, -1) - np.array(R['low'])[:, None]) / R['step']
form = nd.map_coordinates(np.load(f'{HERE}/tmp/shell.npy'), at, order=1, mode='constant', cval=2.).reshape(box.shape).astype(np.float32)      # below zero in the bony form of the inner ear
del at
nerve_canal = line_distance([[2.5, .6, 1.6], [6, 1.4, 1.6], [10, 2.2, 1.4], [15.5, 3.2, .8]], box, 6)
x, y, z = np.meshgrid(*box.axes, indexing='ij', sparse=True)

# ---- the flat sides of the block, each a plane: beyond it there is nothing
lateral = (-25.55 - .154 * z - .157 * y + .5 - x) / 1.024
back = (y - (25.56 + .214 * x + .0087 * z - 1.8)) / 1.023
bottom = -12.55 - z + 0 * x + 0 * y
medial = (x - .52 * y - 14.9) / 1.127
sides = [np.broadcast_to(p, box.shape).astype(np.float32) for p in (lateral, back, bottom, medial)]

# ---- bone, less what lies in it as parts of their own
solid = BONE - ct
for name in ('hammer', 'anvil', 'stirrup'):
    s = np.load(f'{SHAPES}/openear-zeta/{name}.npz')
    d = distance(s['v'].astype(float), s['f'].astype(int), box, 1.2)
    solid = np.where(d < .45, np.maximum(solid, (.45 - d) * 60), solid)      # the ear bones are parts of their own

# ---- fill: closed pores, tiny ones, and all that lies deep behind a cut
inside_block = np.all([p < 0 for p in sides], axis=0)
air = (solid > 0) & inside_block
r = lambda mm: max(1, int(round(mm / STEP)))
ball = lambda mm: np.linalg.norm(np.stack(np.meshgrid(*[np.arange(-r(mm), r(mm) + 1)] * 3)), axis=0) <= mm / STEP + .2
hold = np.pad((solid < 0) | ((lumen < .5) & (height < 2.5)), r(4), constant_values=False)      # the drum closes the canal
far = nd.distance_transform_edt(~hold) * STEP                                # how far to the next bone
closed = nd.distance_transform_edt(far < 2.6) * STEP > 2.6                   # what a ball of 2.6 mm cannot get into
k = r(4)
closed = closed[k:-k, k:-k, k:-k]
outside = ~closed & ~(form < .1)
say('outer shape found')
rng = np.random.default_rng(3)
wave = nd.zoom(rng.standard_normal([max(4, int(q * STEP / 1.4) + 2) for q in box.shape]).astype(np.float32), [q / max(4, int(q * STEP / 1.4) + 2) for q in box.shape], order=1)[:box.shape[0], :box.shape[1], :box.shape[2]]
floor = 1.7 + .5 * wave                                                      # pores are cut off this deep below a cut face
big = nd.distance_transform_edt(solid > 0) * STEP
big = nd.distance_transform_edt(big < 1.15) * STEP < 1.15                    # room for a ball of 1.15 mm
main, count = nd.label(big & (solid > 0) & inside_block)
seed = main[tuple(np.round(box.index([-7.5, 1.5, 5.5])).astype(int))]        # the upper room of the middle ear
say('rooms', count, 'middle ear is room', seed)
room = (main == seed) if seed else np.zeros(box.shape, bool)
keep = (room & (y < 8.5)) | outside | (canal < 5.6) | (nerve_canal < 3.4)
near_room = nd.distance_transform_edt(~keep) * STEP
deep = np.minimum(np.broadcast_to(abs(y - SPLIT), box.shape) - floor, np.minimum.reduce([-p for p in sides]) - .5 * floor)      # the sides are seen less
plug = np.where((deep > 0) & (near_room > .9), -np.minimum(deep, near_room - .9) * 60, 1e3)
solid = np.minimum(solid, plug)
seal = nd.distance_transform_edt(closed) * STEP                              # how deep below the outer shape
gz = np.gradient(nd.gaussian_filter(closed.astype(np.float32), .8 / STEP), STEP, axis=2)
up = nd.maximum_filter((gz < -.12).astype(np.uint8), r(.5) * 2 + 1) > 0
thick = .5 * np.clip((y - 10) / 6, 0, 1)                                   # behind, where the scan ends in a slit under the roof, more
solid = np.where(up & (seal > 0) & (nerve_canal > 5) & (canal > 7), np.minimum(solid, (abs(seal - .3 - thick) - .28 - thick) * 60), solid)   # close the holes the scan has in paper-thin roofs
part, count = nd.label(solid < 0)
size = np.bincount(part.ravel())
crumbs = np.isin(part, np.flatnonzero(size < 40 / STEP ** 3 * .1)) & (part > 0)
solid[crumbs] = 8
part, count = nd.label((solid > 0) & np.all([p < STEP * 1.5 for p in sides], axis=0) & (form > .05))
size = np.bincount(part.ravel())
touches = np.zeros(count + 1, bool)
cut = np.minimum.reduce([abs(p) for p in sides] + [np.broadcast_to(abs(y - SPLIT), box.shape)]) < STEP * .8
touches[np.unique(part[cut])] = True
touches[np.unique(part[keep & (part > 0)])] = True
lost = (part > 0) & (~touches[part] | (size[part] < .25 / STEP ** 3))
solid[lost] = -8
solid = nd.gaussian_filter(solid, .9 * .2 / STEP)
form_gap = (.06 - form) * 40                                                 # room for the bony form of the inner ear, and a hair more
solid = np.maximum(solid, np.where(height > .3, (.30 - lumen) * 40, -99))      # and for the canal with its skin
say('filled; crumbs', int(crumbs.sum()), 'closed pores', int(lost.sum()))

# ---- which hollow a wall looks into: 0 the open (outer surfaces, canals of nerves), 1 the lined rooms, 2 the ear canal
kind = np.where(outside, 0, 1).astype(np.uint8)
hollow, _ = nd.label((solid > 0) & (nerve_canal < 4.2))
kind[nd.binary_dilation(np.isin(hollow, np.unique(hollow[(nerve_canal < .8) & (hollow > 0)])), iterations=r(.5))] = 0
hollow, _ = nd.label((solid > 0) & (lumen < 2.6) & (height > .3))      # up to the drum's ring
kind[nd.binary_dilation(np.isin(hollow, np.unique(hollow[(lumen < 0) & (hollow > 0)])), iterations=r(.4))] = 2
share = [nd.gaussian_filter((kind == q).astype(np.float32), .45 / STEP) for q in range(3)]
kind = np.argmax(share, axis=0)                                              # with smooth borders
out = {}
soft = nd.gaussian_filter(solid / 40, .28 / STEP).astype(np.float32)         # for the way the surface faces: a wet skin evens out what is small
slope = [nd.gaussian_filter(soft, .6, order=np.eye(3, dtype=int)[q]) for q in range(3)]
rng = np.random.default_rng(12)
block = np.maximum.reduce(sides)
walls = {}
for half, plane in (('front', np.broadcast_to(y - SPLIT, box.shape).astype(np.float32)), ('back', np.broadcast_to(SPLIT - y, box.shape).astype(np.float32))):
    v, f, label = contour([solid / 40, form_gap / 40, plane, *sides], box)
    part = pieces(f, len(v))
    size = np.bincount(part)
    big_ones = np.isin(part, np.flatnonzero(size > 300 * (.3 / STEP) ** 2))
    f, label = f[big_ones], label[big_ones]
    v, f, _ = pack(v, f, v)
    q = lambda k: box.at(share[k], v + .4 * normals(v, f))                   # the triangles are cut where one kind ends and the next begins
    v, f, room_, label = divide(v, f, q(1) - np.maximum(q(0), q(2)), label)
    v, f, canal_, room_, label = divide(v, f, q(2) - q(0), room_, label)
    where = np.where(label == 0, np.where(room_, 1, np.where(canal_, 2, 0)), np.where(label == 1, 3, label + 2))      # 3 the bed of the inner ear, 4 the parting, 5 to 8 the sides
    n_f = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n_f /= np.linalg.norm(n_f, axis=1, keepdims=True).clip(1e-12)
    n = np.stack([nd.map_coordinates(q, box.index(v).T, order=1, mode='nearest') for q in slope], 1)
    n /= np.linalg.norm(n, axis=1, keepdims=True).clip(1e-9)
    # the vessels of the lining
    c = v[f].mean(1)
    large = nd.zoom(nd.binary_opening((solid > 0)[::2, ::2, ::2], iterations=max(1, r(.55) // 2)), 2, order=0)      # only in rooms, not in pores
    at = tuple(np.clip(np.round(box.index(c + n_f * .3)).astype(int), 0, np.array(large.shape) - 1).T)
    near = np.flatnonzero((where == 1) & (abs(c[:, 1] - SPLIT) < 9) & (c[:, 2] < 11) & large[at])
    seeds = c[rng.choice(near, 60 if half == 'back' else 26, replace=False)]
    side = 1 if half == 'back' else -1
    inside = lambda p: ((p[:, 1] - SPLIT) * side > .12) & (box.at(block, p) < -.15) & (kind[tuple(np.clip(np.round(box.index(p)).astype(int), 0, np.array(box.shape) - 1).T)] == 1)
    vv, vf, vn = vessels(soft, box, seeds, rng, ok=inside)
    out |= {f'{half}/vessel v': vv.astype(np.float32), f'{half}/vessel f': vf.astype(np.int32), f'{half}/vessel n': vn.astype(np.float32)}
    say('vessels', len(vf), 'triangles')
    walls |= {f'{half}/v': v.astype(np.float32), f'{half}/f': f[where < 3].astype(np.int32)}      # outer.py fits the skin of the canal to these
    V, F, N, K_, S, at = [], [], [], [], [], 0                               # thinned as one, so that no gap opens between the kinds of wall
    shapes = []
    for k in np.unique(where):
        used, tri = np.unique(f[where == k], return_inverse=True)
        tri = tri.reshape(-1, 3)
        n_ = n[used]
        if k > 3:                                                            # a flat face
            c = np.cross(v[used][tri[:, 1]] - v[used][tri[:, 0]], v[used][tri[:, 2]] - v[used][tri[:, 0]]).sum(0)
            n_ = np.tile(c / np.linalg.norm(c), (len(used), 1))
        shapes.append((k, v[used], tri, n_))
    p_ = np.vstack([q[1] for q in shapes])
    still = (abs(p_[:, 1] - SPLIT) < .01) & (abs(box.at(form_gap / 40, p_)) < .03)      # the round openings in the cut face through which the inner ear shows
    for (k, v_, _, n_), (kept, tri, lock) in zip(shapes, together([q[1:] for q in shapes], .015, still=still)):
        V.append(v_[kept]); N.append(n_[kept]); S.append(lock); F.append(tri + at); K_.append(np.full(len(tri), k))
        at += len(kept)
    v, n, f, where = np.vstack(V), np.vstack(N), np.vstack(F), np.concatenate(K_)
    out |= {f'{half}/n': n.astype(np.float32), f'{half}/v': v.astype(np.float32), f'{half}/f': f.astype(np.int32), f'{half}/kind': where.astype(np.int8), f'{half}/lock': np.concatenate(S)}
    say(half, len(v), 'points', len(f), 'triangles', np.bincount(where))
np.savez(f'{HERE}/tmp/bone.npz', **out)
np.savez(f'{HERE}/tmp/walls.npz', **walls)
