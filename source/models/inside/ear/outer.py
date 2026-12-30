"""The outer ear: the shell with the thickness of its skin and its plate of cartilage, the skin tube of the canal in two halves, and
the gutter of cartilage round its outer third. Writes tmp/outer.npz (part|tissue|v, f, n). Run after canal.py and bone.py:
python3 models/inside/ear/outer.py [step in mm]"""
import json, os, sys, time
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from contour import Box, contour, distance, even, normals, pack, pieces, volume
from thin import together

HERE = os.path.dirname(os.path.abspath(__file__))
SHAPES = 'research/inside/ear/shapes'
STEP = float(sys.argv[1]) if len(sys.argv) > 1 else .4
from frame import SPLIT  # noqa: E402
t0 = time.time()
say = lambda *a: print(f'{time.time() - t0:5.0f} s', *a, flush=True)
g = json.load(open(f'{SHAPES}/guide-lines.json'))
L = g.get('lines', g)
smooth_min = lambda a, b, k: np.minimum(a, b) - np.maximum(k - abs(a - b), 0) ** 2 / (4 * k)
smooth_max = lambda a, b, k: -smooth_min(-a, -b, k)
ramp = lambda x, a, b: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
out = {}


def keep(part, tissue, v, f, n=None, u=None):
    key = f'{part}|{tissue}'
    out[f'{key}|v'], out[f'{key}|f'] = np.asarray(v, np.float32), np.asarray(f, np.int32)
    out[f'{key}|n'] = np.asarray(normals(np.asarray(v, float), f) if n is None else n, np.float32)
    if u is not None:
        out[f'{key}|u'] = np.asarray(u, np.float32)


inward = lambda v: np.maximum(-cb.at((floor - .22).astype(np.float32), v), (v[:, 0] + 27.5) * 1.2)      # how far in from the skin of the bowl


def tint(far, red):
    """Places in the picture of the skin's color (paint.py): across, how far in past the rim of the canal (mm); up, how much blood shines through."""
    return np.stack([.08 + .84 * np.clip((far + 4) / 9, 0, 1), .08 + .84 * np.clip(red, 0, 1)], 1)


def slope(field, box, v):
    h = np.eye(3) * box.step * .7
    n = np.stack([box.at(field, v + h[k]) - box.at(field, v - h[k]) for k in range(3)], 1)
    return n / np.linalg.norm(n, axis=1, keepdims=True).clip(1e-12)


def finer(v, f):
    """One round of Loop subdivision: four triangles for one, and the surface eased."""
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)
    across = np.concatenate([f[:, 2], f[:, 0], f[:, 1]])
    u, back, count = np.unique(e, axis=0, return_inverse=True, return_counts=True)
    back = back.ravel()
    side = np.stack([np.bincount(back, v[across, d], len(u)) for d in range(3)], 1)
    ends = v[u].sum(1)
    mid = np.where(count[:, None] == 2, .375 * ends + .125 * side, .5 * ends)
    n = np.bincount(u.ravel(), minlength=len(v)).clip(1)
    ring = np.stack([np.bincount(u[:, 0], v[u[:, 1], d], len(v)) + np.bincount(u[:, 1], v[u[:, 0], d], len(v)) for d in range(3)], 1)
    b = (.625 - (.375 + .25 * np.cos(2 * np.pi / n)) ** 2) / n
    w = v * (1 - n * b)[:, None] + ring * b[:, None]
    rim = np.unique(u[count == 1])
    w[rim] = v[rim]
    a, b, c = (len(v) + back[k * len(f):(k + 1) * len(f)] for k in range(3))
    return np.vstack([w, mid]), np.concatenate([np.stack(q, 1) for q in ((f[:, 0], a, c), (f[:, 1], b, a), (f[:, 2], c, b), (a, b, c))])


# ---------------------------------------------------------------- the skin of the shell, out of the head it was scanned on
s = np.load(f'{SHAPES}/fabian-ear/right-ear-on-head.npz')
v, f = s['v'].astype(float) + np.array(L['shell']['move_by'], float), s['f'].astype(int)
f = f[:, ::-1]                                                               # the file has its triangles facing inward
for _ in range(2):
    v, f = finer(v, f)

# ---------------------------------------------------------------- the skin of the canal: it fills the way from the hollow to the bone
K = np.load(f'{HERE}/tmp/canal.npz')
cb = Box(K['low'], K['high'] - .01, float(K['step']))
lumen, height = K['lumen'], K['height']
P = cb.points()
B = np.load(f'{HERE}/tmp/walls.npz')
walls = [(B[f'{h}/v'].astype(float), B[f'{h}/f']) for h in ('front', 'back')]
stone = distance(np.vstack([w[0] for w in walls]), np.vstack([walls[0][1], walls[1][1] + len(walls[0][0])]), cb, 2.4)      # how far from bone, below zero in it
SKIN = np.interp(P[..., 0], [-33, -26, -21, -12], [1.0, 1.0, .55, .32]).astype(np.float32)      # skin of the canal: thick with glands outside, thin on the bone
outer = smooth_max(lumen - np.interp((P[..., 0] + 25.05 + .154 * P[..., 2] + .157 * P[..., 1]) / 1.024, [-.4, 1.4], [-.06, 1.5]) * np.interp(P[..., 0], [-9, -6], [1, .2]), np.interp(abs(P[..., 1] - SPLIT), [.2, .6], [-.07, -.10]) - nd.gaussian_filter(stone, .16 / cb.step), .35).astype(np.float32)      # out to the bone, and behind the cut a hair into it, so that no gap shows
outer = np.minimum(outer, lumen + SKIN - .26).astype(np.float32)             # never thinner than .3, so that no hole opens over a knob of bone
inner = -(lumen + .06 + SKIN)
end_drum = (.10 - height).astype(np.float32)
floor = nd.gaussian_filter(distance(v, f, cb, 4.6), .3 / cb.step) + .22      # the floor of the bowl, below zero under it: the skin of the canal starts a little deeper
START = 2.6                                                                  # so far in reaches the skin of the shell (it runs on into the canal without a border, Gray p. 1034); there the canal as a part of its own begins
start = (START + np.minimum.accumulate(floor, 0) - .22).astype(np.float32)      # the distance is only known near the skin: what lies further in stays below zero
for half, side in (('', SPLIT - .03 - P[..., 1]), ('-front', np.maximum(P[..., 1] - SPLIT - .03, -27 - P[..., 0]))):      # its cut stands a hair in front of that of the bone, which it reaches into
    cv, cf, label = contour([outer, inner, side, end_drum, start], cb)
    shapes = []
    for n_, tissue in enumerate(('canal back', 'canal skin', 'canal cut', 'canal cut+', 'canal cut++')):
        some = label == n_
        if some.sum() > 3:
            a_, b_ = pack(cv, cf[some])
            n = slope((outer, inner)[n_], cb, a_) if n_ < 2 else np.tile([0, 1. if half else -1., 0], (len(a_), 1)) if n_ == 2 else normals(a_, b_)
            shapes.append((tissue, a_, b_, n, tint(inward(a_), np.zeros(len(a_))) if n_ == 1 else None))
    for (tissue, a_, _, n, u), (kept, b_, lock) in zip(shapes, together([q[1:4] for q in shapes], .015)):
        keep('ear-canal' + half, tissue, a_[kept], b_, n[kept], None if u is None else u[kept])
        out[f'ear-canal{half}|{tissue}|s'] = lock
    say('canal' + half, np.bincount(label, minlength=5))

# ---------------------------------------------------------------- the shell
rim = np.hypot(v[:, 1] - v[:, 1].mean(), v[:, 2] - v[:, 2].mean()) > 36      # the head round the ear, as a smooth surface
basis = lambda y, z: np.stack([np.ones_like(y), y, z, y * y / 30, y * z / 30, z * z / 30], 1)
coef = np.linalg.lstsq(basis(v[rim, 1], v[rim, 2]), v[rim, 0], rcond=None)[0]
rise = basis(v[:, 1], v[:, 2]) @ coef - v[:, 0]                              # how far each point stands out from the head
px = .4
grid = np.zeros((130, 180), bool)
origin = np.array([-20., -31.])
rim_ = np.array([[330, 20], [375, 46], [398, 85], [412, 120], [418, 160], [414, 200], [408, 240], [410, 270], [432, 300], [446, 340], [450, 390], [446, 430], [440, 470], [440, 520], [430, 552], [402, 567], [372, 568],
                 [335, 554], [295, 527], [252, 484], [216, 442], [184, 396], [157, 341], [137, 281], [122, 220], [115, 160], [122, 108], [143, 67], [178, 32], [214, 12], [250, 6], [290, 8]], float)
rim_ = np.stack([5 - (rim_[:, 0] - 280) * .1107, 4 + (320 - rim_[:, 1]) * .1107], 1)      # drawn round the ear on its picture from the side: y, z
ry, rz = np.meshgrid(origin[0] + px * np.arange(grid.shape[0]), origin[1] + px * np.arange(grid.shape[1]), indexing='ij')
p1, p2 = rim_, np.roll(rim_, -1, 0)
cross = ((p1[:, 1] > rz[..., None]) != (p2[:, 1] > rz[..., None])) & (ry[..., None] < (p2[:, 0] - p1[:, 0]) * (rz[..., None] - p1[:, 1]) / (p2[:, 1] - p1[:, 1] + 1e-12) + p1[:, 0])
grid = cross.sum(-1) % 2 == 1
edge = nd.gaussian_filter((nd.distance_transform_edt(~grid) - nd.distance_transform_edt(grid)) * px, 1.2 / px)
ys, zs = np.where(edge < 0)
low = np.array([v[:, 0].min() - 2, ys.min() * px + origin[0] - 1, zs.min() * px + origin[1] - 1])
high = np.array([-24.6, ys.max() * px + origin[0] + 1, zs.max() * px + origin[1] + 1])
box = Box(low, high, STEP)
say('shell', box.shape, 'from', low.round(1), 'to', high.round(1))
skin = distance(v, f, box, 4.6)
Y, Z = np.meshgrid(box.axes[1], box.axes[2], indexing='ij')
outline = nd.map_coordinates(edge, [(Y - origin[0]) / px, (Z - origin[1]) / px], order=1)[None].repeat(box.shape[0], 0).astype(np.float32)
Q = box.points()
at = np.clip(cb.index(Q.reshape(-1, 3)), 0, np.array(cb.shape) - 1).T
hole = nd.map_coordinates(lumen, at, order=1).reshape(box.shape)
hole = np.where((Q[..., 0] > cb.low[0]) & (Q[..., 1] > cb.low[1]) & (Q[..., 1] < cb.high[1]) & (Q[..., 2] > cb.low[2]) & (Q[..., 2] < cb.high[2]), hole, 5)
smooth = nd.gaussian_filter(skin, .3 / STEP)
tube_skin = np.interp(Q[..., 0], [-33, -26, -21, -12], [1.0, 1.0, .55, .32])     # as SKIN
face = smooth_max(smooth, -(hole + .06 + tube_skin), 2.4).astype(np.float32)      # it turns into the canal with a round lip
ring = np.maximum(hole + .02, np.minimum(-smooth - START, np.maximum(Q[..., 0] + 26.9, Q[..., 1] - SPLIT)))                               # and runs on as the skin of its first stretch
n = normals(v, f)
flat = (n[:, 0] < np.where(rise < 5, .35, -.05)) & ((v[:, 1] > 1) | (v[:, 2] > 39) | (v[:, 2] < -28))      # the skin of the head behind the shell: from the back of the head on, up to where the skin turns over at the bottom of the groove
part = pieces(np.vstack([f[flat[f].all(1)], np.repeat(np.arange(len(v)), 3).reshape(-1, 3)]), len(v))[-len(v):]
flat &= part == np.bincount(part[flat & (v[:, 1] > 30)]).argmax()
flat |= (rise < 4) & (nd.map_coordinates(edge, [(v[:, 1] - origin[0]) / px, (v[:, 2] - origin[1]) / px], order=1, mode='nearest') > 0)      # and all round the ear
cheek = outline
ys_, zs_ = np.meshgrid(box.axes[1], box.axes[2], indexing='ij')
foot = np.interp(ys_, [-16, -8, -2, 3, 6.5, 7.6, 8.6, 9.6, 10.5, 12.5, 15, 17, 24], [-12, -13.5, -15.5, -15, -12, -8, -7.2, -8.5, -13, -17, -16.5, -11, -5])      # the cartilage ends above the soft lobe: the partner of the tragus in front, a slit, the tail of the rim behind
under = zs_ < foot
under = nd.gaussian_filter((nd.distance_transform_edt(under) - nd.distance_transform_edt(~under)) * STEP, .5 / STEP)
# ---------------------------------------------------------------- the cartilage: one plate under the skin, a gutter round the canal
depth = -smooth
most = nd.gaussian_filter(nd.maximum_filter(np.clip(depth, 0, 3), int(round(4.5 / STEP)) | 1), .8 / STEP)
under_skin = np.clip(most - .57, .22, 1.2)                                   # 1.2 mm of skin on each side, less where the whole shell is thin
out_of_head = (basis(Q[..., 1].ravel(), Q[..., 2].ravel()) @ coef).reshape(box.shape) - Q[..., 0]
plate = smooth_max(np.maximum(under_skin - depth, depth - 2.3 - 4 * ramp(out_of_head, 3, 8)), under[None] * .8, 1.0)
to_shell = np.minimum(cKDTree(v[~flat]).query(Q.reshape(-1, 3), distance_upper_bound=8, workers=3)[0], 8).reshape(box.shape)
plate = smooth_max(plate, to_shell - 2.5 - 2 * ramp(out_of_head, 6, 10), .6)      # it belongs to the skin of the shell: nothing of it runs on under the skin of the head
plate = smooth_max(plate, np.maximum(np.minimum(-12.5 - Z[None], 1.5 - out_of_head), np.minimum.reduce(np.broadcast_arrays(-9.4 - Z[None], 1.5 - out_of_head, Y[None] + 5))), .8)      # nor under the cheek below the bowl
plate = smooth_max(plate, np.minimum.reduce(np.broadcast_arrays(Z[None] - 30.4, 2.2 - out_of_head, Y[None] + 4.2)), .8)      # nor above the shell
plate = smooth_max(plate, cheek + 3.9 - 1.5 * (ramp(Z, 9, 4) * ramp(Z, -13, -8))[None] - 2.2 * (ramp(Y, 6, 0) * ramp(Z, 12, 16))[None], .8)      # the plate of the tragus and the start of the rim reach farther
notch = np.linalg.norm((Q - np.array([-43.0, -10.5, 11.5])) * [.35, 1, 1.1], axis=-1) - 1.5      # the gap between the tragus and the start of the rim [Gray p. 1034]
plate = smooth_max(plate, -notch, 1.)
cart = nd.gaussian_filter(np.maximum(plate, .12 - hole).astype(np.float32), .3 / STEP) - .06
# the gutter, on the finer grid of the canal: it carries on where the bowl ends, and in front and below reaches in to the bone
turn, s_at = K['side'], K['along']
arc = lambda middle, wide: abs((turn - middle + 180) % 360 - 180) * np.radians(1) * 5 - np.radians(wide) * 5
gutter = np.maximum.reduce([.03 - np.maximum(lumen - .0, .05 - stone), lumen - 1.25, -arc(128, 64), P[..., 0] + 19.7, .12 - stone, np.where(P[..., 0] > -28, -9, floor + .9)])      # open above and behind
for back_, wide in ((4.6, .5), (7.4, .45)):                                  # slits in front [Gray p. 1036: two or three]
    gutter = np.maximum(gutter, -np.maximum(abs(s_at - back_ + .25 * np.sin(turn / 25)) - wide, arc(-14, 30)))
gutter = nd.gaussian_filter(gutter.astype(np.float32), .22 / cb.step)
split = P[..., 1] - SPLIT
rest = np.clip(cb.index(Q.reshape(-1, 3)), 0, np.array(cb.shape) - 1).T
near = np.all([(Q[..., k_] > cb.low[k_]) & (Q[..., k_] < cb.high[k_]) for k_ in range(3)], axis=0)
mine = np.where(near, nd.map_coordinates(np.maximum(gutter, np.minimum(-split, P[..., 0] + 27.4)).astype(np.float32), rest, order=1).reshape(box.shape), 5)
cart = nd.gaussian_filter(smooth_min(cart, mine, .4), .3 / STEP) - .10
v3, f3, _ = contour([cart], box)
part = pieces(f3, len(v3))
good = part == np.bincount(part).argmax()
a_, b_ = pack(v3, f3[good])
a_ = even(a_, b_, 14)                                                       # takes the teeth off its thin edges
keep('ear-cartilage', 'cartilage', a_, b_)
out['ear-cartilage|cartilage|s'] = np.clip(box.at(out_of_head.astype(np.float32), a_) / 5 + .3, 0, 1).astype(np.float32)      # keeps its points close together where the shadow of the shell ends on it
say('cartilage', good.sum(), 'triangles; other pieces left out', (~good).sum())
# ---------------------------------------------------------------- the shell: cut off along the smooth surface of the head, with a strip of cheek in front; the bowl that dips into the head keeps its wall
front = (ramp(Y, -3, -8) * ramp(Z, 20, 14) * ramp(Z, -21, -17))[None]
base = 1.3 - 4.5 * front - out_of_head                                       # below zero in what stands out from the head by this much
low_ = (rise < 1.7) & (abs(v[:, 1]) < 10.5) & (v[:, 2] > -12) & (v[:, 2] < 33) & (nd.map_coordinates(edge, [(v[:, 1] - origin[0]) / px, (v[:, 2] - origin[1]) / px], order=1, mode='nearest') < 0)
piece = pieces(np.vstack([f[low_[f].all(1)], np.repeat(np.arange(len(v)), 3).reshape(-1, 3)]), len(v))[-len(v):]      # one entry for each point
deepest = np.where(low_, v[:, 0], -99).argmax()
bowl = v[low_ & (piece == piece[deepest])]                                   # what one gets to from its bottom without climbing out
wall = np.maximum(-(smooth + 1.15), cKDTree(bowl).query(Q.reshape(-1, 3), distance_upper_bound=4, workers=3)[0].clip(0, 4).reshape(box.shape) - 1.9)
fields = [face, smooth_min(smooth_min(base, wall, .5), ring, .3), outline, np.minimum(.05 - cart, -smooth - .3)]
v2, f2, label = contour([q.astype(np.float32) for q in fields], box)
part = pieces(f2, len(v2))
main = part == np.bincount(part).argmax()
a_, b_ = pack(v2, f2[main & (label == 0)])
c_, d_ = pack(v2, f2[main & (label > 0)])
w_ = np.vstack([a_, c_])
past = np.where(box.at(hole.astype(np.float32), w_) < .4, -box.at(smooth, w_), -np.minimum(box.at(hole.astype(np.float32), w_), 4) - .6)      # how far in from the skin of the bowl; outside the canal, how far from its rim (below zero)
past = np.maximum(past, -4)
blush = .55 * np.maximum(ramp(box.at(outline, w_), -6.5, -1) * ramp(w_[:, 1], -4, 2), .8 * ramp(w_[:, 2], -14, -22))      # a little more blood in the rim and the lobe
keep('outer-ear', 'shell skin', w_, np.vstack([b_, d_ + len(a_)]), np.vstack([slope(face, box, a_), normals(c_, d_)]), tint(past, blush))      # one shape with a crease where it is cut
size = np.ptp(v2[f2[main & (label == 0)].ravel()], axis=0)
say('shell', main.sum(), 'triangles; whole piece', size.round(1), 'the ear itself', (np.array([(grid.any(0)).sum(), (grid.any(1)).sum()]) * px).round(1), 'other pieces', np.sort(np.bincount(part))[-4:-1])

v3, f3, label = contour([gutter, split, -27.5 - P[..., 0]], cb)
part = pieces(f3, len(v3))
good = part == np.bincount(part).argmax()
a_, b_ = pack(v3, f3[good])
keep('ear-cartilage-front', 'cartilage', a_, b_)
say('its front half', good.sum(), 'triangles')
np.savez(f'{HERE}/tmp/outer.npz', **out)
