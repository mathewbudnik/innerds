"""The middle ear: drum, the three ear bones, their two muscles, the Eustachian tube and the nerves around them.
Writes tmp/middle.npz (part|tissue|v, f, n and, where it has them, u places in a picture, s share of the second color, d way of the
fibers). Run after inner.py and soft.py: python3 models/inside/ear/middle.py"""
import json, os, sys, time
import numpy as np
from scipy import ndimage as nd
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from contour import Box, contour, distance, line_distance, normals, pack, pieces, volume
from frame import kidney
from rods import carried, flow, rod, unit
from vessels import vessels

HERE = os.path.dirname(os.path.abspath(__file__))
SHAPES = 'research/inside/ear/shapes'
t0 = time.time()
say = lambda *a: print(f'{time.time() - t0:5.0f} s', *a, flush=True)
g = json.load(open(f'{SHAPES}/guide-lines.json'))
L = g.get('lines', g)
line = lambda name: np.array(L[name]['points'], float)
smooth_min = lambda a, b, k: np.minimum(a, b) - np.maximum(k - abs(a - b), 0) ** 2 / (4 * k)
smooth_max = lambda a, b, k: -smooth_min(-a, -b, k)
out = {}


def keep(part, tissue, v, f, n=None, **more):
    key = f'{part}|{tissue}'
    while f'{key}|v' in out:
        key += '+'
    v = np.asarray(v, float)
    out[f'{key}|v'], out[f'{key}|f'] = v.astype(np.float32), np.asarray(f, np.int32)
    out[f'{key}|n'] = np.asarray(normals(v, f) if n is None else n, np.float32)
    for k, a in more.items():
        out[f'{key}|{k}'] = np.asarray(a, np.float32)


def scan(name):
    s = np.load(f'{SHAPES}/openear-zeta/{name}.npz')
    return s['v'].astype(float), s['f'].astype(int)


# ---------------------------------------------------------------- the ear bones
AXIS, LONG = unit([-.926, -.209, -.313]), unit([.23, -.973, -.031])          # out of the oval window; along its plate, forward
LONG = unit(LONG - AXIS * (LONG @ AXIS))
SHORT = np.cross(AXIS, LONG)
PLATE = np.array([-1.99, .42, .17])                                          # middle of the plate
b = Box((-6.4, -1.8, -2.4), (-1.2, 2.6, 1.4), .035)
P = b.points() - PLATE
x, y, h = P @ LONG, P @ SHORT, P @ AXIS                                      # along the plate, across it, away from the window
plate = np.maximum(kidney(x, y, 1.48, .735), abs(h) - .15 + .08 * np.clip(1.25 - np.hypot(x / 1.3, y / .6), 0, 1) * (h > 0))      # .3 thick at its rim, dished in the middle
bow = {1: PchipInterpolator([0, .5, 1.1, 1.7, 2.2, 2.6, 3.0], [1.12, 1.10, .98, .74, .44, .15, .10]), -1: PchipInterpolator([0, .5, 1.1, 1.7, 2.2, 2.6, 3.0], [1.06, 1.24, 1.26, 1.04, .62, .20, .10])}      # an arch: the front leg straighter, the back leg bowed [Gray p. 1045, fig. 918 A]
arch = np.full(b.shape, 9., np.float32)
for sign, r0, r1 in ((1, .33, .24), (-1, .36, .27)):      # the front leg finer, the back leg stouter
    c = sign * bow[sign](np.clip(h, 0, 3))
    r = np.interp(h, [0, .3, 1.2, 2.2, 3], [r0 * 1.15, r0, r1, r1 * .95, r1])
    mid = -.12 * np.clip(1 - h / 1.5, 0, 1)                                 # they stand along the middle of the kidney
    d = np.sqrt((x - c) ** 2 + ((y - mid) * .92) ** 2)
    pipe = abs(d - (r - .055)) - .055                                        # a wall .11 thick [Bradel: .10 to .13]
    open_ = (c - x) * sign - r * .02                                         # the gutter opens toward the other leg
    leg = smooth_max(smooth_max(pipe, open_, .06), np.maximum(-h, h - 2.75), .05)
    arch = smooth_min(arch, leg, .06)
neck = (np.sqrt((x / .34) ** 2 + (y / .27) ** 2 + ((h - 2.72) / .52) ** 2) - 1) * .32
head = smooth_max((np.sqrt((x / .44) ** 2 + (y / .37) ** 2) - 1) * .37, abs(h - 3.05) - .20, .12)
head = smooth_max(head, -(np.sqrt(x ** 2 + y ** 2 + (h - 4.05) ** 2) - .86), .04)      # its hollow face
stirrup = smooth_min(smooth_min(arch, plate, .12), smooth_min(neck, head, .22), .10)
v, f, _ = contour([nd.gaussian_filter(stirrup.astype(np.float32), .7)], b)
keep('stirrup', 'ear bone', v, f)
hh = (v - PLATE) @ AXIS
say('stirrup', len(f), 'triangles; high', round(float(np.ptp(hh)), 2), 'plate', np.ptp((v - PLATE)[hh < .1] @ LONG).round(2), 'x', np.ptp((v - PLATE)[hh < .1] @ SHORT).round(2), 'volume', round(float(volume(v, f)), 2))
b = Box((-10.4, -5.4, -4.6), (-4.2, 1.8, 4.5), .07)
va, fa = scan('anvil')
vh, fh = scan('hammer')
A, H = distance(va, fa, b, .8), distance(vh, fh, b, .8)
gap = (A - H) / 2                                                            # a hair of .05 between the two at the joint
tip = np.array([-5.43, -.60, -1.36])
top = PLATE + AXIS * 3.27                                                    # the face of the stirrup's head
knob = line_distance(np.linspace(tip + [-.12, 0, .1], top + AXIS * .16, 9), b, .9, np.linspace(.34, .30, 9))
flat = -((b.points() - (top + AXIS * .03)) @ AXIS)
A2 = smooth_max(smooth_max(smooth_min(A, knob, .16), flat, .05), gap + .025, .04)
H2 = smooth_max(H, .025 - gap, .04)
for name, field in (('anvil', A2), ('hammer', H2)):
    v, f, _ = contour([nd.gaussian_filter(field.astype(np.float32), .6)], b)
    k = pieces(f, len(v))
    v, f = pack(v, f[k == np.bincount(k).argmax()])
    keep(name, 'ear bone', v, f)
    rng = np.random.default_rng(4)
    vv, vf, vn = vessels(nd.gaussian_filter(field.astype(np.float32), .6), b, v[rng.choice(np.flatnonzero(v[:, 2] > -.6), 9, replace=False)], rng, length=3.4, wide=.03, step=.16, bend=.12, fork=.08, ok=lambda p: (abs(b.at(gap, p)) > .3) & (p[:, 2] > -1.2))
    lift = nd.gaussian_filter(field.astype(np.float32), 1.)
    up_ = np.stack([b.at(lift, vv + e * .1) - b.at(lift, vv - e * .1) for e in np.eye(3)], 1)
    vv = vv + .014 * unit(up_)
    keep(name, 'lining vessel', vv, vf, vn, s=rng.random(len(vv)))                                  # a few hair vessels in the skin that covers it
    u = np.linalg.svd(v - v.mean(0), full_matrices=False)[2]
    say(name, len(f), 'longest', np.ptp((v - v.mean(0)) @ u[0]).round(2), 'volume', volume(v, f).round(1))
vh, fh = out['hammer|ear bone|v'].astype(float), out['hammer|ear bone|f']

# ---------------------------------------------------------------- the drum: one clean funnel through the middle of the scanned slab
OUT = unit([-.67, -.47, -.58])
C = np.array([-6.25, -2.81, -4.31])
UP = unit(np.array([0, 0, 1]) - OUT * OUT[2])
RIGHT = np.cross(UP, OUT)                                                    # seen from the canal: to the right is forward (a right ear)
vd, fd = scan('eardrum')
q = vd - C
X, Y, Z = q @ RIGHT, q @ UP, q @ OUT
th, rr = np.arctan2(Y, X), np.hypot(X, Y)
sectors = np.linspace(-np.pi, np.pi, 73)
edge = np.array([np.percentile(rr[(th >= lo) & (th < hi)], 97) for lo, hi in zip(sectors[:-1], sectors[1:])])
F = np.fft.rfft(nd.median_filter(edge, 5, mode='wrap'))
F[5:] = 0
edge = np.fft.irfft(F, 72)
rim = lambda a: np.interp(a, sectors[:-1] + np.pi / 72, edge, period=2 * np.pi)
umbo = np.array([-4.39, -3.21, -3.91]) - C
ux, uy, uz = umbo @ RIGHT, umbo @ UP, umbo @ OUT
handle = vh[(vh[:, 2] < -.6)]
hq = handle - C
touch = (hq @ OUT)                                                           # the handle's outer face lies on the drum
cell = {}
for i, (a, c_, z_) in enumerate(zip(hq @ RIGHT, hq @ UP, touch)):
    k = (round(a / .3), round(c_ / .3))
    if k not in cell or z_ > cell[k][2]:
        cell[k] = (a, c_, z_)
hx, hy, hz = np.array(list(cell.values())).T
hz_top = np.where(hy > 2.6, hz, -9).argmax()                                 # the short process
say('drum: umbo at', ux.round(2), uy.round(2), uz.round(2), 'rim', edge.min().round(2), 'to', edge.max().round(2))


def basis(x, y):
    """Smooth functions over the disk, and a cone about the umbo."""
    s = rim(np.arctan2(y, x))
    a, c_ = x / s, y / s
    r = np.hypot(a, c_)
    t = np.arctan2(c_, a)
    cone = np.sqrt((x - ux) ** 2 + (y - uy) ** 2 + .25)
    return np.stack([np.ones_like(r), a, c_, r ** 2, r ** 2 * np.cos(2 * t), r ** 2 * np.sin(2 * t), r ** 3 * np.cos(t), r ** 3 * np.sin(t), r ** 4, r ** 3 * np.cos(3 * t), r ** 3 * np.sin(3 * t), cone], 1)


ok = rr < rim(th) * 1.0
Bm = np.vstack([basis(X[ok], Y[ok]), 14 * basis(hx, hy), 40 * basis(np.array([ux]), np.array([uy]))])
rhs = np.concatenate([Z[ok], 14 * (hz + .07), [40 * uz]])
coef, *_ = np.linalg.lstsq(Bm, rhs, rcond=None)
sheet = lambda x, y: basis(x, y) @ coef
nr, nt = 34, 96
rad = np.concatenate([[0], np.linspace(.04, 1, nr - 1)])
ang = np.arange(nt) / nt * 2 * np.pi
s = rad[1:, None] * rim(ang)[None]
gx, gy = (np.concatenate([[0], (s * q(ang)).ravel()]) + u_ * (1 - np.append(0, np.repeat(rad[1:], nt))) for q, u_ in ((np.cos, ux), (np.sin, uy)))      # in rays from the umbo
base = C + gx[:, None] * RIGHT + gy[:, None] * UP
gz = sheet(gx, gy)
knob = np.where(hy > 2.6, .20 * np.exp(-((hy - hy[hz_top]) ** 2 + (hx - hx[hz_top]) ** 2) / .5), 0)      # the short process presses it outward more than the rest of the handle
tent = (hz[None] + .075 + knob - 1.1 * ((gx[:, None] - hx) ** 2 + (gy[:, None] - hy) ** 2)).max(1)      # it bulges a little over the short process and the tip of the handle
over = tent - gz
gz = gz + np.where(over > -.12, (np.sqrt(over ** 2 + .003) + over) / 2, 0) * (np.hypot(gx, gy) < .93 * rim(np.arctan2(gy, gx)))
f = [np.stack([np.zeros(nt, int), 1 + np.arange(nt), 1 + (np.arange(nt) + 1) % nt], 1)]
for i in range(nr - 2):
    a, c_ = 1 + i * nt + np.arange(nt), 1 + i * nt + (np.arange(nt) + 1) % nt
    f += [np.stack([a, a + nt, c_ + nt], 1), np.stack([a, c_ + nt, c_], 1)]
f = np.concatenate(f)
face = base + gz[:, None] * OUT
n = normals(face, f)
if (n @ OUT).sum() < 0:
    f, n = f[:, ::-1], -n
picture = np.stack([gx, gy], 1) / 13 + .5                                    # places in the picture of the drum: 13 mm wide
half = .05                                                                   # .1 thick in all [look.md]
v2 = np.vstack([face + n * half, face - n * half])
f2 = np.vstack([f, f[:, ::-1] + len(face)])
last = 1 + (nr - 2) * nt + np.arange(nt)
nx = np.roll(last, -1)
f2 = np.vstack([f2, np.stack([last, last + len(face), nx + len(face)], 1), np.stack([last, nx + len(face), nx], 1)])
if volume(v2, f2) < 0:
    f2 = f2[:, ::-1]
# the bright wedge that every lamp draws on a living drum, from the umbo down and forward: a lighter piece of its outer side, with paler edges
ray = np.concatenate([np.arange(nt)] + [np.tile(np.arange(nt), 2)] * (nr - 2))      # which ray and which ring each of its triangles lies in
hoop = np.concatenate([np.zeros(nt, int)] + [np.full(2 * nt, i + 1) for i in range(nr - 2)])
way = np.unwrap(np.arctan2(gy[last] - uy, gx[last] - ux))
off = abs((np.degrees((way + np.append(way[1:], way[0] + 2 * np.pi)) / 2) + 49 + 180) % 360 - 180)
lit = np.zeros(len(f2), int)
lit[:len(f)] = np.where((hoop > 2) & (hoop < 23) & (off[ray] < 16), np.where(off[ray] < 8, 2, 1), 0)
n2, p2 = np.vstack([n, -n]), np.vstack([picture, picture])
border = np.intersect1d(f2[lit == 0], f2[lit > 0])
for k, tissue in enumerate(('drum', 'light edge', 'light')):
    used, tri = np.unique(f2[lit == k], return_inverse=True)
    keep('eardrum', tissue, v2[used], tri.reshape(-1, 3), n2[used], **(dict(u=p2[used], s=np.isin(used, border).astype(float)) if k == 0 else dict(s=np.random.default_rng(k).random(len(used)))))      # `s`: the points of the border stay
ring_path = face[last]
arc = np.degrees(ang)
notch = np.clip(np.minimum(abs((arc - 78 + 180) % 360 - 180) / 26, 1.6) - .55, 0, 1)      # the ring is open at the top, above the short process
wr = .10 + .17 * notch
t_ = unit(np.roll(ring_path, -1, 0) - np.roll(ring_path, 1, 0))
a_ = unit(np.cross(t_, OUT))
q = np.arange(10) / 10 * 2 * np.pi
v = (ring_path[:, None] + (np.cos(q)[None] * wr[:, None])[..., None] * a_[:, None] + (np.sin(q)[None] * wr[:, None] * .8)[..., None] * np.cross(a_, t_)[:, None]).reshape(-1, 3)
i, j = np.meshgrid(np.arange(nt), np.arange(10), indexing='ij')
p_, q_, r_, s_ = i * 10 + j, i * 10 + (j + 1) % 10, (i + 1) % nt * 10 + (j + 1) % 10, (i + 1) % nt * 10 + j
f = np.stack([p_, q_, r_, p_, r_, s_], -1).reshape(-1, 3)
keep('eardrum', 'ring', v, f if volume(v, f) > 0 else f[:, ::-1])
d_, _ = cKDTree(handle).query(face)
say('drum', len(f2), 'triangles; depth', (gz[last].mean() - gz[np.hypot(gx - ux, gy - uy).argmin()]).round(2), 'nearest to the handle', d_.min().round(3), 'size', np.ptp(face[last] @ RIGHT).round(1), np.ptp(face[last] @ UP).round(1))

# ---------------------------------------------------------------- the Eustachian tube: a bony third, then a hook of cartilage closed by membrane
H = L['hearing-tube']
pts = np.array(H['points'], float)
path, k = flow(np.vstack([pts[0] + unit(pts[0] - pts[1]) * .6, pts]), 120, .3)
t, a, u = carried(path, (0, 0, 1))
if (a[60] @ [1, 1, 0]) < 0:                                                  # `a` points inward and back, where the plate of cartilage stands
    a = -a
neck_k = k[np.linalg.norm(path - np.array(H['isthmus']), axis=1).argmin()]
at_ = lambda x, y: np.interp(k, np.concatenate([[0, neck_k * .5, neck_k, neck_k + 4, neck_k + 14], [k[-1]]]), y)
slit_u, slit_a = at_(0, [1.45, 1.25, .62, 1.3, 2.6, 4.1]), at_(0, [1.35, 1.1, .55, .32, .42, 1.1])      # half its height and width: 2.4 wide in the bone, 1.2 at the neck [Udagatti]; a slit in the cartilage
skin_ = at_(0, [.28, .28, .32, .55, .85, 1.1])                              # lining, thicker with glands toward the throat [Gray p. 1043]


def swept(sections, close=True):
    """A closed shape through outlines given at each point of the tube: (across, up) in mm."""
    m = len(sections[0])
    v = np.concatenate([path[i] + q[:, :1] * a[i] + q[:, 1:] * u[i] for i, q in enumerate(sections)])
    n = len(sections)
    i, j = np.meshgrid(np.arange(n - 1), np.arange(m), indexing='ij')
    p, q, r, s_ = i * m + j, i * m + (j + 1) % m, (i + 1) * m + (j + 1) % m, (i + 1) * m + j
    return v, np.stack([p, q, r, p, r, s_], -1).reshape(-1, 3), m


ang = np.arange(40) / 40 * 2 * np.pi
egg = lambda ha, hu, p=2.3: np.stack([ha * np.sign(np.cos(ang)) * abs(np.cos(ang)) ** (2 / p), hu * np.sign(np.sin(ang)) * abs(np.sin(ang)) ** (2 / p)], 1)
bend = lambda q, h: q + np.stack([-.22 * h * ((q[:, 1] / h) ** 2 - .3), 0 * q[:, 1]], 1)      # the slit is bowed a little
hole = [bend(egg(slit_a[i], slit_u[i]), slit_u[i]) for i in range(len(k))]
wall = [bend(egg(slit_a[i] + skin_[i], slit_u[i] + skin_[i]), slit_u[i] + skin_[i]) for i in range(len(k))]
vi, fi, m = swept(hole)
vo, fo, m = swept(wall)
v = np.vstack([vo, vi])
j = np.arange(m)
j2 = (j + 1) % m
n0 = len(vo)
ring_a = np.vstack([np.stack([j, n0 + j2, j2], 1), np.stack([j, n0 + j, n0 + j2], 1)])
e = n0 - m
ring_b = np.vstack([np.stack([e + j, e + j2, n0 + e + j2], 1), np.stack([e + j, n0 + e + j2, n0 + e + j], 1)])
f = np.vstack([fo, fi[:, ::-1] + n0, ring_a, ring_b])
if volume(v, f) < 0:
    f = f[:, ::-1]
keep('hearing-tube', 'tube wall', *pack(v, f[:len(fo)]), d=unit(np.gradient(path, axis=0))[np.unique(f[:len(fo)]) // m])
keep('hearing-tube', 'tube lining', *pack(v, f[len(fo):]))
grow = np.clip((k - neck_k + 2.2) / 6, 0, 1) ** .7                           # the cartilage begins at the bone's ragged edge
some = np.flatnonzero(k > neck_k - 1.6)
hook = []
for i in some:                                                               # an upright plate on the inner side, curled over the top like a hook [Gray p. 1043, plate 915]
    h, w_ = slit_u[i] + skin_[i], slit_a[i] + skin_[i]
    thick = np.interp(k[i], [neck_k, k[-1]], [.7, 1.9]) * (.35 + .65 * grow[i])
    s_ = np.linspace(0, 1, 26)
    down = np.interp(s_, [0, .62, .74, .86, 1], [-1.02, .55, 1.06, 1.16, .52])
    side_ = np.interp(s_, [0, .3, .62, .74, .86, 1], [1.0, 1.12, 1.0, .62, -.35, -1.16])
    mid = np.stack([side_ * (w_ + thick * .55), down * (h + thick * .45)], 1)
    mid = nd.gaussian_filter1d(mid, 1.6, axis=0, mode='nearest')
    mid[:, 0] += -.22 * h * ((np.clip(mid[:, 1] / h, -1.2, 1.2)) ** 2 - .3)
    n_ = np.gradient(mid, axis=0)
    n_ = np.stack([n_[:, 1], -n_[:, 0]], 1) / np.linalg.norm(n_, axis=1, keepdims=True)
    half_ = thick * .5 * np.sqrt(np.clip(1 - (2 * s_ - 1) ** 14, 0, 1)) * np.interp(s_, [0, .5, .8, 1], [.8, 1.05, .85, .6])
    hook.append(np.vstack([mid + n_ * half_[:, None], (mid - n_ * half_[:, None])[::-1]]))
tube = {'path': path, 'a': a, 'u': u, 'k': k, 'neck': neck_k, 'high': slit_u + skin_}
path, a, u = path[some], a[some], u[some]
v, f, m = swept(hook)
from scipy.spatial import Delaunay
for i, flip in ((0, 1), (len(some) - 1, -1)):                                # its two cut ends
    q = hook[i]
    d = Delaunay(q).simplices
    c = q[d].mean(1)
    p1, p2 = q, np.roll(q, -1, 0)
    hit = ((p1[:, 1] > c[:, 1:2]) != (p2[:, 1] > c[:, 1:2])) & (c[:, :1] < (p2[:, 0] - p1[:, 0]) * (c[:, 1:2] - p1[:, 1]) / (p2[:, 1] - p1[:, 1] + 1e-12) + p1[:, 0])
    d = d[hit.sum(1) % 2 == 1]
    n_ = np.cross(v[i * m + d[:, 1]] - v[i * m + d[:, 0]], v[i * m + d[:, 2]] - v[i * m + d[:, 0]]) @ t[some[i]]
    d[n_ * (-flip) < 0] = d[n_ * (-flip) < 0][:, ::-1]
    f = np.vstack([f, i * m + d])
body = f[:2 * m * (len(some) - 1)]
if np.einsum('ij,ij->', normals(v, body), v - path[np.arange(len(v)) // m]) < 0:
    f[:len(body)] = f[:len(body)][:, ::-1]
keep('hearing-tube', 'cartilage', v, f)
say('Eustachian tube', round(float(k[-1] - .6), 1), 'long, neck at', round(float(neck_k - .6), 1), 'mouth', (2 * (slit_u[-1] + skin_[-1])).round(1), 'x', (2 * (slit_a[-1] + skin_[-1]) + 1.9).round(1))

# ---------------------------------------------------------------- muscles: fibers along them, red belly to pale tendon
T = L['tensor-tympani']
canal = line('tensor-tympani')
tk, t0_, thick_at = tube['k'], tube['neck'], lambda q: np.interp(q, [tube['neck'], tube['k'][-1]], [.7, 1.9])
on_tube = lambda q, lift: np.array([np.interp(q, tk, tube['path'][:, d] + tube['a'][:, d] * .5 + tube['u'][:, d] * (tube['high'] + thick_at(tk) + lift)) for d in range(3)])
beyond = np.array([on_tube(t0_ + 5.2, .16), on_tube(t0_ + 3.4, .30), on_tube(t0_ + 1.4, .46)])      # it springs from the upper side of the tube's cartilage [Gray p. 1046]; its whole length is 20 to 25 [J26]
tendon = np.array([[-3.4, -3.92, .02], [-4.3, -3.95, .0], [-5.3, -3.85, -.2], [-6.25, -3.72, -.55]])
bone_at = vh[cKDTree(vh).query(tendon[-1])[1]]
tendon[-1] = bone_at + .16 * unit(bone_at - tendon[-1])                      # it ends in the bone
wide = np.concatenate([[1.5, 1.6, 1.45], np.array(T['width_mm'], float) * [1.2, 1, 1, 1, 1, 1, 1, .85], [.42, .42, .44, .50]]) / 2
high = np.concatenate([[.36, .60, .84], np.array(T['height_mm'], float) * [1.6, 1, 1, 1, 1, 1, 1.3, 1.1], [.40, .40, .42, .56]]) / 2
pts = np.vstack([beyond, canal, tendon])
path, k = flow(pts, 90, .02)
at = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
at *= k[-1] / at[-1]
w, hgt = (nd.gaussian_filter1d(np.interp(k, at, q), 2, mode='nearest') * np.sqrt(np.clip(1 - (1 - np.minimum(k / .8, 1)) ** 2, .02, 1)) for q in (wide, high))      # a blunt end
v, f, d = rod(path, w * .94, hgt * .94, (0, 0, 1), 22, bumps=lambda i, t: 1 + .035 * np.sin(5 * t + i * .13) + .02 * np.sin(9 * t - i * .07))
sinew = np.maximum(np.interp(k, [k[-1] - 5.6, k[-1] - 3.4], [0, 1]), np.interp(k, [.3, 1.8], [.75, 0]))
s = np.concatenate([np.repeat(sinew, 22), [sinew[0], 1]])
keep('tensor-tympani', 'muscle', v, f, s=s, d=d)
say('muscle of the hammer', round(float(k[-1]), 1), 'long; its tendon ends', round(float(cKDTree(vh).query(path[-1])[0]), 2), 'inside the hammer')
neck_at = PLATE + AXIS * 2.72 - LONG * .28
S = line('stapedius')
pts = np.vstack([S[4], S[3], S[2], S[1], S[0], (S[0] + neck_at) / 2, neck_at])
path, k = flow(pts, 70, .004)
at = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
at *= k[-1] / at[-1]
some = k >= k[-1] - 4.9                                                     # belly and tendon together: 4.25 +- .75, at most 5.96 [J28]
path, k = path[some], k[some] - k[some][0]
total = k[-1]
r = np.interp(total - k, [0, .25, 1.0, 1.4, 1.8, 2.4, 3.1, 3.9, 4.5, total], [.26, .20, .19, .20, .36, .61, .65, .57, .38, .10])      # belly 3.0 x 1.3, tendon .35 to .47 [Wojciechowski]
v, f, d = rod(path, r, r, (0, 0, 1), 18, bumps=lambda i, t: 1 + .03 * np.sin(5 * t + i * .2))
sinew = np.interp(total - k, [1.35, 2.3], [1, 0])
keep('stapedius', 'muscle', v, f, s=np.concatenate([np.repeat(sinew, 18), [0, 1]]), d=d)
say('muscle of the stirrup', round(float(total), 2), 'long with its tendon')

np.savez(f'{HERE}/tmp/middle.npz', **out, ring=ring_path)                                # outer.py ends the canal's skin on the ring
