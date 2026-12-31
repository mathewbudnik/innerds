"""Paint the kidney's pictures: tmp/face-top.png and tmp/face-bottom.png (the cut face, seen from the front),
tmp/outside.png (the surface under the capsule) and tmp/adrenal.png (the adrenal gland). parts.py runs this at the end of make() when the plan has changed; it needs
tmp/plan.npz from there. All is drawn by rule on the same plan as the shapes, in colours measured on photographs
(research/inside/kidney/swatches.json).

    python3 models/inside/kidney/paint.py [scale]          to paint again without building the shapes; 0.5 for a quick look
"""
import os, sys
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, map_coordinates

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import plan  # noqa: E402
from parts import CENTRE, FACE, GLAND, HALF, LAP, OUTER, knife, outer_uv  # noqa: E402
from plan import smooth  # noqa: E402
from shapes import smooth_path  # noqa: E402

known = np.load(f'{HERE}/tmp/plan.npz')
SCALE = float(sys.argv[1]) if len(sys.argv) > 1 else 1
rng = np.random.default_rng(11)
hexa = lambda h: np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], np.float32) / 255


def mix(a, b, t):
    return a + (b - a) * np.asarray(t, np.float32)[..., None]


def save(name, rgb):
    Image.fromarray((rgb.clip(0, 1) * 255 + .5).astype(np.uint8)).save(f'{HERE}/tmp/{name}.png')


# ------------------------------------------------------------------ the cut face
nx = int(2048 * SCALE)
PX = (FACE[2] - FACE[0]) / nx                                                # mm for one dot
nz = 2 * int(round((FACE[3] - FACE[1]) / PX / 2))
LOW = 3                                                                      # smooth things are worked out on every third dot
lx, lz = np.meshgrid(FACE[0] + (np.arange(nx // LOW + 2) * LOW + .5) * PX, FACE[3] - (np.arange(nz // LOW + 2) * LOW + .5) * PX)
spot = np.stack([(lx - known['low'][0]) / known['step'], (lz - known['low'][1]) / known['step']])
depth_l, whole_l = (map_coordinates(known[k], spot, order=3, mode='nearest').astype(np.float32) for k in ('depth', 'whole'))
rows, cols = np.arange(nz) / LOW, np.arange(nx) / LOW
r0, c0 = rows.astype(int), cols.astype(int)
tr, tc = (rows - r0).astype(np.float32)[:, None], (cols - c0).astype(np.float32)[None]


def full(a, box=np.s_[:, :]):
    """From every third dot to every dot, for a window of the picture."""
    r, c, y, x = r0[box[0]], c0[box[1]], tr[box[0]], tc[:, box[1]]
    p, q = a[np.ix_(r, c)] * (1 - x) + a[np.ix_(r, c + 1)] * x, a[np.ix_(r + 1, c)] * (1 - x) + a[np.ix_(r + 1, c + 1)] * x
    return p * (1 - y) + q * y


pyr = plan.pyramids(lx, knife(lx, lz), lz, depth_l)
soft = lambda size, seed, box=np.s_[:, :]: full(plan.noise(lx, 0 * lx + seed * 3.7, lz, size, seed), box)
depth = full(depth_l)


def grain(mm, seed, shape=(nz, nx)):
    a = np.random.default_rng(seed).normal(size=shape).astype(np.float32)
    a = gaussian_filter(a, mm / PX) if mm > PX / 3 else a
    return a / a.std()


wide = gaussian_filter(depth_l, 2.5 / PX / LOW)
gz, gx = np.gradient(wide)
size = np.hypot(gx, gz).clip(1e-9)
outward = full((gx / size).astype(np.float32)), full((-gz / size).astype(np.float32))      # the way to the capsule: x and z
row, col = np.indices((nz, nx), np.float32)


def smear(a, mm):
    """Draw a picture out along the way to the capsule, over mm to each side: average with a copy of itself moved along, and again at twice the distance."""
    n = int(np.ceil(np.log2(max(2, 2 * mm / PX))))
    for k in range(n):
        s = 2 * mm / PX / 2 ** (n - k)
        a = .5 * (a + map_coordinates(a, [row - s * outward[1], col + s * outward[0]], order=1, mode='nearest'))
    s = -mm / PX
    a = map_coordinates(a, [row - s * outward[1], col + s * outward[0]], order=1, mode='nearest')
    return a / a.std()


# cortex and columns: brown-red and grainy. Fine lines run straight outward; paler rays start at the pyramids and die away
first = full(np.min([p[0] for p in pyr.values()], 0))
near_base = np.exp(-first.clip(0) / 3.6) * smooth(-depth, .8, 2.4)
bands, rays, threads = smear(grain(.34, 5), 3.4), smear(grain(.13, 6), 2.6), smear(grain(.03, 7), 1.1)
face = mix(hexa('#672a28'), hexa('#85423b'), (.5 + .38 * soft(9, 31) + .22 * soft(2.6, 32) + .13 * bands).clip(0, 1))
face = mix(face, hexa('#b0705f'), .46 * smooth(rays + .5 * bands, .2, 2.0) * near_base)
face = mix(face, hexa('#a5604f'), .16 * smooth(rays, .4, 1.8))
face = mix(face, hexa('#3f1416'), .40 * smooth(threads, .9, 2.6))
face *= (1 + .055 * grain(.045, 1) + .05 * grain(.11, 2))[..., None]


def dots(per_mm2, low, high, seed, soften):
    """Soft round points, strewn about."""
    r = np.random.default_rng(seed)
    im = Image.new('L', (nx * 2, nz * 2))
    dr = ImageDraw.Draw(im)
    n = int(per_mm2 * nx * nz * PX ** 2)
    for u, v, s, ink in zip(r.uniform(0, nx * 2, n), r.uniform(0, nz * 2, n), r.uniform(low, high, n) / PX * 2, r.integers(110, 256, n)):
        dr.ellipse([u - s, v - s, u + s, v + s], fill=int(ink))
    return gaussian_filter(np.asarray(im.resize((nx, nz), Image.BOX), np.float32) / 255, soften)


face = mix(face, hexa('#a4392f'), .55 * dots(1.5, .06, .12, 8, .8) * smooth(-depth, .5, 1.4) * (1 - .8 * smooth(rays, .2, 1.2) * near_base))      # the filters show as red points
face = mix(face, hexa('#2c0d10'), .6 * dots(.16, .06, .15, 9, .8))

# pyramids: streaks that fan out from the tip, darkest in the outer zone; fuzzy at the base, sharp at the sides
for i, (name, (f_l, t_l, s_l)) in enumerate(pyr.items()):
    if name not in plan.FLAT:
        continue
    hit = np.argwhere(f_l < 3)
    (a0, b0), (a1, b1) = hit.min(0) * LOW, hit.max(0) * LOW + LOW
    box = np.s_[a0:min(a1, nz), b0:min(b1, nx)]
    f, t = full(f_l, box), full(t_l, box)
    lobes = plan.PYRAMIDS[name]
    if len(lobes) == 2:                                                      # how far across jumps between two lobes: keep the jump sharp
        left = s_l < 0
        s = np.where(full(left.astype(np.float32), box) > .5, full(np.where(left, s_l, -1.1), box), full(np.where(left, 1.1, s_l), box))
    else:
        s = full(s_l, box)
    high = np.linalg.norm(np.subtract(lobes[0][1], lobes[0][0]))
    tip, way = plan.middle(name)
    out = full((lx - tip[0]) * way[0] + (lz - tip[2]) * way[2], box)
    u, w = t / high, lobes[0][2] / 2
    s = s + .010 * soft(4, 40 + i, box)
    streak = lambda mm, along, seed: plan.noise(s * w / mm, t / along, 0 * s + i * 5.3, 1, seed)
    lines = .45 * streak(1.6, 13, 41) + .5 * streak(.74, 9, 42) + .5 * streak(.36, 7, 43) + .38 * streak(.18, 5, 44) + .22 * streak(.09, 4, 45)
    base = smooth(u, .60, .88)
    fuzzy = f + base * (.75 * streak(.62, 90, 46) + .8 * streak(.24, 90, 47) - .15) + .10 * soft(.8, 48, box)
    outer = smooth(u, .34, .62)                                              # the outer zone is darker and more purple than the inner one
    colour = mix(hexa('#87463f'), hexa('#55262d'), outer)
    colour = mix(colour, hexa('#9a5850'), .75 * smooth(-out, -plan.FOOT - 2.5, -plan.FOOT + 4))
    colour = colour * (1 + (.20 + .20 * outer) * lines)[..., None]
    colour = mix(colour, hexa('#b57f76'), (.20 + .16 * outer) * smooth(lines, .35, 1.1))
    colour = mix(colour, hexa('#2b0e13'), (.10 + .28 * outer) * smooth(-lines, .35, 1.1))
    colour = colour * (1 + .035 * grain(.05, 50 + i, f.shape) + .03 * grain(.14, 60 + i, f.shape))[..., None]
    side = 1 - base
    part = face[box]
    part = mix(part, hexa('#3a1416'), .5 * side * smooth(-abs(f - .08), -.26, -.04))
    part = mix(part, hexa('#c39a8c'), .34 * side * smooth(-abs(f - .42), -.20, -.02) * smooth(soft(3, 49, box), -.4, .4))
    part = mix(part, colour, smooth(-fuzzy, -.08 - .3 * base, .08 + .3 * base))
    part = mix(part, hexa('#a5302b'), .5 * base * smooth(-abs(fuzzy - .1), -.22, -.03) * smooth(soft(1.7, 39, box), -.1, .5))
    face[box] = part


def cut_vessels():
    """Small vessels cut across on the border of cortex and pyramid: a dark slit with a thin pale wall."""
    r = np.random.default_rng(21)
    wall, hole = (Image.new('L', (nx * 2, nz * 2)) for _ in range(2))
    for name in plan.FLAT:
        f_l, t_l, _ = pyr[name]
        high = np.linalg.norm(np.subtract(plan.PYRAMIDS[name][0][1], plan.PYRAMIDS[name][0][0]))
        there = r.permutation(np.argwhere((abs(f_l + .3) < .35) & (t_l > .62 * high)))
        chosen = []
        for a, b in there:
            if len(chosen) < 3 * len(plan.PYRAMIDS[name]) and all(np.hypot(a - c, b - d) * LOW * PX > 3.5 for c, d in chosen):
                chosen.append((a, b))
        for a, b in chosen:
            long, thin, turn = r.uniform(.12, .46), r.uniform(.06, .12), r.uniform(0, np.pi)
            k = np.linspace(0, 2 * np.pi, 24, endpoint=False)
            for im, more in ((wall, .08), (hole, 0)):
                u, v = (long + more) * np.cos(k), (thin + more) * np.sin(k)
                x, y = (b * LOW + (u * np.cos(turn) - v * np.sin(turn)) / PX) * 2, (a * LOW + (u * np.sin(turn) + v * np.cos(turn)) / PX) * 2
                ImageDraw.Draw(im).polygon(list(zip(x, y)), fill=255)
    return [gaussian_filter(np.asarray(im.resize((nx, nz), Image.BOX), np.float32) / 255, .05 / PX) for im in (wall, hole)]


wall, hole = cut_vessels()
face = mix(mix(face, hexa('#b58a7e'), .4 * wall), hexa('#2c0d10'), .9 * hole)


def stroke(paths, soften):
    """Lines of (x, z) with a half width in mm for each point."""
    im = Image.new('L', (nx * 2, nz * 2))
    dr = ImageDraw.Draw(im)
    k = 2 / PX
    for p, r in paths:
        q = np.stack([(p[:, 0] - FACE[0]) * k, (FACE[3] - p[:, 1]) * k], 1)
        for a, b, c in zip(q, q[1:], r):
            dr.line([*a, *b], fill=255, width=max(1, int(round(c * 2 * k))))
            if c * k > 2:
                dr.ellipse([a[0] - c * k, a[1] - c * k, a[0] + c * k, a[1] + c * k], fill=255)
    return gaussian_filter(np.asarray(im.resize((nx, nz), Image.BOX), np.float32) / 255, soften)


# the beds of the vessels that run in the plane, and the finest threads that leave them outward
beds = []
for key in known.files:
    if key.rstrip('0123456789') in ('artery', 'vein'):
        p = known[key]
        flat = abs(p[:, 1] - knife(p[:, 0], p[:, 2])) < p[:, 3] + .2          # where the cut meets it
        for run in np.split(np.arange(len(p)), np.flatnonzero(np.diff(flat.astype(int))) + 1):
            if flat[run[0]] and len(run) > 2:
                beds.append((p[run][:, [0, 2]], p[run][:, 3]))
face = mix(face, hexa('#bd9084'), .40 * stroke([(p, r + .30) for p, r in beds], .10 / PX))
face = mix(face, hexa('#3d1215'), .85 * stroke([(p, r + .06) for p, r in beds], .13 / PX))
fine = []
for key in known.files:
    if 'arch' not in key or np.median(abs(known[key][:, 1])) > 1.5:
        continue
    arch = smooth_path(known[key], 80)
    i = 1
    while i < 79:
        q = [arch[i][[0, 2]] + rng.uniform(-.2, .2, 2)]
        stop = -rng.uniform(.5, 2.6)
        bend = rng.normal(0, .25)
        for k in range(24):
            c, r = int((q[-1][0] - FACE[0]) / PX), int((FACE[3] - q[-1][1]) / PX)
            if not (0 <= c < nx and 0 <= r < nz) or depth[r, c] > stop:
                break
            o = np.array([outward[0][r, c], outward[1][r, c]])
            q.append(q[-1] + .4 * o + .4 * bend * np.array([-o[1], o[0]]) + rng.normal(0, .045, 2))
            bend *= .8
        if len(q) > 4:
            fine.append((np.array(q), np.linspace(.085, .03, len(q)) * rng.uniform(.7, 1.3)))
        i += rng.integers(1, 4)
face = mix(face, hexa('#54181a'), .72 * stroke(fine, .03 / PX))

# the thin pale skin round the hollow, and the pale rim under the capsule
room = full(-whole_l)
face = mix(face, hexa('#c9a090'), .5 * smooth(-abs(room - .12), -.30, -.05) * smooth(first, .2, .8))
face = mix(face, hexa('#c99c8a'), .70 * smooth(depth + .10 * soft(2, 38), -.42, -.12) + .14 * smooth(depth, -1.6, -.3))
lap = int(round(LAP / PX))
save('face-top', face[:nz // 2 + lap])
save('face-bottom', face[nz // 2 - lap:])
print('painted', face.shape, round(PX, 4), 'mm for one dot')


# ------------------------------------------------------------------ the outside
PO = .1 / SCALE
w, h = int(4 * OUTER[0] / PO), int(2 * OUTER[1] / PO)
U, V = np.meshgrid((np.arange(w) + .5) / w, 1 - (np.arange(h) + .5) / h)
side = np.where(U < .5, 1, -1)
q = np.stack([(U - np.where(U < .5, .25, .75)) / .25, (V - .5) / .5], -1)
a = np.linalg.norm(q, axis=-1)
way = q / a[..., None].clip(1e-9)
a = a.clip(0, 1.05) * 1.06 * np.pi / 2
d = np.stack([np.sin(a) * way[..., 0], side * np.cos(a), np.sin(a) * way[..., 1]], -1)
share = np.linalg.norm((known['rings'] - CENTRE) / HALF, axis=-1)


def on_skin(d):
    """The point of the kidney's surface that lies in a direction."""
    lat, lon = np.arcsin(d[..., 2].clip(-1, 1)), np.arctan2(d[..., 1], d[..., 0]) % (2 * np.pi)
    r = map_coordinates(np.concatenate([share, share[:, :1]], 1), [np.atleast_1d(np.degrees(lat) + 89), np.atleast_1d(np.degrees(lon))], order=1, mode='nearest')
    return d * r.reshape(lat.shape)[..., None] * HALF + CENTRE


S = on_skin(d)
bump = lambda size, seed: plan.noise(S[..., 0], S[..., 1], S[..., 2], size, seed)
skin = mix(hexa('#742929'), hexa('#923c37'), (.5 + .42 * bump(17, 61) + .22 * bump(5, 62)).clip(0, 1))
skin = mix(skin, hexa('#672225'), .30 * smooth(bump(8, 63) + .5 * bump(3, 64), .1, 1.0))
skin = mix(skin, hexa('#ae5a50'), .22 * smooth(bump(1.5, 65) + .4 * bump(.8, 66), .25, 1.1))
speck = gaussian_filter(np.random.default_rng(3).normal(size=U.shape), .12 / PO)
skin = skin * (1 + .035 * speck / speck.std())[..., None]
centres = []
while len(centres) < 900:                                                    # places for the star veins, scattered but not crowded
    c = rng.normal(size=3)
    c = on_skin(c / np.linalg.norm(c))
    if all(np.linalg.norm(c - o) > 2.7 for o in centres):
        centres.append(c)
lines = Image.new('L', (w * 2, h * 2))
dr = ImageDraw.Draw(lines)


def leg(p, r, ink):
    """One tiny vein, on whichever of the two maps shows it."""
    for s in (1, -1):
        m = s * p[:, 1] > -2.5
        if m.sum() > 1:
            uv = outer_uv(p[m], s) * [w * 2, h * 2]
            for (x0, y0), (x1, y1), c in zip(uv, uv[1:], r[m]):
                dr.line([x0, h * 2 - y0, x1, h * 2 - y1], fill=ink, width=max(1, int(round(c * 2 / PO * 2))))


for c in centres:
    if rng.uniform() < .35:
        continue
    n = (c - CENTRE) / HALF ** 2
    n /= np.linalg.norm(n)
    e = np.cross(n, [0, 0, 1.0] if abs(n[2]) < .9 else [1.0, 0, 0])
    e /= np.linalg.norm(e)
    b = np.cross(n, e)
    size, ink, turn = rng.uniform(1.0, 2.6) * (1.6 if rng.uniform() < .15 else 1), int(rng.uniform(80, 235)), rng.uniform(0, 7)
    count = rng.integers(3, 6)
    for k in range(count):
        ang, long = turn + (k + rng.uniform(-.3, .3)) / count * 2 * np.pi, size * rng.uniform(.6, 1.15)
        path = [c]
        for step in range(9):
            ang += rng.normal(0, .26)
            path.append(path[-1] + long / 9 * (np.cos(ang) * e + np.sin(ang) * b))
        path = on_skin((lambda q: q / np.linalg.norm(q, axis=1, keepdims=True))((np.array(path) - CENTRE) / HALF))
        leg(path, np.linspace(.12, .04, 10) * rng.uniform(.8, 1.2), ink)
        if long > 1.6 and rng.uniform() < .7:
            for turn2 in (.7, -.6)[:rng.integers(1, 3)]:
                fork = [path[4]]
                for step in range(6):
                    fork.append(fork[-1] + long / 13 * (np.cos(ang + turn2) * e + np.sin(ang + turn2) * b))
                leg(np.array(fork), np.linspace(.06, .03, 7), int(ink * .85))
veins = np.asarray(lines.resize((w, h), Image.BOX), np.float32) / 255
skin = mix(skin, hexa('#430c18'), (.52 * gaussian_filter(veins, .08 / PO) + .55 * gaussian_filter(veins, .35 / PO)).clip(0, .75))
save('outside', skin)
print('painted', skin.shape)


# ------------------------------------------------------------------ the adrenal gland, laid out flat: from its lower end to its upper one, and from its front edge over the crest to the one behind
PG, AROUND = .06 / SCALE, 28.6                                                # mm for one dot; mm along the gland for one step of its first measure
w, h = int(GLAND[0] * AROUND / PG), int(GLAND[1] / PG)
A, C = np.meshgrid(((np.arange(w) + .5) / w - .5) * GLAND[0] * AROUND, (.5 - (np.arange(h) + .5) / h) * GLAND[1])
bump = lambda size, seed: plan.noise(A, C, .6 * A + .7 * C, size, seed)
skin = mix(hexa('#c07f42'), hexa('#d29c52'), (.5 + .45 * bump(9, 51) + .25 * bump(3.4, 52)).clip(0, 1))
skin = mix(skin, hexa('#ad6438'), .55 * smooth(bump(6, 53) + .5 * bump(2.4, 54), 0, 1))
skin = mix(skin, hexa('#a5582f'), .45 * np.exp(-((C + 5.6 + np.sin(4 * A / AROUND)) / .9) ** 2) + .35 * smooth(abs(C), 7.5, 11))        # redder in the furrow and toward the edges
skin = mix(skin, hexa('#e0b063'), .7 * smooth(bump(1.5, 55) + .8 * bump(5, 56), .1, .9))        # yellow lobules
lines = Image.new('L', (w * 2, h * 2))
dr = ImageDraw.Draw(lines)


def grow(at, way, long, wide, ink):
    """A small vessel that wanders on, thins out and forks."""
    way0, spots = way, [np.array(at, float)]
    for _ in range(int(long / .35)):
        way += rng.normal(0, .16) + .12 * (way0 - way)
        spots.append(spots[-1] + .35 * np.array([np.cos(way), np.sin(way)]))
        if len(spots) > 4 and wide > .06 and rng.uniform() < .13:
            grow(spots[-1], way + rng.choice([-1, 1]) * rng.uniform(.4, .9), long * rng.uniform(.35, .6), wide * .6, ink * .85)
    q = (np.array(spots) / [GLAND[0] * AROUND, GLAND[1]] + .5) * [w * 2, h * 2]
    for (x0, y0), (x1, y1), r in zip(q, q[1:], np.linspace(wide, wide * .35, len(q))):
        dr.line([x0, h * 2 - y0, x1, h * 2 - y1], fill=int(ink), width=max(1, int(round(r * 2 / PG))))


for edge in (-1, 1):                                                         # they come in over both edges and run toward the crest
    for a in np.arange(-25, 26, 7.5):
        a += rng.uniform(-2, 2)
        grow([a, edge * 11.5 * (1 - .28 * a / AROUND)], -edge * (np.pi / 2 + rng.uniform(-.5, .5)), rng.uniform(7, 11), rng.uniform(.2, .34), rng.uniform(150, 235))
veins = np.asarray(lines.resize((w, h), Image.BOX), np.float32) / 255
skin = mix(skin, hexa('#8f2620'), (.62 * gaussian_filter(veins, .05 / PG) + .4 * gaussian_filter(veins, .22 / PG)).clip(0, .8))
save('adrenal', skin)
print('painted', skin.shape)
