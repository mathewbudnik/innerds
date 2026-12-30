"""The pictures of the ear: the cut face of the bone (from the scan), the cut through the cochlea and the drum (by rule).
Writes tmp/*.png. Run after soft.py: python3 models/inside/ear/paint.py [bone] [sides] [cochlea] [drum] [skin]"""
import json, os, sys
import numpy as np
from PIL import Image
from scipy import ndimage as nd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spiral as sp
from frame import BONE_FACE, DRUM, SECTION, SIDE_LOW, SIDE_SIZE, SIDES, SPLIT

HERE = os.path.dirname(os.path.abspath(__file__))
SHAPES = 'research/inside/ear/shapes'
hexed = lambda h: np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], float) / 255
ramp = lambda x, a, b: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
which = sys.argv[1:] or ['bone', 'sides', 'cochlea', 'drum', 'skin']


def noise(shape, size, rng, octaves=3):
    """Soft unevenness, about -1 to 1; `size` in pixels."""
    out, total = np.zeros(shape), 0
    for k in range(octaves):
        s = max(size / 2 ** k, 1)
        g = rng.standard_normal((int(shape[0] / s) + 3, int(shape[1] / s) + 3))
        y, x = np.meshgrid(np.arange(shape[0]) / s, np.arange(shape[1]) / s, indexing='ij')
        out += nd.map_coordinates(g, [y, x], order=3, mode='reflect') / 2 ** k
        total += 1 / 4 ** k
    return out / total ** .5 / 1.2


def save(name, rgb):
    Image.fromarray((np.clip(rgb, 0, 1) * 255 + .5).astype(np.uint8)[::-1]).save(f'{HERE}/tmp/{name}.png')      # rows run upward here


mix = lambda a, b, t: a * (1 - np.asarray(t)[..., None]) + b * np.asarray(t)[..., None]

def bone(ct, px, seed):
    """What a saw leaves: dense and coarse bone as the scan has it, hollows with the thin red line of their lining. px: pixels in a mm."""
    rng, k = np.random.default_rng(seed), px / 30
    dense = ramp(nd.gaussian_filter(ct, 3 * k), 150, 225)
    rgb = mix(hexed('#c79a82'), hexed('#f0d8bf'), dense)
    rgb *= (1 + .045 * noise(ct.shape, 26 * k, rng) + .03 * noise(ct.shape, 5 * k, rng, 2))[..., None]
    rgb = mix(rgb, hexed('#a86a55'), .55 * ramp(noise(ct.shape, 7 * k, rng, 2), 1.15, 1.7) * (1 - .8 * dense))      # marrow in the coarser bone
    for _ in range(int(1500 * ct.size / 1452 / 816 / k ** 2)):               # hair canals, each a short dark stroke
        cx, cz, a, l = rng.uniform(0, ct.shape[1]), rng.uniform(0, ct.shape[0]), rng.uniform(0, np.pi), rng.uniform(1, 7) * k
        t = np.arange(-l, l, .5)
        i, j = np.round(cz + t * np.sin(a)).astype(int), np.round(cx + t * np.cos(a)).astype(int)
        ok = (i >= 0) & (i < ct.shape[0]) & (j >= 0) & (j < ct.shape[1])
        rgb[i[ok], j[ok]] = rgb[i[ok], j[ok]] * .7 + hexed('#9c6650') * .3
    hollow = nd.gaussian_filter((ct < 132).astype(float), .8) > .5
    rim = nd.distance_transform_edt(~hollow) / px
    rgb = mix(rgb, hexed('#a35f4e'), .75 * (1 - ramp(rim, .05, .16)))        # the lining shows as a thin line where a hollow is cut
    return mix(rgb, hexed('#f6e6d2'), .35 * ramp(rim, .12, .2) * (1 - ramp(rim, .25, .5)))


if 'bone' in which or 'sides' in which:
    s = np.load(f'{SHAPES}/openear-zeta/scan-0.15mm.npz')
    low, h, scan = s['origin'], float(s['spacing']), s['zyx']
if 'bone' in which:
    px = 30.
    x0, x1, z0, z1 = BONE_FACE
    x, z = np.meshgrid(np.arange(int((x1 - x0) * px)) / px + x0, np.arange(int((z1 - z0) * px)) / px + z0)
    k = (SPLIT - low[1]) / h
    layer = scan[:, int(k) - 1:int(k) + 3].astype(float).mean(1)
    ct = nd.map_coordinates(nd.gaussian_filter(layer, .5), [(z - low[2]) / h, (x - low[0]) / h], order=3, mode='nearest')
    save('bone-face', nd.gaussian_filter(bone(ct, px, 5), (.5, .5, 0)))
if 'sides' in which:
    px = 16.
    sheet = np.ones((int(SIDE_SIZE[1] * px), int(SIDE_SIZE[0] * px), 3)) * hexed('#ecd6bc')
    reach = [37.8, 27.2, 48.4]
    for i, (name, (corner, a, b)) in enumerate(SIDES.items()):
        wide, high = {0: 48.4, 1: 37.8}[a], {1: 37.8, 2: 27.2}[b]
        p, q = np.meshgrid(np.arange(int(wide * px)) / px + SIDE_LOW[a], np.arange(int(high * px)) / px + SIDE_LOW[b])
        x, y, z = {'cut lateral': (-25.05 - .154 * q - .157 * p, p, q), 'cut medial': (.52 * p + 14.9, p, q), 'cut back': (p, 23.76 + .214 * p + .0087 * q, q), 'cut below': (p, q, p * 0 - 12.55)}[name]      # the planes of bone.py
        ct = np.mean([nd.map_coordinates(scan, [(z - low[2] + d * (name == 'cut below')) / h, (y - low[1] - d * (name == 'cut back')) / h, (x - low[0] + d * ((name == 'cut lateral') * 1. - (name == 'cut medial'))) / h], order=1, mode='nearest', output=np.float32) for d in (0, .15, .3)], axis=0)
        part = bone(nd.gaussian_filter(ct, .8), px, 20 + i)
        r, c = int(corner[1] * px), int(corner[0] * px)
        sheet[r:r + part.shape[0], c:c + part.shape[1]] = part[:sheet.shape[0] - r, :sheet.shape[1] - c]
    save('bone-sides', nd.gaussian_filter(sheet, (.4, .4, 0)))

if 'cochlea' in which:
    px = 100.
    w0, w1, a0, a1 = SECTION
    w, a = np.meshgrid(np.arange(int((w1 - w0) * px)) / px + w0, np.arange(int((a1 - a0) * px)) / px + a0)
    p = sp.O + w[..., None] * sp.W + a[..., None] * sp.AX
    turn, al, be = sp.locate(p)
    tube = sp.tube(turn, al, be)
    half, up, low = (sp.shape(np.clip(turn, 0, sp.TURNS))[k] for k in (2, 4, 5))
    rng = np.random.default_rng(8)
    n1, n2, n3 = noise(w.shape, 40, rng), noise(w.shape, 9, rng, 2), noise(w.shape, 16, rng, 2)
    core = np.interp(a, [-1.45, -.9, .3, 2.0, 2.6], [2.0, 1.9, 1.1, .5, .2]) - abs(w)      # deep inside the core > 0
    rgb = np.ones(w.shape + (3,)) * hexed('#ecd6bc')
    rgb *= (1 + .04 * n1 + .025 * n2)[..., None]
    pores = ramp(n3, .35, .9) * ramp(core, -.05, .25) * ramp(tube, .08, .2)
    rgb = mix(rgb, hexed('#9c5b48'), .8 * pores)                             # the core is full of pores
    trunk = np.interp(a, [-1.5, -.6, .6, 1.6, 2.3], [.95, .70, .42, .22, .06])
    nerve = ramp(trunk - abs(w), -.05, .07)
    streak = .5 + .5 * np.sin(w / np.maximum(trunk, .05) * 15 + .8 * n1)
    yellow = mix(hexed('#ddc37c'), hexed('#eddba2'), streak)
    rgb = mix(rgb, yellow, nerve * ramp(tube, .02, .08))
    cut = .25 - sp.START / 2 / np.pi
    near = np.full(w.shape, 9.)
    for t in cut + np.arange(6) / 2:                                         # for each cut turn: the knot of nerve cells at the root of its shelf, and the threads to it
        rho, zeta, hf, tilt, *_ = sp.shape(np.array(t))
        side = np.sign(sp.outward(np.array([t]))[0] @ sp.W)
        inner_end = np.array([rho - (hf + .02) * np.cos(tilt), zeta - (hf + .02) * np.sin(tilt)])
        knot = inner_end + np.array([-.26, -.10 - .05 * hf])
        size = .17 + .10 * hf
        d = np.hypot((w * side - knot[0]) / 1.15, a - knot[1]) - size
        cells = noise(w.shape, 4, rng, 1)
        rgb = mix(rgb, hexed('#e9d2a0') * (1 + .10 * np.clip(cells, -1, 1))[..., None], ramp(-d, -.02, .03) * ramp(tube, .01, .05))
        rgb = mix(rgb, hexed('#b98a4e'), .5 * ramp(-abs(d), -.03, 0) * ramp(tube, .01, .05))
        root = np.array([np.interp(knot[1] - .55, [-1.5, -.6, .6, 1.6, 2.3], [.95, .70, .42, .22, .06]) * .6, knot[1] - .55])
        for q0, q1, thick in ((root, knot, .055 + .05 * hf), (knot, inner_end, .05)):      # threads in from the trunk, and on into the shelf
            v = q1 - q0
            u_ = np.clip(((w * side - q0[0]) * v[0] + (a - q0[1]) * v[1]) / (v @ v), 0, 1)
            e = np.hypot(w * side - q0[0] - u_ * v[0], a - q0[1] - u_ * v[1]) - thick
            rgb = mix(rgb, mix(hexed('#dcbf70'), hexed('#f0dc9c'), .5 + .5 * np.sin(e * 160 + 3 * n2)), ramp(-e, -.02, .03) * ramp(tube, .0, .04))
    rim = tube
    rgb = mix(rgb, hexed('#f7e9d6'), .55 * ramp(rim, .0, .04) * (1 - ramp(rim, .07, .16)))      # a dense pale line round each duct
    inside = tube < .004
    lip = np.interp(turn, [0, 2.75], [.13, .42])
    end = half - .12
    wall = ramp(al, end - .015, end + .02)                                   # the cushion on the outer wall, with its strip full of vessels
    soft = mix(hexed('#dcb3a4'), hexed('#c98f82'), np.clip(.5 + .4 * n2, 0, 1))
    strip = ramp(al, end - .02, end + .01) * (1 - ramp(al, end + .035, end + .055)) * ramp(be, .03, .06)
    soft = mix(soft, hexed('#9d3f3c'), .75 * strip * np.clip(.7 + .4 * n2, 0, 1))
    shelf = mix(hexed('#f1dfc6'), hexed('#e2c879'), .9 * ramp(-abs(be), -.026, -.014) * ramp(al, -9, -.0))
    shelf = mix(shelf, soft, wall)
    limb = ramp(be, .05, .07)                                                # above the shelf: the cushion the clear flap grows on, and the thin roof
    shelf = mix(shelf, hexed('#e0bfb2'), limb)
    under = ramp(al, end - lip - .02, end - lip + .02) * (1 - wall) * ramp(-be, -.03, 0)
    shelf = mix(shelf, hexed('#efe3cf'), under)
    rgb = np.where(inside[..., None], shelf, rgb)
    save('cochlea-section', nd.gaussian_filter(rgb, (.6, .6, 0)))

if 'drum' in which:
    px = 72.
    n = int(DRUM * px)
    x, y = np.meshgrid((np.arange(n) + .5) / px - DRUM / 2, (np.arange(n) + .5) / px - DRUM / 2)      # x forward, y up, seen from the canal
    rng = np.random.default_rng(21)
    M = np.load(f'{HERE}/tmp/middle.npz')
    OUT = np.array([-.67, -.47, -.58]) / np.linalg.norm([-.67, -.47, -.58])
    UP = np.array([0, 0, 1]) - OUT * OUT[2]
    UP /= np.linalg.norm(UP)
    RIGHT = np.cross(UP, OUT)
    C = np.array([-6.25, -2.81, -4.31])
    r = M['ring'] - C
    th = np.arctan2(r @ UP, r @ RIGHT)
    o = np.argsort(th)
    share = np.hypot(x, y) / np.interp(np.arctan2(y, x), th[o], np.hypot(r @ UP, r @ RIGHT)[o], period=2 * np.pi)      # 1 on the ring
    H = M['hammer|ear bone|v'].astype(float) - C
    low = H[(H @ UP < 3.6) & (H @ OUT > -1.9)]
    hx, hy = low @ RIGHT, low @ UP
    tip, head = np.array([hx[hy.argmin()], hy.min()]), np.array([np.median(hx[hy > 2.9]), 3.4])
    print('drum: handle from', head.round(1), 'to', tip.round(1))
    ink = np.zeros((n, n, 3))                                                # how much light is taken away, per color
    d = np.hypot(x - tip[0], y - tip[1])
    ray = np.arctan2(y - tip[1], x - tip[0])
    grain = noise((n, n), 10, rng, 2)
    fibers = .5 + .5 * np.sin(ray * 150 + 1.2 * grain)                       # the middle layer is stretched like spokes from the tip of the handle
    ink += (.035 * fibers * ramp(d, .4, 1.6))[..., None] * np.array([.55, .8, 1.])
    ink += (.16 * ramp(share, .80, .99))[..., None] * np.array([.35, .85, 1.0])      # rim: thicker, warmer
    top = ramp(y - .18 * x + .35 * noise((n, n), 60, rng, 2), 2.7, 5.6)      # the slack part above the short process, without a border
    ink += (.20 * top)[..., None] * np.array([.25, .85, .90])

    def vessel(path, w0, w1, deep):
        q = np.asarray(path, float)
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
        t = np.arange(0, s[-1], .4 / px)
        qx, qy = np.interp(t, s, q[:, 0]), np.interp(t, s, q[:, 1])
        wd = np.interp(t, [0, s[-1]], [w0, w1]) * np.clip(np.minimum(t / .5, (s[-1] - t) / .5), .25, 1)      # fine at both ends
        fade = np.clip(np.minimum(t / .8, (s[-1] - t) / .4), .1, 1)
        R = int(w0 * px * 1.6) + 2
        for cx, cy, wi, pale in zip(qx, qy, wd, fade):
            i, j = int((cy + DRUM / 2) * px), int((cx + DRUM / 2) * px)
            a_, b_ = max(i - R, 0), max(j - R, 0)
            if i >= n or j >= n or i < 0 or j < 0:
                continue
            yy, xx = np.ogrid[a_:min(i + R + 1, n), b_:min(j + R + 1, n)]
            e = np.hypot((xx + .5) / px - DRUM / 2 - cx, (yy + .5) / px - DRUM / 2 - cy)
            m = deep * pale * np.clip(1.4 - e / wi, 0, 1)
            old = marks[a_:min(i + R + 1, n), b_:min(j + R + 1, n)]
            np.maximum(old, m, out=old)

    marks = np.zeros((n, n))
    axis = (tip - head) / np.linalg.norm(tip - head)
    side = np.array([-axis[1], axis[0]])

    def twig(start, way, length, w, depth):
        """A vessel that wanders and forks."""
        p, q, step = [np.array(start, float)], np.array(way, float), .12
        for k in range(int(length / step)):
            q = q + rng.normal(0, .16, 2)
            q /= np.linalg.norm(q)
            p.append(p[-1] + q * step)
            if depth and rng.random() < .10 and k > 2:
                turn_ = rng.choice([-1, 1]) * rng.uniform(.4, .9)
                twig(p[-1], [q[0] * np.cos(turn_) - q[1] * np.sin(turn_), q[0] * np.sin(turn_) + q[1] * np.cos(turn_)], length * (1 - k * step / length) * .7, w * .62, depth - 1)
            pp = p[-1]
            if np.hypot(*pp) > 5.6:
                break
        vessel(p, w, w * .5, .5)

    for off, w in ((-.40, .020), (-.16, .014), (.10, .016), (.36, .019)):    # a bundle down the handle, that fans out round its tip
        t = np.linspace(0, 1, 30)
        wob = nd.gaussian_filter1d(np.cumsum(rng.normal(0, .06, 30)), 1.5)
        path = head + np.outer(t, tip - head) + np.outer(off * (1 - .35 * t) + wob, side)
        path[:6] += np.outer(np.linspace(1, 0, 6) ** 2, [.1, 1.4])
        vessel(path, w, w * .7, .62)
        for k in (9, 15, 21, 27):
            twig(path[k], side * np.sign(off) * .9 + axis * rng.uniform(.2, .7), rng.uniform(1.0, 2.2), .012, 1)
    for a_ in np.arange(26) / 26 * 2 * np.pi:                                # and others that come in from the rim
        a_ += rng.normal(0, .08)
        rr = np.interp(a_, th[o], np.hypot(r @ UP, r @ RIGHT)[o], period=2 * np.pi) * .97
        twig([rr * np.cos(a_), rr * np.sin(a_)], [-np.cos(a_), -np.sin(a_)], rng.uniform(.7, 1.9), .014, 1)
    marks = nd.gaussian_filter(marks, .5)
    ink = 1 - (1 - np.clip(ink, 0, 1)) * (1 - marks[..., None] * np.array([.28, .72, .74]))
    save('drum', 1 - ink)

if 'skin' in which:                                                          # across: from the skin of the bowl to the skin of the canal; up: a little more blood (outer.py, tint)
    n = 96
    t, red = np.meshgrid(((np.arange(n) + .5) / n - .08) / .84 * 9 - 4, np.clip(((np.arange(n) + .5) / n - .08) / .84, 0, 1))
    save('skin', mix(mix(hexed('#c79d84'), hexed('#cb8f79'), red), hexed('#bf7e6b'), ramp(t, -3, 3.5)))
