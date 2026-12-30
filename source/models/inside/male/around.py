"""The neighbors: the front of the pelvis, bladder, rectum, ureters, the floor of the pelvis, and the muscles over the root of the penis.

Bones and floor muscles are the body map's, cut off to a round piece about the organs. Bladder, rectum and ureters follow it in course and
size, but lie where look.md puts them."""
import functools, os, sys
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
import cord, penis, prostate
from forms import Box, Kit, along, carried, curve, join, least, mesh_field, most, noise, path_field, pieces, skin, smooth, split, unit, without_crumbs
from frame import AROUND

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f'{HERE}/../../../tools')
import bp3d  # noqa: E402

MIDDLE, REACH = -120.0, 80.0                                                 # nothing here goes farther than this from an upright line through the middle: it would make all the rest small on a phone
round_piece = lambda x, y: np.hypot(x, y - MIDDLE) - REACH


def main_piece(k):
    """A mesh of the body map without the crumbs that came with it."""
    v, f = bp3d.arrays(k)
    n = pieces(v, f)
    return v * 1000, f[n[f[:, 0]] == np.bincount(n[f[:, 0]]).argmax()]


def ducts_and_vesicles(box, both=True):
    """How far everything is from the sperm ducts with their end parts, and from the vesicles."""
    p = cord.duct_path()[330:]
    left = (np.arange(len(p)) - len(p)) * -.5
    q, r, knobs, *_ = prostate.folded()
    out = 9.
    for s in (1, -1):
        out = np.minimum(out, path_field(box, p * [s, 1, 1], 1.3 + 2.4 * smooth(-left, -38, -27), 9))
        out = np.minimum(out, path_field(box, q * [s, 1, 1], r + .4, 9))
        for k in knobs:
            out = np.minimum(out, path_field(box, k * [s, 1, 1], 2.3, 9))
    return out


def wires(box):
    """How far everything is from the vessels and nerves on the penis and beside the prostate, as those sections drew them."""
    out = 9.
    for name in ('lines', 'nerves'):
        got = np.load(f'{HERE}/tmp/{name}.npz')
        for k in got.files:
            out = np.minimum(out, path_field(box, got[k][:, :3], got[k][:, 3], 4))
    return out


@functools.lru_cache
def vault():
    """The sheet in the pubic arch: how high its middle lies over each place. It spans the arch over the bulb and over the legs of the penis."""
    box = Box((-44, -112, 754), (44, -58, 786), .5)
    bone = penis.bones(box)

    def top(f):
        """How high a body reaches over each place, or 768.2 where it is not."""
        k = np.clip(len(box.z) - 1 - np.argmax((f < 0)[:, :, ::-1], 2), 0, len(box.z) - 2)[:, :, None]
        a, b = (np.take_along_axis(f, k + m, 2)[:, :, 0] for m in (0, 1))
        return np.where((f < 0).any(2), box.z[k[:, :, 0]] + box.step * a / np.where(a < b, a - b, 1), 768.2)
    legs = top(most(penis.pair(box)[0], .45 - bone, 2.6)) + 1.2
    legs = np.where(np.abs(box.x)[:, None] > np.abs(box.x)[legs.argmax(0)], legs.max(0), legs)      # beside them it goes on level, into the bone
    high = ndimage.gaussian_filter(np.maximum(legs, top(penis.soft_body(box)[0]) + 1.2), 3.2 / box.step)
    for _ in range(6):
        high = ndimage.gaussian_filter(np.maximum(high, legs), .8 / box.step)
    return box, high.astype(np.float32)


def membrane(box):
    """The height of that sheet over the places of another box."""
    own, high = vault()
    x, y = np.meshgrid(box.x, box.y, indexing='ij')
    return ndimage.map_coordinates(high, [(x - own.low[0]) / own.step, (y - own.low[1]) / own.step], order=1, mode='nearest')[:, :, None]


def pelvis(kit):
    box = Box((-81, -142, 746), (81, -40, 870), 1.0)
    x, y, z = box.xyz
    bone = np.minimum(*(mesh_field(*main_piece(k), box, 45, .9) for k in ('FJ3152', 'FJ3288')))
    a, b = (y + 116.3) * .62 - (z - 794) * .79, (y + 116.3) * .79 + (z - 794) * .62
    disc = np.maximum((np.sqrt((a / 15.6) ** 2 + (b / 6.6) ** 2) - 1) * 6.6, np.abs(x) - 5.5)
    bone = box.distance(box.soften(bone, .7) - 1.6, 9) + 1.6                      # small holes that came with the scan are closed, and thin bits go
    bone = box.distance(bone + 1.3, 9) - 1.3
    bone = least(bone, disc, 2.5)
    piece = most(most(round_piece(x, y), z - 864, 8), bone, 2.6)
    kit.put('pelvis', 'Pelvis', AROUND, 'pelvis', *without_crumbs(*box.surface(piece), 60))


BLADDER = np.array([(-88, 807.5), (-81.6, 811), (-78.2, 822), (-80.6, 834), (-86, 843.5), (-95, 849), (-107, 851), (-120, 848.6), (-129.4, 841.6), (-131.6, 835), (-126.5, 826.5), (-113.5, 818), (-100, 811.5)], float)      # its outline on the midline: guide-1


def bladder(kit):
    box = Box((-42, -136, 802), (42, -72, 856), .8)
    ring = curve(np.concatenate([np.pad(BLADDER, ((0, 0), (1, 0))), [[0, *BLADDER[0]]]]), step=.4)[:, 1:]
    q = np.stack(np.meshgrid(box.y, box.z, indexing='ij'), -1).reshape(-1, 2)
    one, two = ring[:-1], ring[1:]
    cross = (one[:, 1] > q[:, 1:]) != (two[:, 1] > q[:, 1:])                 # inside: an upright line crosses the outline an odd number of times
    inside = (cross & (q[:, :1] < one[:, 0] + (q[:, 1:] - one[:, 1]) / np.where(two[:, 1] == one[:, 1], 1e-9, two[:, 1] - one[:, 1]) * (two[:, 0] - one[:, 0]))).sum(1) % 2 == 1
    deep = np.where(inside, 1, -1) * cKDTree(ring).query(q)[0]
    deep = deep.reshape(1, *box.shape[1:])
    most_deep = deep.max()
    half = 36.5 * np.sqrt(np.clip(1 - (1 - np.clip(deep / most_deep, 0, 1)) ** 2, 0, 1))
    x, y, z = box.xyz
    rough = np.where(deep > 0, np.abs(x) - half, -deep)
    body = box.distance(box.soften(rough.astype(np.float32), 2.6) + .6)
    body = box.soften(most(body, 1.2 - ducts_and_vesicles(box), 2.0), .8)
    body = most(body, .2 - prostate.outside(box), .8)                                     # it sits on the prostate
    neck = np.hypot(x, y + 88.2) - 3.6
    print('bladder holds', round((body < -3.3).sum() * .8 ** 3 / 1000), 'mL')
    kit.put('bladder', 'Bladder', AROUND, 'bladder wall', *box.surface(body))
    hollow = least(body + 3.3, np.maximum(neck, np.abs(z - 811) - 5), 1.5)
    v, f, n = box.surface(most(hollow, body + .3, .3))
    kit.put('bladder', 'Bladder', AROUND, 'bladder hollow', v, f, n)
    return box, body


RECTUM = np.array([  # z; middle and half its width from side to side; front wall; back wall
    (757, 0, 9, -46, -32), (763, -.5, 12, -56, -28), (770, 0, 14, -65.5, -24), (777, -.5, 15.5, -69.6, -22), (784, -1.2, 17, -69.4, -21), (793, -2, 20.5, -66.3, -17), (803, -1, 23, -65.4, -14), (815, 2, 25, -65, -11),
    (826, 5, 24, -63.4, -12), (838, 4, 27, -62.4, -14), (850, 4.5, 29, -62.4, -18), (862, 4, 28, -63, -29), (872, 4, 20, -63.5, -42)])


def rounded(box, a, r):
    """A body without its fins, that is anything thinner than 2r, and with round edges."""
    return box.distance(box.distance(a, 2 * r + 2) + r, 2 * r + 2) - r


def outline(box, c, levels, edge, r):
    """The outline of a sheet that lies at some height over every place of the box: inside `edge`, clear of the field c at all of the
    `levels`, without tongues narrower than 2r, and round at the corners."""
    x, y = np.meshgrid(box.x, box.y, indexing='ij')
    free = np.min([box.at(c, np.stack([x, y, np.broadcast_to(z[..., 0], x.shape)], -1).reshape(-1, 3)).reshape(x.shape) for z in levels], 0)
    kept = ndimage.distance_transform_edt(np.pad(np.maximum(edge[..., 0], .3 - free) < 0, 1)) * box.step > r
    return ndimage.gaussian_filter((ndimage.distance_transform_edt(~kept) - ndimage.distance_transform_edt(kept)) * box.step - r, .7 / box.step)[1:-1, 1:-1, None]


def rectum(kit):
    box = Box((-32, -76, 756), (40, -38, 868), .8)
    x, y, z = box.xyz
    c, a, front, back = (np.interp(box.z, *curve(np.pad(np.stack([RECTUM[:, 0], RECTUM[:, k]], 1), ((0, 0), (0, 1))), step=1.0)[:, :2].T)[None, None] for k in range(1, 5))
    b, m = (back - front) / 2, (back + front) / 2
    k0 = np.sqrt(((x - c) / a) ** 2 + ((y - m) / b) ** 2)
    k1 = np.sqrt(((x - c) / a ** 2) ** 2 + ((y - m) / b ** 2) ** 2) + 1e-4
    body = (k0 - 1) * k0 / k1 + 1.1 * noise(x, y, z, 15, 201)
    body = body + 2.2 * np.exp(-((z - 822 - .25 * x) / 3.5) ** 2) * smooth(-x, -14, 6) + 2.2 * np.exp(-((z - 846 + .3 * x) / 3.5) ** 2) * smooth(x, -4, 14)      # two of its folds draw it in from the sides
    body = most(body, 1.3 - np.minimum(prostate.outside(box), ducts_and_vesicles(box)), 1.5)
    body = box.soften(body.astype(np.float32), .8)
    wall = most(body, -body - 2.8, .5)
    kit.put('rectum', 'Rectum', AROUND, 'bowel wall', *without_crumbs(*box.surface(most(most(wall, round_piece(x, y) + 1.5, .8), z - 866, .8)), 40))
    return box, body


LOW_EDGE = [(-108, 786), (-97, 785), (-90, 784), (-80, 782), (-70, 779), (-60, 774), (-50, 768.5), (-38, 766)]      # of the floor muscle, seen from the side: y, z
HIGH_EDGE = [(-108, 795), (-97, 798), (-90, 799.5), (-80, 800), (-70, 799), (-60, 797), (-50, 795), (-38, 793)]


def floor(kit, tube_of):
    """The front of the floor muscle. Behind it lies where the body map has it. In front, where that leaves a wide gap beside the smaller gland
    of its own, it is brought up and in: there its inner strip runs from the pubic bones close along both sides of the prostate (G 1252, 424)."""
    box = Box((0, -110, 758), (48, -38, 806), .7)
    y, z = np.meshgrid(box.y, box.z, indexing='ij')
    sheet = np.min([mesh_field(*main_piece(k), box, 5, .6) for k in ('FJ2544', 'FJ2545', 'FJ2546')], 0) < 0      # his left side: the right one came with crumbs
    there = sheet.any(0)
    fit = lambda a, *q: np.linalg.lstsq(np.stack([a[0] * 0 + 1, *a, a[0] * a[1], a[0] ** 2], 1), *q, rcond=None)[0]
    way = lambda y, z: ((y + 65) / 30, (z - 782) / 15)
    k = fit(way(y[there], z[there]), box.x[np.argmax(sheet, 0)][there])       # how far out its inner side lies there, evened out
    near = 1 - smooth(y, -68, -46)                                           # where it is brought to the gland
    a, b = way(y, z - 9 * near)
    out = k @ np.stack([a * 0 + 1, a, b, a * b, a ** 2]).reshape(5, -1)
    out = out.reshape(y.shape) - 5 * near
    own, bowel = tube_of
    both = Box((-30, -110, 758), (30, -38, 806), .7)
    p = both.points()
    inside = ((p > own.low) & (p < [own.x[-1], own.y[-1], own.z[-1]])).all(1)
    d = np.full(len(p), 9., np.float32)
    d[inside] = own.at(bowel, p[inside])
    full = np.minimum(np.minimum(prostate.outside(both), wires(both)), d.reshape(both.shape)) < .9
    full = np.maximum.reduce([np.where(full, np.abs(both.x)[:, None, None], 0).max(0), 7.5 + 0 * y])      # and clear of the gland, its nerves and the bowel, on both sides alike
    out = ndimage.gaussian_filter(np.maximum(out, full), 2.2 / box.step)
    for _ in range(3):
        out = ndimage.gaussian_filter(np.maximum(out, full), .9 / box.step)
    steep = np.sqrt(1 + sum(g ** 2 for g in np.gradient(out, box.step)))
    box = Box((-48, -110, 758), (48, -38, 806), .6)
    x, y, z = box.xyz
    at = np.meshgrid((box.y - both.low[1]) / both.step, (box.z - both.low[2]) / both.step, indexing='ij')
    out, steep = (ndimage.map_coordinates(q, at, order=1, mode='nearest')[None] for q in (out, steep))
    low, high = (np.interp(box.y, *zip(*e))[None, :, None] for e in (LOW_EDGE, HIGH_EDGE))
    low = np.maximum(low + .8 * noise(0 * x, y, 0 * z, 9, 206), membrane(box) + 5.4)      # above the sheet in the pubic arch and its muscle
    high = high + 1.2 * noise(0 * x, y, 0 * z, 13, 207)
    edge = most(most(low - z, z - high, 3), round_piece(x, y) + 2.5 + 1.5 * noise(0 * x, 0 * y, z, 6, 208), 3)
    sheet = np.abs(np.abs(x) - out - 1.6 * steep) / steep - 1.6 * (1 - .55 * smooth(edge, -6, 0)) + .25 * noise(x, y / 4, z, 2.6, 205)      # bundle beside bundle, thinner to its edges
    sheet = most(most(sheet, edge, 1.6), -penis_bone(box) - .6, .6)           # in front it sits on the bone
    v, f, n = without_crumbs(*box.surface(box.soften(rounded(box, sheet, .55), .7)), 60)
    run = unit(np.stack([.25 * np.sign(v[:, 0]) * smooth(-v[:, 1], 74, 96) * -1, np.full(len(v), .9), -.42 * smooth(v[:, 1], -84, -60)], 1))      # from the front back, and behind the gland down
    kit.put('pelvic-floor', 'Pelvic floor', AROUND, 'floor muscle', v, f, n, second=np.zeros(len(v)), fibre=run)


def penis_bone(box):
    """The pubic bones on a box that reaches beyond the root of the penis."""
    small = Box(box.low, (box.x[-1], box.y[-1], box.z[-1]), 1.0)
    d = np.minimum(*(mesh_field(*main_piece(k), small, 14, 1.0) for k in ('FJ3152', 'FJ3288')))
    return np.concatenate([small.at(d, q) for q in np.array_split(box.points(), 8)]).reshape(box.shape).astype(np.float32)


def ureters(kit, wall):
    """Each comes down behind the bladder, reaches it 25 mm from the middle and slants through its wall for about 2 cm."""
    box, body = wall
    t = np.linspace(0, 1, 9)
    slant = np.array([25.5, -85, 836.0]) * (1 - t[:, None]) + np.array([10.5, -82, 824.0]) * t[:, None]
    for _ in range(12):
        slant -= (box.at(body, slant) + np.interp(t, [0, .25, .8, 1], [0, 1.7, 1.7, 3.2]))[:, None] * box.slope(body, slant)
    way = curve(np.array([(37.5, -84, 868), (37, -76.5, 861.5), (38.6, -69.2, 854.5), (39.2, -65.2, 847), (37, -67.2, 841), (33.6, -72.4, 839), (29.8, -78.4, 837.8), *slant], float), step=.8)
    i, m = np.arange(len(way)), int(np.argmin(np.linalg.norm(way - slant[0], axis=1)))
    way += (ndimage.gaussian_filter1d(way, 3.5, axis=0, mode='nearest') - way) * (smooth(i, m - 14, m - 6) * smooth(-i, -m - 14, -m - 6))[:, None]      # it turns into the wall in a bend, not in a corner
    print('ureters', round(2 * slant[0, 0], 1), 'mm apart where they reach the bladder,', round(np.linalg.norm(np.diff(way[box.at(body, way) < 0], axis=0), axis=1).sum(), 1), 'mm in its wall, openings', round(2 * way[-1, 0], 1), 'mm apart')
    r = np.interp(i, [m - 6, m + 6], [2.0, 1.45]) + .22 * np.sin(i * .33) * smooth(m - i, 0, 8)
    t = along(way)
    rim = lambda k, d: way[k] + d * t[k] * r[k] * np.array([[.12], [.12], [0], [-1.8]])      # both ends are cut open and show their hollow
    ring = np.array([.90, .68, .58, .52])
    path, r = np.concatenate([rim(0, -1)[::-1], way, rim(-1, 1)]), np.concatenate([r[0] * ring[::-1], r, r[-1] * ring])
    s, b = (np.pad(q, ((4, 4), (0, 0)), 'edge') for q in carried(way))
    a = np.arange(14) / 14 * 2 * np.pi
    v, f, n, _ = skin(path[:, None] + r[:, None, None] * (np.cos(a)[None, :, None] * s[:, None] + np.sin(a)[None, :, None] * b[:, None]))
    kit.put('male-ureters', 'Ureters', AROUND, 'ureter', *join((v, f, n), (v * [-1, 1, 1], f[:, ::-1], n * [-1, 1, 1])))
    gap = np.linalg.norm(way[:, None] - cord.duct_path()[None, ::2], axis=2).min()
    print('ureter: nearest to the sperm duct', round(gap - 2.2 - 1.25, 1), 'mm')


def root(kit):
    """The sheet in the pubic arch with the muscle on it, and the muscles over the bulb and the legs."""
    box = Box((-40, -124, 748), (40, -61, 788), .5)
    x, y, z = box.xyz
    bone = penis.bones(box)
    legs, _, i = penis.pair(box)
    legs = most(legs, .45 - bone, 2.6)
    bulb, *_ = penis.soft_body(box)
    s = penis.sponge_ahead(box)
    legs, bulb = box.distance(np.maximum(legs, .15 - bulb), 6), box.distance(bulb, 6)
    t = penis.columns.get(penis.columns.s, i)[None]
    mid = membrane(box)
    lines = wires(box)
    tube = prostate.channel(box)[0]
    # three-cornered: the sides end in the bone above the legs, the front edge leaves a gap under the joint for the great vein; one round hole for the urethra
    edge = most(most(-102.6 - y, y + 66.0, 2.5), np.abs(x) - np.interp(box.y, [-104, -95, -86, -75, -66], [12, 17, 24, 31, 36])[None, :, None], .5)
    steep = np.sqrt(1 + sum(g ** 2 for g in np.gradient(mid[:, :, 0], box.step)))[:, :, None]
    sheet = most(np.abs(z - mid) / steep - .5, most(edge, 3.0 - np.hypot(x, y - np.interp(768.9, *penis.tract.yz[[4, 0]].T[::-1])), .3), .5)
    into = box.at(bone, np.stack(np.broadcast_arrays(x, y, mid), -1).reshape(-1, 3)).reshape(mid.shape)      # how deep in the bone the sheet is at each place
    v, f, n = without_crumbs(*box.surface(box.soften(most(most(sheet, -1.0 - into, .3), .25 - lines, .3), .2)), 20)
    across = lambda v: unit(np.stack([np.ones(len(v)), .25 * np.sign(v[:, 0]), .1 * np.sign(v[:, 0])], 1))
    kit.put('perineal-membrane', 'Perineal membrane', AROUND, 'fibrous sheet', v, f, n, second=np.zeros(len(v)), fibre=across(v))
    peas = np.minimum(*(path_field(box, np.array([(k * 7.2, -81, 775.7), (k * 7.2, -81, 775.9)]), 3.6, 9) for k in (1, -1)))
    clear = np.minimum(np.minimum(tube - 2.0, bone), lines)
    between = most(edge + 1.0, np.abs(x) - np.interp(box.y, [-103, -96, -89, -82, -74, -66], [3, 5.5, 9, 13.6, 19, 24])[None, :, None], 1.5)      # the muscle lies between the vessels, which run along the bone
    muscle = most(np.abs(z - mid - 2.3) - 1.7 + .3 * noise(x, y, z, 5, 211), outline(box, clear, [mid + k for k in (1, 2, 3, 4)], between, 2.0), 1.6)
    v, f, n = without_crumbs(*box.surface(box.soften(most(muscle, .25 - peas, .5), .3)), 20)
    kit.put('perineal-membrane', 'Perineal membrane', AROUND, 'root muscle', v, f, n, second=np.zeros(len(v)), fibre=across(v))

    seam = np.exp(-(x / .9) ** 2)
    low = penis.sponge.on(box)[1][None]                                      # above (+) or below (-) the middle of the bulb
    over = most(most(np.abs(bulb - 1.4) - 1.2 + .45 * seam * smooth(-low, 0, 4) + .2 * (1 - seam) * noise(x, y, z, 4.5, 212), low - 3.0 - 2.5 * smooth(s, 26, 44), 1.0), s - 47 + 9 * (np.abs(x) < 0) - 6 * smooth(low, -4, 4), 1.5)
    over = most(most(over, .3 - np.minimum(legs, lines), .5), z - mid + .9, .5)
    v, f, n = without_crumbs(*box.surface(box.soften(rounded(box, over, .5), .45)), 20)
    run = unit(np.stack([np.sign(v[:, 0]) * .8, np.full(len(v), -.75), .55 * smooth(np.abs(v[:, 0]), 2, 9)], 1))      # from the seam forward and out
    kit.put('root-muscles', 'Muscles of the root', AROUND, 'root muscle', v, f, n, second=np.zeros(len(v)), fibre=run)
    # it covers the leg from below and up both sides, to the bone and to the sheet
    around = most(np.abs(legs - 1.1) - .85 + .15 * noise(x, y, z, 4.5, 213), most(t - 54 - 4 * noise(x, y, z, 5, 214), 4 - t, 1), 1.2)
    around = most(around, .25 - np.minimum(np.minimum(np.minimum(bone, lines), bulb - 2.6), mid - .5 - z), .5)
    v, f, n = without_crumbs(*box.surface(box.soften(rounded(box, around, .5), .45)), 200)
    run = unit(np.stack([-np.sign(v[:, 0]) * .62, np.full(len(v), -.75), np.full(len(v), .12)], 1))
    kit.put('root-muscles', 'Muscles of the root', AROUND, 'root muscle', v, f, n, second=np.zeros(len(v)), fibre=run)


def build():
    kit = Kit()
    pelvis(kit)
    wall = bladder(kit)
    floor(kit, rectum(kit))
    ureters(kit, wall)
    root(kit)
    return kit
