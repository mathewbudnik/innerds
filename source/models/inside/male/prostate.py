"""The prostate with its zones, the urethra in it with the mound, the ejaculatory ducts, the vesicles, the nerve bundles and the bulbourethral glands.

The zones are the Human Reference Atlas's, made wider and flatter (look.md, section 3), evened out, their gaps closed, and their shares
of the gland set to the 70, 25 and 5 percent of McNeal."""
import glob, json, os, struct
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
import cord, forms
from forms import CORES, Box, Kit, along, carried, cells, curve, halves, join, least, length, mesh_field, most, noise, path_field, pieces, smooth, split, trim, tube, unit
from frame import PROSTATE, VESICLE

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
SHARES = {'outer': .70, 'central': .25, 'transition': .05}                    # of the tissue with glands: MCN, SKL
VOLUME = 19000                                                               # mm3, look.md section 2
APEX = 785.2                                                                 # below this the urethra is a tube of its own
# the middle of the urethra's channel from the neck of the bladder past the mound to the bulb: y, z, half its width from side to side, half from front to back (a little open, to show the mound)
CHANNEL = np.array([(-88.4, 811.5, 3.3, 1.3), (-87.6, 808, 3.2, 1.2), (-85.9, 802.6, 3.4, 1.6), (-84.4, 797.4, 3.6, 2.1), (-84.7, 791.5, 3.2, 1.7), (-86, 785, 2.3, 1.0), (-87.2, 779, 1.7, .75), (-88.4, 772.5, 1.9, .8), (-90, 767.6, 2.5, 1.05)])
LINING, THIN = .9, .7                                                        # its wall in the gland, and where it enters the bulb
EJACULATORY = np.array([(2.7, -74.8, 816.0), (2.4, -75.9, 813.4), (1.9, -78.1, 808.6), (1.45, -80.9, 802.2), (1.2, -83.0, 797.9), (1.15, -84.3, 796.2)])
CONE = np.array([5.0, 4.6, 3.4, 2.0, 1.8, 1.8])                              # how far the central zone reaches round each duct at those places: it surrounds both and narrows with them to the mound (SKL)


def atlas(name):
    """Points (mm: x to the left, y back, z up) and triangles of the atlas's meshes whose name holds this."""
    path = glob.glob(f'{ROOT}/research/body/atlas/prostate-male/*.glb')[0]
    b = open(path, 'rb').read()
    n = struct.unpack('<I', b[12:16])[0]
    j = json.loads(b[20:20 + n])
    kind = {5126: '<f4', 5123: '<u2', 5125: '<u4'}

    def read(i):
        a = j['accessors'][i]
        w = {'SCALAR': 1, 'VEC3': 3}[a['type']]
        view = j['bufferViews'][a['bufferView']]
        return np.frombuffer(b, kind[a['componentType']], a['count'] * w, 28 + n + view.get('byteOffset', 0) + a.get('byteOffset', 0)).reshape(-1, w)
    out = []
    for node in j['nodes']:
        if 'mesh' in node and name in node['name']:
            for p in j['meshes'][node['mesh']]['primitives']:
                v = read(p['attributes']['POSITION']).astype(float) * 1000
                out.append((v[:, [0, 2, 1]] * [1, -1, 1], read(p['indices']).reshape(-1, 3).astype(int)))
    return out


def zones(box):
    """The outside of the gland, and for each zone a field that is negative where it lies."""
    names = {'outer': 'peripheral_zone', 'central': 'central_zone', 'transition': 'transition_zone', 'front': 'anterior_fibromuscular_stroma'}
    put = lambda v: np.stack([(v[:, 0] - .5) * 1.40, -93 + (v[:, 1] + .2) * 26 / 30.5, 785 + (v[:, 2] + 8.3) * 34 / 35.8], 1)
    far = {}
    for k, name in names.items():
        d = np.min([mesh_field(put(v), f, box) for v, f in atlas(name)], 0)
        far[k] = box.soften(.5 * (d + d[::-1]), .8)                           # both sides alike
    whole = np.min(list(far.values()), 0)
    wide = box.distance(whole - 3.0)                                         # close the gaps, the slit in the middle and the hole at the front
    whole = box.soften(box.distance(wide + 3.0), 1.1)
    x, y, z = box.xyz
    whole = whole + .9 * smooth(np.abs(x) * -1, -7, 0) * smooth(y, -78, -68) * smooth(z, 788, 800)        # the back is flat to hollow
    cell = box.step ** 3
    low, high = -3., 3.
    for _ in range(18):                                                      # let it out or in to the volume wanted
        grow = (low + high) / 2
        low, high = (low, grow) if (whole < grow).sum() * cell > VOLUME else (grow, high)
    whole = whole - grow
    inside, more = whole < 0, dict.fromkeys(far, 0.0)
    way = curve(np.column_stack([EJACULATORY, CONE]), step=.4)
    fixed = {'central': np.minimum(*(path_field(box, way[:, :3] * [k, 1, 1], way[:, 3], 60) for k in (1, -1))),
             'front': np.maximum(-whole - 1.3 - 2.4 * np.exp(-(x / 8) ** 2), y + 85.4)}      # and the front plate runs on to the sides as a thin apron, over the whole front: its page

    def settled():
        """How far each place is from each zone, with the borders moved so far, and with what is certain about two of them."""
        d = np.stack([far[k] + more[k] for k in far])
        for k, f in fixed.items():
            i = list(far).index(k)
            own = np.minimum(d[i], f)
            d = np.maximum(d, -f)
            d[i] = own
        return d
    for _ in range(60):                                                      # and move the borders until the shares are right
        d = settled()
        which = d.argmin(0)
        size = {k: ((which == i) & inside).sum() for i, k in enumerate(far)}
        gland = sum(size[k] for k in SHARES)
        for k, share in SHARES.items():
            more[k] += 6 * (size[k] / gland - share)
    d = settled()
    out = {k: d[i] - np.min(np.delete(d, i, 0), 0) for i, k in enumerate(far)}
    print('prostate', round(inside.sum() * cell / 1000, 1), 'mL; shares of the gland', {k: round(float(size[k] / gland), 2) for k in SHARES}, 'front plate', round(float(size['front'] / inside.sum()), 2), 'of the whole')
    return whole, out


def channel(box):
    """The hollow of the urethra: how far each point is from its wall, negative inside, and how far along it lies."""
    p = curve(CHANNEL, step=.4)
    x, y, z = box.xyz
    t = unit(np.gradient(p[:, :2], axis=0))
    Y, Z = np.broadcast_arrays(y[0, :, :], z[0])
    i = np.argmin((Y[..., None] - p[:, 0]) ** 2 + (Z[..., None] - p[:, 1]) ** 2, -1)
    front = (Y - p[i, 0]) * t[i, 1] * -1 + (Z - p[i, 1]) * t[i, 0]            # from its middle to the front
    front = np.where(t[i, 1] < 0, -front, front) * -1
    a, b = p[i, 2][None], p[i, 3][None]
    beyond = np.maximum((Y - p[-1, 0]) * t[-1, 0] + (Z - p[-1, 1]) * t[-1, 1], -((Y - p[0, 0]) * t[0, 0] + (Z - p[0, 1]) * t[0, 1]))[None]
    k0 = np.sqrt((x / a) ** 2 + (front[None] / b) ** 2)
    k1 = np.sqrt((x / a ** 2) ** 2 + (front[None] / b ** 2) ** 2) + 1e-6
    return ((k0 - 1) * k0 / k1).astype(np.float32), beyond.astype(np.float32), front, i


def mound(box):
    """The ridge on the back wall, 16 long and 3 high, the slit of the blind pocket on its round knob, and the knob alone."""
    ridge = curve(np.array([(0, -85.0, 804.6, .3), (0, -83.9, 801.6, .5), (0, -83.0, 799.4, .7), (0, -82.6, 797.6, .9), (0, -82.6, 795.6, .9), (0, -82.8, 793.4, .75), (0, -83.3, 791, .6), (0, -84.2, 788.4, .4)]), step=.2)
    knob = path_field(box, np.array([(0, -83.15, 797.7), (0, -83.25, 796.3)]), 2.05)
    body = least(path_field(box, ridge[:, :3], ridge[:, 3]), knob, .9)
    slit = np.minimum(*(path_field(box, np.array([(0, y, 797.1), (0, y, 795.3)]), .24) for y in (-85.4, -84.9)))
    return body, slit, knob


def gland_box():
    return Box((-24, -97, 781), (24, -63, 823), .35)


def outside(box):
    """The outside of the gland, as it is kept for the neighbors, on another box (9 where that lies far away)."""
    g = np.load(f'{HERE}/tmp/gland.npz')
    q = (box.points() - g['low']) / g['step']
    return ndimage.map_coordinates(g['whole'].astype(np.float32), q.T, order=1, mode='constant', cval=9).reshape(box.shape)


def cut_face(kit, name, group, tissue, sheet, uv=None):
    kit.put(name, *group, tissue, *sheet, uv=uv)


FACE = np.array([-96., 782, -64, 822])                                       # what the picture of the cut covers: y and z from, to
face_uv = lambda v: (v[:, 1:] - FACE[:2]) / (FACE[2:] - FACE[:2])
HUB, WAY = np.array([0, -85.3, 796.5]), unit(np.array([0, -1.5, 16.6]))       # in the urethra and along it: the picture of the outside comes together only in its two openings
def skin_uv(v, side):
    """Where the points of the outside lie on its picture: round the urethra, the front in the middle, and up, both as angles seen from HUB. side: +1 for his left half, -1 for the right."""
    d = v - HUB
    x, front = np.where(side > 0, np.maximum(d[:, 0], 1e-3), np.minimum(d[:, 0], -1e-3)), d[:, 2] * WAY[1] - d[:, 1] * WAY[2]
    return np.stack([.5 + np.arctan2(x, front) / 2 / np.pi, .5 + np.arctan2(d @ WAY, np.hypot(x, front)) / np.pi], 1)


NAMES = {'outer': ('prostate-outer-zone', 'Prostate, outer zone'), 'central': ('prostate-central-zone', 'Prostate, central zone'),
         'transition': ('prostate-transition-zone', 'Prostate, transition zone'), 'front': ('prostate-front', 'Prostate, front')}      # short, for they stand on the model


def gland(kit):
    box = gland_box()
    whole, zone = zones(box)
    hollow, beyond, _, _ = channel(box)
    body, slit, _ = mound(box)
    x, y, z = box.xyz
    ducts = np.minimum(*(path_field(box, curve(EJACULATORY * [s, 1, 1], step=.3), .62) for s in (1, -1)))
    knob = .16 * noise(x, y, z, 6, 81) + .08 * noise(x, y, z, 2.6, 82)
    # the urethra, the mound's root and the ducts are left out, but a hair too small: what lies side by side overlaps by a tenth of a millimeter, and no slit shows between them on the cut
    room = most(whole + knob, -(hollow - LINING + .08), .15)
    room = most(most(room, -.10 - body, .15), -.08 - ducts, .15)
    np.savez_compressed(f'{HERE}/tmp/gland.npz', whole=whole[::2, ::2, ::2].astype(np.float16), low=box.low, step=box.step * 2)      # for the neighbors
    sheet = box.surface(room)                                                 # the outside is one skin, shared out among the zones: no groove runs between them
    sheet = split(sheet, .12 - np.abs(box.at(whole + knob, sheet[0])))[0]
    np.savez_compressed(f'{HERE}/tmp/face.npz', round=skin_uv(sheet[0], np.sign(sheet[0][:, 0])), place=sheet[0], front_out=box.at(zone['front'], sheet[0]), at=FACE, y=box.y, z=box.z, whole=whole[box.shape[0] // 2], hollow=(hollow - LINING)[box.shape[0] // 2], **{k: f[box.shape[0] // 2] for k, f in zone.items()})
    o, e2, e3 = np.zeros(3), np.array([0, 1., 0]), np.array([0, 0, 1.])
    named = lambda k, side: (NAMES[k][0] + side, NAMES[k][1] if (k == 'front') == bool(side) else NAMES[k][1].replace(', ', ', left ' if side else ', right '), PROSTATE)
    left, right = split(sheet, lambda v: v[:, 0])
    for sheet, side, way in ((left, '-left', -1), (right, '', 1)):
        line = np.abs(sheet[0][:, 0]) < 1e-5
        sheet[0][line] = forms.lipped(sheet[0][line], sheet[2][line], np.array([way, 0, 0.]))
        for k in ('outer', 'central', 'transition'):
            skin, sheet = split(sheet, lambda v: -box.at(zone[k], v))
            if len(skin[1]) > 20:
                kit.put(*named(k, side), 'prostate', *skin, uv=skin_uv(skin[0], -way))
        kit.put(*named('front', side), 'prostate', *sheet, uv=skin_uv(sheet[0], -way))
    for k, f in zone.items():
        own = most(room, f - .12, .02)
        shape = box.surface(own)
        shape = forms.without_crumbs(*shape, 3)
        value = lambda p: box.at(own, p)
        for ((v, g, n), face), side in zip(halves(shape, value, o, e2, e3, 1.2, lip=0), ('-left', '')):      # the first is on the side x points to: his left
            back = np.array([.03 if side else -.03, 0, 0])                   # the cut wall of the urethra lies before the cut face, where the two overlap
            edge = np.abs(v[:, 0]) < 1e-5
            v[edge] = forms.moved(v[edge], 1.7 * back)                       # and the sides of the zone end behind it, so that they draw no line round it
            bed, rest = split(split((v, g, n), .12 - np.abs(box.at(whole + knob, v)))[1], lambda v: .5 - box.at(body, v))
            kit.put(*named(k, side), f'zone {k}', *rest)
            if side and len(bed[1]) > 20:
                kit.put(*named(k, side), 'mound', *bed)                      # where the mound lay in this half
            kit.put(*named(k, side), 'prostate cut', face[0] + back, *face[1:], uv=face_uv(face[0]), second=forms.stays(*face[:2]))
    return box, whole + knob


def urethra(kit):
    """The lining as a wall round the channel: opened along the middle in the prostate, whole in the floor of the pelvis."""
    box = Box((-6, -95, 767), (6, -76, 813), .18)
    hollow, beyond, front, i = channel(box)
    x, y, z = box.xyz
    folds = .10 * np.cos(np.arctan2(front[None], x) * 9) * smooth(-z, -792, -780)
    shut = hollow + folds + .55 * smooth(-z, -784, -777)                      # in the floor of the pelvis it is all but shut
    thick = LINING + .9 * smooth(-z, -787, -780) * smooth(z, 768.6, 773.5) - (LINING - THIN) * smooth(-z, -773, -768.4)      # it ends with the outline that the next piece starts with
    wall = most(hollow - thick + .10 * noise(x, y, z, 2.2, 83) * smooth(z, 768, 772), np.where(z < 790, beyond, beyond + 1.5), .1)
    body, slit, _ = mound(box)
    o, e1, e2, e3 = np.array([0, 0, APEX]), *np.eye(3)

    def parted(solid):
        """The wall cut across where it leaves the prostate: skin and cut face of the lower and of the upper piece."""
        value = lambda p: box.at(solid, p)
        return *halves(forms.without_crumbs(*box.surface(solid), 1), value, o, e2, e1, .5), value        # e2 x e1 points down: the lower piece comes first
    solid = most(wall, -shut, .15)
    (low_skin, low_lid), *upper = parted(solid)
    _, *upper_left = parted(most(solid, .03 - body, .3))                     # the mound stays whole in the right half: the left one has its bed
    lined = lambda v: LINING * .55 - box.at(shut, v)                          # the side one sees when looking in

    def put(part, name, group, sheet):
        inside, outside = split(sheet, lined(sheet[0]))
        kit.put(part, name, group, 'urethra', *outside)
        kit.put(part, name, group, 'lining', *inside)
    put('urethra', 'Urethra', PROSTATE, low_skin)
    kit.put('urethra', 'Urethra', PROSTATE, 'urethra', *low_lid)
    for side, tail, name, ((up_skin, up_lid), value) in ((1, '-left', 'Urethra, left wall', upper_left), (-1, '', 'Urethra', upper)):
        a = trim(*up_skin, side * up_skin[0][:, 0])
        l = trim(*up_lid, side * up_lid[0][:, 0])
        bed, rest = split(a[:3], lambda v: .3 - box.at(body, v)) if side > 0 else (None, a[:3])
        if bed:
            kit.put('urethra' + tail, name, PROSTATE, 'mound', *bed)
        put('urethra' + tail, name, PROSTATE, rest)
        kit.put('urethra' + tail, name, PROSTATE, 'urethra', *l[:3])
        face = forms.lid(a[0][a[3]], value, *((e3, e2) if side > 0 else (e2, e3)), .5)
        kit.put('urethra' + tail, name, PROSTATE, 'urethra', *face)
    small = Box((-3.4, -88, 786), (3.4, -77, 807), .14)
    body, slit, knob = mound(small)
    holes = np.minimum(*(path_field(small, np.array([(s * 1.05, -85.25, 797.0), (s * 1.3, -85.05, 795.5)]), .22) for s in (1, -1)))      # the ducts open with slits too: G 1234
    tubes = np.minimum(*(path_field(small, curve(EJACULATORY[:-1] * [s, 1, 1], step=.2), .60) for s in (1, -1)))
    hollow, *_ = channel(small)
    shape = most(most(body, -np.minimum(slit, holes), .10), .02 - tubes, .05)
    shape = np.maximum(shape, np.where(small.xyz[0] > 0, np.maximum(hollow, knob) - .25, -1))      # beyond the cut only the knob, where it stands in the channel
    shape = forms.without_crumbs(*small.surface(small.soften(shape, .10)), 1)
    dark, light = split(shape, .14 - small.at(np.minimum(slit, holes), shape[0]))
    kit.put('urethra', 'Urethra', PROSTATE, 'mound', *light)
    kit.put('urethra', 'Urethra', PROSTATE, 'pocket', *dark)


def ejaculatory(kit):
    p = curve(EJACULATORY[:-1], step=.4)
    r = np.interp(np.arange(len(p)) * .4, [0, 8, 21], [.75, .72, .5])
    print('ejaculatory duct', round(length(p), 1), 'mm')
    v, f, n, _ = tube(p, r, 12, 'round')
    run = unit(np.zeros((len(v), 3)) + [0, -.4, -.9])
    ring = 2. * (np.round((v[:, 2] - 816) / .36).astype(int) % 2) * (np.abs(v[:, 2] - 811.5) < 3)      # keeps points where it enters the gland: the shade in there must not spread to what lies outside
    for s, word in ((1, 'left'), (-1, 'right')):
        kit.put(f'{word}-ejaculatory-duct', f'{word.capitalize()} ejaculatory duct', PROSTATE, 'duct', v * [s, 1, 1], f if s > 0 else f[:, ::-1], n * [s, 1, 1], second=ring, fibre=run * [s, 1, 1])


# ------------------------------------------------------------------ the vesicles
def folded():
    """One tube, folded to and fro in a flat bundle, with side pouches and a hooked blind end: its middle line, radii, and the axes of the bundle."""
    axis = curve(VESICLE, step=.25)
    t = along(axis)
    back = unit(np.array([0, 1., 0]) - t * t[:, 1:2])
    out = np.cross(back, t)                                                  # across it, outward and down
    n = 420
    u = np.linspace(0, 1, n)
    k = u * (len(axis) - 1)
    get = lambda x: np.stack([np.interp(k, np.arange(len(x)), x[:, m]) for m in range(3)], 1)
    turns = 11
    phase = turns * np.pi * (u ** .95 + .022 * noise(u * 100, 0 * u, 0 * u + 3, 16, 83))
    side = np.sign(np.sin(phase)) * np.abs(np.sin(phase)) ** .62             # it stays at one edge, then crosses to the other
    wide = 3.6 * smooth(u, .06, .24) * (1 + .16 * noise(u * 100, 0 * u, 0 * u, 13, 84))
    deep = 1.4 * smooth(u, .08, .24) * np.sin(phase * .5 + .6) + .4 * noise(u * 100, 0 * u, 0 * u + 9, 9, 85)
    p = get(axis) + (wide * side)[:, None] * get(out) + deep[:, None] * get(back)
    r = np.interp(u, [0, .08, .17, .3, 1], [.8, 1.0, 1.7, 2.6, 2.6]) * (1 + .13 * noise(u * 100, 0 * u, 0 * u + 20, 4.5, 86))
    knobs, rng = [], np.random.default_rng(89)
    for i in range(2, 10):                                                   # pouches where it turns
        q = min(int(np.argmin(np.abs(phase - (i + .5) * np.pi))) + rng.integers(-8, 9), n - 1)
        way = unit(np.sign(side[q]) * get(out)[q] * rng.uniform(.3, 1) + rng.normal(0, .8) * get(back)[q] + rng.normal(.2, .6) * t[0])
        knobs.append(np.stack([p[q], p[q] + way * rng.uniform(1.5, 2.4)]))
    return p, r, knobs, unit(axis[-1] - axis[0]), out.mean(0), back.mean(0)


def vesicle(kit, outside):
    p, r, knobs, up, out, back = folded()
    box = Box(p.min(0) - 5, p.max(0) + 5, .28)
    x, y, z = box.xyz
    body = path_field(box, p, r)
    for i, q in enumerate(knobs):
        body = least(body, path_field(box, q, np.array([1.9, 1.8 + .35 * np.sin(i * 2.2)])), 1.1)
    line = curve(VESICLE, step=.5)[16:-3]                                    # the folds are bound together: a flat core lies between them
    core = np.minimum.reduce([path_field(box, line + k * np.linspace(.1, 1, len(line)).clip(0, .6)[:, None] / .6 * out, np.linspace(1.2, 1.8, len(line))) for k in np.linspace(-2.4, 2.4, 9)])
    body = box.soften(least(body, core, 1.0), .34) + .16 * noise(x, y, z, 2.6, 87)
    v, f = cord.duct()[2:4]
    prostate = outside[0].at(outside[1], box.points()).reshape(box.shape)
    body = most(body, .15 - np.minimum(mesh_field(v, f, box, 4, .4), prostate), .5)      # it lies against the end part of the sperm duct, and on the prostate
    # a wide hollow with thin walls, parted into rooms where the tube turns on itself (T 857), its lining in a honeycomb of folds
    way = np.append(0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1)))
    rooms = np.concatenate([p[np.searchsorted(way, np.arange(12, way[-1] - 2, 4.6))], [q[1] for q in knobs]])
    d, i = cKDTree(rooms).query(box.points(), k=2, workers=CORES)
    parting = ((d[:, 1] ** 2 - d[:, 0] ** 2) / (2 * np.linalg.norm(rooms[i[:, 0]] - rooms[i[:, 1]], axis=1))).reshape(box.shape)
    one, two = cells(*np.broadcast_arrays(x, y, z), 1.5, 88)
    inner = box.soften(most(body + .52, .30 - parting, .7) + .26 * smooth(.36 - (two - one), 0, .36), .16)
    wall = most(body, -inner, .15)
    print('vesicle', [round(float(np.ptp(np.argwhere(body < 0) @ np.eye(3) * box.step @ d)), 1) for d in (up, out, back)], 'mm; its tube', round(length(p)), 'mm')
    whole = forms.without_crumbs(*box.surface(body), 5)
    for_right = lambda s: (s[0] * [-1, 1, 1], s[1][:, ::-1], s[2] * [-1, 1, 1])
    kit.put('right-seminal-vesicle', 'Right seminal vesicle', PROSTATE, 'vesicle', *for_right(whole))
    look = unit(.91 * back + .41 * out)                                       # the knife goes along its length, the face looks back and outward
    look = unit(look - up * (look @ up))
    e1, e2 = up, np.cross(look, up)
    mid = p.mean(0)
    solid = forms.without_crumbs(*box.surface(wall), .5)                      # small closed rooms stay: the cut face leaves them open
    for ((v, f, n), face), tail, name, group in zip(halves(solid, lambda q: box.at(wall, q), mid, e1, e2, .8, tuck=.02), ('-half', ''), ('Left seminal vesicle, near half', 'Left seminal vesicle'), (PROSTATE, PROSTATE)):
        outside, hollow = split((v, f, n), box.at(body, v) + .25)
        kit.put('left-seminal-vesicle' + tail, name, group, 'vesicle', *outside)
        kit.put('left-seminal-vesicle' + tail, name, group, 'vesicle hollow', *hollow)
        kit.put('left-seminal-vesicle' + tail, name, group, 'vesicle wall', *face)
    return box, body


# ------------------------------------------------------------------ nerves, and the glands below
def nerves(kit, bodies):
    """At both back corners of the prostate a loose bundle of nerve strands with a small artery and vein; they go on into the root of the spongy columns."""
    way = curve(np.array([(24.5, -66.5, 829), (21.4, -67.2, 819), (18.4, -68.0, 807), (14.8, -70.0, 795.5), (10.8, -74.6, 786.8), (8.2, -82.6, 781.8), (7.2, -90.5, 780.2), (5.6, -97.0, 777.6), (5.0, -101.5, 773.0)]), step=.8)
    u, w = carried(way, [1, 0, 0])
    s = np.arange(len(way)) * .8
    got, lines = {'nerve': [], 'artery': [], 'vein': []}, []
    for k in range(11):
        a = k * 2 * np.pi / 11 * 2 + 1.5 * noise(s, 0 * s + k, 0 * s, 17, 101)
        far = np.interp(s, [0, 20, 34, 50, s[-1]], [2.6, 2.0, 1.25, 1.1, .5]) * (.45 + .55 * (k % 3) / 2 + .35 * noise(s, 0 * s, 0 * s + k, 9, 102))
        p = way + (1.35 * far * np.cos(a))[:, None] * u + (.8 * far * np.sin(a))[:, None] * w
        for _ in range(12):                                                  # outside the gland and the vesicle
            for box, body in bodies:
                p = p + np.where(((p > box.low) & (p < [box.x[-1], box.y[-1], box.z[-1]])).all(1), np.maximum(.6 - box.at(body, p), 0), 0)[:, None] * box.slope(body, p)
            p[1:-1] += .25 * (p[:-2] + p[2:] - 2 * p[1:-1])
        first = int(abs(6 * np.sin(k * 2.3)))
        lines.append(np.concatenate([p[first:], np.full((len(p) - first, 1), .4)], 1))
        kind = 'artery' if k == 3 else 'vein' if k == 7 else 'nerve'
        got[kind].append(tube(p[first:], np.interp(s[first:], [0, s[-1]], [.40, .32]) if kind != 'nerve' else .20 + .05 * (k % 3), 7, 'round')[:3])
    np.savez(f'{HERE}/tmp/nerves.npz', *lines, *(q * [-1, 1, 1, 1] for q in lines))      # for the neighbors, which leave room for them
    for side, tail, name in ((-1, '', 'Nerve bundles of the prostate'), (1, '-left', 'Left prostate nerve bundle')):
        for tissue, tubes in got.items():
            v, f, n = join(*tubes)
            kit.put('prostate-nerves' + tail, name, PROSTATE, tissue, v * [side, 1, 1], f if side > 0 else f[:, ::-1], n * [side, 1, 1])


def peas(kit):
    """The two bulbourethral glands, 7 by 6, and their ducts, 25 long, to the floor of the urethra in the bulb."""
    mid = np.array([7.2, -81, 775])
    box = Box(mid - 5, mid + 5, .2)
    x, y, z = box.xyz
    d = np.sqrt(((x - mid[0]) / 3.5) ** 2 + ((y - mid[1]) / 3.3) ** 2 + ((z - mid[2]) / 3.0) ** 2)
    one, two = cells(*np.broadcast_arrays(x, y, z), 2.0, 91)
    body = (d - 1) * 3.1 + .30 * smooth(.5 - (two - one), 0, .5) - .12
    v, f, n = box.surface(box.soften(body, .16))
    p = curve(np.array([(6.2, -83.4, 773.4), (4.8, -86.4, 770.4), (3.4, -90.6, 767.2), (2.4, -95.6, 765), (1.5, -100.6, 763.6), (.9, -105.6, 763.0)]), step=.6)
    print('duct of the bulbourethral gland', round(length(p), 1), 'mm')
    v, f, n = join((v, f, n), tube(p, np.interp(np.arange(len(p)), [0, 3, len(p) - 1], [.7, .5, .42]), 8, 'round')[:3])
    both = join((v, f, n), (v * [-1, 1, 1], f[:, ::-1], n * [-1, 1, 1]))
    kit.put('bulbourethral-glands', 'Bulbourethral glands', PROSTATE, 'small gland', *both)


def build():
    kit = Kit()
    outside = gland(kit)
    urethra(kit)
    ejaculatory(kit)
    nerves(kit, (outside, vesicle(kit, outside)))
    peas(kit)
    return kit
