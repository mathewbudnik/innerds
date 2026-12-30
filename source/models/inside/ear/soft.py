"""What lies inside the bony form of the inner ear: the three ducts of the cochlea with the strip of the organ of Corti, the soft
canals with their crests, and the two sacs with their patches. Writes tmp/soft.npz (part|tissue|v, f, n, u) and tmp/nerve-ends.json,
the places where the balance nerve has to go. Run after inner.py: python3 models/inside/ear/soft.py [step in mm]"""
import json, os, sys, time
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import Delaunay
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spiral as sp
from contour import Box, contour, distance, line_distance, normals, pack
from rods import flow

HERE = os.path.dirname(os.path.abspath(__file__))
SHAPES = 'research/inside/ear/shapes'
STEP = float(sys.argv[1]) if len(sys.argv) > 1 else .07
t0 = time.time()
say = lambda *a: print(f'{time.time() - t0:5.0f} s', *a, flush=True)
unit = lambda q: np.asarray(q, float) / np.linalg.norm(q)
g = json.load(open(f'{SHAPES}/guide-lines.json'))
L = g.get('lines', g)
line = lambda name: np.array(L[name]['points'], float)
out = {}


def keep(part, tissue, v, f, n=None, u=None):
    key = f'{part}|{tissue}'
    while f'{key}|v' in out:
        key += '+'
    out[f'{key}|v'], out[f'{key}|f'] = np.asarray(v, np.float32), np.asarray(f, np.int32)
    out[f'{key}|n'] = np.asarray(normals(np.asarray(v, float), f) if n is None else n, np.float32)
    if u is not None:
        out[f'{key}|u'] = np.asarray(u, np.float32)


# ---------------------------------------------------------------- the cochlea: sections carried along the spiral
CUT = .25 - sp.START / 2 / np.pi                                             # the section of the cochlea falls at this share of each turn, and half a turn on
BACK, FRONT = [(.03, CUT), (CUT + .5, CUT + 1), (CUT + 1.5, CUT + 2), (CUT + 2.5, sp.TURNS)], [(CUT, CUT + .5), (CUT + 1, CUT + 1.5), (CUT + 2, CUT + 2.5)]
MEMBRANE = lambda t: np.interp(t, [0, 2.75], [.13, .42])                     # width of the basilar membrane [J80: .126 to .418]
SHELF, FLOOR, ROOF = .045, .53, .28                                          # half the thickness of the shelf, floor of the wedge, its height at the outer wall [look.md section 6]
CUSHION = .12                                                                # soft cushion between the wedge and the outer wall


def marks(t):
    """Where the wedge begins, where the shelf ends, where the membrane ends, how high the wedge is outside."""
    rho, zeta, half, tilt, up, low, reach = sp.shape(t)
    end = half - CUSHION
    return float(max(end - FLOOR, -half + .06)), float(end - MEMBRANE(t)), float(end), float(ROOF * min(1, up / .55)), float(half), float(up), float(low), float(reach)


def rounded(poly, soft, count):
    """A closed outline with its corners eased and its points evenly spaced."""
    poly = np.asarray(poly, float)
    q = np.vstack([poly, poly[:1]])
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
    m = 600
    fine = np.stack([np.interp(np.arange(m) / m * s[-1], s, q[:, k]) for k in range(2)], 1)
    fine = nd.gaussian_filter1d(fine, soft / (s[-1] / m), axis=0, mode='wrap')
    return fine[(np.arange(count) * m // count)]


def arch(half, tall, lo, hi, reach=0, p=2.5, count=60):
    """The outline of the bony tube above (tall > 0) or below the line of the shelf, from the inner to the outer end."""
    a = np.linspace(np.pi, 0, count)
    x, y = np.cos(a), np.sin(a)
    x = np.sign(x) * abs(x) ** (2 / p) * np.where(x < 0, half + reach, half)
    y = abs(tall) * y ** (2 / p)
    k = (y >= np.interp(x, [-half - reach, half], [lo, hi]))
    return np.stack([x[k], np.sign(tall) * y[k]], 1)


def sections(t):
    a, lip, end, tall, half, up, low, reach = marks(t)
    e = .006
    roof = lambda x: np.interp(x, [a, end + CUSHION], [SHELF + .022, SHELF + .022 + tall * (end + CUSHION - a) / (end - a)])
    top = arch(half - e, up - e, SHELF, roof(half))
    upper = np.vstack([top, [[half - e, roof(half)], [end, roof(end)], [a, roof(a)], [-half + e, SHELF]]])
    wedge = np.array([[a, SHELF], [a + .04, SHELF + .03], [end, SHELF + tall], [end, .02], [lip + .02, .015], [lip - .02, SHELF]])
    below = arch(half - e, -(low - e), SHELF, .02, reach)
    lower = np.vstack([below, [[half - e, -.02], [lip, -.02], [lip - .03, -SHELF], [-half - reach + e, -SHELF]]])
    return rounded(upper, .035, 44), rounded(wedge, .012, 26), rounded(lower, .035, 44)


def carry(turns, outlines, closed=True):
    """A sheet through outlines set along the spiral."""
    v = np.stack([sp.spot(np.full(len(o), t), o[:, 0], o[:, 1]) for t, o in zip(turns, outlines)])
    n, m = v.shape[:2]
    i, j = np.meshgrid(np.arange(n - 1), np.arange(m if closed else m - 1), indexing='ij')
    a, b, c, d = i * m + j, i * m + (j + 1) % m, (i + 1) * m + (j + 1) % m, (i + 1) * m + j
    f = np.stack([a, b, c, a, c, d], -1).reshape(-1, 3)
    return v.reshape(-1, 3), f


def inside(p, poly):
    x, y = p.T
    a, b = poly, np.roll(poly, -1, 0)
    hit = ((a[:, 1] > y[:, None]) != (b[:, 1] > y[:, None])) & (x[:, None] < (b[:, 0] - a[:, 0]) * (y[:, None] - a[:, 1]) / (b[:, 1] - a[:, 1] + 1e-15) + a[:, 0])
    return hit.sum(1) % 2 == 1


def face(t, toward):
    """The cut face at one place of the spiral: all that is not duct inside the round bony tube, laid out for the picture of the section."""
    half, up, low, reach = marks(t)[4:]
    rim = np.vstack([arch(half, up, 0, 0, count=140), arch(half, -low, 0, 0, reach, count=140)[::-1]])
    def fine(o, gap):
        q = np.vstack([o, o[:1]])
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
        k = np.linspace(0, s[-1], int(s[-1] / gap), endpoint=False)
        return np.stack([np.interp(k, s, q[:, d]) for d in range(2)], 1)
    holes = [fine(o, .018) for o in sections(t)]
    rim = fine(rim, .02)
    p = np.vstack([rim, *holes])
    d = Delaunay(p).simplices
    c = p[d].mean(1)
    good = inside(c, rim) & ~np.any([inside(c, h) for h in holes], 0)
    v = sp.spot(np.full(len(p), t), p[:, 0], p[:, 1])
    v, f = pack(v, d[good])
    side = np.einsum('ij,ij->i', np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), np.tile(toward, (len(f), 1)))
    f[side < 0] = f[side < 0][:, ::-1]
    r = v - sp.O
    return v, f, np.stack([r @ sp.W, r @ sp.AX], 1)                          # places in the plane, mm; parts.py turns them into places in the picture


def organ(t):
    """The strip of the organ of Corti: a low hump on the membrane, .125 high, with the flap over it."""
    a, lip, end, *_ = marks(t)
    b = min(.30, end - lip + .06)
    x = np.array([0, .04, .16, .36, .55, .75, .92, 1, .9, .5, .1]) * b + lip - .05
    y = np.array([0, .055, .105, .122, .125, .105, .055, 0, -.004, -.004, -.004]) + .016
    return rounded(np.stack([x, y], 1), .008, 18)


_h = json.load(open(f'{HERE}/tmp/hollow.json'))
_wide, _deep = Box(_h['low'], _h['high'], _h['step']), np.load(f'{HERE}/tmp/hollow.npy')


def within(v):
    """The first stretch of the ducts, by rule a little wider than the cast, drawn in where it would come through the bone (.4 thick)."""
    for _ in range(12):
        over = np.clip(_wide.at(_deep, v) - .03, 0, .05)
        g = np.stack([_wide.at(_deep, v + e * .1) - _wide.at(_deep, v - e * .1) for e in np.eye(3)], 1)
        v = v - g / np.linalg.norm(g, axis=1, keepdims=True).clip(1e-6) * over[:, None]
    return v


for half, spans in (('', BACK), ('-front', FRONT)):
    for lo, hi in spans:
        turns = np.linspace(lo, hi, max(3, int((hi - lo) * 64)))
        all_ = [sections(t) for t in turns]
        for k, tissue in enumerate(('upper duct', 'middle duct', 'lower duct')):
            v, f = carry(turns, [s[k] for s in all_])
            v = within(v)
            n = -normals(v, f)
            m = v.reshape(len(turns), -1, 3).mean(1).repeat(len(all_[0][k]), 0)
            n *= np.sign(np.einsum('ij,ij->i', n, m - v).sum())
            if np.einsum('ij,ij->', normals(v, f), n) < 0:
                f = f[:, ::-1]
            keep('cochlear-ducts' + half, tissue, v, f, n)
        o = [organ(t) for t in turns]
        v, f = carry(turns, o)
        m = len(o[0])
        ends = [np.stack([np.zeros(m - 2, int), np.arange(1, m - 1), np.arange(2, m)], 1)]
        f = np.vstack([f, ends[0][:, ::-1], ends[0] + len(v) - m])
        c = v.mean(0)
        if np.einsum('ij,ij->', v[f[:, 0]] - c, np.cross(v[f[:, 1]] - c, v[f[:, 2]] - c)) < 0:
            f = f[:, ::-1]
        w = v[f].reshape(-1, 3)                                              # corners of their own at the two ends
        keep('hearing-organ' + half, 'organ', v, f)
        for t in (lo, hi):
            if abs((t - CUT) * 2 - round((t - CUT) * 2)) < 1e-6:
                v, f, u = face(t, -sp.U if not half else sp.U)
                keep('cochlear-ducts' + half, 'section', v, f, np.tile(-sp.U if not half else sp.U, (len(v), 1)), u)
say('ducts', sum(len(out[k]) for k in out if k.endswith('|f')), 'triangles')

# ---------------------------------------------------------------- the soft canals and the two sacs
box = Box((-8.2, -.9, -3.3), (1.5, 10.7, 9.6), STEP)
room = json.load(open(f'{HERE}/tmp/hollow.json'))
wide = Box(room['low'], room['high'], room['step'])
deep = np.load(f'{HERE}/tmp/hollow.npy')
P = box.points()
bone = nd.map_coordinates(deep, wide.index(P.reshape(-1, 3)).T.astype(np.float32), order=1, mode='nearest').reshape(box.shape)
smooth_min = lambda a, b, k: np.minimum(a, b) - np.maximum(k - abs(a - b), 0) ** 2 / (4 * k)
smooth_max = lambda a, b, k: -smooth_min(-a, -b, k)


def member(name, ease=.0):
    s = np.load(f'{SHAPES}/membranes-in-zeta/{name}.npz')
    return distance(s['v'].astype(float), s['f'].astype(int), box, .8) + ease


mean = lambda name: np.load(f'{SHAPES}/membranes-in-zeta/{name}.npz')['v'].astype(float).mean(0)
AMP = {'front': (mean('ls_Hsapiens_Aa'), 'front-duct', -1), 'side': (mean('ls_Hsapiens_Al'), 'side-duct', 0), 'back': (mean('ls_Hsapiens_Ap'), 'back-duct', -1)}
UTRICLE = mean('ls_Hsapiens_utricle')
R = .18                                                                      # .36 across [Johnson: .10 mm2]
crus = (line('front-duct')[0] + line('back-duct')[0]) / 2 + [.02, -.12, -.35]
low = np.array([-.75, 3.35, .8])                                             # where the shared leg opens into the utricle
shared = [crus, crus * .5 + low * .5 + [.12, .12, .05], low]
legs = {'front': (line('front-duct')[1:], shared), 'back': (line('back-duct')[1:], shared), 'side': (line('side-duct')[::-1][1:], [[-1.5, 3.85, .8], [-1.25, 3.1, .75]])}
canals = np.full(box.shape, 3., np.float32)
for name, (c, key, end) in AMP.items():                                      # each canal is one line, from its swelling round to the utricle
    duct, leg = legs[name]                                                   # `duct` ends at the swelling, `leg` leads from its other end into the utricle
    duct = duct[:-1]
    to = unit(UTRICLE - c)
    q = np.vstack([np.array(leg)[::-1], duct, c, c + to * .6])
    path, k = flow(q, 260, .0)
    at = k[np.linalg.norm(path - c, axis=1).argmin()]
    x = k - at
    r = R + .56 * np.where(x < 0, np.exp(-(abs(x) / .72) ** 2.4), .72 + .28 * np.exp(-(x / .5) ** 2))      # the swelling, 2.3 long, drop shaped
    r = np.maximum(r, np.interp(k, [0, 1.2, 2.6, 3.4], [.34, .27, .22, R]) if name != 'side' else np.interp(k, [0, .8, 1.4], [.30, .22, R]))
    canals = smooth_min(canals, line_distance(path, box, 1.6, r), .10)
sac = smooth_min(member('ls_Hsapiens_utricle'), member('ls_Hsapiens_UCp', .12), .35)
ball = member('mesh_david_sacculus')
canals, sac, ball = (smooth_max(q, bone + .07, .1) for q in (canals, sac, ball))      # nothing touches the bone
say('sacs and canals', box.shape)
SACCULE = mean('mesh_david_sacculus')
pipe = line_distance([SACCULE + [0, 0, -.5], [-.75, .15, -1.35], sp.spot(.05, 0, .12)], box, .6, .07)
two = smooth_min(sac, smooth_min(ball, np.maximum(pipe, bone + .05), .1), .06)
joined = smooth_min(canals, two, .2)
own = smooth_max(canals, -1.0 * (two - .0) - .0, .02)
split = nd.gaussian_filter(canals - two, .8)
slope = lambda field, v: (lambda n: n / np.linalg.norm(n, axis=1, keepdims=True).clip(1e-12))(np.stack([box.at(field, v + np.eye(3)[k] * STEP * .6) - box.at(field, v - np.eye(3)[k] * STEP * .6) for k in range(3)], 1))
for name, side in (('soft-canals', split), ('utricle-saccule', -split)):
    v, f, label = contour([joined, side], box)
    a, b = pack(v, f[label == 0])
    keep(name, 'soft wall', a, b, slope(joined, a))
    say(name, len(b))

# the crests: a ridge across each swelling where the nerve comes in, and the jelly flap that shuts it
ends = {}
for name, (c, key, end) in AMP.items():
    q = line(key)
    along = unit(q[-1] - q[-4]) if end else unit(q[0] - q[3])
    m = c - q.mean(0)
    m = unit(m - along * (m @ along))                                        # the outer side of the hoop, away from its middle
    r = np.linspace(0, 1.6, 81)
    wall = r[np.argmax(box.at(joined, c + r[:, None] * m) > -.03)]
    back = r[np.argmax(box.at(joined, c - r[:, None] * m) > -.03)]
    x, y = (P - c) @ along, (P - c) @ m
    ridge = smooth_max(abs(x) - .10 - .10 * np.clip((y - wall + .5) / .5, 0, 1), wall - .44 - y, .16)
    v, f, _ = contour([smooth_max(joined + .035, ridge, .05)], box)
    keep('soft-canals', 'sense', v, f)
    v, f, _ = contour([smooth_max(joined + .045, np.maximum(abs(x) - .085, y - wall + .43), .05)], box)
    keep('soft-canals', 'jelly', v, f)
    ends[name] = {'wall': (c + m * (wall + .03)).tolist(), 'out': m.tolist()}
    say('crest', name, 'wall at', round(float(wall), 2), 'other side', round(float(back), 2))

# the patches: 3.3 mm2 on the floor of the utricle, 2.2 mm2 on the inner wall of the saccule [Igarashi], each under a layer of crystals
for name, field, c, m, size, turn_ in (('utricle', sac, UTRICLE, unit([-.25, -.35, -.9]), (1.355, .91), [.3, .9, -.35]), ('saccule', ball, SACCULE, unit([.88, -.42, -.1]), (.98, .71), [.1, .3, .95])):
    a1 = unit(np.array(turn_) - m * (np.array(turn_) @ m))
    a2 = np.cross(m, a1)
    d = P - c
    r = np.linspace(0, 2.4, 121)
    wall = r[np.argmax(box.at(field, c + r[:, None] * m) > -.02)]
    e = (np.sqrt((d @ a1 / size[0]) ** 2 + (d @ a2 / size[1]) ** 2) - 1) * size[1]
    mine = np.maximum(e, .15 - d @ m)
    v, f, _ = contour([smooth_max(np.maximum(field + .03, -field - .16), mine, .06)], box)
    keep('utricle-saccule', 'sense', v, f)
    area = (np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1) / 2)[abs(box.at(field, v[f].mean(1)) + .03) < .02].sum()
    v, f, _ = contour([smooth_max(np.maximum(field + .165, -field - .25), mine + .05, .06)], box)
    keep('utricle-saccule', 'crystals', v, f)
    ends[name] = {'wall': (c + m * (wall + .03)).tolist(), 'out': m.tolist()}
    say('patch', name, 'area', round(float(area), 2), 'mm2')
json.dump(ends, open(f'{HERE}/tmp/nerve-ends.json', 'w'))
np.savez(f'{HERE}/tmp/soft.npz', **out)
say('done', sum(len(out[k]) for k in out if k.endswith('|f')), 'triangles')
