"""The two heads as grids laid over the cross-sections of BodyParts3D (FJ1478, FJ1512), with their ends built anew (look.md, section 3).
Rows run from the elbow up, columns counterclockwise seen from above; four columns make a bundle. Both start at the front edge of the face on which the heads touch.
  short head: front edge -> front, inner side, back -> back edge, then along the long head -> front edge
  long head:  front edge -> along the short head -> back edge, then back, outer side, front -> front edge"""
from common import *
import bp3d

CUT, HINGE = 1165., 1110.
read = lambda sid: (lambda a: (a[0] * 1000, a[1]))(bp3d.arrays(sid))
SOURCE = {k: read(s) for k, s in dict(long='FJ1478', short='FJ1512', radius='FJ3349', scapula='FJ3384').items()}
FINE = 720                                                                  # points round a cross-section while it is worked on


def even(p, n=FINE):
    """A closed line as so many points at equal steps."""
    q = np.vstack([p, p[:1]])
    s = run(q)
    return np.stack([np.interp(np.arange(n) / n * s[-1], s, q[:, k]) for k in range(p.shape[1])], 1)


def outline(kind, z, soft=2.):
    """The line in which a level plane cuts a source shape, counterclockwise, its facets evened out over `soft` mm."""
    v, f = SOURCE[kind]
    h = v[:, 2] - z + 1e-6
    c = f[(h[f].min(1) < 0) & (h[f].max(1) > 0)]
    key = lambda q: (round(q[0] / .05), round(q[1] / .05))
    ends, near = [], {}
    for t in c:
        p = [v[a, :2] + h[a] / (h[a] - h[b]) * (v[b, :2] - v[a, :2]) for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])) if h[a] * h[b] < 0]
        if len(p) == 2 and np.linalg.norm(p[0] - p[1]) > .004:
            near.setdefault(key(p[0]), []).append((len(ends), p[1]))
            near.setdefault(key(p[1]), []).append((len(ends), p[0]))
            ends.append(p)
    used, best = set(), None
    for k, (a, b) in enumerate(ends):
        if k in used:
            continue
        used.add(k)
        chain = [a, b]
        while more := [(m, q) for m, q in near[key(chain[-1])] if m not in used]:
            used.add(more[0][0])
            chain.append(more[0][1])
        chain = np.array(chain)
        if best is None or abs(area(chain)) > abs(area(best)):
            best = chain
    p = even(best if area(best) > 0 else best[::-1])
    return smoothed(p, soft * FINE / run(np.vstack([p, p[:1]]))[-1], wrap=True)


def middle(p):
    q = np.roll(p, -1, 0)
    w = p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]
    return ((p + q) * w[:, None]).sum(0) / (3 * w.sum())


def stretch(p, a, b, at):
    """Points at these shares of the way along a closed line of evenly spaced points, from its point a on to its point b."""
    x = a + np.asarray(at) * ((b - a) % len(p))
    i = np.floor(x).astype(int)
    return p[i % len(p)] + (x - i)[:, None] * (p[(i + 1) % len(p)] - p[i % len(p)])


def oval(wide, thick, power=2.):
    """A flat cord's section, front at -y, from a circle (power 2) to a rounded bar; with its four corners' places."""
    t = np.linspace(0, 2 * np.pi, 4 * FINE + 1)[:-1]
    p = np.stack([wide / 2 * np.sign(np.cos(t)) * np.abs(np.cos(t)) ** (2 / power), thick / 2 * np.sign(np.sin(t)) * np.abs(np.sin(t)) ** (2 / power)], 1)
    q = even(p)
    corner = lambda deg: int(np.argmin(np.linalg.norm(q - p[int(deg / 360 * len(p))], axis=1)))
    return q, {d: corner(d) for d in (45, 135, 225, 315)}


# ------------------------------------------------------------------ columns
def bundles(length, mean, seed):
    """Columns for a stretch of surface so long: for every bundle a groove and three points on its back: their shares of the way, their height (0 in the groove, 1 on the crest), the number of the bundle."""
    wide = np.random.default_rng(seed).uniform(.6, 1.4, int(round(length / mean)))
    ends = np.append(0, np.cumsum(wide)) / wide.sum()
    at = np.concatenate([[a, a + .2 * (b - a), a + .5 * (b - a), a + .8 * (b - a)] for a, b in zip(ends, ends[1:])])
    return at, np.tile([0, .72, 1, .72], len(wide)) * np.repeat(wide, 4) ** .6, np.repeat(np.arange(len(wide)), 4)


FREE, TOUCH = {'short': bundles(64, 1.75, 3), 'long': bundles(74, 1.75, 5)}, bundles(32, 2.4, 7)
SIDE = {'short': (225, 135), 'long': (315, 45)}                             # where front and back edge of the touching face lie on a section, in degrees
FACE = {'short': TOUCH[0], 'long': (1 - np.roll(TOUCH[0][::-1], 1)) % 1}    # the same places on both heads, counted from either edge


def lay(kind, p, front, back):
    """The columns of a head on a section, given the places of its two edges."""
    if kind == 'short':
        return np.concatenate([stretch(p, front, back, FREE[kind][0]), stretch(p, back, front, FACE[kind])])
    return np.concatenate([stretch(p, front, back, FACE[kind]), stretch(p, back, front, FREE[kind][0])])


_back = lambda a: np.roll(a[::-1], 1)
HIGH = {'short': np.concatenate([FREE['short'][1], TOUCH[1]]), 'long': np.concatenate([_back(TOUCH[1]), FREE['long'][1]])}
WHO = {'short': np.concatenate([FREE['short'][2], TOUCH[2] + 100]), 'long': np.concatenate([TOUCH[2] + 100, FREE['long'][2]])}
TOUCHING = {k: WHO[k] >= 100 for k in WHO}


# ------------------------------------------------------------------ the tendon at the elbow
def bone(z, way=(.93, -.37)):
    """The radius at a height: its outline in steps of 0.1 mm away from the spot on its inner side where the tendon ends, and which way it faces there."""
    p = outline('radius', z, 1.5)
    s = run(np.vstack([p, p[:1]]))
    turn = np.degrees(np.arctan2(*(p - middle(p)).T[::-1])) - np.degrees(np.arctan2(way[1], way[0]))
    at = s[np.argmin(abs((turn + 180) % 360 - 180))]
    w = np.arange(-9, 9.05, .1)
    q = np.stack([np.interp((at - w) % s[-1], s, np.append(p[:, k], p[0, k])) for k in (0, 1)], 1)      # w runs clockwise: toward the front, where the short head's strand lies
    t = np.gradient(q, axis=0)
    return q, unit(np.stack([-t[:, 1], t[:, 0]], 1))


LOW, UP = 993., 1100.
BONE = {z: bone(z) for z in np.arange(LOW - 1, 1022, 1.)}
_z = np.arange(LOW - 1, UP + 1, 1.)
_way = np.array([1016, 1025, 1035, 1045, 1055, 1065, 1075, 1085, 1100])     # middle of the source's tendon, eased toward the seam between the heads above
_x = np.interp(_z, _way, [-222.6, -220.0, -217.4, -215.4, -214.2, -213.2, -211.6, -209.6, -206.8])
_y = np.interp(_z, _way, [-84.0, -85.4, -86.4, -87.2, -87.9, -88.8, -90.2, -91.8, -94.4])
_foot = np.array([BONE[min(z, 1021.)][0][90] + 1.5 * BONE[min(z, 1021.)][1][90] for z in _z])
_mid = smoothed(mix(_foot, np.stack([_x, _y], 1), ease(_z, 1008, 1024)[:, None]), 3)
_out = np.array([BONE[min(z, 1012.)][1][90] for z in _z])
_turn = np.degrees(np.arctan2(-_out[:, 1], -_out[:, 0])) % 360              # which way the bone lies from the tendon
_turn = mix(_turn, 270., ease(_z, 1009, 1064))                              # its front face looks forward above and comes to lie against the bone below: a quarter turn


def tendon(z):
    """Middle line of the elbow tendon at a height, which way its front face looks, and the way from the long head's strand to the short head's."""
    c = np.stack([np.interp(z, _z, _mid[:, k]) for k in (0, 1)], -1)
    a = np.radians(np.interp(z, _z, _turn))
    f = np.stack([np.cos(a), np.sin(a)], -1)
    return c, f, np.stack([-f[..., 1], f[..., 0]], -1)


def strand(kind, z):
    """One head's strand of the elbow tendon at a height: a rounded bar 4.2 wide and 3 thick, which spreads over the bone at its end, the long head's higher, the short head's lower."""
    lies = lambda z: 3 * ease(z, 1001.5, 1015)                               # how thick the long head's end is where the short head's passes over it
    if kind == 'long':
        thick, wide, w0, off = lies(z), mix(8.8, 4.15, ease(z, 1008, 1024)), -2.15 * ease(z, 1008, 1024), 0
    else:
        thick, wide, w0 = 3 * ease(z, 992.5, 1004), mix(8.8, 4.15, ease(z, 997, 1013)), 2.15 * ease(z, 997, 1013)
        off = lies(z) * (1 - ease(z, 1010, 1023))
    thick = max(thick, .12)
    p, at = oval(wide, thick, 2.8)
    c, f, w = tendon(z)
    free = c + (p[:, :1] + w0) * w - p[:, 1:] * f + (-off) * f
    q = BONE[min(max(round(z), LOW - 1), 1021.)]
    x = np.clip((p[:, 0] + w0) / .1 + 90, 0, 180)
    on = lambda a: np.stack([np.interp(x, np.arange(181), a[:, k]) for k in (0, 1)], 1)
    tight = on(q[0]) + on(q[1]) * (p[:, 1:] + thick / 2 + off - .15)
    xy = mix(tight, free, ease(z, 1010, 1024))
    return np.c_[xy, np.full(len(xy), z)], at[SIDE[kind][0]], at[SIDE[kind][1]]


# ------------------------------------------------------------------ the short head's strap at the shoulder
_s = np.array([1195, 1220, 1240, 1255, 1270, 1295, 1318, 1330])            # its top sits on the middle of the tip of the coracoid process
_sx = [-171.5, -167.0, -164.0, -162.2, -158.4, -148.4, -138.0, -132.6]
_sy = [-93, -92, -91, -90.6, -91, -93.8, -96.8, -98.2]
_zz = np.arange(1190, 1336, 1.)
STRAP = _zz, np.stack([smoothed(np.interp(_zz, _s, _sx), 6), smoothed(np.interp(_zz, _s, _sy), 6)], 1)


def strap(z, wide=24.3, thick=5.9):
    """A flat fleshy strap, square to its own way: 24 by 6 as measured 20 mm below its top, narrower above, where it sits on the tip of the bone."""
    wide = mix(wide, 15.5, ease(z, 1299, 1318))
    at = lambda z: np.array([np.interp(z, STRAP[0], STRAP[1][:, k]) for k in (0, 1)] + [z])
    up = unit(at(z + 2) - at(z - 2))
    n = np.array([mix(.12, .38, ease(z, 1235, 1315)), -.95, 0])
    n = unit(n - up * (n @ up))
    w = np.cross(up, n)
    w = w if w[0] > 0 else -w
    p, c = oval(wide, thick, 3.4)
    return at(z) + p[:, :1] * w - p[:, 1:] * n, c[225], c[135]


# ------------------------------------------------------------------ the long head's tendon: down from the socket, over the ball, through the groove; its way as in the source
BALL = np.array([-162.1, -75.8, 1315.3])
CORD = smooth_path(np.array([[-180.4, -88.8, 1240], [-178.6, -88.2, 1255], [-177.4, -88.0, 1265], [-177.0, -88.4, 1275], [-177.3, -89.0, 1285], [-177.6, -89.9, 1295], [-177.9, -91.2, 1305], [-177.6, -92.3, 1315],
                             [-175.6, -92.8, 1324.5], [-172, -92.2, 1329.6], [-168, -91.3, 1333.2], [-164, -89.3, 1335.8], [-160, -87.2, 1337.0], [-156, -85.2, 1336.9], [-152, -83.0, 1336.0], [-148, -80.2, 1334.4], [-144, -77.1, 1332.3], [-140, -73.8, 1330.2], [-137.6, -72, 1328.6]]), 240)
CORD = np.vstack([CORD[:1], smoothed(CORD, 7)[1:-1], CORD[-1:]])                    # an even curve: no corners where the points lie


def cord(s):
    """A section of that tendon, so far (mm) along it from z 1240: 6 wide and 4.3 thick in the groove, 6.6 wide at the joint."""
    d = run(CORD)
    at = lambda s: np.array([np.interp(s, d, CORD[:, k]) for k in range(3)])
    c, t = at(s), unit(at(s + 1) - at(s - 1))
    n = mix(np.array([0, -1., 0]), unit(c - BALL), ease(c[2], 1312, 1326) if c[0] < -170 else 1)
    n = unit(n - t * (n @ t))
    w = np.cross(t, n)
    p, k = oval(mix(6., 6.6, ease(s, 85, 110)), 4.3, 2.3)
    return c + p[:, :1] * w - p[:, 1:] * n, k[315], k[45]


# ------------------------------------------------------------------ both heads, row by row
def edges(z):
    """The two sections of the source at a height, with the edges of the face on which they touch."""
    s, l = outline('short', z), outline('long', z)
    way = np.arctan2(*(middle(l) - middle(s))[::-1])
    tip = lambda turn: int(np.argmax((s - middle(s)) @ [np.cos(way + np.radians(turn)), np.sin(way + np.radians(turn))]))
    f, b = tip(44), tip(-50)
    return s, l, f, b, int(np.argmin(np.linalg.norm(l - s[f], axis=1))), int(np.argmin(np.linalg.norm(l - s[b], axis=1)))


given = np.arange(1086, 1253, 3.)
_e = [edges(z) for z in given]
level = lambda p, z: np.c_[p, np.full(len(p), z)]
FROM = {'short': np.array([lay('short', level(s, z), f, b) for z, (s, l, f, b, _, _) in zip(given, _e)]), 'long': np.array([lay('long', level(l, z), f, b) for z, (s, l, _, _, f, b) in zip(given, _e)])}
FROM = {k: smoothed(v, 2.2) for k, v in FROM.items()}                       # facets of the source, 7 to 8 mm long, evened out along the belly too
_n = {k: int(TOUCHING[k].sum()) for k in TOUCHING}
_s = np.where(TOUCHING['short'])[0]                                         # the touching columns of the short head, back edge to front edge, and the same places on the long head
_l = np.append(_n['long'], np.arange(_n['long'] - 1, 0, -1))
_face = (FROM['short'][:, _s] + FROM['long'][:, _l]) / 2
_t = np.gradient(_face[..., :2], axis=1)
_n = unit(np.stack([_t[..., 1], -_t[..., 0]], -1)) * np.interp(np.arange(len(_s)), [0, 3, len(_s) - 4, len(_s) - 1], [.2, .45, .45, .2])[None, :, None]
FROM['short'][:, _s, :2] = _face[..., :2] - _n * .55                        # one face for both, half a millimeter between them: room for the sheet of tendon that lies there
FROM['long'][:, _l, :2] = _face[..., :2] + _n * .55


def source(kind, z):
    z0 = np.clip(z, given[0], given[-1])
    i = min(int((z0 - given[0]) / 3), len(given) - 2)
    p = mix(FROM[kind][i], FROM[kind][i + 1], (z0 - given[i]) / 3)
    return np.c_[p[:, :2], np.full(len(p), z)]


def rows(kind):
    """All rows of a head from the elbow up, still without bundles."""
    low = np.arange(LOW if kind == 'short' else 1001., 1096, 2.75)
    mid = np.concatenate([np.linspace(low[-1], HINGE, 5)[1:], np.linspace(HINGE, CUT, 13)[1:], np.linspace(CUT, 1250, 19)[1:]])
    out = []
    for z in np.concatenate([low, mid]):
        p, t = source(kind, z), 1 - ease(z, 1058, 1098)
        if t > 0:
            p = mix(p, lay(kind, *strand(kind, z)), t)
        if kind == 'short' and z > 1196:
            p = mix(p, lay(kind, *strap(z)), ease(z, 1196, 1256))
        if kind == 'long' and z > 1240:
            p = mix(p, lay(kind, *cord(z - 1240)), ease(z, 1232, 1262))
        out.append(p)
    if kind == 'short':
        out += [lay(kind, *strap(z)) for z in np.arange(1254, 1319, 4.)]
    else:
        out += [mix(source(kind, 1240 + s), lay(kind, *cord(s)), ease(1240 + s, 1232, 1262)) for s in (13.5, 17, 20.5)] + [lay(kind, *cord(s)) for s in np.append(np.arange(24, 62, 3.5), np.arange(62.5, run(CORD)[-1] - .8, 1.7))]
    out = np.array(out)
    even_ = smoothed(out[..., :2], 2.2)
    out[..., :2] = mix(out[..., :2], even_, (ease(out[:, 0, 2], 999, 1010) * (1 - ease(out[:, 0, 2], 1040, 1060)))[:, None, None])
    return out


if __name__ == '__main__':
    import look
    from PIL import Image
    G = {k: rows(k) for k in ('short', 'long')}
    np.savez(f'{TMP}/rows.npz', **G)
    for k, p in G.items():
        q = p[np.argmin(abs(p[:, 0, 2] - CUT))]
        print(k, p.shape, 'area at the cut', round(area(q[:, :2])), 'columns', len(HIGH[k]))
    for z in (1080, 1060, 1045, 1030, 1015, 1005, 996):
        c, f, w = tendon(z); print(z, c.round(1), 'front looks', f.round(2), 'short strand lies', w.round(2))
    sh = [(p.reshape(-1, 3), rings(p), np.array([.55, .2, .18]) if k == 'long' else np.array([.75, .35, .25]), None) for k, p in G.items()]
    ims = [look.picture(sh, az, 5, (-180, -88, 1165), 360, 560) for az in (37, 0, 90, 180)]
    im = Image.new('RGB', (560 * 4, 560)); [im.paste(x, (560 * i, 0)) for i, x in enumerate(ims)]; im.save(sys.argv[1])
