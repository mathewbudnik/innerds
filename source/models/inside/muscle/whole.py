"""The muscle at rest, life size, where it lies in the body: two heads with their tendons and sheets, sheath, nerve, vessels, bones as glass."""
from common import *
import belly
from belly import CUT, HINGE, HIGH, TOUCHING, WHO
from cells import rounded, tiles
from scipy.ndimage import maximum_filter1d, minimum_filter1d
from scipy.spatial import cKDTree

store = Store()
SWING = 15., np.array([0, 1., 0])                                           # the short head swings inward by so many degrees when the heads part

# ------------------------------------------------------------------ bundles on both bellies
UPPER = {'short': (1200, 1256), 'long': (1236, 1262)}


def hits(p, way, most):
    """How far it is from each point along a direction to the shoulder blade, or nan."""
    v, f = belly.SOURCE['scapula']
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    h = np.cross(way, c - a)
    d = ((b - a) * h).sum(1)
    out = np.full(len(p), np.nan)
    for i, o in enumerate(p):
        s = o - a
        u = (s * h).sum(1) / d
        q = np.cross(s, b - a)
        w, t = q @ way / d, ((c - a) * q).sum(1) / d
        t = t[(u >= 0) & (w >= 0) & (u + w <= 1) & (t > 0) & (t < most)]
        out[i] = t.min() if len(t) else np.nan
    return out


def dress(kind):
    """The bundles of a head: grooves and backs that wander and fade along the belly. Gives back points, normals and the way of the fibers, all [row, column, 3]."""
    p = belly.rows(kind)
    z = p.mean(1)[:, 2]
    p = smoothed(p, 1.4, 1, wrap=True)
    up_ = unit(p[-1].mean(0) - p[-3].mean(0))                               # both heads go on until they meet the shoulder blade
    if kind == 'short':                                                     # over its last centimeter it draws in as far as the tip of the bone is narrower than the strap
        mid_, held = p[-1].mean(0), np.ones(p.shape[1])
        for _ in range(12):
            d = hits(mid_ + (p[-1] - mid_) * held[:, None] - up_ * 6, up_, 16) - 6
            held = np.where((np.isnan(d) | (d > 6)) & (held > .45), held - .05, held)
        held = smoothed(minimum_filter1d(held, 9, mode='wrap'), 4, wrap=True)
        k = ease(np.arange(len(p)), len(p) - 6, len(p) - 1)[:, None, None]
        c = p.mean(1, keepdims=True)
        p = mix(p, c + (p - c) * held[None, :, None], k)
    far = hits(p[-1] - up_ * 4, up_, 24) - 4 + .6
    if kind == 'long':
        far = smoothed(np.where(np.isnan(far), np.nanpercentile(far, 50), far), 20, wrap=True)
    else:                                                                   # its flesh ends 1 mm deep in the bone, all round
        ok, c = np.where(~np.isnan(far) & (far < 7))[0], np.arange(len(far))
        far = smoothed(np.interp(c, ok, far[ok], period=len(far)), 2, wrap=True) + .7
    p = p + (np.linspace(0, 1, len(p)) > .5)[:, None, None] * (ease(np.arange(len(p)), len(p) - (9 if kind == 'short' else 5), len(p) - 1)[:, None] * far)[..., None] * up_
    n = normals(p.reshape(-1, 3), rings(p)).reshape(p.shape)
    round_ = np.linalg.norm(p - np.roll(p, 1, 1), axis=-1).sum(1)
    fleshy = np.interp(round_, [18, 60], [.1, 1])                            # tendons are nearly smooth
    who, high, touch = WHO[kind], HIGH[kind], TOUCHING[kind]
    first = np.where(np.diff(who, prepend=-1))[0]                            # each bundle's first column lies in its groove
    k = np.repeat(np.arange(len(first)), 4)
    s = np.tile([0, .2, .5, .8], len(first))
    Z = np.repeat(np.arange(len(p))[:, None], len(first), 1) * np.linalg.norm(np.diff(p.mean(1), axis=0), axis=1).mean()
    edge = np.stack([np.repeat(np.arange(len(first))[None] * 9.7, len(p), 0), Z], -1)
    sway, deep = noise(edge / [1, 26], 1, 2), np.clip(.72 + .55 * noise(edge / [1, 38], 1, 4), .12, 1.15)
    step = np.linalg.norm(np.roll(p[:, first], -1, 1) - p[:, first], axis=-1)
    along_row = unit(np.roll(p, -1, 1) - np.roll(p, 1, 1))
    shift = np.stack([mix(sway[:, k[c]], sway[:, (k[c] + 1) % len(first)], s[c]) for c in range(len(k))], 1) * step[:, k] * .2
    groove = np.stack([np.where(s[c] < .5, deep[:, k[c]], deep[:, (k[c] + 1) % len(first)]) for c in range(len(k))], 1)
    up = (high[None] - 1) * groove * .42 + .55 * noise(np.stack([np.repeat((k + s)[None] * 1.2, len(p), 0), Z[:, k] / 9], -1), 4, 9)
    # the edges of the face on which the heads touch are rounded off: the furrow between the heads
    round_off = np.zeros(len(k))
    for c in np.where(touch & ~np.roll(touch, 1) | ~touch & np.roll(touch, 1))[0]:
        d = np.abs((np.arange(len(k)) - c + len(k) // 2) % len(k) - len(k) // 2)
        round_off += np.exp(-(d / 7.) ** 2)
    up = up * np.where(touch, .35, 1)[None] - 2.3 * np.minimum(round_off, 1)[None] * ease(z, 1062, 1100)[:, None] * (1 - ease(z, 1235, 1256))[:, None]
    p = p + along_row * (shift * fleshy[:, None])[..., None] + n * (up * fleshy[:, None])[..., None]
    n = normals(p.reshape(-1, 3), rings(p)).reshape(p.shape)
    return p, n, unit(np.gradient(p, axis=0)), z, round_


HEAD = {k: dress(k) for k in ('short', 'long')}


def frayed(kind, amount, seed):
    """A number per column that jumps from bundle to bundle: where each of them ends."""
    r = np.random.default_rng(seed).uniform(-1, 1, 400)
    return r[WHO[kind]] * amount


def away(kind, edge='front'):
    """How far each column lies from the front edge of the touching face, in columns."""
    c = np.where(TOUCHING[kind] & ~np.roll(TOUCHING[kind], 1) if (edge == 'front') == (kind == 'long') else ~TOUCHING[kind] & np.roll(TOUCHING[kind], 1))[0][0]
    n = len(TOUCHING[kind])
    return np.abs((np.arange(n) - c + n // 2) % n - n // 2)


# how far each point has turned from muscle into tendon: below a sheet that reaches up the front of both heads beside the furrow, above a point that runs down the front of the long head
SINEW = {}
for kind, (p, n, along_, z, _) in HEAD.items():
    d = away(kind)
    low = 1064 + 27 * np.exp(-(d / 26.) ** 2) + frayed(kind, 5, 21)
    t = 1 - ease(p[..., 2], low - 4, low + 13)
    if kind == 'long':
        high = 1257 - 20 * np.exp(-((d - 30) / 24.) ** 2) + frayed(kind, 4, 22)
        t = np.maximum(t, ease(np.where(np.arange(len(z))[:, None] > 60, p[..., 2] + (np.arange(len(z))[:, None] > 78) * 99, 0), high - 14, high + 3))
    SINEW[kind] = t


def piece(kind, faces, part, group, tissue='belly', thin=.06, second=None, bend=.2):
    p, n, a, *_ = HEAD[kind]
    v, m, w, s = p.reshape(-1, 3), n.reshape(-1, 3), a.reshape(-1, 3), SINEW[kind].reshape(-1)
    keep, back = np.unique(faces, return_inverse=True)
    store.add(part, group, tissue, v[keep], back.reshape(-1, 3), s[keep] if second is None else second, w[keep], normal=m[keep], thin=thin, bend=bend, tint=.3)


def part_faces(kind):
    p, *_, z, _ = HEAD[kind]
    f = rings(p)
    row, sinew = (f // p.shape[1]), SINEW[kind].reshape(-1)[f].min(1)
    return f, row.min(1), row.max(1), sinew


HEADS, AROUND = 'The two heads', 'Around it'
f, lo, hi, sinew = part_faces('long')
mid = np.argmin(abs(HEAD['long'][3] - 1165))
tendon_low, tendon_high = (sinew > .985) & (hi < mid), (sinew > .985) & (lo > mid)
piece('long', f[tendon_low], 'elbow-tendon', HEADS, thin=.05, bend=.12)
piece('long', f[tendon_high], 'long-head-tendon', HEADS, thin=.045, bend=.1)
piece('long', f[~tendon_low & ~tendon_high], 'long-head', HEADS)

f, lo, hi, sinew = part_faces('short')
P, N, A, zs, _ = HEAD['short']
iH, iC = int(np.argmin(abs(zs - HINGE))), int(np.argmin(abs(zs - CUT)))
tendon_low = (sinew > .985) & (hi < iH)
piece('short', f[tendon_low], 'elbow-tendon', HEADS, thin=.05, bend=.12)
piece('short', f[~tendon_low & (hi <= iH)], 'short-head-foot', HEADS)
piece('short', f[(lo >= iH) & (hi <= iC)], 'short-head', HEADS)
piece('short', f[lo >= iC], 'short-head-upper', 'One bundle')



# ------------------------------------------------------------------ the joint at z 1110: the short head swings on it, the part below stays
def unlooped(o):
    """An outline without the little loops that it makes inside the furrow between the heads: their columns all go to the point where it crosses itself."""
    o, n = o.copy(), len(o)
    for i in range(n):
        for j in range(i + 2, i + 30):
            a, b, c, d = (o[k % n] for k in (i, i + 1, j, j + 1))
            m = np.array([b - a, c - d])[:, :2].T
            if abs(np.linalg.det(m)) > 1e-9:
                t, u = np.linalg.solve(m, (c - a)[:2])
                if 0 <= t < 1 and 0 <= u < 1:
                    o[np.arange(i + 1, j + 1) % n] = a + t * (b - a)
    return o


RIM = unlooped(P[iH])
PIVOT = np.array([RIM[:, 0].max(), RIM[RIM[:, 0].argmax(), 1], HINGE - 2.5])              # below the rim, so that the outer edge moves along the head's own slant and the little fold comes on the inner side of the bend
swung = lambda v: turned(v, SWING[1], SWING[0], PIVOT)                      # where a point of the short head is when the heads have parted
turns = np.concatenate([[0, .5, 1.5, 3], np.linspace(5, SWING[0] + 2, 7)])

MID = np.array([-186., -91.])                                               # a point from which the whole rim is seen
_at = np.unwrap(np.arctan2(*(RIM[:, :2] - MID).T[::-1]))
_way = np.sign(_at[-1] - _at[0])
AT = np.maximum.accumulate(_at * _way) * _way                               # the direction of each of its columns
under = lambda f: ~np.isin(f, np.where(np.convolve(np.abs(AT - _at) > 1e-6, np.ones(7), 'same') > 0)[0]).any(1)       # leaves out the facets that would span a furrow with an overhang; the rim is the first row


def shrunk(outlines, by, soft):
    """What several outlines have in common, smaller by so much all round, its ridges and corners rounded: one point for each column of the rim, in the plane of the rim."""
    from PIL import Image, ImageDraw
    from scipy.ndimage import distance_transform_edt, map_coordinates
    px, size, free = .04, 1300, True
    for o in outlines:
        im = Image.new('1', (size, size))
        ImageDraw.Draw(im).polygon([tuple(x) for x in (o[:, :2] - MID) / px + size / 2], fill=1)
        free = free & np.array(im)
    core = distance_transform_edt(free) * px > by + soft
    g = soft - distance_transform_edt(~core) * px                           # above 0 inside
    r = np.arange(0, 26, .05)
    line = map_coordinates(g, [np.outer(np.sin(AT), r) / px + size / 2, np.outer(np.cos(AT), r) / px + size / 2], order=1, mode='nearest')
    k = np.argmax(line < 0, axis=1)
    c = np.arange(len(AT))
    far = r[k - 1] + .05 * line[c, k - 1] / (line[c, k - 1] - line[c, k])
    return np.c_[MID + np.stack([np.cos(AT), np.sin(AT)], 1) * far[:, None], np.full(len(RIM), HINGE)]


ABOVE = np.array([unlooped(o) for o in P[iH - 2:iH + 5]])


def beyond(q):
    """How far points lie outside the closed muscle, each measured in the plane at its own height; below 0 inside."""
    out = np.empty(len(q))
    for i, (x, y, h) in enumerate(q):
        k = np.clip((ABOVE[..., 2] <= h).sum(0) - 1, 0, len(ABOVE) - 2)
        c = np.arange(len(k))
        low, high = ABOVE[k, c], ABOVE[k + 1, c]
        o = mix(low, high, ((h - low[:, 2]) / (high[:, 2] - low[:, 2]))[:, None])[:, :2] - [x, y]
        e = np.roll(o, -1, 0) - o
        near = np.linalg.norm(o + e * np.clip(-(o * e).sum(1) / ((e * e).sum(1) + 1e-12), 0, 1)[:, None], axis=1).min()
        hit = (o[:, 1] > 0) != (np.roll(o[:, 1], -1) > 0)
        inside = (o[hit, 0] - o[hit, 1] * e[hit, 0] / e[hit, 1] > 0).sum() % 2
        out[i] = -near if inside else near
    return out


# What comes to light between the two parts when the head has swung: the rim of the still part, swept about the hinge. So it meets both rims at every angle. It is hidden in the closed head,
# and drawn in where the head gets narrower above the rim.
BACK = -.03 * N[iH]                                                         # it begins a hair inside the skin: where points coincide the kit gives them one shade, and that would draw a dark line round the closed muscle
swept = np.array([turned(RIM + BACK + [0, 0, .03], SWING[1], a, PIVOT) for a in turns])
inward = unit((unit((np.r_[MID, HINGE] - RIM) * [1, 1, 0]) - unit(N[iH] * [1, 1, 0])) * [1, 1, 0])
draw = np.zeros(swept.shape[:2])
for _ in range(20):
    draw += np.maximum(beyond((swept + draw[..., None] * inward).reshape(-1, 3)).reshape(draw.shape) + .06 * ease(turns, 0, 3)[:, None], 0)
draw = np.maximum(draw, smoothed(np.maximum.accumulate(maximum_filter1d(draw, 5, axis=1, mode='wrap'), axis=0), 1.5, 1, wrap=True))
draw[0] = 0
swept = swept + draw[..., None] * inward
across = np.array([turned(N[iH], SWING[1], a, np.zeros(3)) for a in turns])           # lit at both ends like the skin that it meets there
full = lambda v, f: f[np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1) > 1e-6]
store.add('short-head-foot', HEADS, 'belly', swept.reshape(-1, 3), full(swept.reshape(-1, 3), rings(swept)), np.tile(SINEW['short'][iH], len(turns)), unit(np.gradient(swept, axis=0) + 1e-9).reshape(-1, 3), normal=across.reshape(-1, 3), thin=.03, bend=.1)
lip = np.array([RIM + BACK + [0, 0, .03], shrunk([RIM], .5, .3) + [0, 0, .1], shrunk([RIM], 1.3, .8) + [0, 0, .9]])     # the edge of the swinging part is rounded inward, under a floor
store.add('short-head', HEADS, 'belly', lip.reshape(-1, 3), np.concatenate([(lambda f: f[under(f)])(rings(lip, flip=True)), ear(lip[2, ::3, :2])[:, ::-1] * 3 + 2 * len(RIM)]), 0., np.tile(A[iH], (3, 1)), thin=.02, bend=.05)
print('the strip at the hinge is drawn in by at most', draw.max(1).round(2), 'mm; out of the closed head', round(float(beyond(swept[1:].reshape(-1, 3)).max()), 3))


# ------------------------------------------------------------------ the cut at z 1165: bundles end on, in fields, pale seams between them, small vessels where seams meet
FACE = P[iC][:, :2]
CELLS, SPOTS = tiles(FACE - unit(N[iC][:, :2]) * .1, 290, 5)
axis_up = unit(np.array([.17, .02, 1.]))                                    # the way the bundles run at the cut
rng = np.random.default_rng(8)
# a sheaf of bundles stands up out of the lower face, hidden in the upper piece while the cut is closed
HUB = np.array([-181.0, -98.5])
SHEAF = list(np.argsort(np.linalg.norm((SPOTS - HUB) / [1.25, 1], axis=1))[:12])
TALL = np.array([25, 21, 23, 17, 19, 12, 15, 9, 13, 6.5, 10, 5.])
WIDTH = 2 * np.sqrt([abs(area(CELLS[i][0])) / np.pi for i in SHEAF])
LIGHT = int(np.argmin([(SPOTS[i] - HUB) @ [-.45, .9] + 9 * (w > 1.55) for i, w in zip(SHEAF, WIDTH)]))      # the bundle that is shown enlarged: near the front, and made 1.2 mm wide
TALL[LIGHT] = 23.


def heap(shapes):
    v, f = join(*[(a, b) for a, b, *_ in shapes])
    return v, f, np.concatenate([np.broadcast_to(s[2], len(s[0])) for s in shapes])


def face(side):
    """The cut face of one piece: side 1 for the lower one, which looks up, -1 for the upper one."""
    tops = []
    for i, (c, field, _) in enumerate(CELLS):
        o = rounded(c)
        m, n = o.mean(0), len(o)
        r = np.linalg.norm(o - m, axis=1).mean()
        lean = rng.normal(0, .07, 2)
        h = rng.uniform(-.05, .16)
        if i in SHEAF:
            if side > 0:
                continue
            h = -1.6
        ring = [np.c_[o, np.full(n, -.12)], np.c_[mix(o, m, .10 / max(r, .3)), .03 + h + (o - m) @ lean], np.c_[mix(o, m, .5), .10 + h + .5 * (o - m) @ lean]] if side > 0 or h < -1 else [np.c_[o, np.full(n, -.12)], np.c_[mix(o, m, .2), .05 + h + (o - m) @ lean]]
        v = np.concatenate(ring + [[[*m, ring[-1][:, 2].mean() + .03]]])
        f = [rings(np.array(ring))] + [np.stack([np.arange(n) + (len(ring) - 1) * n, (np.arange(n) + 1) % n + (len(ring) - 1) * n, np.full(n, len(v) - 1)], 1)]
        v[:, 2] = CUT + side * v[:, 2]
        tops.append((v, np.concatenate(f)[:, ::side], np.interp(np.arange(len(v)), [0, n - 1, n, len(v)], [.62, .62, .0, .0]) + rng.uniform(-.06, .2)))
    v, f, s = heap(tops)
    name, group = ('short-head', HEADS) if side > 0 else ('short-head-upper', 'One bundle')
    store.add(name, group, 'cut', v, f, s, axis_up, thin=.012 if side > 0 else .12, bend=.2 if side > 0 else .08)
    floor = np.vstack([np.c_[FACE, np.full(len(FACE), CUT - side * .02)], np.c_[FACE - N[iC][:, :2] * .25, np.full(len(FACE), CUT - side * .14)]])
    n = len(FACE)
    inner = ear(floor[n::2, :2]) * 2 + n
    f = np.concatenate([rings(floor.reshape(2, n, 3)), np.stack([np.arange(n, 2 * n, 2), np.arange(n + 1, 2 * n, 2), np.append(np.arange(n + 2, 2 * n, 2), n)], 1), inner])
    store.add(name, group, 'seam', floor, f[:, ::side], 0., axis_up, normal=np.array([0, 0, side * 1.]))


face(1)
face(-1)


def stalk(cell, tall, seed, at=CUT, lean=axis_up, bend=(0, 0), tip=.75):
    """One bundle pulled out of the cut: many-sided, a little uneven, its end not quite square."""
    r = np.random.default_rng(seed)
    o = rounded(cell)
    m, n = o.mean(0), len(o)
    rows = np.linspace(0, 1, max(4, int(tall / 3.2)))
    out = []
    for t in rows:
        q = (o - m) * (1 - .10 * t + .06 * np.sin(5 * t + seed)) * (1 + .03 * np.sin(np.arange(n) * 2.4 + 9 * t)[:, None])
        out.append(np.c_[q, np.zeros(n)] + [*m, at - .3] + lean / lean[2] * t * tall + np.array([*bend, 0]) * t * t * tall)
    slope = np.r_[r.normal(0, .35, 2), 0]
    out[-1] = out[-1] + np.c_[np.zeros((n, 2)), (o - m) @ slope[:2]]
    for a, b in ((tip, .16), (.35, .30)):
        c = out[len(rows) - 1].mean(0)
        out.append(c + (out[len(rows) - 1] - c) * a + [0, 0, b])
    out = np.array(out)
    v = np.vstack([out.reshape(-1, 3), out[-1].mean(0) + [0, 0, .04]])
    k = len(out) * n
    f = np.concatenate([rings(out), np.stack([np.arange(n) + k - n, (np.arange(n) + 1) % n + k - n, np.full(n, k)], 1)])
    s = np.concatenate([np.full(len(rows) * n, .42) + .12 * noise(out[:len(rows)].reshape(-1, 3), 3, seed), np.full(2 * n + 1, .15)])
    return v, f, s, len(rows) * n


for j, (i, tall) in enumerate(zip(SHEAF, TALL)):
    c = CELLS[i][0]
    c = mix(c.mean(0), c, 1.2 / WIDTH[j]) if j == LIGHT else c
    v, f, s, side = stalk(c, tall, j, bend=(c.mean(0) - HUB) * .06 + rng.normal(0, .03, 2))
    store.add('short-head', HEADS, 'spot' if j == LIGHT else 'cut', v, f, s, axis_up, thin=.01)
    if j == LIGHT:
        TIP = v[-1]
# small arteries and veins where thick seams meet
corners = [(c[k], len({CELLS[i][1], *(CELLS[b][1] for b in (by[k], by[k - 1]) if 0 <= b < len(CELLS))})) for i, (c, _, by) in enumerate(CELLS) for k in range(len(c))]
spots = np.array([p for p, n in corners if n == 3])
done = []
for p in spots[rng.permutation(len(spots))]:
    if len(done) < 26 and all(np.linalg.norm(p - q) > 2.2 for q in done) and all(np.linalg.norm(p - SPOTS[i]) > 1.6 for i in SHEAF):
        done.append(p)
for j, p in enumerate(done):
    for tissue, r, off in (('artery', .13, (.1, .06)), ('vein', .19, (-.16, -.05))):
        a = np.linspace(0, 2 * np.pi, 7)[:-1]
        q = np.stack([np.cos(a), np.sin(a), 0 * a], 1)
        ring = np.array([q * r + [0, 0, -.1], q * r + [0, 0, .10], q * r * .62 + [0, 0, .12], q * r * .5 + [0, 0, -.02]]) + [*(p + off), CUT]
        v = np.vstack([ring.reshape(-1, 3), ring[-1].mean(0)])
        store.add('short-head', HEADS, tissue, v, np.concatenate([rings(ring), np.stack([np.arange(6) + 18, (np.arange(6) + 1) % 6 + 18, np.full(6, 24)], 1)]))



# ------------------------------------------------------------------ sheets of tendon: strips side by side, one to a bundle, each running out in a thread of its own
def strips(kind, chosen, start, ends, thick, part, group, tissue, proud=.1, thread=36, rise=0):
    """chosen: bundles (numbers in WHO); start: row where they all begin; ends: {bundle: row where it ends}; thick(row) in mm."""
    p, n, a, z, _ = HEAD[kind]
    total = p.shape[1]
    for b in chosen:
        c = np.where(WHO[kind] == b)[0]
        c = np.append(c, (c[-1] + 1) % total)
        step = 1 if ends[b] > start else -1
        rows = np.arange(start, ends[b] + step, step)
        t = np.linspace(0, 1, len(rows))
        slim = np.maximum(1 - ease(t, 1 - thread / 4.4 / len(rows), 1.0) ** .8, .10)[:, None, None]
        lift = proud * (1 - .85 * ease(t, .7, 1)) if not rise else mix(-.35, proud * (1 - .85 * ease(t, .7, 1)), ease(np.arange(len(rows)), 0, rise))      # rise: over how many rows it comes up out of what it lies on; at its end it sinks in again
        top = p[np.ix_(rows, c)] + n[np.ix_(rows, c)] * lift[:, None, None]
        top = top[:, [2]] + (top - top[:, [2]]) * slim
        deep = np.array([thick(r) for r in rows])[:, None, None] * np.maximum(slim, .3)
        low = top - n[np.ix_(rows, c)] * deep
        ring = np.concatenate([top, low[:, ::-1]], 1)
        f = rings(ring, flip=step < 0)
        k = ring.shape[1]
        cap = lambda r: np.array([[r * k + i, r * k + i + 1, r * k + k - 2 - i] for i in range(4)] + [[r * k + i, r * k + k - 1 - i + 0, r * k + k - 2 - i + 0] for i in range(0, 4)])
        mid = np.vstack([ring.reshape(-1, 3), ring[0].mean(0), ring[-1].mean(0)])
        i, j = np.arange(k), (np.arange(k) + 1) % k
        ends_ = np.concatenate([np.stack([j, i, np.full(k, len(mid) - 2)], 1), np.stack([i + (len(rows) - 1) * k, j + (len(rows) - 1) * k, np.full(k, len(mid) - 1)], 1)])
        f = np.concatenate([f, ends_ if step > 0 else ends_[:, ::-1]])
        w = np.concatenate([np.repeat(a[np.ix_(rows, c)][:, [2]], k, 1).reshape(-1, 3), a[start, c[2]][None], a[ends[b], c[2]][None]])
        # its last third turns from pearl to the red it lies on, streak by streak
        k_ = int(np.searchsorted(t, .76))
        end = f.max(1) >= k * (k_ + 1)
        end[len(f) - len(ends_):] = ends_.max(1) == len(mid) - 1
        red = np.concatenate([np.repeat(1 - ease(t, .76, .98), k), [1, 0]])
        store.add(part, group, tissue, mid, f[~end], 0., w, thin=.05, bend=.2)
        store.add(part, group, 'belly', mid, f[end], red, w, thin=.05, bend=.2)


# the front sheet of the short head: one skin over its front, from the bone down. It lies free of the flesh by a third of a millimeter and dips into it at its end,
# in the furrows between two bundles sooner than on their backs: so its last centimeters are single threads
p, n, a, z, _ = HEAD['short']
down = np.append(0, np.cumsum(np.linalg.norm(np.diff(p[::-1].mean(1), axis=0), axis=1)))[::-1]      # mm from the bone, row by row
_r = int(np.argmin(abs(down - 24)))
_w = unit((lambda q: np.linalg.svd(q, full_matrices=False)[2][0])(p[_r] - p[_r].mean(0))); _w = _w * np.sign(_w[0])
beside_ = (p[_r] - p[_r].mean(0)) @ _w                                      # where each column lies across the strap: -12 at its outer edge, +12 at its inner one
free_ = int((~TOUCHING['short']).sum())
cols = np.concatenate([np.arange(len(beside_) - 14, len(beside_)), np.arange(free_)])
cols = cols[(np.arange(len(cols)) >= int(np.argmin(beside_[cols[:14]]))) & (np.arange(len(cols)) <= 14 + int(np.argmax(beside_[:free_])))]
who, x_ = WHO['short'][cols], beside_[cols]
r = np.random.default_rng(3)
reach_ = {}
for b in np.unique(who):
    m = x_[who == b].mean()
    long_ = 117 - 50 * np.clip(abs(m + 2.5) / 9.5, 0, 1) ** 2.2 - r.uniform(0, 22)
    reach_[b] = long_
reach_[min(np.unique(who), key=lambda b: abs(x_[who == b].mean() + 2.5))] = 117.
crest = np.array([HIGH['short'][c] / HIGH['short'][WHO['short'] == WHO['short'][c]].max() for c in cols])                          # 0 in a furrow, 1 on the back of a bundle
ends_ = np.array([reach_[b] for b in who])
ends_ = np.minimum(ends_, np.where(crest < .05, np.roll(ends_, 1), 999))    # a furrow belongs to both its neighbors
ends_ = np.where(x_ > 6, np.minimum(ends_, np.interp(x_, [6, 7.2, 9, 10.5], [80, 32, 15, 0])), ends_)      # 5 mm along its inner edge stay bare, from just below the bone on
ends_ = ends_ - (1 - crest) * np.clip((ends_ - 20) * .35, 0, 24)
rows = np.arange(len(z) - 1, int(np.argmin(abs(down - 121))) - 1, -1)
q, m = p[np.ix_(rows, cols)], n[np.ix_(rows, cols)]
even_ = smoothed(q, 3, 1)
up_ = np.maximum(.62 * np.einsum('ijk,ijk->ij', even_ - q, m) + .30, .16)    # most of the relief of the bundles is bridged over
left = ends_[None] - down[rows][:, None]                                    # mm to go to the end of its own thread
up_ = mix(-.40, up_, ease(left, -5, 9))
up_[0] = .02                                                                # at the bone it meets the rim of the flesh
top = q + m * up_[..., None]
k_ = np.repeat(np.arange(len(cols))[None], len(rows), 0)
streak = np.clip(.38 + .62 * noise(np.stack([k_ * 1.3, np.repeat(down[rows][:, None], len(cols), 1) / 16], -1), 2.4, 17), 0, 1)
thin_ = 1 - (1 - ease(left, -2, 30)) * mix(.55, 1, streak) - .5 * ease(np.repeat(down[rows][:, None], len(cols), 1), 28, 80) * ease(streak, .35, .8)      # further down flesh shows through its thin places
seam_ = int(np.argmin(abs(down[rows] - 34)))
way_, out_ = a[np.ix_(rows, cols)].reshape(-1, 3), normals(top.reshape(-1, 3), rings(top, wrap=False)).reshape(top.shape)
out_ = out_ if (out_ * m).sum() > 0 else -out_
f = rings(top, wrap=False)
f = f if np.einsum('ij,ij->', np.cross(top.reshape(-1, 3)[f[:, 1]] - top.reshape(-1, 3)[f[:, 0]], top.reshape(-1, 3)[f[:, 2]] - top.reshape(-1, 3)[f[:, 0]]), out_.reshape(-1, 3)[f[:, 0]]) > 0 else f[:, ::-1]
shown_ = (left > -6).reshape(-1)[f].any(1)
high_ = (f.max(1) < len(cols) * (seam_ + 1)) & (left.reshape(-1)[f].min(1) > 28)
for keep, tissue, second in ((high_, 'sheet', (streak * .75 * (1 - ease(down[rows], 20, 34))[:, None] * ease(left, 28, 50)).reshape(-1)), (~high_, 'belly', np.clip(thin_, 0, 1).reshape(-1))):
    g = f[keep & shown_]
    use, back = np.unique(g, return_inverse=True)
    store.add('short-head-sheet', 'One bundle', tissue, top.reshape(-1, 3)[use], back.reshape(-1, 3), second[use], way_[use], normal=out_.reshape(-1, 3)[use], thin=.04, bend=.2, tint=.3)
print('front sheet: bare on the inner side', [round(float(beside_.max() - x_[(ends_ > d)].max()), 1) for d in (10, 20, 40, 60)], 'mm at 10, 20, 40, 60 mm from the bone; longest', ends_.max())
# the sheet inside the lower belly: on the face of the long head that the short head lies against, from the strands of the tendon up
z = HEAD['long'][3]
r = np.random.default_rng(6)
on = sorted(set(WHO['long'][TOUCHING['long']])) + [0, 1]
strips('long', on, int(np.argmin(abs(z - 1068))), {b: int(np.argmin(abs(z - (1158 - r.uniform(0, 34) - (12 if b < 100 else 0))))) for b in on}, lambda i: mix(.75, .4, ease(z[i], 1120, 1160)), 'elbow-tendon', HEADS, 'sheet', .14, thread=24, rise=7)



# ------------------------------------------------------------------ ends that lie on bone
def cap(kind, row, part, group, tissue, second, up):
    p, n, a, *_ = HEAD[kind]
    r, m = p[row], p[row].mean(0)
    way = unit(a[row].mean(0)) * up
    ring = np.array([r, m + (r - m) * .88 + way * .5, m + (r - m) * .55 + way * 1.1]) if kind == 'short' and up > 0 else np.array([r, m + (r - m) * .86 + way * .35])
    n_ = len(ring) - 1
    v = np.vstack([ring.reshape(-1, 3), m + way * (.5 if n_ == 1 else 1.3)])
    k = len(r)
    f = np.concatenate([rings(ring), np.stack([np.arange(k) + n_ * k, (np.arange(k) + 1) % k + n_ * k, np.full(k, (n_ + 1) * k)], 1)])
    store.add(part, group, tissue, v, f[:, ::int(up)], second, a[row].mean(0), thin=.05, bend=.2)


_n = HEAD['short'][1][-1][int(free_ * .25)]
_d = np.append(np.tile((HEAD['short'][0][-1] - HEAD['short'][0][-1].mean(0)) @ _n, 3) * np.repeat([1, .88, .55], len(HEAD['short'][0][-1])), 0.)
cap('short', -1, 'short-head-upper', 'One bundle', 'belly', ease(_d, .9, 2.2), 1)          # flesh, with the sheet along its front
cap('long', -1, 'long-head-tendon', HEADS, 'belly', 1., 1)
cap('long', 0, 'elbow-tendon', HEADS, 'belly', 1., -1)
cap('short', 0, 'elbow-tendon', HEADS, 'belly', 1., -1)

# ------------------------------------------------------------------ height maps: how far shapes reach forward or back, to lay things on them
import bp3d
import look


def reach(shapes, x, z, back=False):
    """A map [z, x] in steps of 0.5 mm of how far shapes (points, triangles) reach to the front (or the back): their y, or nan."""
    w, h = int((x[1] - x[0]) * 2), int((z[1] - z[0]) * 2)
    depth, out = np.full((h, w), -1e9), np.zeros((h, w, 6))
    for v, f in shapes:
        s = 1 if back else -1
        look.draw(np.stack([(v[:, 0] - x[0]) * 2, (v[:, 2] - z[0]) * 2, v[:, 1] * s], 1), np.zeros_like(v), np.zeros_like(v), np.asarray(f, np.int64), w, h, depth, out)
    return np.where(depth < -1e8, np.nan, depth * (1 if back else -1))


at_map = lambda m, x, z, X, Z: (lambda a, b: m[np.clip(b, 0, m.shape[0] - 1).astype(int), np.clip(a, 0, m.shape[1] - 1).astype(int)])(np.round((np.asarray(X) - x[0]) * 2), np.round((np.asarray(Z) - z[0]) * 2))
own = [(HEAD[k][0].reshape(-1, 3), rings(HEAD[k][0])) for k in HEAD]
near_by = lambda sid: (lambda a: (a[0] * 1000, a[1]))(bp3d.arrays(sid))

# ------------------------------------------------------------------ the side sheet: from the inner edge of the tendon down and inward over the muscles of the forearm, which it lies on
X, Zs = (-235., -140.), (985., 1080.)
under = [near_by(s) for s in ('FJ1474', 'FJ1516', 'FJ1496', 'FJ1502', 'FJ2271', 'FJ2341')] + own
m = reach(under, X, Zs)
rest = np.where(np.isnan(m), 0, m)
film = np.where(np.isnan(m), -84., m)
for _ in range(900):                                                        # drawn taut over them
    e = np.pad(film, 1, mode='edge')
    film = np.minimum(np.where(np.isnan(m), 99, m), (e[:-2, 1:-1] + e[2:, 1:-1] + e[1:-1, :-2] + e[1:-1, 2:]) / 4)
film = smoothed(smoothed(film, 2, 0), 2, 1)
p, n, a, z, _ = HEAD['short']
col = int(.30 * (~TOUCHING['short']).sum())
u, w = np.linspace(0, 1, 34), np.linspace(0, 1, 61)
top = np.array([np.interp(h, z, p[:, col, k]) for h in mix(1064.5, 1053.5, w) for k in range(3)]).reshape(-1, 3)
turn = np.radians(mix(-41, -58, w))                                         # its upper threads run inward, its lower ones nearly down
long_ = 55 + 5 * noise(w[:, None] * 9, 1, 3) - 6 * np.abs(w - .45)
sheet = np.zeros((len(u), len(w), 3))
for j in range(len(w)):
    d0 = np.array([np.cos(np.radians(-62)), np.sin(np.radians(-62))])        # leaves aslant to the tendon, then bends inward
    d1 = np.array([np.cos(turn[j]), np.sin(turn[j])])
    q = np.array([unit(mix(d0, d1, ease(t, 0, .28))) for t in np.linspace(0, 1, 100)])
    xz = np.vstack([[0, 0], np.cumsum(q, 0) * long_[j] / 100])[:100] + top[j, [0, 2]]
    y = at_map(film, X, Zs, xz[:, 0], xz[:, 1]) - .75
    path = np.stack([xz[:, 0], mix(top[j, 1] - .35, y, ease(np.linspace(0, 1, 100), 0, .2)), xz[:, 1]], 1)
    path[:, 1] = smoothed(path[:, 1], 4)
    root_ = top[j] + np.array([[-1.6, 1.3, 1.2]]) * np.array([[1], [.6], [.25]])     # it comes out of the tendon along its inner edge
    path = np.vstack([root_, path[2:]])
    path = np.stack([smoothed(path[:, k], 1.5) for k in range(3)], 1)
    s = run(path)
    k = u * min(long_[j] + 2.4, s[-1])
    sheet[:, j] = np.stack([np.interp(k, s, path[:, c]) for c in range(3)], 1)
calm = smoothed(smoothed(sheet, 5, 1), 1.5, 0)                              # no creases across the threads
sheet[..., 1] = mix(sheet[..., 1], calm[..., 1], ease(np.arange(34), 3, 9)[:, None])
_across = lambda i: (lambda t, d: np.linalg.norm(d - t * (d @ t)))(unit(sheet[min(i + 1, 33), 30] - sheet[min(i, 32), 30]), sheet[i, -1] - sheet[i, 0])
SIDE_SIZE = [run(sheet[:, len(w) // 2])[-1], *(_across(i) for i in (0, 12, 22, 33))]   # its length, and its width square to the threads
nn = normals(sheet.reshape(-1, 3), rings(sheet, wrap=False)).reshape(sheet.shape)
nn = nn if nn[..., 1].mean() < 0 else -nn
THREADS = 20                                                                # it is one sheet for nine tenths of its length, then a short fringe
_e = np.random.default_rng(12)
threads = np.clip(.55 + .3 * noise(np.arange(THREADS)[:, None] / 3.1, 1, 8) + _e.uniform(-.28, .28, THREADS), 0, 1)
vs, fs, ws, ss = [], [], [], []
for t in range(THREADS):
    c = np.arange(t * 3, t * 3 + 4)
    last = int(30 + 3.99 * threads[t]) + 1
    r, n = np.arange(last), len(c)
    slim = np.maximum(1 - ease(r / (last - 1), .89, 1.02) ** .9, .16)[:, None, None]
    g = sheet[np.ix_(r, c)]
    mid_ = g.mean(1, keepdims=True)
    g = mid_ + (g - mid_) * slim
    thick = (mix(.85, .4, ease(r, 6, 30)) * ease(r, -2, 4))[:, None, None] * np.maximum(slim, .35)
    crown = np.interp(np.linspace(0, 1, n), [0, .5, 1], [0, .10, 0])[None, :, None] * slim
    ring = np.concatenate([g + nn[np.ix_(r, c)] * crown, (g - nn[np.ix_(r, c)] * thick)[:, ::-1]], 1)
    k = 2 * n
    q = rings(ring)
    join_ = int(np.sum(slim[:, 0, 0] >= 1)) - 1
    open_ = np.ones(len(q), bool)                                           # no wall between neighbors as long as they are one
    for side, other in ((n - 1, t + 1), (k - 1, t - 1)):
        if 0 <= other < THREADS:
            both = min(join_, int(np.sum(np.arange(int(30 + 3.99 * threads[other]) + 1) / int(30 + 3.99 * threads[other]) <= .89)) - 1)
            open_ &= ~(np.isin(q % k, (side, (side + 1) % k)).all(1) & (q.min(1) // k < both))
    f = np.concatenate([q[open_], [[i_ + (last - 1) * k, (i_ + 1) % k + (last - 1) * k, last * k] for i_ in range(k)], [[i_ + 1, i_, k - 1 - i_] for i_ in range(n - 1)], [[i_ + 1, k - 1 - i_, k - 2 - i_] for i_ in range(n - 1)]])
    vs.append(np.vstack([ring.reshape(-1, 3), ring[-1].mean(0)])); fs.append(f + sum(len(x) for x in vs[:-1]))
    ws.append(np.concatenate([np.repeat(unit(np.gradient(g.mean(1), axis=0)), k, 0), [[0, 0, -1.]]]))
    ss.append(np.append(np.repeat(ease(r / (last - 1), .35, 1) * (.45 + .3 * threads[t]), k), .7))          # thinner and grayer toward its end
v, f, wv, sv = np.concatenate(vs), np.concatenate(fs), np.concatenate(ws), np.concatenate(ss)
_, first, back_ = np.unique(np.round(v / .004).astype(np.int64), axis=0, return_index=True, return_inverse=True)
v, wv, sv, f = v[first], wv[first], sv[first], back_.reshape(-1)[f]
f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
vol = np.einsum('ij,ij->', v[f[:, 0]] - v.mean(0), np.cross(v[f[:, 1]] - v.mean(0), v[f[:, 2]] - v.mean(0)))
store.add('side-sheet', HEADS, 'sheet', v, f if vol > 0 else f[:, ::-1], sv, wv, thin=.05, bend=.2)


# ------------------------------------------------------------------ nerve and vessels, behind the two heads, in front of brachialis
Xb, Zb = (-240., -140.), (1030., 1270.)
hind = reach(own, Xb, Zb, back=True)


def behind(x, z, r, gap=.35):
    """How far back the middle of a cord of this radius has to lie at (x, z) to just clear both heads."""
    x, z = np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(z, float))
    out = np.full(len(x), -200.)
    for a in np.linspace(-1, 1, 9):
        for b in np.linspace(-1, 1, 5):
            if a * a + b * b <= 1:
                y = at_map(hind, Xb, Zb, x + a * (r + gap), z + b * (r + gap))
                out = np.fmax(out, np.where(np.isnan(y), -200., y) + (r + gap) * np.sqrt(1 - a * a - b * b))
    return out


SKINS = [(cKDTree(a), a, b) for k in HEAD for a, b in [[HEAD[k][m][:, ~TOUCHING[k]].reshape(-1, 3) for m in (0, 1)]]]       # the skin that lies free, not that in the cleft


def free(line, r, enters=True, gap=.15):
    """The same cord with its outer stretch pushed back until it clears the skin of both heads as built; from where it goes in for good it stays as it is."""
    line, r = line.copy(), np.broadcast_to(r, len(line))

    def out():                                                              # mm in front of the nearest skin
        d = []
        for tree, p, n in SKINS:
            far, i = tree.query(line)
            d.append(np.where(np.einsum('ij,ij->i', line - p[i], n[i]) > 0, far, -far))
        return np.min(d, 0)
    last = np.where(out() > 0)[0][-1]
    k = np.arange(len(line))
    hold = ease(k, 0, 4) * (1 - ease(k, last - 3, last) if enters else 1)              # it keeps its root, and does not kink where it enters
    for _ in range(8):
        line[:, 1] += .6 * smoothed(maximum_filter1d(np.clip(r + gap - out(), 0, 1), 7), 3) * hold       # spread, or it would follow every furrow
    return line


CORDS = []                                                                  # every cord as (name, line, radius) for the check of what runs through what


def cable(part, tissue, line, radius, sides=10, ends=(True, True), name='', second=None):
    """A round cord along a line, its ends closed (rounded) or open."""
    line = np.asarray(line, float)
    r = np.broadcast_to(np.asarray(radius, float), (len(line),)).copy()
    CORDS.append((name or part, line, r))
    t = unit(np.gradient(line, axis=0))
    n = np.zeros_like(line)
    a = np.array([0, 1., 0]) if abs(t[0, 1]) < .9 else np.array([1., 0, 0])
    for i in range(len(line)):
        a = unit(a - t[i] * (a @ t[i]))
        n[i] = a
    b = np.cross(t, n)
    ang = np.arange(sides) / sides * 2 * np.pi
    circle = np.cos(ang)[None, :, None] * n[:, None] + np.sin(ang)[None, :, None] * b[:, None]
    p = [line[:, None] + circle * r[:, None, None]]
    if ends[0]:
        p.insert(0, line[0] - t[0] * r[0] * .35 + circle[:1] * r[0] * .7)
    if ends[1]:
        p.append(line[-1] + t[-1] * r[-1] * .35 + circle[-1:] * r[-1] * .7)
    p = np.concatenate(p)
    v, f = p.reshape(-1, 3), rings(p)
    k, m = len(p) * sides, []
    i, j = np.arange(sides), (np.arange(sides) + 1) % sides
    if ends[0]:
        v = np.vstack([v, line[0] - t[0] * r[0] * .5]); m.append(np.stack([j, i, np.full(sides, len(v) - 1)], 1))
    if ends[1]:
        v = np.vstack([v, line[-1] + t[-1] * r[-1] * .5]); m.append(np.stack([i + k - sides, j + k - sides, np.full(sides, len(v) - 1)], 1))
    f = np.concatenate([f, *m])
    w = np.concatenate([np.repeat(t, sides, 0) if len(p) == len(line) else np.repeat(np.concatenate([t[:1]] * ends[0] + [t] + [t[-1:]] * ends[1]), sides, 0), np.zeros((len(v) - k, 3)) + t[0]])
    if np.einsum('ij,ij->', v[f[:, 0]] - line[0], np.cross(v[f[:, 1]] - line[0], v[f[:, 2]] - line[0])) < 0:
        f = f[:, ::-1]
    store.add(part, HEADS, tissue, v, f, 0. if second is None else second, w, thin=.06, bend=.2)


def hollow(part, tissue, line, radius, wall, sides=16):
    """A vessel cut at both ends, so that one looks into it."""
    line, r = np.asarray(line, float), radius
    girth = np.ones(len(line)) if tissue == 'artery' else 1 - .10 * np.clip(.5 + .9 * noise(run(line)[:, None] / 7.5, 1, int(r * 10)), 0, 1) * ease(np.minimum(run(line), run(line)[-1] - run(line)), 0, 5)
    CORDS.append((part, line, np.full(len(line), r)))
    t = unit(np.gradient(line, axis=0))
    a, n = np.array([0, 1., 0]), []
    for i in range(len(line)):
        a = unit(a - t[i] * (a @ t[i])); n.append(a)
    n = np.array(n); b = np.cross(t, n)
    ang = np.arange(sides) / sides * 2 * np.pi
    c = np.cos(ang)[None, :, None] * n[:, None] + np.sin(ang)[None, :, None] * b[:, None]
    q = r - wall
    order = [(0, q, 5), (0, q, 0), (0, r - wall * .35, -.12), (0, r, .12)]
    p = [line[4] + c[4] * q * .9, line[0] + c[0] * q, line[0] - t[0] * .12 + c[0] * (r - wall * .4)] + [line[i] + c[i] * r * girth[i] for i in range(len(line))] + [line[-1] + t[-1] * .12 + c[-1] * (r - wall * .4), line[-1] + c[-1] * q, line[-5] + c[-5] * q * .9]
    p = np.array(p)
    v, f = np.vstack([p.reshape(-1, 3), line[4], line[-5]]), rings(p)
    k = len(p) * sides
    i, j = np.arange(sides), (np.arange(sides) + 1) % sides
    f = np.concatenate([f, np.stack([j, i, np.full(sides, k)], 1), np.stack([i + k - sides, j + k - sides, np.full(sides, k + 1)], 1)])
    if np.einsum('ij,ij->', v[f[:, 0]] - line[0], np.cross(v[f[:, 1]] - line[0], v[f[:, 2]] - line[0])) < 0:
        f = f[:, ::-1]
    store.add(part, HEADS, tissue, v, f, 0., np.array([0, 0, 1.]), thin=.05, bend=.2)


def course(points, n=60, soft=3):
    """A calm line through points; where y is nan it lies on the back of the two heads (r given as the fourth number)."""
    points = np.array(points, float)
    xz = smooth_path(np.c_[points[:, 0], points[:, 1], points[:, 1] * 0], n)[:, :2]
    s = run(xz)
    xz = np.stack([np.interp(np.linspace(0, s[-1], n), s, xz[:, k]) for k in (0, 1)], 1)
    return xz


# the nerve: out of coracobrachialis, down and outward, to the outer edge of the tendon
NR = 1.7
xz = course([(-171.5, 1240), (-175.5, 1223), (-182, 1200), (-191, 1173), (-199, 1150), (-207.5, 1125), (-214.5, 1100), (-219.8, 1080), (-222.8, 1065), (-224.2, 1050), (-225, 1040)], 90)
y = smoothed(np.maximum(behind(xz[:, 0], xz[:, 1], NR, .5), np.interp(xz[:, 1], [1040, 1075, 1100], [-85.5, -84.5, -200])), 5) + .3
y = np.maximum(y, behind(xz[:, 0], xz[:, 1], NR, .25))
NERVE = free(np.stack([xz[:, 0], smoothed(y, 2), xz[:, 1]], 1), NR, False)
cable('muscle-nerve', 'nerve', NERVE, NR, 14, name='nerve')
on_nerve = lambda z: np.array([np.interp(z, NERVE[::-1, 2], NERVE[::-1, k]) for k in range(3)])


def into(points, r, inner, n=26):
    """A line along the back of the heads through (x, z), then on into the muscle through the inner points."""
    xz = course(points, n)
    y = smoothed(behind(xz[:, 0], xz[:, 1], r, .3), 1.5) + .1
    a = np.stack([xz[:, 0], np.maximum(y, behind(xz[:, 0], xz[:, 1], r, .12)), xz[:, 1]], 1)
    return free(smooth_path(np.vstack([a[::3], inner]), 48), r)


SHORT_END = np.array([[-184.5, -80.5, 1157], [-178, -87, 1153], [-172, -92, 1149]])
# its branch to the short head leaves at z 1223, the one to the long head at 1173; each ends in four twigs
root = on_nerve(1223)
line = into([(root[0] + .2, 1222), (-176.0, 1212), (-181.3, 1190), (-186.0, 1172), (-187.4, 1163)], .75, SHORT_END[:1] + [[-.4, -.6, 1.2]])
line[:4] = mix(root, line[4], np.linspace(0, .9, 4)[:, None])
line = line[:int(np.argmin(abs(line[:, 2] - 1166))) + 1]                     # it goes on as the last of its twigs, all of which reach the short head at rest and once it has swung


def short_twig(h, m, e):
    """From the branch at height h along the back of the head through (x, z) m into it, to e."""
    a, b = line[int(np.argmin(abs(line[:, 2] - h)))], behind(m[0], m[1], .4, .1)[0]
    return smooth_path(np.array([a, [mix(a[0], m[0], .55), mix(a[1], b, .5), mix(a[2], m[1], .45)], [m[0], b, m[1]], [m[0] + 1.6, b - .9, m[1] - 4.0], [m[0] + 3.4, b - 3.0, m[1] - 7.5]]), 28)


k = len(line) - 1
line = np.vstack([line, short_twig(1166, (-186.4, 1149.5), (-174, -89, 1139))[1:]])
line = mix(line, smoothed(line, 3), np.exp(-((np.arange(len(line)) - k) / 5) ** 2)[:, None])
cable('muscle-nerve', 'nerve', line, np.interp(np.arange(len(line)), [0, 5, k, len(line) - 12, len(line) - 1], [1.0, .75, .60, .42, .10]), 9, (False, True), 'nerve, short')
for way in ((1176, (-183.6, 1167), (-171, -88, 1158)), (1170, (-188.4, 1154), (-173, -95, 1146))):
    cable('muscle-nerve', 'nerve', short_twig(*way), np.interp(np.arange(28), [0, 14, 27], [.44, .38, .10]), 7, (False, True), 'nerve, short twig')
root = on_nerve(1173)
line = into([(root[0] - .4, 1172), (-196.3, 1164), (-203.5, 1150), (-207.5, 1140)], .7, [[-208.9, -78.6, 1134.5], [-210.2, -80.6, 1129], [-211.2, -83.2, 1123.5]])
line[:4] = mix(root, line[4], np.linspace(0, .9, 4)[:, None])
cable('muscle-nerve', 'nerve', line, np.interp(np.arange(len(line)), [0, 5, 30, 47], [.95, .7, .5, .12]), 9, (False, True), 'nerve, long')
for j, (at, e) in enumerate(((14, (-206.5, 1158)), (19, (-211.5, 1150)), (26, (-213.0, 1138)))):
    a = line[at]
    m = [(a[0] + e[0]) / 2 + (.8 if j == 2 else -.8), (a[2] + e[1]) / 2 + .6]
    b, c = behind(m[0], m[1], .36, .1)[0], behind(e[0], e[1], .36, .05)[0]
    cable('muscle-nerve', 'nerve', smooth_path(np.array([a, [m[0], b, m[1]], [e[0], c, e[1]], [e[0] - 1.2, c - 1.0, e[1] - 3.2], [e[0] - 2.2, c - 3.2, e[1] - 6.6]]), 26), np.interp(np.arange(26), [0, 13, 25], [.44, .36, .10]), 7, (False, True), 'nerve, long twig')

# the brachial artery with its two companion veins, from the armpit to the elbow: above and below the muscle's own branches along the scan's artery (FJ2271)
AR = 3.0
SCAN = np.array([[-146.4, -82.9, 1270], [-149.3, -82.8, 1256], [-153.1, -80.1, 1238], [-159.5, -77.9, 1224], [-166.5, -76.2, 1211], [-188.8, -84.4, 1116], [-190.4, -86.0, 1102], [-193.2, -86.8, 1086], [-197.2, -87.0, 1067], [-201.6, -86.8, 1054], [-206.6, -86.4, 1041], [-211.0, -86.0, 1031]])
xz = course([*SCAN[:5, [0, 2]], (-172.8, 1197), (-176.8, 1184), (-180.0, 1170), (-182.2, 1155), (-184.3, 1140), (-186.6, 1127), *SCAN[5:, [0, 2]]], 170)      # far enough out that the edge of the muscle covers it, seen from the front and inner side
beyond = np.where((xz[:, 1] > 1197) | (xz[:, 1] < 1127), np.interp(xz[:, 1], SCAN[::-1, 2], SCAN[::-1, 1]), -200)
y = np.maximum(smoothed(np.maximum(behind(xz[:, 0], xz[:, 1], AR, .6), beyond), 5), behind(xz[:, 0], xz[:, 1], AR, .3)) + .1
ART = np.stack([xz[:, 0], smoothed(y, 2) + .1, xz[:, 1]], 1)
hollow('muscle-vessels', 'artery', ART[2:-2], AR, .6)
on_artery = lambda z: np.array([np.interp(z, ART[::-1, 2], ART[::-1, k]) for k in range(3)])
VEINS = []
for r, side, back in ((1.9, 1, 1.2), (1.6, -1, 1.9)):
    p = ART + [side * (AR + r + .25) * np.cos(back * .5), 0, 0]
    y = np.maximum(ART[:, 1] + (AR + r + .25) * np.sin(back * .5), behind(p[:, 0], p[:, 2], r, .4))
    v = np.stack([p[:, 0], smoothed(y, 3), p[:, 2]], 1)
    d = np.linalg.norm(v - ART, axis=1)
    v = ART + (v - ART) * np.maximum(1, (AR + r + .2) / d)[:, None]
    VEINS.append(v)
    hollow('muscle-vessels', 'vein', v, r, .3, 14)
# the muscle's own artery and its two veins: it leaves the brachial artery on the outer side, in front of the companion vein, and sends one branch into each head at z 1150
root = on_artery(1159)
stem = smooth_path(np.array([root, [-184.8, -75.7, 1157], [-187.9, -77.5, 1152.6], [-190.2, behind(-190.2, 1148, 1.1, .4)[0], 1148.5]]), 26)
stem = free(stem, np.linspace(1.35, 1.1, 26), False)
cable('muscle-vessels', 'artery', stem, np.linspace(1.35, 1.1, 26), 12, (False, True), 'artery')
fork = stem[-1]
to_long = smooth_path(np.array([fork, [-193.6, behind(-193.6, 1144.5, .8, .2)[0], 1144.5], [-196.5, behind(-196.5, 1141, .75, .05)[0] - .4, 1141.5], [-199, -84, 1138]]), 24)
to_long = free(to_long, np.linspace(.95, .6, 24))
to_short = smooth_path(np.array([fork, [-188.4, behind(-188.4, 1144.5, .8, .1)[0], 1145], [-185.5, -80.8, 1142.5], [-178, -88, 1140], [-173.5, -92, 1138]]), 28)
to_short = free(to_short, np.linspace(.95, .6, 28))
cable('muscle-vessels', 'artery', to_long, np.interp(np.arange(24), [0, 14, 23], [.95, .72, .22]), 10, (False, True), 'artery, long')
cable('muscle-vessels', 'artery', to_short, np.interp(np.arange(28), [0, 16, 27], [.95, .72, .22]), 10, (False, True), 'artery, short')
beside = lambda line, up: line + (lambda o: o * np.sign(o[:, 2:]) * up)(unit(np.cross(unit(np.gradient(line, axis=0)), [0, 1., 0]))) * 1.55
on_vein = lambda z: VEINS[1][np.argmin(np.abs(VEINS[1][:, 2] - z))]
for way, first, line, up, start in (('long', 1160, to_long, 1, [[-187.9, -72.6, 1158.4], [-191.2, -76.0, 1153.6]]), ('short', 1148, to_short, -1, [[-187.4, -74.4, 1145.6], [-187.4, -77.0, 1142.9]])):     # both empty into the companion vein beside the artery
    v = beside(line, up)[(6 if way == 'long' else 9):]
    out = np.arange(len(v)) < (7 if way == 'long' else 1)
    v[:, 1] = np.where(out, np.maximum(v[:, 1], behind(v[:, 0], v[:, 2], .6, .1)), v[:, 1])
    v = smooth_path(np.vstack([[on_vein(first)], start, v[::3], v[-1:]]), 44)
    cable('muscle-vessels', 'vein', v, np.interp(np.arange(44), [0, 26, 43], [.64, .54, .18]) * (1 + .10 * noise(np.arange(44)[:, None] / 5.5, 1, 3)), 9, (False, True), 'vein, ' + way)


# ------------------------------------------------------------------ the sheath: a clear film drawn taut round both heads, open behind, where nerve and vessels go in
LEVELS = np.arange(1056, 1314, 3.)
_h = [1074, 1110, 1165, 1215, 1251]
AXIS = np.stack([np.interp(LEVELS, _h, [-209.5, -203.5, -193, -182, -172.5]), np.interp(LEVELS, _h, [-88, -89.5, -92.5, -92.5, -89.5])], 1)
TURNS = np.radians(np.arange(0, 360, 2.))


def level_cut(kind, h):
    """Where the columns of a head pass a height."""
    p = HEAD[kind][0]
    p = p[:int(np.argmax(p[..., 2].mean(1))) + 1]
    k = np.clip((p[..., 2] <= h).sum(0), 1, len(p) - 1)
    c = np.arange(p.shape[1])
    lo, hi_ = p[k - 1, c], p[k, c]
    return mix(lo, hi_, np.clip((h - lo[:, 2]) / (hi_[:, 2] - lo[:, 2] + 1e-9), 0, 1)[:, None])[:, :2]


CUTS = {k: [level_cut(k, h) for h in LEVELS] for k in HEAD}
for i in np.where(LEVELS < 1074)[0]:
    AXIS[i] = mix((CUTS['long'][i].mean(0) + CUTS['short'][i].mean(0)) / 2, AXIS[LEVELS == 1074][0], ease(LEVELS[i], 1058, 1074))
PART = ease(LEVELS, 1230, 1258)                                             # up there each flap goes on over its own head alone
LANES = {}
for kind in HEAD:
    axis = mix(AXIS, np.array([c.mean(0) for c in CUTS[kind]]), PART[:, None])
    star = {}
    for name, ks in (('both', list(HEAD)), ('own', [kind])):
        s_ = np.zeros((len(LEVELS), len(TURNS)))
        for i in range(len(LEVELS)):
            for k in ks:
                q = belly.even(CUTS[k][i], 1500) - axis[i]
                np.maximum.at(s_[i], np.round(np.arctan2(q[:, 1], q[:, 0]) / np.radians(2)).astype(int) % len(TURNS), np.linalg.norm(q, axis=1))
        star[name] = np.maximum(s_, np.maximum(np.roll(s_, 1, 1), np.roll(s_, -1, 1)) * .995)
    taut = star['both'] + .55
    for _ in range(400):
        e = np.pad(np.concatenate([taut[:, -1:], taut, taut[:, :1]], 1), ((1, 1), (0, 0)), mode='edge')
        taut = np.maximum(star['both'] + .55, (2 * e[1:-1, :-2] + 2 * e[1:-1, 2:] + e[:-2, 1:-1] + e[2:, 1:-1]) / 6)
    taut = smoothed(smoothed(taut, .8, 1, wrap=True), .7, 0)
    snug = star['own'] + .5
    for _ in range(300):
        snug = np.maximum(star['own'] + .5, (np.roll(snug, 1, 1) + np.roll(snug, -1, 1)) / 2)
    snug = smoothed(snug, 1.5, 1, wrap=True)
    LANES[kind] = axis, mix(taut, snug, PART[:, None]), mix(star['both'], star['own'], PART[:, None])
film_at = lambda axis, i, a, r: np.r_[axis[i] + np.interp(a % 360, np.arange(0, 361, 2.), np.append(r[i], r[i, 0])) * np.array([np.cos(np.radians(a)), np.sin(np.radians(a))]), LEVELS[i]]
split = smoothed(np.array([(lambda q: np.degrees(np.arctan2(q[1] - AXIS[i, 1], q[0] - AXIS[i, 0])))(np.array([np.interp(h, HEAD['long'][3][:60], HEAD['long'][0][:60, 0, k]) for k in (0, 1)])) % 360 for i, h in enumerate(LEVELS)]), 5)
FILM = .3                                                                   # drawn a little thicker than it is
FLAPS = {}
for part, kind, top_, a0, a1 in (('muscle-sheath-inner', 'short', 1310, mix(split + .6, 196, PART), np.interp(LEVELS, [1074, 1120, 1165, 1200, 1251], [380, 384, 391, 398, 395])),
                                ('muscle-sheath', 'long', 1274, np.interp(LEVELS, [1074, 1082, 1088, 1094, 1100, 1106, 1165, 1251], [172, 164, 155, 147, 140, 135, 132, 128]), mix(split - .6, 345, PART))):
    axis, lies, skin_ = LANES[kind]
    keep = np.where(LEVELS <= top_)[0]
    cols = np.linspace(0, 1, 40)
    # it has no hem: over its last centimeter and more it comes down on what it covers and is lost there, along an uneven line
    wave = [3.2 * noise(np.stack([cols * 5, 0 * cols], 1), 1, k) for k in (31, 32)]
    near_ = np.minimum(LEVELS[keep][:, None] - LEVELS[keep[0]] - 5 - wave[0], LEVELS[keep[-1]] - 5 - LEVELS[keep][:, None] - wave[1])
    g = np.array([[film_at(axis, i, mix(a0[i], a1[i], c), lies) for c in cols] for i in keep])
    bare_ = np.array([[film_at(axis, i, mix(a0[i], a1[i], c), skin_ - .9) for c in cols] for i in keep])
    g = mix(bare_, g, ease(near_, -4, 13)[..., None])
    AXIS_ = axis
    m = normals(g.reshape(-1, 3), rings(g, wrap=False)).reshape(g.shape)
    m = m if (m[..., :2] * (g[..., :2] - AXIS_[keep][:, None])).sum() > 0 else -m
    back = g - m * FILM
    R, C = g.shape[:2]
    v = np.concatenate([g.reshape(-1, 3), back.reshape(-1, 3)])
    f = rings(g, wrap=False)
    out = np.einsum('ij,ij->', np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), m.reshape(-1, 3)[f[:, 0]]) > 0
    f = f if out else f[:, ::-1]
    all_ = np.concatenate([f, f[:, ::-1] + R * C])
    n2 = np.concatenate([m.reshape(-1, 3), -m.reshape(-1, 3)])
    s_ = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(g[len(keep) // 2], axis=0), axis=1))])
    uv = np.stack([np.repeat(s_[None] / 60, R, 0), np.repeat(LEVELS[keep][:, None], C, 1) / 120], -1).reshape(-1, 2)
    store.add(part, HEADS, 'film', v, all_, None, None, np.concatenate([uv, uv]), n2, thin=.10, bend=.15)
    FLAPS[part] = [g[int(np.argmin(abs(LEVELS[keep] - h))), -1 if part.endswith('inner') else 0] for h in ((1125, 1218) if part.endswith('inner') else (1125, 1245))]      # it turns about its hind edge



# ------------------------------------------------------------------ the bones it hangs between, as thin glass
def bone(sid, keep, rounds, thin, finer=0, rough_at=()):
    """A bone of BodyParts3D: points that coincide joined, facets softened (it swells as much as it shrinks), cut where a plane (point, way) says, the cut closed."""
    from scipy.sparse import coo_matrix
    v, f = near_by(sid)
    _, first, back = np.unique(np.round(v / .02).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    v, f = v[first], back.reshape(-1)[f]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    for _ in range(finer):
        e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)
        u, back = np.unique(e, axis=0, return_inverse=True)
        m = back.reshape(3, -1).T + len(v)
        v = np.vstack([v, v[u].mean(1)])
        f = np.concatenate([np.stack([f[:, 0], m[:, 0], m[:, 2]], 1), np.stack([m[:, 0], f[:, 1], m[:, 1]], 1), np.stack([m[:, 2], m[:, 1], f[:, 2]], 1), m])
    i, j = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]).T
    A = coo_matrix((np.ones(2 * len(i)), (np.append(i, j), np.append(j, i))), (len(v),) * 2).tocsr()
    A.data[:] = 1
    d = np.maximum(np.asarray(A.sum(1)).ravel(), 1)[:, None]
    rough, n = v, normals(v, f)
    for _ in range(rounds):
        for w in (.5, -.52):
            v = v + w * (A @ v / d - v)
    even = np.max([np.zeros(len(v)), *(1 - ease(np.linalg.norm(rough - p, axis=1), 5, 12) for p in rough_at)], axis=0)[:, None]       # places to even out more
    for _ in range(80):
        v = v + .5 * even * (A @ v / d - v)
    j = cKDTree(rough).query(rough, 60)[1]                                  # where the bone is a thin plate, its two faces must not pass through each other: each keeps on its side of the middle
    deep = -np.einsum('ijk,ik->ij', rough[j] - rough[:, None], n)
    thick = np.where((np.einsum('ijk,ik->ij', n[j], n) < -.5) & (deep > 0), deep, 99).min(1)
    v = v + np.maximum(.45 + np.einsum('ij,ij->i', rough - v, n) - .5 * thick, 0)[:, None] * n * (1 - even)
    for at, way in keep:
        way = unit(np.array(way, float))
        h = (v - at) @ way
        side = h[f] > 0
        whole = f[side.all(1)]
        new, segs, made = list(v), [], {}

        def mid(a, b):
            k = (min(a, b), max(a, b))
            if k not in made:
                made[k] = len(new); new.append(v[a] + h[a] / (h[a] - h[b]) * (v[b] - v[a]))
            return made[k]
        out = [whole]
        for t, s_ in zip(f[side.any(1) & ~side.all(1)], side[side.any(1) & ~side.all(1)]):
            if s_.sum() == 1:
                a = int(np.argmax(s_)); a, b, c = t[a], t[(a + 1) % 3], t[(a + 2) % 3]
                p, q = mid(a, b), mid(a, c)
                out.append([[a, p, q]]); segs.append((p, q))
            else:
                a = int(np.argmin(s_)); a, b, c = t[a], t[(a + 1) % 3], t[(a + 2) % 3]
                p, q = mid(a, b), mid(a, c)
                out.append([[p, b, c], [p, c, q]]); segs.append((q, p))
        v, f = np.array(new), np.concatenate(out).astype(np.int64)
        go = dict(segs)
        while go:                                                           # close the cut
            a = next(iter(go)); ring = [a]
            while (b := go.pop(ring[-1], None)) is not None and b != a:
                ring.append(b)
            if len(ring) < 3:
                continue
            ring = ring[::-1]
            x = unit(np.cross(way, [0, 0, 1.] if abs(way[2]) < .9 else [1., 0, 0])); y = np.cross(way, x)
            flat = np.stack([v[ring] @ x, v[ring] @ y], 1)
            flip = area(flat) < 0
            tri = ear(flat[::-1] if flip else flat)
            ids = np.array(ring[::-1] if flip else ring)
            k = len(v)
            v = np.vstack([v, v[ids]])
            f = np.concatenate([f, tri[:, ::-1] + k])
    use, back = np.unique(f, return_inverse=True)
    store.add('arm-bones', AROUND, 'bone', v[use], back.reshape(-1, 3), thin=thin, bend=.1)


bone('FJ3384', [((-108, -60, 1300), (-1, -.25, .12))], 4, .15)
bone('FJ3368', [], 6, .15, 1, [(-209.5, -68, 1059.5), (-219.5, -55, 1053)])                # an overhanging little cave in the scan, and a sharp crest behind it that shone through the glass like a splinter
bone('FJ3349', [((-245, -80, 918), (0, 0, 1))], 5, .13, 1)
bone('FJ3391', [((-225, -80, 914), (0, 0, 1))], 5, .13, 1)

# a speck of something clear inside them: then the kit lets these glass bones throw no shade on the muscle (models/body/build.py)
store.add('arm-bones', AROUND, 'speck', np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1.]]) * .02 + belly.SOURCE['scapula'][0].mean(0), np.array([[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]]))

if __name__ == '__main__':
    print('side sheet: length, widths', np.round(SIDE_SIZE, 1))
    store.save('whole')
    # what the page needs of it: the hinges, and where the lighter bundle ends once the heads have parted
    json.dump({'swing': [SWING[1].tolist(), SWING[0], PIVOT.round(2).tolist()], 'flaps': {k: np.round(v, 2).tolist() for k, v in FLAPS.items()}, 'tip': swung(TIP).round(2).tolist()}, open(f'{HERE}/shape.json', 'w'), indent=1)
