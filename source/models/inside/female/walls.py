"""The walls of uterus, neck, vagina and tubes as functions of a center line. numpy only, so that the shapes (parts.py, in
Blender) and their pictures (paint.py) come from the same formulas.

Everything here is straight: u sideways (toward the body's left), n toward the back, s up along the center line from the
opening of the vagina. A Way bends it: `STANDING` is the spread, upright pose of this page. For the pose in life, give Way
the center line of guide-1 (research/inside/female) and nothing else in this file has to change.
Millimetres. A field is negative inside a body and grows by about one per millimetre.
"""
import numpy as np

# Every size: what this model has | what was measured (codes: research/inside/female/look.md, section 7). "By eye" and
# "guess" stand there too.
#   uterus with its neck            75 x 48 x 37   | 72.8 x 42.8 x 32.4 without births, 86.6 x 49.6 x 40.6 in all [ESM]; 75 long [KAR]
#   muscle wall: front, back, top, tube corner   13, 14, 12, 9 | 14.3, 15.5 [MAD]; 11.4 [FUJ]; 8 to 9 [P 2007]
#   cavity, as the outline of its lining         38 x 30       | 40.6 x 30, roof nearly flat [FUJ]; 27 to 31 wide [BEN]
#   lining, both layers             10             | 10.2 in the second half of the month [SON]; 10.4 [JOK]
#   neck                            25 x 25 x 22   | 20 to 25 long [FLX, LI22, P 2003]; 25 wide [LUO]; 22 deep, by eye
#   canal of the neck               2.5 in the middle, 1.5 at both ends | the same [CAV]
#   vagina, wide at five levels     17, 24, 30, 41, 45 | the same [LUO]; the lowest 17 are a slit from front to back
#   vagina, long                    front 76, back 84 | front 63 (44 to 84), back 98 (51 to 144) [LUO]: evened out by the straight pose
#   vagina, cut across              an H: legs together 40% of the bar | .85 by eye, M fig. 1036: shorter here; its lowest 6 a slit from front to back [G 1264, P fig. 1708]
#   vagina, wall                    3.4 at the sides, 3 to 5 in front and behind | 2 to 3 [P 2017]: thicker here, the page says so
#   vagina, folds                   one every 1.4 to 2.4, up to 1.2 high | 1.1 to 2.6 by eye; height is a guess
#   vaults: front, back             8, 16 up the neck | a third and half of the neck stand inside [M 1272]
#   tube, long                      110            | 115 [P 1996]; 110 to 120 [SP-T]
#   tube, wide                      3.5 for 35, then 5 growing to 8 | 3 to 4 for 35, then 6 to 8 [P 1997]
OS, NECK_TOP, TOP = 68., 93., 143.          # along s: outer opening of the neck, inner opening, top of the uterus

unit = lambda v: np.asarray(v, float) / np.linalg.norm(v, axis=-1, keepdims=True).clip(1e-12)
smooth = lambda x, a, b: (lambda t: t * t * (3 - 2 * t))(np.clip((np.asarray(x, float) - a) / (b - a), 0, 1))


def least(a, b, k):
    """The smaller of two fields, with the crease rounded over k mm."""
    h = np.clip(k - abs(a - b), 0, None) / k
    return np.minimum(a, b) - h * h * k / 4


most = lambda a, b, k: -least(-a, -b, k)


def noise(x, y, z, size, seed=0):
    """Soft random bumps, -1 to 1, about `size` mm across. Its lattice stands askew, so that no row of bumps lies along an axis."""
    table = np.random.default_rng(seed).uniform(-1, 1, 4096).astype(np.float32)
    x, y, z = (np.asarray(q, np.float32) / size for q in (x, y, z))
    p = [np.asarray(q, np.float32) + 100 for q in np.broadcast_arrays(.80 * x + .36 * y + .48 * z, -.60 * x + .48 * y + .64 * z, .60 * z - .80 * y)]
    i = [np.floor(q).astype(np.int32) for q in p]
    t = [(lambda f: f * f * (3 - 2 * f))(q - k) for q, k in zip(p, i)]
    out = 0
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                w = (t[0] if a else 1 - t[0]) * (t[1] if b else 1 - t[1]) * (t[2] if c else 1 - t[2])
                out = out + w * table[((i[0] + a) * 73 + (i[1] + b) * 1181 + (i[2] + c) * 2459) & 4095]
    return out


def curve(points, n):
    """n points evenly spaced along a smooth curve through some points (Catmull-Rom), in any number of dimensions."""
    q = np.asarray(points, float)
    q = np.concatenate([[2 * q[0] - q[1]], q, [2 * q[-1] - q[-2]]])
    t = np.linspace(0, 1, 40)[:, None]
    fine = np.concatenate([.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3) for a, b, c, d in zip(q, q[1:], q[2:], q[3:])])
    way = np.append(0, np.cumsum(np.linalg.norm(np.diff(fine, axis=0), axis=1)))
    keep = np.append(True, np.diff(way) > 0)
    at = np.linspace(0, way[-1], n)
    return np.stack([np.interp(at, way[keep], c[keep]) for c in fine.T], 1)


def ring(u, v, line):
    """The distance from a closed line in a plane, negative inside it."""
    far, inside = 1e9, False
    for (a, b), (c, d) in zip(line, np.roll(line, -1, 0)):
        t = np.clip(((u - a) * (c - a) + (v - b) * (d - b)) / max((c - a) ** 2 + (d - b) ** 2, 1e-12), 0, 1)
        far = np.minimum(far, (u - a - t * (c - a)) ** 2 + (v - b - t * (d - b)) ** 2)
        inside = inside ^ (((b > v) != (d > v)) & (u < (c - a) * (v - b) / (d - b + 1e-12) + a))
    return np.sqrt(far) * np.where(inside, -1, 1)


class Way:
    """A center line through some points, and what it does to anything built straight along it: (a, b, l) with b toward the
    back, l along the line from its first point. Beyond both ends it goes on straight."""
    EXTRA = 30.

    def __init__(self, points, back=(0, 1, 0)):
        n = 800
        p = curve(points, n)
        self.long = float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
        t = unit(np.gradient(p, axis=0))
        for _ in range(20):
            t[1:-1] = unit(t[:-2] + 2 * t[1:-1] + t[2:])
        self.l = np.concatenate([[-self.EXTRA], np.linspace(0, self.long, n), [self.long + self.EXTRA]])
        self.p = np.concatenate([[p[0] - self.EXTRA * t[0]], p, [p[-1] + self.EXTRA * t[-1]]])
        self.t = np.concatenate([t[:1], t, t[-1:]])
        self.b = unit(np.asarray(back, float) - (self.t @ np.asarray(back, float))[:, None] * self.t)
        self.a = np.cross(self.b, self.t)

    def frame(self, l):
        return [np.stack([np.interp(l, self.l, c) for c in q.T], -1) for q in (self.p, self.a, self.b, self.t)]

    def bend(self, v):
        """From straight to bent."""
        p, a, b, _ = self.frame(v[..., 2])
        return p + v[..., :1] * a + v[..., 1:2] * b

    def turn(self, v, n):
        """Directions n at straight points v, bent along."""
        _, a, b, t = self.frame(v[..., 2])
        return n[..., :1] * a + n[..., 1:2] * b + n[..., 2:] * t

    def straight(self, q):
        """From bent to straight: the nearest point of the line."""
        q = np.asarray(q, float)
        out = []
        for part in np.array_split(q.reshape(-1, 3), max(1, q.size // 300_000)):
            i = ((part[:, None].astype(np.float32) - self.p[None, 1:-1:4].astype(np.float32)) ** 2).sum(-1).argmin(1) * 4 + 1
            for _ in range(3):
                l = self.l[i] + np.einsum('ij,ij->i', part - self.p[i], self.t[i])
                i = np.clip(np.searchsorted(self.l, l), 1, len(self.l) - 2)
            p, a, b, t = self.frame(l)
            d = part - p
            out.append(np.stack([np.einsum('ij,ij->i', d, a), np.einsum('ij,ij->i', d, b), l + np.einsum('ij,ij->i', d, t)], 1))
        return np.concatenate(out).reshape(q.shape)


# The spread pose: nearly upright, tipped forward enough to pass in front of the sacrum. (0, y, z), x from the midline.
STANDING = [(0, 66.5, -27), (0, 68.6, -3), (0, 70.6, 20), (0, 71.5, 40), (0, 69, 65), (0, 61.5, 89), (0, 51, 111.5)]

# ------------------------------------------------------------------ the uterus
# Half its width, by height above the outer opening
PEAR = [(0, -1.2), (4, -1.0), (8, .5), (11, 3.2), (12.4, 7), (12.6, 12), (12.1, 18), (11.2, 24), (11.6, 29), (13.4, 35), (16.4, 42), (20, 50), (22.6, 56.5), (23.6, 61.5), (22.7, 66.5), (19, 70.3), (13.5, 73), (7, 74.6), (3, 74.95), (1, 75), (0, 75)]
FRONT_DEPTH = curve([(-2, .873), (12, .873), (24, .93), (34, .96), (42, .93), (50, .86), (57, .785), (62, .745), (75, .745)], 160)        # as a share of that
BACK_DEPTH = curve([(-2, .873), (12, .873), (24, .93), (34, .98), (42, .97), (50, .92), (57, .855), (62, .81), (75, .80)], 160)
# The cavity seen from the front: the outline of its lining, and of the slit in it, by height above the outer opening
LINING = [(0, 62.4), (1, 62.4), (4, 62.55), (8, 62.9), (13.2, 63.4), (15, 63), (14.5, 61), (12, 56), (9.2, 50), (6.7, 43.5), (4.8, 37), (3.6, 31), (3.0, 27), (2.7, 24)]
SLIT = [(0, 60), (1, 60), (4, 60.17), (8, 60.6), (12.6, 61.7), (14.6, 62.5), (12.9, 60.1), (10.1, 55.2), (7.3, 49.2), (4.8, 42.7), (2.9, 36.5), (1.6, 31), (.95, 27), (.75, 24)]
CORNER = (15., 63.)                          # where a tube opens into it
CORNER_OUT = (23.2, 62.)                     # and where it leaves the uterus


def pear(rows=150, around=96):
    """The outside of the uterus as rings of points, front flatter than the back."""
    a = np.arange(around) / around * 2 * np.pi
    w, h = curve(PEAR, rows)[1:-1].T
    c, d = np.cos(a), np.sin(a)
    power = np.where(d < 0, 2.35, 2.1)
    x, y = (np.sign(q) * abs(q) ** (2 / power) for q in (c, d))
    deep = np.where(d[None] < 0, np.interp(h, *np.transpose(FRONT_DEPTH))[:, None], np.interp(h, *np.transpose(BACK_DEPTH))[:, None])
    return np.stack([w[:, None] * x, w[:, None] * deep * y, np.repeat(OS + h[:, None], around, 1)], -1)


def dents(u, n, s):
    """How uneven the outside of the uterus is, by eye."""
    return .32 * noise(u, n, s, 15, 11) + .16 * noise(u, n, s, 6, 12)


def mirrored(line):
    line = np.asarray(line, float)
    return np.concatenate([line, line[::-1] * [-1, 1]])


def outline(line, u, s, n=60):
    """Distance from one of the outlines above, negative inside."""
    half = curve(line, n)
    return ring(u, s - OS, mirrored(half))


def lining(u, n, s, rim=None):
    """The soft lining: a flat three-cornered cushion, 5 mm thick on the front wall and on the back wall."""
    e = -outline(LINING, u, s) if rim is None else rim
    k = np.clip(e / 5.5, -1, 1)
    half = np.where(k > 0, 5. * np.sqrt(np.clip(1 - (1 - np.clip(k, 0, 1)) ** 2, 0, 1)), 0)
    return np.where(e > 0, abs(n) - half, np.sqrt(np.minimum(e, 0) ** 2 + n ** 2))


def knife(u, s):
    """The sheet along which uterus, neck and vagina are cut into a front and a back half: no cut face is quite flat."""
    return .30 * noise(u, 0 * u, s, 13, 21) + .12 * noise(u, 0 * u, s, 5.5, 22)


CANAL = curve([(-2, 3.1), (-.6, 2.1), (.8, 1.45), (2.5, 1.1), (7, 1.15), (13, 1.25), (19, 1.1), (25, .75), (30, .7)], 160).T


def canal(s):
    """Half as wide as the canal of the neck is at each height: a spindle that opens in a small round mouth."""
    h = np.asarray(s, float) - OS
    return np.interp(h, *CANAL)


def palm(u, s):
    """The folds in the canal of the neck, like a palm leaf: a ridge that wanders up the middle, side ridges that slant steeply up and out,
    no two alike. 0 to 1."""
    o = 0 * u
    a = abs(u - .30 * noise(o, o, s, 5, 33))
    wave = (s - 1.8 * a) / 2.1 + .60 * noise(u, o, s, 4.4, 31) + .28 * noise(u, o, s, 1.7, 32)
    ribs = (.5 + .5 * np.cos(2 * np.pi * wave)) ** 1.6 * (.62 + .75 * noise(u, o, s, 2.8, 34)).clip(0, 1)
    fade = smooth(s, OS + 1.5, OS + 6) * smooth(-s, -(NECK_TOP + 1), -(NECK_TOP - 6))
    return np.maximum(ribs * smooth(a, .15, .7), (.75 + .4 * noise(o, o, s, 3, 35)) * np.exp(-(a / .30) ** 2)) * fade


def low_folds(u, s):
    """A few low soft folds of the lining, by rule: 0 to 1."""
    t = (u + .12 * (s - OS - 45) * np.tanh(u / 3)) / (.35 + .02 * (s - OS)).clip(.6, 1.6) / 5.2
    w = t + .55 * noise(u, 0 * u, s, 11, 41)
    return .5 + .5 * np.cos(2 * np.pi * w)


def hollow(u, s):
    """How far the free surface of the cavity and of the canal lies behind the cut, on each half."""
    e = -outline(SLIT, u, s)
    cavity = smooth(e, 0, 1.4) * (.30 + .42 * (1 - low_folds(u, s)) + .12 * noise(u, 0 * u, s, 2.6, 42))
    c = canal(s)
    groove = np.sqrt(np.clip(1 - (u / c) ** 2, 0, 1)) * .92 * c * smooth(-s, -(NECK_TOP + 3), -(NECK_TOP - 2))
    groove = groove - .22 * palm(u, s) * smooth(groove, .15, .5)
    return np.maximum(cavity * smooth(s, NECK_TOP - 2, NECK_TOP + 4), groove)


# ------------------------------------------------------------------ the vagina
WIDE = curve([(-8, 17), (3, 17.4), (17, 23.4), (32, 31), (48.5, 40.4), (63, 45), (76, 45), (98, 45)], 300)        # its inner width, by height
WALL = 3.
VAULT = (OS + 8, OS + 16)                                                           # how far up it reaches in front and behind
FOLD = 1.8                                                                          # mm from one cross fold to the next


def rugae(u, s, side):
    """The folds of the vagina's lining: how high they stand (mm) on the front (side -1) or back wall (1): a long ridge, and
    cross folds that run out from it and up. They wander, break off and join, crowd near the opening and run out toward the top."""
    a, o, seed = abs(u), 0 * u, 51 if side > 0 else 55
    half = np.interp(s, *np.transpose(WIDE)) / 2
    low = smooth(-s, -58, -20)
    folds = 0
    for k, (slant, every) in enumerate(((.42, 1.0), (.30, 1.28))):           # two families of folds: where one gives way to the other, folds fork
        wave = (s - slant * a - .010 * a * a + 3.6 * noise(u, o, s, 11, seed + 3 * k) + 1.9 * noise(u, o, s, 4.8, seed + 1 + 3 * k)) / FOLD / every
        crest = (.5 - .5 * np.cos(2 * np.pi * wave)) ** 1.25
        mine = smooth(noise(u * .55, o, s, 5.5, seed + 9) * (1 - 2 * k), -.30, .30)
        folds = np.maximum(folds, crest * mine)
    long = smooth(half * (.80 + .45 * noise(o, o, s, 2.6, seed + 6 + (u > 0))) - a, -1.5, 2.5)      # each reaches out as far as it likes
    patchy = (.55 + .95 * noise(u, o, s, 4.6, seed + 2)).clip(.03, 1.1)
    folds = 1.25 * folds * patchy * long * (.12 + .88 * low) * smooth(-s, -62, -44) * smooth(s, 7, 17)
    ridge = .9 * np.exp(-((u - .9 * noise(o, o, s, 13, seed + 8)) / (2.2 + 1.2 * low)) ** 2) * smooth(-s, -54, -34) * smooth(s, 6, 16) * (.8 + .4 * noise(u, o, s, 5, seed + 5))
    return folds + ridge


def inside(u, n, s, neck, relief=True):
    """The space inside the vagina. At its opening it is a slit from front to back; from there up, cut across, an H; at the top it
    goes up around the neck of the uterus, higher behind than in front. `neck` is the distance from the neck."""
    half = np.interp(s, *np.transpose(WIDE)) / 2
    k = half / 12
    leg, up = 2.0, smooth(s, OS - 18, OS)
    front, back = (3.0 * k * (1 - up) + 3.4 * up).clip(2.4, 4.2), (3.6 * k * (1 - up) + 3.4 * up).clip(2.8, 4.8)
    a = abs(u)
    gap = 2.4 + 4.4 * smooth(s, OS - 28, OS + 4)                             # it opens toward the neck like a funnel
    bar = np.maximum(abs(n) - gap, a - half + leg)
    legs = np.sqrt((a - half + leg) ** 2 + np.maximum(np.maximum(-n - front, n - back), 0) ** 2) - leg
    space = least(bar, legs, 4)
    if relief:
        high = np.where(n > 0, rugae(u, s, 1), rugae(u, s, -1))
        space = space + .8 * high * smooth(-abs(n), -5.5, -2.5) * smooth(half - a, .8, 4)
    slit = np.sqrt((u - .35 * noise(0 * u, n, s, 4, 58)) ** 2 + np.maximum(abs(n - 1.3) - 5.4, 0) ** 2) - 1.15 - 1.7 * (1 - smooth(s, -.6, 3.6)) ** 2
    h = smooth(s, 1.5, 16)
    space = slit * (1 - h) + space * h
    space = np.where(s > OS - 14, least(space, np.maximum(neck - 1.5, OS - 10 - s), 4), space)
    roof = s - (VAULT[0] + (VAULT[1] - VAULT[0]) * smooth(n, -11, 11)) + .05 * np.maximum(a - 13, 0) ** 2     # lower toward its sides
    return most(space, roof, 5)


_height, _across = np.linspace(-4, OS + 16, 181), np.linspace(0, 26, 521)
_gap = np.where(inside(_across[None], 0., _height[:, None], 99., False) < 0, _across[None], 0).max(1)
half_gap = lambda s: np.interp(s, _height, _gap)                                    # half as wide as that space is in the cut between front and back


def outside(u, n, s, whole):
    """The outside of its wall: `whole` is the distance from the space inside, its grooves half filled. Muscle and loose tissue
    round it off; at the opening it is a round cushion about the slit."""
    wide = np.interp(s, *np.transpose(WIDE)) / 2 + WALL - 1.9
    deep = np.where(n < 0, np.interp(s, [0, 5, 17, 32, 50, OS - 2], [8.0, 7.6, 5.5, 5.6, 6.9, 11.2]), np.interp(s, [0, 5, 17, 32, 52, OS + 4], [10.2, 9.5, 5.9, 6.0, 7.5, 12.8]))
    plump = (np.sqrt((u / wide) ** 2 + (n / deep) ** 2) - 1) * 7.5
    return least(whole, most(plump, s - VAULT[0] + 4, 4), 3)


# ------------------------------------------------------------------ the tube
TUBE = curve([(-6, 2.0), (0, 1.8), (6, 1.72), (30, 1.75), (37, 1.95), (46, 2.6), (62, 3.0), (80, 3.55), (96, 4.0), (103, 4.6), (108, 6.0), (112, 8.2), (115, 9.6)], 400)        # radius along it
TUBE_WALL = [(-6, 1.3), (30, 1.25), (46, .85), (100, .8), (112, .7)]
LEAVES, CUT_LEAVES = 11, 10


def tube(a, b, l, seed, cut=False):
    """A tube with the folds inside it. Gives the outside, and the space between the folds. In the narrow part the bore is
    a small star; in the wide part tall leaves run lengthwise and nearly fill it. In a tube that is `cut` open along b = 0 every
    leaf stands on one of the two walls and ends short of the cut."""
    r, turn = np.sqrt(a * a + b * b) + 1e-6, np.arctan2(b, a)
    R = np.interp(l, *np.transpose(TUBE)) + .22 * noise(a, b, l, 7, seed) * smooth(l, 38, 50)
    slope = np.gradient(np.interp(np.arange(-10, 125.), *np.transpose(TUBE)))
    outer = (r - R) / np.sqrt(1 + np.interp(l, np.arange(-10, 125.), slope) ** 2)
    bore = R - np.interp(l, *np.transpose(TUBE_WALL))
    wide = smooth(l, 34, 50)
    star = r - bore * (.78 + .30 * np.cos(4 * turn + .4 * np.sin(l / 5)))
    folds = 9.
    rng = np.random.default_rng(seed)
    for k in range(CUT_LEAVES if cut else LEAVES):
        tall = (rng.uniform(.5, .92) if k % 2 == 0 else rng.uniform(.25, .5)) * (1 - smooth(l, 104, 111))      # they sink away toward the fringe
        sway = noise(0 * l, 0 * l + 7.3 * k, l, 9, seed + 1), noise(0 * l, 0 * l + 7.3 * k, l, 2.6, seed + 2) * (1.2 - r / bore).clip(0, 1)
        if cut:
            half, place = divmod(k, CUT_LEAVES // 2)
            at = np.pi * (half + (place + .5 + rng.uniform(-.14, .14)) / (CUT_LEAVES // 2)) + .15 * sway[0] + .12 * sway[1]
        else:
            at = 2 * np.pi * (k + rng.uniform(-.2, .2)) / LEAVES + .38 * sway[0] + .22 * sway[1]
        off = np.sin(turn - at) * r
        ahead = np.cos(turn - at) > 0
        tip = bore * (1 - tall * (.82 + .3 * noise(0 * l, 0 * l + 3.1 * k, l, 3.1, seed + 3)))
        leaf = np.where(ahead, np.maximum(abs(off) - .24 - .10 * noise(a, b, l, 1.6, seed + 4), tip - r), 9)
        if cut:
            leaf = most(leaf, .22 - np.where(half, -b, b), .2)
        folds = np.minimum(folds, leaf)
    k = smooth(wide, .2, .8)
    space = star * (1 - k) + most(r - bore, -folds, .25) * k                 # the star opens little by little into the space between the leaves
    return outer, space
