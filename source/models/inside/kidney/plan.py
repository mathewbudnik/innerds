"""The plan of the kidney: where every pyramid, cup, vessel and the hollow lies, as distance fields that both the shapes
(parts.py, in Blender) and the picture of the cut face (paint.py) are made from. numpy only. Millimetres in the kidney's
own upright frame: x toward the outer edge (the body's left, the viewer's right), y toward the back, z up. The knife's plane is y = 0.
A field is negative inside a body and grows by about one per millimetre."""
import numpy as np

# Every size: what this kidney has | what was measured, and by whom. In mm and cubic cm; the papers are listed at the end
# of research/inside/kidney/look.md. "By eye" is a size taken from a photograph, or one for which no source was found.
#   length                          123.4        | 114.9 +- 12.0, 88 to 140: Glodny 2009
#   width                           67.7         | 50 to 75: Gray 1918; 60: Piersol 1907
#   thickness                       39.7         | 30 to 40: Sobotta 1906; 35: Piersol 1907
#   tissue                          121 cm3      | left kidney 137 g, 74 to 235: Molina 2012; 202 +- 36 cm3: Cheong 2007
#   cortex over the pyramids        6.3 (median), 5.7 to 6.8 (10th to 90th) | 7.0, 5.0 to 8.8: Glodny 2009
#   capsule to hollow, in the cut   15 to 18     | 16.5 +- 2.4: Glodny 2009
#   pyramids                        11 on 9 tips | 8 to 18: Gray 1918; tips usually 8 to 10: Piersol 1907
#   pyramids, all together          20.7 cm3     | 41.2 +- 10.4 cm3: Gregory 2023
#   pyramids, share of the tissue   17%          | 23.5% in one kidney: Rahmani 2025
#   one pyramid, high x wide        16 to 21 x 14 to 19, in the cut | 22 x 21 and 15 x 14, by eye on the Wellcome photograph
#   papilla, high                   8.6          | 7 to 10: Piersol 1907
#   openings on a papilla           18, 9 on each half of a cut one | 16 to 24: Gray 1918, Piersol 1907; drawn larger than life
#   small cups; large cups          9; 3         | 4 to 11, mostly 7 or 8; 2 in 59%, 3 in 21 or 38%: Gandhi 2019
#   stem of the lowest large cup    13 long, 3.4 to 4.4 wide | 5 to 31, mostly 16 to 21; under 4 wide in 83%: Gandhi 2019
#   wall of cups and funnel         .7           | by eye
#   hollow, deep from its lips      20 to 23 (front), 23 to 25 (back) | 25 to 35: Piersol 1907
#   fat                             12.4 cm3     | 31.6 +- 10.3 cm3: Zhang 2023
#   ureter, wide                    5.0, 3.1 at its narrow spot, 4.1 | 4 to 5, almost 3 at 40 to 90 below the hilum: Piersol 1907
#   artery, trunk                   5.5          | 5.4 +- 1.1: Shen 2021
#   arteries beside a pyramid; over its base; threads   1.0; .8 to .4; .26 | .8; .16; .11 in one kidney: Rahmani 2025; drawn thicker
#   vein, trunk                     12.0 x 6.7   | 12 +- 2: Satyapal 1995
#   vein from the adrenal gland     3.4 to 2.8   | by eye
#   adrenal gland                   3.29 cm3     | 3.2 +- 0.9 cm3: Chen 2023
#   adrenal gland, its body; limbs  7 to 8; 2 to 3 thick | 8.8 +- 1.9; 4.7 and 4.9: John 2018
#   adrenal gland, long             51           | 48, by eye on a photograph with a ruler (Haggstrom)

unit = lambda v: np.asarray(v, float) / np.linalg.norm(v)
smooth = lambda x, a, b: (lambda t: t * t * (3 - 2 * t))(np.clip((np.asarray(x, float) - a) / (b - a), 0, 1))


def least(a, b, k):
    """The smaller of two fields, with the crease rounded over k mm."""
    h = np.clip(k - abs(a - b), 0, None) / k
    return np.minimum(a, b) - h * h * k / 4


most = lambda a, b, k: -least(-a, -b, k)


def noise(x, y, z, size, seed=0):
    """Soft random bumps, -1 to 1, about `size` mm across."""
    table = np.random.default_rng(seed).uniform(-1, 1, 4096).astype(np.float32)
    p = [np.asarray(q, np.float32) / size + 100 for q in (x, y, z)]
    i = [np.floor(q).astype(np.int32) for q in p]
    t = [(lambda f: f * f * (3 - 2 * f))(q - k) for q, k in zip(p, i)]
    out = 0
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                w = (t[0] if a else 1 - t[0]) * (t[1] if b else 1 - t[1]) * (t[2] if c else 1 - t[2])
                out = out + w * table[((i[0] + a) * 73 + (i[1] + b) * 1181 + (i[2] + c) * 2459) & 4095]
    return out


# ------------------------------------------------------------------ the pyramids
CORTEX = 6.6            # over a base, all round the kidney; rounding adds a little
TIP = 4.1               # radius of the rounded end of a papilla
FOOT = 8.6              # how far a papilla sticks out into its cup
# name: lobes of (tip, middle of the base, widest, deepest front to back, how far it bends sideways, how far up it is widest)
PYRAMIDS = {
    'top': [((-9.5, 0, 29.5), (-15, .5, 49), 25.5, 31, -1.5), ((-7.5, 0, 29.5), (4.5, .5, 51.5), 26, 33, 1.5)],
    'upper': [((3.5, 0, 20.5), (20.5, 0, 36), 28.5, 34, 0)],
    'middle upper': [((7, 0, 6.5), (25.5, 0, 12.5), 28, 35, .8)],
    'middle lower': [((6.5, 0, -9.5), (24, 0, -11.5), 25.5, 35, -.5)],
    'lower': [((2.3, 0, -23.2), (17, 0, -35.3), 28, 34, 0)],
    'bottom': [((-7.5, 0, -34.5), (1.5, 0, -52.5), 24.5, 32, 1), ((-9.5, 0, -34.5), (-17.5, 0, -50), 24.5, 32, -1)],
    'inner': [((-14.6, 0, 18.6), (-30, .5, 25.8), 24.5, 32, .5)],
    'front': [((-1.5, -5.5, 1), (9, -14, 0), 18.5, 22.5, 0, .95)],
    'back': [((-2.5, 5.0, -2.5), (6, 13, -3), 18.5, 22.5, 0, .95)],
}
FLAT = [k for k in PYRAMIDS if k not in ('front', 'back')]      # the ones the knife runs through


def lobe(x, y, z, tip, base, wide, deep, bend, up=.66):
    """One cone: gives its field, how far out from the tip along its axis (mm), and how far across (-1 to 1 at its sides)."""
    tip, base = np.array(tip, float), np.array(base, float)
    H = np.linalg.norm(base - tip)
    A = (base - tip) / H
    N = unit(np.cross([0, 1, 0], A))
    M = np.cross(A, N)
    p = [x - tip[0], y - tip[1], z - tip[2]]
    t, s, m = (sum(q * e for q, e in zip(p, E)) for E in (A, N, M))
    u = np.clip(t / H, 0, 1.3)
    s = s - bend * u * u
    v = least(np.maximum(t - TIP, 0) / (up * H - TIP), 1, .5).clip(0)      # a rounded tip, then sides that open like a bell
    k = (np.sqrt(v * v + .03) - .173) / .842
    a = TIP + (wide / 2 - TIP) * k
    e = 2 + smooth(v, .2, .8)                                                # round at the tip, squarer toward the base, where cones stand close
    q = ((abs(s) + 1e-6) ** e + (abs(m) * a / (TIP * .9 + (deep / 2 - TIP * .9) * k) + 1e-6) ** e) ** (1 / e)
    steep = (wide / 2 - TIP) / (up * H - TIP) * smooth(v, 0, .5) * smooth(-v, -1, -.6)
    field = np.where(t < TIP, np.sqrt(q * q + np.minimum(t - TIP, 0) ** 2) - TIP, (q - a) / np.sqrt(1 + steep ** 2))
    return field, t, s / a


def pyramids(x, y, z, depth):
    """{name: (field, mm out from the tip, how far across)}; depth is negative inside the kidney, 0 at its surface."""
    wavy = .55 * noise(x, y, z, 6.5, 1) + .3 * noise(x, y, z, 3.1, 2)
    base = depth + CORTEX + 1.0 * noise(x, y, z, 14, 3)
    out = {}
    for name, lobes in PYRAMIDS.items():
        got = [lobe(x, y, z, *l) for l in lobes]
        cut = [most(f + wavy * smooth(t, FOOT, FOOT + 5), base, 3) for f, t, _ in got]
        if len(got) == 2:
            first = got[0][0] < got[1][0]
            out[name] = [least(cut[0], cut[1], 1.6), np.where(first, got[0][1], got[1][1]), np.where(first, got[0][2] - 2.1, got[1][2] + 2.1)]
        else:
            out[name] = [cut[0], got[0][1], got[0][2]]
    raw = {k: v[0] for k, v in out.items()}
    for a in out:                                       # a column of cortex stays between any two
        for b in raw:
            if a != b:
                out[a][0] = most(out[a][0], (raw[a] - raw[b]) / 2 + 1.75, 1.5)
    return out


# ------------------------------------------------------------------ cups, funnel and hollow
def chain(x, y, z, points, squash=1.0, k=2.0):
    """A soft body along a line of (x, y, z, radius); squash flattens it from front to back."""
    out = None
    for p, q in zip(points, points[1:]):
        a, b = np.array(p, float), np.array(q, float)
        d = b[:3] - a[:3]
        e = d * [1, 1 / squash ** 2, 1]
        t = np.clip(((x - a[0]) * e[0] + (y - a[1]) * e[1] + (z - a[2]) * e[2]) / (d @ e), 0, 1)
        u = (x - a[0] - t * d[0]) ** 2 + (z - a[2] - t * d[2]) ** 2
        v = (y - a[1] - t * d[1]) ** 2
        r = np.sqrt(u + v / squash ** 2) + 1e-6
        f = (r - (a[3] + (b[3] - a[3]) * t)) * r / (np.sqrt(u + v / squash ** 4) + 1e-6 / squash)     # as good as a distance near the surface
        out = f if out is None else least(out, f, k)
    return out


CORE = [(-7, .5, 25, 8.5), (-4, 0, 14, 11.5), (-2.5, 0, 0, 12.5), (-4, 0, -14, 12), (-8, 0, -29, 8.0)]
# the opening on the inner edge (the hilum): the rim of the atlas's own, seen from the inner side, as (y, z)
RIM_LINE = [(-.4, -25.3), (-5.1, -22.8), (-6.9, -20.9), (-8.7, -17.9), (-9.8, -15.3), (-10.5, -13), (-11, -10.4), (-11.5, -8.2), (-11.6, -3.9), (-11.2, .8), (-9.9, 6.2), (-6, 7.2), (-.7, 6.6),
            (4.9, 6.3), (6.4, 3.8), (7.4, -1.6), (8.2, -5.5), (8.6, -10), (8.8, -15.3), (8.6, -19.2), (7.9, -23.4), (4.4, -25.9)]


def ring(u, v, line):
    """The distance from a closed line in a plane, negative inside it."""
    far, inside = 1e9, False
    for (a, b), (c, d) in zip(line, line[1:] + line[:1]):
        t = np.clip(((u - a) * (c - a) + (v - b) * (d - b)) / ((c - a) ** 2 + (d - b) ** 2), 0, 1)
        far = np.minimum(far, (u - a - t * (c - a)) ** 2 + (v - b - t * (d - b)) ** 2)
        inside = inside ^ (((b > v) != (d > v)) & (u < (c - a) * (v - b) / (d - b + 1e-12) + a))
    return np.sqrt(far) * np.where(inside, -1, 1)


def hollow(x, y, z):
    """The hollow in the middle of the kidney, and the opening on its inner edge that leads into it."""
    front = .62 * np.clip(x + 11, -5, 14) * smooth(-y, -4, 4)                # from the front lip its wall runs inward and back, so that the lip is blunt
    door = most(ring(y - front, z, RIM_LINE) + 1.2, x - 2, 8)                # the lips are rounded later, which opens it again by about as much
    return least(chain(x, y, z, CORE, .62, 6), door, 6)


def recess(x, z, room, cups):
    """The hollow with the space the cups need along the papillae; a little fat lies round them there, less toward their rims."""
    *spaces, wall = cups
    around = np.min(np.broadcast_arrays(*spaces), 0) - wall
    return least(room, around - 2 * (wall - RIM) + 3 * smooth(-x, 22, 27) * smooth(-z, -8, 0), 1.5)          # the funnel needs none where it has left the kidney


NECK = 6.5              # from the tip of a papilla to where its cup has narrowed to a tube
WALL, RIM = .7, .5      # of cups and funnel, and where a cup meets the papilla; by eye, no source gives it


def middle(name):
    """Tip and direction of a papilla; a double pyramid has one papilla."""
    lobes = PYRAMIDS[name]
    tip = np.mean([l[0] for l in lobes], 0)
    return tip, unit(np.mean([unit(np.subtract(l[1], l[0])) for l in lobes], 0))


def neck(name):
    tip, way = middle(name)
    return tip - way * NECK


UPPER, MIDDLE, LOWER = (-7.5, .3, 12.5), (-5.0, .3, -2.5), (-7.2, .3, -21.5)      # where cups meet
FUNNEL = [(-11, .5, -5.5, 5.6), (-17, .4, -8.5, 6.2), (-24.5, -.2, -15, 4.2), (-31.6, -1.4, -23, 2.8), (-35, -2.6, -31, 2.2)]
JOIN = {'upper': (UPPER, ('top', 'inner', 'upper'), [(-9, .4, 6, 1.9), (-11.5, .5, -2, 2.6)], 1.9),
        'middle': (MIDDLE, ('middle upper', 'middle lower', 'front', 'back'), [(-10, .5, -5, 2.4)], 1.9),
        'lower': (LOWER, ('lower', 'bottom'), [(-10.5, .4, -16, 1.7), (-14, .5, -11, 2.2)], 1.8)}


def drain_paths():
    """The middle lines of the large cups, from cup to funnel, and last that of the funnel."""
    return [path for meet, names, stem, r in JOIN.values() for path in [[(*neck(n), 1.6), (*meet, r)] for n in names] + [[(*meet, r), *stem]]] + [FUNNEL]


def drains(x, y, z, pyr):
    """The inside of the cups, of the three large cups and of the funnel: three fields; and how thick their wall is here."""
    small, wall = None, WALL
    for name in PYRAMIDS:
        tip, way = middle(name)
        wide = 1.55 if len(PYRAMIDS[name]) == 2 else 1
        foot = 6.2 if name == 'inner' else FOOT / wide                          # how far up the papilla its cup reaches; the base of the inner one comes close
        f, t, _ = pyr[name]
        t = (x - tip[0]) * way[0] + (y - tip[1]) * way[1] + (z - tip[2]) * way[2]
        cup = most(f - .65 * smooth(t, FOOT + 1, 3) - .3, t - foot, 1.2)
        n = neck(name)
        mouth = chain(x, y, z, [(*(tip + way * 1.5), 4.2 * wide), (*(tip - way * 2.2), 3.0 * (1 + (wide - 1) * .4)), (*n, 1.6)])
        f = least(cup, mouth, 2)
        rim = RIM + (WALL - RIM) * (1 - smooth(t, foot - 5, foot))
        wall = rim if small is None else np.where(f < small, rim, wall)
        small = f if small is None else np.minimum(small, f)
    large = None
    for path in drain_paths()[:-1]:
        f = chain(x, y, z, path, .85)
        large = f if large is None else least(large, f, 1.6)
    return small, large, chain(x, y, z, FUNNEL, .45, 5), wall


# ------------------------------------------------------------------ vessels
class Lobe:
    def __init__(self, name, i):
        self.name = name
        self.tip, base, *_ = PYRAMIDS[name][i]
        self.tip, base = np.array(self.tip, float), np.array(base, float)
        self.H = np.linalg.norm(base - self.tip)
        self.A = (base - self.tip) / self.H
        self.N = unit(np.cross([0, 1, 0], self.A))      # clockwise, seen from the front
        self.M = np.cross(self.A, self.N)               # toward the front or the back


ROUND = [('inner', 0), ('top', 0), ('top', 1), ('upper', 0), ('middle upper', 0), ('middle lower', 0), ('lower', 0), ('bottom', 0), ('bottom', 1)]


def reach(name, start, ways, off, depth_at):
    """From a point inside a pyramid, along each direction: where one is `off` mm outside its surface."""
    r = np.arange(1, 30, .2)
    p = np.asarray(start) + r[None, :, None] * np.asarray(ways)[:, None]
    f = pyramids(p[..., 0], p[..., 1], p[..., 2], depth_at(p))[name][0]
    i = np.argmax(f > off, 1)
    return p[np.arange(len(p)), i]


def beside(lobe, side, off, depth_at, y, shares):
    """Up the side of a pyramid (side -1 or 1), starting beside its papilla."""
    return [reach(lobe.name, lobe.tip + lobe.A * u * lobe.H, [lobe.N * side], off, depth_at)[0] * [1, 0, 1] + [0, y, 0] for u in shares]


def over(lobe, side, off, depth_at, angles, y=0.0, lean=0.0):
    """Over its base, from the side toward the middle: angles from the axis in degrees; lean turns the arch toward the front (+) or back (-)."""
    a, b = np.radians(np.asarray(angles, float)), np.radians(lean)
    across = side * np.cos(b) * lobe.N + np.sin(b) * np.array([0, -1.0, 0])
    ways = np.cos(a)[:, None] * lobe.A + np.sin(a)[:, None] * across
    return reach(lobe.name, lobe.tip + lobe.A * .62 * lobe.H, ways, off, depth_at) + [0, y, 0]


def arch(name, before, after, off, depth_at, y=0.0):
    """All the way over the base of a pyramid, or of two that share a tip, from the column on one side to that on the other,
    given the names of the pyramids beyond these columns."""
    lobes = [Lobe(name, i) for i in range(len(PYRAMIDS[name]))]
    inner, out = np.mean([l.tip + l.A * .6 * l.H for l in lobes], 0), unit(np.mean([l.A for l in lobes], 0))
    turn = np.radians(np.arange(-100, 101, 5))
    line = reach(name, inner, np.cos(turn)[:, None] * out + np.sin(turn)[:, None] * unit(np.cross([0, 1, 0], out)), off, depth_at)
    other = pyramids(*line.T, depth_at(line))
    i, j, half = 0, len(line) - 1, len(line) // 2
    if before:                                                                  # it begins at the mouth of the column, where it meets the one that comes over the pyramid before it
        gap = other[before][0][:half]
        i = np.flatnonzero(gap < max(off, gap.min() + .5))[-1]
    if after:
        gap = other[after][0][half:]
        j = half + np.flatnonzero(gap < max(off, gap.min() + .5))[0]
    return line[i:j + 1:2] * [1, 0, 1] + [0, y, 0]


def tree(depth_at):
    """The arteries and veins: {kind: [(points and radii n x 4, squash)]}; and for each kind the paths that send threads
    outward, as (number of the path, the first of its points from which they come)."""
    L = [Lobe(*k) for k in ROUND]
    gaps = [(None, 0), (0, 1), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (8, None)]           # columns, clockwise from the upper lip
    art, vei, threads = [], [], {'artery': [], 'vein': []}
    P = lambda *rows: np.array(rows, float)
    # ---- the stems in the hollow, in front of the funnel, the vein in front of the artery and nearer the opening: branch points, then where each column's pair sets off
    A0, A1, A2, A3, A4 = (-20.5, -4.0, 1.8), (-9.5, -4.8, 11), (-9.4, -5.2, .6), (-4.6, -5.2, -10), (-7, -5.0, -23)
    V0, V1, V2, V3, V4 = (-22.5, -6.9, -4.4), (-14.3, -7.4, 9), (-12.8, -7.6, -4.6), (-9.2, -7.0, -14), (-11.5, -6.2, -24.5)
    art += [(P((-56, 3.2, 9.5, 2.75), (-46, 2.0, 7.2, 2.7), (-37, .4, 4.4, 2.65), (-30, -1.6, 2.4, 2.4), (-25, -3.2, 1.9, 2.2), (*A0, 2.1)), .92),
            (P((*A0, 1.9), (-14.5, -4.6, 5.5, 1.65), (*A1, 1.45), (-8.5, -5.0, 17.5, 1.2)), 1), (P((*A0, 1.9), (-14, -4.8, 1.6, 1.75), (*A2, 1.55), (-7.6, -5.2, -4.2, 1.45), (*A3, 1.3), (-4.8, -5.2, -16.5, 1.2), (*A4, 1.05)), 1)]
    vei += [(P((-56, -8.4, -6.5, 6.0), (-46, -8.6, -5.6, 5.9), (-36, -8.0, -4.8, 5.6), (-28, -7.2, -4.4, 4.8), (*V0, 4.0)), .56),
            (P((*V0, 3.4), (-18.5, -7.2, 2, 2.6), (*V1, 2.1), (-13.2, -6.9, 15.5, 1.6)), .8), (P((*V0, 3.4), (-17, -7.6, -4.2, 2.6), (*V2, 2.1), (-10.6, -7.4, -9, 1.95), (*V3, 1.8), (-10, -6.8, -19.5, 1.65), (*V4, 1.4)), .8)]
    vei += [(P((-45, -8.6, -5.4, 1.7), (-45, -8.6, 4, 1.6), (-43.6, -7.8, 13, 1.5), (-40.5, -6.2, 21, 1.45), (-36, -4.2, 28, 1.4)), 1)]              # the one that comes down from the adrenal gland; by eye
    # the back branches, behind the funnel
    art += [(P((-37, .4, 4.4, 1.9), (-30, 2.4, 3.2, 1.8), (-23, 4.4, 2.4, 1.7), (-16, 5.4, 3.4, 1.55), (-11, 5.6, 8, 1.4), (-8, 5.6, 14, 1.15), (-5.5, 6.0, 20, .9)), 1), (P((-16, 5.4, 3.4, 1.4), (-10, 5.8, -4, 1.3), (-8.0, 5.8, -13, 1.15), (-7.5, 5.2, -22, .95)), 1)]
    vei += [(P((-28, -7.2, -4.4, 2.0), (-26.5, -3.2, -.6, 1.9), (-22.5, 3.0, -1.6, 1.8), (-15.5, 6.2, -1, 1.7), (-10.5, 6.6, 3.4, 1.55), (-7.5, 6.6, 11, 1.35), (-5, 6.6, 17, 1.0)), .9), (P((-15.5, 6.2, -1, 1.55), (-9, 6.6, -8, 1.4), (-6.5, 6.4, -17, 1.1)), .9)]
    SET = {0: (A1, V1), 1: ((-8.5, -5.0, 17.5), (-13.2, -6.9, 15.5)), 2: ((-8.5, -5.0, 17.5), (-13.2, -6.9, 15.5)), 3: (A2, V2), 4: ((-6.6, -5.2, -6.5), (-11.2, -7.4, -7.6)),
           5: ((-4.6, -5.2, -14), (-9.4, -7.0, -15)), 6: ((-6.4, -5.05, -21.5), (-10.8, -6.4, -22.5)), 7: (A4, V4)}
    # and the way each takes into its column, past the cups on either side, and how far up beside its pyramid it then lies in the cut
    WAY = {0: ([(-17.5, -3.0, 12.6)], (.5, .62, .74), [(-17.8, -4.4, 10.8)], (.5, .62, .74)),
           1: ([(-13.2, -4.8, 25.5), (-16.6, -4.2, 31.5), (-19.2, -2.6, 34.8)], (.84,), [(-12.6, -6.8, 24.5), (-15.8, -6.6, 31), (-20, -4.8, 36.6)], ()),
           2: ([(-2.0, -4.0, 25.5), (1.6, -3.0, 30.5), (5.0, -1.6, 35.6)], (.8,), [(-2.4, -5.9, 24.5), (1.8, -5.3, 29.6), (5.6, -3.6, 34.8), (9.6, 0, 39.6)], ()),
           3: ([(-4.2, -5.0, 9.4), (3.6, -2.8, 13.6)], (.62, .76), [(-3.0, -6.6, 8.6), (4.4, -3.6, 12.0)], (.62, .76)),
           4: ([(-1.2, -4.4, -6.8), (5.0, -2.0, -1.6)], (.62, .76), [(-1.5, -6.0, -8.2), (4.8, -3.2, -3.0)], (.62, .76)),
           5: ([(2.6, -2.8, -15.6)], (.62, .76), [(2.2, -4.4, -17)], (.62, .76)),
           6: ([(-3.0, -4.4, -29.5), (.2, -4.0, -34.6), (2.6, -2.6, -38.4)], (.84,), [(-4.6, -6.2, -29.5), (-1.2, -6.4, -35), (1.9, -5.2, -40.2), (5.8, -1.7, -44.4)], ()),
           7: ([(-16, -3.2, -29.4)], (.62, .74), [(-17.6, -4.4, -28)], (.62, .74))}
    row = list(dict.fromkeys(name for name, _ in ROUND))                        # veins link up freely: over every base runs an arch, from the vein of one column to that of the next
    arches = [arch(name, *beyond, 1.85, depth_at, .2) for name, *beyond in zip(row, [None] + row, row[1:] + [None])]
    forks = [None] + [line[0] for line in arches[1:]] + [None]
    for c, (k, j) in enumerate(gaps):
        a, b = (None if i is None else L[i] for i in (k, j))
        own = (a, 1) if a else (b, -1)
        other = (b, -1) if b else (a, 1)
        for kind, start, way, shares, (lobe, side), off, r, y in ((art, SET[c][0], *WAY[c][:2], own, .7, .56, -.5), (vei, SET[c][1], *WAY[c][2:], other, .9, .72, .4)):
            if not (a and b) and kind is vei:                                   # both along the same pyramid: the vein farther out
                off += 1.35
            up = beside(lobe, side, off, depth_at, y, shares)
            line = np.array([start, *way, *up])
            rad = r * np.linspace(1.6, .92, len(line))
            if kind is vei and a and b:
                line, rad = np.concatenate([line, [forks[c]]]), np.append(rad, r * .85)
            elif kind is vei:
                forks[c] = up[-1]
            else:                                                               # arteries end free: an arch over its own base, and one that crosses in front of the vein to the neighbour's
                over_own = over(lobe, side, .5, depth_at, (62, 48, 34, 20, 8), y)
                line, rad = np.concatenate([line, over_own]), np.concatenate([rad, r * np.linspace(.72, .34, 5)])
                threads['artery'].append((len(art), 5))
            kind.append((np.concatenate([line, rad[:, None]], 1), 1))
            if a and b and kind is art:
                far = over(b, -1, .5, depth_at, (58, 44, 30, 16), y)
                line = np.concatenate([[up[-1]], [(up[-1] + over_own[0]) / 2 * .5 + far[0] * .5 + [0, -1.9, 0]], far])
                threads['artery'].append((len(art), 2))
                kind.append((np.concatenate([line, (r * np.array([.8, .68, .62, .52, .42, .32]))[:, None]], 1), 1))
    for line, p, q in zip(arches, forks, forks[1:]):
        to_p, to_q = (np.linalg.norm(line - e, axis=1) for e in (p, q))
        k = np.arange(len(line))
        line = np.concatenate([[p], line[(k > to_p.argmin()) & (k < to_q.argmin()) & (to_p > 3) & (to_q > 3)], [q]])
        rad = .44 + .16 * abs(np.linspace(-1, 1, len(line))) ** 1.5
        threads['vein'].append((len(vei), 1))
        vei.append((np.concatenate([line, rad[:, None]], 1), 1))
    # behind the plane: more arches over the backs of the pyramids, seen when the tree is taken out
    for kind, r, hub in ((art, .5, ((-8, 5.6, 14), (-8, 5.8, -13), (-7.5, 5.2, -22))), (vei, .66, ((-7.5, 6.6, 11), (-9, 6.6, -8), (-6.5, 6.4, -17)))):
        for i, lobe in enumerate(L):
            for side in (-1, 1):
                if (i + side) % 2 == (kind is art):
                    continue
                off = .8 if kind is art else 1.4
                h = np.array(hub[0 if lobe.tip[2] > 5 else 1 if lobe.tip[2] > -15 else 2], float)
                back = [reach(lobe.name, lobe.tip + lobe.A * u * lobe.H, [unit(lobe.N * side * .55 + np.array([0, 1, 0]))], off, depth_at)[0] for u in (.42, .6)]
                line = np.concatenate([[h], [(h * .45 + back[0] * .55) + [0, .6, 0]], back, over(lobe, side, off, depth_at, (70, 52, 34, 16), 0, -62)])
                rad = r * np.array([1.5, 1.35, 1.2, 1.05, .9, .75, .6, .42])
                threads['artery' if kind is art else 'vein'].append((len(kind), 4))
                kind.append((np.concatenate([line, rad[:, None]], 1), 1))
    return {'artery': art, 'vein': vei}, threads


def settle(ways, room, gap=.35, rounds=300):
    """Move the middle lines of arteries and veins until no vessel runs through one of the other kind, or into what is in its way.
    ways: {kind: [(points, radii, squash)]}, evenly spaced; room: functions of points that give how much space there is, and
    the way to more of it. A move spreads softly along its vessel, so that nothing kinks; branches go along with their stem."""
    P, R, Q, ties, runs, kind_of, n = [], [], [], [], [], [], 0
    for kind in ways:
        first = n
        for i, (p, r, squash) in enumerate(ways[kind]):
            runs.append((n, n + len(p)))
            if i:                                                               # where it leaves an earlier one; the arches of the veins also end on one
                old = np.concatenate(P)[first:]
                for at, e in ((n, p[0]), (n + len(p) - 1, p[-1])):
                    d = np.linalg.norm(old - e, axis=1)
                    if at == n or d.min() < .3:
                        ties.append((at, first + int(d.argmin())))
            P.append(p); R.append(r); Q.append(np.full(len(p), float(squash))); kind_of.append(np.full(len(p), len(runs) and kind == list(ways)[0]))
            n += len(p)
    P, R, Q, one = map(np.concatenate, (P, R, Q, kind_of))
    A, B = np.flatnonzero(one), np.flatnonzero(~one)
    thick = lambda i, way: R[i] * np.sqrt(1 - (1 - Q[i] ** 2) * way[:, 1] ** 2)          # some are flattened from front to back
    inner = np.setdiff1d(np.arange(n), [k for lo, hi in runs for k in (lo, hi - 1)])
    flat = (abs(P[:, 1]) < 1.2) & (R < .9)                                      # the fine ones that lie in the cut stay in it
    move = np.zeros_like(P)
    for k in range(rounds):
        now, push = P + move, np.zeros_like(P)
        if k % 10 == 0:                                                         # the pairs that are near each other
            far = np.linalg.norm(now[A, None].astype(np.float32) - now[None, B].astype(np.float32), axis=2)
            i, j = np.nonzero(far < R[A, None] + R[None, B] + gap + 2)
            i, j = A[i], B[j]
        d = now[i] - now[j]
        far = np.linalg.norm(d, axis=1).clip(1e-3)
        d /= far[:, None]
        lack = thick(i, d) + thick(j, d) + gap - far
        for a, b, way in ((i, j, d), (j, i, -d)):                               # each gives way to the one nearest to it, the thinner one more
            most_ = np.zeros(n)
            np.maximum.at(most_, a, lack)
            m = (lack > 0) & (lack == most_[a])
            push[a[m]] = (lack * R[b] / (R[a] + R[b]))[m, None] * way[m]
        for free in room:
            space, way = free(now)
            push += (thick(np.arange(n), way) - space).clip(0)[:, None] * way
        late = k > rounds * .7
        move = move * (1 if late else .97) + (.8 if late else .6) * push
        move[flat, 1] *= .9
        for _ in range(2 if late else 14):
            move[inner] += (.2 if late else .25) * (move[inner - 1] + move[inner + 1] - 2 * move[inner])
            for lo, hi in runs:
                move[hi - 1] = move[hi - 2]
            for a, b in ties:
                move[a] = move[b]
    out, at = {}, iter(runs)
    for kind in ways:
        out[kind] = [((P + move)[slice(*next(at))], r, squash) for _, r, squash in ways[kind]]
    return out
