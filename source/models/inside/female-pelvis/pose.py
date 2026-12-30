"""Where everything lies in the pelvis of a standing woman. The organs are those of the spread page (models/inside/female:
walls.py, plan.py), bent into the pose of research/inside/female/look.md, section 4. numpy only.

Millimetres in the body's own axes: x from the midline of the bones toward the body's left, y toward the back, z up.
`side` is 1 for the body's left, -1 for its right.
"""
import os, sys
import numpy as np

FEMALE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'female')
if FEMALE not in sys.path:
    sys.path.append(FEMALE)
import plan, walls  # noqa: E402,F401
from plan import even, sided  # noqa: E402,F401
from walls import OS, Way, curve, noise, smooth, unit  # noqa: E402

# The coordinates this page is built on (y, z), look.md, section 4. tools: parts.py prints how far the model is from each.
SEEN = {'opening of the vagina': (65, -27), 'front vault': (84, 30), 'back vault': (108, 46), 'outer opening of the neck': (98, 27), 'inner opening of the neck': (93, 51),
        'top of the uterus': (48, 74), 'neck of the bladder': (60, 6), 'opening of the urethra': (59, -28), 'bend of the rectum': (90, -2)}


def round_corner(a, b, c, r):
    """Points 2.5 mm apart from a to c, round the corner b on a circle of radius r."""
    a, b, c = (np.array(q, float) for q in (a, b, c))
    d, e = unit(b - a), unit(c - b)
    turn = np.arccos(d @ e)
    side, q = unit(e - d * (d @ e)), r * np.tan(turn / 2)
    k = np.linspace(0, turn, 40)[:, None]
    p = np.concatenate([[a], b - q * d + r * (np.sin(k) * d + (1 - np.cos(k)) * side), [c]])
    l = np.append(0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1)))
    at = np.linspace(0, l[-1], int(l[-1] / 2.5))
    return np.stack([np.interp(at, l, k) for k in p.T], 1)


# ------------------------------------------------------------------ center lines in the middle plane
LIFE = Way(round_corner((0, 98, 27), (0, 93.6, 51.6), (0, 47.3, 74.4), 17))              # uterus: outer opening, inner opening, top
LIFE.l = LIFE.l + OS                                                                     # counted as in walls.py, where the outer opening lies at 68
VAGINA = Way([(0, 65, -27), (0, 65.1, -18), (0, 66.2, -8), (0, 68.8, 2.5), (0, 73.2, 13), (0, 79.4, 20.3), (0, 86, 23.6), (0, 92, 24.3), (0, 98.4, 24.7), (0, 104.4, 26.7), (0, 108, 30.6)])       # the middle of its slit, on to where the back wall turns up behind the neck
_low = round_corner((0, 101.4, -28), (0, 85.8, 3.2), (0, 112.6, 21.2), 15)               # anal canal and the bend on the pelvic floor
_up = curve(np.concatenate([_low[[-4, -1]], [(0, 119.2, 26.6), (0, 126.4, 36), (0, 131.4, 49), (0, 130.8, 62.6), (0, 123.6, 74.6), (0, 111, 82)]]), 100)         # and up along the sacrum
RECTUM = Way(np.concatenate([_low, _up[np.linalg.norm(_up - _low[-1], axis=1).argmin() + 2::2]]))
LOW_END, HIGH_END = (136., -27.), (13., 87.)                                             # where the cut ends of the bowel lie in the picture of the middle cut (y, z): in two of its empty corners
BEND = 28.                                                                               # how far up it the bend lies
URETHRA = np.array([(0, 60.2, 9), (0, 60.8, -2), (0, 60.6, -15), (0, 59, -28.5)])
at_wall = lambda side, u, n, h: LIFE.bend(np.array([[side * u, n, OS + h]], float))[0]      # a point given beside the uterus: sideways, back, above the outer opening

# Its inner width along the slit | 17, 24, 30, 41, 45 at five levels [LUO]
VAGINA_WIDE = curve([(-9, 17), (6, 17.3), (22, 23.8), (37, 30.5), (52, 40), (64, 44.6), (92, 45)], 300)
VAULTS = np.array([(84, 30), (108, 46)], float)                                          # the roof of the vagina runs from one to the other
# The bladder in the middle plane, its outside: from its neck back and up, forward along the roof, down behind the bones and back along them
BLADDER = [(60, 3.2), (67, 7.4), (72.8, 13.6), (76.8, 21.5), (79.4, 30), (78, 37.5), (71, 42.8), (60, 47), (50, 50.3), (40, 50), (31.5, 45.8), (25, 38.5), (21.2, 29.5), (20, 21), (20.6, 14), (23.2, 8.8), (28, 5), (34, 2), (40, -.2), (46, -.8), (53, .6)]
BLADDER_WIDE = 42.                                                                       # half its width
BLADDER_MIDDLE, BLADDER_ROOM = (0, 49.7, 24.8), (42, 29.7, 25.5)                         # for the picture of its outside


def folds(x, s):
    """How far the two walls of the vagina push the slit between them back and forth, in mm: cross folds, and a long ridge on each wall beside that of the other.
    They sink away toward the vault. How high they stand is set by eye."""
    low = smooth(-s, -58, -24)
    wave = (s - .34 * abs(x) + 2.6 * noise(x, 0 * x, s, 11, 51) + 1.3 * noise(x, 0 * x, s, 4.8, 52)) / 2.4
    cross = np.sin(2 * np.pi * wave) * (.70 + .55 * noise(x, 0 * x, s, 5, 53)).clip(.12, 1) * np.exp(-(x / 10) ** 2)
    ridge = np.exp(-((x - 1.6) / 2.6) ** 2) - np.exp(-((x + 3.4) / 2.6) ** 2)
    return (.72 * cross * (.2 + .8 * low) + .75 * ridge * low) * smooth(s, 1.5, 9) * smooth(-s, -64, -48)


def straight(way, q):
    """From bent to straight, as Way.straight does it, but right as well on the outside of a bend that is tighter than the point is far: there that one loses its way."""
    q = np.asarray(q, float)
    p, t, half = way.p[1:-1], way.t[1:-1], (way.l[2] - way.l[1]) / 2
    out = []
    for part in np.array_split(q.reshape(-1, 3), max(1, q.size // 90_000)):
        i = ((part[:, None].astype(np.float32) - p[None].astype(np.float32)) ** 2).sum(-1).argmin(1)
        on = np.einsum('ij,ij->i', part - p[i], t[i])
        l = way.l[1 + i] + on.clip(np.where(i == 0, -1e3, -half), np.where(i == len(p) - 1, 1e3, half))
        at, a, b, _ = way.frame(l)
        out.append(np.stack([np.einsum('ij,ij->i', part - at, a), np.einsum('ij,ij->i', part - at, b), l], 1))
    return np.concatenate(out).reshape(q.shape)


def flat(way, y, z):
    """How far back from such a line, and how far along it, points (y, z) of the middle plane lie: the same for every x."""
    y, z = np.broadcast_arrays(np.asarray(y, float), np.asarray(z, float))
    q = straight(way, np.stack([0 * y, y, z], -1))
    return q[..., 1], q[..., 2]


# ------------------------------------------------------------------ the ovaries: upright on the side wall, attached edge forward and a little out
OVARY = np.array([50., 66, 64])


def ovary_axes(side):
    """Along the ovary (up, its upper pole leaning out), through it, and toward its attached edge."""
    a = unit(np.array([side * .42, -.08, .90]))
    c = np.array([side * .30, -.95, 0])
    c = unit(c - a * (c @ a))
    return np.stack([a, np.cross(c, a), c])


def ovary_point(side, a, b, c):
    return OVARY * [side, 1, 1] + np.array([a, b, c], float) @ ovary_axes(side)


def tube_way(side):
    """The middle line of a tube, from where it leaves the uterus: out to the lower pole of the ovary, up along its attached edge, over its top, down its free edge."""
    p = sided(side, [(29.5, 57.0, 65.0), (36.5, 53.0, 60.0), (44, 48.6, 56.6), (51.5, 45.0, 57.6), (57.0, 43.8, 64.4), (60.2, 45.4, 73.2), (61.9, 50.2, 82.6), (61.8, 58.4, 91.0), (56.2, 67.4, 94.2), (47.8, 74.4, 90.6), (42.0, 78.0, 81.6)])
    p = curve(np.concatenate([[at_wall(side, walls.CORNER_OUT[0], 0, walls.CORNER_OUT[1])], p]), 240)
    l = np.append(0, np.linalg.norm(np.diff(p, axis=0), axis=1).cumsum())
    wind = smooth(l, 34, 50) * smooth(-l, -l[-1], -l[-1] + 16)
    phase = 0 if side > 0 else 1.9
    a, c = ovary_axes(side)[[0, 2]]
    out = np.cross(np.gradient(p, axis=0), np.cross(a, c))
    p += (1.2 * wind * np.sin(l / 3.0 + phase))[:, None] * unit(out) + (1.1 * wind * np.sin(l / 4.1 + 2 * phase + 1))[:, None] * np.cross(a, c)
    way = Way(p[::6], back=(0, .3, 1))
    for i in range(1, len(way.b)):                                                       # it turns in every direction, also along any one that could serve as its back: so its frame is carried on from point to point
        way.b[i] = unit(way.b[i - 1] - (way.b[i - 1] @ way.t[i]) * way.t[i])
    way.a = np.cross(way.b, way.t)
    return way


# ------------------------------------------------------------------ cords: (x, y, z, radius) from the uterus outward
def round_ligament(side):
    """Out, then forward over the brim to the canal of the groin."""
    return np.array([(*at_wall(side, 13.5, -5.5, 57.5), 4.2), (*at_wall(side, 18.2, -10.2, 56.2), 4.0), (*at_wall(side, 23.4, -13.8, 54.6), 2.9),
                     *sided(side, [(33.5, 50.5, 52.6, 2.5), (45, 38.5, 55.5, 2.45), (57, 28.5, 61.5, 2.4), (67.5, 19.5, 67.5, 2.4), (74.5, 9.5, 69.5, 2.4), (74.5, 0.5, 65.5, 2.5), (70.5, -5, 60, 2.6)])])


def ovarian_ligament(side):
    start, end = at_wall(side, 20.5, 8.0, 53.5), ovary_point(side, -17.2, -.5, 1)
    middle = (start + end) / 2 + [0, 2.0, -.8]
    return np.array([(*start, 2.6), (*(start * .75 + end * .25 + [0, 1.4, 0]), 1.85), (*middle, 1.75), (*end, 2.6)])


def uterosacral_ligament(side):
    """From the back of the neck past the rectum toward the ligament between spine and sacrum."""
    return np.array([at_wall(side, 8.5, 9.0, 17), *sided(side, [(17.5, 111.5, 48.5), (24.5, 123.5, 48.5), (29.6, 136, 44.5), (31.5, 148, 37)])])


# ------------------------------------------------------------------ vessels and ureters
def uterine_artery(side):
    """In from the side wall at the level of the inner opening, over and in front of the ureter 20 mm beside the neck, up beside the uterus in windings."""
    level = sided(side, [(62, 82, 84), (62.8, 87.5, 73), (61.4, 92, 61.5), (55.6, 94.4, 53), (47.5, 95.2, 49.8), (39, 94.6, 49.4), (31, 93.6, 49.8), (24, 93.0, 50.2)])
    climb = curve([(18.8, .5, 26), (18.6, .8, 32), (20.8, 1, 38), (24.6, 1.4, 44.5), (28.0, 2, 50.5), (30.2, 2.8, 55.5)], 200)
    l = np.append(0, np.linalg.norm(np.diff(climb, axis=0), axis=1).cumsum())
    swing = smooth(l, 0, 3) * smooth(-l, -l[-1], -l[-1] + 4)
    phase = 2 * np.pi * l / 6.6 + (0 if side > 0 else .9)
    climb[:, 0] += 2.7 * swing * np.sin(phase)
    climb[:, 1] += 1.9 * swing * np.cos(phase * 1.0 + .5)
    return level, np.array([at_wall(side, *q) for q in climb[::4]])


def arteries(side):
    """The artery of the uterus; that of the ovary, from where the two join, along the attached edge and up to the brim; the branch to the vagina."""
    level, climb = uterine_artery(side)
    stem = np.concatenate([curve(level, 90), climb[1:]])
    ovarian = [climb[-1], *sided(side, [(36.5, 62.6, 61.0), (43.0, 57.6, 54.8)]), *(ovary_point(side, a, 0, c) for a, c in ((-9, 13.0), (0, 14.2), (9, 13.0), (17, 9.5))), *sided(side, [(60.2, 60.4, 93), (59, 60.8, 103.5), (56, 59.4, 114.5), (52, 57, 125)])]
    down = sided(side, [(28.0, 94.6, 48.6), (26.6, 98.4, 42.5), (27.4, 99, 36), (27, 96, 30), (25.4, 91, 25.4), (22.6, 85, 21.6)])
    return [even(stem, [1.6, 1.55, 1.45, 1.35, 1.25]), even(np.array(ovarian), [.8, .75, .75], side, .5), even(down, [.8, .7, .5], side, .5)]


def veins(side):
    """The main vein of the uterus, which leaves behind the ureter; the net beside the uterus, round the windings of the artery; on into the vein of
    the ovary; and one up from the vagina."""
    main = sided(side, [(25, 101.5, 45.5), (33.5, 105.6, 46.5), (44, 107, 51.4), (53.6, 105.4, 59.6), (58.4, 101, 70), (58.6, 94.5, 80.5)])
    beside = lambda rows: np.array([at_wall(side, *q) for q in rows])
    back = beside([(23, 6.8, 20), (20.5, 6.8, 28), (21.8, 7.8, 36), (25.4, 7.8, 43), (30.5, 6.8, 48.5), (36, 5, 51.5)])
    out = beside([(28.8, 2.5, 22), (27.8, 2.5, 29), (29.4, 3, 36.5), (33.4, 3, 43.5), (36, 5, 51.5)])
    front = beside([(22, -5.5, 24), (21, -6.5, 31), (23.6, -6.5, 39.5), (28.6, -5.0, 47), (33.0, -.5, 51.5), (36, 5, 51.5)])
    back, out, front = (np.concatenate([main[:1], q]) for q in (back, out, front))
    ways = [even(main, [1.9, 2.0, 2.0]), even(back, [1.25, 1.1, 1.0], side, 1.2), even(out, [1.05, .9, .8], side, 1.2), even(front, [1.0, .85, .8], side, 1.2)]
    B, O, F = (w[0] for w in ways[1:])
    link = lambda p, s, q, t, bulge: ways.append(even(np.array([p[int(s * (len(p) - 1))], (p[int(s * (len(p) - 1))] + q[int(t * (len(q) - 1))]) / 2 + np.array(bulge) * [side, 1, 1], q[int(t * (len(q) - 1))]], float), [.62, .55, .62], side, .5))
    for s, t in ((.27, .42), (.52, .47), (.66, .80), (.86, .95)):            # between the back one and the outer one
        link(B, s, O, t, (1.2, 1.6, .8))
    for s, t in ((.32, .22), (.55, .64), (.83, .78)):                        # and the outer and the front one: so the artery climbs inside
        link(O, s, F, t, (1.4, -1.4, .6))
    on = np.concatenate([B[-1:], sided(side, [(42.0, 58.0, 58.8)]), [ovary_point(side, a, b, c) for a, b, c in ((-9, side * 1.5, 14.8), (0, side * 1.5, 16.0), (9, side * 1.5, 15.2))]])
    wide = 2.5 if side > 0 else 2.2
    ways.append(even(on, [1.0, 1.15, 1.35, wide * .66], side, .8))                        # slender between tube and ovary, its full width above them
    ways.append(even(np.concatenate([ways[-1][0][-1:], [ovary_point(side, 18, side * 1.5, 12.5)], sided(side, [(62.6, 64.4, 95), (61.8, 65.2, 104.5), (59, 64, 115.5), (55.2, 61.8, 126)])]), [wide * .66, wide * .9, wide, wide]))
    ways.append(even(np.concatenate([main[:1], sided(side, [(29, 102.5, 41), (30.6, 102.4, 34.5), (29.6, 100, 27), (27.2, 95, 21), (24, 90.6, 17.6)])]), [1.0, .8, .6], side, .8))
    return ways


def ureter(side):
    """Down the side wall, under the artery 23 mm beside the neck, forward beside the front vault of the vagina, and from the side into the wall of the bladder."""
    return sided(side, [(41.5, 62, 126), (44, 70, 113), (47.4, 79.4, 101), (51.6, 86.4, 89), (54.6, 91.4, 76), (53.6, 97, 65), (47, 101.4, 57), (40.6, 101.2, 51), (36, 98, 44.6), (32, 92.6, 38.4), (28.4, 86.6, 34.4), (24.8, 80.8, 31.6), (21.4, 76.8, 29.8), (18.2, 73.8, 28.2), (15.4, 71.4, 26.6)])


# ------------------------------------------------------------------ below: clitoris, bulbs, glands
BODY = np.array([(0, 38.6, -25.0, 3.6), (0, 35.0, -25.4, 4.3), (0, 30.4, -24.8, 4.5), (0, 26.2, -23.8, 4.5), (0, 23.6, -25.2, 4.5), (0, 24.4, -29.0, 4.2), (0, 28.6, -32.8, 3.1), (0, 32.6, -35.4, 2.1)])        # from where the legs meet, forward below the bones, then sharply back to the tip
TIP = np.array([35.4, -37.2])                # its middle (y, z): 24 from the opening of the urethra


LEG_WIDE = ([0, .12, .35, .62, .85, 1], [3.6, 4.6, 4.8, 4.5, 3.7, 2.7])                   # half its width, by how far along it


def leg(side):
    """Its middle line, with half its thickness: relatively flat and blunt."""
    return sided(side, [(1.6, 38.6, -22.6, 3.5), (4.6, 37.2, -22.6, 3.5), (11, 36, -25.0, 3.2), (21, 46.4, -29.4, 2.8), (32, 58, -34.4, 2.3), (39.2, 65.4, -39.8, 1.3)])


def bulb(side):
    return sided(side, [(1.8, 40.4, -30.6, 1.4), (4.6, 44.6, -31, 1.9), (9.2, 48.8, -31, 3.0), (14.4, 53.6, -30.2, 4.3), (18.2, 60, -28.8, 5.6), (19.6, 67.4, -27.4, 6.2), (17.8, 74, -25.6, 6.2)])


def gland(side):
    """Its middle, and the course of its duct to the opening of the vagina."""
    return sided(side, [(12.4, 81, -24.2)])[0], sided(side, [(12.2, 79.4, -24.8), (11.8, 76.2, -25.4), (11.2, 72.8, -25.8), (10.8, 70.0, -26.4), (10.0, 68.0, -27.2)])


def nerve(side):
    """From behind along the inner side of the bone and of the leg, below the joint of the bones to the top of the body, on that, a little to its own side, to the tip."""
    return sided(side, [(40, 79, -34), (35, 71, -33), (27, 61.5, -28), (17.5, 51.5, -23.5), (9.5, 43.5, -22), (4.5, 39, -21), (3.0, 33, -19.6), (2.4, 27.5, -18.6), (2.0, 22.8, -17.8), (2.0, 17.4, -21), (2.0, 17.6, -27), (1.8, 21.8, -32), (1.6, 28.4, -36.4)])


# ------------------------------------------------------------------ the clear skin: how high it lies where no organ carries it, by (distance from the middle, y): z
FLOOR = np.array([(0, 10, 73), (30, 10, 71), (58, 13, 72), (0, 19, 50), (24, 19, 50), (0, 30, 43), (24, 30, 43), (45, 24, 53), (60, 26, 61), (0, 46, 44), (28, 46, 45), (45, 38.5, 51), (57, 40, 54), (62, 52, 55),
                  (0, 62, 45.5), (0, 70, 48.5), (0, 78, 54), (15, 80, 48), (28, 78, 43), (44, 74, 42), (61, 74, 50), (16, 97, 47), (26, 97, 52), (38, 97, 54), (48, 97, 60), (55, 95, 70), (60, 90, 80),
                  (0, 114, 26), (12, 114, 28), (29, 114, 49), (40, 112, 54), (50, 110, 63), (58, 106, 76), (0, 128, 40), (18, 127, 41), (30, 128, 49), (42, 130, 59), (54, 126, 74), (24, 146, 66), (45, 146, 78), (0, 150, 78)], float)
TILE = 64.                                                                               # mm: so large is the picture of its small vessels, which goes on at its edges


def sheet_edges(side):
    """The edges of the broad ligament: along the side of the uterus from its corner down, and along its foot, from the neck out and forward up the side wall."""
    by_wall = np.array([at_wall(side, u, 1, h) for u, h in ((23, 61), (21, 55), (17.5, 47), (13.6, 39), (11, 31), (10.4, 24), (11.4, 17))])
    foot = sided(side, [(24, 93.5, 42.6), (38, 92.5, 45), (51, 90.5, 48.5), (60, 82, 50.5), (63.6, 70, 51.5), (64.6, 60, 56), (64.6, 55, 66), (64, 53.6, 77), (63, 57, 89)])
    return by_wall, np.concatenate([by_wall[-1:], foot])
