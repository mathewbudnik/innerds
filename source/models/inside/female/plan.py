"""Where everything lies around the uterus: courses, places and sizes, in millimetres in the body's own axes: x from the
midline of the bones toward the body's left, y toward the back, z up. `side` is 1 for the body's left, -1 for its right.
The uterus, its neck, the vagina and the tubes are walls along a center line: walls.py. numpy only.
"""
import numpy as np
from walls import CORNER_OUT, OS, STANDING, Way, curve, noise, smooth, unit

# Every size: what this model has | what was measured (codes: research/inside/female/look.md, section 7)
#   fringe                          15 fingers of 11 to 17, inside them 13 and 9 shorter ones, one of 19 | 10 to 15 [P 1997]; count and the long one by eye, P fig. 1696
#   ovary                           36 x 20 x 18, 6 to 7 mL | 36 x 18 x 12 [P 1985]; 6.1 mL at 30 to 39 [PAV]
#   its white skin; its outer zone  1; 2.5         | about 1 (asseler, by eye); 2 to 3 [P 1987]
#   follicles in one ovary          12 of 2.6 to 9 | 13 and 14 of 2 to 10 at 18 to 22 years [WARP]
#   yellow body; its wall           16; 3          | 14.0 +- 1.5 [SON], 15 to 20 [P 1991]; 3 or more [NAK]
#   clitoris: tip, body, legs       6 x 5, 27 x 9, 50 x 9 | 6.4 x 5.1, 25.5 x 9.0, 52.4 x 8.7 [LONG]; 8 x 4, 29 x 9, 50 x 9 [JACK]
#   bulbs                           50 long, 13 wide behind, 3 in front | 52.0 x 10.3 [LONG]; 30 to 40, 10 to 15 at the broad end [P 2025]; 3 is a guess
#   vestibular glands; duct         6; 20 x 1      | 5 [SP-B], 10 to 15 [P 2026]; 20 [G 1266]; its width is a guess
#   ligament of the ovary           26 x 3.5       | 22 and 23 [LIG]; 3 to 4 [P 1987]
#   round ligament                  109 x 5        | 100 to 120 [G 1261, SP-R]; 5 [P 2005]
#   broad ligament                  1 thick        | by eye
#   suspensory ligament             8 wide         | by eye (fukui)
#   uterosacral ligament            67, a band 17 wide thinning to 7, 5 thick | 120 to 140 [VU]; 5 to 20 near the neck, 5 further back
#   cardinal ligament               62, 27 high, 12 thick | 100, in stretches of 21, 34 and 46 from neck to side wall [X34]; 18 to 20 thick [X33]: shorter and thinner here, the page says so
#   ureter                          4.6 wide, 21 beside the neck | 4 to 5 [P 1895, in research/inside/kidney/look.md]; 23 [X37]
#   nerves of the clitoris          3, thinning to 1 | the same [X43]
#   uterine artery                  3.2, then 2.5  | 3.2 at its start [UA]; bore 2.0 [DON]
#   vein of the ovary               5.0 left, 4.4 right | the same [OV]
#   artery of the ovary; uterine veins    1.5; 4, net 1 to 2 | guesses, no width found
#   urethra                         34 x 11        | 34.1 +- 3.5 [LI26]; 8.4 to 11.5 [UR3]
#   gap in the pelvic floor         58 x 33, 12 square cm, sheet 4, sling 7 | 50 [LI26], 33 [ALT], 11 square cm (F55 on the page); 4.5 to 6.5, 6 to 9.5 [DOW]
LINE = Way(STANDING)
at_wall = lambda side, u, n, h: LINE.bend(np.array([[side * u, n, OS + h]], float))[0]      # a point given beside the uterus: sideways, back, above the outer opening
sided = lambda side, points: np.array(points, float) * ([side, 1, 1] if len(points[0]) == 3 else [side, 1, 1, 1])


def tube_way(side):
    """The middle line of a tube, from where it leaves the uterus: 35 mm nearly straight, then winding, up and over the ovary."""
    p = sided(side, [(33, 55.6, 102.1), (45.5, 55.8, 104.4), (57.5, 56.5, 109.5), (68, 57.3, 118.8), (79, 57.8, 126.6), (90.5, 58, 126.2), (98.5, 59.3, 118.6), (100.8, 61.6, 108.4), (99.6, 64.6, 99.6)])
    p = curve(np.concatenate([[at_wall(side, CORNER_OUT[0], 0, CORNER_OUT[1])], p]), 240)
    l = np.append(0, np.linalg.norm(np.diff(p, axis=0), axis=1).cumsum())
    wind = smooth(l, 36, 52) * smooth(-l, -l[-1], -l[-1] + 16)
    phase = 0 if side > 0 else 1.9
    p[:, 2] += 1.5 * wind * np.sin(l / 3.0 + phase)
    p[:, 1] += 1.2 * wind * np.sin(l / 4.1 + 2 * phase + 1)
    return Way(p[::6])


# ------------------------------------------------------------------ the ovaries, on the back of the sheet
OVARY = np.array([61., 70.2, 90.3])
HALF_OVARY = np.array([18., 8, 10])          # along it, through it, from its attached to its free edge


def egg(x, y, z):
    """The plain form of an ovary in its own axes, below 0 inside. Follicles and yellow body bring it to its full size."""
    return (np.sqrt((x / 17.8) ** 2 + (y / 7.7) ** 2 + (z / 9.7) ** 2) - 1) * 8.6


attached_edge = lambda x: 9.7 * np.sqrt(1 - (x / 17.8) ** 2)


def ovary_axes(side):
    """Along the ovary (outward), through it, and toward its attached edge, which looks up and forward, to the sheet."""
    a = unit(np.array([side * .98, .05, .17]))
    c = np.array([0, -.70, .714])
    c = unit(c - a * (c @ a))
    return np.stack([a, np.cross(c, a), c])


def ovary_place(side):
    return OVARY * [side, 1, 1], ovary_axes(side)


def ovary_point(side, a, b, c):
    o, axes = ovary_place(side)
    return o + np.array([a, b, c], float) @ axes


# (along, through, toward the attached edge, width) of each follicle; the left ovary also holds the yellow body
FOLLICLES = [(-4.6, .2, -4.2, 9), (-12.2, -.3, -.6, 7.2), (-5.6, .5, 5.0, 5.4), (-11.2, .2, 5.0, 3.4), (-15.6, .3, 3.4, 2.6), (-10.6, .2, -6.2, 3.4), (3.0, .2, -8.0, 2.8),
             (-1.5, -5.6, 1.0, 5), (-9.5, 5.0, 1.5, 4.4), (-2.4, 6.0, -.6, 4), (-8.0, -5.2, -1.0, 3.2), (15.6, 2.6, -1.4, 3)]
YELLOW = (8.2, .3, -.6)                      # the middle of the yellow body
YELLOW_WIDE, YELLOW_WALL = 16., 3.


def sac(x, y, z, c, wide, seed):
    """The distance from a follicle round the point c: none of them is quite round."""
    g = np.random.default_rng(700 + seed)
    way, long = unit(g.normal(size=3) * [1, .3, 1]), g.uniform(.05, .17)
    d = [q - k for q, k in zip((x, y, z), c)]
    t = sum(q * k for q, k in zip(d, way))
    far = np.sqrt((sum(q * q for q in d) - t * t).clip(0) / (1 - long / 2) ** 2 + (t / (1 + long)) ** 2)
    return far - wide / 2 + .035 * wide * noise(x, y, z, .55 * wide, 720 + seed)


def folded(x, z):
    """The yellow body as the cut shows it, in the ovary's own axes: how deep a point lies below its outer edge, and below the inner edge of its
    band. The band is thrown into folds: round lobes outside, with creases between them, and a wavy edge inside."""
    p, q = x - YELLOW[0], z - YELLOW[2]
    turn, far = np.arctan2(q, p), np.hypot(p, q)
    round_ = lambda size, seed: noise(5 * np.cos(turn), 0 * turn, 5 * np.sin(turn), size, seed)      # random, but the same after a full turn
    lobe = abs(np.sin(5.5 * turn + 2.4 * round_(4, 731) + .9 * round_(1.8, 735))) ** .55
    outer = YELLOW_WIDE / 2 + .15 - (.80 + .65 * round_(2.4, 732)) * (1 - lobe)
    inner = YELLOW_WIDE / 2 - YELLOW_WALL + .2 + 1.0 * round_(1.9, 733) + .5 * round_(.9, 734) - .5 * lobe
    return outer - far, inner - far, lobe
SCAR = (-1.2, 0, 1.6)                        # an old one, pale


# ------------------------------------------------------------------ cords: (x, y, z, radius) from the uterus outward
def round_ligament(side):
    return np.array([(*at_wall(side, 13.5, -5.5, 57.5), 4.2), (*at_wall(side, 18.2, -10.2, 56.2), 4.0), (*at_wall(side, 23.4, -13.8, 54.6), 2.9), *sided(side, [(33, 44.6, 89.5, 2.5), (46, 40.5, 88.6, 2.45), (60, 34.5, 90.3, 2.4), (71, 26.8, 89.9, 2.4), (78, 17.5, 85, 2.4), (79, 8.5, 77.5, 2.4), (75.5, 2.5, 70, 2.5), (70.5, -.5, 64, 2.6)])])


def ovarian_ligament(side):
    end = ovary_point(side, -17.2, -.5, 1)
    start = at_wall(side, 20.5, 9.0, 56)
    middle = (start + end) / 2 + [0, 1.0, .8]
    return np.array([(*start, 2.6), (*(start * .75 + end * .25 + [0, .8, .6]), 1.85), (*middle, 1.75), (*end, 2.6)])


def uterosacral_ligament(side):
    return np.array([at_wall(side, 8.5, 9.5, 18), *sided(side, [(15.5, 92, 57.5), (23, 108, 55.5), (30, 124, 51.5), (35, 139, 46)])])


# ------------------------------------------------------------------ vessels and ureters
def uterine_artery(side):
    """In from the side wall, in front of the ureter 20 mm beside the neck, then up beside the uterus in tight windings."""
    level = sided(side, [(70, 84, 64.3), (61.5, 80.2, 61.7), (51, 76.5, 60.8), (40, 73.4, 62), (32.5, 71.2, 64.1), (25.5, 69.8, 65.9), (21.2, 68.6, 68.3)])
    climb = curve([(18.8, .5, 26), (18.6, .8, 32), (20.8, 1, 38), (24.6, 1.4, 44.5), (28.0, 2, 50.5), (30.2, 2.8, 55.5)], 200)
    l = np.append(0, np.linalg.norm(np.diff(climb, axis=0), axis=1).cumsum())
    swing = smooth(l, 0, 3) * smooth(-l, -l[-1], -l[-1] + 4)
    phase = 2 * np.pi * l / 6.6 + (0 if side > 0 else .9)
    climb[:, 0] += 2.7 * swing * np.sin(phase)
    climb[:, 1] += 1.9 * swing * np.cos(phase * 1.0 + .5)
    return level, np.array([at_wall(side, *q) for q in climb[::4]])


def even(points, radii, side=0, wavy=0.):
    """A vessel's middle line with a point every .8 mm, and its radius at each. `wavy` lets it wander by so many mm."""
    p = curve(points, max(8, int(np.linalg.norm(np.diff(points, axis=0), axis=1).sum() / .8)))
    t = np.linspace(0, 1, len(p))
    if wavy:
        seed = int(abs(p[0] * 7).sum()) + 300 + side
        p += wavy * np.sin(np.pi * t)[:, None] ** .5 * np.stack([noise(*p.T, 5.5, seed + k) for k in range(3)], 1)
    return p, np.interp(t, np.linspace(0, 1, len(radii)), radii)


def arteries(side):
    """The artery of the uterus; that of the ovary, from where the two join; the branch to the vagina, behind the ureter."""
    level, climb = uterine_artery(side)
    stem = np.concatenate([curve(level, 90), climb[1:]])
    ovarian = [climb[-1], *sided(side, [(37.5, 62.8, 93.6), (46, 60.8, 96), (56, 60.2, 99.3), (67, 61.6, 102.3), (78, 65.8, 104.1), (87.5, 71.6, 106), (97, 75.6, 110.7), (108, 77.6, 118.1), (118, 78.4, 124)])]
    down = sided(side, [(26.2, 70.2, 65.7), (26.4, 74, 59.5), (28.6, 77.2, 51.5), (29.4, 77.4, 43.5), (28.2, 76.2, 36), (25.8, 75, 29.5), (22.8, 74, 23.5)])
    return [even(stem, [1.6, 1.55, 1.45, 1.35, 1.25]), even(np.array(ovarian), [.8, .75, .75], side, .5), even(down, [.8, .7, .5], side, .5)]


def veins(side):
    """The main vein of the uterus, which leaves behind the ureter; the net beside the uterus, round the windings of the artery; on into the
    vein of the ovary; and one up from the vagina."""
    main = sided(side, [(25.5, 76.6, 62.5), (33, 82.6, 57.9), (45, 86, 55.9), (58, 88.6, 58), (69.5, 91.5, 61.8)])
    beside = lambda rows: np.array([at_wall(side, *q) for q in rows])
    back = beside([(23, 6.8, 17), (20.5, 6.8, 28), (21.8, 7.8, 36), (25.4, 7.8, 43), (30.5, 6.8, 48.5), (37, 5, 51.5)])
    out = beside([(28.8, 2.5, 21), (27.8, 2.5, 29), (29.4, 3, 36.5), (33.4, 3, 43.5), (37, 5, 51.5)])
    front = beside([(22, -5.5, 22), (21, -6.5, 31), (23.6, -6.5, 39.5), (28.6, -5.0, 47), (33.4, -.5, 51.5), (37, 5, 51.5)])
    back, out, front = (np.concatenate([main[:1], q]) for q in (back, out, front))
    ways = [even(main, [1.9, 2.0, 2.0]), even(back, [1.25, 1.1, 1.0], side, 1.2), even(out, [1.05, .9, .8], side, 1.2), even(front, [1.0, .85, .8], side, 1.2)]
    B, O, F = (w[0] for w in ways[1:])
    link = lambda p, s, q, t, bulge: ways.append(even(np.array([p[int(s * (len(p) - 1))], (p[int(s * (len(p) - 1))] + q[int(t * (len(q) - 1))]) / 2 + np.array(bulge) * [side, 1, 1], q[int(t * (len(q) - 1))]], float), [.62, .55, .62], side, .5))
    for s, t in ((.27, .42), (.52, .47), (.66, .80), (.86, .95)):            # between the back one and the outer one
        link(B, s, O, t, (1.2, 1.6, .8))
    for s, t in ((.32, .22), (.55, .64), (.83, .78)):                        # and the outer and the front one: so the artery climbs inside
        link(O, s, F, t, (1.4, -1.4, .6))
    on = np.concatenate([B[-1:], sided(side, [(45.5, 62.4, 91.2), (54.5, 60.4, 93.5), (63, 60.2, 96.8), (70.5, 62.6, 100.4)])])
    wide = 2.5 if side > 0 else 2.2
    ways.append(even(on, [1.1, 1.25, 1.5, wide * .8], side, .8))
    ways.append(even(np.concatenate([ways[-1][0][-1:], sided(side, [(79.5, 69.0, 102.1), (88, 75, 102.9), (97, 79, 107.1), (108, 81, 114.3), (118, 82.4, 120.5)])]), [wide * .8, wide, wide, wide]))
    ways.append(even(np.concatenate([main[:1], sided(side, [(28.4, 80, 54.5), (31, 80.6, 45.5), (30, 79.4, 37), (27.2, 77.8, 30), (23.8, 76.6, 24)])]), [1.0, .8, .6], side, .8))
    return ways


def ureter(side):
    return sided(side, [(52, 81, 125), (56.5, 83.5, 111), (58.5, 86.6, 96), (57, 87.5, 84), (52, 86.5, 73.5), (44, 82.7, 65.6), (33, 77.6, 61.1), (29.5, 71, 53.5), (28.6, 62.5, 44.5), (26, 57.2, 37), (21, 55.2, 31.5), (16.5, 54, 28), (12.8, 52.5, 25.5)])


# ------------------------------------------------------------------ below: urethra, clitoris, bulbs, glands
URETHRA = np.array([(0, 58.4, 9), (0, 57.0, 0), (0, 55.0, -13), (0, 53.4, -28)])
BODY = np.array([(0, 40.0, -27.4, 3.6), (0, 36.0, -27.0, 4.3), (0, 30.4, -25.2, 4.5), (0, 25.4, -23.4, 4.5), (0, 22.6, -24.8, 4.5), (0, 23.4, -28.8, 4.2), (0, 26.8, -32.8, 3.1), (0, 29.2, -35.0, 2.1)])        # from where the legs meet, forward and up below the bones, then sharply down to the tip
TIP = np.array([31.0, -37.4])                # its middle (y, z)


def leg(side):
    return sided(side, [(1.6, 39.4, -26.4, 3.6), (6, 38.4, -27, 4.3), (12, 39, -28.4, 4.5), (22, 47.6, -32, 4.4), (32, 58, -36.6, 3.7), (39.5, 66.4, -42, 2.0)])


def bulb(side):
    return sided(side, [(1.8, 37.8, -33.2, 1.4), (4.2, 42.6, -33, 1.9), (8.4, 47.4, -32.4, 3.0), (13.4, 52.2, -31.2, 4.3), (18.2, 58.8, -29.6, 5.7), (19.9, 66, -28, 6.4), (18, 72.6, -26, 6.4)])


def gland(side):
    """Its middle, and the course of its duct to the opening of the vagina."""
    return sided(side, [(12.2, 80, -24.6)])[0], sided(side, [(12.2, 78.4, -26.2), (12.8, 74.4, -30), (11, 69.8, -31.8), (7.6, 67, -30.6), (4.8, 66.4, -27.6)])


def nerve(side):
    """From behind along the leg, then on top of the body, a little to its own side, to the tip."""
    return sided(side, [(44.5, 74.5, -42), (39.6, 64.6, -37.4), (31.5, 55.6, -31.4), (21.5, 45, -26.6), (12.4, 35.8, -23.6), (6.8, 33.4, -22.6), (3.0, 29.0, -20.4), (2.0, 23.6, -18.6), (2.0, 18.4, -21.4), (2.0, 18.4, -27.4), (1.8, 21.8, -32.8), (1.6, 26.4, -36.2)])
