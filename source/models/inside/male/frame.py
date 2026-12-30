"""Where things lie: points of the whole-body map (millimetres, x to his left, -y front, z up) from section 4 of
research/inside/male/look.md, and the frame of each testis."""
import numpy as np

unit = lambda v: np.asarray(v, float) / np.linalg.norm(v, axis=-1, keepdims=True).clip(1e-12)
smooth = lambda x, a, b: (lambda t: t * t * (3 - 2 * t))(np.clip((np.asarray(x) - a) / (b - a), 0, 1))

GROUPS = PENIS, PROSTATE, TESTIS, CORD, RIGHT_SIDE, AROUND = 'Penis', 'Prostate and glands', 'Left testis', 'Left cord', 'Right side', 'Neighbors'
MIRROR = np.array([-1., 1, 1])

# ---- the testes: half of their size (side to side, front to back, end to end), middle, and tilt. How they are tilted and how much lower the left one hangs is approximate.
EGG = np.array([12.25, 14.5, 22.5])
LEFT, RIGHT = np.array([18., -152, 699]), np.array([-20., -152, 709])
BIGGER = np.array([25 / 24.5, 30 / 29, 46 / 45])                              # the right one
_up = unit([np.tan(np.radians(10)), -np.tan(np.radians(18)), 1])
_back = unit(np.array([0, 1, 0]) - _up * _up[1])
AXES = np.stack([np.cross(_back, _up), _back, _up])                          # rows: outward, back, up


def place(p, side=1):
    """Points of a testis's own frame (outward, back, up) in the body. side: 1 his left, -1 his right."""
    return (p @ AXES) + LEFT if side > 0 else (p * BIGGER @ AXES) * MIRROR + RIGHT


turned = lambda n, side=1: None if n is None else (n @ AXES if side > 0 else (n @ AXES) * MIRROR)
own = lambda p: (np.asarray(p, float) - LEFT) @ AXES.T                         # the other way, for the left one


def egg(p, grow=0.0):
    """How far a point is from the testis's surface, negative inside, and the way out there."""
    e = EGG + grow
    k0, g = np.linalg.norm(p / e, axis=-1), p / e ** 2
    k1 = np.linalg.norm(g, axis=-1).clip(1e-9)
    return (k0 - 1) * k0 / k1, g / k1[..., None]


# ---- the sperm duct on his left, from the tail of the epididymis to the base of the prostate
OUTER_RING, INNER_RING = np.array([27., -143, 807]), np.array([69., -121, 838])
DUCT = np.array([(12.2, -133.4, 690), (13, -133, 701), (17.2, -138.6, 716), (20, -143.4, 730), (20.6, -144.4, 750), (21, -144.4, 770), (22, -144.4, 788), (27, -143, 807), (41, -136, 818.5), (56, -128, 829),
                 (66.5, -119.5, 838), (66.5, -110, 846.5), (60, -97, 851.5), (50, -87, 853), (38, -80.8, 851), (26, -77.4, 849.5), (17.5, -74.8, 845.5), (12, -73.6, 838.5), (8, -73.2, 830.5), (4.7, -73.2, 823), (3.4, -73.8, 818.8), (2.65, -74.9, 815.7)], float)
# the middle of the cord round it, and the vessels' way on once the duct has left them at the inner ring
CORD_WAY = np.array([(21.4, -147.4, 729), (23.2, -148.4, 748), (24, -148.6, 768), (25.2, -148.4, 787), (30.2, -146.8, 806.5), (44.6, -139.6, 816.8), (59.4, -131.2, 827), (70, -121.6, 838), (73.2, -110, 846), (72.6, -100, 853), (70.6, -92.5, 860.5), (67.6, -88, 868)], float)
VESICLE = np.array([(3.3, -74.2, 816.5), (6.9, -72.2, 820.8), (14, -71.1, 830.2), (22, -70.3, 840.6), (30.2, -69.4, 850.2)])


def right(p):
    """What lies in the cord or the pelvis on his left, for his right side: mirrored, and drawn up with the higher testis."""
    p = np.asarray(p, float)
    w = 1 - smooth(p[..., 2], 712, 792)
    return np.stack([-p[..., 0] - 2 * w, p[..., 1], p[..., 2] + 10 * w], -1)
