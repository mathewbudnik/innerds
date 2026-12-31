"""The liver's plan: lines and widths of the large tubes, and the borders between the segments. All in mm, in the axes of the body map
(+X the body's left, -Y front, +Z up). Lines read off BodyParts3D's own shapes, moved and widened as research/inside/liver/look.md
sections 2 to 4 say; (x, y, z, half width).
"""
import numpy as np

unit = lambda a: a / np.linalg.norm(a, axis=-1, keepdims=True).clip(1e-9)

LINES = {  # name: (tree, name of the line it leaves or None, points)
    'portal trunk': ('portal', None, [(-7.5, -136, 1058, 6), (-10, -134.8, 1066, 6), (-12.4, -133.9, 1076, 6), (-13.8, -133.8, 1085, 6), (-14.6, -136, 1094, 6), (-16.2, -139, 1102.5, 6), (-18, -141.2, 1110.5, 5.9)]),
    'portal right': ('portal', 'portal trunk', [(-24, -141.6, 1112.6, 5.1), (-31, -141.6, 1113.2, 5.0)]),
    'portal left': ('portal', 'portal trunk', [(-17, -145.5, 1114, 4.7), (-13.2, -149.8, 1118.5, 4.5), (-8.5, -152.6, 1122.5, 4.5), (-3, -154.6, 1127, 4.5), (2, -156.4, 1131.5, 4.4), (5, -158, 1135.5, 4.2)]),
    'artery trunk': ('artery', None, [(16, -132, 1083, 2.75), (8, -135.5, 1080.5, 2.75), (0, -139.5, 1078.8, 2.75), (-6, -142, 1080, 2.6), (-9, -142.4, 1085, 2.05), (-10, -144.5, 1092, 2.05), (-12.5, -147.6, 1098.5, 2.05), (-14.5, -149.8, 1102.5, 2.05)]),
    'artery right': ('artery', 'artery trunk', [(-19, -147.9, 1104.4, 1.9), (-24, -147.6, 1106.4, 1.9), (-31, -148.2, 1107.8, 1.85)]),
    'artery left': ('artery', 'artery trunk', [(-14.2, -154, 1108.5, 1.8), (-10.5, -157.6, 1115, 1.8), (-5, -159.6, 1120.5, 1.75), (.5, -161, 1126, 1.7), (5, -163, 1131.5, 1.6)]),
    'duct trunk': ('duct', None, [(-42, -119, 1021, 2.5), (-36, -117, 1026.5, 2.5), (-31.2, -115.4, 1033.5, 2.5), (-28.9, -114, 1040, 2.5), (-28, -113.2, 1047, 2.5), (-28, -114, 1054.6, 2.5), (-27.6, -117.5, 1061.5, 2.5), (-26.3, -124, 1068, 2.5),
                                  (-24.2, -131, 1074, 2.5), (-21.8, -137.8, 1079.5, 2.5), (-20, -142.4, 1085, 2.5), (-20, -145.8, 1092, 2.5), (-21.3, -149.8, 1098.5, 2.45), (-22.4, -152, 1103, 2.4)]),
    'duct right': ('duct', 'duct trunk', [(-27, -151.2, 1108, 1.85), (-32.5, -149.6, 1113.5, 1.85)]),
    'duct left': ('duct', 'duct trunk', [(-18.5, -156, 1105.8, 1.85), (-13, -158.8, 1109, 1.85), (-7.5, -157.4, 1112.4, 1.85), (-2, -153.8, 1117, 1.8), (3.5, -150.8, 1123, 1.7), (8, -150.8, 1129.5, 1.6)]),
    'artery cystic': ('artery', 'artery right', [(-25.6, -149.6, 1101, .8), (-27.4, -148.6, 1096, .8), (-30, -147, 1092.4, .8), (-33, -145.8, 1090, .8), (-36, -144.4, 1087.7, .75)]),
    'duct stub': ('duct', 'duct trunk', [(-28.4, -127.6, 1069.6, 2.25), (-29.2, -130.4, 1071.2, 2.25)]),    # where the cystic duct joins, 60 mm above the lower end
    'cava': ('cava', None, [(-12.4, -114.5, 1072, 10), (-14, -114.6, 1096, 10.2), (-15, -114.6, 1120, 10.4), (-15.2, -114.4, 1145, 10.8), (-15.4, -114.8, 1160, 11.6), (-15, -115, 1172, 11), (-13.7, -114.4, 1190, 10.4)]),
    'vein right': ('vein', None, [(-19.5, -112.5, 1156.5, 7.5), (-27, -108.5, 1155.6, 6.9), (-35.8, -103, 1153, 5.2), (-45.5, -103, 1148.3, 4.6), (-52.6, -103.9, 1144.5, 4.5), (-60.4, -106.8, 1139.2, 4.4), (-66.5, -111.5, 1130.5, 4.2), (-69.5, -117.2, 1120.5, 3.9),
                                  (-74.3, -122, 1114, 3.6), (-78.8, -127.6, 1109.5, 3.3), (-82.5, -134.5, 1105.5, 3.0), (-85.6, -142.5, 1101.8, 2.6), (-87.5, -150, 1098, 2.1)]),
    'vein right upper': ('vein', 'vein right', [(-41, -94.5, 1157.3, 3.9), (-47.8, -89.5, 1159.6, 3.7), (-55, -88.2, 1161.5, 3.4), (-63.1, -88.8, 1162, 3.1), (-71.7, -90, 1160.5, 2.8), (-79.5, -91.5, 1157.5, 2.5), (-86.5, -94, 1152.5, 2.1)]),
    'vein mouth': ('vein', None, [(-11, -116.5, 1161.6, 6.7), (-9.4, -126.2, 1160.8, 6.0)]),
    'vein middle': ('vein', 'vein mouth', [(-16, -130.6, 1160, 4.6), (-23, -135.2, 1158.3, 4.5), (-29, -141, 1155, 4.5), (-33, -147, 1151, 4.3), (-36.5, -154, 1147, 3.8), (-38, -161, 1142.5, 3.5), (-39.5, -168, 1135.5, 3.2), (-42, -174.5, 1127.5, 2.9), (-44.7, -179, 1119, 2.5), (-46.6, -181.5, 1110, 2.1)]),
    'vein middle left': ('vein', 'vein middle', [(-28.5, -152.5, 1149.5, 3.3), (-22.5, -159, 1147, 3.1), (-18.5, -166.5, 1142.5, 2.8), (-17, -174, 1136.5, 2.4), (-15.5, -180, 1130, 2.0)]),
    'vein left': ('vein', 'vein mouth', [(-3, -130, 1158.2, 4.6), (5, -132.5, 1155, 4.5), (12, -137.5, 1151.5, 4.4)]),
}
JOINS = {'portal right': -1, 'portal left': -1, 'artery right': -1, 'artery left': -1, 'duct right': -1, 'duct left': -1, 'artery cystic': 1, 'duct stub': 7, 'vein right upper': 2, 'vein middle': -1, 'vein left': -1, 'vein middle left': 3}      # at which point of that line it leaves
CYSTIC = [(-31.9, -143, 1086.4, 2.5), (-29.7, -143.6, 1084.1, 2.25), (-28.9, -141.6, 1080.4, 2.25), (-29.4, -137.8, 1076.2, 2.25), (-29.8, -132.8, 1072.6, 2.25), (-29.2, -130.4, 1071.2, 2.25)]      # the cystic duct, from the neck of the gallbladder to that stub
LEFT_VEIN_END, LEFT_VEIN_HALF = (66, -163, 1140), 1.6                         # the left vein goes on in the border between 2 and 3 toward here, by rule

BORDERS = {  # name: (point, normal); look.md section 4. Above 0 is the side the normal shows
    'main': ((-39, -161, 1127), (.97, -.22, -.10)), 'right': ((-67, -117, 1121), (.41, -.78, .47)), 'left': ((5, -161, 1136), (np.cos(np.radians(7)), -np.sin(np.radians(7)), 0)),
    '8/5': ((-60, -160, 1112), (0, 0, 1)), '7/6': ((-75, -85, 1102), (0, 0, 1)), '4a/4b': ((-20, -165, 1120), (0, 0, 1)), '2/3': ((31, -165, 1140), (.250, .933, .259)),
}
WAVE = {'main': 1.4, 'right': 1.8, 'left': 1.2, '8/5': 2.6, '7/6': 2.6, '4a/4b': 2., '2/3': 1.4}      # how far each border sways by itself, mm
PIECES = ['', 'caudate-lobe', 'segment-2', 'segment-3', 'segment-4a', 'segment-4b', 'segment-5', 'segment-6', 'segment-7', 'segment-8']      # the number each has in the grids

FALCIFORM = [(0, -191, 1093), (1, -197, 1136), (3, -189, 1157), (9, -148, 1171), (11, -126, 1165)]
UPPER_LEAF = [(11, -126, 1165), (-13, -129, 1173), (-38, -75, 1169), (-58, -51, 1149), (-84, -50, 1126), (-100, -70, 1108)]
LOWER_LEAF = [(-23, -98, 1113), (-31, -84, 1112), (-55, -46, 1100), (-91, -56, 1104), (-100, -70, 1108)]
RIGHT_TIP = [(-100, -70, 1108), (-104, -78, 1107.6), (-108, -86, 1107)]      # short: a longer one stood out of the outline as a thorn from the front
LEFT_TIP = [(11, -125, 1165), (31, -100, 1156), (63, -114, 1163)]
ROUND = [(0, -191, 1091), (3, -168, 1104), (6, -139, 1108)]
VENOSUM = [(8, -125, 1121), (11, -119, 1142), (-4, -120, 1158)]


def curve(p, every=1.):
    """A smooth line through points (any columns), a point about every so many mm."""
    p = np.asarray(p, float)
    p = p[np.r_[True, np.linalg.norm(np.diff(p[:, :3], axis=0), axis=1) > .05]]
    if len(p) < 3:
        n = max(int(np.linalg.norm(p[-1, :3] - p[0, :3]) / every), 1)
        return p[0] + (p[-1] - p[0]) * np.linspace(0, 1, n + 1)[:, None]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p[:, :3], axis=0), axis=1) ** .5)]      # centripetal: no loops
    d = np.gradient(p, s, axis=0, edge_order=2)
    out = []
    for i in range(len(p) - 1):
        h = s[i + 1] - s[i]
        n = max(int(round(np.linalg.norm(p[i + 1, :3] - p[i, :3]) / every)), 1)
        t = np.arange(n)[:, None] / n
        out.append((1 + 2 * t) * (1 - t) ** 2 * p[i] + t * (1 - t) ** 2 * h * d[i] + t * t * (3 - 2 * t) * p[i + 1] + t * t * (t - 1) * h * d[i + 1])
    return np.concatenate([*out, p[-1:]])


def noise(p, size, seed):
    """Soft noise in space, about -1 to 1, that wanders over `size` mm."""
    q = np.asarray(p, float) / size + seed * 7.31
    i = np.floor(q).astype(np.int64)
    t = q - i
    t = t * t * t * (t * (t * 6 - 15) + 10)

    def at(c):
        k = (c[..., 0] * 374761393 + c[..., 1] * 668265263 + c[..., 2] * 2147483647 + seed * 1274126177) & 0xffffffff
        k = ((k ^ (k >> 13)) * 1274126177) & 0xffffffff
        return ((k ^ (k >> 16)) & 0xffff) / 32767.5 - 1
    out = 0
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                w = (t[..., 0] if a else 1 - t[..., 0]) * (t[..., 1] if b else 1 - t[..., 1]) * (t[..., 2] if c else 1 - t[..., 2])
                out = out + w * at(i + np.array([a, b, c]))
    return out * 1.6
