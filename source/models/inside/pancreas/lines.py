"""Step 2: the middle lines of all ducts and vessels, with their real widths (research/inside/pancreas/look.md, section 2), pushed apart until nothing
runs through anything else. The points follow BodyParts3D (source.py reads them), but for what its note 3 calls wrong: the winding splenic artery,
the end of the bile duct and of the pancreatic duct, the front vein that ended in the air. Writes tmp/lines.npz. Lengths in mm, body axes."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from mesh import TMP, ease, noise, run, unit

MAJOR, MINOR = (1023., -20.), (1043., 10.)                                   # the papillae: height, and the turn round the bowel (0 faces the gland, 90 the front)
# name: (part, points, widths along it (mm), hangs on, at its start / at its end)
WAYS = {
    'portal': ('portal-vein', [(-10, -121.5, 1059), (-11.5, -122, 1066), (-14, -125, 1076), (-17, -130, 1086), (-19, -136, 1096), (-20, -139, 1103)], [11, 11.5, 11.5]),
    'mesenteric vein': ('superior-mesenteric-vein', [(-10, -121.5, 1059), (-10, -124, 1050), (-10, -128, 1040), (-12, -137, 1029), (-14, -145, 1019), (-15.5, -150.5, 1010), (-15.5, -153, 1003)], [9, 8.4, 8.2, 8.2]),
    'splenic vein': ('splenic-vein', [(-10, -121.5, 1059), (0, -120.5, 1060.5), (12, -117.5, 1062.5), (28, -109, 1066), (44, -101, 1070), (58, -96.5, 1074), (72, -94.5, 1078), (86, -91, 1081), (97, -87, 1082)], [7, 6.6, 6.6, 6, 5]),
    'splenic vein 2': ('splenic-vein', [(86, -91, 1081), (92, -92, 1085), (98, -92, 1089)], [3.6, 3.2]),
    'splenic vein 3': ('splenic-vein', [(80, -92.7, 1079.5), (88, -89, 1075), (96, -86, 1072)], [3.2, 2.8]),
    'inferior mesenteric vein': ('splenic-vein', [(24, -111, 1065), (24.5, -110.5, 1057), (25, -113.5, 1048), (25.5, -115.5, 1044)], [3.8, 3.6, 3.6]),
    'mesenteric artery': ('superior-mesenteric-artery', [(6.5, -109, 1058), (5.5, -115, 1054), (3, -122, 1049), (1, -128, 1041), (-1, -136, 1031), (-3.5, -144.5, 1020), (-5, -150, 1010), (-5, -152.5, 1003)], [8.2, 7.8, 7.8, 7.6]),
    'celiac': ('splenic-artery', [(8, -107, 1082), (7, -115, 1084), (5.5, -123, 1083), (4.5, -128, 1081.5)], [7.2, 7.2, 6.4]),
    'splenic artery': ('splenic-artery', None, [5.2, 4.8, 4.6, 4.5, 4.2]),
    'splenic artery 2': ('splenic-artery', [(88, -93, 1089), (94, -95, 1094), (99, -95, 1099)], [3, 2.6]),
    'splenic artery 3': ('splenic-artery', [(84, -95, 1088), (90, -98.5, 1086), (97, -99, 1084)], [2.6, 2.3]),
    'hepatic artery': ('gastroduodenal-artery', [(4.5, -128, 1081.5), (0, -132.5, 1081), (-4, -136, 1080), (-8, -139.5, 1080.5), (-10.5, -142.5, 1085), (-11.5, -145.5, 1092), (-12, -147, 1099)], [5.4, 5.0, 4.6]),
    'gastroduodenal artery': ('gastroduodenal-artery', [(-6.5, -138.2, 1080), (-8, -140, 1075), (-10.5, -140.5, 1069), (-13, -141, 1063), (-15.5, -141.5, 1057)], [4, 3.8, 3.4]),
    'front arch': ('pancreaticoduodenal-arteries', [(-15.5, -141.5, 1057), (-22, -139, 1054.5), (-31, -134.5, 1053), (-39, -130.5, 1049), (-43, -129, 1041), (-44, -130, 1031), (-43.5, -131.5, 1022), (-39, -135.5, 1013), (-30, -141, 1009), (-20, -142.5, 1013), (-14, -139, 1021), (-7, -138.5, 1027), (-1, -136, 1031)], [1.7, 1.5, 1.5, 1.5, 1.8]),
    'back arch': ('pancreaticoduodenal-arteries', [(-10.5, -140.5, 1069), (-15, -136, 1068.5), (-20, -129, 1066.5), (-24.5, -119.5, 1064.5), (-29.5, -113, 1060), (-35, -111, 1052), (-39, -111, 1042), (-38.5, -113, 1032), (-32, -118, 1023.5), (-24, -123, 1019.5), (-15.5, -128.5, 1022), (-9, -133, 1026), (-1, -136, 1031)], [1.6, 1.4, 1.4, 1.4, 1.6]),
    'dorsal artery': ('dorsal-pancreatic-artery', [(9, -130, 1080), (9.5, -126.5, 1074), (8.5, -124.8, 1068), (7, -125, 1062), (7.5, -126.5, 1055), (10, -127, 1049.5), (15, -123.5, 1049), (22, -117, 1052.5), (30, -109, 1056.5), (38, -104, 1060), (45, -102.5, 1062)], [2.1, 2.1, 2, 1.7, 1.3, 1.2]),
    'dorsal artery 2': ('dorsal-pancreatic-artery', [(7.5, -126.5, 1055), (3, -132, 1050), (-3, -135, 1044.5), (-10, -137, 1039), (-17, -139.5, 1033), (-24, -140, 1024), (-28, -141, 1016), (-30, -141, 1009)], [1.6, 1.3, 1.2, 1.2]),
    'great artery': ('great-pancreatic-artery', [(38, -110, 1077), (39.5, -108, 1072), (41, -106.5, 1068), (43, -104.5, 1064.5), (45, -102.5, 1062)], [2, 1.8, 1.4]),
    'great artery 2': ('great-pancreatic-artery', [(40, -108.5, 1066.5), (47, -105.5, 1068.5), (54, -103.5, 1071), (60, -102, 1072)], [1.4, 1.2, .9]),
    'tail artery': ('tail-artery', [(74, -98, 1085), (72, -100.5, 1079), (67, -102, 1075), (61, -101.5, 1073), (54, -100, 1070)], [2.1, 1.9, 1.5, 1.1]),
    'tail artery 2': ('tail-artery', [(67, -102, 1075), (68, -103.5, 1069), (65.5, -103, 1064)], [1.4, 1]),
    'front vein': ('pancreaticoduodenal-veins', [(-12, -137, 1029), (-15.5, -143.5, 1030.5), (-18, -146, 1036.5), (-21, -144, 1044), (-27, -138.3, 1050), (-35, -133, 1048), (-40.5, -130.5, 1041), (-41, -131.7, 1031), (-40, -133.8, 1022), (-36, -138, 1014.5), (-29, -142.5, 1012.5), (-21, -145, 1014), (-14, -146.5, 1016)], [2.2, 1.9, 1.7, 1.9, 2.2]),
    'back vein': ('pancreaticoduodenal-veins', [(-13, -123.5, 1072), (-17.5, -121.5, 1067), (-21, -117.5, 1059), (-26, -112.5, 1052), (-32, -108.5, 1045), (-34, -110, 1036), (-29, -115.5, 1027.5), (-22, -121, 1022.5), (-16.5, -127, 1025.5), (-11, -131, 1034.5)], [2.2, 1.8, 1.6, 1.8, 2.2]),
}
JOINS = {('portal', 0): 'mesenteric vein', ('splenic vein', 0): 'portal', ('splenic vein 2', 0): 'splenic vein', ('splenic vein 3', 0): 'splenic vein', ('inferior mesenteric vein', 0): 'splenic vein',
         ('splenic artery', 0): 'celiac', ('hepatic artery', 0): 'celiac', ('splenic artery 2', 0): 'splenic artery', ('splenic artery 3', 0): 'splenic artery', ('gastroduodenal artery', 0): 'hepatic artery', ('front arch', 0): 'gastroduodenal artery', ('front arch', -1): 'mesenteric artery',
         ('back arch', 0): 'gastroduodenal artery', ('back arch', -1): 'mesenteric artery', ('dorsal artery', 0): 'splenic artery', ('dorsal artery', -1): 'great artery', ('dorsal artery 2', 0): 'dorsal artery', ('dorsal artery 2', -1): 'front arch', ('great artery', 0): 'splenic artery', ('great artery 2', 0): 'great artery',
         ('tail artery', 0): 'splenic artery', ('tail artery 2', 0): 'tail artery', ('front vein', 0): 'mesenteric vein', ('front vein', -1): 'mesenteric vein', ('back vein', 0): 'portal', ('back vein', -1): 'mesenteric vein',
         ('accessory duct', -1): 'pancreatic duct'}


def borders(b, d):
    """The upper border of the gland and the lower edge of its back, for every x: (y, z) of each, evened out."""
    x, y, z = (a.ravel() for a in b.grid())
    out = []
    for i in range(len(x)):
        m = d[i] < 0
        rows = np.flatnonzero(m.any(0))
        if len(rows) < 12:
            continue
        top, low = m[:, rows[-6:]].any(1), m[:, rows[5:9]].any(1)
        out.append((x[i], y[top].mean(), z[rows[-1]], y[low].max(), z[rows[0]]))
    out = np.array(out)
    ev = gaussian_filter1d(out[:, 1:], 2.5 / b.h, axis=0, mode='nearest')
    return lambda q: np.stack([np.interp(q, out[:, 0], ev[:, k]) for k in range(4)], -1)


WANDER = 'front arch', 'back arch', 'front vein', 'back vein'
LOOP = 38., 19.                                                              # the splenic artery touches the gland at this x, and again so many mm to either side


def winding(border):
    """The splenic artery: from the celiac trunk along the upper border. Between its loops it lies in a groove of the border, and only the loops rise
    free, 7 mm high. How many there are is our choice."""
    x = np.arange(13, 79, 1.)
    y0, z0, _, _ = border(x).T
    past = ease(x, 66, 78)                                                   # beyond the tail it goes on toward the spleen
    z0 = z0 + past * (1086 - z0); y0 = y0 + past * (-95 - y0)
    up = 1 - np.cos(2 * np.pi * (x - LOOP[0]) / LOOP[1])
    q = np.stack([x, y0 + 1.0 * np.sin(2 * np.pi * (x - LOOP[0]) / LOOP[1]), z0 + .9 + 3.4 * up * ease(x, 10, 20)], 1)
    return np.concatenate([[(4.5, -128, 1081.5), (7.5, -129.5, 1077.5)], q[3::5], [(84, -94, 1090), (91, -91.5, 1088.5), (98, -88, 1090)]])


def smooth(p, step=1.):
    from scipy.interpolate import CubicSpline
    p = np.asarray(p, float)
    s = np.append(0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1) ** .7))
    q = CubicSpline(s, p, bc_type='natural')(np.linspace(0, s[-1], 60 * len(p)))
    s = run(q)
    return np.stack([np.interp(np.linspace(0, s[-1], max(int(round(s[-1] / step)), 4) + 1), s, q[:, k]) for k in range(3)], 1)


def wall_place(height, turn, B, out=0.):
    """A place on the descending bowel, and which way is into it from outside: height in mm, turn in degrees; out: mm outside its surface."""
    c, u, w, R = B['c'], B['u'], B['w'], B['R']
    n = R.shape[1]
    a = np.radians(turn)
    d = u * np.cos(a) + w * np.sin(a)
    r = R[:, int(round(turn / 360 * n)) % n]
    p = c + d * (r + out)[:, None]
    some = (np.arange(len(c)) > 60) & (np.arange(len(c)) < 230)
    i = np.flatnonzero(some)[np.argmin(np.abs(p[some, 2] - height))]
    return p[i], -d[i], i


def main():
    B = np.load(f'{TMP}/bowel_line.npz')
    M, m_in, _ = wall_place(*MAJOR, B)
    N, n_in, _ = wall_place(*MINOR, B)
    ways = dict(WAYS)
    from block import body                                                   # (which reads the lines of this file for its next step)
    box, flesh = body()
    border = borders(box, flesh)
    ways['splenic artery'] = ('splenic-artery', winding(border), WAYS['splenic artery'][2])
    edge = lambda x, up=3.2: (x, border(np.array([x]))[0, 2] + .3, border(np.array([x]))[0, 3] + up)      # on the back, just above the lower edge
    ways['dorsal artery'] = ('dorsal-pancreatic-artery', [(9, -130, 1080), (9.5, -126.5, 1074), (8.5, -124.8, 1068), (7, -125, 1062), (7.2, -126.5, 1054), (8, -127.5, 1046), edge(12, 4.2), *(edge(x) for x in (18, 24, 30, 36, 42, 47))], [2.1, 2.1, 2, 1.8, 1.5, 1.3, 1.2])
    ways['dorsal artery 2'] = ('dorsal-pancreatic-artery', [(7.6, -127.2, 1048), (3, -132, 1046), (-3, -135, 1042.5), (-10, -137, 1038), (-17, -139.5, 1033), (-24, -140, 1024), (-28, -141, 1016), (-30, -141, 1009)], [1.6, 1.3, 1.2, 1.2])
    ways['great artery'] = ('great-pancreatic-artery', [(LOOP[0], -109, border(np.array([LOOP[0]]))[0, 1] + .9), (39.5, -109, 1068), (41, -107.5, 1064), (43.5, -106, 1060), edge(47)], [2.1, 2, 1.8, 1.5, 1.3])
    down = np.array([0, 0, -1.])
    axis = unit(m_in + .75 * down)                                           # the way the large papilla points
    tip = M + m_in * 3 + axis * 7.4                                          # the wall is 3 mm thick
    meet = tip - axis * 5                                                    # where the two ducts come together: the shared end is 5 mm long (papilla.py)
    ways['bile duct'] = ('bile-duct', [(-22.5, -144, 1103), (-25.5, -140, 1094), (-27.5, -131.5, 1084), (-28, -122, 1076), (-29.5, -114.5, 1068), (-31, -110.5, 1059), (-32.5, -110, 1050), (-34.5, -111, 1043), M - m_in * 3.8 + [0, .3, 13.5], M - m_in * .6 + [0, .1, 8.6], M + m_in * 1.25 + [0, 0, 4.2], meet + [0, 0, .75]], [6, 6, 6, 6, 6, 6, 6, 6, 5.2, 3.0, 2.3, 2.1])
    ways['pancreatic duct'] = ('pancreatic-duct', [meet + [0, 0, -.75], M + m_in * 1.2 + [0, -.3, -2.4], M - m_in * 3 + [0, -2.4, -2.2], (-35.5, -125, 1021.5), (-31, -129, 1027), (-26, -132, 1034), (-20, -134.5, 1041), (-12, -136.5, 1045), (0, -137.5, 1047.5), (10, -135.5, 1050.5), (20, -129, 1055.5), (34, -117.5, 1060.5), (44, -110, 1063.5), (54, -105, 1066.5), (62, -102.5, 1068.5), (67.5, -101.8, 1069.5)], [2.1, 2.5, 3.3, 3.4, 3.4, 3.4, 3.3, 3.0, 2.7, 2.5, 2.4, 2.3, 2.1, 1.9, 1.7, 1.6, 1.1])
    ways['accessory duct'] = ('accessory-duct', [N + n_in * 2.2, N - n_in * 3, (-38, -126, 1043.5), (-31, -132, 1044.5), (-23, -135.5, 1044), (-14, -136.2, 1044.3)], [1.6, 1.7, 1.7, 1.7, 1.7, 1.5])
    L = {}
    for k, (part, p, wide) in ways.items():
        q = smooth(p)
        t = run(q) / run(q)[-1]
        if k in WANDER:                                                      # nor does it run in one even curve
            q = q + np.stack([noise(q, 9, 20 + len(L) * 3 + a) + .5 * noise(q, 4.5, 21 + len(L) * 3 + a) for a in range(3)], 1) * (1.5 * np.sin(np.pi * t) ** .6)[:, None]
        L[k] = dict(part=part, p=q, r=np.interp(t, np.linspace(0, 1, len(wide)), wide) / 2, home=q.copy())
    names = list(L)
    who = np.concatenate([np.full(len(L[k]['p']), i) for i, k in enumerate(names)])
    rad = np.concatenate([L[k]['r'] for k in names])
    cut = np.cumsum([0] + [len(L[k]['p']) for k in names])
    joined = {(names.index(a), names.index(b)) for (a, _), b in JOINS.items()}
    bowel, bn = (B['c'][:, None] + (B['u'][:, None] * np.cos(np.arange(240) / 240 * 2 * np.pi)[None, :, None] + B['w'][:, None] * np.sin(np.arange(240) / 240 * 2 * np.pi)[None, :, None]) * B['R'][..., None]), None
    way = unit(bowel - B['c'][:, None]).reshape(-1, 3)
    bowel = cKDTree(bowel.reshape(-1, 3))
    ends = {k: [L[k]['p'][0].copy(), L[k]['p'][-1].copy()] for k in names}
    held = np.zeros(len(who), bool)                                          # both ends of the ducts at the papillae stay
    a = cut[names.index('bile duct')]; held[cut[names.index('bile duct') + 1] - 16:cut[names.index('bile duct') + 1]] = True
    a = cut[names.index('pancreatic duct')]; held[a:a + 10] = True
    a = cut[names.index('accessory duct')]; held[a:a + 6] = True

    def near_joint(P):
        """How close two lines may come: nothing is asked near where one springs from the other."""
        free = np.zeros(len(P))
        for (k, e), of in JOINS.items():
            i = names.index(k)
            s = run(P[cut[i]:cut[i + 1]])
            d = s if e == 0 else s[-1] - s
            free[cut[i]:cut[i + 1]] = np.maximum(free[cut[i]:cut[i + 1]], d < L[of]['r'].max() + L[k]['r'].max() * 2 + 2.5)
        return free > 0

    GAP = .5
    # the small vessels keep to the surface, half sunk in it; the bile duct lies deeper, so that they can pass over it
    lies = np.full(len(who), np.nan)
    for k, deep, i0, i1 in (('front arch', .1, 7, 9), ('back arch', .1, 14, 9), ('front vein', .15, 7, 7), ('back vein', .15, 9, 7), ('dorsal artery', .0, 34, 0), ('bile duct', -2.2, 42, 30)):
        i = names.index(k); lies[cut[i] + i0:cut[i + 1] - i1] = deep
    onto = np.isfinite(lies)
    P = np.concatenate([L[k]['p'] for k in names])
    home = P.copy()
    for it in range(320):
        # joints
        for (k, e), of in JOINS.items():
            i, j = names.index(k), names.index(of)
            q = P[cut[j]:cut[j + 1]]
            end = cut[i] if e == 0 else cut[i + 1] - 1
            t = q[np.argmin(np.linalg.norm(q - ends[k][e], axis=1))]
            step = t - P[end]
            m = np.arange(cut[i], cut[i + 1])
            P[m] += step * np.exp(-np.abs(m - end) / 3.)[:, None]
        near = near_joint(P)
        push = np.zeros_like(P)
        tree = cKDTree(P)
        pairs = tree.query_pairs(12, output_type='ndarray')
        a, b = pairs.T
        ok = (who[a] != who[b])
        a, b = a[ok], b[ok]
        d = P[a] - P[b]
        dist = np.linalg.norm(d, axis=1).clip(1e-6)
        over = rad[a] + rad[b] + GAP - dist
        tied = np.array([(i, j) in joined or (j, i) in joined for i, j in zip(who[a], who[b])]) & (near[a] | near[b])
        same_end = np.array([len({y for (x, e), y in JOINS.items() if x == names[i]} & {y for (x, e), y in JOINS.items() if x == names[j]}) > 0 for i, j in zip(who[a], who[b])]) & near[a] & near[b]
        duct_end = held[a] & held[b]
        ok = (over > 0) & ~tied & ~same_end & ~duct_end
        a, b, d, over = a[ok], b[ok], (d / dist[:, None])[ok], over[ok]
        wa, wb = rad[b] ** 1.5, rad[a] ** 1.5
        s = wa / (wa + wb)
        for q, w, sg in ((a, s, 1), (b, 1 - s, -1)):
            f = sg * d * (over * w)[:, None]
            big = np.zeros(len(P)); np.maximum.at(big, q, np.abs(over * w))
            c = np.bincount(q, minlength=len(P)).clip(1)
            push += np.stack([np.bincount(q, f[:, x], len(P)) for x in range(3)], 1) / c[:, None] * 1.0
        # the bowel
        dd, ii = bowel.query(P)
        side = ((P - bowel.data[ii]) * way[ii]).sum(1)
        need = rad + .4 - side
        hit = (need > 0) & (dd < rad + 6) & ~held
        push[hit] += way[ii[hit]] * need[hit][:, None] * .7
        some = np.flatnonzero(onto)
        yields = np.where(np.linalg.norm(push[some], axis=1) > .02, .06, .6)      # where another vessel is in the way it may stand off
        off = box.at(flesh, P[some]) - lies[some]
        ok = np.abs(off) < 9
        push[some[ok]] -= unit(box.slope(flesh, P[some[ok]], 1.)) * (off * yields)[ok, None]
        push[held] = 0
        P = P + .8 * push + .01 * (home - P)
        Q = P.copy()
        for i in range(len(names)):
            m = slice(cut[i], cut[i + 1])
            z = home[m] + gaussian_filter1d(P[m] - home[m], 3.2 if names[i] in WANDER else 1.6 if rad[m].mean() < 1.2 else 2.2, axis=0, mode='nearest')      # only the push is evened out, so that the loops stay
            Q[m] = P[m] + .35 * (z - P[m])
        P = np.where(held[:, None], P, Q)
    if len(a):
        worst = {}
        for i, j, o in zip(who[a], who[b], over):
            key = tuple(sorted((names[i], names[j])))
            worst[key] = max(worst.get(key, -9), o - GAP)
        print('still too close (mm of overlap, minus is a gap):', {k: round(v, 2) for k, v in worst.items() if v > -.15})
    print('into the bowel:', {names[i]: round(float(need[(who == i) & hit].max()), 1) for i in np.unique(who[hit])})
    print('moved, mm:', {k: round(float(np.linalg.norm(P[cut[i]:cut[i + 1]] - home[cut[i]:cut[i + 1]], axis=1).max()), 1) for i, k in enumerate(names)})
    out = {'names': np.array(names), 'parts': np.array([L[k]['part'] for k in names])}
    for i, k in enumerate(names):
        q, r = P[cut[i]:cut[i + 1]], rad[cut[i]:cut[i + 1]]
        if k in WANDER:                                                      # no vessel is a wire: its width wanders by a tenth
            r = r * (1 + .10 * noise(q, 7, 30 + i))
        s = run(q); n = int(s[-1] / .5) + 1
        q = gaussian_filter1d(q, 2. if k in WANDER else .8, axis=0, mode='nearest') if len(q) > 6 else q
        q[0], q[-1] = P[cut[i]], P[cut[i + 1] - 1]
        s = run(q); at = np.linspace(0, s[-1], n)
        out[f'p{i}'] = np.stack([np.interp(at, s, q[:, x]) for x in range(3)], 1); out[f'r{i}'] = np.interp(at, s, r)
    np.savez(f'{TMP}/lines.npz', major=M, major_in=m_in, minor=N, minor_in=n_in, meet=meet, axis=axis, tip=tip, **out)
    print('papillae', M.round(1), N.round(1), 'apart', np.linalg.norm(M - N).round(1), 'splenic artery', run(P[cut[names.index('splenic artery')]:cut[names.index('splenic artery') + 1]])[-1].round())


def load():
    z = np.load(f'{TMP}/lines.npz')
    return {k: (z[f'p{i}'], z[f'r{i}'], str(z['parts'][i])) for i, k in enumerate(z['names'].tolist())}, z


if __name__ == '__main__':
    main()
