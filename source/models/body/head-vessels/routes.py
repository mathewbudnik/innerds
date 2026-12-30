"""The courses of the vessels: landmarks read off this body (left side, millimetres), mirrored for the right side and settled there among the right side's own shapes."""
from body import *

SIDE = {'left': 1, 'right': -1}
def flip(s, p, about=-.65):
    p = np.atleast_2d(np.asarray(p, float)).copy()
    if s < 0: p[:, 0] = 2 * about - p[:, 0]
    return p


def neck(S, sd):
    """the great vessels of the neck. Of the old stretches only the lowest part of the common carotid and of the jugular vein and the part of the internal carotid inside the skull keep their own lines"""
    s = SIDE[sd]; F = lambda *p: flip(s, p); m = 'M' if s > 0 else ''; own = lambda *n: {q: None for q in n}; at = lambda p, d: [(arc(p)[i] / arc(p)[-1], v) for i, v in d.items()]
    # common carotid: leaves the old stretch where that runs into the strap muscles (the right one starts inside the sternothyroid and comes out of it at z 1370), passes behind the sternothyroid and the omohyoid along the thyroid gland and lies from there on the long muscle of the head,
    # as far back as it can, because only there the narrow gap between the throat and the sternocleidomastoid has room for the vein at its side; the fork just above the thyroid cartilage. Internal carotid: behind the external one, beneath the digastric, the stylohyoid and the
    # stylopharyngeus, on the inner side of the jugular vein, to the mouth of the carotid canal; up, then forward and inward through the petrous bone to the old stretch
    a, ra = profile('FJ3483' if s > 0 else 'FJ3564'); b, rb = profile('FJ1682' + m); i = np.nonzero((a[:, 2] < (1347 if s > 0 else 1340.6)) & (np.arange(len(a)) > 1))[0][-10:]; k = int(np.abs(b[:90, 2] - 1511.6).argmin()); a, ra, b, rb = a[i], ra[i], b[k:k + 10], rb[k:k + 10]
    low = F((17.7, -104.5, 1352), (19.1, -104.3, 1356.5), (20.2, -104.2, 1361), (21.6, -103.3, 1366)) if s > 0 else np.array([(-16.15, -113.1, 1343.2), (-17.3, -112.1, 1347.5), (-18.4, -110, 1352.3), (-19.3, -107.5, 1357.4), (-20.2, -105, 1363), (-22, -103.4, 1367.6)])
    mid = np.vstack([low, F((23.4, -101.6, 1372), (24.6, -99.4, 1376.4), (25.1, -97.6, 1381), (25, -96.5, 1385.5), (24.6, -95.8, 1390.5), (24.1, -95.2, 1396), (23.5, -94.9, 1401.5), (23, -94.9, 1407), (22.8, -95.3, 1412.5), (22.9, -95.6, 1417.5), (23, -95.3, 1422)),
        F((23.2, -94.7, 1427), (23.5, -94.2, 1432), (23.8, -93.8, 1437), (24.1, -93.4, 1442), (24.5, -92.8, 1447.5), (24.9, -92, 1453.5), (25.3, -91.2, 1460), (25.6, -90.6, 1466.5), (26, -90, 1472.5), (26.3, -89.5, 1478), (26.8, -89, 1484.5), (28, -87.6, 1490)),
        F((29, -85.9, 1494.6), (29.2, -85, 1498.6), (28.1, -85.3, 1502.2), (25.2, -87.3, 1504.3), (21.3, -90.3, 1505), (17.6, -93.2, 1506.1), (14.8, -95.3, 1508.5)) + (np.outer([0, 0, 0, .2, .5, .9, 1.3], [1, 0, 0]) if s < 0 else 0)]); p = np.vstack([a, mid, b]); n, j, o = len(p), len(a), len(a) + len(low)
    S.course(f'{sd} carotid', p, at(p, {0: ra[0], j - 1: ra[-1], o - 1: 3.25, o + 7: 3.25, o + 8: 3.5, o + 9: 4., o + 10: 4.05, o + 11: 3.2, o + 12: 2.7, o + 13: 2.6, o + 20: 2.45, o + 22: 2.2, o + 26: 1.75, n - 10: rb[0], n - 1: rb[-1]}), stiff=9, hold=list(range(j if s > 0 else o - 1)) + list(range(o + 22, n)), step=1., skip={**own('common carotid', 'internal carotid'), 'temporal bone': (0, .5), 'omohyoid|sternothyroid|sternohyoid': (0, 1.2), 'thyroid-gland': (0, .4), 'duct': (0, .5), 'subclavian art|brachiocephalic art': (0, .2)})
    # vertebral artery: from the upper back wall of the subclavian artery, between longus colli and scalenus anterior, into the hole of the sixth vertebra
    a, ra = profile('FJ1725' + m); p = np.vstack([F((29.8, -98, 1351), (30, -95.8, 1357.5), (28.6, -92.2, 1365), (25.8, -88, 1372), (22.4, -84, 1379), (19, -81.4, 1386), (16.6, -81.1, 1392.5)), a[3:12]])
    S.course(f'{sd} vertebral', p, [(0, 2.05), (.25, 1.9), (1, 1.6)], stiff=5, hold=list(range(8, 16)), step=1., skip={**own('vertebral art'), 'subclavian art': (0, 0), 'sixth': (0, 2)})
    # internal jugular vein: from its bulb in the opening of the base of the skull down on the outer side of the carotid artery, pressed flat between it and the sternocleidomastoid; beneath the omohyoid, forward between the lower edge of that muscle and (on the left) the arch of the
    # thoracic duct, and into the lowest part of the old stretch
    a, ra = profile('FJ3485' if s > 0 else 'FJ3585'); i = (a[:, 2] > 1344) & (a[:, 2] < 1351) & (np.arange(len(a)) > 4); a, ra = a[i][::-1], ra[i][::-1]
    low = F((31, -94.6, 1382), (30.2, -95.9, 1376.4), (29.6, -99, 1372.6), (29.4, -103, 1370), (29, -107.4, 1367.4), (27.8, -111, 1363.8), (26.4, -113.8, 1359), (25.3, -115.8, 1354.6)) if s > 0 else np.array([(-32.4, -95, 1382), (-31.4, -96.4, 1376.4), (-30.2, -100.4, 1371), (-29.2, -106, 1366.4), (-28.2, -111, 1362), (-27.3, -115, 1356.8)])
    p = np.vstack([F((33.8, -69.2, 1497.5), (32.2, -72.4, 1496.6), (31.4, -76, 1494.4), (31.2, -80, 1490.2), (31.4, -83.2, 1484.2), (31.4, -85, 1477), (30.8, -86, 1469), (30.6, -87.2, 1461), (30.7, -89, 1453), (30.5, -90.8, 1445), (29.8, -92.1, 1437), (29.3, -93, 1429.5), (29.3, -93.1, 1422.5), (29.4, -93.1, 1415.5), (29.6, -93.5, 1408.5), (30.2, -94.2, 1401.5), (30.9, -94.7, 1394.5), (31.3, -94.8, 1388)), low, a]); n, j = len(p), len(p) - len(a); w = 3.15 if s > 0 else 3.4; q = j - len(low)
    S.course(f'{sd} jugular', p, at(p, {0: 4.3, 2: 4.85, 4: 3.8, 6: w + .15, 9: w, q + 1: w, q + 2: w - .45, j - 4: w - .45, j - 2: w, j: ra[0], n - 1: ra[-1]}), stiff=7, hold=[0, 1] + list(range(j, n)), step=1.2, skip={**own('internal jugular'), 'sternocleido': (-1.4, .9), 'omohyoid': (0, 1.5), 'duct': (0, 1.5)}, other=[f'{sd} carotid'], clear=0)

class Side:
    """lays the vessels of one side: landmarks are given for the left; those read from the skin or the skull are read on the side itself"""
    def __init__(s, S, sd): s.S, s.sd, s.s = S, sd, SIDE[sd]
    def X(s, q): return flip(s.s, q)[0]
    def back(s, x, z, d): return s.X(s.S.spot('back', s.X([x, 0, 0])[0], z, d))
    def front(s, x, z, d): return s.X(s.S.spot('front', s.X([x, 0, 0])[0], z, d))
    def side(s, y, z, d): return s.X(s.S.spot('side', y, z, d, s.s))
    def skull(s, y, z, g): return s.X(s.S.inner(y, z, g, s.s))
    def rest(s, q, gap, pat):
        """the point near q (left side) that lies `gap` from the nearest shape of that name"""
        return s.X(s.S.rest(flip(s.s, q), gap, [k for k in s.S.shapes if re.search(pat, k.name, re.I)])[0])
    def on(s, name, z): c = s.S.laid[f'{s.sd} {name}']; return s.X(c.p[int(np.abs(c.p[:, 2] - z).argmin())])
    def near(s, name, q): p = s.S.laid[f'{s.sd} {name}'].p; return s.X(p[nearest(p, flip(s.s, q)[0])[0]])
    def lay(s, name, pts, r, under=None, parent=None, **k):
        """under: {place in the list: depth of the middle of the vessel beneath the outer face of the skin}; r: a number or {place: half-width}"""
        p = flip(s.s, pts)
        for i, d in (under or {}).items(): p[i] = s.S.under(p[i], d)[0]
        a = arc(p) / arc(p)[-1]; r = [(a[i], v) for i, v in r.items()] if isinstance(r, dict) else r
        full = lambda o: o if o in s.S.laid else f'{s.sd} {o}'                                                 # the great cerebral vein has no side
        return s.S.course(f'{s.sd} {name}', p, r, parent=parent and full(parent), **{'stiff': 4., 'step': 1., **k, 'other': [full(o) for o in k.get('other', ())]})


def arteries(S, sd):
    """the branches of the external carotid artery"""
    Z = Side(S, sd); lay, B, L, V, I = Z.lay, Z.back, Z.side, Z.front, Z.skull; own = {q: None for q in ('common carotid', 'internal carotid')}; o = Z.on('carotid', 1420); c = 0 if Z.s > 0 else .5
    # external carotid artery, and its continuation, the superficial temporal artery: in front of and to the inner side of the internal carotid, up beneath the digastric and the stylohyoid (which here lie against the wall of the throat), back between them and
    # the muscles of the styloid process, and round the hind edge of the jaw into the parotid gland
    lay('external carotid', [o, (22.9, -98.9, 1423.2), (22.6, -102.2, 1427), (21.9, -105.2, 1430.6), (20.6, -107.3, 1434.4), (19.1 + c, -107.9, 1438.2), (17.7 + c, -107.7, 1442), (17.4 + c, -108.4, 1446), (18.4 + c, -109.4, 1450), (20.5, -109.2, 1453.4), (22.8, -107.9, 1456.8), (24.4, -106.1, 1460.4), (25.6, -104, 1464), (26.7, -101.8, 1467.6), (28.1, -99.6, 1471), (30.2, -98, 1474), (33, -96.9, 1476.4), (36.4, -95.4, 1478.4), (40, -93.4, 1480.2), (43.2, -91.6, 1482.6), (45.2, -90.3, 1486), (47.2, -89.5, 1490.4), (50, -90.8, 1494.6), (52.4, -93.2, 1498), (54.6, -97, 1500.4), (57.6, -100.8, 1501.8), (60.8, -103.8, 1503.4), (63.2, -105.7, 1506.6), (64.5, -107.2, 1511), (65.2, -108.4, 1517), (65.8, -108.9, 1526), (66.2, -109, 1535), (66.4, -109.4, 1543)],
        {0: 2.35, 4: 2.3, 9: 2.15, 16: 2.05, 19: 1.85, 22: 1.35, 27: 1.05, 32: .92}, {28: 4.2, 29: 3.5, 30: 2.2, 31: 1.8, 32: 1.7}, parent='carotid', hold=list(range(3, 17)), skip={**own, 'platysma': (0, .3), 'digastric|stylohyoid|stylopharyngeus|constrictor': (0, .8), 'node': (0, .4)}, depth=.8, stiff=5)
    lay('frontal', [(66.4, -109.4, 1543), (66, -111.6, 1549), (65, -115.6, 1555.6), (63.4, -120.4, 1561.6), (61, -126, 1567.4), (57.6, -132.2, 1573.6), (52.4, -139.4, 1580.6), (45.4, -146.4, 1587.4), (38.4, -151.4, 1594.6)], {0: .72, 8: .42}, {0: 1.7, 1: 1.5, 2: 1.5, 3: 1.4, 4: 1.4, 5: 1.6, 6: 2.2, 7: 2.4, 8: 2.4}, parent='external carotid', depth=.8, stiff=3)
    lay('parietal', [(66.4, -109.4, 1543), (67.1, -107.8, 1550), (68.1, -104.6, 1558), (69.2, -100.6, 1566), (70, -96.4, 1574), (69.9, -92.2, 1582), (68.2, -87.4, 1590.6), (64.9, -81.6, 1599), (60, -74.4, 1606.4)], {0: .68, 8: .4}, {0: 1.7, 1: 1.5, 2: 1.4, 3: 1.4, 4: 1.4, 5: 1.8, 6: 2.4, 7: 2.4, 8: 2.4}, parent='external carotid', depth=.8, stiff=3)
    lay('transverse facial', [(49.6, -90.6, 1493.4), (54.8, -95, 1490.6), (57.8, -102.4, 1489.2), (60.6, -110, 1488.4), (61.4, -119, 1487.4), (60.4, -128.6, 1485.8), (57.4, -138.6, 1485), (53.4, -147.4, 1484.4)], {0: .75, 7: .4}, {3: 2.5, 4: 2.5, 5: 2.8, 6: 4.4, 7: 7}, parent='external carotid')
    # neck
    lay('superior thyroid', [Z.on('external carotid', 1429), (21.3, -107.5, 1429.6), (20.2, -109.6, 1427.5), (19.2, -109.8, 1423.5), (18.6, -107.5, 1417), (18.4, -104.6, 1412), (18.8, -101.8, 1408), (19.3, -99.8, 1404.5), (18.9, -98, 1401), (17.6, -96.8, 1398.3)], {0: 1.45, 3: 1.1, 5: .92, 9: .8}, parent='external carotid', stiff=2, skip={**own, 'thyroid-gland': (0, 0), 'vagus': (0, .2)})      # down in front of the carotid, then back where the gap between it and the larynx is widest, above the hind edge of the sternothyroid, and on the outer side of the nerve of the larynx, to the upper end of the gland
    lay('lingual', [Z.on('external carotid', 1433.6), (18.8, -111, 1435.2), (16.3, -113, 1436.8), (13.7, -115, 1438.8), (11.8, -117.4, 1440.9), (9.4, -123.4, 1442), (7.2, -131, 1443.4), (5.4, -139.6, 1446), (4.6, -148.6, 1448.6), (4.4, -157, 1450.8), (4, -163.6, 1453)], {0: 1.25, 4: 1.15, 10: .55}, parent='external carotid', stiff=3, skip={'tongue': (0, .05), 'glossus': (0, .3)})
    lay('ascending pharyngeal', [Z.on('external carotid', 1427.6), (21, -101.5, 1432), (19.6, -100.3, 1437.5), (18.7, -99.7, 1444), (18.8, -99.6, 1451), (20, -100.4, 1459), (21.8, -101.2, 1467), (22.2, -101.6, 1475), (20, -101.2, 1483), (17.6, -98.6, 1490.4), (16, -95.4, 1496)], {0: .78, 10: .5}, parent='external carotid')
    # inferior thyroid artery: the lower part of the old one, which stopped in the open in front of the jugular vein; from there over the phrenic nerve and behind the vein and the carotid artery, in front of the vertebral artery, to the back of the thyroid gland
    a, ra = profile('FJ2210' if Z.s > 0 else 'FJ2209'); k = a[:, 2] < 1370; a = flip(Z.s, a[k]); n = len(a)
    lay('inferior thyroid', [*a, (41, -100.6, 1372.2), (39.4, -101.3, 1374.2), (37.4, -101.4, 1375.8), (35.4, -100.5, 1376.7), (34.1, -98.2, 1376.6), (33.3, -95.6, 1375.6), (31.6, -93.3, 1374.4), (28.4, -92, 1373.8), (25, -91.4, 1373.6), (22.4, -90, 1373.4), (20.2, -89.5, 1373), (18.5, -91, 1372.4), (17.4, -93.2, 1371.8)], {0: ra[1], n: 1., n + 7: .95, n + 12: .65}, hold=[*range(n), n + 10, n + 11, n + 12], stiff=2.5, skip={'thyrocervical|costocervical|suprascapular|inferior thyroid|ascending cervical': None, 'thyroid-gland': (0, .3)})
    # occipital artery: from the back of the external carotid along the lower edge of the hind belly of the digastric, over the internal carotid and the jugular vein
    lay('occipital', [Z.on('external carotid', 1441.6), (21.6, -103.8, 1444), (24.3, -100.4, 1448), (27.5, -96.9, 1451.8), (30.6, -93.8, 1455.4), (33.7, -90.5, 1459.4), (36.6, -87, 1464), (39.2, -83.6, 1468.4), (40.2, -80.6, 1472), (39.4, -77.2, 1477), (41.4, -72, 1481.4), (44.4, -67.4, 1484.2), (46.4, -61.6, 1486), (47.2, -55.4, 1487.6), (47.8, -49.4, 1489.4), (48.4, -43, 1492), B(45.6, 1497, 4.9), B(43.6, 1502, 3.9), B(43, 1508, 2.95), B(43.4, 1514, 2.65), B(44.6, 1520, 3.1), B(45.6, 1524.6, 3.9), B(45.8, 1529.4, 5.2), B(44.8, 1534.6, 4.7), B(43, 1545, 3.9), B(43, 1558, 3.7), B(42.4, 1571, 3.7), B(41, 1584, 3.7), B(39.6, 1596, 3.6), B(37.6, 1606, 3.6)],
        {0: 1.1, 12: 1.02, 19: .95, 29: .45}, parent='external carotid', depth=1.5, stiff=2.5)     # on the occipital muscle, then beneath a branch of the nerve just above it
    lay('posterior auricular', [Z.near('external carotid', (42, -92.2, 1481)), (45.6, -88, 1482), (50.6, -82.6, 1485.6), (54.8, -78.6, 1491), (59.4, -75, 1498), (63, -71.6, 1505.4), (66.2, -68.4, 1513.6), (69.2, -65.4, 1523), (71.6, -62.4, 1533)], {0: .72, 8: .42}, {5: 2.7, 6: 2, 7: 1.75, 8: 1.7}, parent='external carotid', depth=1.1, stiff=3)
    # face
    J = lambda *q: Z.rest(q, 1, 'mandible')                                                             # in its groove on the lower border of the jaw
    lay('facial', [Z.near('external carotid', (18.9, -109.1, 1449.8)), (19.2, -112.6, 1452.2), (20.6, -115.6, 1454.6), (23.4, -117.8, 1453.8), (26.8, -120, 1450.6), (27.9, -121.7, 1446.2), (28.9, -124, 1441.4), J(31.4, -126.2, 1438), J(34, -126.6, 1436.3), J(36.9, -127, 1437.5), J(38.5, -128, 1440), J(39.1, -129.4, 1442.8), (39.5, -131.5, 1446), (39.35, -134, 1449), (39.2, -137, 1452), L(-143, 1455.4, 10.5), L(-150, 1457.6, 9.8), L(-156.4, 1459.6, 9.8), L(-162.4, 1463, 9.8), V(28.6, 1468.6, 9.2), V(24.6, 1475.4, 8.6), V(20.9, 1482.8, 8), V(17.9, 1490.4, 7.2), V(15.4, 1498.4, 5.8), V(13.8, 1506, 4.6), V(13.2, 1513.6, 4)],
        {0: 1.5, 2: 1.35, 11: 1.25, 18: 1.05, 21: .85, 25: .45}, parent='external carotid', stiff=3, skip={'platysma': None, 'mandible': (-.35, 18)})
    lay('submental', [Z.near('facial', (30, -125.2, 1440.2)), (27.8, -127.6, 1439.8), (23.8, -132.6, 1437.2), (18.8, -139.4, 1437), (15.4, -145.2, 1434.6), (13.9, -149.8, 1428.8), (13, -154.4, 1423.6), (12.2, -159.4, 1421), (11.2, -165, 1420.8), (10.4, -169.4, 1423.4), (10, -171.8, 1427.4)], {0: .6, 10: .36}, parent='facial', stiff=2.5)
    lay('inferior labial', [Z.near('facial', (40.6, -153.4, 1458.6)), V(28.6, 1453.4, 10.4), V(21.4, 1450, 8.6), V(12.4, 1449.4, 7), V(4.4, 1449.4, 6.4), V(-.65, 1449.4, 6.4)], {0: .66, 5: .4}, parent='facial', stiff=2.5, hold=[5])
    lay('superior labial', [Z.near('facial', (36.6, -160.6, 1462.2)), V(30, 1462, 9.8), V(25.4, 1462.8, 9.3), V(19.6, 1463.8, 8.2), V(11.6, 1464.8, 7), V(4.4, 1465.4, 6.4), V(-.65, 1465.4, 6.4)], {0: .78, 6: .42}, parent='facial', stiff=2.5, hold=[6])
    lay('lateral nasal', [V(18.8, 1488, 7.6), V(15, 1490.6, 5), V(11, 1494, 3), V(7, 1497.6, 2.5), V(3, 1500, 2.2)], {0: .5, 4: .34}, parent='facial', stiff=2, depth=1.5)
    # behind and beneath the jaw
    A = lambda pts, *o: [tuple(np.array(q) + o) for q in pts]
    lay('maxillary', [(45.4, -90.2, 1485), (42.4, -91, 1484.4), (39.7, -93.4, 1484.4), (38.4, -97.6, 1485), (38.4, -103, 1486.2), (39.6, -108, 1487.2), (40.7, -112.5, 1487.5), (42.9, -116, 1489), (43.2, -119, 1491), (41.6, -122.4, 1492.7), (37.4, -125.4, 1494), (31, -127.6, 1496.2), (25.4, -127.6, 1498), (21, -127, 1499.8), (17.4, -127.2, 1501)], {0: 1.42, 5: 1.35, 9: 1.2, 12: 1., 14: .6}, parent='external carotid', stiff=3)
    lay('middle meningeal', [(38.4, -99.4, 1485.4), (37, -100.4, 1488.6), (34, -100.6, 1492.8), (31, -99.6, 1497), (28.8 - c, -97.6, 1501), (28.7 - c, -97, 1504.4), (29.2 - c, -97.3, 1507.8), (31.4, -98.8, 1510.2), (35.8, -101.6, 1511.2), (41.6, -105, 1512), I(-108.6, 1516, .6), I(-111.4, 1523, .2), I(-114.8, 1531, -.4), I(-118.4, 1541, 0), I(-119, 1553, .4), I(-115.4, 1566, .4), I(-110, 1579, .4), I(-103.4, 1591, .4), I(-96, 1602, .4)], {0: 1.05, 6: .95, 11: .92, 18: .45}, parent='maxillary', stiff=2.5, hold=[5, 6, 7], skip={'sphenoid bone': (0, 3), 'parietal bone|frontal bone|temporal bone': (-1.6, 18), 'gyrus': (0, 3)})     # through the foramen spinosum, a pit in this skull, and the 4 mm of bone that close it
    lay('middle meningeal back', [I(-110, 1519.4, .4), I(-103.4, 1521.8, -1.2), I(-99.6, 1522.4, -1.4), I(-96, 1523.2, -.7), I(-92, 1524.2, .1), I(-88.4, 1526, .3), I(-83.3, 1527.8, .3), I(-78.2, 1529.6, .3), I(-73.6, 1532.1, .3), I(-68.7, 1535, 0), I(-63.6, 1537.8, -.4), I(-58.4, 1540.2, -.3), I(-53.7, 1543.6, -.2), I(-51.2, 1547.8, -.2), I(-50.8, 1552.2, -.2), I(-51.6, 1556.8, -.2), I(-52.8, 1561, 0), I(-53.4, 1565.4, .2), I(-53.2, 1570, .3)], {0: .75, 18: .4}, parent='middle meningeal', stiff=2.5, skip={'sphenoid bone': (-2.2, 3), 'temporal bone|parietal bone': (-2.2, 18), 'gyrus': (0, 3)})     # always between the arteries of the brain and the bone, in a groove of it; its upper end passes in front of the back branch of the artery to the temporal lobe, which itself presses into the bone further back
    lay('inferior alveolar', [(38.4, -104, 1486.6), (37.8, -108, 1481.6), (36.7, -110.8, 1476), (36.8, -110.7, 1472.4), (36.9, -110.6, 1469)] + A([(35.9, -114.1, 1464), (36.2, -116.4, 1460)], .5, 1.8, -.4) + A([(35.9, -119.2, 1456), (35.3, -122.6, 1452), (33.9, -127.2, 1448)], .3, 1.4, -1.2) + A([(31.6, -133.9, 1444), (27.9, -144.3, 1440)], .2, .7, -1.7) + [(24.4, -150, 1438), (22.2, -153.4, 1436.9), (21.1, -155.6, 1436.4), (21.05, -157.4, 1436.3), (21.6, -158.9, 1436.1), (21.7, -160.4, 1435.6), (21.2, -162.2, 1435), (20.5, -164, 1434.2)], {0: .55, 18: .4}, parent='maxillary', stiff=2, skip={'mandible': (0, .5), 'molar|teeth|tooth|canine|incisor': (0, 1)})
    lay('infraorbital', [(22.8, -127.3, 1499), (23.6, -129.8, 1503.6), (24.2, -134, 1507.2)] + A([(23.7, -140, 1506), (25.1, -148, 1500.6), (26.4, -156, 1495.2), (26.6, -160, 1492.2)], 1.5, 0, -1.2) + [(28.2, -165, 1487.4), (27.6, -169.4, 1482.6)], {0: .6, 8: .36}, parent='maxillary', stiff=2, skip={'maxilla': (0, .5), 'zygomatic bone': (0, .5)})



def veins(S, sd):
    """the veins of the neck and face"""
    Z = Side(S, sd); lay, B, L, V = Z.lay, Z.back, Z.side, Z.front
    # the common facial vein ends at the level of the hyoid bone, where a gap is left between the carotid arteries and the front edge of the sternocleidomastoid
    lay('facial vein', [Z.on('jugular', 1434.6), (30.3, -93.4, 1436.2), (31.2, -95.6, 1439), (32.5, -98.4, 1441.6), (33.8, -101.7, 1443.2), (34.4, -104.4, 1443.6), (34.9, -107.1, 1443.4), (35.6, -109.7, 1442.8), (36.6, -112.6, 1442), (38.2, -114.6, 1442.3), (40, -116.6, 1442.8), (40.8, -120.4, 1443.8), (40.9, -124.2, 1445.6), (40.7, -127.6, 1448.4), (40.3, -131, 1451.6), (40.4, -133.8, 1454.8), (41.5, -136.3, 1458), (43.5, -138.8, 1461.2), L(-143.6, 1466.4, 9.7), L(-149.4, 1471.4, 9.6), L(-157.6, 1480.6, 9), V(36.4, 1485.4, 7), V(33, 1487.2, 5), V(30.4, 1488.8, 4.4), V(27.8, 1491, 4.4), V(25.2, 1494.6, 5), V(22.8, 1499.4, 5.3), V(18.8, 1508, 5), V(16.8, 1515, 4.2), V(15.8, 1520, 4)],
        {0: 2.35, 4: 2.15, 8: 2.05, 10: 1.45, 13: 1.35, 18: 1.2, 20: .95, 23: .85, 29: .5}, parent='jugular', stiff=4, skip={'internal carotid': None, 'levator|orbicularis-oculi': (0, 3), 'sternocleido': (0, 3), 'platysma': None, 'masseter': (0, .1), 'mandible': (-.45, 18)})
    # the superficial temporal vein runs down behind the artery (86 of 100 bodies), over its side in the parotid gland, and becomes the retromandibular vein
    lay('retromandibular', [L(-76.4, 1587.4, 2.2), L(-82.2, 1580.8, 1.8), L(-87.6, 1573.6, 1.4), L(-92.6, 1566, 1.4), L(-97.4, 1558.4, 1.5), L(-101.4, 1550.4, 1.6), L(-104.2, 1541, 1.75), L(-104.8, 1530, 2.1), L(-104.6, 1519, 3.4), (64.6, -103.6, 1511), (63, -101.9, 1506.6), (62, -101.2, 1503), (60.4, -101, 1499.4), (57.4, -99.6, 1496.2), (54, -97, 1492.6), (51, -95, 1488), (48.9, -94, 1483), (48.4, -94.6, 1476), (48.1, -95.8, 1468), (47.8, -97, 1460), (47.8, -97.6, 1453.6), (48.2, -97.2, 1447.6)],
        {0: .4, 5: .85, 10: 1.15, 14: 1.6, 17: 2.05, 19: 2.15, 21: 2.4}, depth=.8, stiff=4.5, skip={'parotid': None})
    lay('maxillary vein', [Z.on('retromandibular', 1477.6), (45.2, -94, 1477), (42.4, -93.6, 1476.8), (40.4, -94.8, 1477.1), (39.1, -96.4, 1478), (38.3, -98.6, 1479.9), (38.5, -101.4, 1481.8), (39.2, -104.6, 1483.1), (39.6, -109, 1484.2), (39.7, -113, 1484.9), (40.2, -116.4, 1486.6), (40.9, -119.4, 1488.6), (40.3, -122.4, 1490), (39.4, -125, 1490.6)], {0: 1.05, 1: .88, 9: .85, 13: .5}, parent='retromandibular', stiff=2.5)      # through the widest place of the gap between the jaw and the external carotid artery
    lay('front division', [Z.on('retromandibular', 1453.4), (44.9, -98.8, 1451.8), (42.6, -101, 1449.4), (40.2, -104, 1446.9), (38, -107.8, 1444.7), Z.near('facial vein', (36.2, -111.4, 1443))], {0: 1.45, 5: 1.4}, parent='retromandibular', other=['facial vein'], stiff=3, skip={'platysma': (0, .1)})
    a = profile('FJ3486' if Z.s > 0 else 'FJ3587')[0]; end = Z.X(a[np.abs(a[:, 0] - Z.X((48.6, 0, 0))[0]).argmin()])
    E = lambda *q: Z.rest(q, 3, f'{sd} sternocleidomastoid')                                            # on the muscle; from z 1421 to 1397 it bows outwards over the cutaneous cervical nerve, which comes round the hind border of the muscle there
    lay('external jugular', [Z.on('retromandibular', 1447.6), E(48.6, -96, 1440), E(48.6, -94.2, 1431), (48.2, -93.2, 1421), (48.1, -92.7, 1411), (47.7, -93, 1406.5), (46.6, -95.2, 1397), E(45.6, -99.4, 1386), (45.8, -103.4, 1375), (46.2, -107.4, 1365), (46.9, -109.8, 1357.6), tuple(np.array([47.4, -110.4, 1351.6]) * .6 + (end + [0, 0, 4.6]) * .4), tuple(end)], {0: 2.4, 1: 2.6, 3: 2.65, 6: 2.8, 12: 2.8}, stiff=6, skip={'subclavian vein': None, 'platysma': (0, 1), 'sternocleido': (.1, 4)}, other=['retromandibular'])
    lay('posterior auricular vein', [Z.on('external jugular', 1440.8), L(-93.6, 1448, 4.4), L(-90.6, 1457.4, 4), L(-86.6, 1466.4, 4), L(-81.8, 1476, 3.8), L(-76.6, 1486, 3.6), L(-71.4, 1496, 3.3), L(-66.8, 1505, 3), L(-63, 1513.8, 2.7), L(-59.8, 1523, 2.5), L(-57.2, 1532, 2.4)], {0: .7, 10: .4}, parent='external jugular', depth=1.1, stiff=3, skip={'platysma': None})
    lay('anterior jugular', [Z.on('external jugular', 1363.6), (44.3, -111.8, 1360.2), (41, -115.4, 1355.4), (36, -118.2, 1350.8), (31, -121.2, 1348.6), (26, -123.6, 1348.9), (21, -123.7, 1350.8), (16.8, -122, 1354), (14.2, -120.8, 1358.4), (12.9, -119.9, 1364.4), (12, -119.6, 1373), (10.8, -119.8, 1383), (9.4, -121.2, 1395), (8.4, -123.6, 1407), (7.6, -127, 1418), (6.4, -130.6, 1427)], {0: 1.45, 6: 1.35, 14: .65}, parent='external jugular', stiff=4)


MID = -.6                                                                                               # the plane between the halves of this brain


GROOVE = [(11.6, 1, 1512), (17, .6, 1512), (22.4, -.4, 1512.4), (27.6, -3.6, 1513.4), (33, -8.4, 1514.6), (39, -14, 1516.2), (45.2, -19.7, 1517.6), (50.5, -26, 1518.8), (54.3, -32.2, 1519.4), (57.6, -38.6, 1519.6), (60, -45.2, 1519.2), (60.8, -51.4, 1517.6), (60, -56.8, 1514.2), (57.4, -60.4, 1509.8), (54, -62, 1505.4), (49.4, -63, 1501.6)]
# the bottom of the groove for the transverse and sigmoid sinuses, on the inner face of the occipital and temporal bones (left side): on the ledge beside the inner knob of the occipital bone, where the tentorium is attached, then in the corner behind the petrous bone


CAVERNOUS = {'left': [(20.2, -118.7, 1525.6, 1.2, 1., -1.45), (17.3, -116.2, 1524.7, 1.5, 1.05, -1.45), (14.7, -113.4, 1525.4, 2.8, 1.25, -1.45), (13.8, -110.8, 1525.5, 4.1, 1.6, -1.15), (12.9, -108, 1525.4, 5.1, 1.7, -.93), (12.3, -105, 1524.4, 5.2, 1.75, -.8), (12.2, -102, 1522.4, 4.9, 1.75, -.76), (12.5, -99.2, 1520, 4.4, 1.7, -.78), (12.6, -96.5, 1517.1, 3.2, 1.5, -.8), (12.2, -94.4, 1514.5, 1.5, 1., -.8), (12.2, -92.9, 1512.8, 1.2, 1., -.8)],
             'right': [(19, -118.7, 1525.6, 1.2, 1., -1.3), (16.3, -116.2, 1524.7, 1.5, 1.05, -1.3), (14.3, -113.4, 1525.4, 2.9, 1.15, -1.23), (13.5, -110.8, 1525.5, 4.4, 1.35, -1.17), (12.6, -108, 1525.8, 5.3, 1.45, -1.08), (12, -105, 1524.7, 5.25, 1.45, -.97), (12, -102, 1522.4, 4.6, 1.35, -.88), (12.3, -99.2, 1519.6, 4., 1.25, -.83), (12.5, -96.5, 1516.4, 3.2, 1.1, -.8), (12.2, -94.4, 1514.3, 1.5, 1., -.8), (12.2, -92.9, 1512.8, 1.2, 1., -.8)]}
# the cavernous sinus, an oval round the siphon of the carotid artery, fitted between the bone, the pituitary gland, the brain and the nerves in its outer wall: middle (as if on the left), half-width, how many times as wide as thick, slope of its wide side in a frontal view


def wall(S, pts, r, step=1., flat=.875):
    """a line through the landmarks, laid against the inner face of the skull: the flat side of a sinus touches the bone. Returns points and half-widths; r: {place in the list: half-width}"""
    pts = np.asarray(pts, float); a = arc(pts) / arc(pts)[-1]; T = spline(pts, step); R = np.interp(arc(T) / arc(T)[-1], [a[i] for i in r], list(r.values()))
    for _ in range(3): T = soften(S.rest(T, flat * R + .25, S.skull()), 3)
    return T, R


def sinuses(S):
    """the venous sinuses, on the inside of this skull; the lines run with the blood"""
    lay = S.course; groove = {'temporal bone|occipital bone': (-.5, 6), 'cerebell|gyrus|lobe|lobule': (0, .5)}; root, side = 'sagittal, right transverse, right sigmoid', 'left transverse, left sigmoid'
    # superior sagittal sinus, confluence, right transverse and sigmoid sinus: one channel, down to the right jugular opening
    top = [(MID, y, z) for y, z in ((-160.4, 1529.4), (-159.8, 1533.4), (-159.5, 1538), (-159.8, 1543), (-161, 1548.4), (-166, 1556), (-167.4, 1566), (-166.4, 1577), (-162, 1589), (-155.4, 1599.6), (-147, 1607.6), (-137, 1614.4), (-125, 1619.4), (-112, 1623.4), (-98, 1626.6), (-84, 1628), (-70, 1628.4), (-57, 1627.6), (-44, 1625), (-33, 1620.6), (-23, 1614.6), (-14.4, 1607.4), (-7, 1599), (-1.6, 1589), (2, 1578), (5, 1566), (7, 1553), (7.2, 1541), (5.4, 1531))]
    T, R = wall(S, top, {0: .45, 4: .75, 7: 1.1, 11: 1.6, 15: 2.2, 19: 2.8, 23: 3.2, 28: 3.4}); T[:, 0] = MID
    def across(pts, r): q, _ = wall(S, pts, {0: r, len(pts) - 1: r}); return q
    J = S.laid['right jugular']; q = across(flip(-1, GROOVE), 3.2); ends = J.p[:int(6 / .8)]
    P = np.vstack([T[:-2], [(-1.2, .2, 1523.6), (-2.6, -2.8, 1518.2), (-6.4, -3.8, 1514.2)], q[1:-1], [(-43, -64.8, 1498.8), (-38.4, -67.4, 1497.8)], ends[::3]]); n = len(P); f = lambda x: at_(P, x)
    lay(root, P, [(f(T[i]), R[i]) for i in range(0, len(T) - 2, 12)] + [(f((-1.2, .2, 1523.6)), 3.6), (f(q[3]), 3.3), (f(q[30]), 3.1), (f(q[-32]), 3.2), (f(q[-12]), 3.7), (f((-43, -64.8, 1498.8)), 3.7), (f(ends[0]), J.r[0]), (1, J.r[6])], stiff=4, hold=[0, n - 3, n - 2, n - 1], skip=groove, other=['right jugular'], depth=1.)
    # left transverse and sigmoid sinus
    J = S.laid['left jugular']; q = across(GROOVE, 2.8); ends = J.p[:int(6 / .8)]
    P = np.vstack([[(-2.9, -3.1, 1517.4), (2.2, -4.6, 1514.6), (7.4, -3.6, 1512.9)], q[1:-1], [(41.7, -64.8, 1498.8), (37.1, -67.4, 1497.8)], ends[::3]]); n = len(P); f = lambda x: at_(P, x)
    lay(side, P, [(0, 2.9), (f(q[3]), 2.8), (f(q[30]), 2.7), (f(q[-32]), 2.8), (f(q[-12]), 3.3), (f((41.7, -64.8, 1498.8)), 3.4), (f(ends[0]), J.r[0]), (1, J.r[6])], stiff=4, hold=[n - 3, n - 2, n - 1], skip=groove, parent=root, other=['left jugular'], depth=1.)
    # great cerebral vein and straight sinus, inferior sagittal sinus
    lay('great cerebral, straight', [(MID, y, z) for y, z in ((-55.6, 1543.3), (-53, 1541.9), (-50.4, 1541.5), (-48, 1543.1), (-45.6, 1546), (-43.2, 1548.7), (-39.8, 1550.2), (-36.2, 1548.4), (-33.4, 1544.5), (-30.7, 1540), (-27.6, 1535.6), (-23.8, 1531), (-19.4, 1526.6))] + [(-.4, -14.8, 1522), (.8, -10.4, 1517.6), (4.8, -4.6, 1513.8)], [(0, 1.05), (.05, 1.5), (.2, 1.75), (.3, 2.), (1, 2.3)], stiff=4, other=[root, side], skip={'cerebell': (0, .5), 'callosum': (.2, 3), 'occipital artery|splenial artery': (0, .3)})
    lay('inferior sagittal', [(MID, y, z) for y, z in ((-39.2, 1550.2), (-39.4, 1555), (-40.8, 1560.6), (-44.4, 1567.4), (-50.4, 1573.6), (-59, 1580), (-69.6, 1585.8), (-82, 1590), (-95, 1592), (-107, 1592), (-117, 1590))], [(0, 1.15), (.5, .9), (1, .5)], stiff=4, parent='great cerebral, straight', skip={'gyrus': (0, .3)})
    for sd in SIDE:
        Z = Side(S, sd); no = {'nerve': (0, .4), 'internal carotid': None, 'gyrus': (0, 1), 'temporal bone|occipital bone': (-.6, 5)}; m = side if sd == 'left' else root; c = S.laid[m].p; c = c[np.abs(c[:, 0]) > 40]; T = lambda y: Z.X(c[np.linalg.norm(c[:, 1:] - np.array([y, 1519.5]), axis=1).argmin()])
        # cavernous sinus round the siphon of the carotid artery; its lower hind end runs on as the inferior petrosal sinus into the bulb of the jugular vein
        C = np.array(CAVERNOUS[sd]); q = spline(C[:, :3], 1.); n = len(q); r = np.interp(np.arange(n), [nearest(q, x)[0] for x in C[:, :3]], C[:, 3])
        Z.lay('cavernous, inferior petrosal', [*q, (12.4, -90.6, 1512.4), (13, -86.2, 1509), (15.2, -82, 1505.4), (19.2, -78.4, 1502.2), (24, -76, 1499.2), Z.X(S.laid[f'{sd} jugular'].p[5])], {**dict(enumerate(r)), n: 1.15, n + 5: 1.05}, stiff=3, hold=range(n), skip=no, other=['jugular'])
        Z.lay('superior petrosal', [(12.6, -99.8, 1520.4), (14.8, -96, 1521.6), (18, -92.6, 1521.4), (22.6, -89, 1519), (28, -85, 1519.6), (34, -79.6, 1521.4), (40.6, -73.6, 1522.8), (47, -67, 1523.4), (51.6, -61, 1523.4), T(-50)], {0: .8, 3: .62, 9: .7}, parent='cavernous, inferior petrosal', stiff=3, skip={'nerve': (0, .5), 'gyrus': (0, .8), 'temporal bone': (-.4, 6)}, other=[m[len(sd) + 1:] if sd == 'left' else m])


def brain(S, sd):
    """the veins of one half of the brain: laid on its convolutions, then across to the sinuses; the lines run from the sinus outwards"""
    Z = Side(S, sd); s = SIDE[sd]; C = S.cortex(s); on = lambda y, z: np.array([s * max(s * S.seen([100 * s, y + a, z + b], [-s, 0, 0], C)[0] for a, b in ((0, 0), (0, 3), (0, -3), (3, 0), (-3, 0))), y, z]); over = lambda x, y: S.seen([Z.X((x, 0, 0))[0], y, 1700], [0, 0, -1], C); sss = 'sagittal, right transverse, right sigmoid'; c = S.laid[sss].p; c = c[(np.abs(c[:, 0] - MID) < .3)]; top = lambda y: c[c[:, 2] > 1560][np.abs(c[c[:, 2] > 1560, 1] - y).argmin()]; tr = S.laid['left transverse, left sigmoid' if s > 0 else sss].p; tr = tr[np.abs(tr[:, 0]) > 40]
    def lay(name, first, marks, r, last=None, **k):
        """first: free landmarks up to the brain; marks: points on its surface; last: where it ends"""
        T = spline(np.array(marks), 1.)
        for _ in range(4): T = soften(S.rest(T, np.interp(arc(T) / arc(T)[-1], np.linspace(0, 1, len(r)), r) + .2, C), 3)
        P = np.vstack([np.atleast_2d(first), T[2::4]] + ([np.atleast_2d(last)] if last is not None else [])); return S.course(f'{sd} {name}', P, list(zip(np.linspace(0, 1, len(r)), r)), **{'stiff': 2.5, 'step': 1., 'depth': 1., 'skip': {'gyrus|lobe|lobule': (.1, 2)}, **k})
    free = lambda name, pts, r, first=(), last=(), **k: S.course(f'{sd} {name}', np.vstack([*[p[None] for p in first], flip(s, pts), *[p[None] for p in last]]), list(zip(np.linspace(0, 1, len(r)), r)), **{'stiff': 3., 'step': 1., 'depth': 1., 'skip': {'gyrus|lobe|lobule': (0, 5)}, **k})
    # superficial middle cerebral vein: from the cavernous sinus along the ridge of the sphenoid bone, between the frontal and the temporal lobe, and along the lateral fissure
    free('superficial middle cerebral', [CAVERNOUS[sd][1][:3], CAVERNOUS[sd][0][:3], (22.3, -119.5, 1527.2), (24.2, -120, 1528.9), (26.4, -120.2, 1530.8), (29.4, -120, 1532.5), (32.3, -120.2, 1535), (34.6, -121.1, 1537.8), (36.6, -122.4, 1540.7), (38.6, -124.4, 1543.4), (41.4, -126.2, 1545.8), (44.6, -126.4, 1547.6), (47.6, -125, 1549.1), (50.2, -122.2, 1550.8), (52.8, -118.2, 1552.8), (56.2, -114.8, 1555.2), (59.1, -111.8, 1557.8), (61, -107.9, 1559.4), (61.9, -103.1, 1560.5), (62.5, -98.8, 1562.5), (63.2, -94.8, 1565), (64.3, -90.7, 1567.4), (65.4, -86.1, 1568.8), (66.4, -81.5, 1569.9), (67.2, -77, 1571.4), (67.6, -73, 1574), (67.8, -69.2, 1576.8), (67.8, -65.2, 1579.4), (67.6, -60.6, 1581)], (1.15, 1.15, 1.1, 1, .8, .42), parent=f'{sd} cavernous, inferior petrosal')
    f = S.laid[f'{sd} superficial middle cerebral'].p; mid = lambda y: f[f[:, 2] > 1553][np.abs(f[f[:, 2] > 1553, 1] - y).argmin()]
    free('superior anastomotic', [(6.7, -47.9, 1625.8), (12.2, -46.6, 1624.9), (18, -46.4, 1624), (23.9, -46.4, 1622.8), (29.5, -46.5, 1620.9), (34.8, -47.1, 1618.5), (40, -48.4, 1616), (45, -49.3, 1613.2), (49.6, -50.2, 1609.7), (53.6, -52.4, 1606), (57, -55.6, 1602.4), (59.9, -59.1, 1598.7), (62.5, -62, 1594.2), (64.6, -64, 1589), (66.4, -65.6, 1583.7)], (1.2, 1., .8), [top(-50.5 - s)], [mid(-67)], parent=sss, other=[f'{sd} superficial middle cerebral'])
    free('inferior anastomotic', [(68.8, -74, 1566.6), (69.8, -71.6, 1561.6), (69.8, -67.6, 1558), (69.4, -62.8, 1555), (69, -58, 1551.8), (68.6, -55.4, 1547.4), (67.8, -55, 1542.6), (65.4, -54, 1538), (62, -51.4, 1534.2), (59.3, -47.6, 1530.9), (57.9, -43, 1527.4)], (.85, 1.2, 1.55), [mid(-76)], [tr[np.abs(tr[:, 1] + 38).argmin()]], parent=f'{sd} superficial middle cerebral', other=['left transverse, left sigmoid' if s > 0 else sss])
    # superior cerebral veins: marks (x, y) are looked for from above, marks (y, z) from the side; the two halves of the brain do not send them into the sinus at the same places
    M = ((-145, [(8.5, -147), (15, -149.6), (-147, 1597), (-148.6, 1586), (-143, 1575)]), (-128, [(9, -130.4), (19, -130), (-133, 1602), (-129.6, 1592), (-128.4, 1582.5)]), (-109, [(9, -111.6), (20, -112), (-115.4, 1609), (-112.4, 1599), (-111.6, 1589.5)]), (-88, [(9, -89.5), (19, -92.5), (-96, 1613), (-99.4, 1605.6), (-101, 1597)]),
         (-65, [(9, -65.6), (19, -66), (33.5, -65.6), (41, -67), (-71, 1611.6), (-77, 1603.6)]), (-38, [(8.5, -36.5), (17, -34), (-31.4, 1606), (-28, 1597.6), (-27, 1590.6)]), (-24, [(8, -21.5), (15, -18), (24, -15.6), (-13.4, 1597.6), (-11, 1589), (-9.4, 1580)]), (-9, [(8, -6.4), (13, -4), (.4, 1583), (3, 1573.6), (3.4, 1564)]))
    for i, ((y, m), D) in enumerate(zip(M, (0,) * 8 if s > 0 else (3, 3, 3, -3, 3, -3, 3, 3))):
        lay(f'superior cerebral {i + 1}', top(y + D), [over(a, b + D) if b < 1000 else on(a + D, b) for a, b in m], (.68, .36), parent=sss)
    # deep veins
    lay2 = lambda name, pts, r, **k: Z.lay(name, pts, r, stiff=2.5, **k)
    lay2('internal cerebral', [(MID, -53.8, 1542.2), (.8, -56, 1544.4), (1.3, -58.2, 1546.5), (1.1, -60.8, 1547.8), (.9, -63.6, 1549.8), (.8, -67, 1553.4), (.8, -72, 1558), (.8, -78, 1560.4), (.9, -85, 1561.8), (1.3, -91.6, 1561.2), (2.4, -96.4, 1559.6)], {0: .95, 6: .85, 10: .6}, parent='great cerebral, straight', other=['left internal cerebral'])
    lay2('basal', [(MID, -50.6, 1541.5), (2.6, -54.4, 1542.6), (5.2, -59.2, 1542), (7.2, -64, 1540), (8.8, -68, 1537.6), (10.6, -72, 1535.5), (13.2, -75.6, 1534.5), (16.2, -78.6, 1534.6), (18.1, -82.4, 1535), (18.6, -86.4, 1535.4), (18, -90.4, 1535.8), (16.2, -94.4, 1536.2), (13.8, -98, 1536.8), (13.6, -102.4, 1537.6), (14.4, -106.4, 1538.2)], {0: 1, 5: .9, 14: .55}, parent='great cerebral, straight')


def at_(P, x): a = arc(P); return a[np.linalg.norm(P - x, axis=1).argmin()] / a[-1]


if __name__ == '__main__':
    np.set_printoptions(precision=1, suppress=True, linewidth=200); S = Scene()
    for sd in SIDE:
        neck(S, sd); arteries(S, sd); veins(S, sd)
    sinuses(S)
    for sd in SIDE: brain(S, sd)
    for k in S.laid: S.report(k)
