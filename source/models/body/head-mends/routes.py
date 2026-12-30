"""Where every new nerve and duct runs: landmarks read off cross-sections of this body, for the left side, in millimetres. The right side takes them mirrored in the
plane x = -0.65 (in which skull, brain stem, glands and tongue of this body are symmetric) and then finds its own way among the vessels of its own side.
[gray] Gray 1918; [sp-..] StatPearls; other marks are ids in sources.json. r: half-widths, one number or [(share of the length, half-width), ...]."""
MID = -0.65

# ---- olfactory bulb and tract: the bulb on the sieve plate beside the crest of the ethmoid, the tract up through the gap in the frontal bone and back under the frontal lobe to in front of the
# anterior perforated substance beside the optic crossing [gray 53057, sp-cn1]. Bulb 10 x 3.5 x 2.4 mm [low-2024]. (x, y, z, half-width across, half-thickness up and down)
OLFACTORY = [(2.35, -153.2, 1523.1, 1.2, .85), (2.45, -151, 1522.9, 1.7, 1.15), (2.55, -148.5, 1522.9, 1.78, 1.22), (2.6, -146, 1523.6, 1.6, 1.12), (2.5, -143.5, 1525.0, 1.25, .92), (2.1, -141, 1526.9, .95, .72), (2.1, -138.4, 1529.2, .92, .62),
             (2.6, -135, 1532.0, .95, .6), (3.1, -132, 1534.1, 1.0, .6), (3.9, -129, 1535.0, 1.0, .6), (5.0, -125, 1534.7, 1.05, .6), (6.3, -120, 1534.8, 1.05, .62), (7.2, -116.2, 1535.4, 1.15, .62), (7.9, -114.3, 1536.2, 1.35, .55), (8.5, -112.8, 1537.0, .8, .35)]
OLFACTORY_ON = -127.                                                                                  # behind this place the tract lies on the lobe, half sunk into it

# ---- oculomotor nerve: from the groove at the inner side of the cerebral peduncle between posterior cerebral and superior cerebellar artery, over the edge of the back of the saddle, into the roof of the
# cavernous sinus and under the anterior clinoid process to the two branches that this body has [gray 56420, sp-cn3]. 2.7 mm wide where it enters the dura [tomala-2026]
OCULOMOTOR = dict(pts=[(4.2, -94.2, 1531.4), (6.6, -98.0, 1531.0), (9.2, -101.6, 1530.6), (12.0, -106.3, 1530.6), (13.4, -110.6, 1530.4), (13.9, -114.6, 1530.4), (16.3, -117.4, 1528.4)], r=[(0, 1.05), (.3, 1.2), (.6, 1.1), (.85, .8), (.96, .62), (1, .33)])
# both ends run on for 1 to 2 mm inside the branches of this body and taper out there (y of the places). The source's lower branch reached 7 mm further back, through the bone of the anterior clinoid
# process: both branches are cut off at OCULOMOTOR_CUT, inside the new trunk
OCULOMOTOR_IN, OCULOMOTOR_LOW, OCULOMOTOR_CUT = ((-121.9, -123.1), (-121.2, -122.2, -123.2)), [(0, .8), (.55, .68), (.8, .58), (1, .33)], (-121.6, -121.5)
# ---- trochlear nerve: leaves the back of the brain stem just below the lower colliculus beside the midline, winds round the side of the peduncle above the pons and reaches the cavernous sinus [gray 56480, sp-cn4].
# These points replace the back part of the source's own shape, which ran through the inside of the pons
TROCHLEAR = [(3.0, -69.0, 1529.6), (4.6, -67.0, 1529.4), (8.0, -69.0, 1529.0), (11.0, -73.3, 1528.6), (15.2, -77.4, 1528.4), (17.0, -82.0, 1528.4), (16.9, -86.6, 1528.4), (14.9, -91.0, 1528.4), (12.6, -94.2, 1528.3), (11.2, -96.6, 1527.9), (11.2, -98.6, 1527.0), (12.6, -100.8, 1526.6), (15.0, -103.8, 1526.6)]

# ---- abducens nerve: from the furrow between pons and pyramid, up between pons and clivus, over the tip of the petrous bone below the posterior clinoid process, through the cavernous sinus on the outer side
# of the carotid, through the lower part of the superior orbital fissure to the inner face of the lateral rectus [gray 57362, sp-cn6]. Cross-section 0.67 square mm on average, 0.30 to 1.74 [bach-2025]
ABDUCENS = dict(pts=[(7.0, -80.6, 1502.8), (9.3, -82.7, 1503.2), (10.4, -85.0, 1506.0), (10.6, -88.4, 1509.8), (10.3, -92.3, 1513.6), (10.6, -95.4, 1517.0), (12.6, -98.9, 1519.6), (15.6, -103.5, 1521.0), (16.8, -109.0, 1523.0), (17.5, -114.6, 1525.2), (17.3, -120.4, 1526.9),
                     (19.0, -124.0, 1524.6), (22.4, -128.4, 1524.0), (26.4, -132.6, 1523.8), (29.6, -135.6, 1523.6)], r=[(0, .48), (.8, .46), (1, .38)])

# ---- vestibulocochlear nerve: from the lower edge of the pons just outside and behind the facial nerve, with it into the inner ear canal; at the bottom of the canal it parts into the cochlear and the vestibular
# nerve [gray 57803, sp-cn8]. Cross-sections 1.23 and 1.78 square mm [reimann-2024]
ACOUSTIC = dict(pts=[(15.6, -69.4, 1502.4), (17.2, -70.8, 1503.8), (19.3, -72.9, 1506.2), (22.0, -75.2, 1508.2), (25.2, -77.3, 1509.9), (28.6, -78.8, 1511.2), (31.6, -79.2, 1512.0)], r=[(0, .98), (.42, .98), (.68, .75), (1, .72)])     # runs on as the vestibular nerve
COCHLEAR = ([(24.4, -77.0, 1508.4), (27.4, -79.6, 1508.4), (30.0, -82.2, 1508.6)], [(0, .6), (1, .62)])

# ---- glossopharyngeal nerve: three rootlets from the groove behind the olive, below the facial and above the vagus nerve; through the jugular foramen in front of vagus and accessory nerve; between
# jugular vein and carotid, down on the outer side of the carotid under the styloid muscles, round the stylopharyngeus and between upper and middle constrictor to the root of the tongue [gray 57862, sp-cn9]
GLOSSO = dict(pts=[(13.6, -70.6, 1501.4), (17.4, -72.2, 1501.4), (20.8, -73.2, 1500.4), (23.4, -74.4, 1498.6), (24.8, -77.4, 1496.2), (25.6, -81.6, 1493.6), (25.8, -84.6, 1489.4), (26.7, -86.2, 1484.0), (28.4, -88.0, 1478.0), (29.4, -91.4, 1471.8), (28.2, -94.4, 1466.4), (26.2, -98.0, 1461.2), (25.6, -100.8, 1457.6),
                     (23.9, -104.9, 1456.6), (22.2, -105.3, 1453.4), (16.3, -106.2, 1452.3), (13.3, -109.5, 1449.1), (11.6, -117.0, 1450.4)], r=[(0, .6), (.12, .68), (.2, .8), (.26, .7), (.45, .62), (.8, .6), (1, .5)])
GLOSSO_ROOTS = [(10.6, -70.4, 1499.8), (11.8, -69.4, 1502.8)]                                                  # beside the middle one, which is the start of the nerve itself
GLOSSO_BRANCHES = {'to the tonsil': ([(15.6, -112.7, 1452.2)], [(0, .42), (1, .3)]),
                   'to the side of the tongue': ([(12.6, -118.0, 1453.4), (11.6, -122.6, 1457.6)], [(0, .42), (1, .3)]),
                   'to the pharynx': ([(24.6, -98.6, 1457.4), (19.0, -100.2, 1452.0), (15.6, -100.4, 1447.0)], [(0, .42), (1, .3)]),
                   'to the stylopharyngeus': ([(26.4, -93.6, 1467.4), (24.8, -95.2, 1464.8), (23.9, -97.4, 1462.2), (23.6, -98.8, 1460.6)], [(0, .4), (1, .3)]),
                   'to the carotid sinus': ([(27.8, -92.4, 1472.0), (26.3, -94.6, 1462.0), (24.9, -95.5, 1455.0), (24.4, -96.6, 1447.0), (24.8, -97.4, 1437.0), (24.6, -98.0, 1429.0)], [(0, .4), (1, .28)])}

GLOSSO_BACK = {'to the stylopharyngeus': 3.}                                                                    # how far a branch runs along inside the trunk before it leaves it

# ---- hypoglossal nerve: rootlets in a row from the groove between pyramid and olive, two bundles to the canal in the occipital bone, one nerve beyond it; behind the vagus nerve, down between jugular vein and
# carotid, round the occipital artery, across external carotid and lingual artery above the hyoid bone, under digastric tendon and stylohyoid, between mylohyoid and hyoglossus, forward into the genioglossus
# [gray 58380, sp-cn12]. About 1 mm wide inside the skull, 1.9 to 2.1 square mm in the neck [fenech-2025]
HYPO = dict(pts=[(5.6, -76.8, 1494.8), (8.4, -77.0, 1493.4), (11.4, -76.4, 1491.4), (15.4, -76.0, 1489.8), (19.0, -77.4, 1489.0), (22.6, -80.2, 1486.0), (24.2, -82.0, 1480.6), (26.2, -83.4, 1475.8), (27.4, -88.0, 1469.0), (27.2, -92.4, 1461.6), (26.6, -95.4, 1453.6), (26.6, -99.0, 1446.4), (25.8, -104.0, 1441.2), (23.2, -107.4, 1438.6), (18.8, -110.1, 1438.2), (16.5, -110.8, 1438.7),
                 (15.3, -114.7, 1440.4), (14.7, -116.8, 1442.1), (15.3, -119.0, 1443.2), (16.3, -123.2, 1442.7), (15.5, -124.3, 1442.8), (12.9, -131.6, 1441.4), (10.0, -139.0, 1441.2), (6.3, -146.6, 1443.0), (4.8, -154.0, 1448.4), (5.0, -160.0, 1453.4)], r=[(0, .3), (.035, .42), (.075, .52), (.125, .78), (.65, .78), (.77, .65), (1, .32)])      # begins as the upper bundle
HYPO_FREE = -128.                                                                                    # back of this place it lies free between tongue and mylohyoid, in front of it it sinks into the tongue
HYPO_BUNDLES = {'lower bundle': [(6.2, -74.0, 1487.4), (8.6, -74.6, 1488.2), (11.4, -75.4, 1489.2)]}
HYPO_ROOTS = {'hypoglossal': [(5.0, -77.6, 1497.4), (5.9, -75.9, 1492.4)], 'lower bundle': [(6.1, -75.0, 1490.2), (6.2, -73.0, 1484.6)]}
HYPO_BRANCHES = {'to styloglossus and hyoglossus': ([(14.0, -130.0, 1446.4), (12.4, -134.0, 1451.6)], [(0, .45), (1, .3)]),
                 'to the back of the genioglossus': ([(8.0, -136.6, 1440.4), (5.0, -139.6, 1441.0)], [(0, .45), (1, .3)]),
                 'to the upper tongue muscles': ([(8.8, -148.0, 1448.4), (8.8, -151.6, 1454.8)], [(0, .4), (1, .28)])}

# ---- grey communicating branches from the three neck ganglia of the sympathetic trunk to the front branches of C1 to C8: four from the upper, two from the middle, two from the lower ganglion [gray 58925 and 62245].
RAMI = {'C1': [(21.6, -96.0, 1468.4), (20.6, -89.0, 1472.6), (22.8, -80.6, 1473.0), (28.0, -77.6, 1472.0), (32.8, -77.6, 1469.8)],
        'C2': [(21.2, -96.0, 1463.0), (20.4, -88.0, 1462.0), (22.6, -80.0, 1460.4), (27.6, -73.6, 1459.0), (32.0, -70.4, 1457.0)],
        'C3': [(21.0, -94.6, 1454.0), (21.7, -91.4, 1449.4), (23.7, -88.8, 1446.0), (24.3, -84.4, 1443.4), (25.6, -79.6, 1441.4), (27.0, -76.4, 1440.4)],
        'C4': [(20.7, -95.1, 1450.4), (21.5, -92.0, 1444.4), (23.6, -90.0, 1440.0), (25.4, -87.4, 1436.6), (26.2, -84.0, 1432.0), (26.4, -79.8, 1426.8)],
        'C5': [(18.6, -91.9, 1397.6), (22.4, -89.6, 1400.8), (24.9, -87.0, 1404.4), (25.0, -83.8, 1407.6), (26.4, -81.8, 1410.0)],
        'C6': [(18.6, -92.0, 1394.6), (22.4, -89.2, 1392.6), (26.0, -85.4, 1391.4), (28.8, -83.2, 1391.8)],
        'C7': [(22.6, -80.0, 1363.4), (23.6, -80.6, 1370.0), (25.6, -79.6, 1376.0), (27.4, -78.8, 1380.6)],
        'C8': [(22.6, -79.0, 1361.6), (25.0, -78.6, 1364.0), (28.4, -75.8, 1366.4)]}

# ---- submandibular gland and duct: the greater part below the jaw on the outer side of the mylohyoid, reaching from the anterior belly of the digastric to the stylomandibular ligament, a tongue-like deep part round the
# back edge of the mylohyoid on to its upper side [gray 72024, sp-submandibular]. Duct about 5 cm long and 1.5 mm wide, forward between mylohyoid and hyoglossus, then between sublingual gland and genioglossus, to a papilla beside the frenulum of the tongue
DUCT = dict(pts=[(20.6, -119.6, 1443.6), (18.6, -123.6, 1446.4), (16.9, -128.6, 1446.8), (15.0, -133.6, 1445.8), (12.4, -138.0, 1444.6), (10.5, -142.0, 1444.0), (8.8, -146.0, 1443.8), (6.8, -150.0, 1443.7), (4.7, -154.0, 1444.0), (3.0, -158.4, 1445.4), (1.7, -162.6, 1447.8)], r=[(0, .75), (.92, .75), (1, .55)])
# balls (x, y, z, half-width) that flow into one another: the body of the gland, then its deep part; neighbours are cut out of it afterwards
GLAND = [(28.6, -110.6, 1440.0, 6.4), (25.8, -117.0, 1433.5, 9.6), (23.6, -125.0, 1431.2, 9.0), (19.2, -133.0, 1430.4, 5.6), (22.8, -118.0, 1444.6, 4.9), (18.8, -123.6, 1447.0, 2.8), (17.2, -127.6, 1447.8, 2.0), (30.6, -115.6, 1445.0, 5.0)]
GLAND_LINKS = ((0, 1, 2, 1, 0, 4, 5, 1, 0), (1, 2, 3, 4, 4, 5, 6, 7, 7))
GLAND_AVOID = r'bone|mandible|gums|teeth|tongue|mylohyoid|digastric|stylohyoid|pterygoid|masseter|platysma|artery|vein|nerve|lymph|pharynx|larynx|sternocleido|infrahyoid|geniohyoid|FJ3201'

# ---- parathyroid glands: two on each side on the back of the lobes of the thyroid, the upper pair at the level of the lower edge of the cricoid cartilage, the lower pair near the lower ends of the lobes [gray 80588]. (place, length x width x thickness, turned by degrees, how egg-shaped, how bent sideways): no two are alike
PARATHYROID = {'upper left': ((14.6, -91.8, 1386.4), (6.3, 4.1, 2.2), 12, .16, .10), 'upper right': ((-16.2, -91.6, 1386.0), (5.3, 3.7, 2.0), -18, -.12, .06), 'lower left': ((15.6, -93.2, 1365.0), (5.8, 3.4, 2.1), -8, -.20, -.12), 'lower right': ((-17.4, -94.4, 1364.6), (6.7, 4.0, 2.3), 20, .10, -.16)}

# ---- top of the spinal cord: 12.4 x 8.8 mm at the second cervical vertebra [sherman-1990], widening into the outline that the cut end of the brain stem has just above its lowest points
CORD = dict([('from', 1444.0), ('to', 1466.4), ('outline', 1467.0), ('inset', .7), ('c2', (6.1, 4.4)), ('rings', [1420., 1427., 1434., 1440., 1445., 1449., 1452., 1455., 1457.5, 1459.7, 1461.6, 1463.3, 1464.8, 1466.2, 1467.4])])
