"""Measures joints-lower.glb and reshaped.npz as they are on disk, among the rest of the body, and writes measure.json.

    python3 check.py                 everything (about three minutes)
    python3 check.py meshes sizes    only these chapters: meshes, sizes, ends, places, strays, overlaps, skin, reshaped

Millimetres, the body's own frame. The rest of the body is what tools/body_now.py shows, with the shapes that this piece bends or cuts in their new form, and with the new and reshaped parts of the neighboring pieces (OTHERS) as they are now.
"""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from kit import *
import glb

OWN = {n: weld(v * 1000, f, .001) for n, _, v, f in glb.meshes(f'{HERE}/joints-lower.glb')}
_d = np.load(f'{HERE}/reshaped.npz'); BENT = {k: (_d[k + '|v'] * 1000, _d[k + '|f']) for k in sorted({k.split('|')[0] for k in _d.files})}
OTHERS, NEW, GONE, THEIRS = ('pelvis-vessels', 'muscle-mends', 'belly'), {}, set(), {}
for _p in (f'{ROOT}/models/body/{x}/' for x in OTHERS):
    NEW.update({n: (v * 1000, f) for n, _, v, f in glb.meshes(_p + _p.split('/')[-2] + '.glb')}); GONE |= {s for q in json.load(open(_p + 'parts.json')) for s in q.get('in_place_of', [])}
    _d = np.load(_p + 'reshaped.npz'); THEIRS.update({k: (_d[k + '|v'] * 1000, _d[k + '|f']) for k in sorted({k.split('|')[0] for k in _d.files})})
_solid = {}


def rest(part):
    """a part of the body as it will be: with the shapes bent here and in the neighboring pieces, and with their new parts"""
    if part not in _solid:
        ms = [d[part] for d in (NEW, OWN) if part in d]
        for k, s in now.SHAPES.items():
            if s['part'] == part and k not in GONE: ms.append(next((d[q] for d in (BENT, THEIRS) for q in (k, k.rsplit(':', 1)[0]) if q in d), None) or (now.shape(k)[0] * 1000, now.shape(k)[1]))
        _solid[part] = Solid(*weld(*join(*ms)))
    return _solid[part]


def deep(S, q, reach=14.):
    """signed distance of points to a solid, below 0 inside; which side a point is on is settled by how often the surface winds round it, not by a single ray"""
    if not len(q): return np.zeros(0)
    d = abs(S(q, reach)[0]); return np.where(winding(S.v, S.f, q) > .5, -d, d)


def own_pieces(pid):
    """the separate bodies of one of our parts, each as (points, triangles)"""
    v, f = OWN[pid]; lab = pieces(len(v), f); out = []
    for i in np.unique(lab[f[:, 0]]): g = f[lab[f[:, 0]] == i]; u = np.unique(g); w = np.full(len(v), -1); w[u] = np.arange(len(u)); out.append((v[u], w[g]))
    return out


# Which body of a part is which: a place on it (left side), and what it must hold on to: bone (or the sheet of the sole) and about where
WHAT = {
    'knee-menisci': {'inner meniscus': ((38, -80, 372), [('tibia', (68, -100, 370)), ('tibia', (65.5, -70, 367))]), 'outer meniscus': ((108, -80, 372), [('tibia', (73.6, -90.6, 370)), ('tibia', (72, -76, 371))])},
    'cruciate-ligaments': {'anterior cruciate ligament': ((71, -93, 372), [('tibia', (71, -94, 371)), ('femur', (83, -70, 393))]), 'posterior cruciate ligament': ((71, -60, 362), [('tibia', (72, -59, 361)), ('femur', (65, -76, 384))])},
    'knee-collateral-ligaments': {'inner collateral ligament': ((48, -90, 330), [('femur', (34, -70, 402)), ('tibia', (63.5, -92.5, 304))]), 'outer collateral ligament': ((112, -68, 375), [('femur', (112, -75, 398)), ('fibula', (117.5, -69, 345))]), 'deep layer of the inner collateral ligament': ((36, -62, 386), [('femur', (35, -68, 387)), ('tibia', (37, -77, 359)), ('femur', (34.3, -68.3, 392.3))])},
    'patellar-ligament': {'patellar ligament': ((82, -118, 350), [('patella', (81, -112, 368)), ('tibia', (87, -114, 328))])},
    'sacrotuberous-ligaments': {'sacrotuberous ligament': ((54, -25, 790), [('sacrum', (28, -14, 838)), ('hip-bone', (49, -40, 770)), ('hip-bone', (53, -27, 870))]), 'sacrospinous ligament': ((40, -30, 818), [('sacrum', (22, -18, 830)), ('hip-bone', (47, -36, 819)), ('sacrum', (13, -11, 806)), ('sacrum', (7, -10, 818))])},
    'pubic-symphysis': {'disc of the symphysis': ((0, -118, 790), [('left-hip-bone', (5, -118, 790)), ('right-hip-bone', (-5, -118, 790))])},
    'obturator-membrane': {'obturator membrane': ((40, -80, 790), [('hip-bone', (30, -90, 790)), ('hip-bone', (52, -65, 785))])},
    'hip-ligaments': {'capsule of the hip': ((90, -100, 800), [('hip-bone', (75, -95, 830)), ('femur', (115, -85, 790))])},
    'ankle-ligaments': {'deltoid ligament': ((46, -80, -10), [('tibia', (50, -88, 1)), ('talus', (52, -72, -18)), ('talus', (60, -93, -23.5)), ('calcaneus', (56.5, -76, -26.5)), ('*navicular-bone-of-SIDE-foot', (61, -106, -16))]), 'anterior talofibular ligament': ((92, -78, -12), [('fibula', (96.4, -72.6, -13)), ('talus', (83.7, -87.5, -11.5))]), 'calcaneofibular ligament': ((92, -60, -28), [('fibula', (95, -63, -22)), ('calcaneus', (86, -52, -42))]),
                        'posterior talofibular ligament': ((78, -54, -15), [('fibula', (90, -58, -13)), ('talus', (70, -52, -16))]), 'anterior tibiofibular ligament': ((98, -78, 7), [('tibia', (94, -82, 12)), ('fibula', (99.6, -72, 2))]), 'posterior tibiofibular ligament': ((85, -52, 5), [('tibia', (78, -53, 10)), ('fibula', (91.5, -51, -1))])},
    'plantar-aponeurosis': {'plantar aponeurosis': ((95, -120, -68), [('calcaneus', (62, -48, -67))] + [(f'*proximal-phalanx-of-SIDE-{t}-toe', p) for t, ps in (('second', ((116.6, -191.2, -61), (119.8, -189.4, -64))), ('big', ((94.3, -195, -66), (101.6, -192.8, -66.5))), ('third', ((128.8, -181.9, -64), (132.6, -179.7, -64))), ('fourth', ((137.3, -170.7, -64), (141.3, -167.4, -66))), ('little', ((147.5, -157.3, -67.3), (150.3, -153, -68)))) for p in ps])},
    'ankle-retinacula': {'superior extensor retinaculum': ((88, -97, 27), [('fibula', (99.6, -67, 27)), ('tibia', (66, -95, 27))]), 'inferior extensor retinaculum': ((96, -115, 1), [('calcaneus', (92, -75, -30)), ('tibia', (58, -94, 10)), ('plantar-aponeurosis', (78.6, -105.4, -63.2))]), 'inferior fibular retinaculum': ((101, -66, -40), [('calcaneus', (93.6, -71, -36)), ('calcaneus', (94, -67.5, -42))]),
                         'flexor retinaculum': ((39, -58, -10), [('tibia', (46.9, -76.2, 10)), ('calcaneus', (49, -42, -41))]), 'superior fibular retinaculum': ((92, -46, -18), [('fibula', (100, -51, -14)), ('calcaneus', (75, -38, -41))])},
}
# December 29, 2026: ligaments.py made every ligament a part of its own. WAS: which part of build.py a new one was cut from; the sizes are still taken as for that one
_names = {'inner meniscus': 'medial-meniscus', 'outer meniscus': 'lateral-meniscus', 'anterior cruciate ligament': 'anterior-cruciate-ligament', 'posterior cruciate ligament': 'posterior-cruciate-ligament', 'inner collateral ligament': 'tibial-collateral-ligament', 'deep layer of the inner collateral ligament': 'tibial-collateral-ligament', 'outer collateral ligament': 'fibular-collateral-ligament'}
WAS = {}
for _old in ('knee-menisci', 'cruciate-ligaments', 'knee-collateral-ligaments', 'sacrotuberous-ligaments', 'ankle-ligaments'):
    for _n, _w in WHAT.pop(_old).items(): _k = _names.get(_n, _n.replace(' ', '-')); WAS[_k] = _old; WHAT.setdefault(_k, {})[_n] = _w
WHAT.update({
    'hip-joint-capsule': {'capsule of the hip': WHAT.pop('hip-ligaments')['capsule of the hip']},
    'iliofemoral-ligament': {'iliofemoral ligament': ((100, -105, 815), [('hip-bone', (88, -100, 838)), ('femur', (122, -92, 795))])},
    'pubofemoral-ligament': {'pubofemoral ligament': ((80, -100, 800), [('hip-bone', (66, -103, 806)), ('femur', (106, -88, 776))])},
    'ischiofemoral-ligament': {'ischiofemoral ligament': ((90, -55, 815), [('hip-bone', (84, -45, 818)), ('femur', (112, -66, 812))])},
    'plantar-calcaneonavicular-ligament': {'plantar calcaneonavicular ligament': ((64, -96, -29), [('calcaneus', (65, -89, -29)), ('*navicular-bone-of-SIDE-foot', (64, -102.5, -28))])},
    'inguinal-ligament': {'inguinal ligament': ((75, -152, 836), [('hip-bone', (128.6, -139.9, 892)), ('hip-bone', (24.4, -137.5, 801.2))])},
    'anterior-sacroiliac-ligament': {'anterior sacroiliac ligament': ((58, -66, 888), [('sacrum', (46, -64, 889)), ('hip-bone', (69, -73, 883))])},
    'posterior-sacroiliac-ligament': {'short posterior sacroiliac ligament': ((35, -20, 890), [('sacrum', (28.6, -29, 893)), ('hip-bone', (42.4, -15.6, 891))]), 'long posterior sacroiliac ligament': ((33.6, -9.4, 872), [('sacrum', (32, -9.6, 859.6)), ('hip-bone', (38, -8.8, 891))])},
    'ligament-of-head-of-femur': {'ligament of the head of the femur': ((63.4, -76.4, 811), [('femur', (69, -75.6, 820.5)), ('hip-bone', (62.6, -91, 802.4)), ('hip-bone', (65.6, -69.6, 797.4))])},
    'suprapatellar-bursa': {'suprapatellar bursa': ((87.6, -112, 421), [])}, 'prepatellar-bursa': {'prepatellar bursa': ((82, -122, 381), [])}, 'infrapatellar-bursa': {'deep infrapatellar bursa': ((88.6, -111, 350.8), [])}})
SACS = {'suprapatellar-bursa': ('femur', 'rectus-femoris', 'vastus-intermedius', 'vastus-lateralis', 'vastus-medialis'), 'prepatellar-bursa': ('patella', 'patellar-ligament', 'rectus-femoris'), 'infrapatellar-bursa': ('tibia', 'patellar-ligament')}                       # a bursa grips nothing: what it lies on or under
# Published sizes: from, to (the same twice where only a mean is given), and the source in sources.json; a/b: b within a
PUBLISHED = {
    'plantar calcaneonavicular ligament': {'length_mm': (15.7, 16.8, 'santiago2019'), 'middle_wide_mm': (12.5, 12.5, 'santiago2019'), 'middle_thick_mm': (2., 5., 'santiago2019: 4.4; ajoy2023: 2.5; mengiardi2016')}, 'inguinal ligament': {'length_mm': (127, 132, 'jo2016, sarna2020')},
    'short posterior sacroiliac ligament': {'length_mm': (21.7, 23.1, 'legoff2011')}, 'long posterior sacroiliac ligament': {'length_mm': (34.2, 37.9, 'legoff2011, moore2010'), 'middle_thick_mm': (1.2, 1.95, 'moore2010')},
    'ligament of the head of the femur': {'length_mm': (17.9, 29., 'perumal2019, chang2015'), 'middle_thick_mm': (2., 5., 'chang2015')},
    'suprapatellar bursa': {'high_mm': (12, 44, 'martino1992'), 'most_thick_mm': (1, 4, 'martino1992')}, 'prepatellar bursa': {'high_mm': (39.7, 39.7, 'aguiar2007'), 'wide_mm': (40.5, 40.5, 'aguiar2007'), 'most_thick_mm': (3.2, 3.2, 'aguiar2007')},
    'deep infrapatellar bursa': {'high_mm': (7.3, 25, 'aydingoz2004, viegas2007 filled'), 'wide_mm': (28.7, 28.7, 'viegas2007'), 'most_thick_mm': (2.1, 6, 'aydingoz2004, viegas2007 filled')},
    'disc of the symphysis': {'front_wide_mm': (3, 6, 'stolarczyk2021'), 'back_wide_mm': (3, 6, 'stolarczyk2021')},
    'inner meniscus': {'across_mm': (31.6, 31.6, 'beeler2020'), 'front_to_back_mm': (46.8, 46.8, 'beeler2020'), 'volume_mm3': (1674, 2424, 'barnes2026'), 'body_wide_mm': (7.9, 8.4, 'hamdan2020'), 'front_high_mm': (4.7, 5., 'hamdan2020'), 'front_wide_mm': (8.7, 8.7, 'hamdan2020')},
    'outer meniscus': {'across_mm': (31.7, 31.7, 'beeler2020'), 'front_to_back_mm': (35.3, 35.3, 'beeler2020'), 'volume_mm3': (1622, 2092, 'barnes2026'), 'body_wide_mm': (9.7, 10.5, 'hamdan2020, perelli2022'), 'body_high_mm': (5.6, 5.7, 'hamdan2020')},
    'anterior cruciate ligament': {'length_mm': (26, 38, 'runer2023'), 'middle_section_mm2': (30, 53, 'runer2023'), 'middle_wide_mm': (7, 12, 'sp-acl')}, 'posterior cruciate ligament': {'length_mm': (36, 38, 'winkler2021'), 'middle_section_mm2': (40, 60, 'winkler2021')},
    'inner collateral ligament': {'length_mm': (94.8, 94.8, 'laprade2007')}, 'outer collateral ligament': {'length_mm': (48.3, 66, 'means of chappell2014, shetty2021 and meister2000'), 'middle_wide_mm': (3.4, 5, 'meister2000, chappell2014, shetty2021'), 'above_thigh_bone_surface_mm': (22, 22, 'chappell2014'), 'below_shin_bone_surface_mm': (24.8, 24.8, 'chappell2014'), 'middle_thick_mm': (2.05, 2.57, 'chaware2021')},
    'patellar ligament': {'length_mm': (47, 49, 'aithal2021'), 'below_kneecap_wide_mm': (35, 35.6, 'aithal2021'), 'above_bump_wide_mm': (24.8, 26.2, 'aithal2021'), 'middle_thick_mm': (5.8, 5.9, 'aithal2021')},
    'sacrotuberous ligament': {'length_mm': (64, 94, 'hammer2009, aldabe2019'), 'middle_wide_mm': (18, 35, 'aldabe2019'), 'middle_thick_mm': (3, 4, 'aldabe2019')}, 'sacrospinous ligament': {'length_mm': (38, 38, 'hammer2009')},
    'anterior talofibular ligament': {'length_mm': (16.9, 20.4, 'tanaka2024, yang2021'), 'middle_wide_mm': (6, 10, 'golano2010')}, 'calcaneofibular ligament': {'length_mm': (15.2, 25.4, 'tanaka2024, mean ± standard deviation; golano2010: about 20'), 'middle_wide_mm': (6, 8, 'golano2010; tanaka2024: 7.4 ± 1.6'), 'middle_thick_mm': (.94, 8, 'tanaka2024: a flat 1.4 ± 0.5; golano2010: a cord, 6 to 8 mm through')},
    'superior extensor retinaculum': {'thick_mm/median': (.48, 1.36, 'pirri2024; numkarunarunrote2007: 0.9')}, 'inferior extensor retinaculum': {'thick_mm/median': (.62, 1.5, 'extensor2025; numkarunarunrote2007: roots 0.9 to 1.5'), 'stem_wide_mm': (7., 7.6, 'zhang2024'), 'stem_to_front_talofibular_ligament_mm': (6.5, 19., 'zeng2022; zhang2024: 12.1 to 12.9'), 'high_along_long_toe_extensor_mm': (16, 24.8, 'banu2024, mean ± standard deviation'), 'high_along_big_toe_extensor_mm': (23, 39.9, 'banu2024, mean ± standard deviation')}, 'inferior fibular retinaculum': {'thick_mm/median': (.32, .8, 'dangintawat2019a, mean ± standard deviation; numkarunarunrote2007: 0.8'), 'middle_wide_mm': (12.1, 16.9, 'dangintawat2019a, mean ± standard deviation')}, 'flexor retinaculum': {'thick_mm/median': (.64, 1., 'pirri2024, sun2024; numkarunarunrote2007: 0.9')}, 'superior fibular retinaculum': {'thick_mm/median': (.48, 1., 'pirri2024, mean ± standard deviation, in patients with rheumatoid arthritis; numkarunarunrote2007: 1.0')},
    'plantar aponeurosis': {'with_slips_mm': (136.9, 156., 'chen2014'), 'at the heel/wide_mm': (14.7, 16.2, 'chen2014'), 'at the heel/thick_mm': (2.65, 2.93, 'chen2014'), 'before it divides/wide_mm': (23.8, 29.9, 'chen2014'), 'half way/thick_mm': (2.09, 2.09, 'stecco2013')},
}
# Published places of attachment in the knee, from landmarks of these bones (left side): mm to the outer side, forwards, up. The joint line on the inner side is at z 362, 11 mm below the inner hump
KNEE = {'tip of the fibula': (107, -58.4, 359.1), 'inner epicondyle': (32, -72, 402.5), 'outer epicondyle': (112.4, -78, 396.5), 'inner hump of the shin bone': (62.9, -84.3, 372.8), 'outer hump of the shin bone': (75.5, -77.8, 373.6)}
PLACES = [('knee-collateral-ligaments', 'inner collateral ligament', 0, 'inner epicondyle', '3.2 up, 4.8 back', 'laprade2007'), ('knee-collateral-ligaments', 'inner collateral ligament', 1, 'inner hump of the shin bone', '61.2 below the joint line', 'laprade2007'), ('knee-collateral-ligaments', 'outer collateral ligament', 0, 'outer epicondyle', '1.4 up, 3.1 back', 'laprade2003'), ('knee-collateral-ligaments', 'outer collateral ligament', 1, 'tip of the fibula', '28.4 below', 'figueroa2021, after laprade2003'),
          ('knee-collateral-ligaments', 'deep layer of the inner collateral ligament', 0, 'inner epicondyle', '12.4 below, 5.1 back', 'laprade2026'), ('knee-collateral-ligaments', 'deep layer of the inner collateral ligament', 1, 'inner hump of the shin bone', '2.2 below the joint line', 'laprade2026'),
          ('knee-menisci', 'inner meniscus', 0, 'inner hump of the shin bone', '27.5 in front', 'laprade2014'), ('knee-menisci', 'inner meniscus', 1, 'inner hump of the shin bone', '9.6 back, 0.7 to the outer side', 'johannsen2012'), ('knee-menisci', 'outer meniscus', 0, 'outer hump of the shin bone', '14.4 in front and to the inner side', 'laprade2014'), ('knee-menisci', 'outer meniscus', 1, 'outer hump of the shin bone', '1.5 back, 4.2 to the inner side', 'johannsen2012')]


def bone(side, name): return rest(name[1:].replace('SIDE', side)) if name.startswith('*') else rest(name if name in now.PARTS else f'{side}-{name}')


def sides():
    for pid in OWN:
        side = 'left' if pid.startswith('left-') else 'right' if pid.startswith('right-') else 'mid'; yield pid, side, pid.split('-', 1)[1] if side != 'mid' else pid


def named(pid, side, base):
    """{name of a body: (points, triangles)} of one part"""
    ps = own_pieces(pid); m = [-1, 1, 1] if side == 'right' else [1, 1, 1]; out = {}
    for name, (at, _) in WHAT[base].items(): out[name] = min(ps, key=lambda p: np.linalg.norm(p[0] - A(*at) * m, axis=1).min())
    assert len({id(p[0]) for p in out.values()}) == len(ps) == len(out), (pid, len(ps)); return out


# ---------------------------------------------------------------- sizes
def along(v, f, a, b, k=15, skip=.12):
    """cuts square to the line from a to b: (length through the middles of the cuts from a to b, [area, breadth, thickness] of each cut)"""
    a, b = A(*a), A(*b); n = unit(b - a); mids, cuts = [], []
    for t in np.linspace(skip, 1 - skip, k):
        o = a + (b - a) * t; s = cut(v, f, o, n)
        if len(s): L = np.linalg.norm(s[:, 1] - s[:, 0], axis=1); mids.append((s.mean(1) * L[:, None]).sum(0) / L.sum()); cuts.append(section(v, f, o, n))
    p = np.vstack([a, *mids, b]); return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()), np.array(cuts), mids


def through(v, f, step=1., near=None, reach=3.):
    """how thick a shape is, measured straight through from points all over it (or only round one place along it): the 10th, 50th and 90th of a hundred"""
    q, i = G.scatter(v, f, np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1) / 2, step); t = v[f[i]]; n = unit(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]))
    if near is not None: k = abs((q - near[0]) @ near[1]) < reach; q, n = q[k], n[k]
    h = G.rays(v, f, q - n * .01, -n)[1]; h = h[h < 14]; return np.round(np.percentile(h, (10, 50, 90)), 2).tolist()


def grips(v, f, S, at, reach=16.):
    """where a shape goes into a bone near a place: area inside, greatest depth, middle of it"""
    ar = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1) / 2; q = G.scatter(v, f, ar, .35)[0]; q = q[np.linalg.norm(q - A(*at), axis=1) < reach]
    if not len(q): return dict(area_mm2=0., deepest_mm=None, gap_mm=None), None
    d = S(q, 8.)[0]; k = d < 0; share = ar.sum() / len(G.scatter(v, f, ar, .35)[0])
    return dict(area_mm2=round(float(k.sum() * share), 1), deepest_mm=round(float(-d.min()), 2) if k.any() else 0., gap_mm=round(float(max(d.min(), 0)), 2)), q[k].mean(0) if k.any() else q[d.argmin()]


def parts_of(s):
    """how many closed lines a cut (segments) consists of"""
    k = np.unique(np.round(s.reshape(-1, 3), 5), axis=0, return_inverse=True)[1].reshape(-1, 2); return len(np.unique(pieces(k.max() + 1, k[:, [0, 1, 1]])))


def chapter_meshes():
    out = {pid: audit(*OWN[pid]) for pid in OWN}; out['all'] = dict(parts=len(OWN), triangles=sum(a['triangles'] for a in out.values()), every_one_closed=all(a['closed'] and a['one_way'] and a['outward'] for a in out.values()), crossings=sum(a['crossings'] for a in out.values()), smallest_mm2=min(a['smallest_mm2'] for a in out.values())); return out


def chapter_ends():
    out = {}
    for pid, side, base in sides():
        for name, (v, f) in named(pid, side, base).items():
            for b, at in WHAT[base][name][1]:
                m = [-1, 1, 1] if side == 'right' else [1, 1, 1]; S = rest(b) if side == 'mid' else bone(side, b); g, c = grips(v, f, S, A(*at) * m, 9. if WAS.get(base, base) in ('ankle-ligaments', 'plantar-aponeurosis', 'ankle-retinacula', 'knee-menisci', 'plantar-calcaneonavicular-ligament', 'posterior-sacroiliac-ligament', 'ligament-of-head-of-femur') else 16.); g['middle'] = np.round(c, 1).tolist(); out[f'{pid}: {name}, {b.replace("*", "").replace("SIDE", side)} at {tuple(int(round(x)) for x in A(*at) * m)}'] = g
    return out


def chapter_places():
    out = []
    for pid, side, base in sides():
        P = named(pid, side, base); m = A(-1, 1, 1) if side == 'right' else A(1, 1, 1)
        for b, name, i, mark, said, src in PLACES:
            if b == WAS.get(base) and name in P: bn, at = WHAT[base][name][1][i]; d = grips(*P[name], bone(side, bn), A(*at) * m, 9. if b == 'knee-menisci' else 16.)[1] * m - A(*KNEE[mark]); out.append({'part': pid, 'end': f'{name}, {bn}', 'from': mark, 'here_mm': f'{d[0]:+.1f} to the outer side, {-d[1]:+.1f} forwards, {d[2]:+.1f} up', 'published_mm': f'{said} ({src})'})
    return out


def along_tendon(v, f, T, x, m):
    """how high a band is along the edge of a tendon that runs down under it (at x mm from the middle of the body, where it enters), from its upper to its lower border"""
    c = tapes(T.v, T.f, .6) * m; c = c[(c[:, 2] < 25) & (c[:, 2] > -40)]; S = Solid(v * m, f[:, ::-1] if m[0] < 0 else f); d, g = S(c); k = d < 1.2; c, g = c[k], g[k].mean(0)
    way = np.linalg.svd(c - c.mean(0), full_matrices=False)[2][0]; q = c[abs(c[:, 0] - x) < 1].mean(0); s = cut(S.v, S.f, q, np.cross(way, unit(g - (g @ way) * way))); return round(float(np.ptp(s[np.linalg.norm(s.mean(1) - q, axis=1) < 45] @ way)), 1)


def stem(v, f, m, F, lig):
    """the stem of the Y, cut square to its course every 2 mm from the heel bone on: how wide it is at the point nearest to the start of the front ligament from fibula to talus, how far that is, and how wide where it is narrowest"""
    v, f = v * m, f[:, ::-1] if m[0] < 0 else f; start = grips(*lig, F, A(96.4, -72.6, -13) * m, 9.)[1] * m; line = curve(A((89.8, -73, -31.2), (99.4, -82.8, -19.6), (107, -90.8, -10)), 14); way = np.gradient(line, axis=0); wide = []
    for o, n in zip(line, way): s = cut(v, f, o, unit(n)); s = s[np.linalg.norm(s.mean(1) - o, axis=1) < 9].reshape(-1, 3); wide.append((np.ptp(s @ np.linalg.svd(s - s.mean(0), full_matrices=False)[2][0]), np.linalg.norm(s - start, axis=1).min()))
    w = np.array(wide)[1:-1]; i = w[:, 1].argmin(); return dict(stem_wide_mm=round(float(w[i, 0]), 1), stem_to_front_talofibular_ligament_mm=round(float(w[i, 1]), 1), stem_narrowest_mm=round(float(w[:, 0].min()), 1))


def chapter_strays(least=.1, reach=3.):
    """Bone that a body of ours runs into more than 3 mm away from the places where it is meant to hold on (WHAT). Such a place is the patch at least .5 mm deep in that bone nearest to the point listed."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    bones = {s['part'] for s in now.SHAPES.values() if s['material'] == 'bone'}; out = []; tie = lambda p: connected_components(coo_matrix((np.ones(len(e := cKDTree(p).query_pairs(reach, output_type='ndarray'))), (e[:, 0], e[:, 1])), (len(p),) * 2), directed=False)[1]
    for pid, side, base in sides():
        m = A(-1, 1, 1) if side == 'right' else A(1, 1, 1)
        for name, (v, f) in named(pid, side, base).items():
            q = tapes(v, f, .5); each = float(np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1).sum() / 2 / len(q)); held = [(b[1:].replace('SIDE', side) if b.startswith('*') else b if b in now.PARTS else f'{side}-{b}', A(*at) * m) for b, at in WHAT[base][name][1]]
            for b in [b for b, _ in around(q[::4], 6.) if b in bones]:
                d = deep(rest(b), q); p, h = q[d < -least], q[d < -.5]
                if len(h) and any(x == b for x, _ in held): lab = tie(h); grip = np.concatenate([h[lab == lab[np.linalg.norm(h - at, axis=1).argmin()]] for x, at in held if x == b]); p = p[cKDTree(grip).query(p)[0] > reach]
                if len(p):
                    lab = tie(p)
                    for i in np.unique(lab): w = p[lab == i]; e = -deep(rest(b), w); out.append(dict(part=pid, body=name, bone=b, depth_mm=round(float(e.max()), 2), area_mm2=round(len(w) * each, 1), at=np.round(w[e.argmax()], 1).tolist()))
    return sorted(out, key=lambda o: -o['depth_mm'])


def chapter_sizes():
    out = {}
    for pid, side, base in sides():
        m = A(-1, 1, 1) if side == 'right' else A(1, 1, 1); R = out.setdefault(pid, {}); P = named(pid, side, base)
        for name, (v, f) in P.items():
            r = R[name] = {'volume_mm3': round(G.volume(v, f), 0)}; ends = WHAT[base][name][1]; was = WAS.get(base, base)
            if base in SACS: r.update(high_mm=round(np.ptp(v[:, 2]), 1), wide_mm=round(np.ptp(v[:, 0]), 1), most_thick_mm=through(v, f, 1.)[2], nearest_mm={q: round(float(abs(bone(side, q)(v)[0]).min()), 2) for q in SACS[base]})
            elif was == 'knee-menisci':
                r.update(across_mm=round(np.ptp(v[:, 0]), 1), front_to_back_mm=round(np.ptp(v[:, 1]), 1)); c = (A(66, -80, 372) if 'inner' in name else A(88, -80, 373)) * m
                for lab, w in (('body', (-1, 0) if 'inner' in name else (1, 0)), ('front', (-.5, -.87) if 'inner' in name else (.4, -.92)), ('back', (-.4, .92) if 'inner' in name else (.4, .92))):
                    w = A(*w, 0) * m; n = np.cross(w, A(0, 0, 1)); s = cut(v, f, c, n); s = s[((s - c) @ w).min(1) > 0]; r[f'{lab}_wide_mm'], r[f'{lab}_high_mm'] = round(np.ptp((s - c) @ w), 1), round(np.ptp(s[..., 2]), 1)
            elif was in ('cruciate-ligaments', 'knee-collateral-ligaments', 'patellar-ligament', 'sacrotuberous-ligaments', 'ankle-ligaments', 'plantar-calcaneonavicular-ligament', 'inguinal-ligament', 'posterior-sacroiliac-ligament', 'ligament-of-head-of-femur') and name != 'deltoid ligament':
                (ba, pa), (bb, pb) = ends[:2]; a, b = [grips(v, f, bone(side, x), A(*p) * m)[1] for x, p in ((ba, pa), (bb, pb))]; L, c, mid = along(v, f, a, b); k = len(c) // 2
                r.update(length_mm=round(L, 1), middle_section_mm2=round(float(c[k, 0]), 1), middle_wide_mm=round(float(c[k, 1]), 1), middle_thick_mm=round(float(min(through(v, f, .6, (mid[k], unit(b - a)))[2], c[k, 2])), 2), wide_from_to_mm=[round(float(c[0, 1]), 1), round(float(c[-1, 1]), 1)])
                if name == 'outer collateral ligament': r.update(above_thigh_bone_surface_mm=round(float(a[2] - 372.9), 1), below_shin_bone_surface_mm=round(float(372.2 - b[2]), 1))
                if base == 'patellar-ligament': r.update({k: round(float(section(v, f, A(84, -114, z) * m, A(0, 0, 1))[1]), 1) for k, z in (('below_kneecap_wide_mm', 358), ('above_bump_wide_mm', 332))})
            elif base == 'pubic-symphysis':
                r.update(high_mm=round(np.ptp(v[:, 2]), 1), front_to_back_mm=round(np.ptp(v[:, 1]), 1)); s = cut(v, f, A(0, 0, 791), A(0, 0, 1)); y = s[..., 1]; w = lambda t: np.ptp([p[0] + (q[0] - p[0]) * (t - p[1]) / (q[1] - p[1]) for p, q in s if (p[1] < t) != (q[1] < t)]); r.update(front_wide_mm=round(float(w(y.min() + 4)), 1), back_wide_mm=round(float(w(y.max() - 4)), 1))
            elif base == 'plantar-aponeurosis':
                for lab, o, n in (('at the heel', (68.5, -53, -68), (.33, -.944, 0)), ('half way', (89, -106, -68), (.4, -.917, 0)), ('before it divides', (104, -138, -68), (.42, -.907, 0))): a, w, t = section(v, f, A(*o) * m, A(*n) * m); r[lab] = dict(section_mm2=round(float(a), 1), wide_mm=round(float(w), 1), thick_mm=through(v, f, .6, (A(*o) * m, unit(A(*n) * m)))[2])
                heel, toe = [grips(v, f, bone(side, ends[k][0]), A(*ends[k][1]) * m, 9.)[1] for k in (0, 1)]; way = unit(toe - heel); r['with_slips_mm'] = round(float(np.linalg.norm(toe - heel)), 1)
                r['to_the_division_mm'] = next(d for d in range(60, 150) if parts_of(cut(v, f, heel + way * d, way)) > 1)
            else:                                                                                                   # sheets: how thick, measured straight through
                r['thick_mm'] = dict(zip(('10%', 'median', '90%'), through(v, f, 2.))); r['size_mm'] = np.round(np.ptp(v, axis=0), 0).tolist()
                if name == 'superior extensor retinaculum': r['high_mm'] = [round(float(np.ptp(cut(v, f, A(x, 0, 0) * m, A(1, 0, 0))[..., 2])), 1) for x in (70, 80, 90)]
                if name == 'inferior extensor retinaculum': r.update(high_along_long_toe_extensor_mm=along_tendon(v, f, rest(f'{side}-extensor-digitorum-longus'), 92.5, m), high_along_big_toe_extensor_mm=along_tendon(v, f, rest(f'{side}-extensor-hallucis-longus'), 85.5, m), **stem(v, f, m, rest(f'{side}-fibula'), named(f'{side}-anterior-talofibular-ligament', side, 'anterior-talofibular-ligament')['anterior talofibular ligament']))
                if name == 'inferior fibular retinaculum': o, d, r_, u = A(98, -66, -42) * m, unit(A(.33, -.76, -.56) * m), A(.92, .4, 0) * m, unit(A(.22, -.51, .83) * m); o = o + 4 * u; q = cut(v, f, o, u); r['middle_wide_mm'] = round(float(np.ptp(q[(q.mean(1) - o) @ r_ > 0] @ d)), 1)     # where it runs over the two tendons, along these
            r['against_published'] = {}
            for q, (lo, hi, src) in PUBLISHED.get(name, {}).items():
                x = r
                for step in q.split('/'): x = x[step]
                r['against_published'][q] = f'{x} here, {lo}{"" if lo == hi else f" to {hi}"} published ({src}): ' + ('within' if lo <= x <= hi else f'{100 * (x / (lo if x < lo else hi) - 1):+.0f} %')
    return out


# ---------------------------------------------------------------- overlaps
def chapter_overlaps(least=.5):
    """how deep any other part of the body lies in one of ours, or ours in it"""
    out = []; own = {pid: Solid(*OWN[pid]) for pid in OWN}
    for pid, side, base in sides():
        O = own[pid]; mine = tapes(O.v, O.f, .8); lo, hi = O.box[0] - 1, O.box[1] + 1; near = [q for q, _ in around(mine, 2.5)] + [q for q in NEW] + [now.SHAPES[k]['part'] for k in THEIRS if k in now.SHAPES] + [q for q in OWN if q != pid]
        for q in dict.fromkeys(near):
            S = own[q] if q in OWN else rest(q)
            if (S.box[0] > hi).any() or (S.box[1] < lo).any(): continue
            k = ((mine > S.box[0]) & (mine < S.box[1])).all(1); d = deep(S, mine[k]); t = S.v[S.f]; k2 = ((t.max(1) > lo) & (t.min(1) < hi)).all(1); other = tapes(S.v, S.f[k2], .8) if k2.any() else np.zeros((0, 3)); other = other[((other > lo) & (other < hi)).all(1)]; e = deep(O, other)
            a, b = (float(-d.min()) if len(d) else -9), (float(-e.min()) if len(e) else -9)
            if max(a, b) >= least: w = mine[k][d.argmin()] if a >= b else other[e.argmin()]; out.append(dict(part=pid, other=q, depth_mm=round(max(a, b), 2), ours_in_it_mm=round(max(a, 0), 2), it_in_ours_mm=round(max(b, 0), 2), area_mm2=round(float((d < -.1).sum()) * .64, 0), at=np.round(w, 0).astype(int).tolist(), bone=bool(q in now.PARTS and 'skeletal' in now.PARTS[q]['systems'] or q in OWN)))
        print(pid, time.strftime('%X'), flush=True)
    return sorted(out, key=lambda o: -o['depth_mm'])


def chapter_skin():
    """The skin of the source is a wall 2 mm thick round a hollow. A body of ours that never comes within a millimetre of that wall is inside or outside as a whole, so 5 of its points are tested; where it comes nearer, every point is
    (15 rays: most cross no wall or both walls twice: outside; most cross an odd number of walls: in the wall itself)."""
    K = rest('skin'); w = unit(np.random.default_rng(1).normal(size=(15, 3))); out = {}
    for pid in OWN:
        d_, q_, o_, w_ = [], 0, 0, []
        for v, f in own_pieces(pid):
            q = tapes(v, f, 1.2); d = abs(K(q)[0]); k = np.unique(np.r_[np.nonzero(d < 1.)[0], np.linspace(0, len(q) - 1, 5).astype(int)]); n = np.array([G.rays(K.v, K.f, q[k], x)[0] for x in w]); wall = (n % 2 == 1).sum(0) > 7; o_ += int(((n % 4 == 0).sum(0) > 7).sum()); w_ += d[k][wall].tolist(); q_ += len(q); d[k[wall]] = 99; d_.append(d.min())
        out[pid] = dict(points=q_, outside=o_, in_the_wall=len(w_), deepest_in_the_wall_mm=round(max(w_, default=0.), 2), nearest_to_the_wall_mm=round(float(min(d_)), 2)); print(pid, out[pid], flush=True)
    return out


def chapter_reshaped():
    out = {}
    for k, (v, f) in BENT.items():
        if k in now.SHAPES: part, (v0, f0) = now.SHAPES[k]['part'], now.shape(k)
        elif ':' in k: part = k.split(':')[1]; v0, f0 = now.part(part)
        else: part = 'a stump of the iliac veins, joined to them later'; v0, f0 = source(k); v0 = v0 / 1000
        v0 = v0 * 1000; a = audit(*weld(v, f)); out[k] = dict(part=part, triangles_before=len(f0), triangles=len(f), closed=a['closed'], outward=a['outward'], crossings=a['crossings'], crossings_before=audit(*weld(v0, f0))['crossings'], most_moved_mm=round(float(np.linalg.norm(v[f] - v0[f0], axis=2).max()), 2) if len(f) == len(f0) else None, farthest_out_of_the_old_shape_mm=round(float(Solid(v0, f0)(v)[0].max()), 2))
    return out


if __name__ == '__main__':
    path = f'{HERE}/measure.json'; res = json.load(open(path)) if os.path.exists(path) else {}
    for c in sys.argv[1:] or ['meshes', 'sizes', 'ends', 'places', 'strays', 'overlaps', 'skin', 'reshaped']:
        res[c] = globals()['chapter_' + c](); json.dump(res, open(path, 'w'), indent=1); print('CHAPTER', c, time.strftime('%X'), flush=True)
