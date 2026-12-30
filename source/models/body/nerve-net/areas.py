"""Which nerve serves which piece of skin: the areas of Gray's plates (plates.py) laid over the outer face of this body.
A point of the skin finds its place on a plate by its height between known bones and by how far it lies between the two edges of the limb."""
import os, re

import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

import body
from plates import P

MID = -.65
HEAD, NECK, TRUNK, ARM, HAND, LEG, FOOT = range(7)
KIND = [(r'atlas|axis|cervical vertebra|hyoid|cricoid|thyroid|arytenoid|corniculate|left cuneiform cart|right cuneiform cart', NECK), (r'humerus|radius|ulna', ARM),
        (r'metacarp|finger|thumb|capitate|hamate|lunate|pisiform|scaphoid|trapez|triquetral', HAND), (r'femur|patella|tibia|fibula', LEG),
        (r'metatars|toe|calcaneus|cuboid|cuneiform bone|navicular|talus|foot', FOOT),
        (r'rib|costal|thoracic|lumbar|sacrum|clavicle|scapula|sternum|manubrium|xiphoid|hip bone|coccyx', TRUNK)]
DIGIT = ['thumb|big toe|first meta', 'index|second toe|second meta', 'middle finger|third toe|third meta', 'ring|fourth toe|fourth meta', 'little|fifth meta']


def within(poly, q):
    """points q inside a polygon"""
    a = np.asarray(poly, float); b = np.roll(a, -1, 0); x, y = q[:, :1], q[:, 1:]
    c = (a[:, 1] > y) != (b[:, 1] > y); t = a[:, 0] + (y - a[:, 1]) / np.where(b[:, 1] == a[:, 1], 1e-9, b[:, 1] - a[:, 1]) * (b[:, 0] - a[:, 0]); return (c & (x < t)).sum(1) % 2 == 1


def edge(poly, q):
    """distance from points q to the outline of a polygon"""
    a = np.asarray(poly, float); w = np.roll(a, -1, 0) - a; t = np.clip(((q[:, None] - a) * w).sum(2) / np.maximum((w * w).sum(1), 1e-9), 0, 1); return np.linalg.norm(q[:, None] - a - t[..., None] * w, axis=2).min(1)


class Body:
    """the skin with everything the net asks of it"""
    def __init__(s):
        s.v, s.n, s.f = body.skin(); v = s.v; s.side = np.where(v[:, 0] > MID, 1, -1); s.x = (v[:, 0] - MID) * s.side; s.z = v[:, 2]
        k = body.kept('near-bone', s._near); s.region, s.digit, s.segment, s.toBone = k['region'].astype(int), k['digit'].astype(int), k['segment'].astype(int), k['d']
        # below the shoulder arm and chest touch: the crease between them parts them, and further down the way their skin faces
        s.armpit, s.pitX = 1240., 170.; w = np.isin(s.region, (ARM, TRUNK)) & (s.z < s.armpit) & (s.z > 960) & (s.x > 130) & (s.x < 195); c = np.interp(s.z, [960, 1135, 1240], [172, 152, 170])
        s.region[w] = np.where((s.n[w, 0] * s.side[w] < 0) & (s.x[w] > c[w] - 12) | (s.x[w] > c[w] + 9), ARM, TRUNK)
        w = np.isin(s.region, (ARM, HAND)) & (s.z < 960) & (s.x < 197) & ((s.n[:, 0] * s.side > 0) | (s.z < 700)); s.region[w] = np.where(s.z[w] < 760, LEG, TRUNK); s.digit[w] = s.segment[w] = 0; s.marks(); s.edges(); s.areas()

    def _near(s):
        P_, K, D, S = [], [], [], []
        for e in body.geom.shapes(kinds=['bones'], exclude='artery|vein') + body.geom.shapes('^(manubrium|body of sternum|xiphoid process)$'):
            q = body.bp3d.arrays(e)[0] * 1000; n = e['name'].lower(); k = next((k for r, k in KIND if re.search(r, n)), HEAD); d = next((i + 1 for i, r in enumerate(DIGIT) if re.search(r, n)), 0) if k in (HAND, FOOT) else 0
            g = 4 if 'distal ph' in n else 3 if 'middle ph' in n else 2 if 'proximal ph' in n else 1 if 'meta' in n else 0; P_.append(q); K += [k] * len(q); D += [d] * len(q); S += [g] * len(q)
        d, i = cKDTree(np.vstack(P_)).query(s.v, workers=-1); return dict(region=np.array(K, np.int8)[i], digit=np.array(D, np.int8)[i], segment=np.array(S, np.int8)[i], d=d.astype(np.float32))

    def marks(s):
        """heights known on the plates and on this body"""
        V = body.verts; hip = np.vstack([V('Left hip bone'), V('Right hip bone')]); top = hip[hip[:, 2] > 870]; m = {}
        m['crest'] = hip[:, 2].max() + 8; m['front spine'] = top[top[:, 1].argmin(), 2]; m['back spine'] = top[top[:, 1].argmax(), 2]; m['crotch'] = hip[:, 2].min() - 5; m['fold'] = hip[:, 2].min() - 14
        m['knee'] = (V('Left femur')[:, 2].min() + V('Left tibia')[:, 2].max()) / 2; m['ankle'] = (V('Left tibia')[:, 2].min() + V('Left fibula')[:, 2].min()) / 2
        a = s.v[(s.region == ARM) | (s.region == TRUNK)]; o = np.abs(a[:, 0] - MID) > 165; m['shoulder'] = a[o, 2].max() + 6; m['elbow'] = V('Left radius')[:, 2].max(); m['wrist'] = V('Left radius')[:, 2].min(); a = V('Left zygomatic bone'); m['cheek arch'] = a[a[:, 1] > a[:, 1].max() - 3, 2].max(); s.mark = m

    def edges(s):
        """per 4 mm of height: the outermost and innermost x of trunk with legs, of the legs alone, of the arms; and the y where front turns into back"""
        s.zs = np.arange(-80, 1645, 4.); n = len(s.zs); s.E = {}
        limb = dict(arm=np.isin(s.region, (ARM, HAND)), leg=np.isin(s.region, (LEG, FOOT)), trunk=np.isin(s.region, (TRUNK, LEG, FOOT, NECK, HEAD)))
        for k, ok in limb.items():
            for sg in (1, -1):
                i = np.flatnonzero(ok & (s.side == sg)); b = np.clip(np.round((s.z[i] + 80) / 4).astype(int), 0, n - 1); o = np.lexsort((s.x[i], b)); i, b = i[o], b[o]; st = np.searchsorted(b, np.arange(n + 1)); r = np.full((n, 5), np.nan)
                for j in range(n):
                    w = i[st[j]:st[j + 1]]
                    if len(w) > 20: m = max(2, len(w) // 40); y = s.v[w, 1]; r[j] = s.x[w[0]], s.x[w[-1]], np.median(y[:m]), np.median(y[-m:]), (y.min() + y.max()) / 2
                g = ~np.isnan(r[:, 0]); r = np.stack([gaussian_filter1d(np.interp(s.zs, s.zs[g], r[g, c]), 1.5) for c in range(5)], 1); s.E[k, sg] = r

    def place(s, plate, i):
        """where the skin points i (all of one side) lie on a plate, in its pixels; and whether they face the side the plate shows"""
        g = P[plate]; sg = s.side[i[0]]; z = s.z[i]; x = s.x[i]; y = np.interp(z, *_line([(s.mark[m], u) for u, m in g['y']])); limb = 'arm' if g['view'][:3] == 'arm' else 'leg'
        if limb == 'leg': (u1, a), (u2, b) = g['y'][:2]; y = y - np.maximum(z - s.mark[a], 0) * (u2 - u1) / (s.mark[a] - s.mark[b])          # above the topmost mark the plate goes on
        at = lambda k, c: np.interp(z, s.zs, s.E[k, sg][:, c]); L = np.interp(y, *zip(*g['left'])); R = np.interp(y, *zip(*g['right'])); front = 'front' in g['view']; out, inn = (L, R) if front else (R, L)      # outer and inner edge on the plate
        if limb == 'arm':
            up = z > s.armpit; xo = np.where(up, np.maximum(at('arm', 1), at('trunk', 1)), at('arm', 1)); xi = np.where(up, s.pitX, at('arm', 0)); t = (x - xi) / np.maximum(xo - xi, 5); X = inn + t * (out - inn)
            X = np.where(up & (x < xi), g['middle'] + x / np.maximum(xi, 1) * (inn - g['middle']), X); turn = np.where(up, at('trunk', 4) + (at('arm', 3) - at('trunk', 4)) * np.clip(x / xo, 0, 1), at('arm', 2) + (at('arm', 3) - at('arm', 2)) * np.clip(t, 0, 1))
        else:
            up = z > s.mark['crotch' if front else 'fold']; xo = at('trunk', 1); xi = np.where(up, 0, at('leg', 0)); t = (x - xi) / np.maximum(xo - xi, 5); X = np.where(up, g['middle'], inn); X = X + t * (out - X)
            turn = np.where(up, at('trunk', 4) + (at('trunk', 3) - at('trunk', 4)) * np.clip(t, 0, 1), at('leg', 2) + (at('leg', 3) - at('leg', 2)) * np.clip(t, 0, 1))
        return np.stack([X, y], 1), (s.v[i, 1] < turn) == front

    def onhead(s, i):
        """the same for the side view of the head"""
        m = np.array([(-205, 1487), (-183, 1536), (-184, 1547), (-78, 1641), (24, 1552), (-88, 1506), (-172, 1456), (-186, 1427), (-172, 1410), (-103, 1430), (-157, 1517), (-16, 1440), (-138, 1402)], float)
        return RBFInterpolator(m, np.array(P[784]['marks'], float), kernel='thin_plate_spline', smoothing=20.)(s.v[i][:, 1:])

    def label(s, plate, i, q, ok, names):
        """areas of a plate for points lying at q on it; what falls between two areas goes to the nearer one"""
        A = P[plate]['areas']; lab = np.full(len(i), -1); d = np.full(len(i), 1e9)
        for k, poly in A.items():
            w = within(poly, q); e = np.where(w, 0, edge(poly, q)); c = e < d; lab[c] = names(k); d[c] = e[c]
        return np.where(ok & (d < 6), lab, -1)

    def areas(s):
        s.names = []
        def nm(k):
            if k not in s.names: s.names.append(k)
            return s.names.index(k)
        v = s.v; s.area = np.full(len(v), -1); r, z, x = s.region, s.z, s.x
        for sg in (1, -1):
            i = np.flatnonzero((s.side == sg) & (np.isin(r, (ARM, HAND)) | ((z > s.armpit) & (r == TRUNK))))
            for p in (812, 814):
                q, ok = s.place(p, i); l = s.label(p, i, q, ok, nm); l[(z[i] > s.armpit) & (x[i] < s.pitX - 6) & ~np.isin(l, [nm('supraclavicular'), nm('axillary')])] = -1; s.area[i[l >= 0]] = l[l >= 0]
            i = np.flatnonzero((s.side == sg) & np.isin(r, (TRUNK, LEG, FOOT)) & (z < s.mark['crest'] + 45))
            for p in (826, 831): q, ok = s.place(p, i); l = s.label(p, i, q, ok, nm); s.area[i[l >= 0]] = l[l >= 0]
        from flesh import pieces
        i = np.flatnonzero(np.isin(r, (HEAD, NECK)) | ((r == TRUNK) & (z > 1345) & (x < 75))); q = s.onhead(i); l = s.label(784, i, q, np.ones(len(i), bool), nm); s.area[i] = l; line = np.mean([max(p[:, 2].max() for _, p, _ in pieces(f'{a}-{m}')) for a in ('left', 'right') for m in ('trapezius', 'sternocleidomastoid', 'splenius')])
        s.area[i[(l == nm('neck back')) & (z[i] > line)]] = nm('head back')                       # the upper line of the back of the skull, where the neck muscles end, parts the nerve of C2 from that of C3 (Gray pp. 922 to 923)
        s.area[i[(l == nm('maxillary')) & (z[i] > s.mark['cheek arch'] + 6) & (v[i, 1] > -143)]] = nm('temple')
        for sg, sd in ((1, 'left'), (-1, 'right')):                                               # the skin over the parotid gland and the angle of the jaw belong to the neck plexus (Gray p. 927)
            g = np.vstack([p for _, p, _ in pieces(f'{sd}-parotid-gland')]); b = np.round(g[:, 2] / 6); y0 = np.median([g[b == c, 1].min() for c in np.unique(b)]); top = s.mark['cheek arch'] - 11; j = body.verts('Mandible'); j = j[j[:, 0] * sg > 0]; j = j[(j[:, 1] - j[:, 2] * .8).argmax()]      # y0: its front edge without the duct
            k = np.flatnonzero((s.side == sg) & (s.area == nm('mandibular')) & (x > 20)); s.area[k[within([(0, top), (y0 + 10, top), (y0, top - 9), (y0, j[2]), (y0 + 9, j[2] - 14), (y0 + 9, j[2] - 60), (0, j[2] - 60)], v[k][:, 1:])]] = nm('neck front')
            # of what the neck plexus has, the skin over the gland, the angle of the jaw, the ear and the bone behind it belong to the great auricular nerve, behind the ear upwards to the lesser occipital, the rest to the transverse one (Gray pp. 926 to 927)
            k = np.flatnonzero((s.side == sg) & (s.area == nm('neck front'))); k = k[z[k] > np.interp(v[k, 1], [j[1] - 30, j[1], -62, -30], [j[2] - 8, j[2] - 14, 1450, 1468])]; s.area[k] = np.where((v[k, 1] > -72) & (z[k] > 1486), nm('lesser occipital'), nm('great auricular'))
        # what no plate has claimed on the trunk: front, side and back branches of the rib nerves and the back branches of the spinal nerves
        i = np.flatnonzero((s.area < 0) & np.isin(r, (TRUNK, NECK, LEG, ARM)) & (z < 800)); h = np.flatnonzero((s.area >= 0) & (z < 830)); s.area[i] = s.area[h[cKDTree(np.hstack([v[h], s.n[h] * 6])).query(np.hstack([v[i], s.n[i] * 6]))[1]]]      # the fold of the groin
        for sg in (1, -1):
            i = np.flatnonzero((s.side == sg) & (s.area < 0) & np.isin(r, (TRUNK, NECK, LEG, ARM))); E = s.E['trunk', sg]; f = x[i] / np.interp(z[i], s.zs, E[:, 1]); turn = np.interp(z[i], s.zs, E[:, 4]) * (1 - f) + np.interp(z[i], s.zs, E[:, 3]) * f; back = s.v[i, 1] > turn; S = s.strips(sg, i, f, back & (f < .8) & ((z[i] < 1330) | (x[i] < 75)), nm)
            s.area[i] = np.where((z[i] > 1330) & (x[i] > 75), nm('supraclavicular'), np.where(back, np.where(f < .8, S['back'], S['side']), np.where(f < .42, S['front'], S['side'])))
            low = np.interp(x[i], [0, 25, 122], [812, 812, s.mark['front spine']]) + 42; w = ~back & (z[i] < low) & (z[i] > s.mark['crotch']) & (x[i] < 125) & (r[i] == TRUNK); s.area[i[w]] = nm('iliohypogastric front')
        s.hands(nm); s.feet(nm); s.private(nm)
        k = cKDTree(np.hstack([v / 1., s.n * 6])).query(np.hstack([v, s.n * 6]), 26, workers=-1)[1]                     # slivers go to what surrounds them
        for _ in range(3): a = np.sort(s.area[k], 1); run = np.ones_like(a); [np.copyto(run[:, c], run[:, c - 1] + 1, where=a[:, c] == a[:, c - 1]) for c in range(1, a.shape[1])]; s.area = a[np.arange(len(a)), run.argmax(1)]
        e = np.vstack([s.f[:, :2], s.f[:, 1:]]); z = s.area * 2 + (s.side < 0); e = e[z[e[:, 0]] == z[e[:, 1]]]; c = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (len(v),) * 2), False)[1]; a = np.bincount(c, body.areas(v, s.f)); w = a[c] < 250; k = np.flatnonzero(~w); s.area[w] = s.area[k[cKDTree(np.hstack([v[k], s.n[k] * 6])).query(np.hstack([v[w], s.n[w] * 6]))[1]]]      # and so do specks

    def strips(s, sg, i, f, back, nm):
        """every chest nerve has a strip of its own. Back: twelve of the same height that fall a little outwards, each a little below its root (Figs. 801, 802).
        Front and side: each as near as can be to the branch that is drawn, going on in its way"""
        T = {t['name']: t['p'] for t in body.tubes() if t['part'] == 'intercostal-nerves' and t['side'] == ('left' if sg > 0 else 'right')}; y, z = s.v[i, 1], s.z[i]; h = z + 25 * f; lo, hi = np.percentile(h[back], (.5, 99.5)); out = {'back': np.array([nm(f'back T{k}') for k in range(1, 13)])[np.clip(((hi - h) / (hi - lo) * 12).astype(int), 0, 11)]}
        E = [T[f'T{k}'][-1] for k in range(2, 13)]; w = [e[2] + 40 * (e[0] - MID) * sg / np.interp(e[2], s.zs, s.E['trunk', sg][:, 1]) for e in E]; out['front'] = np.array([nm(f'front T{k}') for k in range(2, 13)])[np.abs(z[:, None] + 40 * f[:, None] - w).argmin(1)]
        w = []
        for k in range(3, 12): p = T[f'T{k}, skin branch']; a, e = p[len(p) // 4], p[-1]; w.append(np.interp(y, [e[1] - 60, e[1], a[1], a[1] + 60], [e[2] - 27, e[2], a[2], a[2] - 14]))
        out['side'] = np.array([nm(f'side T{k}') for k in range(3, 12)])[np.abs(z[:, None] - np.array(w).T).argmin(1)]; return out

    def rod(s, name):
        """middle and direction of a long bone"""
        q = body.verts(name); c = q.mean(0); return c, np.linalg.svd(q - c, full_matrices=False)[2][0]

    def hands(s, nm):
        """back and palm, and the fingers: the tubes of the palm's own finger nerves tell which way each finger's pulp looks"""
        T = body.tubes(); D = ('Thumb', 'Index finger', 'Middle finger', 'Ring finger', 'Little finger'); M = ('First', 'Second', 'Third', 'Fourth', 'Fifth'); s.palm = np.zeros(len(s.v)); s.tip = np.zeros(len(s.v))
        for sg, sd in ((1, 'left'), (-1, 'right')):
            h = (s.region == HAND) & (s.side == sg); c = np.array([s.rod(f'{sd} {m} metacarpal bone')[0] for m in M[1:]]); a = np.mean([s.rod(f'{sd} {m} metacarpal bone')[1] for m in M[1:]], 0); w = np.cross(c[-1] - c[0], [0, 0, 1.]); w -= w @ body.unit(a) * body.unit(a); w = body.unit(w * np.sign(-w[1]))      # out of the palm
            t = np.vstack([q['p'][-25:] for q in T if q['side'] == sd and q['part'] in ('median-nerve', 'ulnar-nerve') and re.search('finger|thumb (outer|inner)', q['name']) and 'back' not in q['name']]); ti = cKDTree(s.v[h]).query(t)[1]; td = s.digit[h][ti]
            for d in range(1, 6):
                bones = [s.rod(f'{k} phalanx of {sd} {D[d - 1]}') for k in (['Proximal', 'Distal'] if d == 1 else ['Proximal', 'Middle', 'Distal'])]; C = np.array([b[0] for b in bones]); A = np.array([b[1] for b in bones])
                off = lambda q: (lambda e: (e[1], e[0]))((lambda j: (j, (q - C[j]) - ((q - C[j]) * A[j]).sum(1, keepdims=True) * A[j]))(np.linalg.norm(q[:, None] - C, axis=2).argmin(1)))
                pulp = body.unit(off(t[td == d])[0].mean(0)) if d == 1 else body.unit(w - (w @ A[0]) * A[0]); i = np.flatnonzero(h & (s.digit == d) & (s.segment >= 2)); o, j = off(s.v[i]); up = (o @ pulp) / np.linalg.norm(o, axis=1); lat = np.cross(pulp, A[-1] * np.sign(-A[-1][2])); lat = lat * np.sign(lat[0] * sg) if d > 1 else lat
                along = ((s.v[i] - C[-1]) * A[-1] * np.sign(-A[-1][2])).sum(1); beyond = along > (0 if d == 1 else -np.linalg.norm(C[-1] - C[-2]) * .55); s.palm[i] = up; s.tip[i] = along
                half = o @ lat > 0
                palm = np.full(len(i), nm('median palm') if d <= 3 else nm('ulnar palm')); back = np.full(len(i), nm('radial back') if d <= 3 else nm('ulnar back'))
                if d == 4: palm = np.where(half, nm('median palm'), nm('ulnar palm')); back = np.where(half, nm('radial back'), nm('ulnar back'))
                s.area[i] = np.where((up > -.05) | beyond, palm, back)
            i = np.flatnonzero(h & (s.segment < 2)); R = [s.rod(f'{sd} {m} metacarpal bone') for m in M]; C = np.array([b[0] for b in R]); g = np.clip(s.digit[i], 0, 5); near = np.linalg.norm(np.cross(s.v[i][:, None] - C, np.array([b[1] for b in R])), axis=2); n1 = near.argmin(1) + 1; g = np.where(g == 0, n1, g)
            lateral = (s.v[i] - C[3]) @ body.unit(C[1] - C[4]) > 0; up = (s.n[i] @ w); s.palm[i] = up; ulnar = (g == 5) | ((g == 4) & ~lateral)
            s.area[i] = np.where(up > -.12, np.where(ulnar, nm('ulnar palm'), nm('median palm')), np.where(ulnar, nm('ulnar back'), nm('radial back')))
            e = (s.v[i] - C[3]) @ body.unit(C[1] - C[4]); base = (up > -.12) & (s.z[i] > s.mark['wrist'] - 36 * np.clip(e / 45, 0, 1)); s.area[i[base]] = nm('lateral forearm')

    def feet(s, nm):
        """top, sole and edges of the foot: along the foot from the heel (0) to the toes (1), across it from the inner (0) to the outer edge (1), as in Fig. 834"""
        s.along = np.full(len(s.v), np.nan)
        for sg, sd in ((1, 'Left'), (-1, 'Right')):
            i = np.flatnonzero((s.region == FOOT) & (s.side == sg)); heel = body.verts(f'{sd} calcaneus'); heel = heel[heel[:, 1].argmax()]; toe = s.rod(f'Distal phalanx of {sd} second toe')[0]; u = toe - heel; u[2] = 0; u = body.unit(u); w = np.array([-u[1], u[0], 0]) * 1.; w *= np.sign(w[0] * sg)      # u to the toes, w to the outer edge
            q = s.v[i]; a = q @ u; lo, hi = a.min(), a[s.digit[i] == 1].max(); t = (a - lo) / (hi - lo); b = q @ w; k = np.clip((t * 40).astype(int), 0, 42); e = np.array([[np.percentile(b[k == j], 1), np.percentile(b[k == j], 99)] if (k == j).sum() > 9 else [np.nan] * 2 for j in range(43)]); ok = ~np.isnan(e[:, 0]); e = np.stack([gaussian_filter1d(np.interp(np.arange(43), np.flatnonzero(ok), e[ok, c]), 1) for c in (0, 1)], 1)
            f = (b - e[k, 0]) / (e[k, 1] - e[k, 0]); s.along[i] = t; nz = s.n[i, 2]; sole = (nz < -.35) & (q[:, 2] < -50); dg, sm = s.digit[i], s.segment[i]; toes = sm >= 2; out = np.full(len(i), nm('superficial fibular'))
            c4 = s.rod(f'Middle phalanx of {sd} fourth toe')[0] @ w; c1 = s.rod(f'Proximal phalanx of {sd} big toe')[0] @ w; c2 = s.rod(f'Proximal phalanx of {sd} second toe')[0] @ w
            inner = np.where(toes, (dg <= 3) | ((dg == 4) & (b < c4)), f < np.interp(t, [.2, .72], [.55, .68]))
            under = np.where(toes, q[:, 2] < np.interp(dg, [1, 2, 5], [-62, -66, -68]), sole)
            # top and edges
            side = nz < np.interp(t, [.35, .55], [.75, .4]); out[(f > np.interp(t, [.3, .5], [.55, .72])) & (t < .8) & side] = nm('sural'); out[(dg == 5) & (b > c4 + 12) & (nz < .8)] = nm('sural'); out[(t < .33) & (f > .5)] = nm('sural')      # only the edges: the greater part of the top belongs to the superficial fibular nerve (Gray p. 966)
            out[(f < .3) & (t < .72) & side] = nm('saphenous'); web = ((dg == 1) & (b > c1)) | ((dg == 2) & (b < c2)); out[web & (t > .72)] = nm('deep fibular')
            out[(t < .24) & (f < .62) & (q[:, 2] < -30)] = nm('heel')
            # sole
            out[under] = np.where(inner, nm('inner sole'), nm('outer sole'))[under]; out[under & (t < np.interp(f, [0, .5, 1], [.21, .33, .25]))] = nm('heel')
            out[under & (f > np.interp(t, [0, .3, .49], [.86, .8, .86])) & (t < .49)] = nm('sural'); out[under & (f < .07) & (t > .21) & (t < .54)] = nm('saphenous'); s.area[i] = out

    def private(s, nm):
        """the outer genital region and the skin round the anus"""
        G = lambda k: body.geom.mesh(body.shapes_of(k))[0]; pen, tes = G('penis'), G('testes'); o = (s.x < 60) & (s.z < 840) & (s.z > 660) & np.isin(s.region, (TRUNK, LEG)); i = np.flatnonzero(o); q = s.v[i]
        dp, dt = cKDTree(pen).query(q)[0], cKDTree(tes).query(q)[0]; root = pen[pen[:, 1] < -120][:, 2].max(); s.genital = np.zeros(len(s.v), bool)
        P_ = (dp < 13) & (dp <= dt) & (q[:, 1] < -138) & (s.x[i] < 27); S_ = (dt < 16) & ~P_ & (s.x[i] < 42) & (q[:, 1] < -78); s.genital[i[P_ | S_]] = True
        s.area[i[P_]] = np.where(q[P_, 2] > root - 22, nm('ilioinguinal'), nm('pudendal')); s.area[i[S_]] = np.where((q[S_, 1] < tes[:, 1].mean()) | (s.n[i[S_], 1] < -.3), np.where(q[S_, 2] > tes[:, 2].max() - 14, nm('ilioinguinal'), nm('genitofemoral')), nm('perineal'))      # its back half: posterior scrotal branches (Gray p. 968)
        m = np.flatnonzero((s.x[i] < 4) & (q[:, 1] > -132) & (q[:, 1] < -56) & (s.n[i, 2] < .2)); m = m[np.argsort(q[m, 1])]; low = np.interp(q[:, 1], q[m, 1], gaussian_filter1d(q[m, 2], 3)); w = (s.x[i] < 15) & (q[:, 1] > -132) & (q[:, 1] < -58) & (np.abs(q[:, 2] - low) < 14) & ~P_ & ~S_; s.area[i[w]] = nm('perineal')
        w = (s.x[i] < np.interp(q[:, 1], [-90, -40, 5], [22, 26, 14])) & (q[:, 1] > -92) & (q[:, 1] < 0) & (q[:, 2] < 790) & (q[:, 2] > np.where(s.x[i] < 9, 690, 738)) & ~P_ & ~S_ & (s.n[i, 2] < .25) & (s.area[i] != nm('perineal')); s.area[i[w]] = np.where(q[w, 1] > -58, nm('pudendal'), nm('perineal'))


def _line(p): p = sorted(p); return [a for a, _ in p], [b for _, b in p]


def known():
    """the same, kept in cache/ until this file, the plates, the finger nerves or the rib nerves change"""
    import hashlib, pickle
    h = hashlib.md5(b''.join(open(f'{body.HERE}/{f}.py', 'rb').read() for f in ('areas', 'plates', 'body')))
    for t in body.tubes():
        if t['part'] in ('median-nerve', 'ulnar-nerve', 'intercostal-nerves'): h.update(np.round(t['p']).astype(np.int16).tobytes())
    path = body.CACHE + '/areas.pkl'; key = h.hexdigest()
    if os.path.exists(path):
        with open(path, 'rb') as f:
            k, B = pickle.load(f)
        if k == key: return B
    B = Body()
    with open(path, 'wb') as f: pickle.dump((key, B), f, 4)
    return B
