"""Quick clay pictures and cuts of any parts of the body and of my own meshes, drawn here without Blender (which is shared by all teams).

    import look
    look.picture('out.png', [view, ...], columns=2)       view: dict(show=[(what, colour[, alpha]), ...], az=0, el=0, at=(x, y, z) mm, wide=mm, near=mm)
        what: a part of the body as the map will show it ('left-scapula'; shapes that a finished piece moved in their new place), or a pair (points in mm, triangles). az 0 looks at the front, 90 at the body's left side, 180 at the back; el 90 from above.
        near: leaves out what lies nearer to the eye than this many mm in front of `at`. grid=True draws a ruler with the body's coordinates.
    look.cut('out.png', [cut, ...])                       cut: dict(show=[...], at=, across=(normal), up=, wide=mm): the outlines in a plane

    python3 models/body/joints-upper/look.py [number ...]  draws the pictures in shots/ (or only these) from the finished joints-upper.glb
"""
import glob, os, sys
os.environ.setdefault('NUMBA_NUM_THREADS', '3')
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE))); sys.path[:0] = [f'{ROOT}/tools', f'{ROOT}/models/body/nerves']; os.environ.setdefault('NUMBA_CACHE_DIR', f'{HERE}/tmp/numba-look')
import numba as nb
import numpy as np
from PIL import Image, ImageDraw
import body_now as now

_kept, MOVED = {}, {}
for q in sorted(glob.glob(f'{ROOT}/models/body/*/reshaped.npz')): d = np.load(q); MOVED.update({k[:-2]: (d[k], d[k[:-1] + 'f']) for k in d.files if k.endswith('|v')})


def mesh(what):
    if not isinstance(what, str): return np.asarray(what[0], float), np.asarray(what[1])
    if what not in _kept: q = [MOVED.get(':'.join(k.split(':')[:2])) or now.shape(k) for k, s in now.SHAPES.items() if s['part'] in what.split()]; n = np.cumsum([0] + [len(v) for v, _ in q]); _kept[what] = np.vstack([v for v, _ in q]) * 1000, np.vstack([f + k for (_, f), k in zip(q, n)])
    return _kept[what]


@nb.njit(cache=True)
def _raster(p, f, z, who, bu, bv, first, near):
    h, w = z.shape
    for t in range(len(f)):
        a, b, c = p[f[t, 0]], p[f[t, 1]], p[f[t, 2]]
        x0, x1 = int(max(0, np.floor(min(a[0], b[0], c[0])))), int(min(w - 1, np.ceil(max(a[0], b[0], c[0])))); y0, y1 = int(max(0, np.floor(min(a[1], b[1], c[1])))), int(min(h - 1, np.ceil(max(a[1], b[1], c[1]))))
        if x0 > x1 or y0 > y1: continue
        d = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(d) < 1e-12: continue
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                u = ((b[1] - c[1]) * (x + .5 - c[0]) + (c[0] - b[0]) * (y + .5 - c[1])) / d; v = ((c[1] - a[1]) * (x + .5 - c[0]) + (a[0] - c[0]) * (y + .5 - c[1])) / d
                if u < -1e-9 or v < -1e-9 or u + v > 1 + 1e-9: continue
                q = u * a[2] + v * b[2] + (1 - u - v) * c[2]
                if q > z[y, x] and q < near: z[y, x] = q; who[y, x] = first + t; bu[y, x] = u; bv[y, x] = v


@nb.njit(cache=True, parallel=True)
def _occlusion(z, r, scale, way):
    h, w = z.shape; out = np.ones((h, w))
    for y in nb.prange(h):
        for x in range(w):
            if z[y, x] < -1e8: continue
            s = 0.
            for k in range(len(way)):
                i, j = int(y + way[k, 1] * r), int(x + way[k, 0] * r)
                if 0 <= i < h and 0 <= j < w and z[i, j] > -1e8:
                    e = (z[i, j] - z[y, x]) * scale / (r * np.sqrt(way[k, 0] ** 2 + way[k, 1] ** 2) + 1e-6)
                    if e > 0: s += min(e, 1.2) / (1 + .02 * max(0, (z[i, j] - z[y, x]) * scale - 3 * r))
            out[y, x] = 1 - .85 * s / len(way)
    return out


def frame(az, el):
    a, e = np.radians(az), np.radians(el); d = np.array([np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e)]); up = np.array([0, 0, 1.]) if abs(el) < 80 else np.array([-np.sin(a), np.cos(a), 0]) * np.sign(el)
    x = np.cross(up, d); x /= np.linalg.norm(x); return x, np.cross(d, x), d


def normals(v, f):
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); k = np.unique(v.round(3), axis=0, return_inverse=True)[1].ravel(); out = np.zeros((k.max() + 1, 3))
    for c in range(3): np.add.at(out, k[f[:, c]], n)
    out = out[k]; return out / np.linalg.norm(out, axis=1, keepdims=True).clip(1e-12)


def view(show, az=0, el=0, at=(0, 0, 1000), wide=100, size=760, near=None, grid=False, note=None, ss=2):
    S = size * ss; x, y, d = frame(az, el); at = np.asarray(at, float); k = S / wide; img = None
    for solid in (True, False):
        items = [s for s in show if (len(s) < 3 or s[2] >= 1) == solid]
        if not items and not solid: continue
        z = np.full((S, S), -1e9); who = np.full((S, S), -1); bu, bv = np.zeros((S, S)), np.zeros((S, S)); V, F, C, N, A, at_v, at_f = [], [], [], [], [], 0, 0
        for s in items:
            v, f = mesh(s[0]); q = v - at; p = np.stack([S / 2 + q @ x * k, S / 2 - q @ y * k, q @ d], 1); tri = p[f]; ok = (tri[:, :, 0].max(1) > 0) & (tri[:, :, 0].min(1) < S) & (tri[:, :, 1].max(1) > 0) & (tri[:, :, 1].min(1) < S)
            n = normals(v, f); f = f[ok]; _raster(p, f, z, who, bu, bv, at_f, 1e9 if near is None else float(near)); V.append(v); F.append(f + at_v); N.append(n); C.append(np.tile(s[1], (len(f), 1))); A.append(np.full(len(f), s[2] if len(s) > 2 else 1.)); at_v += len(v); at_f += len(f)
        V, F, N, C, A = (np.concatenate(q) for q in (V, F, N, C, A)); hit = who >= 0; t = who[hit]; u, w = bu[hit][:, None], bv[hit][:, None]
        n = N[F[t, 0]] * u + N[F[t, 1]] * w + N[F[t, 2]] * (1 - u - w); n /= np.linalg.norm(n, axis=1, keepdims=True).clip(1e-9); n = n * np.where((n @ d) < 0, -1, 1)[:, None]
        lx, ly, lz = n @ x, n @ y, n @ d; light = .30 + .62 * np.clip(.35 * -lx + .55 * ly + .76 * lz, 0, 1) + .16 * np.clip(.8 * lx - .1 * ly + .55 * lz, 0, 1); shine = .12 * np.clip(.25 * -lx + .4 * ly + .88 * lz, 0, 1) ** 24
        way = np.stack([np.cos(q := np.arange(28) * 2.39996) * (r := ((np.arange(28) + 1) / 28) ** .5), np.sin(q) * r], 1); ao = np.minimum(_occlusion(z, .035 * S, k, way), .5 + .5 * _occlusion(z, .010 * S, k, way))[hit]
        col = np.clip(np.asarray(C)[t] * (light * ao)[:, None] + shine[:, None], 0, 1)
        if solid: img = np.full((S, S, 3), .085); img[hit] = col; Z = z
        else: ok = z[hit] > Z[hit]; a = A[t] * ok; m = np.zeros((S, S)); m[hit] = a; c = np.zeros((S, S, 3)); c[hit] = col; img = (np.full((S, S, 3), .085) if img is None else img) * (1 - m[..., None]) + c * m[..., None]
    im = Image.fromarray((np.clip(img, 0, 1) ** (1 / 1.25) * 255).astype(np.uint8)).resize((size, size), Image.LANCZOS)
    if grid or note:
        g = ImageDraw.Draw(im); step = min((s for s in (1, 2, 5, 10, 20, 50, 100) if s * size / wide > 55), default=100); names = 'XYZ'
        if grid:
            for axis, along in ((x, 0), (y, 1)):
                i = int(abs(axis).argmax()); c = at[i]; lo, hi = c - wide / 2 / abs(axis[i]), c + wide / 2 / abs(axis[i])
                for m in np.arange(np.ceil(lo / step) * step, hi, step):
                    q = size / 2 + (m - c) * axis[i] * size / wide
                    if along == 0: g.line([(q, 0), (q, size)], fill=(90, 110, 90), width=1); g.text((q + 2, size - 12), f'{names[i]}{m:.0f}', fill=(255, 255, 120))
                    else: g.line([(0, size - q), (size, size - q)], fill=(90, 110, 90), width=1); g.text((2, size - q + 1), f'{names[i]}{m:.0f}', fill=(255, 255, 120))
        if note: g.text((6, 4), note, fill=(255, 255, 255))
    return im


def sheet(images, columns=2):
    w, h = images[0].size; rows = -(-len(images) // columns); out = Image.new('RGB', (w * columns, h * rows))
    for i, im in enumerate(images): out.paste(im, (i % columns * w, i // columns * h))
    return out


def picture(path, views, columns=2, **common): sheet([view(**{**common, **v}) for v in views], min(columns, len(views))).save(path)


def outline(v, f, at, n):
    s = (v - at) @ n; a = s[f]; hit = (a.min(1) < 0) & (a.max(1) >= 0); T, s = v[f[hit]], a[hit]; Z, X = [], []
    for i, j in ((0, 1), (1, 2), (2, 0)):
        z = (s[:, i] < 0) != (s[:, j] < 0); w = np.where(z, s[:, i] / np.where(z, s[:, i] - s[:, j], 1), 0)[:, None]; Z.append(z); X.append(T[:, i] + (T[:, j] - T[:, i]) * w)
    Z, X = np.stack(Z, 1), np.stack(X, 1); ok = Z.sum(1) == 2; return X[ok][Z[ok]].reshape(-1, 2, 3)


def cut1(show, at, across=(1, 0, 0), up=(0, 0, 1), wide=60, size=760, grid=True, note=None):
    n = np.asarray(across, float); n /= np.linalg.norm(n); up = np.asarray(up, float); y = up - n * (up @ n); y /= np.linalg.norm(y); x = np.cross(y, n); at = np.asarray(at, float); im = Image.new('RGB', (size, size), (22, 22, 24)); g = ImageDraw.Draw(im); k = size / wide; step = min((s for s in (1, 2, 5, 10, 20, 50) if s * k > 55), default=50)
    for axis, along in ((x, 0), (y, 1)):
        i = int(abs(axis).argmax()); c = at[i]
        for m in np.arange(np.ceil((c - wide) / step) * step, c + wide, step):
            q = size / 2 + (m - c) / axis[i] * k if abs(axis[i]) > .3 else -1
            if 0 <= q <= size and grid:
                if along == 0: g.line([(q, 0), (q, size)], fill=(44, 48, 44)); g.text((q + 2, size - 12), f'{"XYZ"[i]}{m:.0f}', fill=(200, 200, 110))
                else: g.line([(0, size - q), (size, size - q)], fill=(44, 48, 44)); g.text((2, size - q + 1), f'{"XYZ"[i]}{m:.0f}', fill=(200, 200, 110))
    for s in show:
        S = outline(*mesh(s[0]), at, n); c = tuple(int(255 * q) for q in s[1])
        for a, b in S: g.line([(size / 2 + (a - at) @ x * k, size / 2 - (a - at) @ y * k), (size / 2 + (b - at) @ x * k, size / 2 - (b - at) @ y * k)], fill=c, width=2)
    if note: g.text((6, 4), note, fill=(255, 255, 255))
    return im


def cut(path, cuts, columns=2, **common): sheet([cut1(**{**common, **c}) for c in cuts], min(columns, len(cuts))).save(path)


BONE, MUSCLE, TENDON, ARTERY, VEIN, NERVE, CART, ORGAN, NEW = (.86, .80, .68), (.62, .27, .23), (.87, .82, .72), (.75, .20, .17), (.25, .42, .70), (.90, .80, .45), (.62, .76, .80), (.78, .55, .46), (.42, .80, .62)


if __name__ == '__main__':
    sys.path.insert(0, HERE); import check     # this folder's own check.py: the nerves have one of the same name, which would run
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    DONE = {x['part']: check.welded(v, f) for x, v, f in check.joined()}; only = [int(a) for a in sys.argv[1:]]; os.makedirs(f'{HERE}/shots', exist_ok=True)

    def one(part, name):
        """one shape of a part"""
        v, f = DONE[part]; l = connected_components(coo_matrix((np.ones(len(f) * 3), (f.ravel(), f[:, [1, 2, 0]].ravel())), (len(v),) * 2), directed=False)[1]; m = -1 if part.startswith('right') else 1
        return v, f[l[f[:, 0]] == l[np.linalg.norm(v - np.array(check.SHAPES[part.split('-', 1)[1]][name]) * (m, 1, 1), axis=1).argmin()]]

    def shot(n, name, views, columns=2, how=picture, size=1000):
        if not only or n in only: how(f'{HERE}/shots/{n:02d}-{name}.png', views, columns, size=size); print(n, name, flush=True)

    def slim(path, views, columns, size):
        """twice as large, and only the middle strip of each picture: for the tall spine"""
        out = [view(**{**v, 'note': None}, size=2 * size).crop((int(.64 * size), 0, int(1.36 * size), 2 * size)) for v in views]
        for im, v in zip(out, views): ImageDraw.Draw(im).text((6, 4), v['note'], fill=(255, 255, 255))
        sheet(out, columns).save(path)

    def mixed(path, views, columns, size): sheet([(cut1 if 'across' in v else view)(**v, size=size) for v in views], columns).save(path)

    P = lambda names, side='left': ' '.join(f'{side}-{n}' for n in names.split()); B2, B3, SOFT = (.86, .74, .58), (.80, .80, .76), (.35, .72, .95)
    WARM = [(.42, .80, .62), (.95, .72, .45), (.80, .55, .85), (.95, .55, .50), (.50, .72, .90), (.93, .85, .45)]
    bones = ' '.join(sorted({s['part'] for s in now.SHAPES.values() if s['material'] == 'bone' and np.asarray(now._V[s['v'][0]:s['v'][0] + s['v'][1]])[:, 2].min() > .7})); mine = [(q, NEW) for q in DONE.values()]
    shot(1, 'whole', [dict(show=[(bones, BONE), ('spinal-discs rib-cartilages', CART)] + mine, az=a, at=(0, -60, 1185), wide=930, note=n) for a, n in ((0, 'front'), (180, 'back'))] + [dict(show=mine + [('skin', (.85, .68, .58), .22)], az=0, at=(0, -60, 1185), wide=930, note='the new parts alone, inside the skin')], 3)
    spine = ' '.join(['atlas', 'axis'] + [p for p in now.PARTS if p.endswith('-vertebra')]); S = [(spine, BONE), ('spinal-discs', CART), ('sacrum', B2), ('occipital-bone sphenoid-bone left-temporal-bone right-temporal-bone', B3), (DONE['spine-ligaments'], NEW), (DONE['nuchal-ligament'], WARM[1])]
    shot(2, 'spine', [dict(show=S, az=0, at=(0, -60, 1190), wide=690, note='front'), dict(show=S + [('aorta', ARTERY), ('inferior-vena-cava left-iliac-veins azygos-veins', VEIN), ('esophagus', (.85, .62, .50)), ('right-renal-artery', ARTERY)], az=0, at=(0, -60, 1190), wide=690, note='the great vessels and the gullet lie in front of the band'), dict(show=S, az=90, at=(0, -60, 1190), wide=690, note='left side'), dict(show=S, az=180, at=(0, -60, 1190), wide=690, note='back')], 4, slim)
    shot(3, 'nape-and-loins', [dict(show=S, az=90, at=(0, -50, 1430), wide=180, note='nape, left side'), dict(show=S + [(P('splenius suboccipital-muscles', 'right'), MUSCLE), (P('erector-spinae', 'right'), (.70, .36, .30))], az=140, el=8, at=(0, -40, 1430), wide=190, note='nape with the deep muscles of the right side'), dict(show=S, az=150, el=10, at=(0, -14, 1378), wide=60, note='nuchal ligament and rear band over the seventh neck vertebra'), dict(show=S, az=40, at=(0, -80, 960), wide=170, note='front of the loins and the sacrum'), dict(show=S, az=25, el=-35, at=(0, -76, 893), wide=60, note='lower end of the front band on the sacrum'), dict(show=S, az=150, at=(0, -25, 1000), wide=170, note='behind the loins')], 3)
    names = list(check.SHAPES['shoulder-ligaments']); H = [(P('scapula'), BONE), (P('clavicle'), B2), (P('humerus'), B3)] + [(one('left-shoulder-ligaments', n), c) for n, c in zip(names, (WARM[5], WARM[0], WARM[2], WARM[3], WARM[4], WARM[1]))]; at = (150, -72, 1322)
    cuff = [(P('supraspinatus infraspinatus subscapularis teres-minor'), MUSCLE), (P('biceps-brachii'), (.70, .36, .30)), (P('axillary-nerve'), NERVE)]
    shot(4, 'shoulder', [dict(show=H, az=0, at=at, wide=115, note='front'), dict(show=H, az=0, el=89, at=at, wide=115, note='above'), dict(show=H, az=180, at=at, wide=115, note='back'), dict(show=H, az=60, el=-25, at=at, wide=115, note='outer side, from below'), dict(show=H + cuff, az=15, at=at, wide=115, note='with the muscles of the cuff and the biceps'), dict(show=H + cuff, az=0, el=-60, at=at, wide=115, note='from below, with the nerve that runs under the capsule')], 3)
    names = list(check.SHAPES['elbow-ligaments']); E = [(P('humerus'), BONE), (P('ulna'), B2), (P('radius'), B3)] + [(one('left-elbow-ligaments', n), c) for n, c in zip(names, (WARM[0], WARM[2], WARM[4], WARM[1], WARM[3]))]; at = (212, -66, 1032)
    shot(5, 'elbow', [dict(show=E, az=-80, at=at, wide=95, note='inner side'), dict(show=E, az=90, at=at, wide=95, note='outer side'), dict(show=E, az=0, at=at, wide=95, note='front'), dict(show=E, az=150, at=at, wide=95, note='behind, outer side'), dict(show=E + [(P('flexor-digitorum-superficialis brachialis'), MUSCLE), (P('ulnar-nerve median-nerve'), NERVE)], az=-80, at=at, wide=95, note='inner side with two muscles and the nerves'), dict(show=E + [(P('supinator brachialis'), MUSCLE), (P('radial-nerve'), NERVE), (P('radial-artery'), ARTERY)], az=70, at=at, wide=95, note='outer side with two muscles, the nerve and the arteries')], 3)
    carpals = P('triquetral lunate scaphoid pisiform hamate capitate trapezium trapezoid'); hand = [(P('ulna'), BONE), (P('radius'), B2), (carpals, B3), (P(' '.join(f'{x}-metacarpal-bone' for x in ('first', 'second', 'third', 'fourth', 'fifth'))), BONE)]
    cords = [(P('extensor-digitorum extensor-indicis extensor-digiti-minimi extensor-carpi-ulnaris'), MUSCLE), (P('extensor-carpi-radialis-longus extensor-carpi-radialis-brevis extensor-pollicis-longus extensor-pollicis-brevis abductor-pollicis-longus'), (.70, .36, .30)), (P('flexor-carpi-ulnaris brachioradialis'), (.55, .30, .32)), (P('flexor-retinaculum'), TENDON), (DONE['left-extensor-retinaculum'], NEW)]; at = (252, -112, 808)
    shot(6, 'wrist-band', [dict(show=hand + cords, az=180, at=at, wide=95, note='back of the left wrist'), dict(show=hand + cords, az=95, at=at, wide=95, note='thumb side'), dict(show=hand + cords, az=-110, at=at, wide=95, note='side of the little finger'), dict(show=hand + cords + [(P('cephalic-vein basilic-vein'), VEIN), (P('radial-nerve ulnar-nerve'), NERVE)], az=150, at=at, wide=95, note='with the veins and nerves that cross over it')] + [dict(show=hand + cords + [(P('cephalic-vein basilic-vein hand-veins'), VEIN), (P('radial-nerve ulnar-nerve'), NERVE)], az=a, at=at, wide=80, note=n) for a, n in ((100, 'the same from the thumb side'), (215, 'and from the side of the little finger'))], 3)
    disc = (DONE['left-wrist-disc'], SOFT); thumb = [(P('first-metacarpal-bone'), BONE), ('proximal-phalanx-of-left-thumb', B2), (P('trapezium') + ' distal-phalanx-of-left-thumb', B3), (DONE['left-hand-sesamoids'], NEW)]; at = (301, -150, 766)
    shot(7, 'wrist-disc-and-thumb', [dict(show=hand + [disc], az=180, at=(248, -112, 808), wide=60, note='wrist disc, back'), dict(show=hand[:2] + [disc], az=0, el=-80, at=(248, -114, 812), wide=50, note='wrist disc from below, without the wrist bones'), dict(show=hand + [disc], az=0, el=20, at=(248, -112, 808), wide=60, note='wrist disc, front'), dict(show=thumb, az=-60, at=at, wide=46, note='sesamoid bones at the base joint of the thumb, palm side'), dict(show=thumb + [(DONE['left-adductor-pollicis'], WARM[1]), (P('flexor-pollicis-brevis'), MUSCLE)], az=-60, at=at, wide=46, note='the inner one in its new tendon end, the outer one in the short flexor'), dict(show=thumb + [(DONE['left-adductor-pollicis'], TENDON), (P('flexor-pollicis-brevis adductor-pollicis abductor-pollicis-brevis'), MUSCLE), (P('flexor-pollicis-longus'), TENDON), (P('median-nerve'), NERVE)], az=-60, at=at, wide=60, note='with the muscles, the long tendon and the nerve')], 3)
    disc = (DONE['left-jaw-disc'], SOFT); at = (46, -97, 1500); J = [('mandible', BONE), (P('temporal-bone'), B2), ('sphenoid-bone ' + P('zygomatic-bone'), B3)]
    shot(8, 'jaw', [dict(show=J + [disc], az=90, at=at, wide=80, note='left jaw joint, outer side'), dict(show=J[:1] + [disc], az=40, el=30, at=at, wide=45, note='the disc on the head of the jaw, from the front and above'), dict(show=J[:1] + [disc, (P('lateral-pterygoid'), MUSCLE)], az=100, el=10, at=at, wide=60, note='with the outer wing muscle, which pulls at its front edge'), dict(show=J[:1] + [disc, (P('temporal-bone'), B2, .35)], az=90, at=at, wide=45, note='through the bone of the temple')])
    line = [('scapula', BONE), ('humerus', B3), ('clavicle', B2)]; L_ = lambda q, side='left': [(P(n, side), c) for n, c in q]; new = lambda p, c=NEW: (DONE[p], c)
    shot(9, 'sections', [dict(show=L_(line + [('supraspinatus infraspinatus subscapularis teres-minor', (.80, .32, .28)), ('axillary-nerve', NERVE)]) + [new('left-shoulder-ligaments')], at=(155, -72, 1318), across=(0, -1, 0), wide=90, note='shoulder, seen from the front (y -72)'), dict(show=L_(line + [('supraspinatus infraspinatus subscapularis teres-minor', (.80, .32, .28)), ('biceps-brachii', (.95, .55, .35))]) + [new('left-shoulder-ligaments')], at=(155, -72, 1312), across=(0, 0, -1), up=(0, -1, 0), wide=90, note='shoulder, from below (z 1312)'),
        dict(show=[('mandible', BONE), (P('temporal-bone'), B2), (P('lateral-pterygoid'), (.80, .32, .28)), new('left-jaw-disc')], at=(46, -98, 1500), across=(1, 0, 0), wide=32, note='jaw joint, front to the left (x 46)'), dict(show=[(carpals + ' ' + P('radius ulna'), BONE), (cords[0][0] + ' ' + cords[1][0], (.80, .32, .28)), (P('cephalic-vein basilic-vein'), VEIN), ('skin', (.60, .50, .45)), new('left-extensor-retinaculum')], at=(254, -115, 813), across=(0, 0, -1), up=(0, 1, 0), wide=72, note='wrist, from below, back of the hand on top (z 813)'),
        dict(show=[(spine, BONE), ('spinal-discs', CART), ('aorta', ARTERY), ('esophagus', (.85, .62, .50)), ('inferior-vena-cava', VEIN), new('spine-ligaments')], at=(-.65, -100, 1040), across=(1, 0, 0), wide=90, note='loins in the midline, front to the left'), dict(show=[(spine + ' occipital-bone', BONE), ('spinal-discs', CART), ('pharynx', (.85, .62, .50)), ('left-trapezius right-trapezius', (.80, .32, .28)), ('skin', (.60, .50, .45)), new('spine-ligaments'), new('nuchal-ligament', WARM[1])], at=(-.65, -45, 1435), across=(1, 0, 0), wide=150, note='neck in the midline, front to the left')], 3, cut)
    neck = [(spine, BONE), ('spinal-discs', CART), (P('deep-neck-flexors') + ' ' + P('deep-neck-flexors', 'right'), (.80, .32, .28)), ('larynx larynx-muscles', (.45, .65, .95)), ('trachea', (.55, .75, .70)), ('pharynx', (.95, .50, .60)), ('esophagus', (.95, .70, .35)), new('spine-ligaments')]
    shot(10, 'throat', [dict(show=neck, at=(-.65, -100, 1408), across=(1, 0, 0), wide=62, note='front band and rear wall of the throat in the midline, front to the left')] + [dict(show=neck, at=(0, -94, z), across=(0, 0, -1), up=(0, -1, 0), wide=44, note=f'from below, front on top (z {z})') for z in (1398, 1390)] + [dict(show=[('pharynx', (.90, .52, .52)), ('esophagus', (.92, .70, .40))], az=a, el=e, at=(0, -90, 1395), wide=60, note=n) for a, e, n in ((180, 0, 'throat and gullet from behind'), (140, 0, 'from behind and the left'), (180, -35, 'from behind and below'))], 3, mixed)
