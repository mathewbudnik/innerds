"""Cross-sections through the body and the modelled pieces, filled and labelled: what lies where, and how much room there is.

    from sect import section; section('z', 1440, (-10, 70, -140, -40), 'out.png')      axis, place (mm), box (a0, a1, b0, b1), file
"""
import glob, json, os, re, struct, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE))); sys.path.insert(0, ROOT + '/tools'); sys.dont_write_bytecode = True
import bp3d  # noqa: E402
FONT = ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc', 13)


def glb(path):
    """{part: (points in mm, triangles)} of a finished piece"""
    raw = open(path, 'rb').read(); n = struct.unpack('<I', raw[12:16])[0]; j, data = json.loads(raw[20:20 + n]), raw[28 + n:]; out = {}
    def arr(i):
        a = j['accessors'][i]; w = j['bufferViews'][a['bufferView']]; t = {5126: np.float32, 5123: np.uint16, 5125: np.uint32, 5121: np.uint8}[a['componentType']]; k = {'SCALAR': 1, 'VEC3': 3, 'VEC4': 4, 'VEC2': 2}[a['type']]
        return np.frombuffer(data, t, a['count'] * k, w.get('byteOffset', 0) + a.get('byteOffset', 0)).reshape(-1, k)
    for q in j['nodes']:
        if 'mesh' not in q: continue
        for m in j['meshes'][q['mesh']]['primitives']:
            x = arr(m['attributes']['POSITION']).astype(float) * 1000; out[q.get('extras', {}).get('part', q['name'])] = (np.stack([x[:, 0], -x[:, 2], x[:, 1]], 1), arr(m['indices']).reshape(-1, 3).astype(int))
    return out


def moved(own=True):
    """{shape id, or 'piece:part': (points in mm, triangles)}: what the pieces of this body have bent, moved or lengthened (their reshaped.npz), as the page takes it; own: with what this piece moves"""
    out = {}
    for p in sorted(glob.glob(f'{ROOT}/models/body/*/reshaped.npz')):
        if own or os.path.dirname(p) != HERE: d = np.load(p); out |= {k[:-2]: (d[k].astype(float) * 1000, d[k[:-1] + 'f'].astype(int)) for k in d.files if k.endswith('|v')}
    return out


def pieces(own=True):
    """{(piece, part): (points in mm, triangles)} of every finished piece but this one, as the page shows it"""
    M = moved(own); out = {}
    for p in sorted(glob.glob(f'{ROOT}/models/body/*/parts.json')):
        d = os.path.dirname(p); n = os.path.basename(d)
        if d != HERE and os.path.exists(f'{d}/{n}.glb'): out |= {(n, k): M.get(f'{n}:{k}', x) for k, x in glb(f'{d}/{n}.glb').items()}
    return {k: x for k, x in out.items() if len(x[1])}


NAMED = {e['id']: e['name'] or next((x['name'] for x in bp3d.CATALOG if x['id'] == e['id'] + 'M'), '') for e in bp3d.CATALOG}      # some shapes of the right side have no name: that of their mirror image
SKIP = re.compile(r'\bhair\b|cavity|ventricle|aqueduct|foramen|fossa|chamber|central canal|lacrimal lake|^skin$|vitreous|retina|lens$|iris$|cornea$|corona ciliaris|choroid$|bronchial tree|main bronchus|segmental vein|^prostate', re.I)
# hollow spaces, the skin, what lies inside the eyeball (its wall is there), and the twigs of the lung, which the page draws into the lung (its lobes are there)
COL = [(r'arter|aorta|trunk', (205, 60, 50)), (r'vein|sinus', (70, 100, 215)), (r'nerve|plexus|vagus|sympathetic|cord|gangli', (235, 200, 60)), (r'lymph|duct', (110, 190, 90)), (r'gland|tonsil|parotid', (235, 170, 110)), (r'cartilage', (150, 190, 205)), (r'skin', (225, 170, 150)),
       (r'bone|vertebra|atlas|axis|mandible|maxilla|sphenoid|ethmoid|vomer|rib|clavicle|tooth|incisor|canine|molar|disk|sternum|concha', (225, 215, 185)), (r'gyrus|lobe|lobule|insula|cerebell|pons|medulla|midbrain|peduncle|callosum|white', (200, 160, 185)), ('', (170, 95, 95))]
_all = None


def everything(extra=()):
    global _all
    if _all is None:
        _all = []; M = moved()
        for e in bp3d.CATALOG:
            n = NAMED[e['id']]; v, f = M.get(e['id'], (None, None)); b = np.array(e['bounds'], float) if v is None else np.array([v.min(0), v.max(0)])
            if n and b[1][2] > 1295 and not SKIP.search(n): _all.append((n, b, e['id'] if v is None else (v, f)))
        for (p, k), (v, f) in pieces().items():
            if v[:, 2].max() > 1295: _all.append((k + ' *', np.array([v.min(0), v.max(0)]), (v, f)))
    return _all + [(k, np.array([v.min(0), v.max(0)]), (v, f)) for k, (v, f) in dict(extra).items()]


def cut(v, f, k, at):
    h = v[:, k] - at + 1.3e-5; s = h[f]; c = f[(s.min(1) < 0) & (s.max(1) > 0)]
    if not len(c): return []
    s = h[c]; odd = np.where((s > 0).sum(1) == 1, (s > 0).argmax(1), (s < 0).argmax(1)); r = np.arange(len(c)); o, p, q = c[r, odd], c[r, (odd + 1) % 3], c[r, (odd + 2) % 3]
    key = lambda a, b: np.minimum(a, b) * len(v) + np.maximum(a, b); pt = lambda a, b: v[a] + (v[b] - v[a]) * (h[a] / (h[a] - h[b]))[:, None]
    ks = np.stack([key(o, p), key(o, q)], 1); ps = np.stack([pt(o, p), pt(o, q)], 1); nxt = {}
    for i, (a, b) in enumerate(ks): nxt.setdefault(a, []).append((i, 0)); nxt.setdefault(b, []).append((i, 1))
    used = np.zeros(len(ks), bool); loops = []
    for i in range(len(ks)):
        if used[i]: continue
        loop = [ps[i, 0], ps[i, 1]]; used[i] = True; end = ks[i, 1]
        while True:
            go = [(j, e) for j, e in nxt[end] if not used[j]]
            if not go: break
            j, e = go[0]; used[j] = True; loop.append(ps[j, 1 - e]); end = ks[j, 1 - e]
        loops.append(np.array(loop))
    return loops


def section(axis, at, box, out, px=1100, extra=(), only=None, no=None, label=True, dots=(), grid=10):
    k = 'xyz'.index(axis); a, b = [i for i in range(3) if i != k]; flip = axis == 'z'                     # horizontal cuts: front (-y) upwards, the body's left to the right
    sc = px / (box[1] - box[0]); H = int((box[3] - box[2]) * sc); im = Image.new('RGB', (px, H), (18, 18, 22)); names = []
    X = lambda q: [((p[a] - box[0]) * sc, (p[b] - box[2]) * sc if flip else H - (p[b] - box[2]) * sc) for p in q]
    items = [i for i in everything(extra) if i[1][0][k] <= at <= i[1][1][k] and i[1][0][a] < box[1] and i[1][1][a] > box[0] and i[1][0][b] < box[3] and i[1][1][b] > box[2]]
    order = lambda n: 0 if n.lower() == 'skin' else 1 if re.search(COL[8][0], n.lower()) else 2 if COL[7][0] and re.search(COL[7][0], n.lower()) else 4 if re.search('arter|vein|nerve|vagus|symp|sinus', n.lower()) else 3
    for n, bd, m in sorted(items, key=lambda i: order(i[0])):
        if (only and not re.search(only, n, re.I)) or (no and re.search(no, n, re.I)): continue
        if isinstance(m, str): v, f = bp3d.arrays(m); v = v * 1000; kk = np.round(v / .02).astype(np.int64); _, first, inv = np.unique(kk, axis=0, return_index=True, return_inverse=True); v, f = v[first], inv.ravel()[f]; f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]
        else: v, f = m
        L = cut(v, f, k, at)
        if not L: continue
        col = next(c for p, c in COL if re.search(p, n.lower())); mask = Image.new('1', im.size)
        for q in L:
            one = Image.new('1', im.size); ImageDraw.Draw(one).polygon(X(q), fill=1); mask = Image.fromarray(np.asarray(mask) ^ np.asarray(one))
        lay = Image.new('RGB', im.size, col); im.paste(Image.blend(im, lay, .55 if n.lower() != 'skin' else .3), (0, 0), mask); d = ImageDraw.Draw(im)
        for q in L:
            d.line(X(q) + X(q[:1]), fill=col, width=2); w = np.asarray(X(q)); c = w.mean(0); s = np.ptp(w, 0)
            if label and max(s) > 9 and 0 < c[0] < px and 0 < c[1] < H and n.lower() != 'skin': names.append((c, re.sub('left ', 'L ', re.sub('right ', 'R ', n, flags=re.I), flags=re.I)[:26]))
    d = ImageDraw.Draw(im)
    for g in np.arange(np.ceil(box[0] / grid) * grid, box[1], grid): x = (g - box[0]) * sc; d.line([(x, 0), (x, 6)], fill=(200, 200, 200)); d.text((x + 2, 6), f'{g:g}', fill=(170, 170, 180), font=FONT)
    for g in np.arange(np.ceil(box[2] / grid) * grid, box[3], grid): y = (g - box[2]) * sc if flip else H - (g - box[2]) * sc; d.line([(0, y), (6, y)], fill=(200, 200, 200)); d.text((8, y - 7), f'{g:g}', fill=(170, 170, 180), font=FONT)
    for c, n in names: d.text((c[0] - 3 * len(n), c[1] - 6), n, fill=(255, 255, 255), font=FONT, stroke_width=1, stroke_fill=(0, 0, 0))
    for p, r, col in dots:
        x, y = X([p])[0]; d.ellipse([x - r * sc, y - r * sc, x + r * sc, y + r * sc], outline=col, width=2)
    d.text((px - 120, H - 20), f'{axis} = {at:g} mm', fill=(255, 255, 255), font=FONT); im.save(out) if out else None; return im


def sheet(cuts, out, columns=2, px=1000, **k):
    ims = [section(*c[:2], c[2], None, px=px, **{**k, **(c[3] if len(c) > 3 else {})}) for c in cuts]; W = max(i.width for i in ims); H = max(i.height for i in ims); r = -(-len(ims) // columns); s = Image.new('RGB', (W * columns + 8 * (columns - 1), H * r + 8 * (r - 1)), (70, 72, 80))
    for i, m in enumerate(ims): s.paste(m, ((W + 8) * (i % columns), (H + 8) * (i // columns)))
    s.save(out); return s.size
