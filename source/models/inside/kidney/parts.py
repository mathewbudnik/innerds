"""A left kidney with its vessels, ureter and adrenal gland, cut open along its own middle plane.

The outline is the Human Reference Atlas's left kidney, evened out and flattened to a measured thickness. The atlas has
no hollow, no fat and no real pyramids, so everything inside is built here from published sizes, after the plan in
plan.py. Everything is in millimetres in the kidney's own upright frame (plan.py); make() turns it into the body's.
"""
import glob, os, subprocess
import numpy as np
import plan
from plan import least, most, noise, smooth, unit

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
SOURCES, RULES = [], []
CREDIT = 'Outline: Browne, Kristen, and Heidi Schlehlein. 2024. "3D Reference Organ for Kidney, Male, Left v1.3." https://doi.org/10.48539/HBM759.JKKF.434 HuBMAP CCF 3D Reference Object Library, CC BY 4.0. Made from the Visible Human Male, courtesy of the U.S. National Library of Medicine. Changed: made a little narrower and thinner, rounder at the lower end, painted. Place, tilt and course of the ureter after BodyParts3D, © The Database Center for Life Science licensed under CC Attribution 4.0 International (https://dbarchive.biosciencedbc.jp/en/bodyparts3d/lic.html). The inside and the adrenal gland modeled from published measurements.'

GRAIN = dict(mottle=0, over=1, relief=0, fine=1)
TISSUE = {  # sRGB colour, roughness, opacity, picture
    'outside': ['#ffffff', .30, 1, f'{HERE}/tmp/outside.png'], **{f'cut {k}': ['#ffffff', .46, 1, f'{HERE}/tmp/face-{k}.png'] for k in ('top', 'bottom')}, **{f'cut pyramid {k}': ['#ffffff', .50, 1, f'{HERE}/tmp/face-{k}.png'] for k in ('top', 'bottom')},
    'cortex': ['#74383a', .45], 'pyramid': ['#5a2a2e', .50], 'papilla': ['#87474a', .42], 'pore': ['#2b0d0e', .7], 'lining': ['#cb9f95', .26], 'funnel': ['#c9a795', .36],
    'renal artery': ['#a43c36', .36], 'renal vein': ['#4b5d84', .32], 'fat': ['#d4944f', .28], 'adrenal gland': ['#ffffff', .24, 1, f'{HERE}/tmp/adrenal.png'],
    'capsule': ['#eab9a6', .5, .3],
}
STAY, PYR, CUPS, VES, FAT, FRONT, OUT = 'Cortex and columns', 'Pyramids', 'Cups and funnel', 'Vessels', 'Fat', 'Front half', 'Outside'

# ------------------------------------------------------------------ frames
CENTRE = np.array([-1., 0, -1])                                             # the outline is a distance from here in every direction,
HALF = np.array([34., 20, 60])                                              # as a share of an egg this large
_u, _w, _l = (.985, .160, .067), (.148, -.975, .165), (-.092, .152, .984)   # the kidney's outer edge, front and top in BodyParts3D's body
_a, _, _b = np.linalg.svd(np.stack([_u, np.negative(_w), _l]))
TURN = _a @ _b
PLACE = np.array([62.1, -79.2, 1037.9])                                     # and its middle there
to_body = lambda v: (v @ TURN + PLACE) / 1000
off = lambda x, y, z: (np.array([x, y, z], float) @ TURN).round(2).tolist()  # a move given as seen facing the cut

both = lambda key, text: {key: text, f'{key}-front': text}                    # one caveat for both halves of a part
PAGE = {
    'order': 14, 'title': 'The human kidney', 'kicker': 'A left kidney', 'blurb': 'A left kidney with its vessels, ureter and the adrenal gland on top.',
    'camera': {'azimuth': -14, 'elevation': 7, 'fov': 24}, 'apartView': {'azimuth': 16, 'elevation': 5}, 
    'view': {g: {'azimuth': 16, 'elevation': 5, 'names': names} for g, names in (  # every stop names what has just come free
        (OUT, ['capsule', 'adrenal-gland', 'cortex-front']), (FRONT, ['cortex-front', 'pyramid', 'renal-artery', 'renal-vein', 'ureter']), (FAT, ['sinus-fat', 'renal-artery', 'renal-vein', 'ureter']),
        (VES, ['renal-artery', 'renal-vein', 'pyramid', 'ureter']), (CUPS, ['renal-pelvis', 'minor-calyx', 'ureter', 'renal-artery']), (PYR, ['pyramid', 'cortex', 'renal-pelvis', 'renal-artery', 'renal-vein']))},
    'groups': [STAY, PYR, CUPS, VES, FAT, FRONT, OUT],
    'label': ['renal-artery', 'renal-vein', 'cortex-front', 'pyramid', 'ureter', 'adrenal-gland', 'renal-pelvis', 'columns', 'minor-calyx', 'papilla', 'sinus-fat', 'major-calyx', 'capsule'],
    'turn': {FRONT: [TURN[2].round(5).tolist(), -172, (to_body(np.array([-46., 0, 0])) * 1000).round(2).tolist()]},        # the front half opens like the cover of a book, on a hinge beside the hilum
    'explode': {
        STAY: off(0, 0, 0), PYR: off(62, -12, 8), CUPS: off(42, -12, -91), VES: off(-47, -22, -109), FAT: off(-84, 0, 103), FRONT: off(-1, 0, 0), 'capsule': off(-36, 0, 112), 'adrenal-gland': off(38, 0, 54)},
    'wide': {
        PYR: off(199, 0, 0), CUPS: off(-150, 0, 10), VES: off(-232, 0, 0), FAT: off(144, 0, -30), 'capsule': off(74, 0, 0), 'adrenal-gland': off(156, 0, 14)},
    'chips': {'Urine path': {'parts': [k + f for k in ('papilla', 'minor-calyx', 'major-calyx', 'renal-pelvis') for f in ('', '-front')] + ['ureter'], 'detail': 'Cups, funnel, ureter'},
              'Vessels': {'parts': ['renal-artery', 'renal-vein'], 'detail': 'Artery in, vein out'},
              'Tissue': {'parts': [k + f for k in ('cortex', 'columns', 'pyramid', 'papilla') for f in ('', '-front')], 'detail': 'Without its contents', 'through': [f'{k}-front' for k in ('cortex', 'columns', 'pyramid', 'papilla')], 'view': {'azimuth': -14, 'elevation': 7}},
              'Around it': {'parts': ['capsule', 'sinus-fat', 'sinus-fat-front', 'adrenal-gland'], 'detail': 'Covering, fat, gland'}},
    'status': {'all': 'reconstruction'},
    'same': {'cortex': 'left-cortex', **{f'{k}-front': f'left-{k}' for k in ('cortex', 'columns', 'pyramid', 'papilla', 'minor-calyx', 'major-calyx', 'renal-pelvis', 'sinus-fat')}},        # they share a text; with "left-" before it the kit keeps the name a part has here, so that no name stands on the model twice
    'tissue': {
        'outside': {**GRAIN, 'relief': .10, 'fine': 1.1, 'shine': .6}, **{f'cut {k}': {**GRAIN, 'relief': .16, 'fine': .35, 'shine': .3} for k in ('top', 'bottom')}, **{f'cut pyramid {k}': {**GRAIN, 'relief': .12, 'fine': .3, 'shine': .3} for k in ('top', 'bottom')},
        'cortex': dict(mottle=.22, over=2.5, relief=.12, fine=.9), 'pyramid': {'strands': [1.0, .3], 'second': '#87474a', 'glint': [.05, .02, .02]}, 'papilla': {'strands': [1.0, .3], 'second': '#87474a', 'glint': [.05, .02, .02]}, 'pore': GRAIN,
        'lining': dict(mottle=.12, over=2.5, relief=.08, fine=.7), 'funnel': {'strands': [1.6, .45], 'second': '#c9a795', 'glint': [.03, .03, .03]},
        'renal artery': {'strands': [1.4, .4], 'second': '#d98a80', 'glint': [.05, .02, .02]}, 'renal vein': dict(mottle=.1, over=3, relief=.1, fine=1.4),
        'fat': dict(mottle=.18, over=2, relief=.12, fine=.9), 'adrenal gland': {**GRAIN, 'relief': .12, 'fine': .8},
        'capsule': {'strands': [3.2, .6], 'second': '#eab9a6', 'glint': [.25, .22, .2], 'clear': [.16, .8], 'sunk': .2},
    },
    'notes': ['The outline and the opening on the inner side are those of the left kidney in the Human Reference Atlas, made a little narrower and thinner to fit measured kidneys, and a little rounder at the lower end. Everything inside is built from published measurements, not scanned from one person.',
              'This kidney is 12.3 cm long, 6.7 cm wide and 4 cm thick (4.9 by 2.7 by 1.6 in), a little larger than the 12 by 6 by 3 cm given for the capsule (K1).',
              'No two kidneys are alike. This one has nine minor calyces and eleven pyramids: at the top and at the bottom, two pyramids share one papilla. Its pyramids take up less room than the average measured on scans (M2).',
              'The stripes, the shallow grooves on the outside, the lobules of the fat, the paths of the vessels and the small stellate (star shaped) veins follow rules, not a photograph. The finest vessels are drawn thicker than they are.',
              'Red marks the artery and blue the vein, as in most anatomy books. The other colors follow photographs, most of them of fresh organs. The yellow of the fat is set by eye.',
              'A real cut would open some of the vessels too. Here they stay whole and stay with the back half, so that you can follow them. The front half keeps only the grooves they lay in.',
              'The artery, the vein and the ureter are cut short. The opening they pass through, the hilum, is a gap and not a piece, so it is not in the list.'],
    'note': {**both('cortex', 'How thick it measures depends on the method: about 1 cm (0.4 in) on ultrasound (K11), about 0.7 cm (0.3 in) on CT scans of 1,040 people (M1). Over the pyramids this model has about 0.63 cm (0.25 in).'),
             **both('pyramid', "The count depends on who counts: about nine (K18), 8 to 18 (K7), or 21 on CT scans of 2,876 kidney donors (M2). This model has eleven."),
             **both('papilla', 'The openings on the tips are drawn larger than they are. A tip that is cut through shows half of them.'), **both('minor-calyx', 'The thickness of the wall is drawn by eye.'),
             **both('sinus-fat', 'How much there is depends on the method: on average 28 cubic cm in the left kidney on MRI scans of 126 adults (X29), 5 on CT scans of 130 (M3). This model has about 12. The lobules are drawn by rule.'),
             'renal-artery': 'Cut short here. The finest branches are drawn thicker than they are.', 'renal-vein': 'Cut short here, and blue only to tell it from the artery. The course of the small adrenal vein is drawn by eye.', 'ureter': 'Cut short here, to about the first 5 cm (2 in).',
             'capsule': 'We found no measured thickness, so the model shows it as a thin skin. Its faint fibers are drawn by rule.',
             'adrenal-gland': "Sources differ on its weight: 4 to 5 g (K27), or 1.5 to 2.5 g (K28). This one has about the average volume on CT scans of 554 men, 3.2 cubic cm (M4), which would weigh a little over 3 g. The shape follows drawings and a photograph, and its vessels are drawn by rule."},
    'sources': [
        {'id': 'M1', 'title': 'Normal kidney size and its influencing factors: a 64-slice MDCT study of 1.040 asymptomatic patients (BMC Urology, 2009)', 'url': 'https://pmc.ncbi.nlm.nih.gov/articles/PMC2813848/', 'licence': 'CC BY 2.0; used for facts only, no text copied', 'credit': 'Bernhard Glodny and others; doi 10.1186/1471-2490-9-19; read through Europe PMC', 'accessed': '2026-12-24'},
        {'id': 'M2', 'title': 'The Number and Size of Individual Kidney Medullary Pyramids is Associated with Clinical Characteristics, Kidney Biopsy Findings, and CKD Outcomes among Kidney Donors (Journal of the American Society of Nephrology, 2023)', 'url': 'https://pmc.ncbi.nlm.nih.gov/articles/PMC10561778/', 'licence': 'CC BY-NC-ND 4.0; used for facts only, no text copied', 'credit': 'Adriana V. Gregory and others; doi 10.1681/ASN.0000000000000203; read through Europe PMC', 'accessed': '2026-12-24'},
        {'id': 'M3', 'title': 'Volumetric evaluation of renal sinus adipose tissue on computed tomography images in bilateral nephrolithiasis patients (International Urology and Nephrology, 2020)', 'url': 'https://pmc.ncbi.nlm.nih.gov/articles/PMC7270052/', 'licence': 'CC BY 4.0; used for facts only, no text copied', 'credit': 'Peng Lin and others; doi 10.1007/s11255-020-02395-0; read through Europe PMC', 'accessed': '2026-12-24'},
        {'id': 'M4', 'title': 'Age-related morphometrics of normal adrenal glands based on deep learning-aided segmentation (Heliyon, 2023)', 'url': 'https://pmc.ncbi.nlm.nih.gov/articles/PMC10279821/', 'licence': 'CC BY-NC-ND 4.0; used for facts only, no text copied', 'credit': 'Yuanchong Chen and others; doi 10.1016/j.heliyon.2023.e16810; read through Europe PMC', 'accessed': '2026-12-24'}],
}


# ------------------------------------------------------------------ the outline
def outline(v, f):
    """The atlas's capsule is a thin double skin, open at the hilum. Give back its outer side as a grid of points in rings,
    the opening closed by a soft membrane."""
    v = v * [.92, 40 / 48.8, 1]                                              # narrowed a little, and flattened to 40 mm
    v[:, 1] -= (v[:, 1].min() + v[:, 1].max()) / 2
    a, b, c = (v[f[:, k]] for k in range(3))
    n, m = np.cross(b - a, c - a), (a + b + c) / 3
    n *= np.sign(np.einsum('ij,ij->', a - m.mean(0), n))
    area = np.linalg.norm(n, axis=1).clip(1e-12)
    d = (m - CENTRE) / HALF
    away = d / np.linalg.norm(d, axis=1)[:, None]
    e = away / HALF
    out = np.einsum('ij,ij->i', n, e) / area / np.linalg.norm(e, axis=1) > .35
    away, far, area = away[out], np.linalg.norm(d[out], axis=1), area[out]
    lat, lon = np.linspace(-np.pi / 2, np.pi / 2, 181)[1:-1], np.arange(360) / 180 * np.pi
    way = np.stack([np.cos(lat)[:, None] * np.cos(lon), np.cos(lat)[:, None] * np.sin(lon), np.repeat(np.sin(lat)[:, None], 360, 1)], -1)
    flat, r, w = way.reshape(-1, 3), [], []
    for i in range(0, len(flat), 4000):
        near = np.exp((flat[i:i + 4000] @ away.T - 1) / np.radians(3.6) ** 2) * area
        w.append(near.sum(1)); r.append(near @ far / near.sum(1).clip(1e-30))
    r, w = np.concatenate(r).reshape(way.shape[:2]), np.concatenate(w).reshape(way.shape[:2])
    hole = w < .35 * np.median(w)
    i, j = np.nonzero(hole)
    box = np.s_[i.min() - 1:i.max() + 2, j.min() - 1:j.max() + 2]
    g, hole = r[box], hole[box]
    g[hole] = .8
    k = 1 / np.cos(lat[box[0]])[1:-1, None] ** 2
    for _ in range(6000):                                                    # a soap film over the opening
        mean = (g[2:, 1:-1] + g[:-2, 1:-1] + k * (g[1:-1, 2:] + g[1:-1, :-2])) / (2 + 2 * k)
        g[1:-1, 1:-1][hole[1:-1, 1:-1]] = mean[hole[1:-1, 1:-1]]
    r *= 1 + .05 * np.exp(-(np.arccos((way @ unit([.358, 0, -.934])).clip(-1, 1)) / np.radians(20)) ** 2)      # the atlas's is flat along the lower outer edge; here up to 2.6 mm rounder, by eye
    return way * r[..., None] * HALF + CENTRE


# ------------------------------------------------------------------ fields on a grid, and surfaces from them
class Box:
    """A grid of points, `step` mm apart."""
    def __init__(self, low, high, step):
        self.step = step
        self.first = np.floor(np.array(low) / step).astype(int)
        self.shape = np.ceil(np.array(high) / step).astype(int) - self.first + 1
        self.low = self.first * step
        self.x, self.y, self.z = (((np.arange(n) + k) * step).astype(np.float32) for n, k in zip(self.shape, self.first))
        self.xyz = self.x[:, None, None], self.y[None, :, None], self.z[None, None]

    def at(self, a, p):
        """The value of a field between the points of the grid."""
        q = (np.asarray(p, float) - self.low) / self.step
        q = np.clip(q, 0, np.array(a.shape) - 1.001)
        i = q.astype(int)
        t = q - i
        out = 0
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    w = abs(1 - dx - t[..., 0]) * abs(1 - dy - t[..., 1]) * abs(1 - dz - t[..., 2])
                    out = out + w * a[i[..., 0] + dx, i[..., 1] + dy, i[..., 2] + dz]
        return out

    def surface(self, a, level=0.0):
        """Points, triangles and the way out at each point, where a field passes a level."""
        import openvdb
        g = openvdb.FloatGrid(1e3)
        g.transform = openvdb.createLinearTransform(self.step)
        g.copyFromArray(np.pad(np.broadcast_to(a, self.shape), 1, constant_values=1e2).astype(np.float32), ijk=tuple(int(k) - 1 for k in self.first))
        v, t, q = g.convertToPolygons(isovalue=level, adaptivity=0)
        v, q = v.astype(float), q.astype(np.int64)
        short = np.linalg.norm(v[q[:, 0]] - v[q[:, 2]], axis=1) < np.linalg.norm(v[q[:, 1]] - v[q[:, 3]], axis=1)
        f = np.concatenate([t.astype(np.int64), q[short][:, [0, 1, 2]], q[short][:, [0, 2, 3]], q[~short][:, [0, 1, 3]], q[~short][:, [1, 2, 3]]])
        return v, f, self.slope(a, v)                                        # its triangles always face the way the field rises, as do these normals

    def slope(self, a, v):
        h = self.step * .75
        n = np.stack([self.at(a, v + h * e) - self.at(a, v - h * e) for e in np.eye(3)], 1)
        return n / np.linalg.norm(n, axis=1, keepdims=True).clip(1e-9)


def distance(v, f, box):
    """How far every point of a box is from a closed surface, negative inside."""
    import openvdb
    g = openvdb.FloatGrid.createLevelSetFromPolygons(np.ascontiguousarray(v, np.float32), triangles=np.ascontiguousarray(f, np.uint32), transform=openvdb.createLinearTransform(box.step), exBandWidth=30 / box.step, inBandWidth=45 / box.step)
    a = np.zeros(box.shape, np.float32)
    g.copyToArray(a, ijk=tuple(int(i) for i in box.first))
    return a


def trim(v, f, n, keep):
    """The part of a surface where `keep` (a number for each point) is positive, cut clean along its zero line.
    Gives back points, triangles, normals, and the cut line: pairs of points."""
    keep = np.where(abs(keep) < 1e-4, 1e-4, keep)
    inside = keep > 0
    count = inside[f].sum(1)
    one, two = f[count == 1], f[count == 2]
    roll = lambda t, first: np.take_along_axis(t, (np.argmax(first, 1)[:, None] + np.arange(3)) % 3, 1)
    one, two = roll(one, inside[one]), roll(two, ~inside[two])
    pairs = np.concatenate([one[:, [0, 1]], one[:, [0, 2]], two[:, [0, 1]], two[:, [0, 2]]])
    key, at = np.unique(np.sort(pairs, 1), axis=0, return_inverse=True)
    a, b = key.T
    t = (keep[a] / (keep[a] - keep[b]))[:, None]
    v2, n2 = v[a] + t * (v[b] - v[a]), n[a] + t * (n[b] - n[a])
    at = at.ravel() + len(v)
    p, q, r, s = np.split(at, np.cumsum([len(one), len(one), len(two)]))
    f = np.concatenate([f[count == 3], np.stack([one[:, 0], p, q], 1), np.stack([r, two[:, 1], two[:, 2]], 1), np.stack([r, two[:, 2], s], 1)])
    line = np.concatenate([np.stack([p, q], 1), np.stack([r, s], 1)])
    v, n = np.concatenate([v, v2]), np.concatenate([n, n2])
    used, back = np.unique(f, return_inverse=True)
    place = np.zeros(len(v), np.int64)
    place[used] = np.arange(len(used))
    return v[used], back.reshape(-1, 3), n[used], place[line]


def lid(line, field, side, sheet, every):
    """The cut face that closes a body along the lines where the sheet y = sheet(x, z) went through it. `field(p)` is negative inside."""
    from mathutils import Vector
    from mathutils.geometry import delaunay_2d_cdt
    p, at = np.unique(line.reshape(-1, 3).round(5), axis=0, return_inverse=True)
    at = at.reshape(-1, 2)
    at = at[at[:, 0] != at[:, 1]]
    flat = p[:, [0, 2]]
    low, high = flat.min(0), flat.max(0)
    g = np.stack(np.meshgrid(np.arange(low[0], high[0], every), np.arange(low[1], high[1], every * .87), indexing='ij'), -1)
    g[:, ::2, 0] += every / 2
    g = g.reshape(-1, 2)
    on = lambda q: np.stack([q[:, 0], sheet(q[:, 0], q[:, 1]), q[:, 1]], 1)
    g = g[field(on(g)) < -.4 * every]
    q = np.concatenate([flat, g])
    got = delaunay_2d_cdt([Vector(k) for k in q.tolist()], at.tolist(), [], 0, 1e-5)
    q, f = np.array([tuple(k) for k in got[0]]), np.array([k for k in got[2] if len(k) == 3])
    v = on(q)
    f = f[(field(v[f].mean(1)) < 0) & (np.max([field((v[f[:, k]] + v[f[:, k - 1]]) / 2) for k in range(3)], 0) < .3)]        # none that spans a gap
    a = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])[:, 1]
    f = np.where((a * side > 0)[:, None], f[:, ::-1], f)                     # the back half's face looks to the front
    h = .05
    n = np.stack([(sheet(q[:, 0] + h, q[:, 1]) - sheet(q[:, 0] - h, q[:, 1])) / 2 / h, np.full(len(q), -1.), (sheet(q[:, 0], q[:, 1] + h) - sheet(q[:, 0], q[:, 1] - h)) / 2 / h], 1)
    used, back = np.unique(f, return_inverse=True)
    return v[used], back.reshape(-1, 3), side * (n / np.linalg.norm(n, axis=1, keepdims=True))[used]


CORNERS = set()                                                              # the points of a shared edge that stay where they are: see split() and stays()


def split(sheet, field):
    """A surface parted along the zero line of a field: the side where it is positive, and the other. Between a few of its points the line is
    drawn straight, and these few stay when each piece is thinned by itself. So both keep the same edge, and no slit opens between them."""
    field = np.where(abs(field) < 1e-4, 1e-4, field)
    one, two = trim(*sheet, field), trim(*sheet, -field)
    if len(one[3]):
        first = one[3].min()                                                 # trim puts the points of the line last, in the same order on both sides
        p, ways = one[0][first:].copy(), {}
        for a, b in (one[3] - first).tolist():
            ways.setdefault(a, []).append(b)
            ways.setdefault(b, []).append(a)
        for start in sorted(ways, key=lambda i: len(ways[i])):               # lines with two ends from one of them, then the rings
            path = [start]
            while ways[path[-1]]:
                path.append(ways[path[-1]].pop())
                ways[path[-1]].remove(path[-2])
            if len(path) < 2:                                                # part of a ring that is done
                continue
            q, keep, todo = p[path].copy(), {0, len(path) - 1}, [(0, len(path) - 1)]
            while todo:                                                      # as few corners as hold the line to .04 mm
                i, j = todo.pop()
                if j - i > 1:
                    way, off = q[j] - q[i], q[i + 1:j] - q[i]
                    far = np.linalg.norm(off - (off @ way / max(way @ way, 1e-9)).clip(0, 1)[:, None] * way, axis=1)
                    if far.max() > .04:
                        k = i + 1 + int(far.argmax())
                        keep.add(k)
                        todo += [(i, k), (k, j)]
            keep, run = sorted(keep), np.append(0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1)))
            for k in range(3):
                p[path, k] = np.interp(run, run[keep], q[keep, k])
            CORNERS.update(c.tobytes() for c in p[path][keep])
        one[0][first:] = two[0][two[3].min():] = p
    return one[:3], two[:3]


def stays(v, f):
    """The thinning step leaves a point alone where `second` jumps to a neighbour by more than its --tint (build.env): here from each corner to one
    of its neighbours. Below 0 it means nothing else."""
    t = np.where([c.tobytes() in CORNERS for c in v], -1., -2.)
    a, b = np.concatenate([f[:, k] for k in ([0, 1], [1, 2], [2, 0], [1, 0], [2, 1], [0, 2])]).T
    next_to = (t[a] == -1) & (t[b] == -2)
    t[b[next_to][np.unique(a[next_to], return_index=True)[1]]] = -3
    return t


def share(sheet, mine, lap=0.0, dip=.2):
    """The part of a sheet where mine(points) is positive. With a lap it reaches so many mm past that border and dips there, by more than
    thinning can move it: the neighbour's edge covers it, and no slit shows between the two. A flat cut face need not dip: both sheets show the same picture."""
    v, f, n = trim(*sheet, mine(sheet[0]) + lap)[:3]
    return (v - dip * n * smooth(-mine(v), 0, .4)[:, None] if lap else v), f, n


def halves(body, field, sheet, every, front=None):
    """Both halves of a closed body: ((points, triangles, normals) of its own skin, the same of its cut face) for the back and the front."""
    v, f, n = body
    out = []
    for side, sheet in ((1, sheet), (-1, front or sheet)):
        s = side * (v[:, 1] - sheet(v[:, 0], v[:, 2]))
        a, b, c, line = trim(v, f, n, s)
        a = a.copy()
        edge = np.unique(line)
        a[edge, 1] = sheet(a[edge, 0], a[edge, 2])
        out.append(((a, b, c), lid(a[line], field, side, sheet, every)))
    return out


FACE = np.array([-37.5, -62.5, 34, 60.5])                                    # what the pictures of the cut face cover: x and z from, to
FACE_MIDDLE = (FACE[1] + FACE[3]) / 2                                        # one picture above this height, one below


LAP = 1.0                                                                    # and each goes this far past it


def face_uv(v, side):
    low = np.array([FACE[0], FACE_MIDDLE - LAP if side > 0 else FACE[1]])
    return (v[:, [0, 2]] - low) / [FACE[2] - FACE[0], FACE[3] - FACE_MIDDLE + LAP]


OUTER = np.array([48., 78])                                                  # half the size of each of the two maps of the outside, in mm


def outer_uv(v, side):
    """Where a point of the outside lies in its picture: the back in the left half, the front in the right."""
    d = (v - CENTRE) / HALF
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    a = np.arccos((side * d[:, 1]).clip(-1, 1)) / (np.pi / 2) / 1.06         # 0 in the middle of the back or front, 1 a little past the edge
    q = d[:, [0, 2]] / np.linalg.norm(d[:, [0, 2]], axis=1, keepdims=True).clip(1e-9) * a.clip(0, 1)[:, None]
    return np.stack([(.25 if side > 0 else .75) + q[:, 0] * .25, .5 + q[:, 1] * .5], 1)


def lumps(x, y, z, size, seed=5):
    """Rounded lobules, like a heap of soap bubbles: 0 at the middle of each, about 1 in the creases between them."""
    rng = np.random.default_rng(seed)
    table = rng.uniform(.15, .85, (4096, 3)).astype(np.float32)
    p = [np.asarray(q, np.float32) / size + 200 for q in np.broadcast_arrays(x, y, z)]
    i = [np.floor(q).astype(np.int32) for q in p]
    first = np.full(p[0].shape, 9, np.float32)
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            for c in (-1, 0, 1):
                t = table[((i[0] + a) * 73 + (i[1] + b) * 1181 + (i[2] + c) * 2459) & 4095]
                d = (i[0] + a + t[..., 0] - p[0]) ** 2 + (i[1] + b + t[..., 1] - p[1]) ** 2 + (i[2] + c + t[..., 2] - p[2]) ** 2
                first = np.minimum(first, d)
    return first / .55


knife = lambda x, z: .42 * noise(x, 0 * x, z, 12, 21) + .16 * noise(x, 0 * x, z, 5, 22)      # no cut face is quite flat
opening = lambda x, z: knife(x, z) - 11 * smooth(-x, 18.5, 27) * smooth(-z, -5, 1)            # through the funnel the cut comes forward, so that it stays whole outside
lobules = lambda x, y, z: 2.3 * lumps(x, y, z, 7.2) + .6 * lumps(x, y, z, 3.4, 6)             # how deep the creases between lobules of fat are, in mm
bulge = lambda x, z: -1.1 + 1.1 * lobules(x, 0 * x, z)


def relief(x, y, z):
    """How uneven the outside is, in mm: shallow dents, and faint grooves over the columns, where the lobes of a child's kidney met. By eye, after photographs."""
    lobes = np.stack([np.broadcast_to(plan.lobe(x, y, z, *l)[0], np.broadcast_shapes(x.shape, y.shape, z.shape)) for lobes in plan.PYRAMIDS.values() for l in lobes])
    first, second = np.partition(lobes, 1, 0)[:2]
    return .30 * noise(x, y, z, 13, 91) + .17 * noise(x, y, z, 6.5, 92) + (.55 + .35 * noise(x, y, z, 17, 93)) * np.exp(-((second - first) / 8) ** 2)


def samples(points, step=.8, sway=0.0):
    """A path of (x, y, z, radius) as evenly spaced points, radii and directions; `sway` lets it wander a little."""
    from shapes import along, smooth_path
    way = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points[:, :3], axis=0), axis=1))])
    n = max(4, int(way[-1] / step))
    p, u = smooth_path(points[:, :3], n), np.linspace(0, 1, n)
    for _ in range(12):                                                      # no sharp turns
        p[1:-1] = (p[:-2] + 2 * p[1:-1] + p[2:]) / 4
    r = np.interp(u, way / way[-1], points[:, 3])
    if sway:
        q, ends = p.T, np.sin(np.pi * u) ** .5
        p = p + sway * (ends * np.stack([noise(*q, 7, 71), .2 * noise(*q, 7, 72), noise(*q, 7, 73)])).T
        p[:, 1] += smooth(-abs(p[:, 1]), -2.4, -.9) * knife(p[:, 0], p[:, 2])        # those in the cut lie in it all along
        r = r * (1 + .07 * noise(*q, 4, 74))
    return p, r, along(p)


def branches(paths, box, blend):
    """The distance from a tree of tubes, melted together where they meet. Paths: (points, radii, directions, squash)."""
    a = np.full(box.shape, 5., np.float32)
    for p, r, _, squash in paths:
        r = r.clip(1.15 * box.step)                                          # thinner ones would break up on this grid
        room = r.max() + 2
        i = np.clip(np.floor((p.min(0) - room - box.low) / box.step).astype(int), 0, box.shape - 1)
        j = np.clip(np.ceil((p.max(0) + room - box.low) / box.step).astype(int) + 1, 1, box.shape)
        if (j <= i).any():
            continue
        own = np.full(j - i, 5., np.float32)
        for k in range(len(p) - 1):
            m = max(r[k], r[k + 1]) + 2
            u = np.clip(np.floor((np.minimum(p[k], p[k + 1]) - m - box.low) / box.step).astype(int), i, j) - i
            w = np.clip(np.ceil((np.maximum(p[k], p[k + 1]) + m - box.low) / box.step).astype(int) + 1, i, j) - i
            if (w <= u).any():
                continue
            cut = tuple(slice(*q) for q in zip(u, w))
            x, y, z = box.x[i[0] + u[0]:i[0] + w[0], None, None], box.y[None, i[1] + u[1]:i[1] + w[1], None], box.z[None, None, i[2] + u[2]:i[2] + w[2]]
            own[cut] = np.minimum(own[cut], plan.chain(x, y, z, [(*p[k], r[k]), (*p[k + 1], r[k + 1])], squash))
        cut = tuple(slice(*q) for q in zip(i, j))
        a[cut] = least(a[cut], own, blend)
    return a


def filled(mask, r):
    """How much of the small block round every point of a grid is taken, 0 to 1; it reaches r steps each way."""
    a = mask.astype(np.float32)
    for k in range(3):
        s = np.cumsum(np.pad(np.moveaxis(a, k, 0), [(r + 1, r), (0, 0), (0, 0)]), 0)
        a = np.moveaxis((s[2 * r + 1:] - s[:-2 * r - 1]) / (2 * r + 1), 0, k)
    return a


def lumps_only(v, f, n, least=40):
    """A surface without the pieces of it that hold less than so many cubic mm."""
    name = np.arange(len(v))
    while True:                                                              # every point takes the lowest number among its neighbours, until a piece has one number
        low = name.copy()
        np.minimum.at(low, f.ravel(), np.repeat(name[f].min(1), 3))
        low = low[low]
        if (low == name).all():
            break
        name = low
    size = np.bincount(name[f[:, 0]], np.einsum('ij,ij->i', v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])) / 6, len(v))
    f = f[abs(size[name[f[:, 0]]]) > least]
    used, back = np.unique(f, return_inverse=True)
    return v[used], back.reshape(-1, 3), n[used]


def follow(v, spots, runs):
    """For every point the way the paths beside it run, given at some spots; where two meet, one goes over into the other."""
    out = []
    for q in np.array_split(v, max(1, len(v) * len(spots) // 20_000_000)):
        d = np.sqrt(((q[:, None] - spots[None]) ** 2).sum(-1))
        w = np.exp((d.min(1, keepdims=True) - d) / .9) @ runs
        out.append(w / np.linalg.norm(w, axis=1, keepdims=True).clip(1e-6))
    return np.concatenate(out)


def make(add):
    import time
    from arrays import meshes
    from shapes import along, join, solid, tube
    t0, rng = time.time(), np.random.default_rng(3)
    a = np.arange(5) * np.pi * .4
    DOT = solid(np.array([[[np.cos(b + k * np.pi / 5) * .894, np.sin(b + k * np.pi / 5) * .894, .447 * (2 * k - 1)] for b in a] for k in (0, 1)]))
    say = lambda *a: print(f'KIDNEY {time.time() - t0:5.1f} s', *a, flush=True)

    def put(key, name, group, tissue, v, f, n=None, uv=None, second=None, fibre=None):
        turn = lambda p: None if p is None else p @ TURN
        name += ', back half' if key == 'cortex' else ', front half' if group == FRONT and key != 'cortex-front' else ''        # the cortex one sees first keeps the plain name
        if n is not None:                                                    # light and tapping both go wrong where a triangle faces one way and its light the other
            c = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
            against, area = (np.linalg.norm(c[m], axis=1).sum() / 2 for m in (np.einsum('ij,ij->i', c, n[f].sum(1)) < 0, slice(None)))
            assert against < max(5, .02 * area), f'{key} ({tissue}): {against:.0f} of {area:.0f} mm2 face against their light'
        if second is None or not np.any(second):
            second = stays(v, f)
        add(key, name, group, tissue, to_body(v), f, second, turn(fibre), uv, turn(n))

    def picture(key, name, group, tissue, sheet, **more):
        """A piece of the cut face: its picture comes in an upper and a lower half, which lap over each other a little."""
        for half, side in (('top', 1), ('bottom', -1)):
            v, f, n, _ = trim(*sheet, side * (sheet[0][:, 2] - FACE_MIDDLE) + .6 * LAP)
            if len(f):
                put(key, name, group, f'{tissue} {half}', v, f, n, uv=face_uv(v, side), **{k: g(v) for k, g in more.items()})

    # ---- the outline, in the kidney's own frame
    path = glob.glob(f'{ROOT}/research/body/atlas/kidney-male-left/*.glb')[0]
    v, f = next((v, f) for ob, v, f in meshes(path) if 'kidney_capsule' in ob.name)
    e1, e2, e3 = (.473, -.684, .556), (.835, .549, -.034), (-.282, .48, .831)        # the atlas kidney's own axes: front, outer edge, top
    a, _, b = np.linalg.svd(np.stack([e2, np.negative(e1), e3]))
    rings = outline((v * 1000 - [74.2, 28.6, 307.5]) @ (a @ b).T, f)
    skin = solid(rings)
    say('outline', np.ptp(skin[0], axis=0).round(1))

    box = Box((-39, -23, -67), (36, 23, 64), .4)
    x, y, z = box.xyz
    volume = lambda mask: round(float(mask.sum()) * box.step ** 3 / 1000, 1)
    depth, at = distance(*skin, box), np.stack(np.broadcast_arrays(x, y, z), -1)
    everywhere = lambda f: np.concatenate([f(q) for q in np.array_split(at, 12)]).astype(np.float32)
    rough = Box((-40, -24, -68), (37, 24, 65), 1.2)
    dents = relief(*rough.xyz)
    depth += everywhere(lambda q: rough.at(dents, q)) * smooth(-abs(depth), -6, -3)
    pyr = {k: [np.broadcast_to(q, box.shape).astype(np.float32) for q in t] for k, t in plan.pyramids(x, y, z, depth).items()}
    any_pyr = np.min([t[0] for t in pyr.values()], 0)
    cups = [np.broadcast_to(d, box.shape) for d in plan.drains(x, y, z, pyr)]
    around = np.minimum(np.minimum(cups[0], cups[1]), cups[2]) - cups[3]    # the outer side of cups and funnel
    hollow = plan.recess(x, z, plan.hollow(x, y, z), cups)
    say('cm3: whole', volume(depth < 0), 'pyramids', volume(any_pyr < 0), 'hollow', volume((depth < 0) & (hollow < 0) & (any_pyr > 0)), {k: volume(t[0] < 0) for k, t in pyr.items()})

    # ---- cortex and columns: what is left between the capsule, the hollow and the pyramids
    whole = most(depth, -hollow, 5)
    whole = most(whole, 5 * (.36 - filled(whole < 0, 5)) - 4 * smooth(x, -16, -10), 1)  # no thin edges on the lips of the hilum
    flesh = most(whole, -any_pyr, 1.2)
    level = depth + 9.6 + .8 * noise(x, y, z, 9, 8)
    body, CURL = box.surface(flesh), 3.2                                     # so far (mm) the outer skin and the capsule curl in over the lips
    both = []
    for own, face in halves(body, lambda p: box.at(flesh, p), knife, 2.2):
        outside, rest = split(own, box.at(depth, own[0]) + CURL)
        both.append((outside, *split(rest, box.at(level, rest[0])), face))
    for key, name, s in (('cortex', 'Cortex', 1), ('columns', 'Renal columns', -1)):        # one body, parted by a wall inside it, so that no seam shows
        wall = box.surface(-s * level)
        wall = trim(*wall, -box.at(flesh, wall[0]) - .25)[:3]                # it ends a little below the surface, or its edge would show there as a line
        mine, lap = lambda p: s * box.at(level, p), .4 if s < 0 else 0
        for (outside, outer, inner, face), tail, group, side in zip(both, ('', '-front'), (STAY, FRONT), (1, -1)):
            if s > 0:                                                        # both skins end on the cut: where one lapped over the other, it would lie in its shade
                put(key + tail, name, group, 'outside', *outside, uv=outer_uv(outside[0], side))
            put(key + tail, name, group, 'cortex', *(outer if s > 0 else inner))
            put(key + tail, name, group, 'cortex', *trim(*wall, side * (wall[0][:, 1] - knife(wall[0][:, 0], wall[0][:, 2])))[:3])
            picture(key + tail, name, group, 'cut', share(face, mine, lap, 0))
    say('cortex and columns')

    # ---- pyramids, and the papilla at the tip of each
    for name, (field, _, _) in pyr.items():
        tip, way = plan.middle(name)
        t = lambda p: (p - tip) @ way
        foot = lambda p: plan.FOOT - .6 + .5 * noise(p[:, 0], p[:, 1], p[:, 2], 3, 9) - t(p)
        focus = tip - way * 7
        run = lambda p: (focus - p) / np.linalg.norm(focus - p, axis=1, keepdims=True)
        body, GROW = box.surface(field, .2), .2                              # it reaches a little into the cortex, and its cut face lies a little lower than that of the cortex: no slit shows
        if name in plan.FLAT:                                                # the edge of a cut papilla is a little rounded
            def soft(x, z, side):
                p = np.stack([x, 0 * x, z], -1)
                return knife(x, z) + side * (.05 + .8 * smooth(box.at(field, p), -1.3, 0) ** 1.5 * smooth(foot(p), -3, 0))
            both = halves(body, lambda p: box.at(field, p) - GROW, lambda x, z: soft(x, z, 1), .9, lambda x, z: soft(x, z, -1))
        else:
            both = [(body, None), None] if name == 'back' else [None, (body, None)]
        across = unit(np.cross([0, 1, 0], way))
        turn, wide = np.arange(40) * 2.4, 2.3 * np.sqrt((np.arange(40) + .6) / 18)
        spots = tip + (wide * np.cos(turn))[:, None] * across + (wide * np.sin(turn))[:, None] * np.cross(way, across)
        line = np.arange(-1.5, 5, .03)
        line = spots[:, None] + line[None, :, None] * way
        spots = line[np.arange(40), np.argmax(box.at(field, line) < -.1 + GROW, 1)]
        for got, tail, group, side in zip(both, ('', '-front'), (PYR, FRONT), (1, -1)):
            if not got:
                continue
            mine = spots[side * (spots[:, 1] - knife(spots[:, 0], spots[:, 2])) > 1.0][:9] if name in plan.FLAT else spots[:18]        # half a tip shows half of them
            put('papilla' + tail, 'Renal papillae', group, 'pore', *join(*[(DOT[0] * rng.uniform(.15, .21) + q, DOT[1]) for q in mine]))
            for key, title, side in (('papilla', 'Renal papillae', 1), ('pyramid', 'Renal pyramids', -1)):
                end, lap = lambda p: side * foot(p), .8 if side > 0 else 0
                v, f, n = share(got[0], end, lap)
                if key == 'papilla':
                    put(key + tail, title, group, 'papilla', v, f, n, fibre=run(v), second=np.zeros(len(v)))
                else:
                    put(key + tail, title, group, 'pyramid', v, f, n, fibre=run(v), second=1 - smooth(t(v), plan.FOOT - 2, plan.FOOT + 6))
                if got[1]:
                    picture(key + tail, title, group, 'cut pyramid', share(got[1], end, lap / 2, 0), fibre=run, second=lambda v: np.zeros(len(v)))
    say('pyramids and papillae')

    # ---- cups, funnel and ureter: a thin wall round the space the urine runs through, cut open where the knife goes
    line = [(-31.6, -1.4, -23, 2.5), (-34.2, -2.3, -29, 2.3), (-36, -3.5, -36, 2.4), (-37.4, -5.2, -46, 2.3), (-38.4, -6.8, -55, 2.0), (-39.8, -8.2, -64, 1.55), (-41, -9.5, -72, 1.9), (-41.8, -10.2, -80, 2.05)]
    p, r, d = samples(np.array(line), 1.5)
    end = p[-4]
    chains = plan.drain_paths()
    spots = np.concatenate([np.linspace(a[:3], b[:3], 12) for path in chains for a, b in zip(path, path[1:])] + [p])
    runs = np.concatenate([np.repeat([unit(np.subtract(b[:3], a[:3]))], 12, 0) for path in chains for a, b in zip(path, path[1:])] + [d])

    def tubes(grid, with_cups):
        """The space inside, the outer side of the wall, and which of the three kinds of cavity is nearest."""
        gx, gy, gz = grid.xyz
        if with_cups:
            at = np.stack(np.broadcast_arrays(gx, gy, gz), -1)
            own = plan.pyramids(gx, gy, gz, np.concatenate([box.at(depth, q) for q in np.array_split(at, 12)]).astype(np.float32))
            *kinds, wall = plan.drains(gx, gy, gz, own)
            solid_pyr = np.min([t[0] for t in own.values()], 0)
        else:
            kinds, wall, solid_pyr = [np.float32(50), np.float32(50), plan.chain(gx, gy, gz, plan.FUNNEL, .45, 5)], plan.WALL, np.float32(50)
        space = least(least(kinds[0], kinds[1], 1.0), kinds[2], 2.5)
        beyond = (gx - end[0]) * d[-1][0] + (gy - end[1]) * d[-1][1] + (gz - end[2]) * d[-1][2]
        turn = np.arctan2(gy - end[1] - d[-1][1] * beyond, gx - end[0] - d[-1][0] * beyond)
        tube = plan.chain(gx, gy, gz, [(*q, s) for q, s in zip(p, r)], .8, .2)
        bore = plan.chain(gx, gy, gz, [(*q, max(.6, s - 1.25)) for q, s in zip(p, r)], .8, .2) - .22 * np.cos(5 * turn)
        outer = most(least(space - wall, tube, 3), beyond, .5)
        return most(most(outer, -least(space, bore, 1.0), .4), .05 - solid_pyr, .4), least(space, bore, 1.0), kinds        # the rims a little rounded

    FROM = -29.0                                                             # below this the funnel is called ureter
    fine, low = Box((-38, -17, -45), (17, 17, 43), .25), Box((-48, -18, -84), (-24, 6, -24), .25)
    wall, inside, kinds = tubes(fine, True)
    for (own, face), tail, group in zip(halves(fine.surface(wall), lambda p: fine.at(wall, p), opening, .9), ('', '-front'), (CUPS, FRONT)):
        own, face = (trim(*sheet, np.where((sheet[0][:, 0] < -26), sheet[0][:, 2] - FROM, 1.0))[:3] for sheet in (own, face))
        for tissue, sheet in zip(('lining', 'funnel', 'lining'), (*split(own, .25 - fine.at(inside, own[0])), face)):
            of = lambda k, v: fine.at(np.broadcast_to(kinds[k], fine.shape), v)
            small, rest = split(sheet, np.minimum(of(1, sheet[0]), of(2, sheet[0])) - of(0, sheet[0]))
            for key, title, piece in zip(('minor-calyx', 'major-calyx', 'renal-pelvis'), ('Minor calyces', 'Major calyces', 'Renal pelvis'), (small, *split(rest, of(2, rest[0]) - of(1, rest[0])))):
                if len(piece[1]):
                    put(key + tail, title, group, tissue, *piece, **({} if tissue == 'lining' else dict(fibre=follow(piece[0], spots, runs), second=np.zeros(len(piece[0])))))
    wall, inside, _ = tubes(low, False)
    v, f, n, _ = trim(*low.surface(wall), FROM - low.surface(wall)[0][:, 2])
    put('ureter', 'Ureter', CUPS, 'funnel', v, f, n, fibre=follow(v, spots, runs), second=np.zeros(len(v)))
    say('cups, funnel and ureter')

    # ---- arteries and veins: first their middle lines, moved until none runs through another, a cup or a pyramid
    paths, threads = plan.tree(lambda p: box.at(depth, p))
    space = lambda field, more: lambda p: (box.at(field, p) - more, box.slope(field, p))
    lips = lambda p: (np.where((p[:, 0] < -16) & (abs(p[:, 2] + 9) < 16), box.at(whole, p) - .3, 99), box.slope(whole, p))        # where they pass the opening
    ways = plan.settle({k: [(*samples(q, .8, .5 if i else 0)[:2], squash) for i, (q, squash) in enumerate(paths[k])] for k in paths}, [space(around, .7), space(any_pyr, .3), lips])
    net = Box((-52, -16, -58), (30, 16, 58), .3)
    trees, twigs, arches = {}, {}, []
    for kind, skin_mm, blend in (('artery', 1.0, 1.4), ('vein', .8, 2.4)):
        way = [(p, r, along(p), squash) for p, r, squash in ways[kind]]
        a = branches(way, net, blend)
        start, d = way[0][0][0], way[0][2][0]
        far = sum((g - s) * k for g, s, k in zip(net.xyz, start + d * 6.5, d))
        a = most(most(a, -far, .5), -most(a + skin_mm, far - 11, 5), .3)       # cut off square, and open at the end
        trees[kind] = most(a, .25 - trees['artery'], .3) if trees else a        # where the two still touch, the vein gives way
    lines = {k: [np.concatenate(c) for c in zip(*(w[:2] for w in ways[k]))] for k in ways}
    for kind, other, twig in (('artery', 'vein', .13), ('vein', 'artery', .17)):        # threads leave the arches and run outward; those of the arteries pass beside the arches of the veins
        twigs[kind] = []
        beyond = np.concatenate(twigs[other]) if twigs.get(other) else np.zeros((0, 3))
        for i, first in threads[kind]:
            line = ways[kind][i][0]
            step = np.linalg.norm(np.diff(paths[kind][i][0][:, :3], axis=0), axis=1)
            line = line[int(len(line) * step[:first].sum() / step.sum()):]
            arches.append(line)
            long, at_mm = np.append(0, np.linalg.norm(np.diff(line, axis=0), axis=1).cumsum()), rng.uniform(.3, 1)
            while at_mm < long[-1] - .3:
                q = np.array([np.interp(at_mm, long, line[:, k]) for k in range(3)])
                at_mm += rng.uniform(1.05, 2.5)
                g = unit(box.slope(depth, q[None])[0] * [1, .35, 1] + [0, .16, 0])
                far = (-box.at(depth, q) - rng.uniform(.8, 3.2)) * rng.uniform(.6, 1)
                if far < 1.6:
                    continue
                m = np.append([0, .4, .8], np.linspace(1.3, far, 4))
                bend = np.outer(rng.uniform(-.7, .7) * (m / far) ** 2 + .15 * np.sin(m / far * rng.uniform(4, 8)), np.cross(g, [0, 1, 0]))
                for lift in rng.permutation([-1, 1]) if kind == 'artery' else (0,):
                    p = q + np.outer(m, g) + bend + np.outer(.95 * lift * smooth(m, 0, .8), [0, 1, 0])
                    clear = lambda dots, r: not len(dots) or (np.linalg.norm(p[1:, None] - dots[None], axis=2) - r).min() > twig + .1
                    if clear(*lines[other]) and clear(beyond, .17):
                        twigs[kind].append(p)
                        break
    for kind, title, twig in (('artery', 'Renal artery', .13), ('vein', 'Renal vein', .17)):
        v, f, n = net.surface(trees[kind])
        strands = lambda run, n: dict(fibre=run, second=np.zeros(n)) if kind == 'artery' else {}
        put('renal-' + kind, title, VES, 'renal ' + kind, v, f, n, **strands(follow(v, lines[kind][0], np.concatenate([along(w[0]) for w in ways[kind]])), len(v)))
        v, f = join(*[tube(p, twig * np.array([1.2, 1.1, 1, .9, .75, .55, .3]), sides=4) for p in twigs[kind]])
        put('renal-' + kind, title, VES, 'renal ' + kind, v, f, **strands(np.tile([0., 0, 1], (len(v), 1)), len(v)))
    say('vessels', {k: len(t) for k, t in twigs.items()}, 'threads')

    # ---- fat: everything in the hollow that is not cup, funnel or vessel
    bumps = lobules(x, y, z)
    room = most(hollow - .1 + smooth(-x, 10, 18) * (bumps - 1.0), depth + bumps - 2.4, 2)        # it swells out a little between the lips
    room = most(np.maximum(room, .1 - any_pyr), .12 - around, .4)
    artery, vein = (everywhere(lambda q: net.at(trees[k], q)) for k in trees)
    vessel = np.minimum(artery, vein)
    through = {'artery and vein': np.maximum(artery, vein), **{f'vessels and {k}': np.maximum(vessel, f) for k, f in (('cups', around), ('pyramids', any_pyr))}}
    through = {k: round(float((f < -.15).sum()) * box.step ** 3, 1) for k, f in through.items()}
    say('mm3 that lie inside one another', through)
    assert max(through.values()) < 3, 'vessels run through something'
    fat = most(room, .12 - vessel, .5)
    taken = lambda field: (.5 - field / box.step).clip(0, 1)                  # how much of each cell of the grid lies inside
    fat = most(fat, 5 * (.37 - filled(taken(fat), 7)) - 4 * smooth(x, -18, -12), .5)       # where the vessels enter, fat thinner than about 2 mm is left out
    for side, tail, group in ((1, '', FAT), (-1, '-front', FRONT)):
        own = most(fat, bulge(x, z) - y if side > 0 else y + bulge(x, z), .5)
        own = most(own, 5 * (.3 - filled(taken(own), 3)), .5)                 # no feather edges
        put('sinus-fat' + tail, 'Renal sinus fat', group, 'fat', *lumps_only(*box.surface(own)))
    say('fat', volume(fat < 0), 'cm3')

    # ---- the capsule: a clear skin over it all, curling in over the lips of the hilum
    v, f, n = box.surface(whole, .22)
    v, f, n, _ = trim(v, f, n, box.at(depth, v) + CURL)
    run = np.cross(n, np.array([.35, 0, 1]) + .5 * np.stack([noise(*v.T, 16, k) for k in (41, 42, 43)], 1))
    for face, out in ((f[:, ::-1], -n), (f, n)):        # its inner side too, so that the back wall shows through the front once it is off
        put('capsule', 'Capsule', OUT, 'capsule', v, face, out, fibre=run / np.linalg.norm(run, axis=1, keepdims=True).clip(1e-9), second=np.zeros(len(v)))

    gland(put, box, depth)
    say('all shapes')

    # ---- what the painter needs to know: the cut face at the same places
    flat = np.stack(np.broadcast_arrays(box.x[:, None], knife(box.x[:, None], box.z[None]), box.z[None]), -1)
    facts = {'depth': box.at(depth, flat), 'whole': box.at(whole, flat), 'low': box.low[[0, 2]], 'step': np.array(box.step), 'rings': rings}
    for k in ways:
        for i, (q, r, _) in enumerate(ways[k]):
            facts[f'{k}{i}'] = np.concatenate([q, r[:, None]], 1)
    for i, q in enumerate(arches):
        facts[f'arch-{i}'] = q
    book, painter = f'{HERE}/tmp/plan.npz', [f'{HERE}/{k}' for k in ('paint.py', 'plan.py')]
    was = dict(np.load(book)) if os.path.exists(book) else {}
    same = was.keys() == facts.keys() and all(np.array_equal(was[k], facts[k]) for k in facts)
    pictures = [f'{HERE}/tmp/{k}.png' for k in ('face-top', 'face-bottom', 'outside', 'adrenal')]
    if not same:
        np.savez(book, **facts)
    if not same or not all(os.path.exists(k) and os.path.getmtime(k) > max(map(os.path.getmtime, painter)) for k in pictures):
        subprocess.run(['python3', painter[0]], check=True, env={k: v for k, v in os.environ.items() if not k.startswith('PYTHON')})
        say('painted')


GLAND = np.array([2.3, 29.])                                                 # what its picture covers: from end to end, and from the edge in front over the crest to the one behind, in mm


def gland(put, box, depth):
    """The adrenal gland: a crescent astride the kidney's upper inner border, a limb in front, one behind and a crest between.
    Built from its measured size on our kidney's own surface; the way it lies follows BodyParts3D and Gray."""
    big = Box((-56, -20, 4), (10, 20, 80), .33)

    def apart(q):
        """How far from the kidney, also beyond the grid on which that is known."""
        edge = box.low + (box.shape - 1) * box.step
        beyond = np.maximum(q - edge, 0) + np.maximum(box.low - q, 0)
        d = box.at(depth, q)
        return np.where((beyond > 0).any(-1), np.sqrt(d.clip(0) ** 2 + (beyond ** 2).sum(-1)), d)

    x, y, z = big.xyz
    p = np.stack(np.broadcast_arrays(x, y, z), -1)
    d = np.concatenate([apart(q) for q in np.array_split(p, 12)])
    rim = apart(np.stack(np.broadcast_arrays(x[:, 0], 0, z[0]), -1))[:, None, :]            # the same in the middle plane: how far in from the kidney's edge
    s = (np.degrees(np.arctan2(z - 12, -(x + 2))) - 60) / 39                 # -1 at its lower end, 1 at the upper one
    y = y + 1.5
    c = np.sqrt((-rim).clip(0) ** 2 + y ** 2)                                # mm from the crest, round either side
    wide = np.where(y < 0, 11.5, 10.0) * (1 - .28 * s)
    r = ((c / wide) ** 2.4 + abs(s) ** 2.6 + 1e-9) ** (1 / 2.5)
    e = (1 - r) * wide * .9                                                  # mm in from the rim
    q = (e / 2.6).clip(0, 1)
    full = np.where(e > 0, 1 - (1 - q) ** 2, 2 * e / 2.6)
    crest = np.exp(-(c / 3.2) ** 2) * smooth(-abs(s), -1.02, -.4)
    furrow = np.exp(-((c - 5.6 - np.sin(4 * s)) / 1.1) ** 2) * (y < 0) * smooth(-s, -.35, .1) * smooth(-abs(s), -.95, -.7)
    thick = full * (1.9 + 5.4 * crest - 1.2 * furrow + (.7 * noise(x, y, z, 8, 81) + .35 * noise(x, y, z, 3.6, 82)) * smooth(-abs(s), -1, -.6))
    field = most((d - .5 - thick) / np.sqrt(1 + (2 * 3.2 / 2.6 * (1 - q)) ** 2), .45 - d, 1.0)
    v, f, n = big.surface(field)
    print('KIDNEY gland', round(float((field < 0).sum()) * big.step ** 3 / 1000, 2), 'cm3', np.ptp(v, axis=0).round(1))
    s, y = (np.degrees(np.arctan2(v[:, 2] - 12, -(v[:, 0] + 2))) - 60) / 39, v[:, 1] + 1.5
    c = np.sqrt((-apart(v * [1, 0, 1])).clip(0) ** 2 + y ** 2) * np.sign(y)
    put('adrenal-gland', 'Adrenal gland', OUT, 'adrenal gland', v, f, n, uv=.5 + np.stack([s, c], 1) / GLAND)
