"""The head and neck of this body as the map shows it (second snapshot), as exact distances in millimetres, and a springy line that settles among its shapes.

    S = Scene(); S.shape['mandible'] ...       every solid with a point above z 1300 mm, by its shape id; S.sd(points, 'bone') distance to the nearest solid of a kind
    section('z', 1490, (0, 45, -120, -40), 'out.png', lines=[...])     a labelled cross-section
"""
import os, re, sys
os.environ['BODY_NOW'] = 'now-2'; sys.dont_write_bytecode = True
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from geom import *
from geom import scatter
import body_now as now
HERE = os.path.dirname(os.path.abspath(__file__))
assert 'venous-sinuses' in now.PARTS
OTHERS = ('joints-upper', 'muscle-mends', 'vessel-mends')                                                             # pieces that move muscles, bones or nerves next to this one and are newer than the snapshot
LOW = 1300.
OUT = re.compile(r'hair|^skin$|left-eye$|right-eye$|lung|lobe$|teeth-inside')                          # not solids that a nerve must avoid here
#        kind, part or shape id, room to keep (mm), hardness
KINDS = [('vessel', r'arter|vein|sinus|aorta|vena|carotid', .2, 9.), ('nerve', r'nerve|plexus|sympathetic|spinal-cord', .15, 6.), ('node', r'lymph|duct', .1, 1.), ('bone', r'bone|vertebra|atlas|axis|mandible|maxilla|rib-|clavicle|vomer|ethmoid|concha|sternum|manubrium', .3, 18.),
         ('tooth', r'teeth|gums', .2, 10.), ('cartilage', r'larynx$|trachea|cartilage', .2, 8.), ('brain', r'cerebrum|cerebell|brain-stem|pituitary|hypothal|callosum|pineal', .05, 2.), ('gland', r'gland|tonsil', .1, 1.), ('soft', r'', 0., .8)]


class Solid:
    def __init__(s, sid, part, v, f): s.id, s.part, s.v, s.f, s._F = sid, part, v, f, None; s.box = np.array([v.min(0), v.max(0)]); s.kind, _, s.room, s.hard = next(k for k in KINDS if re.search(k[1], part))
    @property
    def F(s):
        if s._F is None:
            v, f = s.v, s.f; f = f[:, ::-1] if volume(v, f) < 0 else f; ar = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1) / 2; f, ar = f[ar > 1e-7], ar[ar > 1e-7]; p, i = scatter(v, f, ar, 1.)
            s._F = Field.__new__(Field); s._F.names = [s.part]; s._F.load((p, i, v[f], pseudo_normals(v, f), np.zeros(len(f), np.int32)))
        return s._F
    def __call__(s, q, reach=15.):
        """signed distance (outside positive) and the direction away; where the nearest face says 'inside', rays decide"""
        q = np.atleast_2d(np.asarray(q, float)); d, g = s.F(q, reach); w = np.nonzero(d < -.25)[0]
        if len(w): w = w[~inside(s.v, s.f, q[w])]; d[w], g[w] = -d[w], -g[w]
        return d, g


class Scene:
    def __init__(s, low=LOW, without=()):
        s.all = {}; moved = {}
        for piece in OTHERS:
            z = np.load(f'{ROOT}/models/body/{piece}/reshaped.npz'); moved.update({k[:-2]: (z[k].astype(float), z[k[:-1] + 'f'].astype(np.int64)) for k in z.files if k.endswith('|v')})
        for k, e in now.SHAPES.items():
            if OUT.search(e['part']) or e['part'] in without: continue
            a, n = e['v']; z = np.asarray(now._V[a:a + n, 2])
            if z.max() * 1000 < low: continue
            v, f = moved.get(k if k.startswith('FJ') else k.rsplit(':', 1)[0]) or now.shape(k); v, f = weld(v * 1000, f); s.all[k] = Solid(k, e['part'], v, f)
        s.lines = {}                                                                                      # what is laid by this piece: name -> (line, half-widths)
    def of(s, pattern): return [k for k in s.all.values() if re.search(pattern, k.part) or re.search(pattern, k.id)]
    def sd(s, p, pattern, reach=15.):
        p = np.atleast_2d(np.asarray(p, float)); on = [k for k in s.of(pattern) if (k.box[0] < p.max(0) + reach).all() and (k.box[1] > p.min(0) - reach).all()]; d = np.full(len(p), float(reach)); g = np.zeros((len(p), 3)); who = [None] * len(p)
        for k in on:
            x, h = k(p, reach); m = x < d; d[m], g[m] = x[m], h[m]
            for i in np.nonzero(m)[0]: who[i] = k.part + ('' if k.part == k.id.split(':')[-1] else ' ' + k.id)
        return d, g, who

    def touch(s, P, r, skip={}, kinds=None):
        """what a line presses into. skip: {pattern: None or (room, hardness)}; a hardness may also be ('by place', function of the points)"""
        P = np.atleast_2d(P); r = np.broadcast_to(r, (len(P),)); lo, hi = (P - r[:, None] - 1).min(0), (P + r[:, None] + 1).max(0); out = []
        for k in s.all.values():
            if (k.box[1] < lo).any() or (k.box[0] > hi).any(): continue
            room, hard = (k.room, k.hard) if kinds is None else (0, 1)
            for pat, val in skip.items():
                if pat == k.kind or re.search(pat, k.part) or re.search(pat, k.id): room, hard = (0, 0) if val is None else val
            if np.isscalar(hard) and hard <= 0: continue
            i = np.nonzero(((P > k.box[0] - r[:, None] - 1) & (P < k.box[1] + r[:, None] + 1)).all(1))[0]
            if not len(i): continue
            d, g = k(P[i]); x = r[i] + room - d; m = x > 0
            if m.any(): out.append((i[m], x[m], g[m], np.full(m.sum(), hard) if np.isscalar(hard) else hard[1](P[i[m]]), k.part + '|' + k.id))
        return out

    def course(s, name, pts, r, stiff=5., hold=(), skip={}, touches=(), free=None, step=.8, turns=16, clear=4.):
        """lays a line through landmarks and lets it settle. hold: landmarks that do not give way. touches: earlier lines it may touch within `clear` mm of its two ends. free: function of the points that says where nothing pushes"""
        pts = np.asarray(pts, float); T = spline(pts, step); n = len(T); u = arc(T) / arc(T)[-1]; R = np.interp(u, *zip(*r)) if isinstance(r, (list, tuple)) else np.full(n, float(r)); H = [nearest(T, pts[h])[0] for h in hold]
        def near(P):
            C = [c[:4] for c in s.touch(P, R, skip)]; a = arc(P)
            for k, (q, w) in s.lines.items():
                if (q.min(0) - 6 > P.max(0)).any() or (q.max(0) + 6 < P.min(0)).any(): continue
                i = cKDTree(q).query(P)[1]; d = P - q[i]; L = np.linalg.norm(d, axis=1); x = R + w[i] + .15 - L
                if k in touches: x = np.where((a < clear) | (a[-1] - a < clear), 0, x)
                m = (x > 0) & (L > 1e-6)
                if m.any(): C.append((np.nonzero(m)[0], x[m], d[m] / L[m][:, None], np.full(m.sum(), 9.)))
            if not C: return np.zeros(0, int), np.zeros(0), np.zeros((0, 3)), np.zeros(0)
            i, x, g, k = (np.concatenate([c[j] for c in C]) for j in range(4))
            if free is not None: m = ~free(P[i]); i, x, g, k = i[m], x[m], g[m], k[m]
            return i, x, g, k
        P = settle(T, stiff, near, H, turns); s.lines[name] = (P, R); s.moved = np.linalg.norm(P - T, axis=1); return P, R

    def report(s, name, least=.4):
        P, r = s.lines[name]; a = arc(P); rows = []
        for i, x, g, k, who in s.touch(P, r, kinds='all'):
            if x.max() >= least: j = i[x.argmax()]; rows.append((round(float(x.max()), 1), who, P[j].round(1).tolist(), round(float((x > least).sum() * a[-1] / len(a)), 1)))
        for k, (q, w) in s.lines.items():
            if k == name: continue
            d, i = cKDTree(q).query(P); x = r + w[i] - d
            if x.max() > .3: j = x.argmax(); rows.append((round(float(x.max()), 1), '~' + k, P[j].round(1).tolist(), round(float((x > .3).sum() * a[-1] / len(a)), 1)))
        t = tangent(P); kap = np.linalg.norm(np.gradient(t, a, axis=0), axis=1)[3:-3]
        print(f'{name}: {a[-1]:.0f} mm, tightest radius {1 / max(kap.max(), 1e-3):.1f} mm at {P[3:-3][kap.argmax()].round(0).tolist()}, moved {s.moved.max():.1f}', flush=True)
        for w in sorted(rows, reverse=True)[:14]: print('    ', *w)


COLOUR = dict(vessel=(200, 60, 50), nerve=(235, 200, 40), node=(110, 190, 90), bone=(222, 212, 185), tooth=(250, 250, 250), cartilage=(140, 190, 215), brain=(205, 150, 160), gland=(235, 150, 90), soft=(150, 80, 75))
FONT = ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc', 13)


def section(S, axis, at_, box, out, lines=(), size=1000, names=True, only=None):
    """box: a0, a1, b0, b1 in mm on the other two axes. z: x to the right, y up (the front is below); x: y to the right, z up; y: x to the right, z up"""
    k = 'xyz'.index(axis); a, b = [j for j in range(3) if j != k]; sc = size / (box[1] - box[0]); h = int((box[3] - box[2]) * sc); im = Image.new('RGB', (size, h), (25, 25, 30)); D = ImageDraw.Draw(im); lab = []
    px = lambda p: [((q[0] - box[0]) * sc, h - (q[1] - box[2]) * sc) for q in p]
    order = {'soft': 0, 'brain': 1, 'gland': 2, 'bone': 3, 'cartilage': 3, 'tooth': 4, 'node': 5, 'vessel': 6, 'nerve': 7}
    for e in sorted(S.all.values(), key=lambda e: order[e.kind]):
        if only and not re.search(only, e.part): continue
        if e.box[0][k] > at_ or e.box[1][k] < at_ or e.box[1][a] < box[0] or e.box[0][a] > box[1] or e.box[1][b] < box[2] or e.box[0][b] > box[3]: continue
        s_ = e.v[:, k] - at_ + 1e-7; t = s_[e.f]; hit = (t.min(1) < 0) & (t.max(1) >= 0); T, t = e.v[e.f[hit]], t[hit]; seg = []
        for tri, w in zip(T, t):
            q = [(tri[i] + (tri[j] - tri[i]) * w[i] / (w[i] - w[j]))[[a, b]] for i, j in ((0, 1), (1, 2), (2, 0)) if (w[i] < 0) != (w[j] < 0)]
            if len(q) == 2: seg.append(q)
        if not seg: continue
        # fill: even-odd over the segments, by scan lines
        G = np.array(seg); col = COLOUR[e.kind]; ys = np.arange(max(0, int(h - (G[..., 1].max() - box[2]) * sc)), min(h, int(h - (G[..., 1].min() - box[2]) * sc) + 1))
        for y in ys:
            v = box[2] + (h - y - .5) / sc; m = (G[:, 0, 1] < v) != (G[:, 1, 1] < v)
            if m.any():
                g = G[m]; x = np.sort(g[:, 0, 0] + (g[:, 1, 0] - g[:, 0, 0]) * (v - g[:, 0, 1]) / (g[:, 1, 1] - g[:, 0, 1])); x = (x - box[0]) * sc
                for i in range(0, len(x) - 1, 2): D.line([(x[i], y), (x[i + 1], y)], fill=tuple(int(c * .55) for c in col))
        for q in G: D.line(px(q), fill=col, width=2)
        inb = G.mean(1); inb = inb[(inb[:, 0] > box[0]) & (inb[:, 0] < box[1]) & (inb[:, 1] > box[2]) & (inb[:, 1] < box[3])]
        if len(inb): lab.append((px([inb.mean(0)])[0], (e.part.replace('left-', '').replace('-nerve', ' n.')[:22] + ('' if not e.id.startswith('FJ') else ' ' + e.id[2:])), col))
    for name, (P, r) in dict(lines).items():
        z = P[:, k] - at_
        for i in np.nonzero((z[:-1] < 0) != (z[1:] < 0))[0]: q = P[i] + (P[i + 1] - P[i]) * z[i] / (z[i] - z[i + 1]); c = px([q[[a, b]]])[0]; w = r[i] * sc; D.ellipse([c[0] - w, c[1] - w, c[0] + w, c[1] + w], outline=(90, 255, 90), width=2); D.text((c[0] + w, c[1]), name, font=FONT, fill=(90, 255, 90))
    if names:
        for c, n, col in lab: D.text(c, n, font=FONT, fill=tuple(min(255, int(x * .5 + 128)) for x in col))
    stepmm = 5 if box[1] - box[0] < 70 else 10
    for x in np.arange(np.ceil(box[0] / stepmm) * stepmm, box[1], stepmm): D.line([((x - box[0]) * sc, h), ((x - box[0]) * sc, h - 8)], fill=(255, 255, 255)); D.text(((x - box[0]) * sc + 2, h - 20), f'{x:.0f}', font=FONT, fill=(255, 255, 255))
    for y in np.arange(np.ceil(box[2] / stepmm) * stepmm, box[3], stepmm): D.line([(0, h - (y - box[2]) * sc), (8, h - (y - box[2]) * sc)], fill=(255, 255, 255)); D.text((10, h - (y - box[2]) * sc - 7), f'{y:.0f}', font=FONT, fill=(255, 255, 255))
    D.text((size - 90, 4), f'{axis} {at_:.1f}', font=FONT, fill=(255, 255, 255)); im.save(out)
