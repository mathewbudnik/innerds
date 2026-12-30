"""The new ligaments (models/body/joints-upper/tmp/pieces) thinned as simplify.mjs does and drawn among their neighbours:  look(names, jobs, finer)"""
import os, sys; ROOT = os.path.abspath(f'{os.path.dirname(os.path.abspath(__file__))}/../../../..'); os.environ.setdefault('BODY', f'{ROOT}/models/body/tmp'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, numpy as np, kit as K
PIECES = f'{ROOT}/models/body/joints-upper/tmp/pieces'; MIDDLE = np.array([(878, -18), (890, -26), (905, -34), (925, -50), (960, -62), (1008, -72), (1064, -61), (1104, -49), (1160, -36), (1228, -26), (1250, -30), (1280, -34), (1300, -38), (1320, -45), (1332, -49), (1380, -66), (1408, -70), (1448, -61), (1470, -60)], float)


def new(*names, finer=None):
    s = {}
    for n in names: d = np.load(f'{PIECES}/{n}.npz'); s[f'joints-upper:{n}:0'] = (n, 'cartilage' if 'labrum' in n or 'bursa' in n else 'tendon', d['v'], d['f'].astype(np.int64))
    t = K.thinned(s, 'bands', finer); print({k.split(':')[1]: (len(s[k][3]), len(t[k][1])) for k in t}); return {k: (s[k][1], t[k], s[k][2:]) for k in t}


def half(ids, side):
    """shapes of the spine cut open along the middle of the canal, for looking only; side: 'front' or 'back' part that stays"""
    out = []
    for m, v, f, n in K.scene(ids):
        c = v[f].mean(1); y = np.interp(c[:, 2], *MIDDLE.T); k = (c[:, 1] < y) if side == 'front' else (c[:, 1] > y); out.append((m, v, f[k], n.reshape(-1, 3, 3)[k]))
    return out


def around(n, near=1.2, skip=()):
    """how deep each new shape lies in its neighbours in the built body (mm; below 0: how far apart)"""
    for a, x in n.items():
        v = x[2][0]; print(a.split(':')[1], 'size', np.round(np.ptp(v, axis=0), 1)); rows = []
        for q, s in K.WELDED.items():
            if s['part'] == 'skin' or s['part'] in skip: continue
            i, c = s['v']; w = np.asarray(K._V[i:i + c]) * 1000
            if (w.min(0) > v.max(0) + near).any() or (w.max(0) < v.min(0) - near).any(): continue
            d = K.depth(x[2], K.full(q))
            if d[0] > -near: rows.append((d[0], s['part'], q, d[1]))
        for d, p, q, at in sorted(rows, key=lambda r: -r[0]): print('   %6.2f  %-32s %-46s %s' % (d, p, q, np.round(at, 1)))


def sheet(out, jobs, size=600, across=2):
    """draws the jobs and puts them on one page"""
    from PIL import Image
    T = f'{K.TMP}/_'; K.render([(f'{T}{i}.png', *j) for i, j in enumerate(jobs)], size); o = Image.new('RGB', (size * across, size * -(-len(jobs) // across)))
    for i in range(len(jobs)): o.paste(Image.open(f'{T}{i}.png').convert('RGB'), (size * (i % across), size * (i // across))); os.remove(f'{T}{i}.png')
    o.save(out)


NEWC = (.75, .3, .08)     # a colour that stands out, for looking only
def drawn(n, colour=None): return [K.scene([], {k: (colour or x[0], x[1])})[0] for k, x in n.items()]
