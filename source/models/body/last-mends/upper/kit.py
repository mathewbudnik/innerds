"""Test bench for repairs of the upper body: shapes of the built body, thinned exactly as simplify.mjs does, and quick renders of them among their neighbours.
Millimetres here; the files are in metres. Reads tmp/audit (a copy of models/body/tmp as the audit saw it)."""
import json, os, subprocess, sys, types
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(f'{HERE}/../../../..'); TMP = f'{HERE}/tmp'
sys.dont_write_bytecode = True
sys.modules.setdefault('bpy', types.ModuleType('bpy'))  # arrays.py asks for it, but not for what is used here
sys.path[:0] = [f'{ROOT}/tools', f'{ROOT}/models/body', f'{ROOT}/models/body/nerves']
import geom as G  # noqa: E402
from arrays import Arrays, weld  # noqa: E402

AUDIT = os.environ.get('BODY') or f'{TMP}/audit'
WELDED, SIMPLE, PARTS = (json.load(open(f'{AUDIT}/{n}.json')) for n in ('welded', 'simple', 'parts'))
_r = lambda n, t='<f4', k=3: np.memmap(f'{AUDIT}/{n}.bin', t, 'r').reshape(-1, k)
_V, _F, _T, _V2, _N2, _F2 = _r('v'), _r('f', '<u4'), _r('t', k=1), _r('v2'), _r('n2'), _r('f2', '<u4')


def full(sid):
    """a shape of the built body at full detail (mm)"""
    s = WELDED[sid]; a, n = s['v']; b, m = s['f']; return np.array(_V[a:a + n], float) * 1000, np.array(_F[b:b + m], np.int64)


def second(sid): a, n = WELDED[sid]['v']; return np.array(_T[a:a + n, 0], float)


def drawn(sid):
    """the same as the page draws it: points, triangles, normals"""
    s = SIMPLE[sid]; a, n = s['v']; b, m = s['f']; return np.array(_V2[a:a + n], float) * 1000, np.array(_F2[b:b + m], np.int64), np.array(_N2[a:a + n], float)


def of(*parts): return [k for k, s in WELDED.items() if s['part'] in parts]


def join(shapes):
    V, F, at = [], [], 0
    for v, f, *_ in shapes: V.append(v); F.append(f + at); at += len(v)
    return np.vstack(V), np.vstack(F)


def field(v, f):
    """signed distance to a closed skin (mm, positive outside) and the way out"""
    a = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1) / 2; f, a = f[a > 1e-7], a[a > 1e-7]
    p, i = G.scatter(v, f, a, 1.); p, i = np.vstack([p, v[f].mean(1)]), np.r_[i, np.arange(len(f))]; F = G.Field.__new__(G.Field); F.names = ['']; F.load((p, i, v[f], G.pseudo_normals(v, f), np.zeros(len(f), int))); return F


def thinned(shapes, name='thin', finer=None):
    """{sid: (part, material, v mm, f[, t])} as simplify.mjs gives them; finer: ceilings of their own, mm, as in FINER"""
    A = Arrays()
    for sid, (part, material, v, f, *t) in shapes.items():
        a = weld(v / 1000, f, *(t or [None])); A.add(sid, part, material, a[0], a[1], a[2])
    d = f'{TMP}/{name}'; A.save(d, {}); script = f'{ROOT}/models/body/simplify.mjs'
    if True:  # its own copy: a small file comes to node in a shared buffer, which the script would read from the wrong place
        text = open(script).read(); text = text.replace("fs.readFileSync(`${dir}/${name}`).buffer.slice(0)", "Uint8Array.from(fs.readFileSync(`${dir}/${name}`)).buffer"); assert 'Uint8Array.from' in text; text = text.replace("const HERE = path.dirname(fileURLToPath(import.meta.url));", f"const HERE = {json.dumps(ROOT + '/models/body')};").replace('const HALF =', f'Object.assign(FINER, {json.dumps(finer or {})});\nconst HALF =')
        script = f'{d}/simplify.mjs'; open(script, 'w').write(text)
    subprocess.run(['node', script, d, '--tint', '0.12'], check=True, stdout=subprocess.DEVNULL)
    s = json.load(open(f'{d}/simple.json')); v, n = (np.fromfile(f'{d}/{x}.bin', '<f4').reshape(-1, 3).astype(float) for x in ('v2', 'n2')); f = np.fromfile(f'{d}/f2.bin', '<u4').reshape(-1, 3).astype(np.int64)
    return {k: (v[x['v'][0]:sum(x['v'])] * 1000, f[x['f'][0]:sum(x['f'])], n[x['v'][0]:sum(x['v'])]) for k, x in s.items()}


def lit(v, f, n, least=.2, even=False):
    """lit() of build.py"""
    way = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); flat = way / np.linalg.norm(way, axis=1, keepdims=True).clip(1e-15); corner = n[f]
    askew = np.argwhere(np.einsum('tcx,tx->tc', corner, flat) < least); order = np.argsort(f.ravel(), kind='stable'); start = np.searchsorted(f.ravel()[order], np.arange(len(v) + 1))
    for t, c in askew:
        slot = order[start[f[t, c]]:start[f[t, c] + 1]]; at = slot // 3; near = flat[at] @ flat[t] > .5; total = way[at[near]].sum(0)
        if (size := np.linalg.norm(total)) > 1e-12:
            if even: corner.reshape(-1, 3)[slot[near]] = total / size
            else: corner[t, c] = total / size
    return corner


COLOUR = {'bone': (.78, .69, .53), 'tendon': (.72, .62, .45), 'muscle': (.42, .06, .04), 'artery': (.55, .03, .02), 'vein': (.045, .13, .38), 'nerve': (.8, .62, .22), 'gland': (.67, .4, .2), 'lymph': (.27, .42, .16), 'duct': (.7, .5, .25), 'cartilage': (.45, .56, .6), 'airway': (.69, .48, .39), 'skin': (.57, .33, .22), 'tooth': (.85, .82, .7)}


def scene(ids=(), changed=None, even=False):
    """objects to draw: shapes of the built body as the page has them, and changed ones ({sid: (material, (v, f, n))})"""
    out = []
    for sid in ids:
        if changed and sid in changed: continue
        out.append((WELDED[sid]['material'], *drawn(sid)))
    out += [(m, *x) for m, x in (changed or {}).values()]
    return [(m, v, f, lit(v, f, n, 0 if m in ('muscle', 'tendon') else .2, even)) for m, v, f, n in out]


def render(jobs, size=700):
    """jobs: [(out.png, objects from scene(), (az, el, distance m, x, y, z m))]"""
    d = {'n': len(jobs), 'size': size, 'root': ROOT}
    for i, (path, obs, cam) in enumerate(jobs):
        d[f'{i}/path'] = path if path.startswith('/') else f'{ROOT}/{path}'; d[f'{i}/cam'] = np.array(cam, float); d[f'{i}/k'] = len(obs)
        for j, (m, v, f, n) in enumerate(obs): d[f'{i}/{j}/v'], d[f'{i}/{j}/f'], d[f'{i}/{j}/n'], d[f'{i}/{j}/c'] = v / 1000, f, n.reshape(-1, 3), np.array(m if isinstance(m, tuple) else COLOUR.get(m, (.6, .4, .3)))
    np.savez(f'{TMP}/render.npz', **d); r = subprocess.run([f'{ROOT}/tools/blender-run.sh', '-P', f'{HERE}/draw.py', '--', f'{TMP}/render.npz'], capture_output=True, text=True)
    if r.returncode: print(r.stdout[-3000:], r.stderr[-3000:]); raise SystemExit(1)


_fields = {}


def solids(sid, over={}):
    if sid in over: return over[sid]
    if sid not in _fields: _fields[sid] = full(sid)
    return _fields[sid]


def depth(a, b, reach=9.):
    """how deep two closed skins stand in each other (mm) and where; below 0: how far apart"""
    best = (-reach, None)
    for p, q in ((a, b), (b, a)):
        lo, hi = q[0].min(0) - 1, q[0].max(0) + 1; v, f = p; c = v[f]; g = f[((c.max(1) > lo) & (c.min(1) < hi)).all(1)]
        if not len(g): continue
        ar = np.linalg.norm(np.cross(v[g[:, 1]] - v[g[:, 0]], v[g[:, 2]] - v[g[:, 0]]), axis=1) / 2; g, ar = g[ar > 1e-7], ar[ar > 1e-7]
        if not len(g): continue
        s = np.vstack([v[np.unique(g)], G.scatter(v, g, ar, .8)[0]]); s = s[((s > lo) & (s < hi)).all(1)]
        if not len(s): continue
        w, h = q; lo2, hi2 = s.min(0) - 12, s.max(0) + 12; e = w[h]; h = h[((e.max(1) > lo2) & (e.min(1) < hi2)).all(1)]
        if not len(h): continue
        d = field(w, h)(s, reach=reach)[0]; i = d.argmin()
        if -d[i] > best[0]: best = -d[i], s[i]
    return best


def compare(old, new, skip=(), over_old={}, over_new={}, more=.1, box=None):
    """prints the neighbours that `new` stands in deeper than `old` did; both (points, triangles) in mm. over_*: neighbours that are changed too"""
    lo, hi = np.minimum(old[0].min(0), new[0].min(0)) - 2, np.maximum(old[0].max(0), new[0].max(0)) + 2; rows = []
    for sid, s in WELDED.items():
        if s['part'] in skip or s['part'] == 'skin': continue
        a, n = s['v']; v = _V[a:a + n]
        if (np.asarray(v.min(0)) * 1000 > hi).any() or (np.asarray(v.max(0)) * 1000 < lo).any(): continue
        a, b = depth(old, solids(sid, over_old)), depth(new, solids(sid, over_new))
        if b[0] > 0 or a[0] > 0: rows.append((b[0] - a[0], s['part'], sid, a[0], b[0], b[1]))
    rows.sort(key=lambda r: -r[0])
    for r in rows:
        if r[0] > more and r[4] > .05: print(f'   deeper: {r[1]} ({r[2]}) {r[3]:.2f} -> {r[4]:.2f} at {np.round(r[5], 1)}')
    print(f'   {len(rows)} neighbours touched; {sum(r[0] < -more for r in rows)} less deep, {sum(r[0] > more and r[4] > .05 for r in rows)} deeper; the deepest now {max((r[4], r[1]) for r in rows) if rows else 0}'); return rows
