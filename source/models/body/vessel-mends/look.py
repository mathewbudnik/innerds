"""Quick pictures of any stretch of the body with what this piece has made so far: pic('name', [(lo, hi or None, parts/kinds pattern, colour)...], views). Uses tools/desk/solid.py."""
import json, re, subprocess
from body import *
COL = {'artery': (.75, .1, .07), 'vein': (.1, .2, .7), 'portal': (.3, .3, .7), 'bone': (.72, .68, .58), 'cartilage': (.5, .62, .66), 'nerve': (.8, .65, .1), 'muscle': (.45, .2, .17), 'tendon': (.7, .7, .65), 'heart': (.5, .25, .22), 'skin': (.6, .45, .38)}
NEW = {'artery': (1., .35, .1), 'vein': (.15, .75, 1.), 'nerve': (.95, 1., .2)}


LIMIT = ['~']                                                                              # a stage sees only what the stages before it have made (their names sort before its own)
def made():
    """{key: (points, triangles, kind, part)} of what has been made so far"""
    out = {}
    for d in ('reshaped', 'new'):
        for n in sorted(os.listdir(f'{HERE}/tmp/{d}'), key=lambda n: n.split('~')) if os.path.isdir(f'{HERE}/tmp/{d}') else []:
            if n.split('~')[0] >= LIMIT[0]: continue
            z = np.load(f'{HERE}/tmp/{d}/{n}')
            for k in sorted({x.split('|')[0] for x in z.files}): out[k] = z[k + '|v'], z[k + '|f'], str(z[k + '|kind']), str(z[k + '|part'])
    return out


TRUNK = {}                                                                                 # source shapes that the page joins into one vessel, by part
def current(W, M=None):
    """the world with what has been made laid over it; a great vessel of which a stretch has been moved is shown by its source shapes"""
    M = made() if M is None else M; W = dict(W); P = bp3d_parts(); held = {}
    for k, (v, f, kind, part) in M.items():
        if k.startswith('FJ') and k not in W:
            for q in {part}:
                W.pop(q + ':trunk', None)
                for s, _ in P[q]['shapes']:
                    if s not in M and s not in W and s not in GONE: a, b = source(s); W[s] = Shape(s, q, kind, (lambda a, b: lambda: (a, b))(a, b), a.min(0), a.max(0))
        key = k if ':' not in k or k.startswith('new:') else next((x for x in W if x.startswith(k + ':')), k)
        if len(f): W[key] = Shape(key, part, kind, (lambda v, f: lambda: (v, f))(v, f), v.min(0), v.max(0))
        else: W.pop(key, None)
    return W


_P = None
def bp3d_parts():
    global _P
    if _P is None: import parts; _P = parts.parts()[0]
    return _P
GONE = {i for p in ('head-vessels', 'pelvis-vessels', 'belly', 'joints-upper', 'muscle-mends') for q in json.load(open(f'{ROOT}/models/body/{p}/parts.json')) for i in q.get('in_place_of') or []}


def pic(name, W, want, views, lo, hi, size=900, folder='tmp', mine=True):
    """want: patterns against 'key part kind', the first that fits decides: [(pattern, colour or None for its kind's)]; views: [(az, el, at, wide)]; lo, hi: only triangles in this box"""
    M = made() if mine else {}; W = current(W, M); lo, hi = A(*lo), A(*hi); arr, meshes = {}, []
    for k in W.values():
        if (k.hi < lo).any() or (k.lo > hi).any(): continue
        for pat, col in want:
            if re.search(pat, f'{k.key} {k.part} {k.kind}'):
                if col is None: break
                v, f = k.vf; q = v[f]; m = ((q.max(1) > lo) & (q.min(1) < hi)).all(1)
                if m.any(): n = f'm{len(meshes)}'; a, b = compact(v, f[m]); arr[n + '|v'], arr[n + '|f'] = a / 1000, b; c = (NEW if k.key in M or k.key.startswith('new:') or k.key.rsplit(':', 1)[0] in M else COL).get(k.kind, COL.get(k.kind, (.5, .5, .5))) if col == 1 else col; meshes.append([f'{HERE}/tmp/{name}.pic.npz', n, list(c)])
                break
    np.savez(f'{HERE}/tmp/{name}.pic.npz', **arr); jobs = [dict(meshes=meshes, az=a, el=e, at=list(map(float, at)), wide=w) for a, e, at, w in views]; json.dump(jobs, open(f'{HERE}/tmp/{name}.jobs.json', 'w'))
    r = subprocess.run([ROOT + '/tools/blender-run.sh', '-P', 'tools/desk/solid.py', '--', f'{HERE}/{folder}/{name}', f'{HERE}/tmp/{name}.jobs.json'], cwd=ROOT, env={**os.environ, 'SIZE': str(size)}, capture_output=True, text=True)
    if 'SOLID' not in r.stdout: print(r.stdout[-800:], r.stderr[-800:])
    os.remove(f'{HERE}/tmp/{name}.pic.npz'); os.remove(f'{HERE}/tmp/{name}.jobs.json')


def sheet(name, n, cols=2, folder='tmp'):
    """puts the pictures name.0.png ... beside one another"""
    from PIL import Image
    I = [Image.open(f'{HERE}/{folder}/{name}.{i}.png').convert('RGB') for i in range(n)]; w, h = I[0].size; rows = -(-n // cols); S = Image.new('RGB', (w * cols, h * rows))
    for i, im in enumerate(I): S.paste(im, (w * (i % cols), h * (i // cols)))
    S.save(f'{HERE}/{folder}/{name}.png'); [os.remove(f'{HERE}/{folder}/{name}.{i}.png') for i in range(n)]
