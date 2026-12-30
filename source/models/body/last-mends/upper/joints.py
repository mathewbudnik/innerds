"""Builds again only the two ligaments of joints-upper that were repaired on 2026-12-29 (the coracohumeral band and the radial collateral ligament) with the functions of its build.py, and puts them in the place of the old ones; every other
ligament and every shape that was moved stays as it was. Run from the project root:  python3 models/body/last-mends/upper/joints.py [--write]"""
import inspect, os, subprocess, sys
WRITE = '--write' in sys.argv; ROOT = os.getcwd(); sys.argv = ['build.py']; sys.path[:0] = [f'{ROOT}/models/body/joints-upper']
import build as J
from build import *
OLD = f'{ROOT}/models/body/backup/2026-12-29-repairs/joints-upper/tmp/pieces'


def kept(part, m):
    """{name: (points, triangles)} of a part as it was built before, on the left side"""
    d = np.load(f'{OLD}/{part}.npz'); out = {}
    for n in dict.fromkeys(d['piece'].tolist()): u, g = np.unique(d['f'][d['piece'] == n], return_inverse=True); out[n] = d['v'][u] * (m, 1, 1), g.reshape(-1, 3)[:, ::m]
    return out


text = inspect.getsource(J.elbow); text = text[:text.index("    sheet = join([out[x]")] + '    return out\n'; exec(text.replace('def elbow(', 'def elbow_only('), J.__dict__)     # without the two small arteries that it leads round the ligaments
new = {}
for side, m in SIDES:
    s = kept(f'{side}-shoulder-ligaments', m); s['coracohumeral'] = hood(side, m, s['capsule'], s['coracoacromial']); new[f'{side}-shoulder-ligaments'] = s, m
    e = kept(f'{side}-elbow-ligaments', m); fresh = J.elbow_only(side, m)
    for n in e: print(side, n, 'built again differs by', round(float(surface(*e[n])(fresh[n][0])[0].__abs__().max()), 3), 'mm')
    e['radial collateral'] = fresh['radial collateral']; new[f'{side}-elbow-ligaments'] = e, m
J.TMP = J.TMP if WRITE else f'{ROOT}/models/body/last-mends/upper/tmp/pieces'
for part, (s, m) in new.items(): save(part, s, m)
if WRITE: subprocess.run([f'{ROOT}/tools/blender-run.sh', '-P', f'{HERE}/build.py'], check=True, stdout=subprocess.DEVNULL); print('wrote', J.OUT)
