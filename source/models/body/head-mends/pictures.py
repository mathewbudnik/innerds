"""Pictures of the finished files among their neighbours -> shots/.   python3 pictures.py [numbers]   (geometry gathered here, drawn by tools/desk/solid.py)"""
import subprocess, sys
WANT = [int(a) for a in sys.argv[1:]]; sys.argv = sys.argv[:1]
from scene import *
import struct


def glb(path):
    b = open(path, 'rb').read(); n = struct.unpack('<I', b[12:16])[0]; J = json.loads(b[20:20 + n]); D = b[28 + n:]; out = {}
    def acc(i): a = J['accessors'][i]; w = J['bufferViews'][a['bufferView']]; k = {'SCALAR': 1, 'VEC3': 3}[a['type']]; return np.frombuffer(D, {5126: '<f4', 5125: '<u4', 5123: '<u2'}[a['componentType']], a['count'] * k, w.get('byteOffset', 0) + a.get('byteOffset', 0)).reshape(-1, k)
    for q in J['nodes']: p = J['meshes'][q['mesh']]['primitives'][0]; v = acc(p['attributes']['POSITION']); out[q['name']] = np.stack([v[:, 0], -v[:, 2], v[:, 1]], 1) * 1000., acc(p['indices']).reshape(-1, 3).astype(int)
    return out
G = glb(HERE + '/head-mends.glb'); Z = np.load(HERE + '/reshaped.npz'); keys = {k.split('|')[0] for k in Z.files}; S = Scene(); bag = {}
for i, e in S.all.items():
    k = i if i in keys else i.rsplit(':', 1)[0]
    if k in keys: S.all[i] = Solid(i, e.part, Z[k + '|v'] * 1000, Z[k + '|f'])
BONE, MUSCLE, ART, VEIN, OLD, NEW, BRAIN, GLAND, DUCT, CART, HOT = (.80, .76, .66), (.60, .30, .27), (.78, .16, .14), (.25, .33, .62), (.62, .58, .40), (1., .82, .10), (.78, .62, .62), (.86, .52, .26), (.55, .85, .35), (.62, .75, .82), (.98, .45, .75)
def old(pattern, colour, keep=None, skip='^$'):
    """neighbours, cut open where keep (a function of the middle of a face) says no"""
    V, F, n = [], [], 0
    for e in S.of(pattern):
        if re.search(skip, e.part) or re.search(skip, e.id): continue
        f = e.f if keep is None else e.f[keep(e.v[e.f].mean(1))]; V.append(e.v); F.append(f + n); n += len(e.v)
    v, f = np.vstack(V), np.vstack(F); name = f'm{len(bag) // 2}'; u, j = np.unique(f, return_inverse=True); bag[name + '|v'], bag[name + '|f'] = v[u] / 1000, j.reshape(-1, 3); return [HERE + '/tmp/pic.npz', name, colour]
def new(pattern, colour=NEW):
    V, F, n = [], [], 0
    for k, (v, f) in G.items():
        if re.search(pattern, k): V.append(v); F.append(f + n); n += len(v)
    name = f'm{len(bag) // 2}'; bag[name + '|v'], bag[name + '|f'] = np.vstack(V) / 1000, np.vstack(F); return [HERE + '/tmp/pic.npz', name, colour]
skull = r'occipital-bone|temporal-bone|sphenoid-bone|ethmoid|frontal-bone|parietal-bone'; L = lambda s: f'left-{s}'
J = {}
J['1-skull-base-from-above'] = lambda: dict(meshes=[old(skull, BONE, lambda c: c[:, 2] < 1546, 'parietal'), old('optic|trigeminal|facial-nerve|vagus|accessory', OLD, lambda c: c[:, 2] > 1470), old('eye-socket-nerves', OLD, None, 'FJ1330|FJ1381'), old('FJ1330|FJ1381', HOT), old('carotid-artery|vertebral-arteries', ART, lambda c: c[:, 2] > 1480, 'external'), new('olfactory|abducens|vestibulo|glosso|hypogl|eye-socket')], az=0, el=90, at=[-.65, -112, 1510], wide=112)
J['2-brain-stem-from-the-front'] = lambda: dict(meshes=[old('^brain-stem$', BRAIN), old('^spinal-cord$', (.92, .80, .60), lambda c: c[:, 2] > 1400), old('optic|trigeminal|facial-nerve|vagus|accessory', OLD, lambda c: (c[:, 2] > 1470) & (abs(c[:, 0]) < 40)), old('FJ1330|FJ1381', HOT), new('olfactory|abducens|vestibulo|glosso|hypogl|eye-socket')], az=25, el=-8, at=[0, -90, 1492], wide=105)
J['3-fork-of-the-left-oculomotor-nerve'] = lambda: dict(meshes=[old('left-eye-socket-nerves', OLD, None, 'FJ1330'), old('FJ1330', HOT), old('left-carotid-artery', ART, lambda c: c[:, 2] > 1505), new('left-eye-socket'), new('left-abducens', DUCT)], az=-70, el=18, at=[15, -116, 1526], wide=36)
J['4-left-side-of-the-neck'] = lambda: dict(meshes=[old(skull + '|atlas|axis|cervical-vertebra', BONE, lambda c: (c[:, 0] < 60) & (c[:, 2] < 1505) & (c[:, 1] > -110), 'parietal'), old('mandible|hyoid-bone', BONE, lambda c: (c[:, 0] < 4) | (c[:, 2] < 1434)), old('left-jugular-vein', VEIN), old('left-carotid-artery|left-external-carotid', ART), old('left-vagus|left-accessory|left-sympathetic', OLD, lambda c: c[:, 0] < 40), old('^tongue$|left-mylohyoid|FJ2746', MUSCLE), old('left-palatine-tonsil', GLAND), new('left-(glosso|hypogl)'), new('left-sympathetic', DUCT)], az=78, el=2, at=[15, -108, 1458], wide=100)
J['5-glands-and-duct-from-below'] = lambda: dict(meshes=[old('mandible|hyoid-bone', BONE), old('left-mylohyoid|left-geniohyoid', MUSCLE), old('left-digastric|left-stylohyoid', (.70, .42, .36)), old('submandibular-gland', GLAND), old('sublingual', (.35, .75, .80)), old('facial-artery', ART), new('submandibular', DUCT), new('hypoglossal')], az=40, el=-38, at=[8, -128, 1440], wide=105)
J['6-floor-of-the-mouth-from-above'] = lambda: dict(meshes=[old('mandible|gums', BONE, lambda c: c[:, 2] < 1447), old('hyoid-bone', BONE), old('mylohyoid|geniohyoid|genioglossus|FJ2738|FJ2750|FJ2739|FJ2751', MUSCLE, None, 'FJ2761'), old('submandibular-gland', GLAND), old('sublingual', (.35, .75, .80)), new('submandibular', DUCT), new('hypoglossal')], az=0, el=72, at=[-.65, -140, 1445], wide=76)
J['7-links-of-the-neck-ganglia'] = lambda: dict(meshes=[old('atlas|axis|cervical-vertebra|first-thoracic|spinal-discs', BONE, lambda c: c[:, 2] > 1345), old('left-sympathetic', NEW, lambda c: c[:, 2] > 1345), old('FJ1561|FJ1570|FJ1600', MUSCLE), old('cervical-spinal|left-cervical-plexus|left-brachial-plexus', OLD, lambda c: (c[:, 2] > 1345) & (abs(c[:, 0]) < 48) & (c[:, 1] < -58)), new('left-sympathetic', DUCT)], az=68, el=5, at=[20, -85, 1415], wide=135)
J['8-parathyroid-glands-from-behind'] = lambda: dict(meshes=[old('^thyroid-gland$', GLAND), old('trachea|larynx$', CART), old('esophagus', MUSCLE, lambda c: c[:, 2] < 1360), old('neck-arteries|carotid-artery', ART, lambda c: (abs(c[:, 0]) < 40) & (c[:, 2] < 1430), 'external'), old('vagus', OLD, lambda c: abs(c[:, 0]) < 32), new('parathyroid', NEW)], az=180, el=8, at=[-.65, -95, 1378], wide=72)
J['9-hypoglossal-nerve-on-the-tongue'] = lambda: dict(meshes=[old('left-digastric|left-stylohyoid', (.70, .42, .36)), old('^tongue$', (.70, .45, .42)), old('FJ2746|FJ2742', (.55, .35, .5)), old('hyoid-bone', BONE), old('left-sublingual', (.35, .75, .80)), old('left-carotid-artery|left-external-carotid', ART, lambda c: c[:, 2] < 1485), new('left-submandibular', DUCT), new('left-glosso'), new('left-hypogl', HOT)], az=78, el=0, at=[18, -118, 1450], wide=62)
J['10-glossopharyngeal-nerve-and-stylopharyngeus-from-behind'] = lambda: dict(meshes=[old('FJ2746', (.55, .35, .5)), old('FJ2742', (.70, .42, .36)), old('left-carotid-artery', ART, lambda c: c[:, 2] < 1440), new('left-glosso')], az=176, el=6, at=[23, -98, 1457], wide=36)
if __name__ == '__main__':
    names = [k for k in J if not WANT or int(k.split('-')[0]) in WANT]; jobs = [J[k]() for k in names]; np.savez(HERE + '/tmp/pic.npz', **bag); json.dump(jobs, open(HERE + '/tmp/jobs.json', 'w'))
    subprocess.run([ROOT + '/tools/blender-run.sh', '-P', ROOT + '/tools/desk/solid.py', '--', HERE + '/tmp/pic', HERE + '/tmp/jobs.json'], check=True, cwd=ROOT, env={**os.environ, 'SIZE': '1100', 'BODY_NOW': 'now-2'}, stdout=subprocess.DEVNULL)
    for i, k in enumerate(names): os.replace(f'{HERE}/tmp/pic.{i}.png', f'{HERE}/shots/{k}.png')
    os.remove(HERE + '/tmp/pic.npz')
