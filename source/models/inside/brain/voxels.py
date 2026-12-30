"""Step 1 of the brain: the atlas's shapes, put straight, as blocks of signed distances (mm, below 0 inside).

    tools/blender-run.sh -P models/inside/brain/voxels.py        writes models/inside/brain/tmp/vox/<shape>.npz

The atlas's halves are mirror copies of each other (checked: 141 pairs, middle difference 0.015 mm), so one half is
enough. Its "_R" shapes lie on the body's left: the atlas has its halves swapped. The plane between the halves is
turned by 2.3 degrees about the vertical and 1.5 about the front to back axis (fitted to the pairs); here it becomes x = 0.
Large shapes are taken at 0.5 mm a step, the small ones deep inside at 0.3 mm (and at 0.5 too, for the large ones' sake).
"""
import glob, os, re, sys, time
import numpy as np
import openvdb as vdb

ROOT = os.getcwd()
HERE = f'{ROOT}/models/inside/brain'
sys.path[:0] = [f'{ROOT}/models/body', f'{ROOT}/research/inside']
from arrays import meshes  # noqa: E402
from make_lists import ORGANS, true_name  # noqa: E402

PLANE, OFF = np.array([-.99888536, -.03935182, .02606666]), 20.8528  # fitted to the pairs of mirrored points, in mm
MIDDLE = np.array([0, 1.2, 829.5])                                    # what becomes the origin (y, z of the atlas)
X = -PLANE / np.linalg.norm(PLANE)
Y = np.array([0, 1., 0]) - X[1] * X
Y /= np.linalg.norm(Y)
TURN = np.stack([X, Y, np.cross(X, Y)])
SMALL = {'Deep gray matter', 'White matter', 'Fluid spaces', 'Brain stem'}
ALSO = r'hippocampus|olfactory|piriform|deep_nuclei|peduncle'          # small ones in the other groups
BAND = 6                                                              # voxels on each side in which the distance is true

os.makedirs(f'{HERE}/tmp/vox', exist_ok=True)
t0 = time.time()
total = {}
foot = MIDDLE - (MIDDLE @ PLANE - OFF) * PLANE / (PLANE @ PLANE)      # the point of the plane nearest to the middle
for ob, v, f in meshes(glob.glob(f'{ROOT}/research/body/atlas/brain-male/*.glb')[0]):
    mesh = true_name(re.sub(r'^(VH_M_|Allen_)+|\.\d+$', '', ob.name))
    if mesh.endswith('_L'):
        continue
    group = next(r[3] for r in ORGANS['brain'][1] if re.fullmatch(r[0], mesh))
    v = (v * 1000 - foot) @ TURN.T
    name = re.sub(r'_R$', '', mesh)
    small = (group in SMALL or re.search(ALSO, mesh)) and 'white_matter_of' not in mesh
    for h in (.5, .3) if small else (.5,):
        grid = vdb.FloatGrid.createLevelSetFromPolygons((v / h).astype(np.float32), triangles=f.astype(np.uint32), halfWidth=BAND)
        lo, hi = np.floor(v.min(0) / h).astype(int) - BAND, np.ceil(v.max(0) / h).astype(int) + BAND
        a = np.empty(hi - lo + 1, np.float32)
        grid.copyToArray(a, ijk=tuple(int(x) for x in lo))
        np.savez(f'{HERE}/tmp/vox/{name}{"" if h == .5 else ".fine"}.npz', a=(a * h).astype(np.float16), lo=lo)
    p, q, r = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    total[name] = (abs(np.einsum('ij,ij->', p, np.cross(q, r))) / 6000, (a < 0).sum() * h ** 3 / 1000)
np.savez(f'{HERE}/tmp/frame.npz', turn=TURN, foot=foot)
print('VOXELS', len(total), 'shapes in', round(time.time() - t0, 1), 's; volumes that differ by more than 3% and 0.02 cm3:')
for name, (a, b) in total.items():
    if abs(a - b) > max(.03 * a, .02):
        print(f'  {name}: {a:.3f} as a surface, {b:.3f} filled')
