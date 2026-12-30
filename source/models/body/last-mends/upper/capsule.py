"""The shoulder capsule touched the outer face of the new coracohumeral band at one spot and showed through it as a dark speck once thinned.
Presses it 1 mm toward the joint there, over about 5 mm, in joints-upper/tmp/pieces. After joints.py --write, from the project root:
    python3 models/body/last-mends/upper/capsule.py && tools/blender-run.sh -P models/body/joints-upper/build.py"""
import numpy as np
for side, k in (('left', 1), ('right', -1)):
    p = f'models/body/joints-upper/tmp/pieces/{side}-shoulder-ligaments.npz'; d = dict(np.load(p)); at = np.array([166.4 * k, -92.5, 1338.2])
    assert 'pressed' not in d, 'already done'
    mine = np.unique(d['f'][d['piece'] == 'capsule']); r = np.linalg.norm(d['v'][mine] - at, axis=1); way = np.array([.34 * k, -.87, .34])  # away from the joint, across the band
    d['v'][mine] -= np.exp(-(r / 5) ** 2)[:, None] * way; d['pressed'] = np.array(1)
    np.savez_compressed(p, **d); print(side, (r < 5).sum(), 'points pressed in')
