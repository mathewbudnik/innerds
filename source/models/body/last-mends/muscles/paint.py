"""Which share of every paired muscle is tendon, taken from ONE of its two sides for both, so that left and right are painted alike.
build.py works the share out by rule from how the cross-section shrinks, and small differences between the two sides made one side red
where the other is pale. This keeps what the rule gave on the better drawn side (looked at in pictures) in tendons.npz, which prepare.py reads.

    python3 models/body/last-mends/muscles/paint.py <folder of a finished build> <rule.npz>

rule.npz holds 'rule', what the rule of build.py gives for each point of v2.bin when no tissue is given.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RIGHT = {'biceps-femoris', 'sternothyroid', 'teres-major', 'teres-minor', 'infraspinatus', 'sternohyoid', 'adductor-brevis', 'suboccipital-muscles', 'flexor-pollicis-longus',
         'anconeus', 'hand-abductor-digiti-minimi', 'soleus'}  # everywhere else the left side is the model
ALONE = {'multifidus', 'platysma'}

folder, rule = sys.argv[1:]
v, f, rule = np.fromfile(f'{folder}/v2.bin', '<f4').reshape(-1, 3), np.fromfile(f'{folder}/f2.bin', '<u4').reshape(-1, 3), np.load(rule)['rule']
index = json.load(open(f'{folder}/simple.json'))
kinds = {s['part']: s['material'] for s in index.values()}
out, count = {}, {}
for s in index.values():
    side, _, name = s['part'].partition('-')
    if s['material'] != 'muscle' or side != ('right' if name in RIGHT else 'left') or name in ALONE or f'left-{name}' not in kinds or f'right-{name}' not in kinds:
        continue
    k = count[name] = count.get(name, -1) + 1
    a, b = s['v'][0], sum(s['v'])
    out[f'{name}|{k}|v'] = v[a:b] * np.array([1 if side == 'left' else -1, 1, 1], '<f4')  # all as on the left
    out[f'{name}|{k}|f'], out[f'{name}|{k}|t'] = f[s['f'][0]:sum(s['f'])].astype(np.int32), rule[a:b].astype('<f4')
np.savez_compressed(f'{HERE}/tendons.npz', **out)
print(len(count), 'muscles,', len(out) // 3, 'shapes')
