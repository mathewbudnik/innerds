"""The fine branches of the medial cutaneous nerve of the forearm follow it to its new way beside the basilic vein (arm.py), or they end in the air.
Only threads that spring from it, and what springs from them, are led along: fully beside the nerve, fading out 22 mm from it. Starts from the net in the backup, so it can be run again.
    python3 models/body/last-mends/upper/threads.py        writes nerve-net/net.npz and web/body/threads.glb"""
import subprocess, sys
import numpy as np
from scipy.spatial import cKDTree
BACK = 'models/body/backup/2026-12-29-repairs'
old, new = (np.load(p) for p in (f'{BACK}/vessel-mends/reshaped.npz', 'models/body/vessel-mends/reshaped.npz'))
net = dict(np.load(f'{BACK}/nerve-net/net.npz')); P = net['points'] * 1000; start = P.copy(); st = np.r_[net['starts'], len(P)]
Z = np.arange(1096, 959, -2.)


def middle(d, side, m):
    """the middle of the nerve at each height, of that one of the arm's nerves that lies about x 181"""
    v, f = d[f'nerves:{side}-brachial-plexus|v'].astype(float) * 1000, d[f'nerves:{side}-brachial-plexus|f']; out = []
    for z in Z:
        t = v[f]; s = t[:, :, 2] > z; t = t[(s.any(1)) & (~s.all(1))]; s = t[:, :, 2] > z; Q = []
        for i in range(3):
            j = (i + 1) % 3; c = s[:, i] != s[:, j]; a, b = t[c, i], t[c, j]; Q.append(a + (b - a) * ((z - a[:, 2]) / (b[:, 2] - a[:, 2]))[:, None])
        Q = np.vstack(Q); Q = Q[(abs(Q[:, 0] - 181 * m) < 14) & (Q[:, 1] < -60)]; out.append((*((Q.min(0) + Q.max(0)) / 2)[:2], z))
    return np.array(out)


for side, m in (('left', 1), ('right', -1)):
    a, b = middle(old, side, m), middle(new, side, m); go = b - a; print(side, 'nerve moved by up to', np.linalg.norm(go, axis=1).max().round(1), 'mm; at the ends', np.linalg.norm(go[[0, -1]], axis=1).round(2))
    fine = np.arange(Z[-1], Z[0], .25); C = np.stack([np.interp(fine, Z[::-1], a[::-1, k]) for k in range(3)], 1); G = np.stack([np.interp(fine, Z[::-1], go[::-1, k]) for k in range(3)], 1); tree = cKDTree(C)
    root = P[st[:-1]]; mine = np.flatnonzero((tree.query(root)[0] < 2.6) & (root[:, 2] > Z[-1]) & (root[:, 2] < Z[0])); todo, have = list(mine), set(mine.tolist())
    while todo:  # what springs from them
        i = todo.pop(); d = cKDTree(np.vstack([start[st[i]:st[i + 1]]] + [start[k:k + 1] + (start[k + 1:k + 2] - start[k:k + 1]) * s for k in range(st[i], st[i + 1] - 1) for s in (.25, .5, .75)])).query(root)[0]
        for j in np.flatnonzero(d < .4):
            if j not in have: have.add(j); todo.append(j)
    i = np.concatenate([np.arange(st[k], st[k + 1]) for k in sorted(have)]); d, k = tree.query(start[i]); w = np.clip((22 - d) / 19, 0, 1); w = w * w * (3 - 2 * w); P[i] = start[i] + G[k] * w[:, None]
    end = cKDTree(np.stack([np.interp(fine, Z[::-1], b[::-1, q]) for q in range(3)], 1)); print('  ', len(mine), 'threads spring from it,', len(have), 'led along, parts', sorted(set(net['part'][list(have)])), '; start to the middle of the nerve', tree.query(root[mine])[0].max().round(2), '-> left', end.query(root[mine])[0].max().round(2), 'now', end.query(P[st[mine]])[0].max().round(2), 'mm')
net['points'] = P / 1000; np.savez_compressed('models/body/nerve-net/net.npz', **net); subprocess.run([sys.executable, 'models/body/nerve-net/pack.py'], check=True)
