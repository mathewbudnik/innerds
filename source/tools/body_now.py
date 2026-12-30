"""The whole body as the map shows it, mended and with every piece modelled for it, at full detail. Same frame as bp3d.py:
metres, +X the body's own left, -Y its front, +Z up.

    import sys; sys.path.insert(0, f'{ROOT}/tools'); import body_now as now
    now.PARTS                        {part id: {'name', 'systems', ...}}: every part of the map
    now.SHAPES                       {shape id: {'part', 'material', 'v', 'f'}}: what each part is made of
    v, f = now.part('jejunum')       points and triangles of a part, or of a list of parts, joined
    v, f = now.shape('FJ2090')       of one shape, as it stands in the map (bp3d.arrays gives it as the source has it)
    now.near((x, y, z), .03)         the parts with a point within 3 cm, nearest first: [(part id, distance in metres)]

It is a snapshot (models/body/now/). After a build of the body it is taken again with: python3 tools/body_now.py --take
BODY_NOW=now-2 before a command takes or reads a second snapshot beside it (models/body/now-2/), for teams that begin while others still need the first.
"""
import json, os, sys
import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_HERE = f"{_ROOT}/models/body/{os.environ.get('BODY_NOW', 'now')}"

if __name__ == '__main__' and '--take' in sys.argv:
    built = f'{_ROOT}/models/body/tmp'
    os.makedirs(_HERE, exist_ok=True)
    index = json.load(open(f'{built}/welded.json'))
    v, f = np.fromfile(f'{built}/v.bin', '<f4').reshape(-1, 3), np.fromfile(f'{built}/f.bin', '<u4').reshape(-1, 3)
    assert len(v) == sum(s['v'][1] for s in index.values()) and len(f) == sum(s['f'][1] for s in index.values())
    np.save(f'{_HERE}/v.npy', v)
    np.save(f'{_HERE}/f.npy', f)
    json.dump({k: {n: s[n] for n in ('part', 'material', 'v', 'f')} for k, s in index.items()}, open(f'{_HERE}/shapes.json', 'w'))
    json.dump(json.load(open(f'{built}/parts.json')), open(f'{_HERE}/parts.json', 'w'), indent=1)
    print(len(index), 'shapes,', len(f), 'triangles')
    sys.exit()

PARTS = json.load(open(f'{_HERE}/parts.json'))
SHAPES = json.load(open(f'{_HERE}/shapes.json'))
_V = np.load(f'{_HERE}/v.npy', mmap_mode='r')
_F = np.load(f'{_HERE}/f.npy', mmap_mode='r')


def _joined(shapes):
    vs, fs, at = [], [], 0
    for s in shapes:
        (a, n), (b, m) = s['v'], s['f']
        vs.append(np.asarray(_V[a:a + n], np.float64))
        fs.append(np.asarray(_F[b:b + m], np.int64) + at)  # numbered from the start of its own shape
        at += n
    return np.concatenate(vs), np.concatenate(fs)


def shape(sid):
    return _joined([SHAPES[sid]])


def part(ids):
    ids = [ids] if isinstance(ids, str) else list(ids)
    assert set(ids) <= set(PARTS), set(ids) - set(PARTS)
    return _joined([s for s in SHAPES.values() if s['part'] in ids])


def near(place, reach):
    out = {}
    for s in SHAPES.values():
        a, n = s['v']
        d = float(np.sqrt(((np.asarray(_V[a:a + n]) - place) ** 2).sum(1).min()))
        if d < reach:
            out[s['part']] = min(d, out.get(s['part'], 9))
    return sorted(out.items(), key=lambda k: k[1])
