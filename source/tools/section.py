"""Cut a built body or organ with a plane and draw the cut, to check what lies where and whether anything leaks.

    python3 tools/section.py <tmp folder> <axis x|y|z> <where in mm> <out.png> [--box a0 a1 b0 b1] [--px 1400] [--only part,part]

The picture's axes are the two that are left (x then z, x then y, or y then z), in mm, the second one upward.
"""
import colorsys, json, sys
import numpy as np
from PIL import Image, ImageDraw

folder, axis, at, out, *more = sys.argv[1:]
opt = lambda name, n, d: [float(x) for x in more[more.index(name) + 1:more.index(name) + 1 + n]] if name in more else d
only = more[more.index('--only') + 1].split(',') if '--only' in more else None
V = np.fromfile(f'{folder}/v2.bin', '<f4').reshape(-1, 3) * 1000
F = np.fromfile(f'{folder}/f2.bin', '<u4').reshape(-1, 3).astype(int)
shapes = json.load(open(f'{folder}/simple.json'))
k = 'xyz'.index(axis)
a, b = [i for i in range(3) if i != k]
lines = {}
for s in shapes.values():
    if only and s['part'] not in only:
        continue
    v, f = V[s['v'][0]:sum(s['v'])], F[s['f'][0]:sum(s['f'])]
    h = v[:, k] - float(at) + 1e-7
    cut = f[(h[f].min(1) < 0) & (h[f].max(1) > 0)]
    seg = []
    for i, j in ((0, 1), (1, 2), (2, 0)):
        p, q = v[cut[:, i]], v[cut[:, j]]
        hp, hq = h[cut[:, i]], h[cut[:, j]]
        t = np.where(hp * hq < 0, hp / np.where(hp == hq, 1, hp - hq), np.nan)
        seg.append(p + t[:, None] * (q - p))
    seg = np.stack(seg, 1)
    good = ~np.isnan(seg[:, :, 0])
    if len(cut):
        lines.setdefault(s['part'], []).append(np.stack([seg[r][good[r]][:2] for r in range(len(cut)) if good[r].sum() == 2]))
every = np.concatenate([x.reshape(-1, 3) for l in lines.values() for x in l])
box = opt('--box', 4, [every[:, a].min() - 1, every[:, a].max() + 1, every[:, b].min() - 1, every[:, b].max() + 1])
wide = int(opt('--px', 1, [1400])[0])
scale = wide / (box[1] - box[0])
im = Image.new('RGB', (wide, int((box[3] - box[2]) * scale)), '#121214')
pen = ImageDraw.Draw(im)
step = 10 ** np.floor(np.log10((box[1] - box[0]) / 4))
for g in np.arange(np.ceil(box[0] / step) * step, box[1], step):
    pen.line([((g - box[0]) * scale, 0), ((g - box[0]) * scale, im.height)], fill='#26262a')
    pen.text(((g - box[0]) * scale + 3, im.height - 14), f'{g:g}', fill='#8a8a90')
for g in np.arange(np.ceil(box[2] / step) * step, box[3], step):
    y = im.height - (g - box[2]) * scale
    pen.line([(0, y), (wide, y)], fill='#26262a')
    pen.text((3, y - 13), f'{g:g}', fill='#8a8a90')
for i, (part, l) in enumerate(lines.items()):
    c = tuple(int(255 * x) for x in colorsys.hsv_to_rgb(i * .618 % 1, .55, 1))
    for s in np.concatenate(l):
        pen.line([((s[0, a] - box[0]) * scale, im.height - (s[0, b] - box[2]) * scale), ((s[1, a] - box[0]) * scale, im.height - (s[1, b] - box[2]) * scale)], fill=c, width=2)
    pen.text((wide - 190, 8 + 14 * i), part, fill=c)
im.save(out)
print(out, im.size, len(lines), 'parts cut')
