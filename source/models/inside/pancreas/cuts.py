"""For looking: slices through blocks and lines.   show(out, axis, places, blocks={name: (box, distances, color)}, lines=[(points, half widths, color)])"""
import numpy as np
from PIL import Image, ImageDraw


def show(out, axis, places, blocks, lines, window, px=7, columns=3):
    k = 'xyz'.index(axis)
    a, b = [i for i in range(3) if i != k]
    (a0, a1), (b0, b1) = window
    A, B = np.meshgrid(np.arange(a0, a1, 1 / px), np.arange(b1, b0, -1 / px))
    tiles = []
    for at in places:
        im = np.full(A.shape + (3,), 18, np.uint8)
        p = np.empty(A.shape + (3,)); p[..., k], p[..., a], p[..., b] = at, A, B
        for box, d, color in blocks:
            x = box.at(d, p)
            im[x < 0] = np.array(color) // 3
            im[np.abs(x) < 1 / px] = color
        for q, r, color in lines:
            near = np.full(A.shape, 9e9)
            m = np.abs(q[:, k] - at) < r + 1
            for c, s in zip(q[m], np.broadcast_to(r, len(q))[m]):
                near = np.minimum(near, np.linalg.norm(p - c, axis=-1) - s)
            im[near < 0] = np.array(color) // 2 + im[near < 0] // 4
            im[np.abs(near) < .8 / px] = color
        im = Image.fromarray(im); d = ImageDraw.Draw(im)
        d.text((4, 4), f'{axis} {at}', fill=(255, 255, 255))
        for g in range(int(np.ceil(a0 / 10) * 10), int(a1), 10):
            d.line([((g - a0) * px, im.height - 5), ((g - a0) * px, im.height)], fill=(200,) * 3); d.text(((g - a0) * px + 2, im.height - 12), str(g), fill=(160,) * 3)
        for g in range(int(np.ceil(b0 / 10) * 10), int(b1), 10):
            d.line([(0, (b1 - g) * px), (5, (b1 - g) * px)], fill=(200,) * 3); d.text((7, (b1 - g) * px - 5), str(g), fill=(160,) * 3)
        tiles.append(im)
    w, h = tiles[0].size
    sheet = Image.new('RGB', (columns * (w + 6), -(-len(tiles) // columns) * (h + 6)))
    for i, t in enumerate(tiles):
        sheet.paste(t, (i % columns * (w + 6), i // columns * (h + 6)))
    sheet.save(out)
