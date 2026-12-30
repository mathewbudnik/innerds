"""Paint this organ's pictures into tmp/:   python3 models/inside/male/paint.py [coat tubules epididymis sponge spongy gland prostate]

All are drawn by rule on the plan of the shapes, in colors that start from the patches measured on photographs
(research/inside/male/swatches.json). parts.py runs this when a picture is older than what it is painted from."""
import os, sys
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from forms import cells, noise, smooth, unit  # noqa: E402

hexa = lambda h: np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], np.float32) / 255
mix = lambda a, b, t: a + (b - a) * np.asarray(t, np.float32)[..., None]


def save(name, rgb):
    Image.fromarray((np.asarray(rgb).clip(0, 1) * 255 + .5).astype(np.uint8)).save(f'{HERE}/tmp/{name}.png')


def threads(shape, px, wide, seed, cover=3.0, turn=2.0, loop=9.0, lean=None):
    """Heaps of coiled thread, `wide` mm thick, seamless on all four edges: how high each dot stands on its thread (0 to 1), and a tone for each thread.
    Every thread winds to and fro like a river; `lean` (degrees) is the way the heap runs, None for any way."""
    rng = np.random.default_rng(seed)
    h, w = shape
    up, r = 2, wide / px * 2
    high, tone = Image.new('L', (w * up, h * up), 25), Image.new('L', (w * up, h * up), 128)
    dh, dt = ImageDraw.Draw(high), ImageDraw.Draw(tone)
    far = 22 * wide / px
    for _ in range(int(cover * h * w / (far * 2.6 * wide / px))):
        n = 110
        ds = far * 2.6 / n
        s = np.arange(n) * ds
        a = (rng.uniform(0, 2 * np.pi) if lean is None else np.radians(lean) + rng.normal(0, .25)) + np.cumsum(rng.normal(0, .035, n))
        a = a + turn * rng.uniform(.8, 1.08) * np.sin(s / (loop * wide / px) * 2 * np.pi + rng.uniform(0, 6.3))
        q = np.cumsum(np.stack([np.cos(a), np.sin(a)], 1) * ds, 0) + rng.uniform(0, 1, 2) * [w, h]
        t = int(128 + 60 * rng.normal())
        for i in range(int(np.floor(-q[:, 0].max() / w)), int(np.ceil((w - q[:, 0].min()) / w)) + 1):
            for j in range(int(np.floor(-q[:, 1].max() / h)), int(np.ceil((h - q[:, 1].min()) / h)) + 1):
                m = (q + [i * w, j * h]) * up
                if m[:, 0].max() < 0 or m[:, 1].max() < 0 or m[:, 0].min() > w * up or m[:, 1].min() > h * up:
                    continue
                line = [tuple(x) for x in m]
                for k, tint in ((1.16, 25), (1.0, 90), (.84, 135), (.66, 180), (.44, 220), (.2, 250)):
                    dh.line(line, fill=tint, width=max(1, int(round(r * k))), joint='curve')
                dt.line(line, fill=min(255, max(0, t)), width=int(round(r)), joint='curve')
    get = lambda im: np.asarray(im.resize((w, h), Image.LANCZOS), np.float32) / 255
    return get(high), get(tone) * 2 - 1


def grain(shape, px, mm, seed):
    a = gaussian_filter(np.random.default_rng(seed).normal(size=shape).astype(np.float32), mm / px, mode='wrap')
    return a / a.std()


def tree(size, starts, seed, spread, step, stop=.35, inside=None):
    """Branching vessels as lines (x, y, x2, y2, width): from each start (x, y, angle, width, length) on, splitting as they thin."""
    rng, out, todo = np.random.default_rng(seed), [], [tuple(s) for s in starts]
    while todo:
        x, y, a, w, far = todo.pop()
        gone, way, lean = 0, a, 0
        while gone < far:
            lean = .93 * lean + rng.normal(0, .13)                            # it winds, but keeps its way
            a = way + lean
            x2, y2 = x + step * np.cos(a), y + step * np.sin(a)
            if inside is not None and not inside(x2, y2):
                break
            out.append((x, y, x2, y2, w))
            x, y, gone = x2, y2, gone + step
            if rng.random() < step / spread and w > stop * 1.3:                # a side branch
                side = rng.choice([-1, 1])
                todo.append((x, y, a + side * rng.uniform(.5, 1.0), w * rng.uniform(.45, .7), far * rng.uniform(.35, .7)))
        else:
            if w > stop:
                for side in (-1, 1):
                    todo.append((x, y, a + side * rng.uniform(.25, .6), w * rng.uniform(.62, .8), far * rng.uniform(.5, .85)))
    return out


def strokes(shape, lines, up=2):
    """Those lines as an even picture, 0 to 1."""
    im = Image.new('L', (shape[1] * up, shape[0] * up), 0)
    d = ImageDraw.Draw(im)
    for x, y, x2, y2, w in lines:
        d.line((x * up, y * up, x2 * up, y2 * up), fill=255, width=max(1, int(round(w * up))))
    return np.asarray(im.resize((shape[1], shape[0]), Image.LANCZOS), np.float32) / 255


# ------------------------------------------------------------------ pictures
def branches(seed):
    """Vessels of the white coat as points on the egg of the testis, and how thick they are there (mm): stems that come round from the back edge, run
    forward over both sides, fork, thin out and end; none crosses another (T 851, durrani)."""
    from frame import EGG, egg
    rng = np.random.default_rng(seed)
    onto = lambda p: p / np.linalg.norm(p / EGG)
    todo, got = [], []
    for side in (1, -1):
        for c in np.linspace(-13, 13, 5) + rng.uniform(-1.5, 1.5, 5):
            p = onto(np.array([side * rng.uniform(1.5, 4), 14, c]))
            todo.append((p, np.array([side * 1.0, -.6, rng.uniform(-.5, .3)]), rng.uniform(.34, .46), rng.uniform(26, 40), 0))
    while todo:
        p, d, wide, far, skip = todo.pop(0)
        line, gone, lean, fork = [], 0, 0, rng.uniform(4, 8)
        old = cKDTree(np.concatenate([g[0] for g in got])) if got else None
        while gone < far:
            n = unit(egg(p)[1])
            lean = .90 * lean + rng.normal(0, .011)                           # it winds, but keeps its way
            d = unit(d - n * (d @ n))
            d = unit(d + lean * np.cross(n, d) + .010 * np.array([0, -1, 0]))
            p = onto(p + .15 * d)
            if old is not None and gone > skip and old.query(p)[0] < 1.3:
                break
            w = wide * (1 - .75 * gone / far)
            line.append((*p, w))
            gone += .15
            if gone > fork and w > .10:                                       # it parts: one arm goes on, the other leaves it aslant
                turn = rng.choice([-1, 1]) * rng.uniform(.45, .85)
                todo.append((p, unit(d * np.cos(turn) + np.cross(n, d) * np.sin(turn)), w * rng.uniform(.55, .8), (far - gone) * rng.uniform(.5, .9), 2.6))
                d = unit(d - .35 * np.sin(turn) * np.cross(n, d))
                fork = gone + rng.uniform(3.5, 8)
        if len(line) > 12:
            line = np.array(line)
            line[:, 3] *= smooth(np.arange(len(line))[::-1], -1, 14)          # and fades out
            got.append((line[:, :3], line[:, 3]))
    return np.concatenate([g[0] for g in got]), np.concatenate([g[1] for g in got])


def coat():
    """The white coat: above the left testis, below the right one, each with its outer side in the left disc and its inner side in the right. In each
    disc the back edge is right, the upper end is up. Every dot is painted by where it lies on the testis, so the two discs meet without a seam."""
    from frame import EGG
    n = 768
    y, x = np.mgrid[0:n, 0:n].astype(np.float32)
    x, y = (x + .5) / n * 2 - 1, 1 - (y + .5) / n * 2
    r, t = np.radians(112) * np.hypot(x, y), np.arctan2(y, x)
    pearl, cool, warm = hexa('#efe6e2'), hexa('#d3cdd8'), hexa('#f0dfd4')
    rows = []
    for k in (0, 1):
        spots, wide = branches(20 + 7 * k)
        tree, row = cKDTree(spots), []
        for side in (1, -1):
            p = np.stack([side * EGG[0] * np.cos(r), EGG[1] * np.sin(r) * np.cos(t), EGG[2] * np.sin(r) * np.sin(t)], -1)      # testis.shell
            a, b, c = np.moveaxis(p + 50 * k, -1, 0)
            soft = noise(a, b, c, 9, 1) * .6 + noise(a, b, c, 3.5, 2) * .4
            rgb = mix(mix(pearl[None, None], cool, .5 * smooth(soft, -.1, .8)), warm, .5 * smooth(-soft, .05, .8))
            d, i = tree.query(p, workers=3)
            w = wide[i]
            rgb = mix(rgb, hexa('#e2bdb9'), .42 * np.exp(-(d / (.25 + 1.4 * w)) ** 2) * smooth(w, .02, .2))
            rgb = mix(rgb, hexa('#b4605c'), smooth(-d, -.5 * w - .07, -.5 * w + .05) * (.30 + .55 * smooth(w, .06, .36)) * smooth(w, .015, .06))
            row.append(rgb)
        rows.append(np.concatenate(row, 1))
    save('coat', np.concatenate(rows) * (1 + .012 * grain((2 * n, 2 * n), 1, .8, 3)[..., None]))


def tubules():
    """8 mm of packed tubules, 0.2 mm each, seamless: tan threads coiled tight, dark between, a few hair-fine red vessels over them."""
    n, mm = 576, 8.0
    px = mm / n
    high, tone = threads((n, n), px, .21, 5, 5.5)
    slope = np.gradient(gaussian_filter(high, .9, mode='wrap'))
    thread, light, deep = hexa('#b98a66'), hexa('#e6c19d'), hexa('#6a4032')
    rgb = mix(deep[None, None], thread, smooth(high, .08, .55))
    rgb = mix(rgb, light, (.62 * smooth(high, .55, 1.0) + .10 * tone).clip(0, 1))
    rgb = rgb * (1 + .07 * tone + (1.0 * (slope[0] - slope[1])).clip(-.16, .16))[..., None]
    rng = np.random.default_rng(7)
    red = np.zeros((n, n), np.float32)
    lines = tree((n, n), [(rng.uniform(0, n), rng.uniform(0, n), rng.uniform(0, 6.3), 2.8, 130) for _ in range(5)], 8, 60, 6, 1.2)
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            red = np.maximum(red, strokes((n, n), [(p + i * n, q + j * n, s + i * n, t + j * n, w) for p, q, s, t, w in lines]))
    save('tubules', mix(rgb, hexa('#a03a32'), .6 * gaussian_filter(red, .7, mode='wrap')))


def epididymis():
    """The coils of the one tube, seen through a clear skin: along it from the head (left) to the tail, round it from the side of the testis on."""
    import testis
    g, s, around = testis.epididymis()
    h, w = 512, 1536
    px = .05
    high, tone = threads((640, 1600), px, .42, 9, 5.5, 1.95, 8.0, 0)         # 32 by 80 mm
    u, v = (np.arange(w) + .5) / w, (np.arange(h) + .5) / h
    along, big = u * s[-1], np.interp(u * (len(s) - 1), np.arange(len(s)), around)
    at = np.stack([(v[:, None] - .5) * big[None] / px + 320, np.broadcast_to(along / px, (h, w))])
    high, tone = (map_coordinates(p, at, order=1, mode='wrap') for p in (high, tone))
    x, y = at[1] * px, at[0] * px
    soft = noise(x, y, 0 * x, 6, 11) * .6 + noise(x, y, 0 * x + 5, 2, 12) * .4
    tan, light, deep, film = hexa('#d59a80'), hexa('#f0c6aa'), hexa('#a35f4b'), hexa('#eac6b6')
    rgb = mix(mix(deep[None, None], tan, smooth(high, .10, .55)), light, .85 * smooth(high, .5, 1.0))
    rgb = rgb * (1 + .05 * tone)[..., None]
    rgb = mix(rgb, film, .30 + .30 * smooth(soft, -.3, .9))
    mm = s[-1] / w
    starts = [(q / mm, h * (.5 + .16 * np.sin(q)), .1 * np.cos(q * 2), 2.4, 150) for q in range(3, 74, 12)]
    red = gaussian_filter(strokes((h, w), tree((h, w), starts, 13, 95, 7, 1.0)), .8)
    save('epididymis', mix(rgb, hexa('#a8403a'), .42 * red.clip(0, 1)))


def sponge():
    """The cut across the columns: pale walls and blood spaces, tiny at the rim, wide in the middle; the comb between the two; round each deep artery a pale ring."""
    k = np.load(f'{HERE}/tmp/section.npz')
    h, w = 560, 1048
    low, high = k['at'][:2], k['at'][2:]
    x, y = np.meshgrid(low[0] + (np.arange(w) + .5) / w * (high[0] - low[0]), high[1] - (np.arange(h) + .5) / h * (high[1] - low[1]))
    inner = k['inner']
    deep = -map_coordinates(inner, np.stack([(y - low[1]) / (high[1] - low[1]) * (inner.shape[0] - 1), (x - low[0]) / (high[0] - low[0]) * (inner.shape[1] - 1)]), order=1, mode='nearest')
    bend = lambda s, m: .5 * m * noise(x, y, 0 * x + s, 1.3 * m, 40 + s)
    walls = []
    for m, seed in ((.34, 1), (.75, 2), (1.35, 3)):                          # three sizes of holes
        a, b = cells(x + bend(seed, m), y + bend(seed + 5, m), 0 * x + seed * 3.1, m, 50 + seed)
        walls.append((b - a) / m)
    t = deep + .5 * noise(x, y, 0 * x, 1.4, 60)
    one, two = smooth(t, .5, 1.5), smooth(t, 1.7, 3.1)
    gap = (walls[0] * (1 - one) + walls[1] * one) * (1 - two) + walls[2] * two
    hole = smooth(gap, .13, .34)
    size = (.34 * (1 - one) + .75 * one) * (1 - two) + 1.35 * two
    wall, blood, dark, rose = hexa('#d9b09c'), hexa('#7a2723'), hexa('#3b1010'), hexa('#b4685a')
    rgb = mix(wall[None, None], rose, .55 * smooth(noise(x, y, 0 * x, .5, 61), -.2, .9))
    rgb = mix(rgb, blood, hole)
    rgb = mix(rgb, dark, hole * smooth(gap * size, .10, .42) * .85)
    rgb = rgb * (1 + .10 * hole * noise(x, y, 0 * x, .25, 62))[..., None]
    rgb = mix(rgb, hexa('#e4cbb6'), smooth(-np.abs(x), -.5, -.25))            # beside the wall between them
    for c in k['arteries']:
        r = np.hypot(x - c[0], y - c[1])
        rgb = mix(rgb, hexa('#e0b39d'), smooth(-r, -1.25, -.8) * .92)
        rgb = mix(rgb, hexa('#c98a78'), smooth(-r, -.62, -.5))
    save('sponge', rgb)


def spongy():
    """From the color of the glans (left) to that of the spongy body, which are one body: no line shows where they meet."""
    save('spongy', np.repeat(mix(hexa('#a1605c')[None], hexa('#b87467'), smooth(np.linspace(0, 1, 256), .1, .9))[None], 8, 0))


def gland():
    """The outside of the prostate, unrolled round the urethra, the front in the middle: a thin fascia over red tissue, and in front the plate of
    muscle and fibers, darker red, with its own grain and no hard border. Every dot is painted by where it lies on the gland."""
    k = np.load(f'{HERE}/tmp/face.npz')
    h, w = 512, 1024
    near = cKDTree(k['round'] * [w, h]).query(np.stack(np.meshgrid(np.arange(w) + .5, h - .5 - np.arange(h)), -1))[1]
    soft = lambda f: gaussian_filter(f[near], (5, 5, 0)[:f.ndim + 1], mode=('nearest', 'wrap', 'nearest')[:f.ndim + 1])
    x, y, z = np.moveaxis(soft(k['place']), -1, 0)
    front = smooth(-soft(k['front_out']) + .5 * noise(x, y, z, 4, 61), -1.0, 1.4)
    rgb = mix(hexa('#b7665a')[None, None], hexa('#d0988a'), smooth(noise(x, y, z, 7, 62) + .5 * noise(x, y, z, 2.6, 63), -.8, .9))
    s = 15 * np.arctan2(x, -81 - y) + 2.0 * noise(x, y, z, 9, 64)            # bundles run up and down, and cross at low angles
    grainy = noise(s / .55, z / 5.5, 0 * z, 1, 65) + .7 * noise((s + .25 * z) / .3, z / 4, 0 * z, 1, 66)
    dark = mix(mix(hexa('#8f4238')[None, None], hexa('#b3685a'), smooth(grainy, .1, 1.1)), hexa('#6d2a25'), .7 * smooth(-grainy, .2, 1.2))
    save('gland', rgb * (1 - front[..., None]) + dark * front[..., None])


def prostate():
    """The cut face of the prostate on the midline: an almost even, fine sponge, its pores a little larger in the central zone, and in the front plate
    fibers without glands. The four tints are a code; on a real slice the zones look almost alike."""
    k = np.load(f'{HERE}/tmp/face.npz')
    low, high = k['at'][:2], k['at'][2:]
    h, w = 1000, 800
    y, z = np.meshgrid(low[0] + (np.arange(w) + .5) / w * (high[0] - low[0]), high[1] - (np.arange(h) + .5) / h * (high[1] - low[1]))
    spot = np.stack([(y - k['y'][0]) / (k['y'][1] - k['y'][0]), (z - k['z'][0]) / (k['z'][1] - k['z'][0])])
    get = lambda n: map_coordinates(k[n], spot, order=1, mode='nearest')
    whole, zones = get('whole'), {n: get(n) for n in ('outer', 'central', 'transition', 'front')}
    o, near = 0 * y, np.argmin(np.stack(list(zones.values())), 0)
    bend = lambda seed, size, much: much * noise(y, z, o, size, seed)
    r, a = np.hypot(y + 83.4, z - 797.2).clip(.5), np.arctan2(z - 797.2, y + 83.4)
    rgb = np.zeros((h, w, 3), np.float32)
    looks = {'outer': ('#c98c6f', '#a9654f', '#e6c0a6', .46), 'central': ('#d8ae78', '#b27f4b', '#efd6ab', .60), 'transition': ('#b98894', '#8c5b6a', '#dcbdc6', .40), 'front': ('#9a4d42', '#6f2c27', '#c38a7c', 0)}
    for i, (mid, dark, pale, wide) in enumerate(looks.values()):
        mid, dark, pale = hexa(mid), hexa(dark), hexa(pale)
        if wide:
            one, two = cells(y + bend(71, .9, .22), z + bend(72, .9, .22), o, wide, 73 + i)
            open_ = smooth(noise(y, z, o, 1.7, 78 + i) + .6 * noise(y, z, o, .6, 82 + i), -.7, .8)      # some spots are closer, some looser
            pore = (1 - smooth(one / wide, .16, .40)) * open_
            wall = 1 - smooth((two - one) / wide, .04, .26)
            c = mix(mid[None, None], pale, .38 * wall * (.4 + .6 * open_))
            c = mix(c, dark, .62 * pore)
            ray = noise(a * 7 + bend(86, 3, .5), np.log(r) * 1.1, o, 1, 87)  # the ducts gather toward the mound: only a hint of it
            c = mix(c, pale, .16 * smooth(ray, .35, .9) * smooth(r, 3, 8))
        else:                                                                # bundles of muscle and fibers, woven, mostly upright
            s = y + bend(90, 5, .9)
            woven = noise(s / .30, z / 3.4, o, 1, 91) + .8 * noise((s + .35 * z) / .22, z / 2.4, o, 1, 92) + .8 * noise((s - .30 * z) / .24, z / 2.6, o, 1, 93)
            c = mix(mix(mid[None, None], pale, .55 * smooth(woven, .2, 1.4)), dark, .6 * smooth(-woven, .2, 1.4))
        rgb = np.where((near == i)[..., None], c, rgb)
    border = np.partition(np.stack(list(zones.values())), 1, 0)
    rgb = mix(rgb, hexa('#e9d0bb'), .45 * smooth(-np.abs(border[0]), -.34, -.06) * (whole < -.3))      # a thin fibrous line between zones
    rgb = rgb * (1 + .10 * noise(y, z, o, 4, 94) + .07 * noise(y, z, o, 1.3, 95))[..., None]
    rgb = mix(rgb, hexa('#a9594b'), .6 * smooth(whole, -1.1, -.45) * (near != 3))      # the rim of muscle
    rgb = mix(rgb, hexa('#dcb5a2'), .6 * smooth(whole, -.30, -.10))
    save('prostate', rgb)


NEEDS = {'coat': 'testis', 'tubules': 'testis', 'epididymis': 'testis', 'sponge': 'penis', 'spongy': 'penis', 'gland': 'prostate', 'prostate': 'prostate'}


def stale(name):
    made, own = f'{HERE}/tmp/{name}.png', (f'{HERE}/paint.py', f'{HERE}/{NEEDS[name]}.py')
    return not os.path.exists(made) or os.path.getmtime(made) < max(map(os.path.getmtime, own))


if __name__ == '__main__':
    for name in sys.argv[1:] or [n for n in NEEDS if stale(n)]:
        globals()[name]()
        print('painted', name, flush=True)
