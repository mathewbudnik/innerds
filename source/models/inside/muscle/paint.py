"""Pictures for the muscle page, all drawn by rule: stripes of the rods, cut ends of the myofibrils, beads of the thin filaments, the film of the sheath with its hair-thin vessels.
Order of lightness on the stripes as in the electron picture (look.md): light band lightest, dark band darker with a paler middle, Z line darkest. Colors: our code."""
from common import *
from PIL import Image, ImageDraw, ImageFilter

rgb = lambda s: np.array([int(s[i:i + 2], 16) for i in (1, 3, 5)], float)
LIGHT, DARK, MIDDLE, ZLINE, MLINE = map(rgb, ('#e9bfa9', '#94392f', '#b8604f', '#35120f', '#7a2c26'))
rng = np.random.default_rng(1)


def wave(n, count, seed):
    """Smooth noise along a closed line of n steps, about -1 to 1."""
    f = np.fft.rfftfreq(n, 1 / n)
    r = np.random.default_rng(seed)
    a = np.fft.irfft((r.normal(size=len(f)) + 1j * r.normal(size=len(f))) * np.exp(-(f / count) ** 2) * (f > 0), n)
    return a / a.std() * .5


def cloth(w, h, cu, cv, seed):
    """Smooth noise over a tile that repeats both ways, cu waves across and cv along."""
    r = np.random.default_rng(seed)
    fu, fv = np.fft.fftfreq(w, 1 / w), np.fft.fftfreq(h, 1 / h)
    a = np.fft.ifft2(np.fft.fft2(r.normal(size=(h, w))) * np.exp(-(fu[None] / cu) ** 2 - (fv[:, None] / cv) ** 2)).real
    return a / a.std() * .5


def stripes(w, h, periods, threads, seed, step, sharp=.035):
    """Stripes of sarcomeres stacked up: rows run along the fiber, v 0 is a Z line. `step`: micrometers by which the threads are out of line with each other."""
    out = np.zeros((h, w, 3))
    u = np.arange(w)
    offs = [step * (.7 * wave(w, threads / 3, seed + p) + .5 * wave(w, threads * 1.2, seed + 50 + p)) for p in range(periods)]
    for p in range(periods):
        a, b = p * h // periods, (p + 1) * h // periods
        v = ((np.arange(a, b) + .5 - a) / (b - a))[:, None]
        off = mix(offs[p], offs[(p + 1) % periods], v)
        d = 1.79 - np.abs((v * 3.58 + off) % 3.58 - 1.79)                   # micrometers from the nearest Z line
        dz = 1.79 - np.abs((v * 3.58 + off * .22) % 3.58 - 1.79)            # the Z line itself is a straight, even bar
        s = sharp
        c = LIGHT * np.ones((b - a, w, 1))
        c = mix(c, DARK, ease(d, .96 - s, .96 + s)[..., None])
        c = mix(c, MIDDLE, ease(d, 1.30 - 2.5 * s, 1.30 + 2.5 * s)[..., None] * .8)
        c = mix(c, MLINE, ease(d, 1.79 - .045 - s * .5, 1.79 - .045 + s * .5)[..., None] * .75)
        c = mix(c, ZLINE, (1 - ease(dz, .0475 - s * .4, .0475 + s * .8))[..., None])
        out[a:b] = c
    lines = .5 + .5 * np.cos(2 * np.pi * (u / w * threads + .35 * wave(w, threads / 3, seed + 9)))
    grain = (lines[None] - .5) * (1 + .6 * cloth(w, h, threads / 3, periods * 3, seed + 3)) + .55 * cloth(w, h, threads, periods * 2.0, seed + 4)
    return Image.fromarray(np.clip(out * (1 + .13 * grain)[..., None], 0, 255).astype(np.uint8)[::-1])


stripes(1024, 1536, 1, 37, 3, .045).resize((512, 768), Image.LANCZOS).save(f'{TMP}/rod.png')
stripes(512, 1024, 4, 14, 7, .09, .06).resize((256, 512), Image.LANCZOS).save(f'{TMP}/stripes.png')

# cut end of a myofibril: thick filaments in triangles, a thin one in the middle of each triangle
w, h = 5, 3                                                                 # so many steps of 42.4 nm, so many double rows
W, H = 1000, int(1000 * h * np.sqrt(3) / w)
y, x = np.mgrid[0:H, 0:W] / (W / w)
ground = np.array([rgb('#b5604f')]) * np.ones((H, W, 1))
best, tiny = np.full((H, W), 9.), np.full((H, W), 9.)
for i in range(-1, w + 2):
    for j in range(-1, 2 * h + 2):
        cx, cy = i + .5 * (j % 2), j * np.sqrt(3) / 2
        jit = np.random.default_rng((i % w) * 31 + (j % (2 * h))).normal(0, .045, 2)
        best = np.minimum(best, np.hypot(x - cx - jit[0], y - cy - jit[1]))
        for s in (1, -1):
            tiny = np.minimum(tiny, np.hypot(x - cx - jit[1] * .7, y - cy - s / np.sqrt(3) - jit[0] * .7))
c = mix(ground, rgb('#7a231d'), (1 - ease(best, .17, .23))[..., None])
c = mix(c, rgb('#e2ab98'), (np.exp(-((best - .25) / .045) ** 2) * .35)[..., None])
c = mix(c, rgb('#dfe7ee'), (1 - ease(tiny, .075, .12))[..., None])
Image.fromarray(np.clip(c * (1 + .05 * cloth(W, H, 9, 9, 5))[..., None], 0, 255).astype(np.uint8)).resize((512, int(512 * H / W)), Image.LANCZOS).save(f'{TMP}/rodend.png')

# beads: two strings wound about each other, a thread in each groove; u once round, v half a turn
W, H = 512, 512
v, u = np.mgrid[0:H, 0:W] / np.array([H, W])[:, None, None]
c, high = np.array(rgb('#6f8aa3')) * np.ones((H, W, 1)), np.zeros((H, W))
N = 3                                                                       # beads of a string to half a turn
for s in range(2):
    for k in range(-1, N + 1):
        for wrap in (-1, 0, 1, 2):
            v0 = (k + .5 * s + .5) / N
            u0 = (v0 + s) / 2 + wrap
            d = np.hypot((u - u0) / .235, (v - v0) / (.60 / N))
            high = np.maximum(high, np.sqrt(np.maximum(1 - d ** 2, 0)))
c = mix(rgb('#58748f'), rgb('#c6d8e6'), (high ** .8)[..., None])
g = np.abs((u - v / 2) % .5 - .25)                                          # the thread runs in the groove between the strings
c = mix(c, rgb('#7d8fb8'), (np.exp(-((g - .0) / .028) ** 2) * .85 * (high < .75))[..., None])
Image.fromarray(np.clip(c, 0, 255).astype(np.uint8)[::-1]).resize((256, 256), Image.LANCZOS).save(f'{TMP}/beads.png')

# film: white is clear; hair-thin vessels that branch, all in one dark red, thinner and fainter toward their ends. Soft enough for the JPEG, which keeps color at half the sharpness of light:
# the page takes them off the white and stretches the hue, so what is wrong there would show as violet or gray
W, H = 2048, 4096                                                           # 60 by 120 mm
ink = Image.new('L', (W, H), 0)
d = ImageDraw.Draw(ink)
r = np.random.default_rng(6)


def twig(x, y, a, width, strong, long_, depth):
    n = int(long_ / 14)
    bend = r.normal(0, .02)
    for i in range(n):
        a += bend + r.normal(0, .09)
        bend = .9 * bend + r.normal(0, .012)
        t = 1 - i / n
        q = x + 14 * np.cos(a), y + 14 * np.sin(a)
        for ox in (-W, 0, W):
            for oy in (-H, 0, H):
                d.line([(x + ox, y + oy), (q[0] + ox, q[1] + oy)], fill=int(255 * strong * min(1, 1.9 * t)), width=max(2, int(round(width * (.45 + .55 * t)))))
        x, y = q
        if depth and i > 2 and r.random() < .055:
            twig(x, y, a + r.choice([-1, 1]) * r.uniform(.35, .9), width * .7, strong * min(1, 1.9 * t) * .9, long_ * r.uniform(.3, .6), depth - 1)


for k in range(9):
    twig(r.uniform(0, W), r.uniform(0, H), r.choice([1, -1]) * np.pi / 2 + r.normal(0, .35), r.uniform(6.5, 9), r.uniform(.45, .75), r.uniform(1300, 2700), 2)
ink = np.asarray(ink.filter(ImageFilter.GaussianBlur(2.8)), float)[..., None] / 255
im = Image.fromarray((255 * (1 - ink * (1 - rgb('#8c1616') / 255))).round().astype(np.uint8))
im.resize((1024, 2048), Image.LANCZOS).save(f'{TMP}/film.png')
for n in ('rod', 'stripes', 'rodend', 'beads', 'film'):
    print(n, Image.open(f'{TMP}/{n}.png').size, os.path.getsize(f'{TMP}/{n}.png') // 1000, 'kB')
