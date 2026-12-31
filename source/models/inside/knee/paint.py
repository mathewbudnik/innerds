"""Step 10: the pictures. Ramps first: a number at each point picks a color. Then the bones (wrapped round their axis), their cut ends, and the vessels of the
synovial membrane. Colors from research/inside/knee/look.md, section 5, made even brighter or paler only where the text of parts.py says so."""
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from bones import H, JOINT
from mesh import TMP, ease, mix, noise

rgb = lambda h: np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], float) / 255
save = lambda name, a: Image.fromarray((np.clip(a, 0, 1) * 255 + .5).astype(np.uint8)).save(f'{TMP}/{name}.png')
RAMPS = {
    'cartilage': [(0, '#d8c9b5'), (.22, '#dcd9cd'), (.6, '#dfe4df'), (1, '#dfe8e8')],
    'cruciate': [(0, '#d3a9a0'), (.30, '#dcc0b8'), (.55, '#e6d8d2'), (1, '#efe6df')],
    'tendon': [(0, '#dfc0af'), (.3, '#e3d0c2'), (.42, '#e2d8c7'), (.6, '#e9e2d3'), (.8, '#efe9dc'), (1, '#e9d8ba')],      # pink, cream, then bone
    'collateral': [(0, '#d2bfa4'), (.5, '#dfd0b8'), (1, '#ebe0cc')],
    'capsule': [(0, '#c8ab9b'), (.2, '#d1b8a9'), (.42, '#d8c6b8'), (.6, '#cdb9a5'), (.76, '#d9c9b6'), (.89, '#e8e1d2'), (1, '#e9d8ba')],      # then the retinacula, then tendon, then bone
    'link': [(0, '#e3d6c3'), (.5, '#e5d6ca'), (1, '#e9dcd5')],
    'fat': [(0, '#c98748'), (.25, '#dba656'), (.5, '#e9c26f'), (1, '#f6e2a4')],
    'artery': [(0, '#b8362f'), (.12, '#b8362f'), (.3, '#e2a294'), (.7, '#dc9486'), (.9, '#6e1d18'), (1, '#5a1512')],
    'vein': [(0, '#3c66a6'), (.12, '#3c66a6'), (.3, '#a9bcd8'), (.7, '#9fb3d2'), (.9, '#22355c'), (1, '#1b2b4c')],
    'superficial': [(0, '#a9ccd9'), (1, '#a9ccd9')], 'middle': [(0, '#cfe0dc'), (1, '#cfe0dc')], 'deep': [(0, '#e6dfc0'), (1, '#e6dfc0')],
    'calcified': [(0, '#5d3f73'), (.24, '#5d3f73'), (.34, '#b79cc0'), (1, '#c4abc4')],
    'plugbone': [(0, '#ecd3b6'), (.25, '#dfb996'), (.5, '#c58e6c'), (.55, '#b5583f'), (1, '#a8452f')]}


def ramp(stops):
    x = np.linspace(0, 1, 256)
    a = np.stack([np.interp(x, [s[0] for s in stops], [rgb(s[1])[k] for s in stops]) for k in range(3)], 1)
    return np.repeat(a[None], 8, 0)


def ring(w, h, around, high, over, seed):
    """Smooth noise on a picture that closes round: `around` x `high` mm."""
    t = (np.arange(w) + .5) / w * 2 * np.pi
    z = (np.arange(h) + .5) / h * high
    r = around / 2 / np.pi
    p = np.stack(np.broadcast_arrays(r * np.cos(t)[None], r * np.sin(t)[None], z[:, None]), -1)
    return noise(p.reshape(-1, 3), over, seed).reshape(h, w)


def bone(name, top, high, joint, holes, notch=None):
    """`joint` and `holes` tell for a height how spongy the bone is there, and how many pin holes it has."""
    w, h = 1536, 768
    z = top - (np.arange(h) + .5) / h * high
    near = joint(z)[:, None]                                                 # 1 where the bone is spongy under a thin shell, 0 on the shaft
    a = mix(rgb('#ecdfc4'), rgb('#e8d4b4'), near[..., None])
    a = mix(a, rgb('#e2caa8'), (.26 * ring(w, h, 200, high, 14, 1) + .20 * ring(w, h, 200, high, 4, 2)).clip(0, 1)[..., None])
    rng = np.random.default_rng(3)
    dark, lit = np.zeros((h, w)), np.zeros((h, w))
    many = holes(z)
    n = 6500
    x, y = rng.integers(0, w, n), rng.integers(0, h, n)
    keep = rng.random(n) < .5 * many[y] * ease(ring(w, h, 200, high, 11, 6), -.5, .6)[y, x]
    if notch is not None:
        keep &= ~((abs(x / w - .5) < .13) & (z[y] < notch))                  # there the picture is drawn out, and a hole would be a dash
    for i, j, s in zip(x[keep], y[keep], rng.gamma(2.6, .24, n)[keep].clip(.4, 1.6)):      # pin holes for vessels, 0.1 to 0.5 mm wide
        k = int(np.ceil(s * 2)) + 2
        yy, xx = np.mgrid[-k:k + 1, -k:k + 1]
        rows, cols = np.clip(j + yy, 0, h - 1), (i + xx) % w
        dark[rows, cols] = np.maximum(dark[rows, cols], 1 - ease(np.hypot(xx, yy), s * .6, s * 1.4))
        lit[rows, cols] = np.maximum(lit[rows, cols], 1 - ease(np.hypot(xx, yy - 1.1), s, s * 1.7))      # the light catches its lower lip
    a = mix(a, rgb('#fbf3e4'), .45 * lit[..., None])
    save(name, mix(a, rgb('#5d3324'), .85 * dark[..., None]))


def meniscus():
    """Wrapped round the wedge (across: one turn, the outer wall in the middle) and drawn along the C (down: horn to horn). Cream all over; fine vessels come in
    through the wall and end in the outer fifth, most of them at the horns (references/meniscus-vessels-orellana2024)."""
    w, h, across, along = 768, 1536, 30., 15.                                # points to a mm at the wall, and along the C
    t = np.abs((np.arange(w) + .5) / w - .5) * 2                             # 0 at the wall, 1 at the inner edge
    a = np.stack([np.interp(t, [0, .3, .5, .8, 1], [rgb(c)[k] for c in ('#e4d3bf', '#e6d8c4', '#e8dfcd', '#e8dfcd', '#dedacd')]) for k in range(3)], 1)
    a = np.repeat(a[None], h, 0)
    s = (np.arange(h) + .5) / h
    horn = 1 - ease(np.minimum(s, 1 - s), .10, .34)
    rng = np.random.default_rng(21)
    ink = np.zeros((h, w))
    def stroke(x, y, a, r, left):
        while left > 0 and r > .02:
            u = abs(x / across / (w / across / 2))                           # share of half a turn away from the wall
            fade = 1 - ease(u, .24, .46)
            if fade <= 0:
                return
            i, j = x + w / 2, y
            kx, ky = int(r * across) + 2, int(r * along) + 2
            yy, xx = np.mgrid[-ky:ky + 1, -kx:kx + 1]
            d = 1 - ease(np.hypot((xx + round(i) - i) / across, (yy + round(j) - j) / along) / r, .55, 1.25)
            ok = (round(j) + yy >= 0) & (round(j) + yy < h)
            jj, ii = (round(j) + yy)[ok], ((round(i) + xx) % w)[ok]
            ink[jj, ii] = np.maximum(ink[jj, ii], d[ok] * fade)
            a += rng.normal(0, .22)
            x += np.cos(a) * .08 * across; y += np.sin(a) * .08 * along
            left -= .08; r *= .992
            if rng.random() < .045:
                stroke(x, y, a + rng.choice([-1, 1]) * rng.uniform(.5, 1.2), r * .72, left * rng.uniform(.4, .9))
    for _ in range(330):
        y = rng.uniform(0, h)
        if rng.random() < .16 + .84 * horn[int(y)]:
            stroke(rng.uniform(-70, 70), y, rng.choice([0, np.pi]) + rng.normal(0, .7), rng.uniform(.05, .10), rng.uniform(2, 6))
    p = np.stack(np.broadcast_arrays(0., s[:, None] * 100, t[None] * 12), -1)
    blush = (1 - ease(t, .22, .45))[None] * (.04 + .09 * horn[:, None]) * (.6 + .6 * noise(p.reshape(-1, 3), 5, 2).reshape(h, w)).clip(0, 1.2)
    a = mix(a, rgb('#cf9488'), blush[..., None])
    save('meniscus', mix(a, rgb('#b0544c'), .72 * ink[..., None]))


def main():
    for k, s in RAMPS.items():
        save(k, ramp(s))
    films = ramp(RAMPS['fat'])[:1]                                           # up the picture the fat goes under thin pink-white films
    save('fat', np.concatenate([mix(films, rgb('#edd0be'), .62 * k) for k in np.linspace(1, 0, 32)]))
    bone('femur', 472, 112, lambda z: 1 - ease(z, 405, 440), lambda z: .05 + .95 * (1 - ease(z, 392, 418)), 404)
    bone('tibia', 372, 100, lambda z: ease(z, 325, 350), lambda z: .02 + .98 * ease(z, 338, 356) * (1 - ease(z, 362, 365)))
    meniscus()

    # ---- cut ends: a pale rim of dense bone, then sponge full of marrow
    Z = np.load(f'{TMP}/bones.npz')
    w = h = 700
    x, y = np.meshgrid(-125 + (np.arange(w) + .5) / w * 90, -125 + (np.arange(h) + .5) / h * 90)
    sheets = []
    for names, z in ((['femur'], 471.5), (['tibia', 'fibula'], 272.5)):
        p = np.stack([x, y, 0 * x + z], -1).reshape(-1, 3)
        d = np.min([JOINT.at(Z[n].astype(np.float32), p) for n in names], 0).reshape(h, w)
        shell = 4.0 if z > 400 else 3.4
        deep = ease(-d, shell - .7, shell + .5)
        q = np.random.default_rng(8).uniform(-125, -35, (9000, 2))
        k = cKDTree(q).query(p[:, :2] + .35 * np.stack([noise(p, 2.2, 5), noise(p, 2.2, 6)], 1), 2)[0]
        bar = 1 - ease(k[:, 1] - k[:, 0], .06, .30).reshape(h, w)
        bar = bar * ease(noise(p, 2.4, 9).reshape(h, w) + 1.1 * (1 - ease(-d, shell, shell + 5)), -.1, .6)
        marrow = mix(rgb('#d9a458'), rgb('#b8583a'), (.35 + .45 * noise(p, 4, 7).reshape(h, w)).clip(0, 1)[..., None])
        rim = rgb('#f0dfc6') * (1 + .03 * noise(p, 1.0, 3).reshape(h, w))[..., None]
        a = mix(rim, mix(marrow, rgb('#ead0ad'), .9 * bar[..., None]), deep[..., None])
        sheets.append(a)
    save('cut', np.concatenate(sheets, 1))

    # ---- vessels of the synovial membrane, on white: only what is drawn shows (tissue.js, clear)
    w, h = 2048, 512                                                         # 250 mm round, 90 mm high
    rng = np.random.default_rng(12)
    ink = np.zeros((h, w))
    def stroke(x, y, a, wide, left):
        pts = []
        while left > 0:
            pts.append((x, y, wide))
            a += rng.normal(0, .16)
            x += np.cos(a) * 1.5; y += np.sin(a) * 1.5
            left -= 1.5
            wide *= .9965
            if wide > .55 and rng.random() < .028:
                stroke(x, y, a + rng.choice([-1, 1]) * rng.uniform(.5, 1.1), wide * rng.uniform(.5, .75), left * rng.uniform(.5, .9))
            if not -20 < y < h + 20:
                break
        for x, y, r in pts:
            k = int(np.ceil(r)) + 2
            i, j = int(round(x)), int(round(y))
            yy, xx = np.mgrid[-k:k + 1, -k:k + 1]
            d = 1 - ease(np.hypot(xx + i - x, yy + j - y), r - .4, r + .7)
            ok = (j + yy >= 0) & (j + yy < h)
            jj, ii = (j + yy)[ok], ((i + xx) % w)[ok]
            ink[jj, ii] = np.maximum(ink[jj, ii], d[ok] * min(1, .35 + r * .35))
    for i in range(30):
        up = i % 2
        stroke(rng.uniform(0, w), h * (.93 if up else .22), -np.pi / 2 + rng.normal(0, .5) if up else np.pi / 2 + rng.normal(0, .5), rng.uniform(1.1, 2.3), rng.uniform(250, 520))
    blush = ease(ring(w, h, 250, 90, 16, 3), -.2, 1.1) * .34
    a = 1 - (1 - rgb('#c26d63')) * blush[..., None]
    save('synovial', mix(a, rgb('#8d2f36'), .85 * ink[..., None]))


if __name__ == '__main__':
    main()
