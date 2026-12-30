"""Step 3: the body of the gland as a block of distances: BodyParts3D's outline, its tail thickened, bowel and vessels pressed into it as grooves, and the
surface along which its front lifts off. Writes tmp/block.npz."""
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from lines import load
from mesh import TMP, Box, ease, far, fill, least, soft, unit
from source import shape

H = .5
PRESSED = {'mesenteric vein': .7, 'portal': .7, 'splenic vein': .55, 'splenic vein 2': .5, 'splenic vein 3': .5, 'inferior mesenteric vein': .5, 'mesenteric artery': .7, 'celiac': .6, 'splenic artery': .55, 'splenic artery 2': .5, 'splenic artery 3': .5,
           'hepatic artery': .5, 'gastroduodenal artery': .5, 'bile duct': .35, 'front arch': .3, 'back arch': .3, 'front vein': .3, 'back vein': .3, 'dorsal artery': .3}   # what lies in a groove, and with how much room

OPENED = ('front arch', 'back arch', 'front vein', 'back vein', 'splenic artery', 'gastroduodenal artery', 'dorsal artery')


def tube_field(box, p, r, reach=9.):
    """Distance to a round tube, right within `reach` mm of it."""
    out = np.full(box.n, reach, np.float32)
    n = box.n
    for a in range(0, len(p), 12):
        q, s = p[a:a + 13], r[a:a + 13]
        lo = np.maximum(np.floor((q.min(0) - s.max() - reach - box.lo) / box.h).astype(int), 0)
        hi = np.minimum(np.ceil((q.max(0) + s.max() + reach - box.lo) / box.h).astype(int) + 1, n)
        if (hi <= lo).any():
            continue
        g = np.stack(np.meshgrid(*[box.lo[k] + box.h * np.arange(lo[k], hi[k]) for k in range(3)], indexing='ij'), -1)
        d = np.full(g.shape[:3], 99.)
        for i in range(len(q) - 1):
            e = q[i + 1] - q[i]
            t = np.clip(((g - q[i]) @ e) / max(e @ e, 1e-9), 0, 1)
            d = np.minimum(d, np.linalg.norm(g - q[i] - t[..., None] * e, axis=-1) - (s[i] + t * (s[i + 1] - s[i])))
        w = tuple(slice(x, y) for x, y in zip(lo, hi))
        out[w] = np.minimum(out[w], d)
    return out


def bowel_field(box, B, grow=0.):
    """Distance to the outside of the duodenum."""
    n = B['R'].shape[1]
    a = np.arange(n) / n * 2 * np.pi
    tree = cKDTree(B['c'])
    p = box.points().reshape(-1, 3)
    d, i = tree.query(p, distance_upper_bound=24)
    ok = np.isfinite(d)
    out = np.full(len(p), 12., np.float32)
    v = p[ok] - B['c'][i[ok]]
    ang = np.arctan2((v * B['w'][i[ok]]).sum(1), (v * B['u'][i[ok]]).sum(1)) / (2 * np.pi) * n % n
    r = B['R'][i[ok], np.floor(ang).astype(int) % n]
    past = np.where((i[ok] == 0) | (i[ok] == len(B['c']) - 1), np.abs((v * B['t'][i[ok]]).sum(1)) - .5, -9)
    out[ok] = np.maximum(d[ok] - r - grow, past)
    return out.reshape(box.n)


def behind(x):
    """How far back the neck reaches: it is thinned from behind."""
    return -131.2 + 60 * (1 - ease(x, -34, -10)) + 80 * ease(x, 0, 30)


def outline():
    """The gland before anything is pressed into it but the bowel: BodyParts3D's outline, its tail thickened, its neck thinned from behind."""
    v, f = shape('FJ1895')
    b = Box(v.min(0) - 5, v.max(0) + 5, H)
    inside = fill(b, v, f)
    d, d0 = soft(inside, 1.0, H), far(inside, H)
    d = np.where(np.abs(d0) < 2.2, d, d0)
    x, y, z = b.grid()
    d = d - 2.4 * ease(x, 42, 58) * 1.0                                       # the tail: 15 to 18 mm front to back, as measured
    return b, nd.gaussian_filter(d, 1.0)


def body():
    """The same as a surface for vessels to lie on (lines.py)."""
    b, d = outline()
    x, y, z = b.grid()
    g = nd.gaussian_filter(bowel_field(b, np.load(f'{TMP}/bowel_line.npz')), 1.6)
    d = -least(-d, g - .45, 1.2)
    d = -least(-d, -(y - behind(x)) + 0 * z, 2.5)
    return b, nd.gaussian_filter(d, .8)


def open_out(b, d, p, r, room, high=5.):
    """A groove is open to the outside: nothing of the gland lies over the vessel in it."""
    n = unit(b.slope(nd.gaussian_filter(d, 3.), p, 1.))
    for up in np.arange(1., high, 1.):
        d = -least(-d, tube_field(b, p + n * up, r, 5.) - room, .6)
    return d


def main():
    L, _ = load()
    B = np.load(f'{TMP}/bowel_line.npz')
    b, d = outline()
    x, y, z = b.grid()
    for k in ('pancreatic duct', 'accessory duct'):                          # flesh all round the ducts, where the head is thinner than they lie deep
        p, r, _ = L[k]
        d = least(d, tube_field(b, p, r) - 2.4, 2.)
    g = bowel_field(b, B)
    g = nd.gaussian_filter(g, 1.6)
    d = -least(-d, g - .45, 1.2)
    whole = d.copy()
    for k, room in PRESSED.items():
        p, r, _ = L[k]
        some = np.ones(len(p), bool)
        t = tube_field(b, p, r)
        d = -least(-d, t - room, 1.6 if r.max() > 1.5 else .6)
        if k in OPENED:
            m = b.at(whole, p) > -2 * r - .5                                  # but not where it runs deep inside
            for run_ in np.split(np.arange(len(p)), np.flatnonzero(np.diff(m.astype(int))) + 1):
                if m[run_[0]] and len(run_) > 3:
                    d = open_out(b, d, p[run_], r[run_], room)
    # the neck, thinned from behind
    d = -least(-d, -(y - behind(x)) + 0 * z, 2.5)
    d = nd.gaussian_filter(d, .8)
    # what is thinner than 1.6 mm goes: flaps and threads that the grooves left over
    core = nd.distance_transform_edt(d < 0, sampling=H) > .8 + H / 2
    left = nd.distance_transform_edt(~core, sampling=H) - .8 - H / 2
    thin_ = (d < 0) & (left > .35)
    print('thin flaps taken off, cm3', round(thin_.sum() * H ** 3 / 1000, 2))
    d = nd.gaussian_filter(np.where(thin_, np.minimum(left, .6), d), .6)
    lab, n = nd.label(d < 0)
    size = nd.sum(np.ones_like(lab), lab, np.arange(1, n + 1)) * H ** 3 / 1000
    big = np.flatnonzero(size > .5) + 1
    d = np.where((lab > 0) & ~np.isin(lab, big), .5, d).astype(np.float32)
    print('pieces, cm3', size[size > .02].round(2), 'whole', size[big - 1].sum().round(1))
    # where the front lifts off: a height (y) over the plane seen from the front
    X, Z = np.meshgrid(x.ravel(), z.ravel(), indexing='ij')
    shade = (d < 0).any(1)
    low = .68 * (X + 25) - .74 * (Z - 1017) > -1.5                           # the uncinate process keeps its front
    shade &= ~(low & (Z < 1030))
    inside = nd.distance_transform_edt(shade, sampling=H)
    main, mr, _ = L['pancreatic duct']
    acc, ar, _ = L['accessory duct']
    ducts, r = np.concatenate([main[6:], acc[6:]]), np.concatenate([mr[6:], ar[6:]])
    q = np.stack([X.ravel(), Z.ravel()], 1)
    dd, i = cKDTree(ducts[:, [0, 2]]).query(q, k=24)
    w = np.exp(-((dd - dd[:, :1]) / 1.6) ** 2)
    depth = ((ducts[i, 1] + .35 * r[i]) * w).sum(1) / w.sum(1)
    depth = nd.gaussian_filter(depth.reshape(X.shape), 1.2 / H)
    for p in (main[0], acc[0]):
        inside = inside + 6 * np.exp(-((X - p[0]) ** 2 + (Z - p[2]) ** 2) / 5.5 ** 2)
    inside = nd.gaussian_filter(inside, .8 / H)
    sheet = depth - 2.3 * np.logaddexp(0, (6.2 - inside) * 2.2) / 2.2 - .05 * np.maximum(dd[:, 0].reshape(X.shape) - 3, 0) ** 1.2
    np.savez(f'{TMP}/block.npz', lo=b.lo, h=H, d=d, sheet=sheet.astype(np.float32))


if __name__ == '__main__':
    main()
