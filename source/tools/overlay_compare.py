#!/usr/bin/env python3
"""overlay_compare.py: lay an orthographic render of known scale over a reference plan or elevation.

The render comes from tools/bl_review.py (ortho_top/front/side.png, or a section), whose report.json
records the scale. Say how the drawing and the model line up in one of two ways:

 A. two matching points (the drawing may be at any scale, position and rotation)
      python3 tools/overlay_compare.py --ref drawing.png --report review/report.json --view front \\
          --ref-pts 300,560,540,360 --model-pts -3,0,3,5 --out out/arch_front
    --ref-pts    x1,y1,x2,y2  pixels in the drawing (y down)
    --model-pts  r1,u1,r2,u2  the same two points on the model, in metres in the view plane
                              (right, up: for the front view that is X, Z; top view X, Y; side view Y, Z)
    --render-pts x1,y1,x2,y2  alternative to --model-pts: pixels in the render
    --no-rotate               keep the drawing upright: use the two points for scale and position only

 B. a scale and an offset
      python3 tools/overlay_compare.py --ref drawing.png --report review/report.json --view front \\
          --ref-ppm 40 --ref-origin 420,560 --out out/arch_front
    --ref-ppm     drawing pixels per metre (measure the drawing's own scale bar)
    --ref-origin  x,y  the drawing pixel where the model's view-plane point (0, 0) sits

 Views: top, front, side, or section:top / section:front / section:side. Use the view that matches what the
 drawing shows: an outline seen from outside, or a cut at a stated plane (render that cut with bl_review).
 Without a report: --render file.png --render-ppm <px per m> --render-origin x,y (pixel of the view-plane (0,0)).
 That picture needs a transparent background and nothing but the model in it (no scale-bar strip).

Writes <out>_blend.png  the drawing with the render laid over it in blue
       <out>_edges.png  the drawing's lines in grey and the model's outline coloured by how far it is from
                        the nearest drawn line: green within tolerance, orange within 3x, red beyond.
                        Drawn lines that lie outside the model by more than the tolerance are purple:
                        parts the model lacks, or just the drawing's title, dimensions and scale bar.
       <out>.json       the transform and the distances, and prints them.
Tolerance: --tol-m metres (default 1 % of the larger side of the view, an arbitrary starting point).
Only the model's outline (silhouette and holes) is measured. Lines inside the outline are for the eye.
Needs Pillow, numpy, scipy.
"""
import argparse, cmath, json, math, os, sys
import numpy as np
from PIL import Image
from scipy import ndimage


def floats(text, n):
    vals = [float(v) for v in text.replace(';', ',').split(',')]
    if len(vals) != n:
        sys.exit(f'overlay_compare: expected {n} numbers, got "{text}"')
    return vals


def otsu(grey):
    hist = np.bincount(grey.ravel(), minlength=256).astype(float)
    total, w0, sum0, best, thr = hist.sum(), 0.0, 0.0, -1.0, 127
    sum_all = (hist * np.arange(256)).sum()
    for t in range(256):
        w0 += hist[t]
        sum0 += t * hist[t]
        w1 = total - w0
        if w0 == 0 or w1 == 0:
            continue
        between = w0 * w1 * (sum0 / w0 - (sum_all - sum0) / w1) ** 2
        if between > best:
            best, thr = between, t
    return thr


def reference_lines(ref_rgb, mode):
    """Boolean mask of the drawing's linework. 'ink': dark pixels of a line drawing. 'sobel': strong edges."""
    grey = np.asarray(ref_rgb.convert('L'))
    if mode == 'auto':
        mode = 'ink' if (grey > 200).mean() > 0.6 else 'sobel'
    if mode == 'ink':
        return grey < otsu(grey), mode
    g = ndimage.gaussian_filter(grey.astype(float), 1.0)
    mag = np.hypot(ndimage.sobel(g, axis=0), ndimage.sobel(g, axis=1))
    return mag > mag.mean() + 2 * mag.std(), mode


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ref', required=True)
    ap.add_argument('--out', required=True, help='output prefix')
    ap.add_argument('--report')
    ap.add_argument('--view', default='front')
    ap.add_argument('--render')
    ap.add_argument('--render-ppm', type=float)
    ap.add_argument('--render-origin')
    ap.add_argument('--ref-pts')
    ap.add_argument('--model-pts')
    ap.add_argument('--render-pts')
    ap.add_argument('--no-rotate', action='store_true')
    ap.add_argument('--ref-ppm', type=float)
    ap.add_argument('--ref-origin')
    ap.add_argument('--ref-lines', choices=['auto', 'ink', 'sobel'], default='auto')
    ap.add_argument('--tol-m', type=float)
    argv, joined = sys.argv[1:], []          # "--model-pts -3,0,3,5": argparse would take the -3,... for an option
    while argv:
        word = argv.pop(0)
        takes_numbers = word in ('--ref-pts', '--model-pts', '--render-pts', '--ref-origin', '--render-origin')
        joined.append(f'{word}={argv.pop(0)}' if takes_numbers and argv else word)
    a = ap.parse_args(joined)

    # ---- the render: picture, scale, and where the view-plane origin falls in it
    if a.report:
        with open(a.report, encoding='utf-8') as f:
            renders = json.load(f)['renders']
        group, _, name = a.view.rpartition(':')
        v = renders.get('sections' if group == 'section' else 'ortho', {}).get(name)
        if v is None:
            have = list(renders.get('ortho', {})) + ['section:' + k for k in renders.get('sections', {})]
            sys.exit(f'overlay_compare: the report has no view "{a.view}"; it has: {", ".join(have) or "none (--report-only?)"}')
        render = Image.open(os.path.join(os.path.dirname(os.path.abspath(a.report)), v['file'])).convert('RGBA')
        vw, vh = v['view_px']
        render = render.crop((0, 0, vw, vh))                       # drop the scale-bar strip
        ppm = v['px_per_m']
        origin = complex(vw / 2 - v['center_m'][0] * ppm, vh / 2 + v['center_m'][1] * ppm)
        axes = f"right = +{v['right_axis']}, up = +{v['up_axis']}"
    elif a.render and a.render_ppm and a.render_origin:
        render = Image.open(a.render).convert('RGBA')
        ppm, origin, axes = a.render_ppm, complex(*floats(a.render_origin, 2)), 'as given'
    else:
        sys.exit('overlay_compare: give --report and --view, or --render with --render-ppm and --render-origin')
    ref = Image.open(a.ref).convert('RGB')
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)

    def model_px(right, up):
        return origin + complex(right, -up) * ppm

    # ---- similarity transform, render pixel -> drawing pixel:  z_ref = s * z_render + t   (complex numbers)
    if a.ref_pts:
        q = floats(a.ref_pts, 4)
        q1, q2 = complex(q[0], q[1]), complex(q[2], q[3])
        if a.model_pts:
            m = floats(a.model_pts, 4)
            p1, p2 = model_px(m[0], m[1]), model_px(m[2], m[3])
        elif a.render_pts:
            r = floats(a.render_pts, 4)
            p1, p2 = complex(r[0], r[1]), complex(r[2], r[3])
        else:
            sys.exit('overlay_compare: --ref-pts needs --model-pts or --render-pts')
        s = (q2 - q1) / (p2 - p1)
        if a.no_rotate:
            s = complex(abs(s), 0)
            t = (q1 + q2) / 2 - s * (p1 + p2) / 2
        else:
            t = q1 - s * p1
        how = 'two points'
        if abs(q2 - q1) < 0.25 * max(ref.size):
            print('overlay_compare: WARNING the two points are close together; small picking errors will matter')
    elif a.ref_ppm and a.ref_origin:
        s = complex(a.ref_ppm / ppm, 0)
        t = complex(*floats(a.ref_origin, 2)) - s * origin
        how = 'scale and offset'
    else:
        sys.exit('overlay_compare: give --ref-pts with --model-pts/--render-pts, or --ref-ppm with --ref-origin')
    ref_ppm = abs(s) * ppm

    # ---- warp the render into the drawing's frame (PIL wants the inverse map: drawing pixel -> render pixel)
    inv = 1 / s
    c, d = inv.real, inv.imag
    coeffs = (c, -d, -c * t.real + d * t.imag, d, c, -d * t.real - c * t.imag)
    warped = render.transform(ref.size, Image.AFFINE, coeffs, resample=Image.BICUBIC)
    rgba = np.asarray(warped).astype(float)
    alpha = rgba[:, :, 3] / 255.0
    if alpha.min() > 0.99:
        sys.exit('overlay_compare: the render has no transparent background; use bl_review ortho renders')

    # ---- blend: drawing in grey, model in blue
    grey = np.asarray(ref.convert('L')).astype(float)
    lum = rgba[:, :, :3].mean(axis=2) / 255.0
    tint = np.stack([40 + 60 * lum, 120 + 90 * lum, 200 + 55 * lum], axis=2)
    k = (alpha * 0.55)[:, :, None]
    blend = np.repeat(grey[:, :, None], 3, axis=2) * (1 - k) + tint * k
    Image.fromarray(blend.clip(0, 255).astype(np.uint8)).save(a.out + '_blend.png')

    # ---- edge difference: distance from each pixel of the model outline to the nearest drawn line
    lines, line_mode = reference_lines(ref, a.ref_lines)
    mask = alpha > 0.5
    outline = mask & ~ndimage.binary_erosion(mask, iterations=1, border_value=1)
    if not outline.any():
        sys.exit('overlay_compare: the model does not land inside the drawing; check the points or the offset')
    dist_px = ndimage.distance_transform_edt(~lines)[outline]
    dist_m = dist_px / ref_ppm
    view_m = max(render.size) / ppm
    tol = a.tol_m if a.tol_m else 0.01 * view_m
    whole = (np.asarray(render)[:, :, 3] > 127).sum() * abs(s) ** 2      # model area if nothing fell off the drawing
    stray = lines & (ndimage.distance_transform_edt(~mask) > tol * ref_ppm)   # drawn, but well outside the model
    result = {
        'ref': os.path.abspath(a.ref), 'view': a.view if a.report else a.render, 'aligned_by': how, 'axes': axes,
        'ref_px_per_m': round(ref_ppm, 4), 'render_px_per_m': round(ppm, 4),
        'rotation_deg': round(math.degrees(cmath.phase(s)), 3),
        'model_origin_in_ref_px': [round((s * origin + t).real, 2), round((s * origin + t).imag, 2)],
        'ref_lines_mode': line_mode, 'tolerance_m': round(tol, 5),
        'model_area_inside_drawing_fraction': round(float(mask.sum() / max(whole, 1)), 3),
        'outline_pixels': int(outline.sum()),
        'outline_within_tolerance_fraction': round(float((dist_m <= tol).mean()), 4),
        'outline_distance_m': {k: round(float(np.percentile(dist_m, p)), 5) for k, p in
                               (('median', 50), ('p90', 90), ('p95', 95), ('max', 100))},
        'outline_distance_px': {k: round(float(np.percentile(dist_px, p)), 2) for k, p in
                                (('median', 50), ('p90', 90), ('p95', 95), ('max', 100))},
        'drawn_lines_outside_model_fraction': round(float(stray.sum() / max(lines.sum(), 1)), 4),
    }
    edges = np.full(ref.size[::-1] + (3,), 255, np.uint8)
    edges[lines] = (165, 170, 180)
    edges[stray] = (150, 60, 200)
    d_full = np.zeros(mask.shape)
    d_full[outline] = dist_m
    for colour, sel in (((0, 160, 60), outline & (d_full <= tol)), ((240, 140, 0), outline & (d_full > tol) & (d_full <= 3 * tol)),
                        ((220, 30, 30), outline & (d_full > 3 * tol))):
        edges[ndimage.binary_dilation(sel, iterations=1)] = colour
    Image.fromarray(edges).save(a.out + '_edges.png')
    with open(a.out + '.json', 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=1)
    print(json.dumps(result, indent=1))
    print(f"overlay_compare: {result['outline_within_tolerance_fraction'] * 100:.1f} % of the model outline lies within "
          f"{tol:g} m of a drawn line; median {result['outline_distance_m']['median']:g} m, p95 {result['outline_distance_m']['p95']:g} m")
    print(f"overlay_compare: {result['drawn_lines_outside_model_fraction'] * 100:.1f} % of the drawn line pixels lie outside the "
          f"model by more than that (purple): missing parts, or annotation")
    print(f'overlay_compare: wrote {a.out}_blend.png, {a.out}_edges.png, {a.out}.json')


if __name__ == '__main__':
    main()
