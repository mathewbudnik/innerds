#!/usr/bin/env python3
"""contact_sheet.py: one labelled contact sheet from a tools/bl_review.py output folder.

  python3 tools/contact_sheet.py <review_dir> [--out <png>] [--thumb 256] [--only beauty,clay,wire,uv,ortho]

Rows are the passes (beauty, clay, wire, uv) and columns the turntable angles, so the same view lines up
vertically across passes. Under them come the orthographic views with their scale bars, then the headline
numbers from report.json. The same numbers are printed to the terminal.
Default output: <review_dir>/contact_sheet.png. Needs Pillow (system python3 has it).
"""
import argparse, json, os, sys, textwrap
from PIL import Image, ImageDraw, ImageFont

STAGE, CARD, TEXT, DIM, ACCENT, BAD = (21, 23, 26), (44, 47, 52), (228, 228, 228), (150, 154, 160), (255, 176, 46), (255, 110, 96)
PASS_TITLES = {
    'beauty': 'BEAUTY: the scene\'s own materials and lighting',
    'clay': 'CLAY: one grey material, neutral light (form only; normal maps and textures do not show)',
    'wire': 'WIRE over clay: the triangulated mesh as rendered and exported, not Edit Mode quads. RED = back of a face',
    'uv': 'UV CHECKER: each object\'s own UVs (one flat colour = no UV map)',
}
FONTS = ['/System/Library/Fonts/Supplemental/Arial.ttf', '/System/Library/Fonts/Helvetica.ttc',
         '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 'C:/Windows/Fonts/arial.ttf']


def font(size):
    for path in FONTS:
        if os.path.isfile(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size)


def names(lst, limit=6):
    return ', '.join(lst[:limit]) + (f' (+{len(lst) - limit} more)' if len(lst) > limit else '')


def headline(report):
    """The numbers an auditor reads first. Returns (lines, lines_that_are_problems)."""
    t, bb, lit = report['totals'], report['bbox_m'], report['lighting']
    r = report.get('renders', {})
    lines, bad = [], set()

    def add(text, problem=False):
        if problem:
            bad.add(len(lines))
        lines.append(text)

    if report.get('label'):
        add(report['label'])
    add(f"File: {os.path.basename(report['blend_file']) or '(unsaved)'}   Blender {report['blender']}   written {report['written']}"
        + (f"   {r['engine']} {r['samples']} samples, {r['resolution_px']} px" if r else '')
        + (f", {r['device']}" if r and r['device'] != 'n/a' else ''))
    add(f"Size of framed objects (X x Y x Z): {bb['size'][0]:g} x {bb['size'][1]:g} x {bb['size'][2]:g} m"
        f"   (1 Blender unit = {report['units']['metres_per_blender_unit_used']:g} m)")
    add(f"Objects: {t['objects']}" + (f" (+{len(t['excluded_objects'])} excluded: {names(t['excluded_objects'], 4)})" if t['excluded_objects'] else '')
        + f"   Triangles: {t['triangles']:,}"
        + (f" (+{t['instanced_triangles']:,} drawn by {t['instances']:,} instances)" if t.get('instances') else '')
        + f"   Vertices: {t['vertices']:,}   N-gons: {t['ngons']:,}")
    big = t['largest_texture_px']
    add(f"Materials: {t['materials']}   Textures: {t['textures']}" + (f" (largest {big[0]} x {big[1]} px)" if big else ''))
    dens = sorted((d['px_per_m'], o['name']) for o in report['objects'] if not o['excluded'] for d in o.get('texel_density', []))
    if dens:
        add(f"Texel density: {dens[0][0]:g} px/m ({dens[0][1]}) to {dens[-1][0]:g} px/m ({dens[-1][1]})",
            dens[-1][0] > 4 * dens[0][0])
    stretched = [f"{o['name']} x{o['uv']['stretch_p95_over_p05']:g}" for o in report['objects']
                 if not o['excluded'] and o.get('uv') and o['uv'].get('stretch_p95_over_p05', 1) > 2]
    if stretched:
        add(f"Uneven UV scale within one object (p95/p05 > 2): {names(stretched)}", True)
    for label, key in (('Objects without material', 'objects_without_material'), ('Objects without UVs', 'objects_without_uv'),
                       ('Missing texture files', 'missing_textures'), ('Textures with no SOURCE.json beside them', 'textures_without_source_json')):
        add(f"{label}: {len(t[key])}" + (f"  [{names(t[key])}]" if t[key] else ''), bool(t[key]))
    if t.get('textures_with_no_file_path'):
        add(f"Textures packed in the file with no path, so their source cannot be checked here: "
            f"{len(t['textures_with_no_file_path'])}  [{names(t['textures_with_no_file_path'])}]")
    add(f"Non-manifold edges: {t['non_manifold_edges']:,}" + (f"  [{names(t['objects_with_non_manifold_edges'])}]" if t['non_manifold_edges'] else ''),
        t['non_manifold_edges'] > 0)
    add(f"Inward-facing or buried faces (ray test, closed meshes): {t['inward_faces']:,}"
        + (f"  [{names(t['objects_with_inward_faces'])}]" if t['inward_faces'] else ''), t['inward_faces'] > 0)
    if t['inward_faces_on_open_meshes']:
        add(f"Ray test on open meshes, not reliable, look for red in the wire row: {t['inward_faces_on_open_meshes']:,}"
            f"  [{names(t['open_meshes_with_inward_faces'])}]")
    cm = lit.get('colour_management_as_saved')
    add(f"Lighting: {len(lit['scene_lights'])} scene light(s), world light level {lit['world_light_level']:g}; "
        f"neutral rig added to beauty: {'YES (scene had no lighting)' if lit['neutral_rig_added_to_beauty'] else 'no'}"
        + (f"; view transform {cm['view_transform']}, look {cm['look']}, exposure {cm['exposure']:g}" if cm else ''))
    if report.get('parts'):
        add(f"Parts (\"part\" property, as in manifest.json): {len(report['parts'])}  [{names(sorted(report['parts']))}]"
            + (f"   In no part, so drawn but not tappable: {len(t['objects_without_part'])}  [{names(t['objects_without_part'])}]"
               if t['objects_without_part'] else ''))
    else:
        add('Parts: no object carries a "part" property (the web kit matches parts by it, or by node names)')
    nm = report['naming']
    if nm['default_names'] or nm['numeric_suffix_names']:
        add(f"Naming: default names [{names(nm['default_names'])}]  numeric suffixes [{names(nm['numeric_suffix_names'])}]", True)
    for w in report['warnings']:
        add('Warning: ' + w, True)
    return lines, bad


def wrap_px(text, fnt, width):
    """Break a title into lines no wider than width pixels."""
    lines = ['']
    for word in text.split(' '):
        trial = (lines[-1] + ' ' + word).strip()
        if lines[-1] and fnt.getlength(trial) > width:
            lines.append(word)
        else:
            lines[-1] = trial
    return lines


def fit(im, w, h):
    im = im.convert('RGBA')
    im.thumbnail((w, h), Image.LANCZOS)
    card = Image.new('RGBA', im.size, CARD + (255,))
    card.alpha_composite(im)
    return card.convert('RGB')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('review_dir')
    ap.add_argument('--out')
    ap.add_argument('--thumb', type=int, default=256)
    ap.add_argument('--only', default='beauty,clay,wire,uv,ortho')
    a = ap.parse_args()
    with open(os.path.join(a.review_dir, 'report.json'), encoding='utf-8') as f:
        report = json.load(f)
    lines, bad = headline(report)
    print('\n'.join(lines))
    renders = report.get('renders') or {}
    if not renders:
        sys.exit('contact_sheet: report.json has no renders (bl_review was run with --report-only)')
    only = [s.strip() for s in a.only.split(',')]
    T, M, CAP = a.thumb, 14, max(14, a.thumb // 16)
    f_cap, f_row, f_num = font(CAP), font(CAP + 3), font(CAP + 2)
    rows = [(p, renders[p]) for p in ('beauty', 'clay', 'wire', 'uv') if p in renders and p in only]
    ncol = max([len(shots) for _, shots in rows] + [3])
    W = M + ncol * (T + M)
    titles = {p: PASS_TITLES[p] for p, _ in rows}
    if 'beauty' in titles and report['lighting']['neutral_rig_added_to_beauty']:
        titles['beauty'] += ' (NO lighting in the scene: neutral rig added)'
    titles['ortho'] = 'ORTHOGRAPHIC clay views with scale bars (measure proportions here, not in the perspective views)'
    titles = {p: wrap_px(t, f_row, W - 2 * M) for p, t in titles.items()}
    line_h = f_row.size + 4
    ortho = []
    if 'ortho' in only:
        ortho = [(f'ortho {k}', v) for k, v in renders.get('ortho', {}).items()] + \
                [(f'section {k}', v) for k, v in renders.get('sections', {}).items()]
    orows = -(-len(ortho) // ncol)                       # no more per row than the turntable rows hold
    per_row = -(-len(ortho) // orows) if ortho else 1
    ow = min(2 * T + M, (W - M) // per_row - M) if ortho else 0
    wrap = max(40, int((W - 2 * M) / (f_num.size * 0.52)))
    text = [(i in bad, part) for i, line in enumerate(lines) for part in textwrap.wrap(line, wrap, subsequent_indent='      ')]
    H = M + sum(len(titles[p]) * line_h + 4 + T + CAP + 10 for p, _ in rows) \
        + (len(titles['ortho']) * line_h + 4 + orows * (int(ow * 1.1) + CAP + 14) if ortho else 0) + len(text) * (f_num.size + 5) + 2 * M
    sheet = Image.new('RGB', (W, H), STAGE)
    d = ImageDraw.Draw(sheet)
    y = M
    for name, shots in rows:
        for line in titles[name]:
            d.text((M, y), line, font=f_row, fill=ACCENT)
            y += line_h
        y += 4
        for i, shot in enumerate(shots):
            x = M + i * (T + M)
            sheet.paste(fit(Image.open(os.path.join(a.review_dir, shot['file'])), T, T), (x, y))
            d.text((x, y + T + 2), f"{shot['azimuth_deg']:g}°  {shot['label']}", font=f_cap, fill=DIM)
        y += T + CAP + 10
    if ortho:
        for line in titles['ortho']:
            d.text((M, y), line, font=f_row, fill=ACCENT)
            y += line_h
        y += 4
        for first in range(0, len(ortho), per_row):
            tallest = 0
            for i, (label, v) in enumerate(ortho[first:first + per_row]):
                im = fit(Image.open(os.path.join(a.review_dir, v['file'])), ow, int(ow * 1.1))
                x = M + i * (ow + M)
                sheet.paste(im, (x, y))
                caption = f"{label}: {v['px_per_m']:.4g} px/m"
                if d.textlength(caption + ' in the file', font=f_cap) <= im.width:
                    caption += ' in the file'
                d.text((x, y + im.height + 2), caption, font=f_cap, fill=DIM)
                tallest = max(tallest, im.height)
            y += tallest + CAP + 14
    for is_bad, part in text:
        d.text((M, y), part, font=f_num, fill=BAD if is_bad else TEXT)
        y += f_num.size + 5
    sheet = sheet.crop((0, 0, W, y + M))
    out = a.out or os.path.join(a.review_dir, 'contact_sheet.png')
    sheet.save(out)
    print(f'contact_sheet: wrote {out}  ({sheet.width} x {sheet.height} px)')


if __name__ == '__main__':
    main()
