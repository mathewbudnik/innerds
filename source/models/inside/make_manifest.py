"""Write web/<organ>/{manifest.json, index.html} for an organ one can look into.

    python3 models/inside/make_manifest.py <organ>

Takes the parts and their groups from models/inside/<organ>/tmp, PAGE and CREDIT from models/inside/<organ>/parts.py, and
names, descriptions and facts from research/inside. PAGE holds what the viewer's manifest holds (web/kit/MANIFEST.md) and:
  texts    the organ whose names and descriptions it shares, where a page shows the same organ in another way
  groups   the names of the groups, bottom to top: the last one is lifted off first
  label    the parts named on the model, the most telling first
  short    {part: the name it goes by on the model}, where its full one is long
  explode  {part or group: where it goes when taken apart, in mm, body axes: x to the body's left, y back, z up}
  wide     the same for a screen that is wider than high, where the pieces can lie side by side
  within   {part: [parts]}: what shows dark through an opening, such as a pupil, until one of those parts has left it
  status   {part: one of the viewer's words}; 'all' for the rest
  note     {part: a caveat}
  same     {part: the part whose name and description it shares}, for a part that was cut in two
  view     {group: {azimuth, elevation}}, the side the camera turns to when that group has just been lifted off, with 'on': [parts]
           it frames there instead of everything, and 'names': [parts] named first there; {part: ...}, the side a part lies free
           on, where the one tools/sides.py finds (<organ>/sides.json) is not the best
  on       {part: the part it is a spot of}, such as the macula on the retina: it turns to glass along with that one
  rides    {part: the part it lies in}: it goes along with that one, and on by its own way when its own group comes
  clears   {group: a group further down}: the first clears away when the lift gets to the second
  appears  [groups] that are not there before their own stage, such as a detail drawn many times enlarged, modeled where it is to be seen then;
           or {group: True, or the group further up with which it comes, to move by its own way in its own stage}
  ghost    [parts] that stand around the rest as thin glass, such as the bones an organ hangs on; solid when chosen from the list or under a chip of theirs
  squeeze  {part or group: [axis, share, point in mm]}: it shortens along that axis to that share of its length, like a spring, while the point stays
"""
import glob, json, os, re, sys

organ = sys.argv[1]
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [f'{HERE}/{organ}', HERE, f'{ROOT}/models/body', f'{ROOT}/tools']
import parts as conf  # noqa: E402
from names import called, names as names_of  # noqa: E402

NAMES = names_of(organ)  # the one list of names that all pages share

page = dict(conf.PAGE)
texts = page.pop('texts', organ)
listed = json.load(open(f'{HERE}/{organ}/tmp/parts.json'))
built = json.load(open(f'{HERE}/{organ}/measure.json'))['parts']
names = json.load(open(f'{ROOT}/research/inside/parts-to-describe.json'))[texts]
path = f'{ROOT}/research/inside/{texts}.json'
facts = json.load(open(path)) if os.path.exists(path) else {'parts': {}, 'sources': []}
logs = [f'{ROOT}/research/inside/{texts}.check.json', *glob.glob(f'{ROOT}/research/inside/{texts}-*.check.json')]  # of the second reader, for each batch used here
more = f'{ROOT}/research/inside/additions.json'  # parts that came up while the organs were modeled
if os.path.exists(more):
    more = json.load(open(more))
    facts['parts'] = {**more['parts'], **facts['parts']}
    here = [more['parts'][k] for k in {re.sub(r'^(left|right)-', '', pid) for pid in listed} & set(more['parts'])]
    facts['sources'] += [s for s in more['sources'] if any(s['id'] in p['sources'] + [f['source'] for f in p['facts']] for p in here)]
    logs += [f'{ROOT}/research/inside/additions.check.json'] if here else []
checked = max((json.load(open(log))['checked_on'] for log in logs if os.path.exists(log)), default=None)  # the newest day another agent went over the facts
key = lambda pid: k if (k := same.get(pid, pid)) in facts['parts'] else re.sub(r'^(left|right)-', '', k)  # the lobes of the lungs have a text for each side
slug = lambda name: re.sub(r'[^a-z]+', '-', name.lower()).strip('-')
sides = json.load(open(f'{HERE}/{organ}/sides.json')) if os.path.exists(f'{HERE}/{organ}/sides.json') else {}
groups, label, brief, explode, wide, turn, within, status, note, fade, same, rides, clears, on, view, chips, unlined, unnamed, appears, squeeze, ghost = (page.pop(k, d) for k, d in (('groups', []), ('label', []), ('short', {}), ('explode', {}), ('wide', {}), ('turn', {}), ('within', {}), ('status', {}), ('note', {}), ('fade', []), ('same', {}), ('rides', {}), ('clears', {}), ('on', {}), ('view', {}), ('chips', {}), ('unlined', []), ('unnamed', []), ('appears', []), ('squeeze', {}), ('ghost', [])))
appears = appears if isinstance(appears, dict) else dict.fromkeys(appears, True)
assert {p['systems'][0] for p in listed.values()} == set(groups), 'groups in PAGE and in the parts differ'


def chip_of(name, chip):
    new, *detail = NAMES['chip'].get(name, (name,))
    return {'id': slug(name), 'name': new, **{k: v for k, v in chip.items() if k != 'parts'}, **({'detail': detail[0]} if detail and detail[0] else {})}


parts = []
for pid, p in listed.items():
    assert pid in built, f'{pid} has no shape'
    f, group = facts['parts'].get(key(pid), {}), p['systems'][0]
    whole = NAMES['piece'].get(pid, pid)  # a part cut open is one thing: its pieces go by one name
    name = names.get(key(whole), listed[whole])['name'] if key(whole) == same.get(whole, whole) else listed[whole]['name']
    name, more = called(NAMES, pid) or (name, {'short': brief[whole]} if whole in brief else {})
    move = explode.get(pid, explode.get(group))
    entry = {'id': pid, 'name': name, **more, **({'pieceOf': whole} if whole != pid else {}), 'group': slug(group), 'status': status.get(pid, status.get('all'))}
    if f:
        rows = sorted(f['facts'], key=lambda r: 'left lung' not in r['label'].lower()) if pid.startswith('left-') else f['facts']  # a text shared by both sides gives the right lung first
        entry.update(summary=f['summary'], facts=rows, sources=f['sources'])
    if note.get(pid):
        entry['note'] = note[pid]
    if pid in label:
        entry['label'] = True
    if pid in unnamed:
        entry['label'] = False
    if pid in unlined:
        entry['unlined'] = True
    if pid in ghost:
        entry['ghost'] = True
    if chips:
        entry['systems'] = [slug(name) for name, chip in chips.items() if pid in chip['parts'] or group in chip['parts']]
    if move is not None and group not in fade and appears.get(group) is not True:
        entry['explode'] = [round(x / 1000, 5) for x in move]
        if pid in wide or group in wide:
            entry['explodeWide'] = [round(x / 1000, 5) for x in wide.get(pid, wide.get(group))]
        if pid in turn or group in turn:
            axis, degrees, hinge = turn.get(pid, turn.get(group))
            entry['turn'] = [axis, degrees, [round(x / 1000, 5) for x in hinge]]
        if pid in squeeze or group in squeeze:
            axis, share, foot = squeeze.get(pid, squeeze.get(group))
            entry['squeeze'] = [axis, share, [round(x / 1000, 5) for x in foot]]
    if pid in within:
        entry['within'] = within[pid]
    if pid in rides:
        entry['rides'] = rides[pid]
    if pid in on:
        entry['on'] = on[pid]
    if pid in {**sides, **view}:
        entry['view'] = view.get(pid) or sides[pid]
    parts.append(entry)
parts.sort(key=lambda p: label.index(p['id']) if p['id'] in label else 99)
bare = [p['id'] for p in parts if 'summary' not in p]
manifest = {
    'id': organ, 'category': 'The body', 'model': 'model.glb', 'environment': '../env/studio_small_08_1k.hdr', 'environmentIntensity': .7, 'autoRotate': False, 'scale': 'Life size', 'liftLabel': 'Take apart',
    'keyLight': {'azimuth': -34, 'elevation': 38, 'intensity': 2.2, 'color': '#fff3e6', 'follow': True}, **page,
    **({'blurb': facts['blurb']} if facts.get('blurb') else {}), **({'mockup': True} if bare else {}), **({'checked': checked} if checked else {}),
    'groups': [{'id': slug(g), 'name': NAMES['group'].get(g, (g,))[0], **({'fade': True} if g in fade else {}), **({'appears': appears[g] is True or slug(appears[g])} if g in appears else {}), **({'clears': slug(clears[g])} if g in clears else {}), **({'view': view[g]} if g in view else {})} for g in groups],
    **({'systems': [chip_of(name, chip) for name, chip in chips.items()]} if chips else {}), 'parts': parts,
    'sources': page.get('sources', []) + facts['sources'], 'credits': page.get('credits', []) + [conf.CREDIT],
}
if checked:
    manifest['notes'] = [*manifest.get('notes', []), 'The descriptions were written from named sources with help from AI tools, and most were compared with those sources a second time, also with AI. No physician or teacher has reviewed this page yet.']
licences = {(r['id'], r['old']): r['new'] for r in json.load(open(f'{ROOT}/research/release/licences.json'))['rows'] if r['file'] == f'web/{organ}/manifest.json'}
for s in manifest['sources']:  # the exact licence of a source, where its own file only says it loosely
    s['licence'] = licences.get((s['id'], s['licence']), s['licence'])
os.makedirs(f'{ROOT}/web/{organ}', exist_ok=True)
json.dump(manifest, open(f'{ROOT}/web/{organ}/manifest.json', 'w'), indent=1, ensure_ascii=False)
if not os.path.exists(f'{ROOT}/web/{organ}/index.html'):  # a page that is there keeps its head, which tools/build_pages.mjs writes
    html = open(f'{ROOT}/web/_fixture/index.html').read()
    open(f'{ROOT}/web/{organ}/index.html', 'w').write(re.sub(r'<title>.*?</title>', f"<title>{page['title']}</title>", html))
print(organ, len(parts), 'parts;', len(parts) - len(bare), 'with a sourced description', f'; none yet: {bare}' if bare else '')
