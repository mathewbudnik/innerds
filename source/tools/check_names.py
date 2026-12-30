"""Do all pages call their parts by proper names, the same way everywhere (research/names/RULE.md)?
    python3 tools/check_names.py [page ...] [--new]      --new also lists the names that Terminologia Anatomica does not have word for word"""
import glob, json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from names import names
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
EVERYDAY = (r'thigh bone|shin bone|calf bone|upper arm|collarbone|breastbone|shoulder blade|kneecap|heel bone|ankle bone|cheekbone|jaw(?!ed)|tailbone|backbone|gullet|windpipe|voice box|belly(?! of occipitofrontalis)|'
            r'tummy|gut\b|bowel|armpit|groin|(?<!left )(?<!right )(?<!of the )elbow|big toe|chest(?! wall)|skull|womb|fallopian|eustachian|achilles|heschl|corti\b|willis|schlemm|eardrum|hammer|anvil|stirrup|tear |throat|gums|'
            r'sperm duct|white of|lifter|threads|cords of|wall between|fluid spaces|funnel|cups|gel\b|front\b|back\b(?! muscles)|inner half|outer (?!hair)|lengthwise|lining|sheath of|sheet|solar|kidney (?:artery|vein)|nerves? of the (?:bowel|heart)')
DIFFER = {  # one id, but not the same thing on every page
    'pelvic-floor',  # the body shows levator ani and coccygeus, the organ pages only the levator ani
    'pineal-gland',  # with the habenula on the brain's page
    'prostate',  # the male page shows it zone by zone
    'left-lung-arteries', 'right-lung-arteries',  # the body has only the branches in the lung under this id, the lungs' page the whole artery
    'superior-vena-cava',  # the body shows it with the brachiocephalic veins, the heart alone
}
norm = lambda t: re.sub(r'[^a-z]+', ' ', re.sub(r'\bmuscles?\b|\bbones?\b|\bthe\b|♀|♂', '', t.lower().replace('calices', 'calyces'))).strip()
known = {norm(x) for r in json.load(open('research/names/ta2.json')) for x in [r['us'], *r['also'].split(';')]}
known |= {re.sub(r's$', '', k) for k in known}
args = [a for a in sys.argv[1:] if a[0] != '-']
pages = args or sorted(p.split('/')[1] for p in glob.glob('web/*/manifest.json') if p.split('/')[1][0] != '_' and p.split('/')[1] != 'heart-mockup')
bad, seen, odd = 0, {}, {}
for page in pages:
    m, table = json.load(open(f'web/{page}/manifest.json')), names(page)
    if m.get('category') != 'The body':
        continue
    named = m['parts'] + m.get('points', [])
    said = [(p['id'], p['name']) for p in named] + [(p['id'], p['short']) for p in named if p.get('short')] + [(g['id'], g['name']) for g in m.get('groups', [])] + [(s['id'], s['name']) for s in m.get('systems', [])]
    for i, name in said:
        why = ('an everyday word' if re.search(rf'\b(?:{EVERYDAY})', name, re.I) else 'something in brackets' if '(' in name and not re.search(r'vertebra \([CTL]\d+\)$|^A(tla|xi)s \(C[12]\)$', name) else
               'a dash' if '\u2013' in name or '\u2014' in name else 'no capital' if not re.match(r'[A-Z0-9]', name) else None)
        if why:
            bad += 1
            print(f'{page}: "{name}" ({i}) has {why}')
    for p in m['parts']:
        same_as = re.sub(r'-(front|left|right|half|copy)$', '', p['id']) if ', ' in p['name'] else p['id']
        seen.setdefault(same_as, {}).setdefault(re.sub(r', .*', '', p['name']), set()).add(page)
        plain = norm(re.sub(r', .*| \(.*\)', '', re.sub(r'\b(left|right) ', '', p['name'], flags=re.I)))
        if plain not in known and re.sub(r's$', '', plain) not in known and not re.search(r'\brib$|vertebra|phalanx|metacarpal|metatarsal', plain):
            odd.setdefault(page, {}).setdefault(re.sub(r'\b(left|right) ', '', p['name'], flags=re.I), None)
    gone = [k for k in table['parts'] if k not in {q for p in m['parts'] for q in (p['id'], re.sub(r'-of-(left|right)-', '-of-', re.sub(r'^(left|right)-', '', p['id'])))}]
    if gone:
        print(f'{page}: in the list but not on the page: {", ".join(gone)}')
for i, v in seen.items():
    if i not in DIFFER and len({n.lower() for n in v}) > 1 and len(set().union(*v.values())) > 1:
        bad += 1
        print(f'{i} has several names:', '; '.join(f'"{n}" on {", ".join(sorted(p))}' for n, p in v.items()))
if '--new' in sys.argv:
    for page, v in odd.items():
        print(f'-- {page}: not word for word in Terminologia Anatomica:', '; '.join(v))
print(f'{bad} names to look at' if bad else 'names in order')
