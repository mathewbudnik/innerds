"""Check a file of descriptions:  python3 tools/check_facts.py <batch> [folder]
Prints what is missing or malformed in <folder>/<batch>.json; exits 0 when there is nothing. The folder is
research/body/facts (the body map) unless named, such as research/inside (the organs one can look into)."""
import json, os, re, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
batch, FOLDER = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else 'research/body/facts'
d = json.load(open(f'{ROOT}/{FOLDER}/{batch}.json'))
lists = json.load(open(f'{ROOT}/{FOLDER}/parts-to-describe.json'))
more = batch not in lists  # a batch without a list adds rows to parts described elsewhere
want = d['parts'] if more else lists[batch]
bad = []
ids = [s['id'] for s in d['sources']]
if len(set(ids)) < len(ids): bad.append('two sources share an id')
for s in d['sources']:
    for k in ('id', 'title', 'url', 'licence', 'credit', 'accessed'):
        if not s.get(k): bad.append(f"source {s.get('id')}: no {k}")
    if not str(s.get('url', '')).startswith('https://'): bad.append(f"source {s.get('id')}: url must start with https://")
used = set()
for k in want:
    p = d['parts'].get(k)
    if not p:
        bad.append(f'{k}: missing')
        continue
    words = len(p.get('summary', '').split())
    if not (8 <= words <= 45 or more and not words): bad.append(f'{k}: summary has {words} words (8 to 45)')
    if p.get('summary') and not p.get('sources') or not more and not p.get('sources'): bad.append(f'{k}: no sources for the summary')
    if not (0 if more else 1) <= len(p.get('facts', [])) <= 5: bad.append(f'{k}: needs 1 to 5 facts')
    for f in p.get('facts', []):
        if set(f) != {'label', 'value', 'source'}: bad.append(f'{k}: a fact needs exactly label, value, source')
        if len(f.get('label', '')) > 18: bad.append(f"{k}: label too long: {f['label']}")
        if len(f.get('value', '')) > 90: bad.append(f"{k}: value over 90 characters: {f['value']}")
        used.add(f.get('source'))
    used |= set(p.get('sources', []))
    text = p.get('summary', '') + ' '.join(f.get('value', '') for f in p.get('facts', []))
    if re.search(r'[—–]', text): bad.append(f'{k}: uses a dash; write a plain sentence')
for x in sorted(used - set(ids), key=str): bad.append(f'source {x} is cited but not listed')
for x in sorted(set(ids) - used): bad.append(f'source {x} is listed but never cited')
for k in set(d['parts']) - set(want): bad.append(f'{k}: not one of the parts of this batch')
print(f"{batch}: {len(d['parts'])} of {len(want)} described, {len(ids)} sources, {len(bad)} problems")
print('\n'.join(bad[:80]))
sys.exit(bool(bad))
