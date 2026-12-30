"""Move described parts from an additions file into an organ's own file: python3 join_facts.py <additions> <organ> <part> ...
A source that the organ's file already lists (same url) keeps the organ's id."""
import json, os, re, sys
batch, organ, wanted = sys.argv[1], sys.argv[2], sys.argv[3:]
a = json.load(open(f'research/inside/{batch}.json')); p = f'research/inside/{organ}.json'; o = json.load(open(p))
key = lambda u: re.sub(r'^https?://(www\.)?', '', u).rstrip('/').lower()
mine = {key(s['url']): s['id'] for s in o['sources']}
name = {s['id']: mine.get(key(s['url']), s['id']) for s in a['sources']}
used = set()
for k in wanted:
    part = json.loads(json.dumps(a['parts'][k]))
    part['sources'] = list(dict.fromkeys(name[s] for s in part['sources']))
    for f in part['facts']: f['source'] = name[f['source']]
    used |= set(part['sources']) | {f['source'] for f in part['facts']}
    o['parts'][k] = part
have = {s['id'] for s in o['sources']}
new = [s for s in a['sources'] if name[s['id']] == s['id'] and s['id'] in used and s['id'] not in have]
o['sources'] += new
o.setdefault('issues', []).append(f"Lead, 2026-12-27: {', '.join(wanted)} came from {batch}.json; shared sources: " + (', '.join(f'{x} is {y}' for x, y in name.items() if x != y) or 'none') + '.')
ind = 1 if open(p).read(6).startswith('{\n "') else 2
json.dump(o, open(p + '.new', 'w'), indent=ind, ensure_ascii=False); os.replace(p + '.new', p)
print('added', wanted, 'with new sources', [s['id'] for s in new], '; same as', {x: y for x, y in name.items() if x != y})
