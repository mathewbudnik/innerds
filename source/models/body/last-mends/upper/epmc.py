"""Asks Europe PMC for papers (read as data only):  python3 -I epmc.py <out folder> "<query>" [how many]   prints id, title, year and abstract"""
import json, re, sys, urllib.parse, urllib.request
out, q, n = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 6
u = 'https://www.ebi.ac.uk/europepmc/webservices/rest/search?' + urllib.parse.urlencode({'query': q, 'format': 'json', 'pageSize': n, 'resultType': 'core'})
d = json.loads(urllib.request.urlopen(urllib.request.Request(u, headers={'User-Agent': 'Mozilla/5.0'}), timeout=60).read())
name = re.sub(r'[^a-z0-9]+', '-', q.lower())[:60]; json.dump({'url': u, 'result': d}, open(f'{out}/{name}.json', 'w'))
print('#', q, d['hitCount'])
for r in d['resultList']['result']:
    print('*', r.get('pmid'), r.get('pmcid'), r.get('pubYear'), r.get('journalTitle') or r.get('journalInfo', {}).get('journal', {}).get('title'), '|', r['title'], '|', 'OA' if r.get('isOpenAccess') == 'Y' else '-', r.get('license'), '\n   ', re.sub(r'<[^>]+>', '', r.get('abstractText', ''))[:1700])
