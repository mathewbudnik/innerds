# titles, authors and licences of the cached texts:  python3 -I meta.py <texts folder> <out.json>
import json, os, sys, time, urllib.parse, urllib.request
B = 'https://www.ebi.ac.uk/europepmc/webservices/rest/search?format=json&resultType=core&pageSize=100&query='
ids = [f[:-4] for f in sorted(os.listdir(sys.argv[1])) if f.endswith('.txt')]; out = {}
for k in range(0, len(ids), 12):
    q = ' OR '.join(f'PMCID:{i}' if i.startswith('PMC') else f'EXT_ID:{i}' for i in ids[k:k + 12])
    for t in range(3):
        try: d = json.loads(urllib.request.urlopen(urllib.request.Request(B + urllib.parse.quote(q), headers={'User-Agent': 'Mozilla/5.0'}), timeout=40).read()); break
        except Exception as e: err = e; time.sleep(2)
    else: print('failed', err); continue
    for r in d['resultList']['result']:
        i = r.get('pmcid') if r.get('pmcid') in ids else r.get('id')
        if i in ids: out[i] = dict(title=r.get('title', ''), authors=r.get('authorString', ''), year=r.get('pubYear'), journal=((r.get('journalInfo') or {}).get('journal') or {}).get('title'), licence=r.get('license'), doi=r.get('doi'), nbk=(r.get('bookOrReportDetails') or {}).get('publisher'))
json.dump(out, open(sys.argv[2], 'w'), indent=1, ensure_ascii=False)
print(len(out), 'of', len(ids), 'missing', [i for i in ids if i not in out])
