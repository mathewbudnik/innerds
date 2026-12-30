"""List every organ in the Human Reference Atlas 3D library: latest version, licence, citation, GLB address and size.

    python3 tools/hra_catalog.py research/body/atlas/catalog.json

Reads only the public list pages and each dataset's metadata.json. Downloads no model.
"""
import concurrent.futures as cf, json, re, sys, urllib.request

UA = {'User-Agent': 'Mozilla/5.0 (data reader)'}
LOD, CDN = 'https://lod.humanatlas.io/ref-organ', 'https://cdn.humanatlas.io/digital-objects/ref-organ'


def get(url, method='GET'):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA, method=method), timeout=60) as r:
        return r.read().decode('utf8', 'replace') if method == 'GET' else dict(r.headers)


def ids(url):
    page = get(url)
    block = re.search(r'<script type="application/ld\+json">(.*?)</script>', page, re.S)
    return [n['@id'] for n in json.loads(block.group(1))['@graph'] if '@id' in n] if block else []


def one(name):
    versions = sorted({i.rsplit('/', 1)[1] for i in ids(f'{LOD}/{name}/') if re.search(r'/v[\d.]+$', i)},
                      key=lambda v: [int(x) for x in v[1:].split('.')])
    if not versions:
        return {'name': name, 'error': 'no versions found'}
    v = versions[-1]
    out = {'name': name, 'version': v, 'versions': versions}
    meta = json.loads(get(f'{CDN}/{name}/{v}/metadata.json'))
    raw = json.dumps(meta)
    src = meta.get('was_derived_from') or {}
    out.update(title=src.get('title') or meta.get('title'), license=src.get('license') or meta.get('license'),
               citation=src.get('citation'), doi=src.get('doi') or src.get('see_also'),
               date=src.get('creation_date') or meta.get('creation_date'))
    glbs = sorted({u for u in re.findall(r'https://[^"\\ ]+\.glb', raw) if u.startswith(CDN)})
    out['glb'] = glbs
    try:
        out['bytes'] = [int(get(u, 'HEAD').get('Content-Length', 0)) for u in glbs]
    except Exception as e:
        out['bytes_error'] = str(e)
    return out


names = [i.rsplit('/', 1)[1] for i in ids(LOD + '/') if i.startswith(LOD + '/')]
with cf.ThreadPoolExecutor(6) as ex:
    def safe(n):
        try:
            return one(n)
        except Exception as e:
            return {'name': n, 'error': f'{type(e).__name__}: {e}'}
    rows = list(ex.map(safe, names))
json.dump(rows, open(sys.argv[1], 'w'), indent=1)
for r in rows:
    print(f"{r['name']:34} {r.get('version', '-'):6} {sum(r.get('bytes', [])) / 1e6:7.2f} MB  {'CC BY 4.0' if 'licenses/by/4.0/' in (r.get('license') or '') else r.get('license')}  {len(r.get('glb', []))} glb  {r.get('error', '')}")
