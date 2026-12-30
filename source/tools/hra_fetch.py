"""Fetch organs of the Human Reference Atlas (CC BY 4.0), each into its own folder with SOURCE.json.

    python3 -I tools/hra_fetch.py research/body/atlas/catalog.json research/body/atlas <name> [<name> ...]

Only files from cdn.humanatlas.io, only .glb and crosswalk.csv, nothing over 60 MB. Existing folders are left alone.
"""
import datetime, json, os, re, struct, sys, urllib.request

CDN = 'https://cdn.humanatlas.io/digital-objects/ref-organ'
LIMIT = 60_000_000


def fetch(url, path):
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (data reader)'})
    with urllib.request.urlopen(req, timeout=300) as r, open(path, 'wb') as f:
        n = 0
        while chunk := r.read(1 << 20):
            n += len(chunk)
            if n > LIMIT:
                raise SystemExit(f'{url}: over the size limit')
            f.write(chunk)
    return n


rows = {r['name']: r for r in json.load(open(sys.argv[1]))}
out = sys.argv[2]
for name in sys.argv[3:]:
    r = rows[name]
    url = r['glb'][0]
    assert url.startswith(CDN) and 'licenses/by/4.0/' in r['license'], name
    folder = os.path.join(out, name)
    if os.path.exists(os.path.join(folder, 'SOURCE.json')):
        print('have', name)
        continue
    os.makedirs(folder, exist_ok=True)
    file = re.sub(r'[^A-Za-z0-9._-]', '_', url.rsplit('/', 1)[1])
    size = fetch(url, os.path.join(folder, file))
    head = open(os.path.join(folder, file), 'rb').read(12)
    magic, version, length = struct.unpack('<4sII', head)
    assert magic == b'glTF' and version == 2 and length == size, (name, head)
    cw = url.rsplit('/', 1)[0] + '/crosswalk.csv'
    extra = []
    try:
        extra = [{'file': 'crosswalk.csv', 'download_url': cw, 'bytes': fetch(cw, os.path.join(folder, 'crosswalk.csv')), 'notes': 'Maps node names to anatomy ontology terms. Same licence and credit.'}]
    except Exception as e:
        print('  no crosswalk for', name, e)
    cite = re.sub(r'\s*Accessed on .*$', '', r['citation'] or '')
    json.dump({
        'file': file, 'download_url': url, 'page_url': f"https://lod.humanatlas.io/ref-organ/{name}/{r['version']}",
        'title': f"{r['title']} {r['version']}", 'licence': 'CC BY 4.0', 'licence_url': 'https://creativecommons.org/licenses/by/4.0/',
        'credit_line': f'{cite} HuBMAP CCF 3D Reference Object Library, https://humanatlas.io/3d-reference-library. CC BY 4.0.',
        'doi': r['doi'], 'retrieved': datetime.date.today().isoformat(), 'bytes': size, 'additional_files': extra,
        'notes': 'Licence and citation read from the dataset metadata on cdn.humanatlas.io. Untrusted file: open only with an importer.',
    }, open(os.path.join(folder, 'SOURCE.json'), 'w'), indent=1, ensure_ascii=False)
    print(f'{name:46} {size / 1e6:6.2f} MB  {file}', flush=True)
