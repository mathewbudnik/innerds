"""List every shape in a BodyParts3D archive: element id, name, FMA concept, side, triangles, bounds in mm.

    python3 -I tools/bp3d_catalog.py <archive.zip> <isa_element_parts.txt> <out.json>
"""
import csv, json, re, sys, zipfile
from concurrent.futures import ProcessPoolExecutor

ARCHIVE, TABLE, OUT = sys.argv[1:4]
HEAD = {'File ID': 'id', 'Concept ID': 'fma', 'English name': 'name', 'Bounds(mm)': 'bounds', 'Volume(cm3)': 'volume_cm3'}


def read(names):
    out = []
    with zipfile.ZipFile(ARCHIVE) as z:
        for name in names:
            data = z.read(name)
            entry = {}
            for line in data[:4000].decode('utf-8', 'replace').splitlines():
                m = re.match(r'# ([^:]+) : (.*)', line) or re.match(r'# (Bounds\(mm\)|Volume\(cm3\)): (.*)', line)
                if m and m[1] in HEAD:
                    entry[HEAD[m[1]]] = m[2].strip()
            lo, hi = re.fullmatch(r'\(([^)]*)\)-\(([^)]*)\)', entry['bounds']).groups()
            entry['bounds'] = [[round(float(v), 1) for v in lo.split(',')], [round(float(v), 1) for v in hi.split(',')]]
            entry['volume_cm3'] = round(float(entry.get('volume_cm3', 0)), 2)
            entry['faces'] = data.count(b'\nf ')
            out.append(entry)
    return out


if __name__ == '__main__':
    with zipfile.ZipFile(ARCHIVE) as z:
        names = sorted(n for n in z.namelist() if re.fullmatch(r'(?:.*/)?FJ\d+[A-Z]*\.obj', n))
    with ProcessPoolExecutor(6) as pool:
        entries = [e for chunk in pool.map(read, [names[i::12] for i in range(12)]) for e in chunk]
    # The table also says which larger things (concepts) each element belongs to.
    groups = {}
    for row in csv.DictReader(open(TABLE), delimiter='\t'):
        groups.setdefault(row['element file id'], []).append(row['name'])
    for e in entries:
        e['in'] = sorted(set(groups.get(e['id'], [])) - {e['name']})
    entries.sort(key=lambda e: e['id'])
    json.dump(entries, open(OUT, 'w'), indent=0)
    print(len(entries), 'shapes;', sum(e['faces'] for e in entries), 'faces')
