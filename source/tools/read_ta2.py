"""Read Terminologia Anatomica (TA2), turned into words with their places by `pdftotext -tsv`, into one list: number, Latin, US English, English synonyms.
    python3 -I tools/read_ta2.py research/names/ta2 research/names/ta2.json"""
import csv, json, re, sys
EDGES = [100, 213, 326.5, 440, 553, 666.5]  # where the columns begin, in points: Latin, its synonyms, UK English, US English, English synonyms, other
rows = {}
for n in range(1, 6):
    words = [r for r in csv.DictReader(open(f'{sys.argv[1]}/part-{n}.tsv'), delimiter='\t', quoting=csv.QUOTE_NONE) if r['level'] == '5']
    lines = {}
    for w in words:
        lines.setdefault((int(w['page_num']), round(float(w['top']) / 3)), []).append((float(w['left']), w['text']))
    row = None
    for _, line in sorted(lines.items()):
        line.sort()
        if line[0][0] < 99 and re.fullmatch(r'\d{1,4}', line[0][1]):
            fresh = line[-1][0] > 326 and int(line[0][1]) not in rows  # the notes at the end of a part are numbered too
            row = rows.setdefault(int(line[0][1]), [''] * 6) if fresh else None
            line = line[1:]
        elif line[0][0] < 99 or 'term' in [t for _, t in line] and 'Latin' in [t for _, t in line]:
            row = None  # a heading, a page number, the head of the table
        if row is None:
            continue
        for x, text in line:
            k = max((i for i, a in enumerate(EDGES) if a <= x), default=0)
            row[k] = (row[k] + ' ' + text).strip()
out = [{'id': i, 'latin': r[0], 'latin_also': r[1], 'us': r[3], 'also': r[4]} for i, r in sorted(rows.items())]
json.dump(out, open(sys.argv[2], 'w'), indent=0, ensure_ascii=False)
print(len(out), 'terms, numbers', out[0]['id'], 'to', out[-1]['id'], '; without a US term', sum(not r['us'] for r in out))
