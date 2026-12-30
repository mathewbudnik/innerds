"""Look terms up in Terminologia Anatomica: python3 tools/term.py "<regex>" ["<regex>" ...] [-n most]"""
import json, os, re, sys
rows = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../research/names/ta2.json')))
args = sys.argv[1:]; most = 3
if '-n' in args: i = args.index('-n'); most = int(args[i + 1]); del args[i:i + 2]
for q in args:
    hits = [r for r in rows if re.search(q, ' ; '.join((r['us'], r['also'])), re.I)]
    hits.sort(key=lambda r: len(r['us']))
    print(f"{q} [{len(hits)}]:", ' // '.join(f"{r['us']}" + (f" (={r['also']})" if r['also'] else '') for r in hits[:most]))
