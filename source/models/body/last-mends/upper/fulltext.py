"""Fetches open full texts through the public E-utilities of NCBI as plain text (data only):  python3 -I fulltext.py <out folder> PMC...... """
import html, os, re, subprocess, sys
for i in sys.argv[2:]:
    p = f'{sys.argv[1]}/{i}.txt'
    if not os.path.exists(p):
        x = subprocess.run(['curl', '-sS', '--compressed', '--max-time', '25', '-A', 'Mozilla/5.0', f'https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id={i[3:]}'], capture_output=True, text=True).stdout
        if '<' not in x or len(x) < 3000: print(i, 'nothing', x[:100]); continue
        x = re.sub(r'<ref-list.*?</ref-list>', '', x, flags=re.S); x = re.sub(r'</(td|th)>', ' | ', x); x = re.sub(r'</(p|title|tr|sec|caption)>', '\n', x); open(p, 'w').write(html.unescape(re.sub(r'<[^>]+>', '', x)))
    print(i, os.path.getsize(p))
