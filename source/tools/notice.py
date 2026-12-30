"""Write the credit of a page's shapes into its model files, so that a file passed on alone keeps it.

    python3 tools/notice.py <page> [<page> ...]

Only the notice in the file's header changes; the shapes and pictures stay byte for byte the same.
"""
import json, os, struct, sys

for page in sys.argv[1:]:
    m = json.load(open(f'web/{page}/manifest.json'))
    words = ' '.join(c for c in m['credits'] if not c.startswith(('Lighting:', 'Terms:')))
    for name in sorted(f for f in os.listdir(f'web/{page}') if f.endswith('.glb')):
        path = f'web/{page}/{name}'
        raw = open(path, 'rb').read()
        size, = struct.unpack_from('<I', raw, 12)
        head = json.loads(raw[20:20 + size])
        rest = raw[20 + size:]
        if head['asset'].get('copyright') == words:
            continue
        head['asset']['copyright'] = words
        text = json.dumps(head, separators=(',', ':'), ensure_ascii=False).encode()
        text += b' ' * (-len(text) % 4)
        with open(path + '.new', 'wb') as f:
            f.write(b'glTF' + struct.pack('<III', 2, 20 + len(text) + len(rest), len(text)) + b'JSON' + text + rest)
        os.replace(path + '.new', path)
        print(path, 'notice written')
