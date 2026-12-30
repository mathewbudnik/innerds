"""List what is in a BodyParts3D archive without unpacking it: names, sizes, and whether every member reads back whole.

    python3 -I tools/bp3d_check.py <archive.zip>
"""
import collections, re, sys, zipfile

z = zipfile.ZipFile(sys.argv[1])
infos = z.infolist()
wanted = [i for i in infos if re.fullmatch(r'(?:.*/)?FJ\d+[A-Z]*\.obj', i.filename)]
others = [i.filename for i in infos if i not in wanted and not i.is_dir()]
print('members', len(infos), 'models', len(wanted), 'other files', others[:10])
print('folders', collections.Counter(i.filename.rsplit('/', 1)[0] for i in wanted).most_common(5))
print('unpacked MB', round(sum(i.file_size for i in wanted) / 1e6), 'largest', sorted(((i.file_size, i.filename) for i in wanted), reverse=True)[:5])
print('first bad member:', z.testzip())
with z.open(wanted[0]) as f:
    print(b''.join(next(f) for _ in range(14)).decode('ascii', 'replace'))
