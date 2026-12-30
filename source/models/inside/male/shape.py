"""Make the shapes of some sections and keep them in tmp/:   python3 models/inside/male/shape.py [testis cord prostate penis around]
parts.py runs this by itself for every section whose file here is newer than what it made."""
import importlib, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
SECTIONS = 'testis', 'cord', 'prostate', 'penis', 'around'
SHARED = 'forms.py', 'frame.py'
AFTER = {'cord': ['testis.py'], 'prostate': ['cord.py', 'testis.py'], 'penis': ['prostate.py'], 'around': ['prostate.py', 'penis.py', 'cord.py']}                 # these also look at the shapes of other sections


def stale(name):
    made, own = f'{HERE}/tmp/{name}.npz', [f'{HERE}/{f}' for f in (f'{name}.py', *SHARED, *AFTER.get(name, []))]
    return not os.path.exists(made) or os.path.getmtime(made) < max(map(os.path.getmtime, own))


if __name__ == '__main__':
    os.makedirs(f'{HERE}/tmp', exist_ok=True)
    for name in sys.argv[1:] or [s for s in SECTIONS if stale(s)]:
        t = time.time()
        kit = importlib.import_module(name).build()
        kit.save(f'{HERE}/tmp/{name}.npz')
        print(f'{name}: {len(kit.items)} shapes, {sum(len(s["f"]) for s in kit.items)} triangles, {time.time() - t:.0f} s', flush=True)
