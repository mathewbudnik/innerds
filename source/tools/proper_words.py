"""Put the proper names of the parts into the texts (research/names/RULE.md, 7). Verbatim quotes and source titles stay as they are.
    python3 tools/proper_words.py            changes the texts and prints what changed
    python3 tools/proper_words.py <file> ...  the same for the texts of a new piece or page
    python3 tools/proper_words.py --dry      only prints what would change
    python3 tools/proper_words.py --left     only lists the sentences that still hold an everyday word"""
import glob, json, os, re, sys
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
SAFE = [(r'an upper arm bone', 'a humerus'), (r'an ankle bone', 'a talus'), (r'an upper jaw', 'a maxilla'), (r'an eardrum', 'a tympanic membrane'), (r'a gullet', 'an esophagus'), (r'a stirrup', 'a stapes'), (r'a hammer', 'a malleus'),
    (r'thigh bones', 'femurs'), (r'thigh bone', 'femur'), (r'shin ?bones', 'tibias'), (r'shin ?bone', 'tibia'), (r'calf bones', 'fibulas'), (r'calf bone', 'fibula'), (r'upper arm bones', 'humeri'), (r'upper arm bone', 'humerus'),
    (r'collarbones', 'clavicles'), (r'collarbone', 'clavicle'), (r'breastbone', 'sternum'), (r'shoulder blades', 'scapulae'), (r'shoulder blade', 'scapula'), (r'kneecaps', 'patellae'), (r'kneecap', 'patella'),
    (r'heel bones', 'calcanei'), (r'heel bone', 'calcaneus'), (r'inner ankle bone', 'medial malleolus'), (r'outer ankle bone', 'lateral malleolus'), (r'ankle bones', 'tali'), (r'ankle bone', 'talus'), (r'cheekbone arch', 'zygomatic arch'), (r'arch of the cheekbone', 'zygomatic arch'), (r'cheekbones', 'zygomatic bones'), (r'cheekbone', 'zygomatic bone'), (r'tailbone', 'coccyx'),
    (r'lower jaw division', 'mandibular division'), (r'upper jaw division', 'maxillary division'), (r'upper jaws', 'maxillae'), (r'upper jaw', 'maxilla'), (r'lower jaws', 'mandibles'), (r'lower jaw', 'mandible'),
    (r"hip bone's crest", 'iliac crest'), (r'crest of the hip bone', 'iliac crest'), (r'hip crest', 'iliac crest'), (r'hip bones', 'coxal bones'), (r'hip bone', 'coxal bone'),
    (r'gullet', 'esophagus'), (r'windpipe', 'trachea'), (r'voice box', 'larynx'), (r'big toes', 'great toes'), (r'big toe', 'great toe'), (r'fallopian tube', 'uterine tube'), (r'eustachian tube', 'auditory tube'), (r'achilles tendon', 'calcaneal tendon'),
    (r"heschl's gyrus", 'transverse temporal gyrus'), (r'eardrum', 'tympanic membrane'), (r'sperm ducts', 'ductus deferentes'), (r'sperm duct', 'ductus deferens'), (r'brain stem', 'brainstem'), (r'womb', 'uterus'),
    (r'inner curve', 'lesser curvature'), (r'outer curve', 'greater curvature'), (r'groin \(inguinal\) ligament', 'inguinal ligament'), (r'groin ligament', 'inguinal ligament'), (r'ligament of the groin', 'inguinal ligament'), (r'groin nodes', 'inguinal nodes'),
    (r"armpit's artery", 'axillary artery'), (r"armpit's veins", 'axillary veins'), (r'armpit lymph nodes', 'axillary lymph nodes'), (r'armpit nodes', 'axillary nodes'), (r'armpits', 'axillae'), (r'armpit', 'axilla'), (r'tear gland', 'lacrimal gland'),
    (r'kidney artery', 'renal artery'), (r'kidney vein', 'renal vein'), (r'solar plexus', 'celiac plexus'), (r'belly wall', 'abdominal wall'), (r'belly cavity', 'abdominal cavity'), (r"belly's lining", 'peritoneum'), (r'lining of the belly', 'peritoneum'), (r'flat belly muscles', 'flat abdominal muscles')]
EAR = [(r'hammer', 'malleus'), (r'anvil', 'incus'), (r'stirrup', 'stapes')]
JUDGED = [  # looked at one by one on 2026-12-27; a muscle's belly stays a belly
 ('The food pipe passes through the diaphragm level with this chest vertebra', 'The esophagus passes through the diaphragm level with this vertebra'), ('the trachea and the food pipe', 'the trachea and the esophagus'),
 ('Gut can push out', 'Intestine can push out'), ('the gut, liver, pancreas', 'the intestines, liver, pancreas'), ('helps the gut take up', 'helps the intestine take up'), ('lungs and gut', 'lungs and intestines'), ('farther down the gut', 'farther down, in the intestine'),
 ('Helpful gut microbes', 'Helpful intestinal microbes'), ('The gut down to the upper rectum', 'The digestive tract down to the upper rectum'), ('the small gut', 'the small intestine'), ("the gut's supporting fold", "the intestine's supporting fold"), ('which the gut needs', 'which the intestine needs'),
 ('from the gut', 'from the intestines'), ('takes to the gut', 'takes to the intestine'), ('a stomach or gut artery', 'an artery of the stomach or intestine'), ('else in the gut', 'else in the digestive tract'),
 ('the jaw turns like a hinge, above it pad and jaw slide', 'the mandible turns like a hinge, above it pad and mandible slide'), ('Clicks and pops in the jaw joint', 'Clicks and pops in this joint'), ('who had no jaw trouble', 'who had no trouble with it'), ('back edge of the jaw', 'back edge of the mandible'),
 ('angle of the jaw', 'angle of the mandible'), ('under the jaw and', 'under the mandible and'), ('pulls the jaw up', 'pulls the mandible up'), ('Lifts the jaw', 'Lifts the mandible'), ('lift the jaw', 'lift the mandible'), ("the mandible's joint knob, and the disc in the jaw joint", 'the mandible, and the disc in the temporomandibular joint'),
 ('back to the jaw joint', 'back to the temporomandibular joint'), ('push the jaw forward', 'push the mandible forward'), ('rear corner of the jaw and lift', 'angle of the mandible and lift'), ('pushes the jaw forward', 'pushes the mandible forward'), ('Both jaws beside the molars', 'Maxilla and mandible beside the molars'),
 ('bare the gums', 'bare the gingiva'), ('under the jaw from', 'under the mandible from'), ('to the jaw and lower face', 'to the mandible and lower face'), ('lower edge of the jaw', 'lower edge of the mandible'), ('crosses the jaw', 'crosses the mandible'), ('It feeds both jaws', 'It feeds the maxilla and mandible'), ('enters the jawbone', 'enters the mandible'),
 ('rear corner of the jaw', 'angle of the mandible'), ('Starts under the jaw', 'Starts under the mandible'), ('Behind the jaw', 'Behind the mandible'), ('jaw (mandibular) division', 'mandibular division'), ('The jaw joint, just in front of the ear canal', 'The temporomandibular joint, just in front of the external acoustic meatus'), ('one under the jaw and', 'one under the mandible and'),
 ('the main artery of the belly and the large vein beside it', 'the abdominal aorta and the inferior vena cava beside it'), ('give a trained belly its six-pack', 'give trained abdominal muscles their six-pack'), ('The two straight belly muscles', 'The two rectus abdominis muscles'), ('Belly button', 'Navel'), ('chest and belly walls', 'walls of the chest and abdomen'),
 ('the long belly muscle, the rectus', 'the long abdominal muscle, the rectus abdominis'), ('deep belly fat', 'deep abdominal fat'), ('belly muscles', 'abdominal muscles'), ("The belly's thin, clear lining", 'The thin, clear lining of the abdomen'), ("the belly's smooth lining", 'the smooth lining of the abdomen'), ('fine belly hairs', 'fine hairs on the abdomen'), ('The inner belly, a fleshy strap', 'The medial belly, a fleshy strap'),
 ('inside the backbone', 'inside the vertebral column'), ('other animals with a backbone', 'other vertebrates'), ('the tube from the throat to the ear', 'the auditory tube'), ('Its veins of the groin', 'Its veins of the groin'), ('run to the bowel wall', 'run to the wall of the intestine'), ('fallopian tubes', 'uterine tubes'),
 ('The upper collar', 'The upper collar')]
MORE = [(r'\bneck vertebra(e?)\b', r'cervical vertebra\1'), (r'\bchest vertebra(e?)\b', r'thoracic vertebra\1'), (r'\bThis lower back vertebra\b', 'This lumbar vertebra'), (r'\bRear points\b', 'Spinous processes'), (r'\brear points\b', 'spinous processes'), (r'\bRear point\b', 'Spinous process'), (r'\brear point\b', 'spinous process'), (r'\bside points of neighboring\b', 'transverse processes of neighboring'),
 (r'\bwrist bone(s?)\b', r'carpal bone\1'), (r'\brib cartilage(s?)\b', r'costal cartilage\1'), (r'\bkidney arteries\b', 'renal arteries'), (r'\blung veins\b', 'pulmonary veins'), (r'\bfood pipe\b', 'esophagus'), (r'\bcollar bone\b', 'clavicle'), (r'\bsmall bowel\b', 'small intestine'), (r'\bSmall bowel\b', 'Small intestine'),
    (r'\b([Nn])eck nerve(s?)\b', lambda m: ('C' if m[1] == 'N' else 'c') + 'ervical nerve' + m[2]), (r'\b([Cc])hest nerve(s?)\b', lambda m: ('T' if m[1] == 'C' else 't') + 'horacic nerve' + m[2]),
    (r'\b([Ll])ower back nerve(s?)\b', lambda m: m[1] + 'umbar nerve' + m[2]), (r'\bneck bones\b', 'cervical vertebrae'), (r'\bnavel(?!\))\b', 'umbilicus (navel)'), (r'\bpubic bone\b', 'pubis'), (r"\bGerdy's tubercle\b", 'tubercle of the iliotibial tract'),
    (r'\bpouch of Douglas\b', 'rectouterine pouch'), (r'\bgastroepiploic\b', 'gastroomental'), (r'\btriquetral\b', 'triquetrum'), (r'\b([Pp])eroneus\b', lambda m: ('F' if m[1] == 'P' else 'f') + 'ibularis'), (r'\bbrachiocephalic artery\b', 'brachiocephalic trunk'),
    (r'\bjudgement', 'judgment'), (r'\b([Ff])ibre', r'\1iber')]  # found while reading all texts
BELLIES = {'zygomaticus-major', 'digastric', 'stapedius', 'muscle-nerve', 'muscle-vessels', 'fascicles', 'long-head', 'short-head', 'muscle-sheath'}
READ = {'maxilla', 'linea-alba', 'elbow-tendon', 'short-head'}  # worded by a second reader, with the everyday word on purpose
LEFT = r"\bbell(?:y|ies)\b|\bgut\b|throat|\bgums\b|\bbowels?\b|\bjaws?\b|jawbone|backbone|\bgroins?\b|fallopian|eustachian|achilles|voicebox|\bpipe\b"
FIELDS = ('summary', 'label', 'value', 'kicker', 'note', 'blurb')
like = lambda new: lambda m: new[0].upper() + new[1:] if m[0][0].isupper() else new


def proper(text, file, part=''):
    if part in READ:
        return text
    kept = re.findall(r'\([^)]*\)', text)  # an explanation in brackets may use the everyday word
    text = re.sub(r'\([^)]*\)', '(\0)', text)
    for old, new in SAFE + (EAR if 'ear' in os.path.basename(file) or 'head' in os.path.basename(file) else []):
        text = re.sub(rf'\b{old}\b', like(new), text, flags=re.I)
    for old, new in JUDGED:
        text = text.replace(old, new)
    for old, new in MORE:
        text = re.sub(old, new, text)
    if part not in BELLIES:
        text = re.sub(r'\bbelly\b', like('abdomen'), text, flags=re.I)
    if part != 'pharynx':
        text = re.sub(r'\bthroat\b', like('pharynx'), text, flags=re.I)
    text = re.sub(r'\ba (auditory|axilla|esophagus|intest)', r'an \1', text)
    text = re.sub(r'\(\0\)', lambda m: kept.pop(0), text)
    text = re.sub(r'\b([a-z][a-z ]{3,}?) \(\1\)', r'\1', text, flags=re.I)  # "femur (femur)"
    return re.sub(r'\bthe the\b', 'the', text)


def walk(node, where, hit):
    if isinstance(node, dict):
        for k, v in node.items():
            if k in ('sources', 'issues', 'quote', 'source') and k != 'summary':
                continue
            if isinstance(v, str) and k in FIELDS:
                node[k] = hit(v, f'{where}/{k}')
            else:
                walk(v, f'{where}/{k}', hit)
    elif isinstance(node, list):
        for i, v in enumerate(node):
            walk(v, f'{where}/{i}', hit)


if __name__ == '__main__':
    changed = []
    given = [a for a in sys.argv[1:] if a[0] != '-']  # texts of a new piece or page; else all
    for f in given or sorted(glob.glob('research/body/facts/*.json') + glob.glob('research/inside/*.json')):
        d = json.load(open(f))
        if not given and (not isinstance(d, dict) or 'parts' not in d or not all(isinstance(p, dict) and 'summary' in p for p in d['parts'].values())):
            continue
        if '--left' in sys.argv:
            walk(d, os.path.basename(f), lambda t, w: print(f'{w}: {t}') or t if re.search(LEFT, t, re.I) else t)
            continue
        raw, before = open(f).read(), len(changed)
        def hit(t, w):
            at = w.split('/')
            new = proper(t, f, re.sub(r'^(left|right)-', '', d[int(at[1])]['id'] if isinstance(d, list) else at[2] if len(at) > 3 else ''))
            if new != t:
                changed.append({'at': w, 'was': t, 'is': new})
            return new
        walk(d, os.path.basename(f), hit)
        if len(changed) > before and '--dry' not in sys.argv:
            indent = re.match(r'[\{\[]\n( +)', raw)
            open(f + '.new', 'w').write(json.dumps(d, indent=len(indent[1]) if indent else None, ensure_ascii='\\u' in raw) + ('\n' if raw.endswith('\n') else ''))
            os.replace(f + '.new', f)
    if '--left' not in sys.argv:
        for c in changed:
            print(c['at'], '|', c['was'], '->', c['is'])
        print(len(changed), 'texts changed')
