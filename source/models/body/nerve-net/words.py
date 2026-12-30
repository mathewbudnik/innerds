"""The texts of the four new parts and the list of what was read: writes parts.json and sources.json.  python3 words.py
Titles, authors and licences come from meta.json (Europe PMC, fetched by meta.py); entries shared with models/body/nerves are copied from there."""
import json, os, re

HERE = os.path.dirname(os.path.abspath(__file__)); DAY = '2026-12-23'; NEXT = '2026-12-24'
part = lambda id, name, note, facts, *more: dict(id=id, name=name, systems=['nervous'], kind='nerve', status='schematic', note=note, facts=[dict(label=a, value=b, source=c) for a, b, c in facts], sources=list(dict.fromkeys([c for _, _, c in facts] + list(more) + ['bodyparts3d'])))

PARTS = [
    part('nerves-of-the-heart', 'Nerves of the heart', 'The two networks are drawn as a few small knots joined by threads where Gray’s Anatomy places them; in life they are loose meshes that differ from person to person, and the fine branches are drawn by rule.', [
        ('Medical name', 'Cardiac plexus', 'gray'),
        ('Where', 'At the base of the heart: one part under the arch of the aorta, a deeper one in front of the fork of the windpipe', 'gray'),
        ('Made of', 'Vagus branches and nerves from the sympathetic trunks in neck and chest', 'heart-review'),
        ('What it does', 'Its vagus fibers slow the heartbeat, its sympathetic fibers speed it up', 'heart-review'),
        ('On the heart itself', 'More than 800 tiny ganglia, most of them set in the fat on its surface', 'heart-review')]),
    part('solar-plexus', 'Solar plexus', 'The two ganglia are drawn after descriptions; in life their size, number and place differ a lot, and the dense mesh between them is shown by a few threads only.', [
        ('Medical name', 'Celiac plexus', 'gray'),
        ('Where', 'Behind the stomach, around the celiac artery, level with the top of the first lumbar vertebra', 'gray'),
        ('Made of', 'Two large ganglia, one beside each adrenal gland, joined by a dense net of fibers', 'gray'),
        ('Size of the ganglia', '0.5 to 4.5 cm across', 'sp-celiac-ganglia'),
        ('What it does', 'Helps to steer how the gut moves, what it secretes and what it absorbs', 'sp-celiac-ganglia'),
        ('Reaches', 'Liver, stomach, spleen, pancreas and kidneys, along their arteries; adrenal glands', 'gray'),
        ('By way of the kidneys', 'Threads from the nerves round the kidney arteries run on to the testes in men and to the ovaries in women', 'gray')], 'sp-testes', 'sp-ovary'),
    part('nerves-of-the-bowel', 'Nerves of the bowel', 'Drawn as two cords and a few threads on the aorta and along its two bowel arteries; in life they are a mesh on the walls of these arteries, and the branches to the gut are drawn by rule.', [
        ('Medical names', 'Superior and inferior mesenteric plexus', 'gray'),
        ('Where', 'Around the two arteries of the bowel, from the front of the aorta out to the gut', 'gray'),
        ('What they do', 'The upper one helps steer the small bowel: its vessels, juices and movements. Vagus fibers increase the last two', 'sp-small-bowel'),
        ('The lower one', 'Goes to the descending and sigmoid colon and the rectum', 'gray'),
        ('Small bowel', 'Fibers from the spinal cord come with the fifth to eleventh thoracic nerves', 'sp-small-bowel'),
        ('Sigmoid colon', 'Fibers from the spinal cord come from its first two lumbar segments', 'sp-sigmoid')]),
    part('nerves-of-the-pelvis', 'Nerves of the pelvis', 'Drawn after descriptions: a band in front of the lowest lumbar vertebra that parts into a small mesh on each side of the rectum. This body is a man’s, so the branches to the uterus, vagina and clitoris are told in words only.', [
        ('Medical names', 'Hypogastric plexus and pelvic plexus', 'gray'),
        ('Where', 'In front of the lowest lumbar vertebra, then on both sides of the rectum, in women of rectum and vagina', 'gray'),
        ('Bladder', 'Its parasympathetic fibers empty the bladder, its sympathetic fibers let it fill', 'sp-bladder'),
        ('In men', 'Also reaches the prostate, the seminal vesicles, the sperm ducts and the erectile bodies of the penis', 'gray'),
        ('In women', 'Also reaches the uterus, the vagina and the clitoris', 'gray'),
        ('Pain from the uterus', 'Travels to the spinal cord through this network and is felt in the lower back and belly', 'sp-uterus')], 'sp-hypogastric')]

# id: (file in the cache, what it was used for)
READ = {
    'arm-skin': ('31424833', 'Skin areas of the arm'), 'hand-skin': ('31334967', 'Skin areas of the hand'), 'medial-forearm': ('31869102', 'Skin of the inner forearm'), 'medial-arm': ('30969651', 'Skin of the inner upper arm'),
    'cervical-nerves': ('30844163', 'Skin of the neck and shoulder'), 'genitofemoral': ('28613484', 'Skin of the groin and scrotum'), 'ilioinguinal': ('30855844', 'Skin of the groin and the root of the penis'),
    'penis-nerve': ('30247841', 'Skin of the penis'), 'foot-nerves': ('30725977', 'Skin areas of the foot and sole'), 'back-thigh': ('PMC10366308', 'Skin of the back of the thigh, the lower buttock and the outer part of the skin between the legs'), 'supraorbital-block': ('30725622', 'Skin of the forehead'),
    'sp-greater-splanchnic': ('29763202', 'Greater splanchnic nerve: fifth to ninth thoracic ganglion to the celiac ganglion'), 'sp-splanchnic': ('32809339', 'Lesser, lowest, lumbar, sacral and pelvic splanchnic nerves'),
    'sp-hypogastric': ('33620788', 'Pelvic plexus: shape, place, what it reaches'), 'sp-lungs': ('29262068', 'Nerves of the lungs'), 'sp-liver': ('29763190', 'Nerves of the liver'), 'sp-gullet': ('29494119', 'Nerves of the esophagus'),
    'sp-stomach': ('29493959', 'Nerves of the stomach'), 'sp-small-bowel': ('29083773', 'Nerves of the small bowel and what they do'), 'sp-pancreas': ('30422507', 'Nerves of the pancreas'), 'sp-spleen': ('29489170', 'Nerves of the spleen'),
    'sp-celiac-ganglia': ('30844156', 'Celiac ganglia: place, size, what they do'), 'sp-kidney': ('29083631', 'Nerves of the kidneys'), 'sp-sigmoid': ('31751014', 'Nerves of the sigmoid colon'), 'sp-bladder': ('30285360', 'Nerves of the bladder and what they do'),
    'sp-scrotum': ('31751083', 'Skin of the scrotum, front and back'), 'sp-testes': ('29261881', 'Nerves of the testis'), 'sp-ovary': ('31424771', 'Nerves of the ovary'), 'sp-uterus': ('29262069', 'Nerves of the uterus'),
    'cluneal': ('PMC13162110', 'Skin of the buttock from the upper lumbar nerves'), 'lateral-branch': ('PMC13198931', 'Where the side branches of the rib nerves come to the surface'), 'foot-top': ('PMC8178099', 'Skin of the top of the foot'),
    'heart-review': ('PMC8481575', 'Nerves of the heart: what they do, ganglia on the heart'), 'liver-2025': ('PMC12730312', 'Nerves inside the liver follow its arteries'), 'superficial-fascia': ('PMC11818326', 'How skin nerves lie in the fat under the skin'),
    'adductor-entry': ('PMC11663516', 'Where the nerves enter the adductors of the thigh'), 'latissimus-entry': ('PMC8878018', 'Where the nerve enters latissimus dorsi'), 'rhomboid-entry': ('PMC7291336', 'Where the nerve enters the rhomboids'),
    'supraspinatus-entry': ('PMC9143847', 'Where the nerve enters supraspinatus'), 'sartorius-entry': ('PMC8354843', 'Where the nerve enters sartorius'), 'popliteus-entry': ('PMC2998787', 'Where the nerve enters popliteus'), 'masseter-entry': ('PMC7719441', 'Where the nerve enters the masseter'), 'mylohyoid-nerve': ('31536253', 'Nerve to the mylohyoid: where it leaves and how it runs'),
    'zygomatic': ('PMC9324306', 'Where the zygomatic nerve leaves the maxillary nerve and enters the eye socket'), 'third-occipital': ('21495817', 'Where the back branch of C3 comes to the skin'), 'back-branches': ('1925910', 'Where the back branches of the upper thoracic nerves come to the skin')}
OTHERS = {  # opened too; they backed what was already known or gave no number that could be used here
    'sp-thoracodorsal': '30969583', 'sp-medial-pectoral': '32310519', 'sp-dorsal-scapular': '29083775', 'sp-superior-gluteal': '30571029', 'sp-inferior-gluteal': '30422479', 'sp-posterior-auricular': '31334963', 'sp-scalp': '31855392', 'sp-lumbarspinal-archived': '30855906',
    'pectoralis-entry': 'PMC8546509', 'pelvic-wall-entry': 'PMC10771363', 'radial-branches': 'PMC7345276', 'forearm-entry': 'PMC11021685', 'splenius-entry': 'PMC12804200', 'suboccipital-entry': 'PMC9019081', 'hip-adductors-children': 'PMC6587062', 'pectoralis-minor-entry': 'PMC10610843',
    'leg-nerve-model': 'PMC2228306', 'spindle-regions': 'PMC9996071', 'gluteus-entry': 'PMC10813873', 'gastrocnemius-entry': 'PMC10375242', 'soleus-entry': 'PMC12770594', 'tibialis-posterior-entry': 'PMC9373678', 'triceps-entry': 'PMC13817656', 'thenar-entry': 'PMC13216568', 'vastus-lateralis-entry': 'PMC12886935', 'femoral-branches': 'PMC6420329', 'celiac-variants': 'PMC11891612'}
SCARCE = {k: (f, 'Skin branch of the obturator nerve on the inner thigh: in how few bodies it is found; not drawn') for k, f in {'obturator-skin-2026': '41575060', 'obturator-skin-2025': '39971389', 'obturator-skin-2002': '11812716'}.items()}
LATER = {'back-thigh', 'sp-testes', 'mylohyoid-nerve', 'zygomatic', 'third-occipital', 'back-branches', *SCARCE}      # read on the second day


def main():
    meta = json.load(open(HERE + '/meta.json')); theirs = {s['id']: s for s in json.load(open(HERE + '/../nerves/sources.json'))}; table = json.load(open(HERE + '/table.json'))
    used = {s for r in table for s, _ in r.get('sources', [])} | {r['entrySource'][0] for r in table if 'entrySource' in r} | {s for p in PARTS for s in p['sources']}; out = []
    for i in sorted(used - set(READ), key=lambda i: i != 'gray'): s = theirs[i]; out.append({**s, 'used_for': 'Skin areas, muscle branches and organ plexuses, by page, with its plates 784, 797, 798, 801, 802, 811 to 814, 820, 825, 826, 830, 831 and 834' if i == 'gray' else s['used_for'], 'credit': s.get('credit') or {'gray': 'Henry Gray, edited by Warren H. Lewis', 'bodyparts3d': 'BodyParts3D, © The Database Center for Life Science licensed under CC Attribution 4.0 International'}[i]})
    out.append(dict(id='corniani-saal', title='Tactile innervation densities across the whole body (Journal of Neurophysiology, 2020)', url='https://doi.org/10.1152/jn.00313.2020', licence='CC BY 4.0', credit='Corniani G, Saal HP', used_for='How closely the ends of the twigs lie in each region of the skin (Table 1)', checked=DAY))
    for i, (f, why) in {**READ, **SCARCE, **{k: (f, 'Read for comparison; no number of it stands on the map') for k, f in OTHERS.items()}}.items():
        m = meta[f]; pmc = f.startswith('PMC'); pearls = bool(m.get('nbk')); a = [x.strip() for x in m['authors'].rstrip('.').split(',')]; lic = (m['licence'] or '').upper().replace('CC BY-', 'CC BY-') if not pearls else 'CC BY-NC-ND 4.0'
        out.append(dict(id=i, title=f"{m['title'].rstrip('.')} ({'StatPearls' if pearls else m['journal'].split(' : ')[0] + ', ' + m['year']})", url=f'https://pmc.ncbi.nlm.nih.gov/articles/{f}/' if pmc else f'https://europepmc.org/article/MED/{f}', licence=lic or ('not stated; read for facts only' if pmc else 'not stated; only the abstract was read, for facts'), credit=', '.join(a[:3]) + (' and others' if len(a) > 3 else ''), used_for=why, checked=NEXT if i in LATER else DAY))
    for s in out: s['accessed'] = s.get('checked', DAY)
    ids = [s['id'] for s in out]; assert len(ids) == len(set(ids)) and used <= set(ids), used - set(ids)
    text = ' '.join(x for p in PARTS for x in [p['name'], p['note'], *(v for f in p['facts'] for v in (f['label'], f['value']))]); assert not re.search('[–—]| - ', text)
    json.dump(out, open(HERE + '/sources.json', 'w'), indent=1, ensure_ascii=False); own = json.load(open(HERE + '/summaries.json')); json.dump([{**p, 'summary': own[p['id']]} for p in PARTS], open(HERE + '/parts.json', 'w'), indent=1, ensure_ascii=False); print(len(PARTS), 'parts,', len(out), 'sources,', len(used), 'of them behind a row or a fact')


if __name__ == '__main__': main()
