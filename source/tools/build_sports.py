#!/usr/bin/env python3
"""web/sports.json from the checked research (research/home-sports-result-2026-12-29.json): what the second reader mended counts.
   python3 tools/build_sports.py"""
import json, pathlib, re
root = pathlib.Path(__file__).resolve().parent.parent
raw = json.loads((root / 'research/home-sports-result-2026-12-29.json').read_text())
verdict = {(v['subject'], v['id']): v for c in raw['checks'] for v in c['verdicts']}
sources, facts, same = {}, {}, {}
for s in raw['facts']:
    own = {}
    for q in s['sources']:
        key = (q.get('doi') or q['url']).lower().replace('https://doi.org/', '')
        own[q['id']] = same.setdefault(key, q['id'].replace('-', ''))
        sources.setdefault(own[q['id']], {k: re.sub(r' \(cross-check only.*\)$', '', q[k]) for k in ('title', 'authors', 'journal', 'year', 'doi', 'url') if q.get(k)}) # a note of the reader, not of the title
    for f in s['facts']:
        v = verdict[(s['subject'], f['id'])]
        assert v['verdict'] in ('holds', 'fix'), f['id']
        new = v if v['verdict'] == 'fix' else {}
        facts[f['id']] = {'title': f.get('title', ''), 'text': new.get('text') or f['text'], 'ids': new.get('ids') or f['ids'], 'source': own[f['source']], 'read': f['read'], 'doubt': f.get('doubt', '')}
# Two facts the second reader wrote anew from other papers, which stand only in "why" and "notes".
sources |= {
  'runer2023': {'title': 'Current trends in graft choice for anterior cruciate ligament reconstruction - part I: anatomy, biomechanics, graft incorporation and fixation', 'authors': 'Runer A, Keeling L, Wagala N, Nugraha H, Özbek EA, Hughes JD, Musahl V', 'journal': 'Journal of Experimental Orthopaedics', 'year': '2023', 'doi': '10.1186/s40634-023-00600-4', 'url': 'https://pmc.ncbi.nlm.nih.gov/articles/PMC10067784/'},
  'nhan2021': {'title': 'Using the Remnant Anterior Cruciate Ligament to Improve Knee Stability: Biomechanical Analysis Using a Cadaveric Model', 'authors': 'Nhan DT, Belkoff SM, Singh P, Sullivan BT, Klyce W, Lee RJ', 'journal': 'Orthopaedic Journal of Sports Medicine', 'year': '2021', 'doi': '10.1177/2325967121996487', 'url': 'https://pmc.ncbi.nlm.nih.gov/articles/PMC8033398/'},
  'begum2020': {'title': 'The management of proximal rectus femoris avulsion injuries', 'authors': 'Begum FA, Kayani B, Chang JS, Tansey RJ, Haddad FS', 'journal': 'EFORT Open Reviews', 'year': '2020', 'doi': '10.1302/2058-5241.5.200055', 'url': 'https://pmc.ncbi.nlm.nih.gov/articles/PMC7722942/'}}
facts['acl-what'] |= {'source': ['runer2023', 'nhan2021'], 'read': 'full text; abstract'} # what it does, and the numbers
facts['quadriceps-what']['source'] = 'begum2020'
# Titles: one the second reader turned down in "notes", and two that stand under the head "How often".
for k, title in {'soccer-muscles-cut-knee': 'Changing direction, forces at the knee', 'soccer-about-women': 'Women', 'soccer-about-men': 'Men'}.items(): facts[k]['title'] = title
# The days lost to a torn ligament stand under "How serious it can be" too, for basketball as well; here they are said once more, shorter.
facts['acl-share-soccer']['text'] = "In 15 elite women's soccer teams in Europe, tears of this ligament were only 2% of all injuries over four seasons, but no other injury cost as much playing time."
# Signs, severity and when to get help, four more injuries, and basketball: written in our own words from the papers and NHS pages named there.
more = json.loads((root / 'tools/sports_signs.json').read_text())
assert not set(more['facts']) & set(facts) and not set(more['sources']) & set(sources)
sources |= more['sources']; facts |= {k: f | {'doubt': ''} for k, f in more['facts'].items()}
SPOT = {'Head and face': 'frontal-bone', 'Knee': 'left-knee-joint', 'Ankle': 'left-ankle-joint', 'Shoulder': 'left-shoulder-joint', 'Hip and groin': 'left-hip-joint', 'Hand and wrist': 'left-wrist-joint', 'Thigh': 'left-rectus-femoris', 'Lower leg': 'left-tibia', 'Foot and toes': 'left-second-metatarsal-bone', 'Foot': 'left-second-metatarsal-bone', 'Trunk': 'sternum'}
def both(*names): return [f'{side}-{name}' for name in names for side in ('left', 'right')]
FOOT = ['foot-bones', 'foot-muscles', *both('plantar-aponeurosis')]
AREA = { # what an area lights, the same in every sport
  'Head and face': ['skull', 'brain'],
  'Knee': both('patella', 'medial-meniscus', 'lateral-meniscus', 'anterior-cruciate-ligament', 'posterior-cruciate-ligament', 'tibial-collateral-ligament', 'fibular-collateral-ligament', 'patellar-ligament', 'suprapatellar-bursa', 'prepatellar-bursa', 'infrapatellar-bursa'),
  'Ankle': ['lateral-ankle-ligaments', *both('talus', 'deltoid-ligament', 'anterior-tibiofibular-ligament', 'posterior-tibiofibular-ligament')],
  'Hip and groin': ['pelvis', 'thigh-inner', 'iliopsoas', *both('hip-joint-capsule', 'iliofemoral-ligament', 'pubofemoral-ligament', 'ischiofemoral-ligament', 'inguinal-ligament')],
  'Thigh': ['thigh-front', 'hamstrings', *both('femur')], 'Lower leg': ['lower-leg-front', 'lower-leg-outer', 'lower-leg-back', *both('tibia', 'fibula')], 'Foot and toes': FOOT, 'Foot': FOOT}
ACHILLES = {('running', 'Ankle'), ('soccer', 'Lower leg')} # where the studies count the tendon
# id, title, area, the medical name where the title is the everyday one, and what else people call it or type
INJURIES = [
  ('ankle', 'Sprained ankle', 'Ankle', 'Lateral ankle sprain', ['ankle sprain', 'twisted ankle', 'rolled ankle']),
  ('acl', 'ACL tear', 'Knee', 'Anterior cruciate ligament tear', ['torn ACL', 'ACL injury', 'ACL rupture', 'cruciate ligament tear']),
  ('meniscus', 'Meniscus tear', 'Knee', '', ['torn meniscus', 'torn knee cartilage']),
  ('pfp', "Runner's knee", 'Knee', 'Patellofemoral pain', ['patellofemoral pain syndrome', 'knee pain', 'kneecap pain']),
  ('hamstring', 'Pulled hamstring', 'Thigh', 'Hamstring strain', ['torn hamstring', 'hamstring tear', 'thigh strain']),
  ('quadriceps', 'Pulled quadriceps', 'Thigh', 'Quadriceps strain', ['pulled quad', 'quad strain', 'quad tear', 'thigh strain']),
  ('adductor', 'Groin strain', 'Hip and groin', 'Adductor strain', ['pulled groin', 'groin pull', 'groin pain']),
  ('achilles', 'Achilles tendinopathy', 'Lower leg', '', ['Achilles tendonitis', 'Achilles tendinitis', 'Achilles pain']),
  ('mtss', 'Shin splints', 'Lower leg', 'Medial tibial stress syndrome', ['MTSS', 'shin pain']),
  ('shoulder', "Swimmer's shoulder", 'Shoulder', '', ['shoulder pain']),
  ('itb', 'IT band syndrome', 'Knee', 'Iliotibial band syndrome', ['ITB', 'ITB syndrome', 'knee pain']),
  ('bone', 'Bone stress injury', 'Lower leg', 'Stress reaction or stress fracture', ['stress fracture', 'stress reaction', 'shin pain', 'groin pain', 'heel pain']),
  ('plantar', 'Plantar fasciitis', 'Foot and toes', '', ['heel pain', "jogger's heel"]),
  ('concussion', 'Concussion', 'Head and face', '', ['head injury', 'hit to the head'])]
ALSO_FIND = {'achilles': [{'words': ['achilles rupture', 'torn achilles', 'achilles tear'], 'name': 'Achilles tendon: signs of a tear'}]} # another injury that its card warns of; the search shows it by this name, not as one more name of the first
BESIDE = {'mtss': ['left-soleus', 'left-tibialis-posterior']} # muscles that start on the bone, shown beside it; what stands before it turns to glass
def row(area, value, id, care=None): return {'area': area, 'value': value, 'spot': SPOT[area], 'fact': id} | ({'care': care} if care else {})
def of(prefix): return [k for k in facts if k.startswith(prefix)]
def care(id): return [j for k in of(f'{id}-care') for j in ([k, 'care-drive'] if facts[k]['text'].startswith('Get emergency care') else [k])]
sports = [
  {'id': 'running', 'title': 'Running', 'same': ['jogging'], 'about': ['running-about-how-often', 'running-site-ultramarathon'], 'muscles': of('running-muscle-'), 'counts': [
    {'id': 'runners', 'label': 'Runners', 'who': 'Novice to elite runners in 19 studies that followed them over time. Ultramarathon runners are left out.', 'unit': 'share', 'source': facts['running-site-knee']['source'], 'rows': [
      row('Knee', 26.2, 'running-site-knee'), row('Ankle', 19.0, 'running-site-ankle'), row('Lower leg', 16.6, 'running-site-lower-leg'), row('Foot and toes', 13.5, 'running-site-foot'), row('Hip and groin', 11.3, 'running-site-hip', ['bone-care', 'care-drive', 'bone-care-3', 'bone-care-4', 'bone-care-child']), row('Thigh', 8.0, 'running-site-thigh')]}]},
  {'id': 'soccer', 'title': 'Soccer', 'same': ['football'], 'about': ['soccer-about-women', 'soccer-about-men', 'soccer-about-concussion', 'soccer-diagnoses-men', 'soccer-share-knee-women-older'], 'muscles': of('soccer-muscles-'), 'counts': [
    {'id': 'women', 'label': 'Women', 'who': '15 elite teams in Europe over four seasons. 1,527 injuries.', 'unit': 'share', 'source': facts['soccer-share-thigh-women']['source'], 'rows': [
      row('Thigh', 27, 'soccer-share-thigh-women'), row('Knee', 18, 'soccer-share-knee-women'), row('Ankle', 14, 'soccer-share-ankle-women'), row('Lower leg', 11, 'soccer-share-lower-leg-women'), row('Hip and groin', 10, 'soccer-share-hip-groin-women'), row('Foot and toes', 6, 'soccer-share-foot-women')]},
    {'id': 'men', 'label': 'Men', 'who': 'Professional players, many studies pooled. Injuries of the lower limb for every 1,000 hours of play and training.', 'unit': 'rate', 'source': facts['soccer-share-thigh-men']['source'], 'rows': [
      row('Thigh', 1.8, 'soccer-share-thigh-men'), row('Knee', 1.2, 'soccer-share-knee-men'), row('Ankle', 1.1, 'soccer-share-ankle-men'), row('Hip and groin', 0.9, 'soccer-share-hip-groin-men'), row('Lower leg', 0.8, 'soccer-share-lower-leg-men'), row('Foot and toes', 0.4, 'soccer-share-foot-men')]}]},
  {'id': 'basketball', 'title': 'Basketball', 'about': ['basketball-about-women', 'basketball-about-men'], 'muscles': of('basketball-muscle-'), 'counts': [
    {'id': 'women', 'label': 'Women', 'who': 'College teams in the United States, 2014 to 2019. 2,980 injuries.', 'unit': 'share', 'source': 'lempke2021', 'rows': [
      row('Ankle', 19.0, 'basketball-site-ankle'), row('Knee', 17.2, 'basketball-site-knee'), row('Head and face', 14.2, 'basketball-site-head'), row('Lower leg', 8.2, 'basketball-site-lower-leg'), row('Hand and wrist', 8.1, 'basketball-site-hand'), row('Foot', 7.2, 'basketball-site-foot')]},
    {'id': 'men', 'label': 'Men', 'who': 'College teams in the United States, 2014 to 2019. 3,481 injuries.', 'unit': 'share', 'source': 'morris2021', 'rows': [
      row('Ankle', 22.2, 'basketball-site-ankle'), row('Knee', 13.0, 'basketball-site-knee'), row('Head and face', 11.3, 'basketball-site-head'), row('Hand and wrist', 10.1, 'basketball-site-hand'), row('Foot', 7.0, 'basketball-site-foot'), row('Trunk', 7.0, 'basketball-site-trunk')]}]},
  {'id': 'swimming', 'title': 'Swimming', 'about': ['swim-about-rate', 'swim-share-shoulder'], 'muscles': of('swim-muscle-'), 'counts': [
    {'id': 'women', 'label': 'Women', 'who': 'College swimmers in the United States, 2009 to 2014.', 'unit': 'share', 'source': facts['swim-site-shoulder']['source'], 'rows': [
      row('Shoulder', 36.8, 'swim-site-shoulder'), row('Trunk', 17.5, 'swim-site-trunk'), row('Knee', 11.1, 'swim-site-knee'), row('Hip and groin', 5.9, 'swim-site-hip'), row('Foot', 5.3, 'swim-site-foot'), row('Hand and wrist', 2.3, 'swim-site-hand')]},
    {'id': 'men', 'label': 'Men', 'who': 'College swimmers in the United States, 2009 to 2014.', 'unit': 'share', 'source': facts['swim-site-shoulder']['source'], 'rows': [
      row('Shoulder', 34.7, 'swim-site-shoulder'), row('Trunk', 16.1, 'swim-site-trunk'), row('Knee', 8.9, 'swim-site-knee'), row('Hand and wrist', 8.9, 'swim-site-hand'), row('Foot', 5.7, 'swim-site-foot'), row('Hip and groin', 4.8, 'swim-site-hip')]}]}]
for s in sports:
    for c in s['counts']:
        for r in c['rows']:
            if r['area'] in AREA: facts[r['fact']]['ids'] = AREA[r['area']] + (both('achilles-tendon') if (s['id'], r['area']) in ACHILLES else [])
KNOWN = {'running': 'running', 'soccer': 'soccer', 'basketball': 'basketball', 'swimming': 'swimming'}
injuries = []
for id, title, area, medical, others in INJURIES:
    what, how, share = of(f'{id}-what'), of(f'{id}-how'), of(f'{id}-share')
    by = {s: [k for k in share if s in k] for s in KNOWN}
    ids = list(dict.fromkeys(i for k in what for i in facts[k]['ids']))
    injuries.append({'id': id, 'title': title, 'medical': medical, 'same': [n for n in [medical, *others] if n], 'beside': BESIDE.get(id, []), 'area': {s: 'Ankle' if (id, s) == ('achilles', 'running') else area for s, k in by.items() if k}, 'ids': ids, # the review of runners counts the Achilles tendon with the ankle
        'what': what, 'how': how, 'signs': of(f'{id}-signs'), 'grade': of(f'{id}-grade'), 'care': care(id), 'share': {s: k for s, k in by.items() if k}} | ({'alsoFind': ALSO_FIND[id]} if id in ALSO_FIND else {}))
    for k in share: assert any(s in k for s in KNOWN), k
manifest = json.loads((root / 'web/body/manifest.json').read_text()); groups = {g['id'] for g in json.loads((root / 'web/study.json').read_text())['groups']}
have = groups | {p['id'] for p in manifest['parts']} | {p['id'] for p in manifest['points']}
for k, f in facts.items():
    for i in f['ids']: assert i in have, (k, i)
for i in injuries:
    for b in i['beside']: assert b in have, b
facts['soccer-about-concussion']['to'] = {'sport': 'basketball', 'row': 'concussion', 'text': 'Signs of a concussion and when to get help'} # its card stands there
print('spots not in the model:', sorted({r['spot'] for s in sports for c in s['counts'] for r in c['rows']} - have))
used = {k for s in sports for k in s['about'] + s['muscles'] + [r['fact'] for c in s['counts'] for r in c['rows']]} | {k for i in injuries for k in i['what'] + i['how'] + i['signs'] + i['grade'] + i['care'] + sum(i['share'].values(), [])}
print('facts not used:', sorted(set(facts) - used)); print('doubts:', sum(bool(facts[k]['doubt']) for k in used))
keep = {k: {a: b for a, b in facts[k].items() if a != 'doubt'} for k in facts if k in used}
cited = {k for f in keep.values() for k in ([f['source']] if isinstance(f['source'], str) else f['source'])} | {c['source'] for s in sports for c in s['counts']}
(root / 'web/sports.json').write_text(json.dumps({'checked': '2026-12-30', 'sports': sports, 'injuries': injuries, 'facts': keep, 'sources': {k: v for k, v in sources.items() if k in cited}}, ensure_ascii=False, indent=1) + '\n')
print(len(keep), 'facts', len(cited), 'sources', len(injuries), 'injuries')
for t in keep.values():
    for x in [t['text'], *t.get('list', [])]:
        if re.search('[–—]', x): print('dash:', x[:80])
