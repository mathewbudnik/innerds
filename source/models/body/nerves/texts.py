"""Writes parts.json: the names, notes and facts of the 60 nerve parts.

    python3 models/body/nerves/texts.py            (build.py runs it last)

Every fact names an entry of sources.json. {side} stands for left or right; a pair (left, right) gives each side its own words.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
MEN = 'on average in 51 men'

# id: (name, what is approximate, [(label, value, source)], further sources of its course and size)
ONE = {
    'spinal-cord': ('Spinal cord', 'Its widths are published averages for each segment and its course follows the canal of these vertebrae; it was made to end at the first lumbar vertebra, the commonest place.',
        [('Length', 'About 45 cm in men and 43 cm in women', 'sp-cordmorph'), ('Where it ends', 'Most often beside the first lumbar vertebra: in 288 of 629 healthy adults', 'conus-level'), ('Width', '13.3 mm at its widest, in the neck, and 8.3 mm in the middle of the back', 'frostell')], 'sp-cord sp-conus'),
    'cauda-equina': ('Cauda equina', 'Each root is drawn as one smooth strand in a chosen place inside the canal; in life a root is a bundle of finer threads.',
        [('What it is', 'The long roots of the lower spinal nerves, running on inside the spine below the end of the cord', 'sp-lumbarspinal'), ('Why the roots are so long', 'After the third month in the womb the spine grows faster than the cord', 'sp-cord'), ('Thread at the end', 'A strand about 20 cm long, the filum terminale, ties the tip of the cord to the tail bone', 'gray')], 'rootlets-model sp-conus'),
}
TWO = {
    'cervical-spinal-nerves': ('cervical spinal nerves', 'They leave through the gaps between these vertebrae, and most of their branches to the back are only short stumps; only the fifth to seventh have published widths, and the others were chosen to match.',
        [('How many', 'Eight on each side, although the neck has only seven vertebrae', 'sp-lumbarspinal'), ('Where they leave the spine', 'Seven above the vertebra of the same number, the eighth below the seventh vertebra', 'sp-spinalnerves'), ('What they form', 'The upper four join in the cervical plexus, the lower four in the brachial plexus', 'gray')], 'bp-mri'),
    'thoracic-spinal-nerves': ('thoracic spinal nerves', 'They leave through the gaps between these vertebrae, and their branches to the back are only short stumps; no published width was found for them so close to the spine, so it was chosen.',
        [('How many', 'Twelve on each side, each leaving below the vertebra of the same number', 'sp-spinalnerves'), ('What they become', 'Their front branches run between the ribs as the intercostal nerves', 'gray'), ('The first one', 'Sends the larger part of its front branch up to the arm', 'gray')], 'sp-intercostal'),
    'lumbar-spinal-nerves': ('lumbar spinal nerves', 'Their swellings have published widths and sit in the gaps between these vertebrae; the branches to the back are only short stumps.',
        [('How many', 'Five on each side', 'sp-spinalnerves'), ('Width', 'The swelling on the fifth is the widest, about 6.5 mm', 'drg-loc'), ('What they form', 'The first four join in the lumbar plexus; part of the fourth and all of the fifth run on to the sacral plexus', 'gray')], 'sp-lumbarspinal ls-mrn'),
    'sacral-spinal-nerves': ('sacral and coccygeal nerves', 'This sacrum has no hollow canal, so the nerves pass through its solid bone to reach its holes; the widths below the second nerve were chosen.',
        [('How many', 'Five on each side, with one small coccygeal nerve below them', 'sp-spinalnerves'), ('Where they leave the spine', 'The front branches of the upper four pass through the front holes of the sacrum', 'gray'), ('Width', 'The root of the second is about 3 mm by 3.5 mm', 's2-pudendal')], 'ls-mrn'),
    'cervical-plexus': ('cervical plexus', 'Its loops and skin branches follow descriptions and the muscles of this neck; most widths were chosen, and the branches to the neck muscles are left out.',
        [('Made of', 'The front branches of the upper four neck nerves, joined in three loops', 'gray'), ('What it does', 'Gives feeling to the skin of the neck and part of the scalp, and moves neck muscles and the diaphragm', 'sp-spinalnerves'), ('Cross-section', 'Its branch to the skin round the ear measures 0.8 mm² on average, in 40 adults', 'gan-us')], 'sp-occipital'),
    'phrenic-nerve': ('phrenic nerve', "It was laid between this body's own vessels, heart and diaphragm after published descriptions, and comes out about 5 cm shorter than the published average.",
        [('What it does', 'Carries all the signals that move the diaphragm', 'sp-phrenic'), ('Length', ('On average 33 cm on the left, 3 cm more than on the right', 'On average 30 cm on the right, 3 cm less than on the left'), 'phrenic-diam'), ('Where it begins', 'At the third to fifth neck nerves', 'sp-phrenic')], 'phrenic-scalene gray'),
    'brachial-plexus': ('brachial plexus', 'The common pattern, with the nerves to the shoulder blade, the side of the chest and the skin of the inner forearm; the widths of its trunks and cords were chosen, and smaller branches are left out.',
        [('Made of', 'The front branches of the lower four neck nerves and the first thoracic nerve', 'sp-brachplex-hn'), ('How it is built', 'The roots join into three trunks, the trunks divide, and the parts regroup into three cords', 'sp-brachplex-hn'), ('What it serves', 'Movement and feeling of the whole arm', 'sp-brachplex-hn')], 'gray sp-brachplex infraclav-us bae-upper intercostal-diam sp-forearm'),
    'musculocutaneous-nerve': ('musculocutaneous nerve', 'Laid through these muscles and under the skin of this forearm after published descriptions; its finer branches are left out.',
        [('What it does', 'Bends the elbow: it moves the biceps, the brachialis and the coracobrachialis', 'sp-musculocut'), ('Through a muscle', "Enters the coracobrachialis on average 5.6 cm from that muscle's origin at the shoulder blade", 'sp-musculocut'), ('Cross-section', f'4.2 mm² in the armpit, {MEN}', 'bae-upper')], 'gray sp-armnerves lacn-transfer'),
    'axillary-nerve': ('axillary nerve', "It follows this body's own artery round the bone and so lies about 1 cm nearer to the tip of the shoulder than the published average.",
        [('What it does', 'Raises the arm sideways through the deltoid muscle', 'sp-axillary'), ('Where to find it', 'On average 7.1 cm from the outer edge of the shoulder tip, anywhere from 5.2 to 9.0 cm', 'axillary-mri'), ('Width', 'About 3 mm', 'axillary-transfer')], 'gray axillary-dist'),
    'radial-nerve': ('radial nerve', "It follows this body's own artery behind the upper arm bone and so crosses that bone a little lower than the published average.",
        [('What it does', 'Moves the muscles on the back of the upper arm and forearm and those that straighten the wrist and hand', 'sp-radial'), ('Its groove', 'Begins on average 10 cm below the top of the upper arm bone and is about 4.4 cm long', 'radial-humerus'), ('Cross-section', f'7.2 mm² in the groove, {MEN}', 'bae-upper')], 'gray sp-armnerves sp-forearm pacn-course'),
    'median-nerve': ('median nerve', "It follows this body's arteries and passes under the band of this wrist; most of its branches to single muscles are left out.",
        [('What it feels', 'The palm side of the thumb, the index and middle fingers and half of the ring finger', 'sp-median'), ('At the wrist', 'It shares the carpal tunnel with nine tendons', 'sp-median'), ('Cross-section', f'9.7 mm² at the wrist, {MEN}', 'bae-upper')], 'gray sp-ain bedewi-upper taiwan-csa brazil-csa'),
    'ulnar-nerve': ('ulnar nerve', "It follows this body's vessels and passes behind the inner bump of this elbow; its branches to the forearm muscles are left out.",
        [('What it feels', 'The little finger and the neighbouring half of the ring finger', 'gray'), ('Weak spot', 'It is trapped most often at the elbow, in the tunnel behind the inner bump of the upper arm bone', 'sp-ulnar'), ('Cross-section', f'8.0 mm² behind the inner bump of the elbow, {MEN}', 'bae-upper')], 'bedewi-upper taiwan-csa brazil-csa'),
    'intercostal-nerves': ('intercostal and subcostal nerves', "Each was placed below this body's artery or, where there is none, below its rib; how high each one ends in front was spread evenly between two published levels.",
        [('Place', 'Under the rib, below its artery, with the vein above both', 'sp-intercostal'), ('Levels', 'The fourth serves the skin at the nipple, the tenth the skin at the navel', 'sp-dermatomes'), ('Width', 'About 1.3 mm at the side of the chest', 'intercostal-diam')], 'gray sp-abdwallnerves lcb-intercostal'),
    'lumbar-plexus': ('lumbar plexus', "Shown with the nerves to the lower belly wall and groin and laid inside this body's psoas muscle at published depths; the pattern differs between people, and most widths were chosen.",
        [('Made of', 'The front branches of the first four lumbar nerves', 'gray'), ('Where it lies', 'Inside the back part of the psoas, the muscle beside the lower spine', 'sp-lumbarplexus'), ('Its largest nerve', 'The femoral nerve', 'sp-femoral')], 'lumbar-psoas sp-postabdwall sp-abdwallnerves ilioinguinal-var'),
    'femoral-nerve': ('femoral nerve', "Shown with the saphenous nerve, its long skin branch to the ankle; its muscle branches are reduced to three.",
        [('What it does', 'Straightens the knee and helps to bend the hip', 'sp-femoral'), ('What it feels', 'The front and inner side of the thigh and the inner side of the lower leg', 'sp-femoral'), ('Cross-section', f'32.4 mm² at the groin, {MEN}', 'bae-lower')], 'gray sp-saphenous femoral-saphenous-loc'),
    'obturator-nerve': ('obturator nerve', 'Laid from published landmarks between the inner thigh muscles of this body; no published width was found, so it was chosen.',
        [('What it does', 'Pulls the thigh inwards', 'sp-obturator'), ('Where it leaves the pelvis', 'About 17 mm to the outer side of the pubic tubercle and 27 mm below it', 'obturator-diam')], 'gray'),
    'lateral-femoral-cutaneous-nerve': ('lateral femoral cutaneous nerve', 'Laid from published landmarks under the skin of this thigh; where it passes the hip bone differs a good deal between people, and above the groin the bowel of this body covers a part of it.',
        [('What it does', 'Feeling only: the skin on the front and outer side of the thigh', 'sp-lfcn'), ('Where to find it', 'On average 15.6 mm from the front point of the hip bone', 'lfcn-us'), ('When it is pinched', 'Tight clothing, among other things, can leave the outer thigh numb or burning (meralgia paresthetica)', 'sp-lfcn')], 'gray bae-lower'),
    'sacral-plexus': ('sacral plexus', 'Shown with the nerves to the buttock and the skin nerve down the back of the thigh; it presses up to 2 mm into a vein that lies close to the bone here, and most widths were chosen.',
        [('Made of', 'The fifth and part of the fourth lumbar nerve and the first three sacral nerves', 'gray'), ('Where it lies', 'On the back wall of the pelvis, in front of the piriformis muscle', 'gray'), ('What it becomes', 'Its main band runs on as the sciatic nerve', 'gray')], 'ls-mrn sciatic-bif'),
    'sciatic-nerve': ('sciatic nerve', 'The common course, laid below this piriformis muscle and down the back of the thigh; in 10 to 15 of 100 legs it leaves the pelvis in another pattern.',
        [('Rank', 'The largest nerve of the body', 'sp-sciatic'), ('Cross-section', f'57 mm² low in the thigh, {MEN}', 'bae-lower'), ('Where it divides', 'In the thigh in 51 of 56 legs, and then on average 8.7 cm above the knee, anywhere from 2.8 to 22 cm', 'sciatic-bif')], 'gray sciatic-loc'),
    'tibial-nerve': ('tibial nerve', "Shown with the two nerves of the sole and their toe branches; it follows this body's vessels, and below the knee it cuts through the edge of the soleus muscle, which has an arch for it in life.",
        [('What it does', 'Bends the foot and toes down and gives feeling to the sole', 'sp-tibial'), ('At the ankle', 'On average 2.4 cm from the inner ankle bone in men', 'tibial-retromal'), ('Cross-section', f'27.4 mm² behind the knee and 16.8 mm² at the ankle, {MEN}', 'bae-lower')], 'gray tibial-ankle sp-foot bedewi-lower'),
    'common-fibular-nerve': ('common fibular nerve', 'Shown with its deep and superficial branches and laid round the neck of this fibula after published landmarks; the deep one follows descriptions, not the front artery of this shin, which runs through a muscle, and the branches on the foot show one common pattern.',
        [('Where to find it', 'It crosses the fibula on average 29 mm below the top of that bone', 'cfn-landmark'), ('When it is injured', 'The foot can no longer be lifted, which is called foot drop', 'sp-comfib'), ('Cross-section', f'13.2 mm² at the head of the fibula, {MEN}', 'bae-lower')], 'gray cfn-us cfn-dist sp-deepfib sp-supfib sp-foot'),
    'sural-nerve': ('sural nerve', "It runs beside this body's small saphenous vein; where its two roots meet differs between people.",
        [('What it does', 'Feeling only: the lower calf, the heel and the outer side of the foot', 'sp-sural'), ('Width', 'On average 2.5 mm', 'sural-diam'), ('Spare part', 'Surgeons often use a piece of it to bridge a gap in another nerve', 'sp-sural')], 'gray bae-lower'),
    'pudendal-nerve': ('pudendal nerve', "Laid round the spine of this hip bone and along the inner wall of the pelvis after descriptions; only its last stretch follows an artery that this body has, and it presses up to 3 mm into the pelvic floor.",
        [('What it does', 'Works the outer ring muscles of the anus and the urethra', 'sp-pudendal'), ('Where it begins', 'At the second to fourth sacral nerves', 'sp-pudendal'), ('Width', 'About 2.9 mm', 'pudendal-diam')], 'gray s2-pudendal pudendal-canal'),
    'facial-nerve': ('facial nerve', 'Laid from published landmarks and under the skin of this face; its branches show one common pattern, and they differ from person to person.',
        [('What it does', 'Moves the muscles of facial expression', 'sp-cn7'), ('How it divides', 'Eighteen of 22 nerves split into two main branches', 'facial-trunk'), ('Where to find it', 'Its trunk lies on average 12.5 mm from the tip of the bone behind the ear', 'facial-trunk')], 'gray sp-facial frontal-branch mmn crani-mrn'),
    'trigeminal-nerve': ('trigeminal nerve', "Its second and third divisions were laid through the holes and canals of this skull; the first is the body's own nerve in the eye socket, and the branches to chewing muscles and upper teeth are left out.",
        [('Rank', 'The largest of the cranial nerves', 'sp-cn5'), ('What it does', 'Gives feeling to the face and moves the chewing muscles', 'sp-cn5'), ('Exit on the chin', 'On average 26.5 mm from the midline and 15.5 mm above the lower edge of the jaw', 'mental-foramen')], 'gray sp-maxillary sp-mandibular sp-alveolar sp-mental sp-lingual sp-buccal sp-auriculotemporal crani-mrn lingual-ian iof'),
    'vagus-nerve': ('vagus nerve', "It follows this body's neck vessels, gullet and stomach, bridging a stretch high in the neck where the source has no vessels; the small branches to throat, heart and lungs are left out.",
        [('Rank', 'The longest cranial nerve', 'sp-cn10'), ('Detour', ('Its branch to the voice box loops under the arch of the aorta and climbs back up', 'Its branch to the voice box leaves it near the subclavian artery and climbs back up'), 'sp-cn10'), ('Cross-section', ('1.9 mm² in the neck, a little less than the right one', '2.1 mm² in the neck, a little more than the left one'), 'vagus-csa')], 'gray sp-antvagus sp-rln sp-laryngeal rln-diam'),
    'accessory-nerve': ('accessory nerve', 'Laid from published landmarks down the side of this neck; its width was set between two published values that disagree.',
        [('What it does', 'Moves the sternocleidomastoid and the trapezius, two muscles that turn the head and lift the shoulder', 'sp-cn11'), ('Odd course', 'It begins in the neck, climbs into the skull through the large opening at its base and leaves it again', 'sp-cn11'), ('Where to find it', 'At the trapezius, about 2 to 9 cm above the collar bone', 'sp-cn11')], 'gray accessory-us'),
    'greater-occipital-nerve': ('greater occipital nerve', 'Laid through these neck muscles to the place where doctors look for it; its spread over the scalp is a common pattern.',
        [('What it does', 'Feeling only: the back of the scalp', 'sp-occipital'), ('Where doctors look for it', 'About 2 cm below and 2 cm to the side of the bump at the back of the head', 'gon-loc')], 'gray gon-complex crani-mrn'),
    'sympathetic-trunk': ('sympathetic trunk', 'Laid along these ribs and vertebrae; the number and size of its swellings differ between people, and most sizes here were chosen.',
        [('Extent', 'From the base of the skull to the tail bone', 'gray'), ('What it does', 'Carries signals of the fight-or-flight response, which make the heart beat faster', 'sp-sympathetic'), ('Largest swelling in the neck', 'The upper neck ganglion, on average 28 mm long', 'scg-mri')], 'sp-scg sp-stellate lumbar-trunk'),
}


def part(pid, name, note, facts, more, side=0):
    facts = [{'label': a, 'value': b[side] if isinstance(b, tuple) else b, 'source': s} for a, b, s in facts]
    return {'id': pid, 'name': name, 'systems': ['nervous'], 'kind': 'nerve', 'status': 'schematic', 'note': note, 'facts': facts, 'sources': list(dict.fromkeys([f['source'] for f in facts] + more.split() + ['bodyparts3d']))}


parts = [part(k, *v) for k, v in ONE.items()] + [part(f'{s}-{k}', f'{s.capitalize()} {v[0]}', *v[1:], side=i) for k, v in TWO.items() for i, s in enumerate(('left', 'right'))]
known = {s['id'] for s in json.load(open(f'{HERE}/sources.json'))}; built = set(json.load(open(f'{HERE}/measure.json'))['parts']); cited = {x for p in parts for x in p['sources']}
assert cited == known, (cited - known, known - cited)
assert {p['id'] for p in parts} == built, {p['id'] for p in parts} ^ built
json.dump(parts, open(f'{HERE}/parts.json', 'w'), indent=1, ensure_ascii=False)
print(len(parts), 'parts described with', sum(len(p['facts']) for p in parts), 'facts from', len(known), 'sources')
