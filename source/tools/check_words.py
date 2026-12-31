"""Does every word a person may type find something, and the right thing? From the project root:
    python3 -I tools/check_words.py [folder of the body's page under web, else body]
It looks in the names, also and find of all 17 manifests and in web/study.json (run tools/build_study.mjs first). Matching, as the
search should do it: capitals, hyphens, apostrophes and "of", "the", "a", "and" do not count, nor does a plural; every piece of what is typed must begin
a word of ONE of a part's other names or of its main name ("medial epicondyle of the humerus": Right humerus, medial epicondyle). Ends with 1 if one fails.
WANTED holds, on each line, what it should lead to and the words: a part of the body, page/part, or +group. An id is without its side, as in research/body/study.json."""
import json, os, re, sys
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

WANTED = """
# the words tried for the specification (research/students/spec/words.py)
tibia: shinbone, shin bone
+calf: calf
+abdominal-muscles: abs
rectus-abdominis: six-pack, six pack
+chest-muscles: pecs
latissimus-dorsi: lats
+quadriceps: quads
+glutes: glutes
trapezius: traps
deltoid: delts
+hamstrings: hamstring
+rotator-cuff: rotator cuff
+skull: skull
mandible: jawbone
female/uterus: womb, uterus
female/fallopian-tube: fallopian, uterine tube
ulnar-nerve: funny bone
+carpal-tunnel: carpal tunnel
carpal-tunnel: carpal tunnel
medial-meniscus: meniscus
greater-trochanter: greater trochanter
ischial-tuberosity: ischial tuberosity, sit bone
hip-bone: hip bone
olecranon: olecranon
shoulder-joint: glenohumeral
sacral-plexus: superior gluteal nerve
common-fibular-nerve: deep fibular nerve, peroneal nerve
femoral-nerve: saphenous nerve
eye-socket-nerves: oculomotor, trochlear nerve
foot-arteries: dorsalis pedis
femoral-artery: deep femoral artery
larynx-muscles: cricothyroid
erector-spinae: iliocostalis, longissimus
tongue: genioglossus, hyoglossus
sacrum: tailbone
+spine: backbone, vertebra
trachea: windpipe
esophagus: food pipe
larynx: voice box, adam's apple
patella: kneecap
clavicle: collarbone
scapula: shoulder blade
sternum: breastbone
femur: thighbone, thigh bone
humerus: upper arm bone
calcaneus: heel bone
+ankle-joint: ankle
+shoulder-joint: shoulder
+hip-joint: hip
+elbow-joint: elbow
+wrist-joint: wrist
superior-vena-cava: vena cava
jugular-vein: jugular
carotid-artery: carotid
basilic-vein: median cubital
appendix: appendix
+large-intestine: colon, large intestine
+small-intestine: small intestine
palatine-tonsil: tonsil
pharynx: adenoids
achilles-tendon: achilles, calcaneal tendon
patellar-ligament: patellar tendon
anterior-cruciate-ligament: acl
iliotibial-tract: it band
+thigh-inner: groin
+femoral-triangle: femoral triangle
femoral-triangle: femoral triangle
mastoid-process: mastoid process
zygomatic-bone: cheekbone
tibial-nerve: plantar nerve
popliteal-artery: popliteal
vagus-nerve: vagus
+cranial-nerves: cranial nerve
rib-01: rib

# joints of section 4.2
intervertebral-symphysis: intervertebral disc joint
+sternocostal-joints: sternocostal joint
+shoulder-joint: shoulder joint
shoulder-joint: shoulder joint, glenohumeral joint
+hip-joint: hip joint, ligaments of the hip
hip-joint: hip joint
+knee-joint: knee joint, bursae of the knee
knee-joint: knee joint
+ankle-joint: ankle joint, ligaments of the ankle
ankle-joint: ankle joint
+skull-sutures: sutures, fontanelle
coronal-suture: coronal suture
sagittal-suture: sagittal suture
lambdoid-suture: lambdoid suture
squamous-suture: squamous suture
+jaw-joint: temporomandibular joint, tmj, jaw joint
temporomandibular-joint: temporomandibular joint, tmj, jaw joint
+sternoclavicular-joint: sternoclavicular joint
+acromioclavicular-joint: acromioclavicular joint
+elbow-joint: elbow joint
facet-joint: facet joint
proximal-radioulnar-joint: proximal radioulnar joint
+wrist-joint: wrist joint
pubic-symphysis-joint: pubic symphysis, symphysis pubis
pubic-symphysis: interpubic disc
+subtalar-joint: subtalar joint
+sacroiliac-joint: sacroiliac joint

+costovertebral-joints: costovertebral joint
+atlantoaxial-joint: atlantoaxial joint

# landmarks of section 4.2 and others an outline names
vertebral-body: vertebral body
lamina: lamina
pedicle: pedicle
spinous-process: spinous process
transverse-process: transverse process
foramen-ovale: foramen ovale
sphenoid-bone: pterygoid process
sella-turcica: sella turcica
external-occipital-protuberance: external occipital protuberance
foramen-magnum: foramen magnum
rib-head: head of a rib
rib-neck: neck of a rib
rib-tubercle: tubercle of a rib
rib-angle: angle of a rib
jugular-notch: jugular notch
manubrium: manubrium
xiphoid-process: xiphoid process
sternal-angle: sternal angle
acromion: acromion
spine-of-scapula: spine of the scapula
coracoid-process: coracoid process
glenoid-cavity: glenoid cavity
surgical-neck: surgical neck
medial-epicondyle-of-humerus: medial epicondyle, medial epicondyle of the humerus
lateral-epicondyle-of-humerus: lateral epicondyle
humerus: deltoid tuberosity
greater-tubercle: greater tubercle
capitulum-of-humerus: capitulum
coronoid-process-of-ulna: coronoid process
head-of-radius: head of the radius, radial head
radial-tuberosity: radial tuberosity
hip-bone: ilium, ischium, pubis
iliac-crest: iliac crest
anterior-superior-iliac-spine: asis
ischial-spine: ischial spine
acetabulum: acetabulum
obturator-foramen: obturator foramen
neck-of-femur: neck of the femur
adductor-tubercle: adductor tubercle
lateral-epicondyle-of-femur: lateral epicondyle of the femur
femur: femoral head, femoral condyles
linea-aspera: linea aspera
lesser-trochanter: lesser trochanter
greater-tubercle: greater tuberosity
tibial-tuberosity: tibial tuberosity
tibia: tibial plateau
medial-malleolus: medial malleolus
lateral-malleolus: lateral malleolus
head-of-fibula: head of the fibula
calcaneal-tuberosity: calcaneal tuberosity
calcaneus: sustentaculum tali
tuberosity-of-navicular: tuberosity of the navicular
ethmoid: middle nasal concha
cribriform-plate: cribriform plate
axis: dens, odontoid
condylar-process-of-mandible: condyle of the mandible
mental-foramen: mental foramen
zygomatic-arch: zygomatic arch
+paranasal-sinuses: paranasal sinuses
+hard-palate: hard palate

# ligaments
anterior-talofibular-ligament: anterior talofibular ligament, atfl
posterior-talofibular-ligament: posterior talofibular ligament
calcaneofibular-ligament: calcaneofibular ligament
deltoid-ligament: deltoid ligament
anterior-tibiofibular-ligament: tibiofibular ligament, syndesmosis, AITFL
posterior-tibiofibular-ligament: PITFL
radial-collateral-ligament: radial collateral ligament
ulnar-collateral-ligament: ulnar collateral ligament, ucl
annular-ligament: annular ligament
coracoclavicular-ligament: coracoclavicular ligament, conoid ligament
coracoacromial-ligament: coracoacromial ligament
iliofemoral-ligament: iliofemoral ligament, y ligament of bigelow
pubofemoral-ligament: pubofemoral ligament
ischiofemoral-ligament: ischiofemoral ligament
sacrotuberous-ligament: sacrotuberous ligament
sacrospinous-ligament: sacrospinous ligament
anterior-longitudinal-ligament: anterior longitudinal ligament
posterior-longitudinal-ligament: posterior longitudinal ligament
supraspinous-ligament: supraspinous ligament
ligamenta-flava: ligamentum flavum, ligamenta flava
transverse-ligament-of-atlas: transverse ligament of the atlas
alar-ligament: alar ligament
inguinal-ligament: inguinal ligament
plantar-calcaneonavicular-ligament: spring ligament
posterior-sacroiliac-ligament: sacroiliac ligament
ligament-of-head-of-femur: ligament of the head of the femur, ligamentum teres
glenoid-labrum: glenoid labrum, labrum
subacromial-bursa: subacromial bursa
prepatellar-bursa: prepatellar bursa, bursa
suprapatellar-bursa: suprapatellar bursa
infrapatellar-bursa: infrapatellar bursa
temporomandibular-ligament: temporomandibular ligament
knee/anterior-cruciate: anterior cruciate ligament
posterior-cruciate-ligament: posterior cruciate ligament, pcl, cruciate ligaments
tibial-collateral-ligament: mcl, medial collateral ligament
fibular-collateral-ligament: lateral collateral ligament, lcl
lateral-meniscus: lateral meniscus, menisci
plantar-aponeurosis: plantar fascia
wrist-disc: tfcc

# places
+mediastinum: mediastinum
mediastinum: mediastinum
+anterior-triangle: anterior triangle
+posterior-triangle: posterior triangle
+axilla: axilla, armpit
axilla: axilla
+popliteal-fossa: popliteal fossa, back of the knee
popliteal-fossa: popliteal fossa
+inguinal-canal: inguinal canal
inguinal-canal: inguinal canal
+cubital-fossa: cubital fossa
cubital-fossa: cubital fossa
anterior-triangle-of-neck: anterior triangle of the neck
posterior-triangle-of-neck: posterior triangle of the neck
+anatomical-snuffbox: anatomical snuffbox
+adductor-canal: adductor canal

# muscles, sets and members
+upper-arm-front: front of the upper arm
+forearm-front: forearm flexors
+forearm-back: forearm extensors
+thenar-muscles: thenar
+hypothenar-muscles: hypothenar
+thigh-front: front of the thigh
+hamstrings: back of the thigh
+lower-leg-front: front of the lower leg
+lower-leg-outer: peroneal muscles
+lower-leg-back: back of the lower leg
+chewing-muscles: muscles of mastication
+iliopsoas: iliopsoas, hip flexors
+thigh-inner: adductors
+suprahyoid-muscles: suprahyoid
+infrahyoid-muscles: strap muscles
+back-muscles: back muscles
+face-muscles: facial muscles
sternocleidomastoid: scm
tensor-fasciae-latae: tfl
pelvic-floor: levator ani, coccygeus, puborectalis
eye-muscles: superior rectus, lateral rectus, superior oblique
scalenes: anterior scalene, scalenus anterior
deep-neck-flexors: longus colli
suboccipital-muscles: rectus capitis posterior major, obliquus capitis inferior
splenius: splenius capitis
pharynx: pharyngeal constrictor
soft-palate: tensor veli palatini, uvula
fibularis-longus: peroneus longus
flexor-digitorum-superficialis: flexor digitorum sublimis
frontal-belly-of-occipitofrontalis: frontalis

# nerves
trigeminal-nerve: maxillary nerve, mandibular nerve, inferior alveolar nerve, lingual nerve, cn v, fifth cranial nerve
eye-socket-nerves: ophthalmic nerve, cn iii, cn iv
vagus-nerve: recurrent laryngeal nerve, superior laryngeal nerve, tenth cranial nerve
brachial-plexus: long thoracic nerve, suprascapular nerve
superior-trunk: superior trunk, upper trunk of the brachial plexus
middle-trunk: middle trunk
inferior-trunk: lower trunk of the brachial plexus
lateral-cord: lateral cord
posterior-cord: posterior cord
medial-cord: medial cord
jugular-foramen: jugular foramen
carotid-canal: carotid canal
stylomastoid-foramen: stylomastoid foramen
foramen-spinosum: foramen spinosum
foramen-lacerum: foramen lacerum
median-nerve: anterior interosseous nerve
radial-nerve: posterior interosseous nerve
sacral-plexus: inferior gluteal nerve, posterior femoral cutaneous nerve
common-fibular-nerve: superficial fibular nerve, common peroneal nerve
tibial-nerve: medial plantar nerve
lumbar-plexus: iliohypogastric nerve, ilioinguinal nerve, genitofemoral nerve
cervical-plexus: great auricular nerve
sympathetic-trunk: stellate ganglion, sympathetic chain
vestibulocochlear-nerve: auditory nerve
cauda-equina: filum terminale

# vessels
carotid-artery: common carotid artery, internal carotid artery
external-carotid-artery: superior thyroid artery, lingual artery, occipital artery
maxillary-artery: middle meningeal artery
brain-arteries: circle of willis, middle cerebral artery
vertebral-arteries: basilar artery
coronary-arteries: right coronary artery, lad
heart/left-anterior-descending-artery: anterior interventricular artery, lad
shoulder-arteries: circumflex humeral arteries, thoracoacromial artery, anterior circumflex humeral artery
brachial-artery: deep brachial artery, profunda brachii
hand-arteries: superficial palmar arch
celiac-arteries: celiac trunk, splenic artery, left gastric artery, common hepatic artery
superior-mesenteric-artery: middle colic artery, ileocolic artery
inferior-mesenteric-artery: superior rectal artery, left colic artery
femoral-artery: lateral circumflex femoral artery, profunda femoris
venous-sinuses: superior sagittal sinus, cavernous sinus
aorta: aortic arch, abdominal aorta
azygos-veins: hemiazygos vein
portal-vein: superior mesenteric vein, splenic vein
great-saphenous-vein: long saphenous vein
+great-vessels: great vessels

# organs
+brain: brain
+lungs: lungs
+large-intestine: bowel
+salivary-glands: salivary glands
+lymph-nodes: lymph nodes
larynx: epiglottis, vocal cords, thyroid cartilage, cricoid cartilage
ascending-colon: cecum
descending-colon: sigmoid colon
bile-ducts: common bile duct, cystic duct
adrenal-gland: suprarenal gland
kidney/pyramid: renal medulla
lungs/superior-lingular-segment: lingula
brain/precentral-gyrus: motor cortex
brain/inferior-frontal-gyrus: broca's area
+basal-ganglia: basal ganglia
+limbic-system: limbic system
eye/iris: pupil
eye/macula: fovea
+ear-bones: ossicles
ear/hearing-tube: eustachian tube
ear/hammer: malleus, hammer
stomach/lining: rugae
+islets: islets of langerhans
+epidermis: epidermis
skin/oil-gland: sebaceous gland
+sarcomere: sarcomere
muscle/fiber: muscle fibre
male/epididymis: epididymis
male/sperm-duct: vas deferens
female/ovary: ovaries
# the cards beyond the muscle groups, and the words that led nowhere before them (final review, 2026-12-29)
+autonomic-nerves: parasympathetic, parasympathetic nervous system, sympathetic nervous system
+cranial-nerves: cranial nerves
+spinal-nerves: dermatome, myotome, dermatomes, dorsal root, ventral root, posterior root ganglion
+long-bones: bone marrow, red bone marrow, diaphysis, metaphysis, epiphysis, growth plate, periosteum, medullary cavity
+abdominal-regions: abdominal regions, abdominal quadrants, right upper quadrant, epigastric region, umbilical region, iliac region
+fetal-circulation: fetal circulation, ductus arteriosus, ductus venosus, umbilical vein, circulation before birth, placenta
+conducting-system: conducting system, conduction system
+nose: nasal cavity
+mouth: oral cavity
+paranasal-sinuses: sinuses
spinal-cord: spinal meninges, dura mater, epidural space, subarachnoid space, corticospinal tract, spinothalamic tract, dorsal columns, anterior horn
urethra: external urethral sphincter, internal urethral sphincter, urethral sphincter
rectum: internal anal sphincter
parotid-gland: parotid duct, Stensen duct
submandibular-gland: submandibular duct, Wharton duct
sublingual-gland: sublingual duct
kidney: loop of Henle, nephron loop
brachial-plexus: thoracodorsal nerve, dorsal scapular nerve, medial pectoral nerve, subscapular nerve
# everyday words and words of a lesson that found nothing or the wrong thing (audits of 2026-12-30)
+abdominal-regions: belly, belly button, navel, umbilicus
+abdominal-muscles: belly
+glutes: bum, bottom, butt
bladder: pee, urine
+great-vessels: blood vessel, blood vessels
spinal-discs: slipped disc, herniated disc, back pain
+back-muscles: back pain
thyroid-gland: hormones, hormone
pancreas: hormones, enzyme, enzymes, digestive enzymes
adrenal-gland: adrenaline
jejunum: villi, absorption
stomach: stomach acid, enzyme
gallbladder: gallstones, gallstone
+lower-leg-back: deep calf, deep calf muscles, back of leg, back of the leg
"""

study = json.load(open('web/study.json'))
pieces = lambda t: [w for w in re.findall('[a-z0-9]+', re.sub("['’]", '', t.lower())) if w not in ('of', 'the', 'a', 'and')]
one = lambda w: w[:-3] + 'y' if w.endswith('ies') else w[:-1] if re.search('[^sui]s$', w) else w  # arteries, nerves; not meniscus, pelvis
sideless = lambda i: re.sub(r'(^|-)(left|right)-', r'\1', i, count=1)
says = {}  # what a word may lead to, and its names in pieces, each along with the main one
for page in ['body', *'heart brain eye ear lungs liver lymph-node stomach pancreas skin knee muscle kidney female female-pelvis male'.split()]:
    folder = (sys.argv[1:] or ['body'])[0] if page == 'body' else page
    manifest = json.load(open(f'web/{folder}/manifest.json'))
    for p in manifest['parts'] + manifest.get('points', []):
        for key in {p['id'], sideless(p['id'])}:
            more = study['words'].get(page, {}).get(key, {})
            says.setdefault(key if page == 'body' else f'{page}/{key}', []).extend(pieces(f"{p['name']} {w}") for w in ['', *p.get('also', []), *p.get('find', []), *more.get('same', []), *more.get('in', [])])
for g in study['groups']:
    says[f"+{g['id']}"] = [pieces(w) for w in [g['title'], *g['words']]]
fits = lambda typed, name: all(any(w.startswith(t) or one(w) == one(t) for w in name) for t in typed)

tried, bad = 0, 0
for line in WANTED.strip().splitlines():
    if not line or line[0] == '#':
        continue
    goal, typed = line.split(': ')
    if goal not in says:
        sys.exit(f'{goal}: no such part or group')
    for word in typed.split(', '):
        tried += 1
        found = [k for k, names in says.items() if any(fits(pieces(word), n) for n in names)]
        if goal not in found:
            bad += 1
            print(f'{word}: ' + (f'does not find {goal}, only {", ".join(found[:6])}' if found else 'finds nothing'))
print(f'{tried} words tried, {bad} fail')
sys.exit(bool(bad))
