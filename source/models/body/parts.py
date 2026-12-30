"""What the parts of the body are, and which of BodyParts3D's 2,234 shapes make up each of them.

    python3 models/body/parts.py        lists the parts and checks that no shape was forgotten

RULES is read from the top; the first line that matches a shape's name decides. A line is
(pattern, id, name, systems, material). In id and name, "$" stands for the side ("left", "right"), taken from the
shape's name or, where that does not say, from where it lies; "\\1" stands for what the pattern caught.
A line with None instead of an id leaves the shape out on purpose, and says why. Bones and muscles that no line
mentions become parts of their own, a muscle's heads joined into one.
"""
import os, re, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + '/tools')
import bp3d  # noqa: E402

SYSTEMS = {  # id: (name on the chip, what it is, other systems drawn along with it)
    'skeletal': ('Skeleton', 'Bones, joints and teeth', []),
    'muscular': ('Muscles', 'Muscles and tendons', ['skeletal']),
    'nervous': ('Nerves', 'Brain, cord, nerves', []),
    'circulatory': ('Circulation', 'Heart and vessels', []),
    'respiratory': ('Breathing', 'Airways and lungs', []),
    'digestive': ('Digestion', 'Mouth to rectum', []),
    'urinary': ('Urinary', 'Kidneys and bladder', []),
    'endocrine': ('Hormones', 'The glands', []),
    'lymphatic': ('Lymph', 'Nodes and spleen', []),
    'reproductive': ('Reproductive', 'Male organs', []),
    'skin': ('Skin', 'The outside', []),
}
B, M, N, C, R, D, U, E, L, G, S = ([k] for k in SYSTEMS)

# Shapes whose name in BodyParts3D does not fit where they lie, and the name to go by. Found by the fact checkers, measured
# again (which side, how far from the rest of their part) and compared with the courses in Gray's Anatomy, 1918.
TRUE_NAME = {
    'FJ2093': 'left fibular artery', 'FJ2197': 'right fibular artery',  # called digital arteries; they run down beside the fibula (page 638)
    'FJ2091': 'left lateral circumflex femoral artery', 'FJ2195': 'right lateral circumflex femoral artery',  # called heel branches; at the top of the thigh (page 630)
    'FJ2058': 'perforating plantar artery of right foot', 'FJ2064': 'perforating plantar artery of left foot',  # between the bones of the foot (page 640)
    'FJ2190': 'left perforating veins',  # called right fibular vein; in the left thigh, the mirror image of FJ2192
    'FJ2100': 'perforating plantar veins of left foot', 'FJ2119': 'perforating plantar veins of left foot',  # the foot's, not the thigh's (page 672)
    'FJ2138': 'perforating plantar veins of right foot', 'FJ2174': 'perforating plantar veins of right foot',
    'FJ2186': 'left dorsal metatarsal vein', 'FJ2199': 'right dorsal metatarsal vein',  # called metacarpal; in the foot
    'FJ3541': 'left median sacral vein',  # in the midline; it ends in the left common iliac vein (page 677)
    'FJ2041': 'anterior segmental branch of right renal artery', 'FJ2044': 'anterior segmental branch of right renal artery',  # called an artery of the lung; they branch off the front division of the right kidney's artery
    'FJ1286': 'left ciliary body', 'FJ1336': 'right ciliary body',  # the front end of the choroid, a ring behind the edge of the iris
    'FJ1469': 'right flexor pollicis brevis', 'FJ1469M': 'left flexor pollicis brevis',  # left and right swapped
}

# Shapes that draw something a second time: older versions of vessels and organs that the source keeps beside the newer ones,
# and exact copies. Found by the reviewers of December 27, measured again (critics/doubles.py), and left out only where the
# rest still hangs together without them (critics/drop.py).
DOUBLE = {f'FJ{i}' for i in '''1858 2409 2629 2630 1772 1819 1931 1932 1846 1874 1916 1924 2013 2386 2394 2562 1928 2011 2034 2025 1853 1893 1913 1914
    2404 2405 1867 2414 2415 2416 1883 2046 2049 2052 2053 2054 2038 2041 2042 2043 2044 2045 2440 2772 1450 1450M 2542 2544 2545 2546 2553 2552 1844 3615 3530'''.split()}

# Shapes the source has on one side only: the other side gets their mirror image, "*" at the end of the id (tools/bp3d.py).
MIRRORED = {'right-deep-neck-flexors': ['FJ1557*', 'FJ1600*', 'FJ1601*'], 'left-foot-arteries': ['FJ2205*'], 'left-hand-arteries': ['FJ2367*', 'FJ2369*']}

# Further systems a part is shown in, so that nothing in them hangs in the air: the lungs' vessels go to the heart; the eye
# muscles hold the eyes; the nose is an airway, and the palate its floor. (Aorta and vena cava: COPIES in prepare.py.)
ALSO = {'soft-palate': 'respiratory', 'right-maxilla': 'respiratory', 'right-palatine-bone': 'respiratory', 'left-adrenal-gland': 'urinary', 'right-adrenal-gland': 'urinary', 'spleen': 'digestive', 'heart': 'respiratory',
        'left-eye': 'muscular', 'right-eye': 'muscular', 'ethmoid': 'respiratory', 'vomer': 'respiratory', 'left-inferior-nasal-concha': 'respiratory', 'right-inferior-nasal-concha': 'respiratory'}

RULES = [
    # ---- left out on purpose
    (r'cavity of .*|(?:third|fourth|.*lateral) ventricle|cerebral aqueduct|interventricular foramen|choroid plexus.*|central canal.*|.*interpeduncular fossa', None, 'an empty space', None, None),
    (r'hair of head|pubic hair|.*eyebrow|lip', None, 'hair and lips', None, None),
    (r'mesentery.*|transverse mesocolon|mesoappendix', None, 'thin sheets that would hide the bowel they hold', None, None),
    (r'.*(?:mitral|tricuspid|aortic|pulmonary) valve|.*papillary muscle.*', None, 'inside the heart: for the heart model', None, None),
    (r'.*vitreous body|.*anterior chamber.*|.*suspensory ligament of.*lens|.*optic part of.*retina|.*choroid|.*corona ciliaris|.*lacrimal lake|.*tarsal plate.*|.*check ligament.*|tendon of .*levator palpebrae.*|.*common tendinous ring', None, 'inside or in front of the eyeball', None, None),
    (r'hypothalamus|mammillary body|tuber cinereum', 'hypothalamus', 'Hypothalamus', N + E, 'hypothalamus'),  # the floor of the brain, seen from below
    (r'(?!.*arter).*(?:amygdala|caudate nucleus|putamen|globus pallidus|hippocampus|thalamus|geniculate body|commissure|fornix|septum of telencephalon|habenula|stria |lamina terminalis|internal capsule).*', None, 'deep inside the brain: for the brain model', None, None),
    (r'tentorium cerebelli', None, 'a fold of the brain covering', None, None),
    (r'.*dorsal (?:artery|vein) of .*penis', None, 'too fine at this scale', None, None),

    # ---- brain, eyes and the nerves in their sockets
    (r'.*sclera', '$-eye', '$ eye', N + S, 'sclera'),
    (r'.*iris|.*ciliary body', '$-eye', '$ eye', N + S, 'iris'),
    (r'.*lens', '$-eye', '$ eye', N + S, 'pupil'),
    (r'.*cornea', '$-eye', '$ eye', N + S, 'cornea'),
    (r'.*optic (?:nerve|chiasm|tract)', 'optic-nerves', 'Optic nerves', N, 'nerve'),
    (r'.*(?:ophthalmic nerve|frontal nerve|orbital nerve|trochlear nerve|nasociliary|ciliary ganglion|ciliary nerve|lacrimal nerve|ethmoidal nerve|oculomotor nerve).*', '$-eye-socket-nerves', 'Nerves of the $ eye socket', N, 'nerve'),
    (r'.*cerebellum', 'cerebellum', 'Cerebellum', N, 'cerebellum'),
    (r'.*(?:midbrain|pons|medulla oblongata|colliculus)', 'brain-stem', 'Brain stem', N, 'brainstem'),
    (r'(?!.*arter).*(?:gyrus|lobule|insula|occipital lobe|corpus callosum|white matter.*)', 'cerebrum', 'Cerebrum', N, 'brain'),
    (r'.*external ear', 'ears', 'Outer ears', N, 'skin'),
    (r'.*(?:lacrimal (?:gland|sac|canaliculus)|nasolacrimal duct)', '$-tear-gland', '$ tear gland and ducts', N, 'gland'),

    # ---- muscles that work as one with an organ
    (r'.*(?:(?:superior|inferior|medial|lateral) rectus|(?:superior|inferior) oblique|levator palpebrae superioris)', '$-eye-muscles', 'Muscles of the $ eye', M, 'muscle'),
    (r'(?:thyroid|cricoid|.*arytenoid|.*corniculate|.*cuneiform) cartilage|epiglottis|.*vocal ligament|.*conus elasticus|.*(?:epiglottic|cricothyroid|thyrohyoid) (?:ligament|membrane)', 'larynx', 'Voice box (larynx)', R, 'cartilage'),
    (r'.*(?:arytenoid|vocalis|aryepiglotticus|cricothyroid)', 'larynx-muscles', 'Muscles of the voice box', M + R, 'muscle'),
    (r'.*(?:pharyngeal constrictor|palatopharyngeus|salpingopharyngeus|stylopharyngeus|pharyngeal raphe|pterygomandibular raphe)', 'pharynx', 'Throat (pharynx)', D + R, 'muscle'),
    (r'.*(?:veli palatini|uvular muscle)', 'soft-palate', 'Muscles of the soft palate', D, 'muscle'),
    (r'tongue|.*(?:genioglossus|hyoglossus)', 'tongue', 'Tongue', D, 'tongue'),
    (r'diaphragm', 'diaphragm', 'Diaphragm', R + M, 'muscle'),
    (r'.*(?:coccygeus|puborectalis|levator ani)', 'pelvic-floor', 'Pelvic floor', M, 'muscle'),
    (r'.*external anal sphincter', 'anal-sphincter', 'Outer anal sphincter', M + D, 'muscle'),

    # ---- muscles sorted into the groups people know
    (r'.*semispinalis .*', '$-semispinalis', '$ semispinalis', M, 'muscle'),
    (r'.*(?:rotator|intertransversari|interspinal|levatores costarum).*', 'deep-spine-muscles', 'Small deep muscles of the spine', M, 'muscle'),
    (r'.*(?:iliocostalis|longissimus|spinalis).*', '$-erector-spinae', '$ erector spinae', M, 'muscle'),
    (r'.*splenius (?:capitis|cervicis)', '$-splenius', '$ splenius', M, 'muscle'),
    (r'.*scalenus (?:anterior|medius|posterior)', '$-scalenes', '$ scalenes', M, 'muscle'),
    (r'.*(?:rectus capitis posterior|obliquus capitis).*', '$-suboccipital-muscles', '$ suboccipital muscles', M, 'muscle'),
    (r'.*(?:rectus capitis (?:anterior|lateralis)|longus capitis|longus colli)', '$-deep-neck-flexors', '$ deep neck flexors', M, 'muscle'),
    (r'.*external intercostal muscle', 'outer-intercostal-muscles', 'Outer rib muscles (external intercostals)', M, 'muscle'),
    (r'.*(?:internal|innermost) intercostal muscle', 'inner-intercostal-muscles', 'Inner rib muscles (internal and innermost intercostals)', M, 'muscle'),
    (r'.*lumbrical of .*foot', '$-foot-lumbricals', 'Lumbricals of the $ foot', M, 'muscle'),
    (r'.*plantar interosseous of .*foot', '$-foot-plantar-interossei', 'Plantar interossei of the $ foot', M, 'muscle'),
    (r'set of ((?:dorsal|palmar) interossei|lumbricals) of .*hand', '$-hand-\\1', '\\1 of the $ hand', M, 'muscle'),
    (r'.* part of .*trapezius', '$-trapezius', '$ trapezius', M, 'muscle'),
    (r'.*(?:digastric|intermediate tendon)', '$-digastric', '$ digastric', M, 'muscle'),
    (r'.*calcaneal tendon', '$-achilles-tendon', '$ Achilles tendon', M, 'tendon'),
    (r'.*iliotibial tract', '$-iliotibial-tract', '$ iliotibial tract', M, 'tendon'),
    (r'linea alba', 'linea-alba', 'Linea alba', M, 'tendon'),
    (r'.*interosseous membrane of .*(forearm|leg)', '$-\\1-membrane', 'Membrane between the bones of the $ \\1', B + M, 'tendon'),
    (r'.*flexor retinaculum.*', '$-flexor-retinaculum', '$ wrist band (flexor retinaculum)', M, 'tendon'),
    (r'.*long plantar ligament', '$-long-plantar-ligament', '$ long plantar ligament', B + M, 'tendon'),
    (r'.*stylohyoid ligament', '$-stylohyoid', '$ stylohyoid', M, 'tendon'),

    # ---- skeleton
    (r'manubrium|body of sternum|xiphoid process', 'sternum', 'Breastbone (sternum)', B, 'bone'),
    (r'.*intervertebral disk.*', 'spinal-discs', 'Discs of the spine', B, 'cartilage'),
    (r'.*costal cartilage', 'rib-cartilages', 'Rib cartilages', B, 'cartilage'),
    (r'.*(?:nasal|alar) cartilage', 'nose-cartilages', 'Cartilages of the nose', B + R, 'cartilage'),
    (r'.*upper .*tooth', 'upper-teeth', 'Upper teeth', B + D, 'tooth'),
    (r'.*lower .*tooth', 'lower-teeth', 'Lower teeth', B + D, 'tooth'),
    (r'.*sesamoid bone.*', '$-foot-sesamoids', 'Sesamoid bones of the $ foot', B, 'bone'),
    (r'.*hyoid bone', 'hyoid-bone', 'Hyoid bone', B, 'bone'),

    # ---- the heart and its own vessels
    (r'wall of .*(?:atrium|ventricle)', 'heart', 'Heart', C, 'heart'),
    (r'.*(?:coronary artery|interventricular artery|conus artery).*', 'coronary-arteries', 'Coronary arteries', C, 'artery'),
    (r'.*(?:cardiac vein|anterior interventricular vein|coronary sinus|marginal vein|posterior vein of .*ventricle).*', 'heart-veins', 'Veins of the heart', C, 'vein'),

    # ---- arteries
    (r'(?:ascending|arch of|descending|descending thoracic|abdominal) aorta', 'aorta', 'Aorta', C, 'artery'),
    (r'pulmonary trunk|(?:left|right) pulmonary artery', 'pulmonary-trunk', 'Pulmonary trunk', C + R, 'vein'),
    (r'.*(?:renal|suprarenal) artery', '$-renal-artery', '$ kidney artery (renal)', C + U, 'artery'),
    (r'.*(?:hepatic artery|celiac|splenic artery|(?<!epi)gastric artery|gastro-epiploic artery|gastroduodenal|pancreatic artery|pancreaticoduodenal artery).*', 'celiac-arteries', 'Celiac trunk and its branches', C + D, 'artery'),
    (r'.*(?:inferior mesenteric artery|sigmoid artery|superior rectal artery|left colic artery|marginal colic artery)', 'inferior-mesenteric-artery', 'Inferior mesenteric artery', C + D, 'artery'),
    (r'.*(?:superior mesenteric|ileal|ileocolic|cecal|appendicular|colic) artery|marginal artery of colon', 'superior-mesenteric-artery', 'Superior mesenteric artery', C + D, 'artery'),
    (r'.*(?:common|internal) carotid artery', '$-carotid-artery', '$ carotid artery', C, 'artery'),
    (r'.*(?:vertebral|basilar) artery', 'vertebral-arteries', 'Vertebral and basilar arteries', C, 'artery'),
    (r'.*(?:cerebral artery|cerebellar artery|choroidal artery|communicating artery|callosomarginal|pericallosal|central sulcus|parietal artery|temporal artery|temporal branch|frontobasal|prefrontal|occipital artery|pontine artery|thalamo|spinal artery|splenial artery|ophthalmic artery).*', 'brain-arteries', 'Arteries of the brain', C, 'artery'),
    (r'brachiocephalic artery', 'brachiocephalic-artery', 'Brachiocephalic artery', C, 'artery'),
    (r'.*(subclavian|axillary) artery', '$-\\1-artery', '$ \\1 artery', C, 'artery'),
    (r'.*(?:brachial|ulnar collateral) artery', '$-brachial-artery', '$ brachial artery', C, 'artery'),
    (r'(?!.*(?:vein|venous)).*(?:princeps pollicis|radialis indicis|carpal branch|palmar\b|metacarpal arter|of hand).*', '$-hand-arteries', 'Arteries of the $ hand', C, 'artery'),
    (r'.*radial (?:recurrent )?artery', '$-radial-artery', '$ radial artery', C, 'artery'),
    (r'.*(?:ulnar|ulnar recurrent|interosseous) artery', '$-ulnar-artery', '$ ulnar artery', C, 'artery'),
    (r'.*(?:thoraco-acromial|circumflex humeral|subscapular|circumflex scapular|thoracodorsal|suprascapular|transverse cervical|dorsal scapular|lateral thoracic|superficial cervical) artery', '$-shoulder-arteries', 'Arteries of the $ shoulder', C, 'artery'),
    (r'.*(?:thyrocervical trunk|costocervical trunk|deep cervical artery|inferior thyroid artery)', '$-neck-arteries', '$ lower neck arteries', C, 'artery'),
    (r'.*(?:internal thoracic|epigastric|musculophrenic) artery', '$-chest-wall-arteries', 'Arteries of the $ chest and belly wall', C, 'artery'),
    (r'.*(?:intercostal arter|subcostal artery).*', 'rib-arteries', 'Arteries between the ribs', C, 'artery'),
    (r'.*(?:bronchial (?:artery|branch)|esophageal|phrenic artery|lumbar artery).*', 'small-aorta-branches', 'Small branches of the aorta', C, 'artery'),
    (r'.*testicular artery', 'testicular-arteries', 'Testicular arteries', C + G, 'artery'),
    (r'.*iliac artery', '$-iliac-arteries', '$ iliac arteries', C, 'artery'),
    (r'.*(?:femoral artery|perforating arter.*|descending genicular artery)', '$-femoral-artery', '$ femoral artery', C, 'artery'),
    (r'.*(?:popliteal|genicular) artery', '$-popliteal-artery', '$ popliteal artery', C, 'artery'),
    (r'.*(anterior|posterior) tibial (?:recurrent )?artery', '$-\\1-tibial-artery', '$ \\1 tibial artery', C, 'artery'),
    (r'.*fibular artery', '$-fibular-artery', '$ fibular artery', C, 'artery'),
    (r'.*(?:dorsalis pedis|arcuate artery|plantar.*arter|tarsal artery|plantar arch|dorsal digital arter).*', '$-foot-arteries', 'Arteries of the $ foot', C, 'artery'),

    # ---- veins
    (r'superior vena cava|.*brachiocephalic vein', 'superior-vena-cava', 'Superior vena cava', C, 'vein'),
    (r'.*inferior vena cava', 'inferior-vena-cava', 'Inferior vena cava', C, 'vein'),
    (r'.*jugular vein', '$-jugular-vein', '$ internal jugular vein', C, 'vein'),
    (r'.*hepatic vein', 'hepatic-veins', 'Veins of the liver', C + D, 'vein'),
    (r'.*(?:portal|splenic|mesenteric|(?<!epi)gastric|gastroepiploic|colic|ileocolic|ileal|pancreaticoduodenal|sigmoid|superior rectal) vein', 'portal-vein', 'Portal vein and its branches', C + D, 'portal'),
    (r'.*(?:renal|suprarenal) vein', '$-renal-vein', '$ kidney vein (renal)', C + U, 'vein'),
    (r'.*testicular vein', 'testicular-veins', 'Testicular veins', C + G, 'vein'),
    (r'.*(?:iliac|iliolumbar|gluteal|pudendal|sacral|obturator) vein', '$-iliac-veins', '$ iliac veins', C, 'vein'),
    (r'.*(?:internal thoracic|anterior intercostal|epigastric|musculophrenic) veins?', '$-chest-wall-veins', 'Veins of the $ chest and belly wall', C, 'vein'),
    (r'.*(?:azygos|lumbar|intercostal|subcostal|phrenic) veins?', 'azygos-veins', 'Azygos system and lower back veins', C, 'vein'),
    (r'.*(?:subclavian|axillary) vein', '$-subclavian-vein', '$ subclavian and axillary veins', C, 'vein'),
    (r'.*(?:circumflex humeral|circumflex scapular|subscapular|thoracodorsal|lateral thoracic|suprascapular) vein', '$-shoulder-veins', 'Veins of the $ shoulder', C, 'vein'),
    (r'.*cephalic vein', '$-cephalic-vein', '$ cephalic vein', C, 'vein'),
    (r'.*(?:basilic|median cubital|median antebrachial) vein', '$-basilic-vein', '$ basilic vein', C, 'vein'),
    (r'.*(?:brachial|radial|ulnar) vein', '$-deep-arm-veins', 'Deep veins of the $ arm', C, 'vein'),
    (r'.*(?:palmar\b|metacarpal vein|venous network|of hand).*', '$-hand-veins', 'Veins of the $ hand', C, 'vein'),
    (r'.*(?:femoral vein|perforating veins?)', '$-femoral-vein', '$ femoral vein', C, 'vein'),
    (r'.*(great|small) saphenous vein', '$-\\1-saphenous-vein', '$ \\1 saphenous vein', C, 'vein'),
    (r'.*(?:popliteal|genicular) vein', '$-popliteal-vein', '$ popliteal vein', C, 'vein'),
    (r'.*(?:tibial|fibular) vein', '$-lower-leg-veins', 'Deep veins of the $ lower leg', C, 'vein'),
    (r'.*(?:plantar.*vei?n|plantar venous|venous arch of .*foot|dorsal digital vein|metatarsal vein).*', '$-foot-veins', 'Veins of the $ foot', C, 'vein'),

    # ---- in the lungs: by now, the only vessels left that are named after segments
    (r'.*(?:segmental|lingular|lobar) artery', '$-lung-arteries', 'Arteries of the $ lung', C + R, 'vein'),
    (r'.*(?:segmental|lingular|pulmonary) vein', '$-lung-veins', 'Veins of the $ lung', C + R, 'artery'),
    (r'trachea', 'trachea', 'Windpipe (trachea)', R, 'airway'),
    (r'.*(?:main bronchus.*|bronchial tree)', '$-bronchial-tree', '$ bronchial tree', R, 'airway'),

    # ---- digestion
    (r'hepatovenous segment.*|caudate lobe of liver', 'liver', 'Liver', D, 'liver'),
    (r'gallbladder', 'gallbladder', 'Gallbladder', D, 'bile'),
    (r'.*(?:biliary tree|hepatic duct|cystic duct|duct of caudate lobe).*', 'bile-ducts', 'Bile ducts', D, 'bile'),
    (r'.*part of jejunum', 'jejunum', 'Jejunum', D, 'bowel2'),
    (r'.*part of ileum|ileocecal junction', 'ileum', 'Ileum', D, 'bowel'),
    (r'appendix', 'appendix', 'Appendix', D, 'colon'),
    (r'ascending colon', 'ascending-colon', 'Cecum and ascending colon', D, 'colon'),
    (r'transverse colon', 'transverse-colon', 'Transverse colon', D, 'colon'),
    (r'descending colon', 'descending-colon', 'Descending and sigmoid colon', D, 'colon'),
    (r'taenia .*', 'colon-bands', 'Muscle bands of the colon', D, 'tendon'),
    (r'.*pancrea.*', 'pancreas', 'Pancreas', D + E, 'pancreas'),
    (r'esophagus', 'esophagus', 'Esophagus (gullet)', D, 'esophagus'),
    (r'(stomach|duodenum|rectum)', '\\1', '\\1', D, '\\1'),
    (r'.*(submandibular|sublingual) gland', '$-\\1-gland', '$ \\1 gland', D, 'gland'),
    (r'gingiva.*', 'gums', 'Gums', D, 'tongue'),

    # ---- the rest
    (r'.*kidney', '$-kidney', '$ kidney', U, 'kidney'),
    (r'.*ureter', '$-ureter', '$ ureter', U, 'duct'),
    (r'urinary bladder', 'bladder', 'Bladder', U, 'bladder'),
    (r'urethra', 'urethra', 'Urethra', U + G, 'duct'),
    (r'.*adrenal gland', '$-adrenal-gland', '$ adrenal gland', E, 'adrenal'),
    (r'pituitary gland', 'pituitary-gland', 'Pituitary gland', E, 'gland'),
    (r'pineal body', 'pineal-gland', 'Pineal gland', E, 'gland'),
    (r'.*thymus', 'thymus', 'Thymus', L + E, 'thymus'),
    (r'spleen', 'spleen', 'Spleen', L, 'spleen'),
    (r'prostate', 'prostate', 'Prostate', G, 'gland'),
    (r'.*seminal vesicle', 'seminal-vesicles', 'Seminal vesicles', G, 'gland'),
    (r'.*(?:testis|epididymis)', 'testes', 'Testes and epididymis', G + E, 'gland'),
    (r'.*deferent duct', 'sperm-ducts', 'Sperm ducts (vas deferens)', G, 'duct'),
    (r'corpus .* of penis|glans penis', 'penis', 'Penis', G, 'gland'),
    (r'skin', 'skin', 'Skin', S, 'skin'),
]

ORDINAL = {w: i + 1 for i, w in enumerate('first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth'.split())}
# What a bone or muscle is called in everyday words, or now, where BodyParts3D has another name for it.
PLAIN = {'femur': 'thigh bone (femur)', 'tibia': 'shin bone (tibia)', 'fibula': 'calf bone (fibula)', 'patella': 'kneecap (patella)', 'clavicle': 'collarbone (clavicle)', 'scapula': 'shoulder blade (scapula)',
         'humerus': 'upper arm bone (humerus)', 'calcaneus': 'heel bone (calcaneus)', 'mandible': 'lower jaw (mandible)', 'maxilla': 'upper jaw (maxilla)', 'zygomatic bone': 'cheekbone (zygomatic)', 'talus': 'ankle bone (talus)',
         'sacrum': 'sacrum and tailbone (coccyx)', 'flexor accessorius': 'quadratus plantae'}
# A dozen shapes have no name of their own; the group they belong to says what they are.
UNNAMED = r'(?:external|internal|innermost) intercostal muscle|.*rotator|spinalis|.*intertransvers.*|.*interspinal.*|external anal sphincter|tendinous arch.*|.*cerebellar artery|artery of central sulcus|.*lateral occipital artery'


def no_side(text):
    return re.sub(r'\b(left|right)\b ?', '', text).strip()


def side_of(e):
    m = re.search(r'\b(left|right)\b', TRUE_NAME.get(e['id'], e['name']), re.I)
    return m[1].lower() if m else 'left' if e['bounds'][0][0] + e['bounds'][1][0] > 0 else 'right'


def slug(text):
    return re.sub(r'[^a-z0-9]+', '-', text.lower()).strip('-')


def capital(text):
    return text[:1].upper() + text[1:]


def assign(e):
    """(id, name, systems, material) of the part a shape belongs to; (None, why) if it is left out; None if nothing fits."""
    name, side = TRUE_NAME.get(e['id'], e['name']).lower().strip(), side_of(e)
    if not name:
        name = next((g for g in e['in'] if re.fullmatch(UNNAMED, g)), '')
    if re.search(r'dorsal digital (?:arter|vein)', name) and not re.search(r'\b(foot|hand|finger|toe)\b', name):
        name += ' of foot' if e['bounds'][1][2] < 300 else ' of hand'
    for pattern, pid, title, systems, material in RULES:
        m = re.fullmatch(pattern, name)
        if not m:
            continue
        if pid is None:
            return None, title
        fill = lambda text: re.sub(r'\\(\d)', lambda k: no_side(m[int(k[1])]), text).replace('$', side)
        return slug(fill(pid)), capital(fill(title)), systems, fill(material)
    groups, bare = set(e['in']), no_side(name)
    if 'bone organ' in groups:
        v, rib = re.fullmatch(r'(\w+) (cervical|thoracic|lumbar) vertebra', name), re.fullmatch(r'(\w+) rib', bare)
        if v or name in ('atlas', 'axis'):
            return slug(name), f"{capital(name)} ({v[2][0].upper() + str(ORDINAL[v[1]]) if v else 'C1' if name == 'atlas' else 'C2'})", B, 'bone'
        if rib:
            return f'{side}-rib-{ORDINAL[rib[1]]:02d}', capital(f'{side} {rib[1]} rib'), B, 'bone'
        sided = side + ' ' if bare != name and name.startswith(side) else ''
        return slug(sided + bare) if sided else slug(name), capital(sided + PLAIN.get(bare, bare)) if sided or bare in PLAIN else capital(name), B, 'bone'
    if groups & {'muscle organ', 'head of muscle organ', 'zone of muscle organ', 'musculature'}:
        muscle = re.sub(r'^(?:.+ )?(?:head|part) of ', '', name)
        muscle = no_side(muscle).replace(' muscle', '')
        muscle = PLAIN.get(muscle, muscle)
        of = re.fullmatch(r'(.+) of (foot|hand)', muscle)
        if of:
            return f'{side}-{of[2]}-{slug(of[1])}', capital(f'{of[1]} of the {side} {of[2]}'), M, 'muscle'
        return f'{side}-{slug(muscle)}', capital(f'{side} {muscle}'), M, 'muscle'
    return None


def parts():
    """{id: {name, systems, material, shapes: [(shape id, material)]}}, then what was left out, then what was forgotten."""
    out, left_out, forgotten = {}, {}, []
    for e in bp3d.CATALOG:
        a = (None, 'drawn a second time') if e['id'] in DOUBLE else assign(e)
        if a is None:
            forgotten.append(e)
        elif a[0] is None:
            left_out.setdefault(a[1], []).append(e['name'])
        else:
            p = out.setdefault(a[0], {'name': a[1], 'systems': a[2], 'material': a[3], 'shapes': []})
            p['shapes'].append((e['id'], a[3]))
    for pid, shapes in MIRRORED.items():
        out[pid]['shapes'] += [(sid, out[pid]['material']) for sid in shapes]
    for pid, more in ALSO.items():
        out[pid]['systems'] = out[pid]['systems'] + more.split()
    return out, left_out, forgotten


if __name__ == '__main__':
    P, left_out, forgotten = parts()
    print(len(P), 'parts from', sum(len(p['shapes']) for p in P.values()), 'shapes; left out', sum(map(len, left_out.values())), '; forgotten', len(forgotten))
    for e in forgotten:
        print('  FORGOTTEN', e['id'], e['name'], e['in'][:12])
    for k in SYSTEMS:
        mine = [p for p, v in P.items() if v['systems'][0] == k]
        print(f'\n## {k}: {len(mine)}\n' + '; '.join(f"{P[p]['name']}×{len(P[p]['shapes'])}" for p in mine if 'right' not in p))
    for k, v in left_out.items():
        print(f'\nleft out ({k}):', '; '.join(sorted({no_side(n.lower()) for n in v})))
