"""The parts of the organs one can look into, and the shapes each is made of: writes parts-to-describe.json, which the
writers of descriptions and the model builds (models/inside/<organ>/parts.py) both follow. Left and right share a key.

    python3 -I research/inside/make_lists.py        (additions made by hand in the .json, "additions" and "additions-3", must be merged back) fails if a mesh of the atlas is in no part and not left out on purpose
"""
import glob, json, os, re, struct

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# Eight shapes on each side of the atlas's brain carry each other's names: name in the file: what the shape is. Two agents
# found this independently, from where the shapes lie and what they touch (research/inside/brain/look.md, section 3).
TRUE_NAME = {'frontal_pole': 'optic_radiation', 'optic_radiation': 'posteroventral_putamen', 'posteroventral_putamen': 'paracingulate_gyrus', 'paracingulate_gyrus': 'frontomarginal_gyrus',
             'frontomarginal_gyrus': 'perirhinal_gyrus_rostral_part_of_FuGt', 'perirhinal_gyrus_rostral_part_of_FuGt': 'atrium_of_lateral_ventricle', 'atrium_of_lateral_ventricle': 'rostral_gyrus', 'rostral_gyrus': 'frontal_pole'}


def true_name(mesh):
    stem, side = re.fullmatch(r'(.*?)(_[LR])?', mesh).groups()
    return TRUE_NAME.get(stem, stem) + (side or '')


def meshes(folder):
    data = open(glob.glob(f'{ROOT}/research/body/atlas/{folder}/*.glb')[0], 'rb').read()
    tree = json.loads(data[20:20 + struct.unpack('<I', data[12:16])[0]])
    return [true_name(re.sub(r'^(VH_M_|Allen_)+|\.\d+$', '', n['name'])) for n in tree['nodes'] if 'mesh' in n]


# organ: ([atlas folders], [(pattern for the mesh names, key, name on the map, group)], [(extra key, name, group, what it is made of)])
ORGANS = {
    'knee': ([], [], [
        ('femur', 'Thigh bone', 'Bones', ['the lower end of the femur with its two rounded condyles, cut open to show spongy bone and marrow']),
        ('tibia', 'Shin bone', 'Bones', ['the upper end of the tibia with its flat plateau, cut open']), ('fibula', 'Fibula', 'Bones', ['the upper end of the fibula']),
        ('patella', 'Kneecap', 'Bones', ['the patella']),
        ('femoral-cartilage', 'Cartilage of the thigh bone', 'Cartilage', ['the smooth layer over both condyles and the groove for the kneecap']),
        ('tibial-cartilage', 'Cartilage of the shin bone', 'Cartilage', ['the two layers on the plateau']), ('patellar-cartilage', 'Cartilage of the kneecap', 'Cartilage', ['the layer on the back of the kneecap']),
        ('inner-meniscus', 'Inner meniscus', 'Cartilage', ['medial meniscus']), ('outer-meniscus', 'Outer meniscus', 'Cartilage', ['lateral meniscus']),
        ('anterior-cruciate', 'Anterior cruciate ligament', 'Ligaments and tendons', ['anterior cruciate ligament']), ('posterior-cruciate', 'Posterior cruciate ligament', 'Ligaments and tendons', ['posterior cruciate ligament']),
        ('inner-collateral', 'Inner collateral ligament', 'Ligaments and tendons', ['medial collateral ligament']), ('outer-collateral', 'Outer collateral ligament', 'Ligaments and tendons', ['lateral collateral ligament']),
        ('quadriceps-tendon', 'Quadriceps tendon', 'Ligaments and tendons', ['the tendon of the four front thigh muscles above the kneecap']), ('patellar-tendon', 'Patellar tendon', 'Ligaments and tendons', ['patellar ligament, from the kneecap to the shin bone']),
        ('joint-capsule', 'Joint capsule', 'Around the joint', ['fibrous capsule', 'synovial membrane that lines it', 'pouch above the kneecap']), ('fat-pad', 'Fat pad', 'Around the joint', ['infrapatellar fat pad behind the patellar tendon']),
        ('popliteal-vessels', 'Vessels behind the knee', 'Around the joint', ['popliteal artery', 'popliteal vein']),
        ('cartilage-plug', 'A plug of cartilage, enlarged', 'Up close', ['the zones of joint cartilage with their cells and fibers', 'the layer of hardened cartilage', 'the bone under it']),
    ]),
    'skin': ([], [], [
        ('horny-layer', 'Horny layer', 'Epidermis', ['stratum corneum: flat dead cells; on the finger pad thick, with ridges and sweat pores']),
        ('living-epidermis', 'Living epidermis', 'Epidermis', ['granular, spiny and basal layers']),
        ('pigment-cells', 'Pigment cells', 'Epidermis', ['melanocytes among the lowest cells']),
        ('papillary-dermis', 'Upper dermis', 'Dermis', ['papillary dermis with its papillae']),
        ('reticular-dermis', 'Deep dermis', 'Dermis', ['reticular dermis: thick bundles of collagen, elastic fibers']),
        ('fat-layer', 'Fat layer', 'Under the skin', ['subcutaneous fat in lobules']),
        ('fat-sheets', 'Sheets in the fat', 'Under the skin', ['the bands and sheets of tough tissue between the lobules, which tie the skin to what lies below']),
        ('hair', 'Hair', 'Hair and glands', ['hair shaft and root']),
        ('follicle', 'Hair follicle', 'Hair and glands', ['the root sheaths', 'the bulb with its papilla, where the hair grows']),
        ('hair-muscle', 'Goosebump muscle', 'Hair and glands', ['arrector pili muscle']),
        ('oil-gland', 'Oil gland', 'Hair and glands', ['sebaceous gland opening into the follicle']),
        ('sweat-gland', 'Sweat gland', 'Hair and glands', ['eccrine gland: coil, duct, pore']),
        ('skin-arteries', 'Arteries of the skin', 'Vessels and nerves', ['deep and upper network of small arteries', 'capillary loops in the papillae']),
        ('skin-veins', 'Veins of the skin', 'Vessels and nerves', ['the networks of small veins beside them']),
        ('skin-nerves', 'Nerves of the skin', 'Vessels and nerves', ['nerve bundles that climb through the fat and branch under the papillae', 'the ring of fibers round a hair root']),
        ('bare-endings', 'Bare nerve endings', 'Vessels and nerves', ['free endings: single threads that reach up between the cells of the epidermis']),
        ('touch-corpuscles', 'Touch corpuscles', 'Vessels and nerves', ['Meissner corpuscles in the papillae of the finger pad']),
        ('pressure-corpuscles', 'Pressure corpuscle', 'Vessels and nerves', ['a Pacinian corpuscle deep under the dermis of the finger pad']),
    ]),
    'ear': ([], [], [
        ('outer-ear', 'Outer ear', 'Outer ear', ['the shell of the ear: its folds, bowl and lobe']),
        ('ear-cartilage', 'Cartilage of the outer ear', 'Outer ear', ['the one springy plate inside the shell, and the gutter it forms round the outer third of the ear canal']),
        ('ear-canal', 'Ear canal', 'Outer ear', ['the skin tube from the bowl to the eardrum, with its wax glands in the outer third']),
        ('eardrum', 'Eardrum', 'Middle ear', ['tympanic membrane']),
        ('hammer', 'Hammer', 'Middle ear', ['malleus']),
        ('anvil', 'Anvil', 'Middle ear', ['incus']),
        ('stirrup', 'Stirrup', 'Middle ear', ['stapes, its footplate in the oval window']),
        ('tensor-tympani', 'Muscle of the hammer', 'Middle ear', ['tensor tympani, in a bony half pipe above the hearing tube, its tendon bent round a hook to the hammer']),
        ('stapedius', 'Muscle of the stirrup', 'Middle ear', ['stapedius, hidden in a hollow bony cone, only its tendon in the open']),
        ('hearing-tube', 'Eustachian tube', 'Middle ear', ['auditory (Eustachian) tube, one third in bone and two thirds in cartilage, from the middle ear to the throat']),
        ('temporal-bone', 'Temporal bone (part)', 'Bone', ['the block of the temporal bone around middle and inner ear, cut in two halves']),
        ('semicircular-canals', 'Bony canals', 'Inner ear', ['the front, back and side semicircular canals in the bone']),
        ('vestibule', 'Vestibule', 'Inner ear', ['the chamber between canals and cochlea, with the oval window, in which the stirrup sits']),
        ('cochlea', 'Cochlea', 'Inner ear', ['the bony spiral with its core and the thin shelf that winds up it, and the round window at its base']),
        ('soft-canals', 'Soft canals', 'Inside the inner ear', ['the thin semicircular ducts inside the bony canals, each with a swelling and the crest that senses turning']),
        ('utricle-saccule', 'Utricle and saccule', 'Inside the inner ear', ['the two sacs in the vestibule, each with a sensory patch under fine crystals']),
        ('cochlear-ducts', 'Three ducts of the cochlea', 'Inside the inner ear', ['the upper duct (scala vestibuli), the wedge between (cochlear duct) and the lower duct (scala tympani)']),
        ('hearing-organ', 'Organ of Corti', 'Inside the inner ear', ['the strip of sensory cells that runs along the whole spiral']),
        ('hearing-nerve', 'Hearing nerve', 'Nerves', ['cochlear nerve']),
        ('balance-nerve', 'Balance nerve', 'Nerves', ['vestibular nerve']),
        ('facial-nerve', 'Facial nerve', 'Nerves', ['the stretch that passes through the ear']),
        ('chorda-tympani', 'Taste branch of the facial nerve', 'Nerves', ['chorda tympani: the thin branch that crosses behind the eardrum']),
        ('inner-hair-cells', 'Inner hair cells', 'Up close', ['the one row of sensory cells next to the core, in the enlarged slice of the organ of Corti']),
        ('outer-hair-cells', 'Outer hair cells', 'Up close', ['the three rows of cells beyond the tunnel, in the enlarged slice']),
        ('supporting-cells', 'Supporting cells', 'Up close', ['pillar cells with the tunnel between them, and the cells the hair cells stand on, in the enlarged slice']),
        ('basilar-membrane', 'Basilar membrane', 'Up close', ['the thin floor that swings with the sound, in the enlarged slice']),
        ('covering-membrane', 'Covering membrane', 'Up close', ['tectorial membrane: the clear flap that lies over the hair cells, in the enlarged slice']),
        ('hearing-fibers', 'Nerve fibers of hearing', 'Up close', ['the fibers that come through the shelf to the hair cells, in the enlarged slice']),
    ]),
    'pancreas': ([], [], [
        ('head', 'Head of the pancreas', 'Gland', ['head', 'uncinate process']), ('neck', 'Neck of the pancreas', 'Gland', ['neck']), ('body', 'Body of the pancreas', 'Gland', ['body']), ('tail', 'Tail of the pancreas', 'Gland', ['tail']),
        ('main-duct', 'Main duct', 'Ducts', ['main pancreatic duct with its side branches']), ('small-duct', 'Accessory duct', 'Ducts', ['accessory pancreatic duct']), ('bile-duct', 'Bile duct', 'Ducts', ['the end of the common bile duct, which joins the main duct']),
        ('duodenum', 'Duodenum', 'Ducts', ['the bend of the duodenum around the head, opened to show the papilla where the ducts end']),
        ('pancreas-arteries', 'Arteries of the pancreas', 'Vessels', ['splenic artery', 'arches of the pancreaticoduodenal arteries', 'dorsal, great and caudal pancreatic arteries']),
        ('pancreas-veins', 'Veins around the pancreas', 'Vessels', ['splenic vein', 'superior mesenteric vein', 'start of the portal vein', 'pancreaticoduodenal veins']),
        ('acinus', 'A lobule, enlarged', 'Up close', ['acini: clusters of cells that make digestive juice', 'the small ducts that drain them']),
        ('islet', 'An islet, enlarged', 'Up close', ['alpha cells', 'beta cells', 'delta cells', 'the capillaries between them']),
    ]),
    'muscle': ([], [], [
        ('muscle-sheath', 'Sheath of the muscle', 'Whole muscle', ['the epimysium: the thin glossy film round the whole biceps']),
        ('long-head', 'Long head', 'Whole muscle', ['the outer one of the two bellies of the biceps']), ('short-head', 'Short head', 'Whole muscle', ['the inner belly, a fleshy strap that starts at the hook of the shoulder blade (coracoid process)']),
        ('long-head-tendon', 'Tendon of the long head', 'Tendons', ['the round to flat cord from the top of the shoulder socket, over the ball of the upper arm bone and down its groove']),
        ('short-head-sheet', 'Front sheet of the short head', 'Tendons', ['the flat sheet of tendon on the front of the short head, its aponeurosis at the shoulder']),
        ('elbow-tendon', 'Tendon at the elbow', 'Tendons', ['the distal biceps tendon: two strands, one from each head, to the radius', 'the thin sheet inside the lower belly in which it starts']),
        ('side-sheet', 'Side sheet at the elbow', 'Tendons', ['bicipital aponeurosis (lacertus fibrosus): the thin fan that leaves the elbow tendon toward the inner side of the forearm']),
        ('muscle-nerve', 'Nerve of the muscle', 'Nerve and vessels', ['the stretch of the musculocutaneous nerve behind the biceps, with its branches into both heads']),
        ('muscle-vessels', 'Artery and veins of the muscle', 'Nerve and vessels', ['the branch of the brachial artery that enters the biceps, and the veins beside it']),
        ('fascicles', 'Bundles of fibers', 'One bundle, enlarged', ['muscle fascicles in their sheaths (perimysium), one of them enlarged']),
        ('muscle-capillaries', 'Capillaries', 'One bundle, enlarged', ['the finest blood vessels, a long mesh along every fiber']), ('muscle-spindle', 'Muscle spindle', 'One bundle, enlarged', ['the stretch sensor: a few thin fibers in a capsule, with the nerve ending wound round them']),
        ('fiber', 'Muscle fiber', 'One fiber, enlarged', ['one muscle cell: a long tube with its membrane (sarcolemma)']), ('fiber-nuclei', 'Nuclei', 'One fiber, enlarged', ['the many nuclei of the one cell, all just under its membrane']),
        ('motor-end-plate', 'Motor end plate', 'One fiber, enlarged', ['the few round patches in which one nerve fiber ends on the muscle fiber']), ('myofibrils', 'Myofibrils', 'One fiber, enlarged', ['the striped rods that fill the fiber']),
        ('calcium-store', 'Calcium store', 'A few myofibrils', ['sarcoplasmic reticulum: the lacy sleeve of flat sacs round every myofibril']), ('transverse-tubules', 'Transverse tubules', 'A few myofibrils', ['T tubules: fine nets that run from the membrane straight across the fiber, two per sarcomere']),
        ('mitochondria', 'Mitochondria', 'A few myofibrils', ['mitochondria between the myofibrils, in pairs beside the Z discs']),
        ('thick-filaments', 'Thick filaments', 'One sarcomere', ['myosin with its heads']), ('thin-filaments', 'Thin filaments', 'One sarcomere', ['actin with tropomyosin and troponin']),
        ('z-discs', 'Z discs', 'One sarcomere', ['the nets at both ends of a sarcomere in which the thin filaments are anchored']), ('m-line', 'M line', 'One sarcomere', ['the fine cross links in the middle that hold the thick filaments together']),
        ('titin', 'Titin', 'One sarcomere', ['the springy thread from the Z disc along the thick filament to the M line']),
        ('arm-bones', 'Bones of the arm', 'Around it', ['shoulder blade, upper arm bone, radius and ulna, shown as thin glass: what the biceps hangs on and what it pulls']),
    ]),
    'lymph-node': (['lymph-node-male'], [
        (r'Yao_capsule_of_lymph_node', 'capsule', 'Capsule', 'Node'), (r'Yao_follicles', 'follicles', 'Follicles', 'Node'), (r'Yao_paracortex', 'paracortex', 'Paracortex', 'Node'), (r'Yao_medulla_of_lymph_node', 'medulla', 'Medulla', 'Node'),
        (r'Yao_afferent_lymphatic_vessel', 'incoming-vessels', 'Incoming lymph vessels', 'Vessels'), (r'Yao_efferent_lymph_node', 'outgoing-vessel', 'Outgoing lymph vessel', 'Vessels'), (r'Yao_blood_vasculature', 'node-blood-vessels', 'Blood vessels of the node', 'Vessels'),
    ], [
        ('sinuses', 'Sinuses', 'Node', ['the space under the capsule and the channels to the middle, through which the lymph seeps']), ('trabeculae', 'Trabeculae', 'Node', ['the beams that run inward from the capsule']),
        ('germinal-center', 'A follicle, enlarged', 'Up close', ['mantle of resting B cells', 'germinal center', 'the net of dendritic cells']), ('lymph-valve', 'A valve in a lymph vessel, enlarged', 'Up close', ['two thin flaps that let lymph pass one way']),
    ]),
    'liver': (['liver-male'], [
        (r'left_posterolateral_segment', 'segment-2', 'Segment 2', 'Segments'), (r'left_anterolateral_segment', 'segment-3', 'Segment 3', 'Segments'),
        (r'left_superiomedial_segment', 'segment-4a', 'Segment 4a', 'Segments'), (r'left_inferomedial_segment', 'segment-4b', 'Segment 4b (quadrate lobe)', 'Segments'),
        (r'right_anteroinferior_segment', 'segment-5', 'Segment 5', 'Segments'), (r'right_posteroinferior_segment', 'segment-6', 'Segment 6', 'Segments'),
        (r'right_posterosuperior_segment', 'segment-7', 'Segment 7', 'Segments'), (r'right_anterosuperior_segment', 'segment-8', 'Segment 8', 'Segments'),
        (r'caudate_lobe_of_liver', 'caudate-lobe', 'Caudate lobe (segment 1)', 'Segments'),
        (r'falciform_ligament', 'falciform-ligament', 'Falciform ligament', 'Ligaments'), (r'round_ligament_of_liver', 'round-ligament', 'Round ligament', 'Ligaments'),
        (r'(coronary|triangular)_ligament_of_liver', 'coronary-ligament', 'Coronary and triangular ligaments', 'Ligaments'),
        (r'ligamentum_venosum', None, 'a cord hidden in a cleft; told with the caudate lobe', None), (r'hepataduodenal_ligament', None, 'a thin sheet that would hide the vessels in it', None),
        (r'quadrate_lobe_of_liver', 'segment-4b', 'Segment 4b (quadrate lobe)', 'Segments'),  # the underside of 4b, which the atlas keeps as a shape of its own
        (r'liver_capsule|bare_area_of_liver|diaphragmatic_surface|porta_hepatis|.*_impression_of_liver', None, 'names of places on the surface; told with the segments', None),
    ], [
        ('gallbladder', 'Gallbladder', 'Bile', ['gallbladder with its neck; opened, with its folded lining']),
        ('bile-ducts', 'Bile ducts', 'Bile', ['ducts from both halves of the liver', 'cystic duct with its spiral fold', 'common bile duct']),
        ('portal-vein', 'Portal vein and its branches', 'Vessels', ['portal vein', 'its branches into each segment']),
        ('hepatic-artery', 'Hepatic artery and its branches', 'Vessels', ['hepatic artery', 'its branches beside those of the portal vein']),
        ('hepatic-veins', 'Hepatic veins', 'Vessels', ['right, middle and left hepatic vein, between the segments']),
        ('vena-cava', 'Inferior vena cava', 'Vessels', ['the stretch behind the liver']),
        ('lobule', 'A liver lobule, enlarged', 'Up close', ['plates of liver cells', 'sinusoids', 'central vein', 'portal triads at the corners', 'bile canaliculi']),
    ]),
    'stomach': ([], [], [
        ('serosa', 'Outer coat (serosa)', 'Wall', ['the smooth outer coat of the stomach']),
        ('long-muscle', 'Lengthwise muscle layer', 'Wall', ['outer muscle layer']), ('circular-muscle', 'Circular muscle layer', 'Wall', ['middle muscle layer']),
        ('oblique-muscle', 'Oblique muscle layer', 'Wall', ['inner muscle layer, two bands that hook over the notch between esophagus and dome']), ('submucosa', 'Submucosa', 'Wall', ['the loose layer that carries the vessels']),
        ('lining', 'Lining with its folds', 'Wall', ['mucosa', 'gastric folds (rugae)', 'gastric canal along the lesser curve']),
        ('pyloric-sphincter', 'Pyloric sphincter', 'Way in and out', ['the ring of muscle at the outlet']), ('esophagus-end', 'End of the esophagus', 'Way in and out', ['the last stretch of the esophagus, the jagged line where its lining changes']),
        ('duodenum-start', 'Start of the duodenum', 'Way in and out', ['duodenal bulb, opened, with its first folds']),
        ('stomach-arteries', 'Arteries of the stomach', 'Vessels and nerves', ['left and right gastric arteries along the lesser curve', 'left and right gastroepiploic arteries along the greater curve', 'short gastric arteries']),
        ('stomach-veins', 'Veins of the stomach', 'Vessels and nerves', ['the veins beside them, which lead to the portal vein']),
        ('curve-fat', 'Fat along the curves', 'Vessels and nerves', ['strips of fat along the inner and the outer curve, in which the vessels run: the near edges of the lesser and the greater omentum']),
        ('vagus-branches', 'Vagus nerve on the stomach', 'Vessels and nerves', ['front and back vagal trunk', 'their branches along the lesser curve']),
        ('gastric-gland', 'A gastric gland, enlarged', 'Up close', ['pit', 'mucous neck cells', 'parietal cells', 'chief cells', 'hormone cells']),
    ]),
    'eye': (['eye-male-left'], [
        (r'(palpebral|bulbar)_conjunctiva.*', 'conjunctiva', 'Conjunctiva', 'Front of the eye'),
        (r'cornea_L', 'cornea', 'Cornea', 'Front of the eye'),
        (r'(trabecular_meshwork|schlemms_canal|corneo_scleral_junction)_L', 'drainage-ring', 'Drainage ring', 'Front of the eye'),
        (r'iris_L', 'iris', 'Iris', 'Front of the eye'),
        (r'(ciliary_body|ciliary_muscle|ciliary_processes)_L', 'ciliary-body', 'Ciliary body', 'Front of the eye'),
        (r'suspensory_ligament_of_lens_L', 'lens-fibers', 'Threads that hold the lens (zonular fibers)', 'Front of the eye'),
        (r'lens_L', 'lens', 'Lens', 'Inside'),
        (r'vitreous_humor_L', 'vitreous', 'Vitreous body', 'Inside'),
        (r'(retina|ora_serrata_of_retina)_L', 'retina', 'Retina', 'Layers of the wall'),
        (r'(fovea|macula_lutea)_L', 'macula', 'Macula', 'Layers of the wall'),
        (r'optic_disc_L', 'optic-disc', 'Optic disc', 'Layers of the wall'),
        (r'optic_choroid_L', 'choroid', 'Choroid', 'Layers of the wall'),
        (r'sclera_L', 'sclera', 'White of the eye (sclera)', 'Layers of the wall'),
        (r'aqueous_humor_L', None, 'a clear fluid; told with the cornea and iris', None),
        (r'pupil_L', None, 'an opening; told with the iris', None),
    ], [
        ('optic-nerve', 'Optic nerve', 'Around the eye', ['optic nerve, from the eyeball to where it leaves the socket']),
        *[(k, n, 'Around the eye', [n.lower()]) for k, n in (('superior-rectus', 'Superior rectus'), ('inferior-rectus', 'Inferior rectus'), ('medial-rectus', 'Medial rectus'), ('lateral-rectus', 'Lateral rectus'), ('inferior-oblique', 'Inferior oblique'), ('levator', 'Lifter of the upper lid (levator palpebrae superioris)'))],
        ('superior-oblique', 'Superior oblique and its pulley', 'Around the eye', ['superior oblique', 'trochlea, the ring its tendon runs through']),
        ('tear-gland', 'Tear gland', 'Around the eye', ['lacrimal gland']),
        ('tendon-ring', 'Ring of tendon (common tendinous ring)', 'Around the eye', ['modeled ring around the optic nerve at the back of the socket']),
    ]),
    'brain': (['brain-male'], [
        (r'primary_motor_cortex_.', 'precentral-gyrus', 'Precentral gyrus', 'Frontal lobe'),
        (r'superior_frontal_gyrus_.', 'superior-frontal-gyrus', 'Superior frontal gyrus', 'Frontal lobe'),
        (r'middle_frontal_gyrus_.', 'middle-frontal-gyrus', 'Middle frontal gyrus', 'Frontal lobe'),
        (r'(inferior_frontal_gyrus.*|frontal_operculum)_.', 'inferior-frontal-gyrus', 'Inferior frontal gyrus', 'Frontal lobe'),
        (r'(medial|anterior_intermediate|posterior_intermediate|lateral)_orbital_gyrus_.', 'orbital-gyri', 'Orbital gyri', 'Frontal lobe'),
        (r'gyrus_rectus_straight_gyrus_.', 'straight-gyrus', 'Straight gyrus', 'Frontal lobe'),
        (r'(frontal_pole|frontomarginal_gyrus)_.', 'frontal-pole', 'Frontal pole', 'Frontal lobe'),
        (r'paracentral_lobule_(rostral|caudal)_part_.', 'paracentral-lobule', 'Paracentral lobule', 'Frontal lobe'),
        (r'(postcentral_gyrus|parietal_operculum)_.', 'postcentral-gyrus', 'Postcentral gyrus', 'Parietal lobe'),
        (r'supraparietal_lobule_.', 'superior-parietal-lobule', 'Superior parietal lobule', 'Parietal lobe'),
        (r'supramarginal_gyrus_.', 'supramarginal-gyrus', 'Supramarginal gyrus', 'Parietal lobe'),
        (r'angular_gyrus_.', 'angular-gyrus', 'Angular gyrus', 'Parietal lobe'),
        (r'precuneus_.', 'precuneus', 'Precuneus', 'Parietal lobe'),
        (r'(superior_temporal_gyrus|planum_temporale|planum_polare)_.', 'superior-temporal-gyrus', 'Superior temporal gyrus', 'Temporal lobe'),
        (r'transverse_temporal_gyrus_Heschls_gyrus_.', 'heschls-gyrus', "Heschl's gyrus", 'Temporal lobe'),
        (r'middle_temporal_gyrus_.', 'middle-temporal-gyrus', 'Middle temporal gyrus', 'Temporal lobe'),
        (r'inferior_temporal_gyrus_.', 'inferior-temporal-gyrus', 'Inferior temporal gyrus', 'Temporal lobe'),
        (r'(occipitotemporal|lateral_occipitotemporal)_fusiform_gyrus.*_.', 'fusiform-gyrus', 'Fusiform gyrus', 'Temporal lobe'),
        (r'temporal_pole_.', 'temporal-pole', 'Temporal pole', 'Temporal lobe'),
        (r'((anterior|posterior)_parahippocampal_gyrus|gyrus_ambiens|perirhinal_gyrus.*)_.', 'parahippocampal-gyrus', 'Parahippocampal gyrus', 'Temporal lobe'),
        (r'occipital_pole_.', 'occipital-pole', 'Occipital pole', 'Occipital lobe'),
        (r'cuneus_.', 'cuneus', 'Cuneus', 'Occipital lobe'),
        (r'lingual_gyrus.*_.', 'lingual-gyrus', 'Lingual gyrus', 'Occipital lobe'),
        (r'(inferior|superior)_occipital_gyrus_.', 'outer-occipital-gyri', 'Outer occipital gyri', 'Occipital lobe'),
        (r'(cingulate_gyrus.*|ingulo_parahippocampal_isthmus|subcallosal_gyrus.*|paracingulate_gyrus|rostral_gyrus)_.', 'cingulate-gyrus', 'Cingulate gyrus', 'Hidden cortex'),
        (r'((long|short)_insular_gyri|limen_insula|(frontal|temporal)_agranular_insular_cortex.*)_.', 'insula', 'Insula', 'Hidden cortex'),
        (r'(olfactory_bulb|olfactory_tract|anterior_olfactory_nucleus|lateral_olfactory_gyrus|piriform_region)_.', 'olfactory-bulb', 'Olfactory bulb and tract', 'Hidden cortex'),
        (r'(head|body|tail)_of_caudate_.', 'caudate-nucleus', 'Caudate nucleus', 'Deep gray matter'),
        (r'(putamen|posteroventral_putamen)_.', 'putamen', 'Putamen', 'Deep gray matter'),
        (r'(external|internal)_segment_of_globus_pallidus_.', 'globus-pallidus', 'Globus pallidus', 'Deep gray matter'),
        (r'nucleus_accumbens_.', 'nucleus-accumbens', 'Nucleus accumbens', 'Deep gray matter'),
        (r'claustrum_.', 'claustrum', 'Claustrum', 'Deep gray matter'),
        (r'(amygdaloid_complex|anterior_amygdaloid_area|central_nuclear_group|lateral_nucleus|basolateral_nucleus.*|basomedial_nucleus.*|(anterior|posterior)_cortical_nucleus|medial_nucleus|amygdalohippocampal_area)_.', 'amygdala', 'Amygdala', 'Deep gray matter'),
        (r'(head|body|tail)_of_hippocampus_.', 'hippocampus', 'Hippocampus', 'Hidden cortex'),
        (r'(basal_forebrain|septal_nuclei|bed_nucleus_of_stria_terminalis)_.', 'basal-forebrain', 'Basal forebrain and septal nuclei', 'Deep gray matter'),
        (r'(thalamus|.*_of_thalamus|ventral_posterior_(lateral|medial)_nucleus|dorsal_lateral_geniculate_nucleus|medial_geniculate_nuclei|midline_nuclear_complex)_.', 'thalamus', 'Thalamus', 'Deep gray matter'),
        (r'(hypothalamus|.*_region_of_HTH)_.', 'hypothalamus', 'Hypothalamus', 'Deep gray matter'),
        (r'(subthalamic_nucleus|zona_incerta)_.', 'subthalamic-nucleus', 'Subthalamic nucleus and zona incerta', 'Deep gray matter'),
        (r'(pineal_body|habenular_nuclei)_.', 'pineal-gland', 'Pineal gland and habenula', 'Deep gray matter'),
        (r'white_matter_of_forebrain_.', 'white-matter', 'White matter of the cerebrum', 'White matter'),
        (r'corpus_callosum_.', 'corpus-callosum', 'Corpus callosum', 'White matter'),
        (r'(fornix|mammillothalamic_tract)_.', 'fornix', 'Fornix and mammillothalamic tract', 'White matter'),
        (r'anterior_commissure_.', 'anterior-commissure', 'Anterior commissure', 'White matter'),
        (r'optic_radiation_.', 'optic-radiation', 'Optic radiation', 'White matter'),
        (r'optic_tract_.|optic_chiasm', 'optic-chiasm', 'Optic chiasm and tracts', 'White matter'),
        (r'(.*_of_lateral_ventricle)_.', 'lateral-ventricle', 'Lateral ventricle', 'Fluid spaces'),
        (r'third_ventricle_.', 'third-ventricle', 'Third ventricle', 'Fluid spaces'),
        (r'cerebral_aqueduct_.', 'cerebral-aqueduct', 'Cerebral aqueduct', 'Fluid spaces'),
        (r'(fourth_ventricle|central_canal_of_medulla_oblongata)_.', 'fourth-ventricle', 'Fourth ventricle', 'Fluid spaces'),
        (r'(midbrain_tegmentum|pretectal_region)_.', 'midbrain', 'Midbrain', 'Brain stem'),
        (r'(superior|inferior)_colliculus_.', 'colliculi', 'Colliculi', 'Brain stem'),
        (r'substantia_nigra_.', 'substantia-nigra', 'Substantia nigra', 'Brain stem'),
        (r'red_nucleus_.', 'red-nucleus', 'Red nucleus', 'Brain stem'),
        (r'cerebral_peduncle_crus_cerebri_.', 'cerebral-peduncle', 'Cerebral peduncle', 'Brain stem'),
        (r'(basilar_part_of_pons|pontine_tegmentum)_.', 'pons', 'Pons', 'Brain stem'),
        (r'((pyramidal_part|tegmentum)_of_medulla_oblongata)_.', 'medulla', 'Medulla oblongata', 'Brain stem'),
        (r'inferior_olive_.', 'inferior-olive', 'Inferior olive', 'Brain stem'),
        (r'(lateral_hemisphere|paravermis)_of_cerebellum_.', 'cerebellar-hemisphere', 'Cerebellar hemisphere', 'Cerebellum'),
        (r'cerebellar_vermis_.', 'vermis', 'Vermis', 'Cerebellum'),
        (r'cerebellar_deep_nuclei_.', 'deep-cerebellar-nuclei', 'Deep cerebellar nuclei', 'Cerebellum'),
        (r'(white_matter_of_hindbrain|(superior|middle|inferior)_cerebellar_peduncle.*)_.', 'cerebellar-peduncles', 'White matter and peduncles of the cerebellum', 'Cerebellum'),
    ], []),
    'lungs': (['lung-male', 'main-bronchus-male', 'trachea-male'], [
        (r'right_apical_bronchopulmonary_segment|left_apical_bronchopulmonary_segment', 'apical-segment', 'Apical segment', 'Upper lobes'),
        (r'(right|left)_posterior_bronchopulmonary_segment', 'posterior-segment', 'Posterior segment', 'Upper lobes'),
        (r'(right|left)_anterior_bronchopulmonary_segment', 'anterior-segment', 'Anterior segment', 'Upper lobes'),
        (r'left_lingula_superior_bronchopulmonary_segment', 'superior-lingular-segment', 'Superior lingular segment', 'Upper lobes'),
        (r'left_lingula_inferior_bronchopulmonary_segment', 'inferior-lingular-segment', 'Inferior lingular segment', 'Upper lobes'),
        (r'right_lateral_bronchopulmonary_segment', 'lateral-segment', 'Lateral segment', 'Middle lobe of the right lung'),
        (r'right_medial_bronchopulmonary_segment', 'medial-segment', 'Medial segment', 'Middle lobe of the right lung'),
        (r'(right|left)_superior_bronchopulmonary_segment', 'superior-segment', 'Superior segment', 'Lower lobes'),
        (r'(right|left)_medial_basal_bronchopulmonary_segment', 'medial-basal-segment', 'Medial basal segment', 'Lower lobes'),
        (r'(right|left)_anterior_basal_bronchopulmonary_segment', 'anterior-basal-segment', 'Anterior basal segment', 'Lower lobes'),
        (r'(right|left)_lateral_basal_bronchopulmonary_segment', 'lateral-basal-segment', 'Lateral basal segment', 'Lower lobes'),
        (r'(right|left)_pos(terior|etrior)_basal_bronchopulmonary_segment', 'posterior-basal-segment', 'Posterior basal segment', 'Lower lobes'),
        (r'hilum.*', 'hilum', 'Hilum', 'Airways'),
        (r'trachea|tracheal_cartilage', 'trachea', 'Windpipe (trachea)', 'Airways'),
        (r'carina', 'carina', 'Carina', 'Airways'),
        (r'(left|right)_main_bronchus|cartilage_of_the_main_bronchus_.|bronchus', 'main-bronchus', 'Main bronchi', 'Airways'),
        (r'.*lobar_bronchus.*|right_intermediate_bronchus|left_lingular_bronchus', 'lobar-bronchi', 'Lobar bronchi', 'Airways'),
        (r'(left|right)_.*(bronchus|basal)|cartilage_of_the_tertiary_bronchus_.', 'segmental-bronchi', 'Segmental bronchi and their branches', 'Airways'),
    ], [
        ('lung-arteries', 'Pulmonary arteries', 'Vessels', ['pulmonary artery and its branches inside the lung']),
        ('lung-veins', 'Pulmonary veins', 'Vessels', ['superior and inferior pulmonary vein and their branches inside the lung']),
        ('right-upper-lobe', 'Upper lobe of the right lung', 'Lobes', ['apical, posterior and anterior segments of the right lung']),
        ('right-middle-lobe', 'Middle lobe of the right lung', 'Lobes', ['lateral and medial segments']),
        ('right-lower-lobe', 'Lower lobe of the right lung', 'Lobes', ['superior segment and four basal segments of the right lung']),
        ('left-upper-lobe', 'Upper lobe of the left lung', 'Lobes', ['apical, posterior, anterior and two lingular segments of the left lung']),
        ('left-lower-lobe', 'Lower lobe of the left lung', 'Lobes', ['superior segment and the basal segments of the left lung']),
    ]),
    'kidney': (['kidney-male-left', 'ureter-male-left'], [
        (r'kidney_capsule_L', 'capsule', 'Capsule', 'Outside'),
        (r'outer_cortex_of_kidney_L', 'cortex', 'Cortex', 'Outside'),
        (r'hilum_of_kidney_L', 'hilum', 'Hilum', 'Outside'),
        (r'renal_column_L', 'columns', 'Renal columns', 'Inside'),
        (r'renal_pyramid_L_.', 'pyramid', 'Renal pyramids', 'Inside'),
        (r'renal_papilla_L_.', 'papilla', 'Renal papillae', 'Inside'),
        (r'minor_calyx_L_.', 'minor-calyx', 'Minor calyces', 'The way out'),
        (r'major_calyx_L_.', 'major-calyx', 'Major calyces', 'The way out'),
        (r'renal_pelvis_L', 'renal-pelvis', 'Renal pelvis', 'The way out'),
        (r'ureter_L', 'ureter', 'Ureter', 'The way out'),
    ], [
        ('renal-artery', 'Renal artery', 'Vessels', ['renal artery and its branches']),
        ('renal-vein', 'Renal vein', 'Vessels', ['renal vein']),
        ('adrenal-gland', 'Adrenal gland', 'Beside the kidney', ['adrenal gland, a gland of its own that sits against the kidney']),
    ]),
    # The atlas has no vagina, no ligaments and no spongy bodies, so these two are listed by hand. Skin is left out of both.
    'female': ([], [], [
        ('uterus', 'Uterus', 'Uterus', ['body and rounded top (fundus) of the uterus: the thick muscle wall with its thin outer skin']),
        ('uterine-lining', 'Lining of the uterus (endometrium)', 'Uterus', ['lining of the cavity of the uterus']),
        ('cervix', 'Cervix', 'Uterus', ['neck of the uterus with the canal that runs through it']),
        ('fallopian-tube', 'Fallopian tube', 'Tubes and ovaries', ['tube from the uterus to the ovary: narrow inner part, wide outer part, funnel']),
        ('fimbriae', 'Fimbriae', 'Tubes and ovaries', ['fringe around the open end of the fallopian tube']),
        ('ovary', 'Ovary', 'Tubes and ovaries', ['ovary, its surface and its cut face']),
        ('follicles', 'Follicles', 'Tubes and ovaries', ['sacs of several sizes inside the ovary, each with an egg cell']),
        ('corpus-luteum', 'Corpus luteum', 'Tubes and ovaries', ['yellow body left in the ovary after an egg is released']),
        ('vagina', 'Vagina', 'Vagina and clitoris', ['muscular canal from the cervix to the outside, with its cross folds']),
        ('clitoris', 'Clitoris', 'Vagina and clitoris', ['glans, body and the two legs (crura) of the clitoris']),
        ('vestibular-bulbs', 'Bulbs of the vestibule', 'Vagina and clitoris', ['two masses of spongy tissue on either side of the opening of the vagina']),
        ('vestibular-glands', 'Greater vestibular glands (Bartholin glands)', 'Vagina and clitoris', ['two pea-sized glands beside the opening of the vagina, also called Bartholin glands']),
        ('broad-ligament', 'Broad ligament', 'Ligaments', ['double sheet of lining that drapes over the uterus and tubes and reaches the walls of the pelvis']),
        ('ovarian-ligament', 'Ligament of the ovary', 'Ligaments', ['cord from the ovary to the uterus']),
        ('round-ligament', 'Round ligament of the uterus', 'Ligaments', ['cord from the uterus through the groin']),
        ('suspensory-ligament', 'Suspensory ligament of the ovary', 'Ligaments', ['fold of lining that carries the vessels of the ovary']),
        ('uterosacral-ligament', 'Uterosacral ligament', 'Ligaments', ['band from the cervix back to the sacrum']),
        ('uterine-artery', 'Uterine artery', 'Vessels', ['uterine artery and its branches to uterus, cervix and vagina']),
        ('uterine-veins', 'Uterine veins', 'Vessels', ['veins along the sides of the uterus']),
        ('ovarian-artery', 'Ovarian artery', 'Vessels', ['ovarian artery']),
        ('ovarian-vein', 'Ovarian vein', 'Vessels', ['ovarian vein']),
        ('bladder', 'Bladder', 'Neighbors', ['urinary bladder, in front of the uterus']),
        ('urethra', 'Urethra', 'Neighbors', ['the short urethra of a woman']),
        ('rectum', 'Rectum', 'Neighbors', ['rectum, behind the uterus and vagina']),
        ('pelvic-floor', 'Pelvic floor (levator ani)', 'Neighbors', ['levator ani, the main muscle of the pelvic floor, in a woman']),
        ('pelvis', 'Pelvis', 'Neighbors', ['hip bones, sacrum and tailbone of a woman']),
    ]),
    'male': ([], [], [
        ('testis', 'Testis', 'Testis', ['testis with its tough white coat (tunica albuginea)']),
        ('seminiferous-tubules', 'Seminiferous tubules', 'Testis', ['coiled threads packed in wedge-shaped lobules inside the testis']),
        ('rete-testis', 'Rete testis', 'Testis', ['net of channels at the back edge of the testis, and the small ducts that lead out of it']),
        ('epididymis', 'Epididymis', 'Testis', ['head, body and tail of the coiled tube behind the testis']),
        ('sperm-duct', 'Sperm duct (vas deferens)', 'The way out', ['sperm duct from the tail of the epididymis to the prostate, with its wide end part (ampulla)']),
        ('ejaculatory-duct', 'Ejaculatory duct', 'The way out', ['short duct through the prostate, formed where sperm duct and seminal vesicle join']),
        ('urethra', 'Urethra', 'The way out', ['the long urethra of a man: its part in the prostate, its short part in the pelvic floor, its part in the penis']),
        ('seminal-vesicle', 'Seminal vesicle', 'Prostate and glands', ['seminal vesicle, a folded tube behind the bladder']),
        ('prostate-outer-zone', 'Outer zone of the prostate (peripheral zone)', 'Prostate and glands', ['peripheral zone of the prostate']),
        ('prostate-central-zone', 'Central zone of the prostate', 'Prostate and glands', ['central zone of the prostate, around the ejaculatory ducts']),
        ('prostate-transition-zone', 'Transition zone of the prostate', 'Prostate and glands', ['transition zone of the prostate, on both sides of the urethra']),
        ('prostate-front', 'Front of the prostate (fibromuscular stroma)', 'Prostate and glands', ['anterior fibromuscular stroma: the part of the prostate without glands']),
        ('bulbourethral-glands', 'Bulbourethral glands', 'Prostate and glands', ['two pea-sized glands below the prostate, also called Cowper glands']),
        ('corpora-cavernosa', 'Corpora cavernosa', 'Penis', ['two columns of spongy tissue side by side, with the legs (crura) that fix them to the hip bones']),
        ('corpus-spongiosum', 'Corpus spongiosum', 'Penis', ['column of spongy tissue around the urethra, with the bulb at its back end']),
        ('glans', 'Glans', 'Penis', ['glans: the rounded end of the corpus spongiosum']),
        ('cremaster', 'Cremaster muscle', 'Cord and vessels', ['thin loops of muscle around the spermatic cord']),
        ('testicular-artery', 'Testicular artery', 'Cord and vessels', ['testicular artery']),
        ('testicular-veins', 'Testicular veins', 'Cord and vessels', ['net of veins around the testicular artery (pampiniform plexus) and the vein it joins into']),
        ('penile-vessels', 'Vessels of the penis', 'Cord and vessels', ['dorsal arteries, deep arteries and deep dorsal vein of the penis']),
        ('bladder', 'Bladder', 'Neighbors', ['urinary bladder, above the prostate']),
        ('rectum', 'Rectum', 'Neighbors', ['rectum, behind the prostate']),
        ('pelvic-floor', 'Pelvic floor (levator ani)', 'Neighbors', ['levator ani, the main muscle of the pelvic floor, in a man']),
        ('pelvis', 'Pelvis', 'Neighbors', ['hip bones, sacrum and tailbone of a man']),
    ]),
}

# parts that came up while an organ was modeled, described after the rest (additions.json): key: (name, organ, made of)
ADDITIONS = {
    'pituitary-gland': ('Pituitary gland', 'Brain', ['the gland on its stalk below the hypothalamus, front and back lobe in one piece, 13 mm wide and 5 mm high']),
    'surface-arteries': ('Surface arteries', 'Brain', ['branches of the front, middle and back cerebral arteries that lie in the grooves on the outside of one half of the brain']),
    'surface-veins': ('Surface veins', 'Brain', ['veins that lie in the grooves on the outside of one half of the brain and run to its top edge or to the side groove; the large channel they empty into is not shown']),
    'arachnoid': ('Arachnoid membrane', 'Brain', ['the thin membrane that bridges the grooves of one half of the brain, shown only where it bridges a groove']),
    'base-arteries': ('Arteries at the base', 'Brain', ['the two vertebral arteries, the basilar artery, the ends of the two internal carotid arteries, the arterial circle and the starts of the cerebral arteries and of branches to the cerebellum, all cut short']),
    'nerve-roots': ('Cranial nerve stumps (III, V, VI)', 'Brain', ['the stumps of three of the twelve cranial nerves of one side where they leave the brain stem: oculomotor (third), trigeminal (fifth) and abducens (sixth)']),
    'sinus-fat': ('Renal sinus fat', 'Kidney', ['the fat that fills the hollow of the kidney around the cups, the funnel and the vessels']),
}

# parts the dossiers on the reproductive organs asked for: the batch additions-2, joined to additions.json once it has been checked
SECOND = {
    'cardinal-ligament': ('Cardinal ligament', 'Female', ['fan of connective tissue on each side, from the cervix and the top of the vagina to the side wall of the pelvis, at the foot of the broad ligament and around the vessels of the uterus']),
    'female-ureters': ('Lower ends of the ureters', 'Female', ['the lower ends of the two ureters of a woman, shown as neighbors: they pass under the uterine arteries beside the cervix and enter the bladder']),
    'clitoral-nerves': ('Dorsal nerves of the clitoris', 'Female', ['the two nerves that run along the legs and on top of the body of the clitoris to its tip']),
    'male-ureters': ('Lower ends of the ureters', 'Male', ['the lower ends of the two ureters of a man, shown as neighbors: the sperm ducts cross in front of them behind the bladder']),
    'penile-nerves': ('Dorsal nerves of the penis', 'Male', ['the two nerves that run along the top of the penis, beside its arteries, and fan out into many strands on the way to the glans']),
    'prostate-nerves': ('Nerve bundles of the prostate', 'Male', ['the bundles of nerves and small vessels that run down along the two back corners of the prostate, on to the spongy bodies of the penis (cavernous nerves)']),
    'perineal-membrane': ('Perineal membrane', 'Male', ['the three-cornered sheet of tissue stretched between the arms of the pubic arch, with the muscle that lies on it: the urethra passes through it, the bulb hangs on it and the bulbourethral glands sit just above it']),
    'root-muscles': ('Muscles of the root', 'Male', ['the thin muscles that wrap the bulb (bulbospongiosus) and the two legs (ischiocavernosus) at the root of the penis']),
    'testis-sac': ('Sac around the testis (tunica vaginalis)', 'Male', ['the thin, clear, double-walled sac that covers the front and sides of the testis']),
}

if __name__ == '__main__':
    out = {}
    for organ, (folders, rules, extra) in ORGANS.items():
        here = out[organ] = {}
        for mesh in (m for f in folders for m in meshes(f)):
            rule = next((r for r in rules if re.fullmatch(r[0], mesh)), None)
            assert rule, f'{organ}: no part for {mesh}'
            if rule[1]:
                part = here.setdefault(rule[1], {'name': rule[2], 'system': rule[3], 'made_of': []})
                part['made_of'].append(mesh.replace('_', ' '))
        for key, name, group, made_of in extra:
            here[key] = {'name': name, 'system': group, 'made_of': made_of}
        used = {r[1] for r in rules if r[1]}
        assert used <= set(here), f'{organ}: rules that match nothing: {used - set(here)}'
        print(organ, len(here), 'parts')
    plan = json.load(open(f'{ROOT}/models/heart/plan.json'))  # the heart was planned part by part before this kit existed
    groups = {g['id']: g['name'] for g in plan['groups']}
    out['heart'] = {p['id']: {'name': p['name'], 'system': groups[p['group']], 'made_of': [p['name'].lower()]} for p in plan['parts']}
    print('heart', len(out['heart']), 'parts')
    for batch, listed in (('additions', ADDITIONS), ('additions-2', SECOND)):
        out[batch] = {key: {'name': name, 'system': organ, 'made_of': made_of} for key, (name, organ, made_of) in listed.items()}
    json.dump(out, open(f'{ROOT}/research/inside/parts-to-describe.json', 'w'), indent=1)
