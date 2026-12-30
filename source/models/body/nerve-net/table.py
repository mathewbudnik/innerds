"""Writes table.json: one row for everything the net connects. Skin and organs are written down here; the muscles take their nerve and its source
from the checked facts in research/body/facts/. python3 table.py"""
import json, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
G = 'gray'


def skin(id, nerve, parts, area, where, tubes, sources, courses=(), **more):
    return dict(kind='skin', id=id, nerve=nerve, parts=[parts] if isinstance(parts, str) else parts, area=[area] if isinstance(area, str) else area, where=where, tubes=tubes, courses=[list(c) for c in courses], sources=sources, **more)


SKIN = [
    # ---------------------------------------------------------------- head and neck
    skin('forehead', 'Ophthalmic nerve: supraorbital, supratrochlear, infratrochlear, lacrimal and external nasal', 'eye-socket-nerves', 'ophthalmic', 'forehead and scalp to the crown, upper eyelid, back and tip of the nose',
         ['supraorbital', 'supratrochlear', 'infratrochlear', 'lacrimal', 'nasociliary'], [[G, 'pp. 887 to 888, Fig. 784'], ['supraorbital-block', '']], [(784, 'forehead, middle'), (784, 'forehead, outer'), (784, 'forehead, inner')], deepest=7.5),
    skin('cheek', 'Maxillary nerve: infraorbital nerve', 'trigeminal-nerve', 'maxillary', 'lower eyelid, side of the nose, upper lip, front of the cheek', ['infraorbital.*'], [[G, 'pp. 890 to 891, Fig. 784'], ['sp-maxillary', '']]),
    skin('temple', 'Zygomatic nerve, from the maxillary nerve: a branch to the temple and one to the cheekbone', 'trigeminal-nerve', ['temple', 'maxillary'], 'front of the temple, prominence of the cheek', ['trigeminal root, ganglion and maxillary nerve'],
         [[G, 'pp. 889 to 890, Fig. 784'], ['zygomatic', '']], rule='zygoma', deepest=0, approximate='the nerve has no tube of its own on the map: its way along the outer wall of the eye socket and through the cheekbone is drawn by rule'),
    skin('jaw', 'Mandibular nerve: auriculotemporal, buccal and mental', 'trigeminal-nerve', 'mandibular', 'temple, front of the ear, cheek, lower lip and chin', ['mental.*', 'long nerve of the cheek.*', 'nerve of the ear and temple.*'],
         [[G, 'pp. 895 to 897, Fig. 784'], ['sp-mandibular', '']], [(784, 'ear and temple'), (784, 'cheek')]),
    skin('neck', 'Transverse nerve of the neck', 'cervical-plexus', 'neck front', 'front and side of the neck', ['transverse cervical.*'], [[G, 'pp. 926 to 927, Figs. 784, 804'], ['cervical-nerves', '']]),
    skin('ear', 'Great auricular nerve', 'cervical-plexus', 'great auricular', 'skin over the parotid gland and the angle of the jaw, ear, bone behind the ear', ['great auricular.*'], [[G, 'pp. 926 to 927, Figs. 784, 804'], ['cervical-nerves', '']]),
    skin('behind-the-ear', 'Lesser occipital nerve', 'cervical-plexus', 'lesser occipital', 'side of the head behind the ear', ['lesser occipital'], [[G, 'p. 926, Figs. 784, 804'], ['cervical-nerves', '']]),
    skin('collar', 'Supraclavicular nerves', 'cervical-plexus', 'supraclavicular', 'top of the shoulder and of the chest down to about the second rib', ['supraclavicular.*'], [[G, 'pp. 927 to 928, Figs. 811 to 814'], ['cervical-nerves', '']], [(811, 'supraclavicular'), (813, 'supraclavicular')]),
    skin('back-of-head', 'Greater occipital nerve (back branch of C2)', 'greater-occipital-nerve', 'head back', 'back of the head from the upper line of the skull, where the neck muscles end, to the crown', ['greater occipital.*'], [[G, 'p. 922, Fig. 784'], ['sp-occipital', '']]),
    skin('back-of-neck', 'Back branches of C3 to C5 (C3: third occipital nerve)', 'cervical-spinal-nerves', 'neck back', 'back of the neck and lowest part of the back of the head', ['C[345] back branch'], [[G, 'pp. 922 to 923, Fig. 801'], ['sp-occipital', ''], ['third-occipital', '']], rule='neck_back', deepest=0),
    # ---------------------------------------------------------------- trunk
    skin('chest-front', 'Rib nerves: front skin branches', 'intercostal-nerves', [f'front T{k}' for k in range(2, 13)], 'a strip on each side of the middle of chest and belly', ['T([2-9]|1[0-2])'], [[G, 'pp. 945 to 948, Figs. 797, 819, 820'], ['sp-intercostal', '']], rule='ribs_front', deepest=7, strip='front'),
    skin('chest-side', 'Rib nerves: side skin branches, parting into a front and a back branch', 'intercostal-nerves', [f'side T{k}' for k in range(3, 12)], 'side of chest and belly', ['T([3-9]|1[01]), skin branch'], [[G, 'pp. 945 to 948, Fig. 820'], ['lateral-branch', '']], rule='ribs_side', deepest=0, strip='side'),
    skin('hip-top', 'Side branch of the twelfth rib nerve', 'intercostal-nerves', 'twelfth rib side', 'front of the buttock down to the bony point of the hip', ['T12, skin branch'], [[G, 'p. 948, Figs. 830, 831'], ['sp-abdwallnerves', '']], [(830, 'twelfth rib side')]),
    skin('upper-back', 'Back branches of the chest nerves', 'thoracic-spinal-nerves', [f'back T{k}' for k in range(1, 13)], 'skin of the back beside the spine, each nerve a strip of its own', ['T([1-9]|1[0-2]) back branch'], [[G, 'pp. 923 to 924, Figs. 801, 802'], ['back-branches', '']], rule='back_chest', deepest=0, strip='back'),
    skin('buttock-top', 'Back branches of L1 to L3 (superior cluneal nerves)', 'lumbar-spinal-nerves', 'buttock top', 'upper buttock', ['L[123] back branch'], [[G, 'p. 924, Figs. 801, 831'], ['cluneal', '']], rule='back_loins', deepest=0),
    skin('buttock-middle', 'Back branches of S1 to S3 (middle cluneal nerves)', 'sacral-spinal-nerves', 'sacral back', 'inner buttock and skin over the sacrum and tail bone', ['S[1-5]'], [[G, 'p. 925, Figs. 830, 831'], ['sp-spinalnerves', '']], [(830, 'sacral back')], deepest=0),
    skin('loin-front', 'Iliohypogastric nerve, front branch', 'lumbar-plexus', 'iliohypogastric front', 'skin above the pubic bone', ['iliohypogastric'], [[G, 'p. 951, Figs. 825, 827'], ['sp-lumbarplexus', '']], [(825, 'iliohypogastric front')], deepest=10),
    skin('loin-side', 'Iliohypogastric nerve, side branch', 'lumbar-plexus', 'iliohypogastric side', 'outer buttock', ['iliohypogastric'], [[G, 'p. 951, Figs. 830, 831'], ['sp-lumbarplexus', '']], [(830, 'iliohypogastric side')], deepest=0),
    skin('groin-inner', 'Ilioinguinal nerve', 'lumbar-plexus', 'ilioinguinal', 'uppermost inner thigh, root of the penis and upper scrotum; in women the mons and the front of the outer lips', ['ilio-inguinal'], [[G, 'p. 951, Figs. 825, 826'], ['ilioinguinal', '']], [(825, 'ilioinguinal')], deepest=10),
    skin('groin', 'Genitofemoral nerve, thigh branch', 'lumbar-plexus', 'groin', 'front of the uppermost thigh', ['genitofemoral, branch to the thigh'], [[G, 'p. 952, Figs. 825, 826'], ['genitofemoral', '']], [(825, 'groin')]),
    skin('scrotum', 'Genitofemoral nerve, genital branch', 'lumbar-plexus', 'genitofemoral', 'front of the scrotum; in women the mons and the outer lips', ['genitofemoral'], [[G, 'p. 952'], ['genitofemoral', '']], rule='scrotum'),
    skin('genital', 'Pudendal nerve: dorsal nerve, branch to the back passage', 'pudendal-nerve', 'pudendal', 'penis, skin round the back passage; in women the clitoris', ['pudendal'], [[G, 'p. 968'], ['sp-pudendal', ''], ['penis-nerve', '']], rule='seat', deepest=10),
    skin('between-legs', 'Pudendal nerve: perineal branch (posterior scrotal nerves)', 'pudendal-nerve', 'perineal', 'back half of the scrotum and skin between the legs; in women the back of the outer lips', ['pudendal, perineal branch'], [[G, 'p. 968'], ['sp-pudendal', ''], ['sp-scrotum', '']], rule='perineum', deepest=10),
    # ---------------------------------------------------------------- leg
    skin('thigh-outer', 'Lateral femoral cutaneous nerve', 'lateral-femoral-cutaneous-nerve', 'lateral thigh', 'outer thigh, front and back, to the knee', ['lateral femoral cutaneous.*'], [[G, 'p. 953, Figs. 825, 826, 830, 831'], ['sp-lfcn', '']], [(825, 'lateral thigh'), (830, 'lateral thigh')]),
    skin('thigh-front', 'Femoral nerve: front skin branches', 'femoral-nerve', 'front thigh', 'front and inner side of the thigh to the knee', ['front skin branch.*'], [[G, 'pp. 954 to 955, Figs. 825, 826'], ['sp-femoral', '']], [(825, 'front thigh, middle'), (825, 'front thigh, inner'), (830, 'front thigh, inner')]),
    skin('leg-inner', 'Saphenous nerve', 'femoral-nerve', 'saphenous', 'inner and front lower leg, inner edge of the foot to the ball of the big toe', ['saphenous.*'], [[G, 'p. 956, Figs. 825, 826, 830, 831'], ['sp-saphenous', '']], [(825, 'saphenous'), (830, 'saphenous')]),
    skin('thigh-back', 'Posterior femoral cutaneous nerve', 'sacral-plexus', 'back thigh', 'lower buttock, back of the thigh, hollow of the knee, upper calf', ['back skin nerve of the thigh'], [[G, 'pp. 959 to 960, Figs. 830, 831'], ['back-thigh', '']], [(830, 'buttock from below'), (830, 'back thigh')], deepest=0),
    skin('calf-outer', 'Lateral skin nerve of the calf, from the common fibular nerve', 'common-fibular-nerve', 'lateral leg', 'outer side of the upper lower leg', ['common fibular'], [[G, 'p. 964, Figs. 825, 826, 830, 831'], ['sp-comfib', '']], [(830, 'lateral leg'), (825, 'lateral leg')], deepest=0),
    skin('foot-top', 'Superficial fibular nerve', 'common-fibular-nerve', 'superficial fibular', 'lower outer leg, top of the foot and of the toes', ['superficial fibular.*'], [[G, 'p. 966, Figs. 825, 826'], ['foot-top', '']], deepest=8),
    skin('first-web', 'Deep fibular nerve', 'common-fibular-nerve', 'deep fibular', 'facing sides of the big and second toes', ['deep fibular, to.*'], [[G, 'p. 965, Fig. 826'], ['foot-top', '']], deepest=10),
    skin('calf-back', 'Sural nerve', ['sural-nerve'], 'sural', 'lower calf, outer edge of the heel and foot, little toe', ['sural.*'], [[G, 'pp. 962 to 963, Figs. 830, 831'], ['sp-sural', '']], [(830, 'sural')]),
    skin('heel', 'Tibial nerve: heel branch', 'tibial-nerve', 'heel', 'heel, inner side and underneath', ['heel branch'], [[G, 'p. 963, Fig. 834'], ['foot-nerves', '']]),
    skin('sole-inner', 'Medial plantar nerve', 'tibial-nerve', 'inner sole', 'inner two thirds of the sole, big toe to the inner half of the fourth', ['inner sole nerve', 'inner side of big toe', 'sole nerve to (big|second|third).*'], [[G, 'p. 963, Fig. 834'], ['foot-nerves', '']], deepest=15),
    skin('sole-outer', 'Lateral plantar nerve', 'tibial-nerve', 'outer sole', 'outer third of the sole, little toe and outer half of the fourth', ['outer sole nerve', 'outer side of little toe', 'sole nerve to fourth.*'], [[G, 'p. 964, Fig. 834'], ['foot-nerves', '']], deepest=15),
    # ---------------------------------------------------------------- arm
    skin('shoulder', 'Upper lateral cutaneous nerve of the arm (axillary nerve)', 'axillary-nerve', 'axillary', 'skin over the lower deltoid', ['axillary', 'upper lateral cutaneous.*'], [[G, 'p. 934, Figs. 811 to 814'], ['arm-skin', '']], [(813, 'axillary'), (811, 'axillary')], deepest=0),
    skin('arm-back', 'Radial nerve: posterior and lower lateral cutaneous nerves of the arm, posterior cutaneous nerve of the forearm', 'radial-nerve', 'radial arm', 'back and lower outer side of the upper arm, back of the forearm', ['posterior cutaneous of forearm'], [[G, 'p. 943, Figs. 811 to 814'], ['arm-skin', '']],
         [(813, 'radial upper arm'), (813, 'radial forearm'), (811, 'radial lower arm')], **{'from': ['radial and its superficial branch', 'posterior cutaneous of forearm']}),
    skin('arm-inner', 'Medial cutaneous nerve of the arm', 'brachial-plexus', 'medial arm', 'inner side of the upper arm', ['medial cord'], [[G, 'p. 937, Figs. 811 to 814'], ['medial-arm', '']], [(811, 'medial arm'), (813, 'medial arm')], deepest=0),
    skin('armpit', 'Intercostobrachial nerve (side branch of the second rib nerve)', 'intercostal-nerves', 'intercostobrachial', 'armpit and upper inner and back side of the arm', ['T2, skin branch'], [[G, 'pp. 945 to 946, Figs. 811 to 814, 820'], ['arm-skin', '']], [(811, 'intercostobrachial'), (813, 'intercostobrachial')], deepest=14),
    skin('forearm-inner', 'Medial cutaneous nerve of the forearm', 'brachial-plexus', 'medial forearm', 'front of the upper arm, inner half of the forearm, front and back', ['medial cutaneous of forearm'], [[G, 'p. 937, Figs. 811 to 814'], ['medial-forearm', '']], [(811, 'medial forearm'), (813, 'medial forearm')]),
    skin('forearm-outer', 'Lateral cutaneous nerve of the forearm (musculocutaneous nerve)', 'musculocutaneous-nerve', 'lateral forearm', 'outer half of the forearm to the ball of the thumb', ['lateral cutaneous of forearm.*'], [[G, 'pp. 935 to 936, Figs. 811 to 814'], ['arm-skin', '']], [(811, 'lateral forearm'), (813, 'lateral forearm')]),
    skin('hand-back-outer', 'Radial nerve: superficial branch', 'radial-nerve', 'radial back', 'outer back of the hand, back of the thumb and of the next two and a half fingers to the middle joint', ['radial and its superficial branch', 'radial, back of.*'], [[G, 'pp. 943 to 944, Figs. 812, 814'], ['hand-skin', '']]),
    skin('hand-back-inner', 'Ulnar nerve: back branch', 'ulnar-nerve', 'ulnar back', 'inner back of the hand, back of the little finger and half of the ring finger', ['ulnar, back.*'], [[G, 'p. 940, Fig. 814'], ['hand-skin', '']]),
    skin('hand-palm-inner', 'Ulnar nerve: branch to the palm and superficial branch', 'ulnar-nerve', 'ulnar palm', 'inner palm, little finger and half of the ring finger', ['ulnar, (ring|little).*', 'ulnar'], [[G, 'p. 940, Figs. 811, 812'], ['hand-skin', '']], rule='palm', palmX=[.22, .2, .2, .24], deepest=8.5),
    skin('hand-palm-outer', 'Median nerve: branch to the palm and finger nerves', 'median-nerve', 'median palm', 'outer palm, thumb to the outer half of the ring finger, and the backs of their tips', ['median', 'median, (thumb (outer|inner)|index|middle).*'], [[G, 'pp. 938 to 939, Figs. 811, 812, 814'], ['hand-skin', '']], rule='palm', palmX=[.5, .5, .5, .52], deepest=9),
]

# -------------------------------------------------------------------- muscles
# at: how far down the muscle its nerve goes in (0 its upper end, 1 its lower end); without a source it is .25 to .5 of the fleshy part, where most of those with a source lie
# tubes: the nerves of the map a branch may leave: (part, name as a pattern). mode "many": twigs straight from several nerves, `gap` mm apart.
MIDDLE = 'between a quarter and half way down the fleshy part, on the side of the nerve (rule)'
R, D, U, MD, AI, MC = ('radial-nerve', 'radial and its superficial branch'), ('radial-nerve', 'deep branch.*'), ('ulnar-nerve', 'ulnar'), ('median-nerve', 'median'), ('median-nerve', 'anterior interosseous'), ('musculocutaneous-nerve', 'musculocutaneous')
UD, TH, TB, DF, SF, IN, OU, OD = ('ulnar-nerve', 'ulnar, deep branch'), ('median-nerve', 'median, thumb muscles'), ('tibial-nerve', 'tibial'), ('common-fibular-nerve', 'deep fibular'), ('common-fibular-nerve', 'superficial fibular'), ('tibial-nerve', 'inner sole nerve'), ('tibial-nerve', 'outer sole nerve'), ('tibial-nerve', 'outer sole nerve, deep branch')
HAM, SG, IG, MB = ('sciatic-nerve', 'branch to the hamstring muscles'), ('sacral-plexus', 'superior gluteal'), ('sacral-plexus', 'inferior gluteal'), ('sacral-plexus', 'sacral plexus, main band')
OF, OB, MA = ('obturator-nerve', 'obturator, front branch'), ('obturator-nerve', 'obturator, back branch'), ('trigeminal-nerve', 'mandibular and inferior alveolar')
F = lambda x: ('facial-nerve', f'facial, ({x})')
RIB = lambda a, b: ('intercostal-nerves', '|'.join(f'T{k}' for k in range(a, b + 1)))
BACK = lambda *k: [(p, '|'.join(f'{a}{i} back branch' for i in range(b, c + 1))) for p, a, b, c in k]


def m(id, *tubes, at=None, entry=None, by=None, **more):
    r = dict(kind='muscle', id=id, tubes=[list(t) for t in tubes], mode='many' if 'gap' in more else 'one', **more)
    if at: r['at'] = list(at)
    r['entry'] = entry or ('twigs all along the muscle, from the nerves that cross it' if 'gap' in more else MIDDLE)
    if by: r['entrySource'] = by
    return r


DEEP = 'on its deep surface'
MUSCLES = [
    # leg and hip
    m('rectus-femoris', ('femoral-nerve', 'branch to rectus femoris'), at=(.12, .35), entry='upper part, ' + DEEP, by=[G, 'p. 955']),
    m('sartorius', ('femoral-nerve', 'front skin branch, middle|femoral'), at=(.1, .3), entry='10 to 30 percent of the way from the hip bone spine to the inner knee', by=['sartorius-entry', '']),
    m('iliacus', ('femoral-nerve', 'femoral'), ('lumbar-plexus', 'L[34] to femoral')), m('psoas-major', ('lumbar-spinal-nerves', 'L[123]'), ('lumbar-plexus', 'L2 to L4.*|loop L1 to L2|L3 to femoral'), gap=30, near=40),
    m('vastus-intermedius', ('femoral-nerve', 'branch to vastus lateralis and intermedius'), at=(.3, .55), entry='front surface, about the middle of the thigh', by=[G, 'p. 955']),
    m('vastus-lateralis', ('femoral-nerve', 'branch to vastus lateralis and intermedius')), m('vastus-medialis', ('femoral-nerve', 'branch to vastus medialis'), at=(.4, .6), entry='about its middle', by=[G, 'p. 955']),
    m('pectineus', ('femoral-nerve', 'femoral')), m('adductor-longus', OF, at=(.3, .5), entry='about 31 percent of the way from the pubic joint to the inner knee', by=['adductor-entry', '']), m('adductor-brevis', OF, OB), m('gracilis', OF),
    m('adductor-magnus', OB, at=(.2, .4), entry='upper second fifth of the muscle, front', by=['adductor-entry', ''], also=[list(HAM)]), m('adductor-minimus', OB), m('obturator-externus', OB, ('obturator-nerve', 'obturator')),
    m('gluteus-maximus', IG, entry=DEEP, by=[G, 'p. 959']), m('gluteus-medius', SG, entry=DEEP, by=[G, 'p. 959']), m('gluteus-minimus', SG), m('tensor-fasciae-latae', SG),
    m('piriformis', ('sacral-plexus', 'S[12] to plexus')), m('obturator-internus', MB), m('gemellus-superior', MB), m('gemellus-inferior', MB), m('quadratus-femoris', MB, entry=DEEP, by=[G, 'p. 958']),
    m('biceps-femoris', HAM, heads={'short': [['sciatic-nerve', 'sciatic']]}), m('semitendinosus', HAM), m('semimembranosus', HAM),
    m('gastrocnemius', heads={'medial': [['tibial-nerve', 'branch to the inner calf muscle']], 'lateral': [['tibial-nerve', 'branch to the outer calf muscle']]}), m('soleus', TB), m('plantaris', TB),
    m('popliteus', TB, entry='surface that faces the nerve', by=['popliteus-entry', '']), m('tibialis-posterior', TB), m('flexor-digitorum-longus', TB), m('flexor-hallucis-longus', TB),
    m('tibialis-anterior', DF), m('extensor-digitorum-longus', DF), m('extensor-hallucis-longus', DF), m('fibularis-tertius', DF), m('fibularis-longus', SF), m('fibularis-brevis', SF),
    m('extensor-hallucis-brevis', ('common-fibular-nerve', 'deep fibular.*')), m('abductor-hallucis', IN), m('flexor-digitorum-brevis', IN), m('flexor-hallucis-brevis', ('tibial-nerve', 'inner side of big toe'), IN), m('quadratus-plantae', OU), m('foot-abductor-digiti-minimi', OU, ('tibial-nerve', 'outer side of little toe')),
    m('foot-flexor-digiti-minimi-brevis', ('tibial-nerve', 'outer side of little toe'), OU), m('adductor-hallucis', OD), m('foot-plantar-interossei', OD), m('foot-lumbricals', OD, heads={'first': [['tibial-nerve', 'sole nerve to big and second toe'], list(IN)]}),
    # shoulder and arm
    m('deltoid', ('axillary-nerve', 'axillary'), entry=DEEP, by=[G, 'p. 934']), m('teres-minor', ('axillary-nerve', 'axillary')), m('supraspinatus', ('brachial-plexus', 'suprascapular'), entry='second and third quarter of its length', by=['supraspinatus-entry', '']), m('infraspinatus', ('brachial-plexus', 'suprascapular')),
    m('subscapularis', ('brachial-plexus', 'posterior cord')), m('teres-major', ('brachial-plexus', 'posterior cord'), via=['subscapular artery']),
    m('latissimus-dorsi', ('brachial-plexus', 'posterior cord'), at=(.1, .34), via=['subscapular artery', 'thoracodorsal artery'], entry='20 to 40 percent of the way from the upper arm bone to the line between the fifth chest vertebra and the hip crest', by=['latissimus-entry', '']),
    m('pectoralis-major', ('brachial-plexus', 'lateral cord'), heads={'abdominal': [['brachial-plexus', 'medial cord']]}, entry=DEEP, by=[G, 'p. 933']), m('pectoralis-minor', ('brachial-plexus', 'medial cord'), entry=DEEP, by=[G, 'p. 933']), m('subclavius', ('brachial-plexus', 'C5 and upper trunk')),
    m('serratus-anterior', ('brachial-plexus', 'long thoracic'), gap=26, near=60, entry='a twig to every slip, on its outer surface', by=[G, 'p. 933']), m('rhomboid-major', ('cervical-spinal-nerves', 'C5'), ('brachial-plexus', 'C5 and upper trunk'), at=(0, .35), via=['dorsal scapular artery'], entry='upper part, at the level of the last neck and first chest vertebra', by=['rhomboid-entry', '']),
    m('rhomboid-minor', ('cervical-spinal-nerves', 'C5'), ('brachial-plexus', 'C5 and upper trunk'), via=['dorsal scapular artery'], entry='its middle, at the level of the last neck and first chest vertebra', by=['rhomboid-entry', '']), m('levator-scapulae', ('cervical-spinal-nerves', 'C5'), ('cervical-plexus', 'loop C4.*|C3 to.*')),
    m('trapezius', ('accessory-nerve', 'accessory'), entry=DEEP, by=[G, 'p. 914'], gap=48, near=60), m('sternocleidomastoid', ('accessory-nerve', 'accessory'), at=(.12, .4), entry='upper part', by=[G, 'p. 914']),
    m('biceps-brachii', ('musculocutaneous-nerve', 'branch to biceps'), MC), m('brachialis', MC), m('coracobrachialis', MC), m('triceps-brachii', R), m('anconeus', R),
    m('brachioradialis', R), m('extensor-carpi-radialis-longus', R), m('extensor-carpi-radialis-brevis', R, D), m('supinator', D),
    *[m(i, D) for i in ('extensor-digitorum', 'extensor-digiti-minimi', 'extensor-carpi-ulnaris', 'abductor-pollicis-longus', 'extensor-pollicis-brevis', 'extensor-pollicis-longus', 'extensor-indicis')],
    *[m(i, MD, at=(.1, .4)) for i in ('pronator-teres', 'flexor-carpi-radialis', 'palmaris-longus', 'flexor-digitorum-superficialis')], m('flexor-carpi-ulnaris', U), m('flexor-digitorum-profundus', AI, also=[list(U)]), m('flexor-pollicis-longus', AI), m('pronator-quadratus', AI, entry=DEEP, by=[G, 'p. 938']),
    m('abductor-pollicis-brevis', TH), m('opponens-pollicis', TH), m('flexor-pollicis-brevis', TH, heads={'^flexor': [list(UD)]}), m('adductor-pollicis', UD), m('hand-abductor-digiti-minimi', UD), m('hand-flexor-digiti-minimi-brevis', UD), m('hand-opponens-digiti-minimi', UD),
    m('hand-dorsal-interossei', UD), m('hand-palmar-interossei', UD), m('hand-lumbricals', UD, heads={'@1': [['median-nerve', 'median, index outer side']], '@2': [['median-nerve', 'median, index and middle.*']]}, count=True, by=[G, 'p. 465'], entry='the two next to the thumb from the median nerve, the other two from the ulnar nerve'),
    # chest, belly, back
    m('outer-intercostal-muscles', RIB(1, 11), gap=40, near=24), m('inner-intercostal-muscles', RIB(1, 11), gap=44, near=24), m('transversus-thoracis', RIB(2, 6), gap=24), m('serratus-posterior-superior', RIB(1, 4), gap=24), m('serratus-posterior-inferior', RIB(9, 12), gap=32),
    m('external-oblique', RIB(5, 12), ('lumbar-plexus', 'iliohypogastric'), gap=36, sheet=True), *[m(i, RIB(7, 12), ('lumbar-plexus', 'iliohypogastric|ilio-inguinal'), gap=38, sheet=True) for i in ('internal-oblique', 'transversus-abdominis')], m('rectus-abdominis', RIB(7, 12), gap=30, near=70),
    m('quadratus-lumborum', ('intercostal-nerves', 'T12'), ('lumbar-plexus', 'iliohypogastric|ilio-inguinal'), gap=20),
    m('erector-spinae', *BACK(('thoracic-spinal-nerves', 'T', 1, 12), ('lumbar-spinal-nerves', 'L', 1, 5), ('cervical-spinal-nerves', 'C', 3, 8)), gap=34, near=60), m('deep-spine-muscles', *BACK(('thoracic-spinal-nerves', 'T', 1, 12), ('lumbar-spinal-nerves', 'L', 1, 5), ('cervical-spinal-nerves', 'C', 3, 8)), gap=26),
    m('semispinalis', *BACK(('thoracic-spinal-nerves', 'T', 1, 6), ('cervical-spinal-nerves', 'C', 3, 8)), gap=26), m('splenius', *BACK(('cervical-spinal-nerves', 'C', 3, 8)), gap=24), m('suboccipital-muscles', ('cervical-spinal-nerves', 'C1 back branch')),
    m('scalenes', ('cervical-spinal-nerves', 'C[3-8]'), gap=22), m('deep-neck-flexors', ('cervical-spinal-nerves', 'C[1-7]'), ('cervical-plexus', 'loop.*'), gap=20),
    m('pelvic-floor', ('pudendal-nerve', '.*'), ('sacral-spinal-nerves', 'S[34]'), gap=22), m('anal-sphincter', ('pudendal-nerve', '.*back passage'), gap=11), m('diaphragm', ('phrenic-nerve', 'phrenic, branch.*'), gap=30, near=30, stay=True, entry='its under surface', by=[G, 'pp. 928 to 929'], nerve='Phrenic nerve', nerveSource=G),
    # head and neck
    m('eye-muscles', ('eye-socket-nerves', 'oculomotor, lower branch'), heads={'superior rectus|levator': [['eye-socket-nerves', 'oculomotor, upper branch']], 'superior oblique': [['eye-socket-nerves', 'trochlear']]}, skip='lateral rectus|[Tt]rochlea', rear=True, pulley=21, entry=MIDDLE + '; the lateral rectus stays bare, its nerve is not on the map'),
    m('masseter', MA, at=(.05, .45), entry='upper half, behind and in the middle, ' + DEEP, by=['masseter-entry', '']), m('temporalis', MA, at=(.35, .9), entry=DEEP, by=[G, 'p. 895']), m('medial-pterygoid', MA, entry=DEEP, by=[G, 'p. 894']), m('lateral-pterygoid', MA, entry=DEEP, by=[G, 'p. 895']),
    m('mylohyoid', MA, dive=9, below=True, entry='its under surface; the branch leaves just above the opening in the jaw bone and runs down along the inner face of the jaw', by=['mylohyoid-nerve', '']), m('digastric', F('trunk'), heads={'front': [['@mylohyoid', '']]}, entry='front belly from the end of the branch to the mylohyoid, hind belly near its middle', by=[G, 'p. 897']), m('stylohyoid', F('trunk'), skip='ligament'), m('platysma', F('neck branch'), gap=20), m('buccinator', F('(upper|lower) cheek branch|cheek branch.*')),
    m('depressor-anguli-oris', F('(lower cheek branch|branch along the lower jaw)')), m('mentalis', F('branch along the lower jaw')), m('frontal-belly-of-occipitofrontalis', F('temporal branch')), m('occipital-belly-of-occipitofrontalis', F('trunk')), m('orbicularis-oculi', F('temporal branch|cheekbone branch'), gap=13, stay=True, by=[G, 'p. 905'], entry='upper half from the temporal branch, lower half from the branch over the cheekbone'),
    m('levator-labii-superioris', F('(cheekbone|upper cheek) branch|cheek branch.*')), m('zygomaticus-minor', F('(cheekbone|upper cheek) branch|cheek branch.*')), m('zygomaticus-major', F('(cheekbone|upper cheek) branch|cheek branch.*')), m('orbicularis-oris', F('(upper|lower) cheek branch|cheek branch.*|branch along the lower jaw'), gap=12, near=60, stay=True),
    *[m(i, ('cervical-plexus', 'loop C2 to C3|C3 to the nerve point')) for i in ('omohyoid', 'sternohyoid', 'sternothyroid')], *[m(i, ('cervical-spinal-nerves', 'C1'), ('cervical-plexus', 'loop C1 to C2')) for i in ('geniohyoid', 'thyrohyoid')],
    m('larynx-muscles', ('vagus-nerve', 'recurrent laryngeal|superior laryngeal.*'), gap=9),
]

# -------------------------------------------------------------------- organs
# ids: the parts of the map the twigs end in or on. parts: the nerves of the map the twigs belong to. along: the arteries or airways the threads follow.
def organ(ids, nerve, parts, along, how, *sources, id=None): return dict(kind='organ', id=id or (ids[0] if len(ids) == 1 else ids[0].split('-', 1)[-1]), ids=ids, nerve=nerve, parts=parts, along=along, how=how, sources=[list(x) for x in sources])


def cord(id, nerve, parts, start, end, *sources): return dict(kind='cord', id=id, nerve=nerve, parts=parts, start=start, end=end, sources=[list(x) for x in sources])


LR = lambda x: [f'left-{x}', f'right-{x}']
H, SO, BO, PE = ['nerves-of-the-heart'], ['solar-plexus'], ['nerves-of-the-bowel'], ['nerves-of-the-pelvis']
ORGANS = [
    # ---------------------------------------------------------------- cords from the nerves of the map to the four networks
    cord('greater-splanchnic', 'Greater splanchnic nerve', LR('sympathetic-trunk'), 'sympathetic trunk at the fifth to ninth chest nerve', 'upper part of the celiac ganglion', [G, 'p. 981, Fig. 845'], ['sp-greater-splanchnic', '']),
    cord('lesser-splanchnic', 'Lesser splanchnic nerve', LR('sympathetic-trunk'), 'sympathetic trunk at the tenth and eleventh chest nerve', 'lower part of the celiac ganglion', [G, 'p. 981, Fig. 845'], ['sp-splanchnic', '']),
    cord('lowest-splanchnic', 'Lowest splanchnic nerve', LR('sympathetic-trunk'), 'sympathetic trunk at the twelfth chest nerve', 'nerves around the kidney artery', [G, 'p. 981, Fig. 845'], ['sp-splanchnic', '']),
    cord('lumbar-splanchnic', 'Branches of the sympathetic trunk in the loin', LR('sympathetic-trunk'), 'sympathetic trunk at the first to third loin nerve', 'nerves on the front of the aorta and in front of the lowest vertebra of the loin', [G, 'p. 984'], ['sp-splanchnic', '']),
    cord('pelvic-splanchnic', 'Pelvic splanchnic nerves', LR('sacral-spinal-nerves'), 'second to fourth sacral nerve', 'network beside the rectum', [G, 'pp. 984, 987 to 988'], ['sp-hypogastric', '']),
    cord('sacral-splanchnic', 'Sacral branches of the sympathetic trunk', LR('sympathetic-trunk'), 'sympathetic trunk at the first two sacral nerves', 'network beside the rectum', [G, 'pp. 984, 988'], ['sp-hypogastric', '']),
    cord('cardiac-sympathetic', 'Upper, middle and lower cardiac nerve', LR('sympathetic-trunk'), 'neck part of the sympathetic trunk', 'networks at the base of the heart; the upper left one goes to the front network under the arch of the aorta', [G, 'pp. 979 to 980, 984 to 985, Fig. 838'], ['heart-review', '']),
    cord('cardiac-vagus', 'Cardiac branches of the vagus nerve', LR('vagus-nerve'), 'vagus nerve in the neck, high and low', 'networks at the base of the heart; the lower left one goes to the front network under the arch of the aorta', [G, 'pp. 912, 984 to 985'], ['heart-review', '']),
    cord('lung-sympathetic', 'Twigs of the sympathetic trunk to the lung', LR('sympathetic-trunk'), 'sympathetic trunk at the third and fourth chest nerve', 'nerves behind the root of the lung', [G, 'pp. 913, 981'], ['sp-lungs', '']),
    cord('hepatic-vagus', 'Liver branch of the left vagus nerve', ['left-vagus-nerve'], 'left vagus nerve where the gullet meets the stomach', 'nerves around the liver artery', [G, 'p. 913'], ['sp-liver', '']),
    # ---------------------------------------------------------------- chest and throat
    organ(['heart'], 'Cardiac plexus: vagus nerves and sympathetic trunk', H, ['coronary-arteries'], 'threads along both coronary arteries, twigs from there over the outer face of the heart', [G, 'pp. 984 to 985, Fig. 838'], ['heart-review', '']),
    organ(['left-upper-lobe', 'left-lower-lobe'], 'Pulmonary plexus: vagus nerve and sympathetic trunk', ['left-vagus-nerve'], ['left-bronchial-tree'], 'one thread in front of the root of the lung and one behind it, then along the airways', [G, 'pp. 913, 981'], ['sp-lungs', ''], id='left-lung'),
    organ(['right-upper-lobe', 'right-middle-lobe', 'right-lower-lobe'], 'Pulmonary plexus: vagus nerve and sympathetic trunk', ['right-vagus-nerve'], ['right-bronchial-tree'], 'one thread in front of the root of the lung and one behind it, then along the airways', [G, 'pp. 913, 981'], ['sp-lungs', ''], id='right-lung'),
    organ(['trachea'], 'Vagus nerve: recurrent laryngeal nerve', LR('vagus-nerve'), [], 'twigs straight from the nerve that climbs beside the windpipe', [G, 'p. 912']),
    organ(['esophagus'], 'Vagus nerves: esophageal plexus and recurrent laryngeal nerve', LR('vagus-nerve'), [], 'twigs straight from the nerves that run along the gullet', [G, 'pp. 912 to 913'], ['sp-gullet', '']),
    organ(['tongue'], 'Lingual nerve (front two thirds)', LR('trigeminal-nerve'), [], 'twigs from the end of the lingual nerve into the front two thirds; the back third stays bare, its nerve is not on the map', [G, 'p. 895'], ['sp-mandibular', '']),
    organ(['pharynx'], 'Pharyngeal plexus: vagus nerve', LR('vagus-nerve'), [], 'one branch to the middle constrictor of the throat, twigs from there over the back and side of the throat', [G, 'pp. 911 to 912']),
    organ(['soft-palate'], 'Pharyngeal plexus: vagus nerve', LR('vagus-nerve'), [], 'twigs from the branch to the throat', [G, 'p. 912']),
    # ---------------------------------------------------------------- upper belly
    organ(['stomach'], 'Vagus nerves: the left one in front, the right one behind', LR('vagus-nerve'), [], 'twigs straight from the vagus nerves on the front and back face', [G, 'p. 913'], ['sp-stomach', '']),
    organ(['liver'], 'Hepatic plexus: celiac plexus, with a branch of the left vagus nerve', SO, ['celiac-arteries'], 'threads along the liver artery and its branches inside the liver, twigs at their ends', [G, 'pp. 913, 986, Fig. 848'], ['sp-liver', ''], ['liver-2025', '']),
    organ(['gallbladder'], 'Hepatic plexus', SO, ['celiac-arteries'], 'twigs from the threads along the liver artery', [G, 'p. 986, Fig. 848'], ['sp-liver', '']),
    organ(['duodenum'], 'Plexus along the gastroduodenal artery', SO, ['celiac-arteries'], 'twigs from the threads along the arteries at the head of the pancreas', [G, 'p. 986'], ['sp-small-bowel', '']),
    organ(['pancreas'], 'Celiac plexus', SO, ['celiac-arteries'], 'twigs from the threads along the arteries of spleen and pancreas', [G, 'pp. 986 to 987'], ['sp-pancreas', '']),
    organ(['spleen'], 'Splenic plexus', SO, ['celiac-arteries'], 'threads along the splenic artery, twigs into the spleen', [G, 'p. 986, Fig. 848'], ['sp-spleen', '']),
    organ(LR('adrenal-gland'), 'Suprarenal plexus', SO, [], 'short twigs straight from the celiac ganglion beside it', [G, 'p. 987, Fig. 848'], ['sp-celiac-ganglia', '']),
    organ(LR('kidney'), 'Renal plexus', SO, LR('renal-artery'), 'up to three threads along the kidney artery and its branches', [G, 'p. 987, Figs. 848, 849'], ['sp-kidney', '']),
    # ---------------------------------------------------------------- bowel
    *[organ([i], 'Superior mesenteric plexus', BO, ['superior-mesenteric-artery'], 'threads along the upper bowel artery and its branches, twigs from there through the fold that carries the bowel', [G, 'p. 987, Fig. 848'], [x, '']) for i, x in (('jejunum', 'sp-small-bowel'), ('ileum', 'sp-small-bowel'), ('appendix', 'sp-celiac-ganglia'), ('ascending-colon', 'sp-celiac-ganglia'), ('transverse-colon', 'sp-celiac-ganglia'))],
    organ(['descending-colon'], 'Inferior mesenteric plexus', BO, ['inferior-mesenteric-artery'], 'threads along the lower bowel artery, twigs from there to the descending and sigmoid bowel', [G, 'p. 987, Fig. 849'], ['sp-sigmoid', '']),
    organ(['rectum'], 'Upper part: inferior mesenteric plexus. Lower part: pelvic plexus', BO + PE, ['inferior-mesenteric-artery'], 'from above along the artery, from the side straight from the network beside the rectum', [G, 'pp. 987 to 988'], ['sp-hypogastric', '']),
    # ---------------------------------------------------------------- pelvis and genitals
    organ(['bladder'], 'Vesical plexus, part of the pelvic plexus', PE, [], 'twigs from the front of the network beside the rectum', [G, 'p. 988, Fig. 849'], ['sp-bladder', ''], ['sp-hypogastric', '']),
    organ(['prostate'], 'Prostatic plexus, part of the pelvic plexus', PE, [], 'twigs from the lower part of the network beside the rectum', [G, 'p. 988, Fig. 849'], ['sp-hypogastric', '']),
    organ(['seminal-vesicles'], 'Vesical and prostatic plexus', PE, [], 'twigs from the network beside the rectum', [G, 'p. 988, Fig. 849'], ['sp-hypogastric', '']),
    organ(['sperm-ducts'], 'Vesical plexus', PE, [], 'twigs from the network beside the rectum to the part of the duct behind the bladder', [G, 'p. 988']),
    organ(['penis'], 'Cavernous nerves, from the prostatic plexus', PE, [], 'one cord on each side past the prostate and under the pubic arch into the erectile body; in women the same network goes on to the vagina, the vestibule and the clitoris', [G, 'pp. 988 to 989'], ['sp-hypogastric', '']),
    organ(['testes'], 'Spermatic plexus', SO, ['testicular-arteries'], 'one thread from the nerves round the kidney artery, joined by one from the nerves on the aorta, all along the artery to the testis; in women the ovarian plexus runs from the nerves round the kidney artery to the ovary (where they come from: Gray only)', [G, 'pp. 985, 987, Fig. 848'], ['sp-testes', ''], ['sp-ovary', '']),
]


def forms(x):
    """every reading of a pattern: its brackets and bars written out"""
    m = re.search(r'\(([^()]*)\)', x); return [f for p in m[1].split('|') for f in forms(x[:m.start()] + p + x[m.end():])] if m else x.split('|')


def dead(rows, T):
    """the readings of patterns for nerves that fit no nerve of the map on one side"""
    out = []
    for r in rows:
        if r['kind'] == 'skin': W = [(r['parts'], x) for x in r['tubes'] + r.get('from', [])]
        elif r['kind'] == 'muscle': W = [([p], x) for t in (r['tubes'], r.get('also', []), *r.get('heads', {}).values()) for p, x in t if p[0] != '@']
        else: continue
        out += [f"{r['id']} {sd}: {f}" for P, x in W for f in forms(x) for sd in ('left', 'right') if not any(t['part'] in P and t['side'] in (sd, None) and re.fullmatch(f, t['name']) for t in T)]
    return out


def main():
    """joins the muscles with the checked facts that say which nerve serves them, and writes table.json"""
    facts = {}
    for f in ('leg', 'more', 'trunk-arm'):
        d = json.load(open(f'{HERE}/../../../research/body/facts/muscles-{f}.json')); P = d['parts']
        for k, v in (P.items() if isinstance(P, dict) else [(x['id'], x) for x in P]):
            for x in (v['facts'] if isinstance(v, dict) else v):
                if x['label'].lower().startswith('nerve'): facts[k] = x['value'], x['source'], f'muscles-{f}'
    ids = [p['id'] for p in json.load(open(f'{HERE}/../../../web/_net/manifest.json'))['parts']]
    for r in MUSCLES:
        r['sides'] = 2 if 'left-' + r['id'] in ids else 1
        if r['id'] in facts: r['nerve'], r['nerveSource'], r['nerveSourceFile'] = facts[r['id']]
        elif 'nerve' not in r: print('no fact for', r['id'])
    out = SKIN + MUSCLES + ORGANS; json.dump(out, open(HERE + '/table.json', 'w'), indent=0, ensure_ascii=False); have = {r['id'] for r in MUSCLES}; print(len(SKIN), 'skin,', len(MUSCLES), 'muscles,', len(ORGANS), 'organs and cords; a fact but no row:', [k for k in facts if k not in have])
    return out


if __name__ == '__main__': main()
