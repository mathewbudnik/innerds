"""Pictures of the spaces: each one from its side with its walls, and a cut across it with the point in it.

    python3 -B models/body/points/spaces.py [part of an id ...]      shots/spaces-<n>.png
"""
import sys

from shots import BONES, HERE, ball, look, near, now
from places import places, view

WALL, FLOOR, HOLDS, NERVE, BLUE, GRAY = (.74, .34, .29), (.84, .60, .45), (.85, .15, .15), (.95, .80, .20), (.10, .30, 1.), (.62, .62, .60)
# walls | floor or back | what it holds | nerves; width of the picture; the cut goes across this axis
LIST = {
    'mediastinum': ('left-upper-lobe left-lower-lobe right-upper-lobe right-middle-lobe right-lower-lobe', 'diaphragm', 'heart aorta', '', 330, (0, 0, 1)),
    'carpal-tunnel': ('S-flexor-retinaculum', '', 'S-flexor-digitorum-superficialis S-flexor-digitorum-profundus S-flexor-pollicis-longus', 'S-median-nerve', 60, (0, 0, 1)),
    'axilla': ('S-pectoralis-minor S-pectoralis-major S-serratus-anterior', 'S-subscapularis S-teres-major S-latissimus-dorsi S-coracobrachialis', 'S-axillary-artery S-brachial-artery', 'S-median-nerve', 200, (0, 0, 1)),
    'femoral-triangle': ('S-sartorius S-adductor-longus', 'S-pectineus S-iliacus S-psoas-major', 'S-femoral-artery S-femoral-vein', 'S-femoral-nerve', 100, (0, 0, 1)),
    'popliteal-fossa': ('S-biceps-femoris S-semimembranosus S-semitendinosus S-gastrocnemius', 'S-plantaris S-popliteus', 'S-popliteal-artery S-popliteal-vein', 'S-tibial-nerve', 150, (0, 0, 1)),
    'cubital-fossa': ('S-brachioradialis S-pronator-teres', 'S-brachialis S-supinator', 'S-biceps-brachii S-brachial-artery', 'S-median-nerve S-radial-nerve', 110, (0, 0, 1)),
    'inguinal-canal': ('S-external-oblique', 'S-internal-oblique S-transversus-abdominis S-rectus-abdominis', '', '', 60, (1, 0, 0)),
    'anterior-triangle-of-neck': ('S-sternocleidomastoid S-trapezius', 'S-sternohyoid S-sternothyroid S-omohyoid S-thyrohyoid S-digastric S-mylohyoid larynx thyroid-gland', '', '', 170, (0, 0, 1)),
    'posterior-triangle-of-neck': ('S-sternocleidomastoid S-trapezius', 'S-splenius S-levator-scapulae S-scalenes S-omohyoid', '', '', 190, (0, 0, 1)),
    'pleural-cavity': ('S-upper-lobe right-middle-lobe S-lower-lobe', 'diaphragm', 'heart', '', 330, (0, 0, 1)),
    'pericardial-cavity': ('left-upper-lobe left-lower-lobe right-middle-lobe', 'diaphragm', 'heart aorta', '', 330, (0, 0, 1)),
    'peritoneal-cavity': ('left-rectus-abdominis right-rectus-abdominis', 'jejunum ileum transverse-colon', '', '', 330, (0, 0, 1)),
}
if __name__ == '__main__':
    words, ims = sys.argv[1:], []
    for k, (on, p, how) in places().items():
        name = k.replace('left-', '').replace('right-', '')
        if name not in LIST or words and not any(w in k for w in words):
            continue
        side = k.split('-')[0]
        *groups, wide, across = LIST[name]
        groups = [' '.join(q for q in g.replace('S-', side + '-').split() if q in now.PARTS) for g in groups]
        bones = ' '.join(b for b in near(p, wide * .75) if not (name == 'mediastinum' and 'vertebra' not in b and 'sternum' not in b))
        show = [(ids, c) for ids, c in zip(groups, (WALL, FLOOR, HOLDS, NERVE)) if ids]
        az, el = view(k)
        clear = name in ('mediastinum', 'carpal-tunnel', 'axilla', 'inguinal-canal', 'pleural-cavity', 'pericardial-cavity', 'peritoneal-cavity')
        ims.append(look.view([(ball(p, wide / 50), BLUE), (bones, look.BONE, .35 if clear else 1.)] + [(i, c, .45 if clear and c == WALL else 1.) for i, c in show], az=az, el=el, at=p, wide=wide, size=430, note=k))
        up = (0, 1, 0) if across == (0, 0, 1) else (0, 0, 1)
        ims.append(look.cut1([(ball(p, wide / 90), (.4, .6, 1.)), (bones, GRAY)] + show, p, across=across, up=up, wide=wide, size=430, note='cut'))
    for n in range(0, len(ims), 12):
        look.sheet(ims[n:n + 12], 4).save(f'{HERE}/shots/spaces-{n // 12 + 1}.png')
