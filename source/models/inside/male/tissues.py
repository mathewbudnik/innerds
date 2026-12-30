"""What every tissue of this organ looks like: sRGB color, roughness, opacity, picture (paint.py), and the grain web/kit/tissue.js lays on it.

Colors start from the patches measured on photographs (research/inside/male/swatches.json). Living pictures were taken under cool or violet
lamps and fixed organs are browner than life, so most are set between the two by eye; the order from pale to dark is kept."""
import os

TMP = f'{os.path.dirname(os.path.abspath(__file__))}/tmp'
GRAIN = dict(mottle=0, over=1, relief=0, fine=1)
_ = {   # name: (color, roughness, opacity, picture), grain
    # the testis: living #a996a7, fresh set right #f3e7d3; tubules living #997f71, fresh #ab7735; partitions #a197b1; epididymis #d7977f
    'coat': (['#ffffff', .22, 1, f'{TMP}/coat.png'], {**GRAIN, 'relief': .10, 'fine': 1.6}),
    'coat inside': (['#ddd2d2', .34], dict(mottle=.10, over=4, relief=.10, fine=1.2)),
    'tubules': (['#ffffff', .40, 1, f'{TMP}/tubules.png'], {**GRAIN, 'relief': .10, 'fine': .5}),
    'thread': (['#c69a7c', .34], dict(mottle=.10, over=2, relief=.06, fine=.4)),
    'partition': (['#d8cbc4', .38], dict(mottle=.10, over=2, relief=.10, fine=.6)),
    'net bed': (['#e2d6cc', .42], dict(mottle=.12, over=2.5, relief=.14, fine=.7)),
    'small duct': (['#d3a184', .36], dict(mottle=.10, over=1.5, relief=.08, fine=.4)),
    'epididymis': (['#ffffff', .28, 1, f'{TMP}/epididymis.png'], {**GRAIN, 'relief': .10, 'fine': .8}),
    # the cord: duct living, set right #d38e7b, vesicle #ddb7af; cremaster living #b7502b, #c15538; red and blue are the body map's code
    'duct': (['#dcab9a', .32], {'strands': [1.5, .45], 'second': '#dcab9a', 'glint': [.05, .04, .04]}),
    'cremaster': (['#a3473a', .38], {'strands': [.9, .3], 'second': '#c08a76', 'glint': [.07, .04, .03]}),
    'artery': (['#b8362f', .34], dict(mottle=.10, over=3, relief=.08, fine=1.0)),
    'vein': (['#3c66a6', .34], dict(mottle=.14, over=3, relief=.10, fine=1.2)),
    # the prostate: outside living, set right #b34c45, fascia over it #dbb7a6; the tints of the four zones are a code
    'prostate': (['#ffffff', .30, 1, f'{TMP}/gland.png'], {**GRAIN, 'relief': .14, 'fine': 1.1}),
    'prostate cut': (['#ffffff', .46, 1, f'{TMP}/prostate.png'], {**GRAIN, 'relief': .12, 'fine': .35, 'shine': .4}),
    'zone outer': (['#cc8d6c', .46], dict(mottle=.14, over=2.5, relief=.12, fine=.6)),
    'zone central': (['#e2b878', .46], dict(mottle=.14, over=2.5, relief=.12, fine=.6)),
    'zone transition': (['#b07f93', .46], dict(mottle=.14, over=2.5, relief=.12, fine=.6)),
    'zone front': (['#96463b', .46], dict(mottle=.14, over=2.5, relief=.12, fine=.6)),
    'urethra': (['#d98f80', .34], dict(mottle=.10, over=2, relief=.10, fine=.6)),
    'lining': (['#e2685a', .22], dict(mottle=.12, over=2, relief=.08, fine=.6)),
    'mound': (['#f3b9a3', .22], dict(mottle=.08, over=2, relief=.06, fine=.5)),
    'pocket': (['#7d2f2a', .4], GRAIN),
    'vesicle': (['#e6b6a6', .22], dict(mottle=.12, over=2.5, relief=.08, fine=.8)),
    'vesicle hollow': (['#8a5136', .30], dict(mottle=.16, over=1.5, relief=.10, fine=.5)),
    'vesicle wall': (['#d6a68e', .42], dict(mottle=.12, over=1.5, relief=.10, fine=.5)),
    'nerve': (['#e8cf82', .42], dict(mottle=.08, over=2, relief=.08, fine=.7)),
    'small gland': (['#d3a07f', .32], dict(mottle=.14, over=2, relief=.12, fine=.7)),
    # the penis: sheath fixed #fadcb0, #dbccb8; spongy tissue known only fixed (#5e3122, #bf8157, #7a5b46), made redder by eye for living blood
    'sheath': (['#e9dccb', .36], {'strands': [1.6, .45], 'second': '#e9dccb', 'glint': [.06, .05, .05]}),
    'sheath cut': (['#e6d3bc', .46], dict(mottle=.10, over=2, relief=.12, fine=.5)),
    'column': (['#7a3a33', .44], dict(mottle=.2, over=2.5, relief=.16, fine=.7)),
    'column cut': (['#ffffff', .46, 1, f'{TMP}/sponge.png'], {**GRAIN, 'relief': .14, 'fine': .3, 'shine': .4}),
    'spongy body': (['#ffffff', .30, 1, f'{TMP}/spongy.png'], dict(mottle=.16, over=3, relief=.12, fine=.9)),      # one picture for it and the glans, which are one body
    'artery wall': (['#d9988a', .4], GRAIN),
    # the neighbors, stand-ins: pelvis #e6dcc4 (body map), bowel #dfc4b8, muscle #a2625c; bladder muscle living #e6795b
    'pelvis': (['#efe6d2', .34, .3], {**GRAIN, 'clear': [.07, .50]}),
    'bladder wall': (['#f3c0ae', .26, .3], {**GRAIN, 'clear': [.06, .50]}),
    'bladder hollow': (['#f3cdbd', .22, .3], {**GRAIN, 'clear': [.02, .30]}),
    'bowel wall': (['#dfc4b8', .30, .3], {**GRAIN, 'clear': [.05, .40]}),
    'floor muscle': (['#a2625c', .50], {'strands': [1.8, .5], 'second': '#c99b8e', 'glint': [.05, .03, .025]}),
    'root muscle': (['#a4574c', .46], {'strands': [1.2, .4], 'second': '#c99b8e', 'glint': [.05, .03, .025]}),
    'fibrous sheet': (['#e2d3c6', .40], dict(mottle=.10, over=3, relief=.10, fine=.8)),
    'ureter': (['#d9a08c', .34], dict(mottle=.10, over=3, relief=.10, fine=.8)),
    'sac': (['#f4ebe8', .16, .3], {**GRAIN, 'clear': [.015, .24]}),
}
TISSUE = {k: v[0] for k, v in _.items()}
LOOK = {k: v[1] for k, v in _.items()}
