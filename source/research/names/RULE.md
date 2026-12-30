# How parts are named
1. Every part goes by its anatomical name: the US English term of Terminologia Anatomica, second edition (TA2, FIPAT 2019; research/names/ta2.json, `also` = its official English synonyms). Muscles without the word "muscle" (Rectus femoris). American spelling.
2. Where TA2 gives several equal names, the one US anatomy courses use most (Adrenal gland, Esophagus).
3. One name only: no everyday word, no second name in brackets. Everyday words and eponyms (thigh bone, Achilles tendon, Eustachian tube) go under "also": the sheet says "Also called ...", and the search finds them.
4. What TA2 does not reach (cells, layers of the skin): the term of Terminologia Histologica or of our sources (Melanocytes, Sarcoplasmic reticulum).
5. Several things shown as one: named by what they hold or by their region, in anatomical words (Axillary lymph nodes, Arteries of the left foot). "Leg" is knee to ankle, "arm" shoulder to elbow; "abdominal", not "belly"; "thoracic", not "chest".
6. The systems too: Skeletal, Muscular, Nervous, Circulatory, Respiratory, Digestive, Urinary, Endocrine, Lymphatic, Reproductive, Integumentary.
7. The texts use the same names for other parts (Attaches to the tibia, not the shin bone); the everyday word may stand once, in the part's own description. An explanation in brackets may use it anywhere: zygomatic arch (cheekbone arch), umbilicus (navel).
8. A part that is cut into pieces has one name; its pieces take it (names.txt: `cortex-front = cortex`).
New texts go through tools/proper_words.py <file>, new names through tools/check_names.py <page>.
The one list is research/names/names.txt, read by tools/names.py; both make_manifest.py take names from there, so pieces still being built need no change.
