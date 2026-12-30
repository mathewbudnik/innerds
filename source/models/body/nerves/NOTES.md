# Nerves

Spinal cord, cauda equina, spinal nerves, plexuses and the named nerves of head, trunk, arms and legs: 60 parts, just under 60,000 triangles, in the body's own frame.

## How it was made

`python3 models/body/nerves/build.py` does everything; `routes.py` holds the course and width of each nerve with its source. Most nerves follow the artery or vein they accompany in this body, on the side and at the distance the source gives; the rest pass through landmarks on bones and muscles. Cord and roots follow the canal and gaps of these vertebrae. Each line is eased like a springy wire and kept clear of bone, skin, vessels, heart, airways and gullet, and as far as possible of muscle. The left side is mirrored and fitted again to the right side's vessels; chest wall nerves, phrenic and vagus are built separately on each side. `check.py` measures the finished file; every check passes (`measure.json`).

Courses come from Gray (1918), checked against StatPearls and open papers; sizes come from the papers. NCBI's pages asked for a robot check, so the chapters were read through Europe PMC.

## What is uncertain

- **Pattern.** Plexuses and skin branches differ between people; one common pattern is shown. The place of each strand in the cauda equina is schematic.
- **Chosen widths.** No published figure was found for the trunks and cords of the brachial plexus, the obturator nerve, face branches, finger and toe nerves, the upper four neck nerves, thoracic nerves near the spine and most of the sympathetic trunk. Two sources disagree on the accessory nerve (0.6 and 2 mm); 1.3 mm was used.
- **This body against the average.** The radial nerve crosses the humerus 9 % of its length lower, the axillary nerve lies 11 to 13 mm nearer the shoulder tip, the phrenic nerves are 15 % shorter, and the tibial nerve is 19 mm deep at the ankle, not 9. The front artery of this shin runs through a muscle, so the deep fibular nerve does not follow it.
- **Gaps in the body.** Carotid and jugular are missing high in the neck, so the vagus is bridged there. Sacrum, skull holes and jaw canal are solid, so nerves pass through bone. The cord starts where this body's brain stem ends, inside the first neck vertebra. Only the fourth and tenth chest nerves have a published level in front.
- **Overlaps.** 2.2 % of the nerve length lies over 1 mm inside a muscle it should pass beside; worst are the tibial nerve in the edge of soleus (7 mm), the accessory in trapezius and the obturator in adductor brevis (4 mm each). Bowel, liver and rectum press into what lies behind them and cover parts of the femoral (14 mm deep), lateral femoral cutaneous (12), vagus (9), genitofemoral (7) and sympathetic nerves (3). The first sacral nerve presses 2.4 mm into a vein, the right sympathetic trunk 1.9. The left vagus presses 0.5 mm into the left atrium, which touches the aorta there. Cords of the brachial plexus run up to 3 mm into each other.
- **Shape.** Nerves over 2 mm wide have seven sides, thinner ones five. Joints turn by up to 16 degrees on head, neck, hands and feet and up to 31 in short bends near the spine; 60,000 triangles allow no more. Back branches of the spinal nerves are stumps.

## Left out

Ansa cervicalis; glossopharyngeal, hypoglossal, pectoral, subscapular, thoracodorsal, dorsal scapular, perforating cutaneous and splanchnic nerves; medial skin nerve of the arm; back branches of the sacral nerves; vagus branches to throat, heart and lungs; trigeminal branches to chewing muscles, palate, upper teeth and cheekbone; the facial branch behind the ear; most branches to single limb muscles.

## 2026-12-29, the end of the sciatic nerve
The torn sleeve where the sciatic nerve divides was three tubes ending in one another. `SCIATIC` in `TRUNKS` of `prepare.py` draws sciatic, tibial and common fibular nerve as one nerve that forks and gives each its share; ids as before (`nerves:left-sciatic-nerve:22`, `left-tibial-nerve:26`, `left-common-fibular-nerve:6`, right 51, 55, 35). The glb is unchanged. The numbers count its objects: if they change, `prepare.py` stops with the name. These three are round now, not seven-sided; the sciatic is taken in by 0.4 mm first, so that it stands in its neighbors on 1,620 mm² (1,921 before) left and 1,655 (2,087) right.
