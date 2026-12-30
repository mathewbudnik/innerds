# Muscles: last mends after the audit of 29 December 2026

What was changed, where, and how to undo it. Backups of every changed file are in `models/body/backup/2026-12-29-repairs/prepare/` and `.../muscle-mends/`.

## Files here
- `mends.py`: helpers that `models/body/prepare.py` imports (Blender's Python, metres).
- `paint.py` and `tendons.npz`: the share of tendon of 140 paired muscles, taken from one side for both. `tendons.npz` is needed by `prepare.py`.
  To make it again: `python3 models/body/last-mends/muscles/paint.py <folder of a finished build> <rule.npz>`, where `rule` is what the rule in build.py gives for each point of `v2.bin` when no tissue is given. It only has to be made again when a muscle gets a new shape at its ends.
- `before-ends.npz`: the eight shapes of `muscle-mends/reshaped.npz` as they were before `muscle-mends/ends.py`. That script starts from them each time.

## What prepare.py does now
- Thoracolumbar fascia: held back until all muscles are in, then laid over the erector spinae and the ligament on the spines (`mends.roofed`). It is raised by up to 4 mm where they reach it, not beside or under latissimus, trapezius or gluteus maximus; there the muscle is pressed in by up to 3 mm. The two erector spinae are no longer in `TUCKED`. Few points of them that stuck in the spines of the 4th and 5th lumbar vertebra are drawn out of the bone.
- Paint (`said`, `painted`): platysma has no tendon and grows a little paler over the last 12 mm of its lower rim; sartorius is tendon from z 0.40 down on both sides; trapezius is flesh but for the oval at the root of the neck; the muscles between the ribs are flesh; flexor digitorum longus is tendon beyond the ankle like the extensor; the lower end of the pharynx is flesh. All other pairs take their share of tendon from `tendons.npz`. A muscle that only has that is marked `soft` in welded.json, and simplify.mjs then does not hold on to the edge of its paint, which would cost 100,000 triangles.
- Skin over the inner calf: pushed out over the gastrocnemius (`mends.loosened`). The muscle is as wide in the source; the skin was too narrow.
- Lateral basal bronchus FJ2455: cut straight where it is still a round tube.
- Ducts FJ1896: drawn back into the head of the pancreas.
- Larynx: two corners pressed in under the back wall of the throat.
- Aorta of the chest: cut 4 mm lower and flattened where the pulmonary trunk lies against it. Left renal vein stub in Reproductive: cut square to the vessel.

## Not done
- Tibialis posterior still ends in a flap at the navicular bone; iliotibial tract, biceps femoris and Achilles tendon still have uneven edges where they dip into muscle or bone.
- The front ends of the platysma at the midline of the throat are as they were.
