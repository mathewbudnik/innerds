# Lungs, glands and lymph system

`organs.glb` holds 31 parts and 82,078 triangles, 60,550 of them lymph (a limit of 24,000 made the nodes look like cut stones). Run from the project root: `build.py` (9 minutes), `measure.py` (5), `parts.py`, `shots.py`. The build steers round the muscles and nerves pieces; build again if they no longer match the versions named in `measure.json`.

## How it was made
- **Lungs.** The lobes of the Human Reference Atlas male lung, scaled (0.91 left, 0.92 right), turned and bent into the room between this body's ribs, diaphragm, heart and great vessels. The fissures were then moved, by 4 to 5 mm on average, until this body's own bronchi and vessels lay in the right lobes.
- **Glands.** Shaped from published sizes and levels into free space.
- **Lymph.** 241 nodes in published numbers, each seated in free space on or beside its vessel. Ducts and vessels take the easiest free way along the published course. Limb vessels and elbow, armpit, groin and knee nodes are mirrored.

## What the checks say
- The lungs hold 2.65 l, as after a quiet breath out lying down (men: 2.69 ± 0.68 l). They overlap the heart by 0.8 mm at one spot and the mouths of the lung veins by up to 5 mm, but no rib, diaphragm, great vessel or gullet.
- Of the bronchi, arteries and veins inside the lungs, 99.8, 98.4 and 98.4% lie in their own lobe; of all of them, 93, 94 and 90%.
- Nodes lie at most 0.4 mm inside other shapes, the middle lines of vessels 0.9 mm. Nothing touches the skin.

## Uncertain, or not as good as it should be
- The atlas lung is another man's, in places stretched 3.9 times or squeezed to a quarter. The left lower lobe is larger than the upper; usually it is smaller. The tongue below the heart notch is short. The right lung's lower border is one rib high at the front and side.
- 41 of 277 branches of this body's bronchi and lung vessels stick out of the lungs by 2 to 17 mm, some into the liver or heart. Trim those tips wherever the lungs are shown with them, as `shots.py` does.
- A gullet artery (FJ1934) runs 15 mm deep through the right lower lobe. Five shapes named "Left posterior segmental vein" (FJ2939 to FJ2943) lie in the lower lobe and were counted there.
- The parotids have a little more than half of the average volume (16 ml; men 28, women 22), for lack of room: the skin of this body lies on the masseter. They sink 1 mm into the masseter and up to 0.9 mm into the skin's thickness.
- 22% of the thyroid lies behind the common carotids, which run far forward in this body.
- The thoracic duct starts at the 1st lumbar vertebra, not the 2nd, because the root of the right renal artery is sunk into the spine there; so it is 36.5 cm long (Gray: 38 to 45). It crosses the midline at the 6th thoracic vertebra, not the 5th.
- The great neck vessels are missing for 5 cm in the upper neck; the nodes there follow an estimated line.
- No published size of elbow nodes or spacing of valves in limb vessels was found. Each limb has only five vessels. Where the great saphenous vein pierces the skin (inner knee and thigh), they stay inside, up to 4 cm from it.

## Left out
Nodes of the face, ear, gut, chest wall and inner lung; lymph vessels of the trunk, head and organs; the other salivary glands and tonsils; the pleura.

## Repairs of 2026-12-29
Left parotid: the hard line across the front lobe at (62, -118, 1481) was shade, not a step: `lit()` in models/body/build.py gave one triangle at a point its own normal. The surface there is evened by up to 2.3 mm at 40 points, so that the line is gone with the present `lit()` too. The new surface is in `reshaped.npz` (new, one key: `organs:left-parotid-gland`), made by `models/body/last-mends/upper/parotid.py --write`; the glb is unchanged.

Both parotids (December 30): made anew with their ducts by `models/body/last-mends/roles/cheek.py`, which `prepare.py` lays over the shapes above.
