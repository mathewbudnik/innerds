# What a subject page needs

One folder per subject under `web/`, holding four files:

```
web/<subject>/
  index.html      copy of web/_fixture/index.html (only the <title> changes)
  manifest.json   everything the viewer shows: parts, facts, sources
  model.glb       exported from Blender
  poster.jpg      a still, 1200 x 900: the picture for sharing is made from it (tools/build_share.mjs)
```

The viewer is `web/kit/explorer.js`. It loads the manifest, then the model, and builds the rest. How its interface is put together is told in `HOOKS.md`.
`web/_fixture/` is a working example; open it with

```
node tools/shot.mjs --serve web --path '_fixture/index.html?still' --out shots/x.png --w 390 --h 844 --dpr 2 --selector '.ex[data-ready]'
```

## The model

- Blender units are metres unless the manifest's `scale` says otherwise. Z is up in Blender; export with `export_yup=True`.
- Every object that belongs to a part carries the custom property `part` with that part's id:
  `obj["part"] = "arena-floor"`. Export with `export_extras=True` so the property travels.
  A part may be many objects. A child inherits its parent's part.
- Optional custom property `explode = [x, y, z]`: where that object goes when the model is lifted apart,
  as an offset in Blender axes and Blender units. Without it, the object rises by its group's level
  (the order of `groups` in the manifest) times `liftStep`.
- Materials are Principled BSDF with image textures the glTF exporter understands
  (base colour, metallic-roughness, normal, occlusion, emission). Anything procedural is baked first.
- An object with no `part` is drawn but cannot be tapped (ground, backdrop, context).

## manifest.json

```jsonc
{
  "id": "colosseum",
  "title": "Colosseum",
  "kicker": "Rome, AD 80",                 // muted text under the title in About
  "category": "Places",                    // front-page shelf: Places | The body | Too small to see | Space | Machines | Science | Builds
  "blurb": "Two or three sentences for the About sheet.",
  "model": "model.glb",
  "environment": "../env/studio_small_08_1k.hdr",  // lighting; omit for the built-in room light
  "environmentIntensity": 1,
  "environmentRotation": 0,                // degrees about the vertical
  "keyLight": { "azimuth": 40, "elevation": 45, "intensity": 2, "color": "#ffffff", "shadow": true, "softness": 2 },
                                           // optional sun. shadow: true (or 0..1 for its strength) makes every
                                           // part cast and receive; give the model its own ground to catch them
  "toneMapping": "neutral",                // neutral | agx | aces | none
  "exposure": 1,
  "camera": { "azimuth": 35, "elevation": 22, "fov": 28 },   // the opening view, degrees. Azimuth 0 looks from the
                                           // model's front (Blender -Y), 90 from its right (+X); the sun uses the same
  "ground": true,                          // true stops the camera going under the model
  "autoRotate": true,
  "accent": "#7fbad9",                     // leave out to keep the house accent
  "scale": "1 unit = 1 m",
  "checked": "2026-12-23",                 // the date the facts were checked
  "mockup": true,                          // only for a first look made before the real model: "checked" may then be left
                                           // out, and "notes" must say what has not been checked yet
  "liftStep": 0.3,                         // rise per group level, as a share of the model's height
  "explodeScale": 1,                       // multiplies every explode vector
  "liftTo": 1,                             // the stop the button goes to (1: the first). Without it, all the way. For a chain of enlarged steps, which one wants to see from the start

  "groups": [                              // bottom to top, or inside to outside: the stages of the lift (see "The lift")
    { "id": "below", "name": "Below ground" },
    { "id": "arena", "name": "Arena level" }
  ],

  "parts": [
    {
      "id": "arena-floor",                 // matches the "part" property in the model
      "name": "Arena floor",
      "also": ["harena"],                  // other names in use: said under the name on the sheet, and found by the search
      "find": ["sand floor"],              // words only the search knows
      "short": "Floor",                    // the name on the model, where the full one is too long
      "group": "arena",
      "pieceOf": "arena",                  // a piece of a part that is cut open: it goes by that part's name, both light up as one, are hidden and shown alone as one, and the search and the count hold only the main one
      "status": "reconstruction",          // survives | reconstruction | schematic | approximate | partial | false-colour
      "kicker": "optional short line after the group name",
      "summary": "One to three sentences.",
      "facts": [
        { "label": "Length", "value": "83 m", "source": "S3" }   // every fact names a source id
      ],
      "note": "Caveats: what is approximate, where sources disagree.",
      "wrong": true,                       // optional: the note tells of a known error of this shape, so it stands on the sheet at once, not under "More facts"
      "sources": ["S7"],                   // extra sources behind the summary
      "label": true,                       // true pins the name to the part; a string pins that text (see "Labels"); false: no name while the model is whole
      "nodes": ["floor-*"],                // only if the model has no "part" properties: node names, * = prefix
      "explode": [0, 0, 12],               // overrides the model's own vectors for every object of the part
      "explodeWide": [12, 0, 0],           // the same on a screen that is wider than high when the page opens
      "turn": [[0, 0, 1], -110, [0.03, 0, 0]], // it also swings while it goes: axis, degrees, and the point its hinge runs through, metres, Blender axes
      "within": ["shell"],                 // with "_near" in the model: shows dark, as through a pupil, until one of these parts has left it
      "view": { "azimuth": 180, "elevation": 0 }, // the side it lies free on (tools/sides.py finds it): chosen while something hides it, the camera goes round to there. "through": [...] in it names systems or parts that turn to glass while the part is chosen
      "on": "shell",                       // it is a spot of that part, such as the macula on the retina: it turns to glass along with it, and is never hidden by it
      "point": [0.09, -0.03, 0.47]         // for a part without a shape of its own (a joint, a landmark): where it lies on the part named in "on", metres, Blender axes.
                                           // Chosen, that part is lit and the spot gets a dot with its name. It is there while that part is, moves with it, and cannot be hidden or shown alone
    }
  ],

  "points": [                              // joints, landmarks and spaces: they have a name, a sheet and an address like a part, but no shape
    {
      "id": "left-greater-trochanter", "name": "Left greater trochanter",
      "short": "Greater trochanter",       // optional: its name beside its bone, on the model and in the sheet of the bone, where the full one is too long
      "kind": "landmark",                  // "joint", "landmark" or "space" (the carpal tunnel)
      "shows": "hip-joint",                // optional: the id of the word group (study.json) of what makes it up. A joint lights all of it, a space only what it holds, for bones and muscles are its borders. The sheet links to it: "Show only its bones and ligaments", "... its bones", "... its borders and contents"
      "holds": ["flexor-digitorum-profundus"], // optional, for a space: bones or muscles of that group that lie in it instead of round it; ids without their side
      "on": "left-femur",                  // the part it lies on; its dot shows while that part is chosen and nothing of that part covers it (a joint and a space always show)
      "at": [0.15, -0.076, 0.784],         // metres, Blender axes, on the surface of that part; a joint in the middle between its bones
      "system": "skeletal",                // needed: it comes on when the point is chosen
      "summary": "...", "facts": [], "also": [], "find": [], "note": "...", "sources": [], "view": {}   // as for a part
    }
  ],

  "lenses": [                              // other ways to read the model: tickets, routes, systems
    {
      "id": "tickets", "name": "Tickets",
      "intro": "One or two sentences.",
      "checked": "2026-12-23",             // shown on every option: prices and hours are dated
      "note": "Prices change; check the official page.",
      "reachTitle": "Tickets that include this",                  // heading on a part's sheet
      "partsTitle": "Includes",
      "series": 4,                                                // optional: the options are steps, told one after the other (true, or how many of them, from the first): each sheet leads on with "Next: ...". A lens whose first option is called "1. ..." is one without saying so
      "tone": "middle",                                           // optional: the colors are those of the surface itself, and this option is the model as it is; the others make it lighter or darker by as much as their color differs from this one (the tones of skin)
      "options": [
        {
          "id": "full", "name": "Full Experience", "detail": "EUR 24",
          "color": "#d2473d",                                     // optional: lights its parts in this color instead of the accent (red and blue for the blood)
          "summary": "What it covers.",
          "parts": ["arena-floor", "hypogeum"],                   // lit and outlined when chosen
          "through": ["muscle", "fat"],                           // optional: parts or systems that turn to glass while it is chosen
          "facts": [ { "label": "Valid", "value": "2 days", "source": "T1" } ],
          "url": "https://...", "urlLabel": "Official ticket page",
          "source": "T1"
        }
      ]
    }
  ],

  "cards": [                               // optional: a card for a word group of study.json with the same id; its parts get a row "Group"
    { "id": "rotator-cuff", "title": "Rotator cuff", "kind": "Cranial nerves", "ids": ["supraspinatus"], "facts": [ { "label": "Moves", "value": "...", "source": "S3" } ] } // ids without their side; "kind" is optional: the line under the title of a card that is not of muscles
  ],

  "sources": [
    { "id": "S3", "title": "Who, what, year", "url": "https://...", "licence": "CC BY-SA 4.0", "credit": "Author" }
  ],
  "credits": ["Textures: ... (CC0)", "Lighting: ... (CC0)"],
  "notes": ["Anything a reader should know about the whole model: scale, what is reconstructed, what is left out."]
}
```

The sheet of a part shows its core facts first, always in this order; all others stand under "More facts" (`part.js`). It goes by the labels,
so write these. A row that is missing is left out; a part with fewer than two of them shows its first three facts.

| Kind | Labels |
|---|---|
| muscle | Starts at (shown as Origin), Ends at (Insertion), Moves (Action), Nerve |
| bone | Meets, Type, then its points |
| joint | Type, Bones, Moves, Held by |
| ligament | Joins, Limits, Often hurt by |
| nerve | Comes from, Moves, Feels, If hurt |
| artery | Comes from, Branches, Supplies, Pulse |
| vein | Drains, Ends in |
| all others | the first three |

The kind is found from the name, the facts and the system; `"kind": "muscle"` on a part says it outright. A name inside a fact that is a part of
its own becomes a link, so write names as the parts have them ("Femoral nerve", "deep femoral artery" is left alone).

Rules the manifest must keep:

1. A fact without a source does not go in. A number that sources disagree on goes in the part's `note`, with both.
2. `status` is honest: `survives` only for what stands today as modelled; `reconstruction` for what is rebuilt
   from evidence; `schematic` for simplified shapes; `approximate` for sizes or positions not backed by a
   measured drawing; `partial` where a piece of the shape was added or redrawn, which the `note` tells; `false-colour` for subjects with no real colour (microscopic, some astronomy).
3. Every source used by any fact appears in `sources` with its licence.
4. Prices, hours and anything else that changes sits in a lens with a `checked` date and a link to the official page.

## Checking a page

`window.__explorer` is there for tests:

- `state()` gives `{ selected, explode, sheet, lens, on, off, hidden, only, open, settled, parts, partsMissingFromModel, partsMissingFromManifest, meshes, triangles, drawCalls, textures }`.
  Both `partsMissing…` lists must be empty. `open` is what going back would close next: search, pad, sheet, quiz, apart or null.
- `select(id)`, `hide(id)`, `undo()`, `showAll()`, `alone(id)`, `system(id)`, `toggle(id)`, `setExplode(0..1)`, `showParts()` (opens the search), `showAbout()`, `lens(lensId, optionId)`, `resetView()`, `back()`.
- `screenOf(id)` gives the screen position of a part's middle, for a test that taps it. `pickAt(x, y)` gives the part a tap there would choose,
  which is also the one that lights up under the mouse.
- In `tools/shot.mjs` actions, wait with `{"until":"window.__explorer.state().settled"}` before each `shot`.

After adding or changing a subject, run `node tools/build_gallery.mjs` (web/subjects.json) and `node tools/build_pages.mjs` (the head of the page),
`node tools/check_subject.mjs <subject>` (every check above, plus the standard screenshots in `shots/<subject>/`),
`node tools/build_search.mjs` (the search looks in `web/search.json`, not in the manifests) and, where parts, stages or quiz sets have changed,
`node tools/check_quiz.mjs <subject>` (from which side each part of a set lies free, in `web/quiz.json`). Word groups, regions and quiz sets stand in `web/study.json`.
It may also hold `"not_drawn": [{ "words": ["breast"], "text": "The breast is not in this atlas yet." }]`, which the search says when one of the words is typed, above whatever else it finds,
and `"terms": [{ "word": "Flexion", "text": "Bending a joint, so that the angle gets smaller", "source": "S3" }]` for the sheet "Words for position and movement" under More on the body (`?sheet=terms`; the sources are those of the body's manifest).
A quiz set may list points as well as parts: they are only asked by name, as a dot on their bone.

The address follows what is on show, and opening it shows the same again: `?part=<id>`, `?on=<systems>` (without it, the whole), `?off=<systems>` (taken out of
the whole), `?hide=<parts>`, `?only=1` (the part alone; `?only=<id>` once its sheet is closed), `?apart=0..1`, `?group=<id>` (a word group alone),
`?quiz=<systems, sets or parts, a part to leave out with - before it>~<regions>~<find,name,fact>~<10, 20, 40 or all>~<missed or new>` (a quiz, ready to start; what is left out at the end is as usual, so `?quiz=nervous` will do; `?quiz` alone opens the sheet), `?lens=<id>&option=<id>`.
More switches, for tests: `?still` (no opening motion), `?explode=0..1`, `?sheet=parts|about`,
`?az=<deg>&el=<deg>` (look from another side: 0 is the front, 90 the model's right, 180 the back), `?bare` (the model alone, no controls).

Looking at a model in the real viewer from any side (what a visitor will see, which can differ from a Blender render):

```
node tools/shot.mjs --serve web --path '<subject>/index.html?still&bare&az=135&el=20' --out shots/<subject>/az135.png \
  --w 1200 --h 900 --selector '.ex[data-ready]' --actions '[{"until":"window.__explorer.state().settled"}]'
```

A short looping clip of the page (the model turns, lifts apart and closes): `node tools/clip.mjs <subject>` writes `shots/<subject>/clip.gif`.

The poster for the front page is the same picture from the opening side, saved as a JPEG:
`... --path '<subject>/index.html?still&bare' --out web/<subject>/poster.jpg --w 1200 --h 900 ...`

## The lift

Lifting apart plays in stages, one for each group that has something to move. The last group listed leaves
first, so list groups from the ground up for a building and from the core outward for a body or a machine:
what a person would take off first goes last. Stages run one at a time, so at every tick the stages so far
are fully out and the rest have not moved. The strip over the bar names the stage on its way out
("Upper tier, 2 of 5"), the track has a tick where each stage ends, and the arrow keys and the buttons beside it
step from tick to tick. A group whose parts do not move is not a stage.
Keep it to six stages or fewer; put parts that leave together in one group.

Each object moves in a straight line to its `explode` offset. Give every part the direction it would really
be taken off in (a roof upwards, a cover along its bolts, a vessel away from the organ it lies on).

What the first real model taught (the heart mock-up, `models/heart-mockup/make_manifest.py`):

- Parts that interlock leave as one rigid set, with one shared offset. The great vessels above the heart
  pass through each other's loops, so they rise together.
- A small part that stays attached to a bigger one goes in that one's group and shares its offset (the
  short veins that enter an atrium stay on it).
- A part that must stay put in a group above the first needs `"explode": [0, 0, 0]`. With no offset at all
  it rises by its group's level.
- On a phone the width runs out first. Arrange the taken-apart model taller than it is wide where the
  subject allows, and look at it at 390 px before settling the offsets.

## Labels

A label is a part's name with a dot on the part itself. The viewer puts the dot on a spot of that part that
is in plain view on the side facing the viewer, clear of the names already placed (it tries a few spots,
from the middle of that side outwards), and leaves the name out when it finds none or when the screen has
its fill: five on a phone,
eight on a wide screen, in the order the parts are listed. So list the parts that matter most first, and
label few. While a system is on show, its own parts come before those it only shares. While an option of a lens lights a path, only the parts on it are named. Names go out of sight while the view moves and come back when it rests. A tap on a name opens its
part, whatever lies behind it. Every part is found by the search, labelled or not.

## Names

The names of the body's parts do not stand in the manifests' makers: they come from one list for all pages, `research/names/names.txt`
(read by `tools/names.py`; the rule is `research/names/RULE.md`). `python3 tools/check_names.py [page]` looks for everyday words, for names that
differ from page to page and for lines without a part.

## Under the mouse

What a click would choose lights up under the mouse and shows its name, the row of a part in a list lights up the part, and all pieces of a cut
part light up together. A finger has no hover, so on a phone nothing changes.

## What the viewer does for small parts

A tap that misses everything picks the part whose middle is within 22 px of the finger, so a bolt or a valve
a few pixels wide can still be chosen. Parts are also reached through the search.

## A body: systems, and parts with a model of their own

    "tissue": true,                      // living-tissue grain on every material, by the material's name (see tissue.js):
                                         // muscle and tendon need the point attributes _fibre (vec3, glTF axes) and _tendon (0 to 1)
    "keyLight": { ..., "follow": true }, // azimuth and elevation measured from the viewer: the lamp goes along
    "context": 0.07,                     // a chosen part is framed no tighter than this share of the whole (default 0.25)
    "home": "whole",                     // the system it opens on; without it the first row of Layers is "All"
    "threads": { "file": "threads.glb", "system": "nervous" }, // fine branches, loaded once the page stands: lines whose
                                         // "part" is a part of the model; they show with that system, or when their part is chosen
    "systems": [ { "id": "nervous", "name": "Nerves", "detail": "one plain phrase",
                   "also": ["skeletal"],       // these systems' parts are shown along with it, solid and tappable
                   "through": ["skeletal"],     // these systems, or single parts, stand around it as glass that cannot be tapped; a piece of this system named here is glass too, such as the front half of a cut organ
                   "tints": { "segment-2": "#f0b48c" }, // colors laid over its parts while it is shown by itself, to tell them apart (a code: say so in the notes)
                   "doors": [ { "id": "female", "name": "Female", "open": "../female/manifest.json", "openAt": {} } ], // rows under this system that lead into other models, there while it is on show
                   "view": { "azimuth": 180, "elevation": 10 } } ] // the camera turns to this side when its name is tapped; while the model is apart, to the side of the last stop that has parts of this system, or else to "apartView"
    "parts": [ { "systems": ["nervous", "whole"], // the first is the one it is listed under
                 "short": "Femur",                // the name on the model, where it is shorter than "name"
                 "standsFor": "aorta",            // this part shows a stretch of that one a second time, for a system that needs only the stretch: it is left out of the list and the count of all parts
                 "unlined": true,                 // chosen, it gets no light line round it: for trees of fine twigs, which the line would cover. An option of a lens draws the line all the same, since it shows through what lies in front
                 "ghost": true,                   // glass unless its own system is on show (the skin). On an organ's page: thin glass, such as the bones it hangs on, unless chosen
                 "open": "../heart/manifest.json", // "Look inside" on its sheet
                 "openAt": { "scale": 0.97, "offset": [x, y, z] } } ]
                                         // where the other model is made in other coordinates: here = there * scale + offset, Blender axes

## Taking apart: two more ways

    "apartView": { "azimuth": 80, "elevation": 12 },     // the side the pieces are best seen from: the camera swings there when "Pull apart" is tapped
    "groups": [ { "id": "fat", "name": "Fat", "fade": true } ]  // this group clears away where it is, in its turn, instead of moving
    "groups": [ { "id": "gland", "name": "Gland", "appears": true } ]  // the other way round: this group is not there before its own stage. Chosen, its parts are looked at from nearer than others. For a detail drawn many times
                 // enlarged: model it where it is to be seen then, clear of the rest. Chosen from the search before that, it takes the lift to its own stop
                 // with "clears" as well, it makes way for the next one: a chain of steps, each enlarging a piece of the one before
    "groups": [ { "id": "at-work", "appears": "sarcomere" } ]   // it comes along with the group named here, and moves by its own vectors in its own stage
    "parts": [ { "squeeze": [[0, 0, 1], 0.5, [0, 0, 0.03]] } ]  // it shortens while it goes, like a spring: the axis (one of the three), the share of its length that is left, and the point that stays, metres, Blender axes
    "groups": [ { "id": "atria", "name": "Atria", "view": { "azimuth": -10, "elevation": 60 } } ]  // when the lift stops in this stage, the camera turns to this side
                 // a view may also hold "on": [part ids], what the camera frames at this stop instead of everything (only if some of this group are among them; else, and between two stops, it frames everything), and "names": [part ids], the names that come first there
    "groups": [ { "id": "segments" }, { "id": "lobes", "clears": "segments" } ]  // the lobes move in their own stage, and clear away when that of the segments begins
    "parts": [ { "group": "segments", "rides": "left-upper-lobe" } ]  // this part lies inside that one: it goes along with it, and on by its own vector in its own stage;
                                         // chosen while the lobe is there, it shows inside the lobe turned to glass

## Tissues of one's own

    "tissue": { "iris": { "strands": [0.32, 0.11], "second": "#9a7a50" },          // strands along _fibre, two widths in mm, and the colour they turn into (_tendon, 0 to 1)
                "retina": { "mottle": 0.1, "over": 1.5, "relief": 0.03, "fine": 0.2 } } // how much the colour wanders, over how many mm; how rough it is, over how many mm
    "tissue": { "cornea": { "clear": [0.03, 0.42], "mottle": 0, "over": 1, "relief": 0, "fine": 1 } }   // clear stuff: how much of it one sees looking straight through, and at its edge; a picture on it: what is drawn on white shows, the white itself does not
    "tissue": { "lens": { "clear": [0.05, 0.5], "sunk": 0.06 } }   // only this much of it shows until the parts have parted: clear stuff that lies in fluid, or what lies in the dark behind the pupil
    "tissue": { "lung": { "fields": [13, 0.8], "ink": "#5d4a52" } }   // many-sided fields: how wide in mm, how strongly their walls are drawn, and the color of the lines

A material with a picture (base colour texture) keeps it; give such a tissue `"mottle": 0`. While the parts are together, a tap or a
name goes through clear parts to what lies behind them; once a clear part has been lifted off, it can be tapped itself.
In a model whose every mesh carries `_near` (0 to 1, the share of light left while the parts lie together), that shade is let go as they part.

Organs one can look into are built by `models/inside/build.sh <organ>`; see `models/inside/NOTES.md`.

URL switches for these: `?system=<id>` (as if its name had been tapped), `?in=<part id>` (opens that part's own model). Speed and tap times: `node tools/pace.mjs <url> 4 "system=muscular"`.
