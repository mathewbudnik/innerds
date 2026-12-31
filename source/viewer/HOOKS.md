# How the pieces of the interface hook in

`explorer.js` holds the model, the camera, what is on show, and the frame: bar, strip, sheet. Each piece is a file of its own that
gets one object, `atlas`, and has its own stylesheet.

| File | Piece | Called as |
|---|---|---|
| `search.js`, `search.css` | search and word groups | `mountSearch(atlas)` |
| `view.js`, `view.css` | view block, pad, keys | `mountView(atlas)` |
| `part.js`, `part.css` | sheet of a part, its points | `mountPart(atlas)` |
| `apart.js`, `apart.css` | pull apart | `mountApart(atlas)` |
| `quiz.js`, `quiz.css` | quiz | `mountQuiz(atlas)`. Reads `web/study.json` and `web/quiz.json`; the second is written by `node tools/check_quiz.mjs [page or set ...]`, to be run again when a set, a model or the pulling apart changes. On the body also `web/quizfacts.json`, the questions about facts, written by `node tools/build_quizfacts.mjs`, to be run again when a fact changes; an answer nobody has read beside its question is left out |
| `quizmake.js` | quiz | `mountMaker(atlas, …)`: the sheet a quiz is put together on (a list to tick: systems, sets, single parts, regions; menus for the kinds of question, how many and which), and its word in the address. Beside the sheet the model shows what is ticked (`show` in `quiz.js`). Checked by `node tools/check_quizmake.mjs` |
| `sports.js`, `sports.css` | sports, on the body only | `mountSports(atlas)`. Reads `web/sports.json`, written by `python3 tools/build_sports.py`: never edit it, and never change the wording of a fact. The panel is that of the quiz (`quiz.css`), the numbered discs lie in `.ex-discs`. Checked by `node tools/check_sports.mjs` |
| `systems.js`, `more.js`, `way.js` | the frame's own: Systems or Layers, More, address and back button | |
| `home.css`, `offline.js` | home page | `web/index.html` is a plain page of fields with the pictures in `web/home/`; `offline.js` starts `web/sw.js` and names the files kept before they are opened. Each visit has a store of its own; `offline.js` tells the worker (`'whole'`) once the page, its lists and its model have all come, and only then that store takes the place of the one before |
| `atlas.js` | shared: `NAME` (the one place where the atlas has its name), `OWNER`, `REPORTS`, `SITE` (for the owner to fill in), `HOME`, `ABOUT`, `STATUS`, `lower()`, `stem()`, `icon()`, `el()`, `read()` (search.json, study.json, quiz.json), `store`, `copy()`, `sought` (the word the search led to a part by, when it is only a piece of it; the next sheet of a part says so) | import it |

They are mounted **once the manifest is there and before the model is**, so that the field and the bar work while it loads. Functions
of `atlas` that need the model wait for it when called early (they return nothing then; `soon(name)` says in the status line that it opens later). For everything else use `await atlas.ready` or
`atlas.on('ready', fn)`: `atlas.three`, the shapes of the parts (`p.objects`, `p.meshes`), `screenOf`, `onScreen`, `pickAt`, `wayOf`.

**Without the model** (no WebGL, or it could not be loaded) "ready" never comes and `atlas.lost` is true: bar, panel and view block are away, and `select`, `showGroup`
and `open` still work, for reading: the sheet of a part from the manifest, the card or the list of a group, another page. If the manifest or a script is missing, the page only says so.

**Offline copies:** without the internet a page opens with the files of one visit, never with new code beside old data. The one exception is a visitor's very first visit and the copies of the worker before this one, which lie together in the store `atlas`: so new code must still open the manifest and the lists of the version before.

An organ opened from the body is a **second explorer over the first**, with an `atlas` of its own. So: no variables outside the mount
function, no `document.querySelector` (use `atlas.root`), and give listeners on `window` or `document` the option `{ signal: atlas.signal }`.
They must do nothing while `atlas.root.inert` (this explorer rests under the other one).

## The object

### What is there
- `root` the explorer's element; `slots` the places to fill: `search` (inside of the field), `view` (the block), `more`, `panel`, and the
  buttons of the bar `systems`, `apart`, `quiz`, `reset` (and on the body `.ex-bar-sports`, put before the last by `sports.js`; each a `button` with an `svg` and a `span`).
- `manifest`, `query` (what this explorer was asked to show), `reduced` (calm motion), `inside` (truthy in an organ opened from the body), `wide()` (the layout of a computer: from 760 px, and a phone on its side: from 560 px wide and under 500 px high), `clicks()` (that layout, with a mouse).
- `parts` Map of id to part, as in the manifest, plus `own` (its systems without the opening picture), `kin` (all pieces of a cut part), `objects`, `meshes`, `spot` (of a point).
- `systems`, `systemOf`, `sourceOf` (Maps by id), `lenses`, `doors` (Map), `home` (the opening system of the body, or null), `whole` (`home`, or `'all'`).
- `modelName` what the model is called: the first row of the list of layers, "All" without it. A system may have `plain`, everyday words under its name.
- `state`, to read only: `selected`, `on` and `off` (Sets of systems), `hidden` (Set, last one last), `only` (`{ ids, around, part, title, group, list }` or null; `group`: the id of the word group that is alone; `list`: these came as a list in the address, `?only=liver,stomach`), `lens`, `paint`, `names`, `named`, `quiet`, `sheet` (kind or null), `explode` (asked for), `e` (shown now), `stage`.
- `three`: `renderer`, `scene`, `camera`, `controls`, `model`, `invalidate()` (draw again). Empty until "ready". Metres, three.js axes.

### Names
`plain(p)` "Rectus femoris"; `midway(p)` "rectus femoris", inside a sentence; `sideName(p)` "left", "right" or null; `whereOf(p)` "Muscular system"; `listed(parts)` leaves out the pieces of a cut part.

### What is on show
- `select(id, { focus: false })` choose a part (its system comes on, it is shown again if hidden, the camera goes there unless `focus` is false); `select(null)` let go, the view stays.
- `hide(id)`, `undo()`, `showAll()`; `alone(id)`, the same again or null ends it. Without an id: the chosen part.
- `isolate([ids], { around: true })` nothing but these, with the bones as glass around them; `isolate(null)` ends it. No line in the strip, nothing in the address: for quiz sets and word groups. Ids are taken as given: for a cut part give all of `p.kin`.
- `system(id)` that system alone, the same again: the whole; `system(id, false)` without moving the camera. `toggle(id)` its eye. `lens(lens, option)`. `reset()` everything back.
- To ask: `solid(p)` there and tappable; `eye(systemId)`; `solidOn()`; `named()` the one name for what is on show, or null.

### Light and names on the model
- `paint({ id: 'right' | 'lit' | 'wrong' | 'rest' })` blue, blue with nothing of the part's own color, amber or gray, the rest of the model darkens; `paint(null)`.
- `hover(id)` lights a part up as the mouse does; `hover(null)`.
- `names(true | false)` the switch in More. `nameOnly([ids])` names for these only, the first ones first, `[]` for none, `null` as always.
- `taps(fn)` gets the id (or null) and the place (x, y) of every tap on the model in place of the part's sheet; `taps(null)`. `taps(false)`: a tap does nothing, and nothing lights up under the mouse.
- `quiet(true)` puts search, systems, bar and the name beside the mouse out of sight, for a quiz. View block and strip stay.

### The camera
- `look(ids | null, { azimuth, elevation }, { wide })` frames these parts, or everything on show, from a side. Without a side: from where it stands. `wide: true` leaves room for what lies around them; `given: { center, radius, h, flat }` frames that room instead. Of a point it frames the place it is at.
- `uncover(id)` turns to glass what stands before a part, seen from where the camera is or is going, without choosing the part; `uncover(null)` ends it.
- `turnTo(azimuth, elevation)`, `turnBy(azimuth, elevation)`, `zoom(steps)` (1 nearer, -1 farther), `side()` gives `{ azimuth, elevation }` now. Degrees: 0 front, 90 the body's own left, 180 back, -90 its right; elevation is up.
  `view.js` holds the pad (`.ex-pad`, `steps.pad`) and the keys of the stage. The sides of its buttons are `turnTo(0 | 180 | 90 | -90, 0)`; an arrow is
  one `turnBy` of 30 degrees and moves the model as the finger would: right turns its front to the right, up shows it from below. In a quiz only turning and zoom work.
- **First the room, then the camera:** `strip`, `quiet` and sheets change the room the model has. Call them before `look`.
- `onScreen(world)` gives `[x, y, z]` in px (z over 1: behind the viewer), `screenOf(id)` the middle of a part, `pickAt(x, y)` what a tap there would choose.

### Pulling apart
- `setExplode(0..1)` plays there; `setExplode(v, true)` follows a finger. `stages()` the stops `{ name, to, ... }`; `wayOf(p, e)`.
- `layOut({ offset: (p) => THREE.Vector3 | null, ms, room, kin })` another way to take the whole apart, all in one stage: how far each part goes, metres, three.js axes. Then `setExplode(1)`. `layOut(null)` gives back the way of the manifest. Call it only while the model is whole (`state.e === 0`).
  Optional: `room: (e) => ({ center, radius, h, flat: [half width, half depth] }) | null` the room it takes, for the camera, instead of having it measured; `kin: (p) => parts` what lights up together under the mouse. While such a plan is out, the threads (fine nerve branches) are out of sight.
  `bright`: how many times brighter the parts shine all the way apart (thin nerves and vessels).
- `liftTo` the stop the button goes to: the manifest's, or that of `LIFT_TO` in `apart.js` as long as the manifest has none. While the lift plays by itself the camera keeps all of it in view; a drag or a zoom ends that.
- `free()` the width and height in px that the blocks leave for the model now.
- Lines and names of your own: add to `three.scene`, place elements with `onScreen` on every "frame". `p.objects[0].getWorldPosition()` moves along.
- On the body `apart.js` works out the way itself: with the whole body, or several systems picked by eye, one figure for each system; with one system, or a word group alone, its parts; the group stays alone when they are put back. While the figures are out (`root.dataset.figures`) it holds `taps`, `nameOnly` and `isolate`: whoever needs those calls `steps.apart.close()` first, as the quiz and `showGroup` do.

### The frame
- **Sheet**, one at a time: `openSheet(kind, { title, sub, body, foot, over, frame })`. `body` and `foot` are elements, or arrays of them. With `over: true` the model stays where it is, else it moves into the free part. With `frame: true` (Systems, Layers) all that is on show is brought into the free part, and the view is as before when the sheet closes, unless something was chosen meanwhile. `closeSheet()`. The kind stands in `root.dataset.sheet`, for the stylesheet.
  To change an open sheet, change its elements, or open it again.
  What a sheet hides is `inert`: on a phone bar and strip, else the buttons of the bar under it. **The focus is never dropped:** when the sheet or the strip that has it goes, it goes back to where it came from, else to the model.
- The sheet of a part is `atlas.partSheet = (p) => ({ title, sub, body, foot })`, set by `part.js`. The frame opens it when a part is chosen.
  It begins with the whole `summary`. Of a nerve, `Muscles` is worked out from the Nerve facts of the muscles: words after a semicolon are the share of another nerve ("partly"). The code of a source behind a fact (`cite`) leads to that source in the sheet.
  A part of the body that has its name in exactly one other model, by `web/search.json`, gets a button into that model at the same part ("See it with the liver").
- `showCard({ id, title }, parts)` opens the card of a word group: `summary`, `facts` and `sources` from `cards` in the manifest, if it has one, and always the list of its parts, row by row where each has a fact `Row`.
- **Strip** over the bar: `strip(kind, elements)`, `strip(kind, null)`. Of all that have something to say the first is on show: failed, apart, alone, hidden, hint. Give it the same elements again and change them, rather than new ones: the focus stays. `word('Undo', fn)` makes a button for it.
  The model makes room for it, but not for "hidden": then the view stays.
- `say(text)` tells those who cannot see: "Nervous system on". The frame says parts, systems, hide, undo, alone and Reset already, and `view.js` the side after a turn by key or arrow.
- `hint(true)` brings the first tip back.
- Start 10 questions, pressed before the model is here, waits for it and says so; whatever is pressed or opened meanwhile ends the waiting.
- A round of the quiz has a step of its own: closed after an answer it leads to the results, and those to the model. While an organ loads, going back or closing its sheet gives it up.
- **Going back** (Esc, the browser's back button) closes the first open one of `atlas.steps`: `search`, `pad`, `link` (back to the sheet a link was tapped in), `sports` (from the area to the sport to the list), `sheet`, `quiz`, `apart`, `only` (one part or a word group alone). Replace yours: `atlas.steps.pad = { open: () => boolean, close() {} }`, and call `atlas.changed()` whenever it opens or closes. The history is kept by `way.js`, with one step for each that is open (`depth: () => number` if yours takes more than one); never touch it.
  `leap(() => select(id))` follows a link in a sheet: going back leads to that sheet again, with the systems and the view it had. Closing a sheet, or choosing anything another way, forgets them.
  A tap beside the model closes search, pad or sheet. Opening a sheet closes search and pad. `reset()` closes all.
  `steps.search` also needs `show()`.
- **Address:** `atlas.address.word = () => value | null` puts `word=value` in; read it from `atlas.query.get('word')` after "ready". The word must be in `WORDS` of `way.js`: `on off part hide only apart quiz lens option system explode sheet sport count area open` are. The value `true` puts the word in alone (`&sport`). `atlas.link()` is the link to what is on show now. What moves the camera on opening puts its promise in `atlas.opening`, after the one already there: the `view` of a link is taken up once that is done and the model rests.
  Capitals, and a space or full stop at the end of a value, are ignored. `astray(word, id)` is for an id that is not here: another model that has it (search.json) opens, else the strip says so; `unsay(word)` takes the word out of the address.
- **More:** `atlas.more.push(() => element | null)` adds a row ("Clear my quiz results").
- `searching(true | false)` puts the frame in the state for searching (on a phone all else gives way, More turns into Close).
- `store.get(name)`, `store.set(name, value)` in this browser, under one key (`atlas.v1`), read anew each time, for the atlas may be open in two tabs; `store.refused` when the browser keeps nothing. Kept are `hint` and `quiz`.
- Rows: `factRow({ label, value, source })`, `pickRow(name, detail, onclick)`, `sourceTile(ids)`.

### Other models
- `open('knee', { part: 'patella' })` shows a part of another page, wherever one is; `'body'` is the body. Into an organ that hangs in the body it goes without leaving the scene.
- `enter(id, { button })` into a part or a door of this page; the button fills up while it loads. `pageUrl(page, params)` the address.

### Events, `atlas.on(name, fn)`
`change` something on show or open is different (once for all changes made at one go) · `ready` · `frame` a picture has been drawn · `rest` the view stands still · `stage` another stop of the pulling apart · `resize`.
After a change of your own that others should know of: `atlas.changed()`.

### Sports (from `sports.js`)
- `atlas.sports(id, { count, area, row })` opens the list (no id), a sport, one of its areas (`area`, in small letters with hyphens) or an injury or a row of muscles (`row`, its id). In the address `sport`, `count` (when it is not the first), `area` and `open`. `atlas.sports.names()` gives the search what it finds here; `same`, other names for it, is a text or a list. `atlas.sports.of(partId)`, if it is there, resolves to `[{ sport, row, title }]` for the row "Injuries" in the sheet of a part.
- While it is open `root.dataset.sports` is `list`, `sport` or `area`, and the kind of the sheet `sports`. Closing gives back what was on show and the view. A part hidden meanwhile comes back with the next view opened here.
- A new row of muscles of which one lies under another needs a word in `SEEN`: `clear` turns to glass what covers that part, `from` is another side to see it from. The check says when one can hardly be seen. The source of a fact is an id or a list of them.
- Added to the frame for it: `goTo(view)` leads the camera to what `bound()` gave; `wayTo` (`part.js`) is the link to a part in a sheet; `atlas.quiz(text)` opens the quiz with the parts of `text`, written as in the address.

### Search and word groups (from `search.js`)
- `web/search.json` is what the field looks in. Never edit it: `node tools/build_search.mjs [folder of the body]`, after every change of a manifest or of `web/study.json`. The build then
  looks up every word of `tools/check_words.py` with the page's own `find()` and ends with 1 if one does not lead to its part among the first seven rows.
- `showGroup(id, side)` shows a word group of `study.json` alone, with the names of its parts ("Only hamstrings", Show the rest). `left-knee-joint` is the group `knee-joint` on the left only. When the chosen part, joint or space belongs to the group, its sheet and the view stay. Of a pair further apart than one side is large (the hands) the camera shows the left one. In the address it is `group=<id>`; from another page `open('knee', { group: 'menisci' })`.
- `membersOf(ids, side)` are the parts that ids without their side stand for. `terms(word)` opens the sheet of the words for position and movement, at that word.
- `NO_PIECE` holds the words under "in" of `study.json` that are no piece of their part ("calf muscle"). For a new one of that kind add it there, or its sheet says "part of this, not marked separately".
- Added to the frame for it: `isolate(ids, { title, group })` says "Only <title>" in the strip and stays when one of its parts is hidden; `open()` takes `{ group }`, leads from an organ back to the body too, and waits
  until the step of the sheet or list that has just closed is out of the browser's history (`way.still()`); `enter()` without a button shows "Loading the model" over the stage.

## Blocks over the model
- Every block carries the class `ex-box`: then no name on the model goes under it. Keep it `inert` or `hidden` while it is closed.
- `data-clear` says which edge of the stage it takes from the model: `top`, `bottom`, `left`, `right` or `-`; two words are phone and computer (`"- left"`). That of the view block the frame sets itself, on a phone: beside or under the model where the model would reach under it. After a change of its size or of that word: `atlas.refit()`.
- Everything that can be tapped is at least 44 px on a phone, also on its side (`pointer: coarse`); only links inside a text and the word beside a title are lower. Phone below 760 px, computer from there on, and for a phone on its side; the media queries are the same in all stylesheets.

## Styles
`explorer.css` stands in `@layer frame` and imports the seven stylesheets of the pieces, which are outside the layer. So **any rule of yours
wins over the frame's**, whatever its selector; keep to classes of your own (`.ex-hits`, `.ex-acts`) and mind that it also wins by accident.
Colors, fonts and times are variables on `.ex`: `--bg --pill --sheet --tile --tile-2 --hair --hair-strong --fg --fg-muted --accent --accent-ink --accent-dim --wrong --rest --ease`.
`--hue --hue-dim --hue-ink --hue-text` are the color of the page or system one is in (`hue.css`): it comes from `data-hue` on the element or one around it. `hueOf(id, ...)` in `atlas.js` says which page or system has which, `atlas.hueFor(part)` that of a part. `--accent` is only for what is chosen on the model and what must match it.
Ready to use: `.ex-tile` with `.ex-row`s, `.ex-tile-title`, `.ex-text`, `.ex-note`, `.ex-acts` with `.ex-act`s (`.ex-go` in the color of its page or system), `.ex-chip`, `.ex-link`, `.ex-round`, `.ex-word`, `.ex-live` (read aloud, not seen).
On the root: `data-sheet=<kind>`, `data-search`, `data-quiet`, `data-selected`, `data-unsettled` (moving), `data-ready`, `data-bare`.
Motion without bounce, and none under `prefers-reduced-motion`.
High contrast (`forced-colors`) leaves out shadows and backgrounds: what is chosen needs an outline or a border there, see the end of `explorer.css`.

## Points
A joint or a landmark is a part without a shape. The manifest holds them in `"points"` (see `MANIFEST.md`); the frame puts them among
`atlas.parts` with `p.point` (metres, Blender axes), `p.on` (the id of the part it lies on) and `p.kind` (`"joint"`, `"landmark"` or `"space"`), so that
`select(id)`, the address and `atlas.open(page, { part })` work as for any part. `p.objects` is empty, `p.spot` is set: no Hide and no Alone.
Chosen, the part it is on is lit, and the point has a dot with its name. A joint and a space light what makes them up instead: `p.about` (Set of ids: its bones and ligaments, or borders and contents; there whatever systems are on)
and `p.lights` (of those the lit ones), worked out from the word group `p.shows` when it is first chosen; a joint without one takes the two nearest bones. If that part was hidden, it comes back.
While a part is chosen, `part.js` shows a dot for each of its points that is not behind it, and names them in the sheet; a space has its name on the model only under the mouse or chosen.
`atlas.pointAt(x, y)` is the point whose dot or name lies there, or null; `pickAt` in `explorer.js` asks it first.

## Trying it
`http://localhost:4173/body/` is the body, `/heart/` and so on the organs. `?still` leaves out the opening motion.
`window.__explorer` is there for the tests, with the object of this page as `.atlas` (see `MANIFEST.md`); in an organ it is the inner one. `state().settled` says when nothing moves.
`node tools/check_tasks.mjs` does the five tasks of the specification on the body, on both sizes, by mouse, by single taps and by keyboard, and opens copied links. Run it after every change here.
The tests hold on to `.ex[data-ready]`, `.ex-leave`, `.ex-slide input`, `.ex-row` and `.ex-sheet h2`: keep these names.
