# Build it again

You need this only to change a model or a text. To look at the atlas, `site/` is enough.

## What is here

| Folder | What |
|---|---|
| `tools/` | checks, lists for the front page, search and quiz, helpers |
| `models/body/` | scripts for the whole body, and the shapes made for it (`.glb`, `.npz`) |
| `models/inside/` | scripts for the organs; start with `NOTES.md` |
| `research/body/`, `research/inside/` | texts, facts and sources; `.check.json` is the log of the second reader (the day, and for each part "ok" or "remark"); `look.md` holds the sizes an organ is built from |
| `research/names/` | the names of all parts and the rule for them |
| `viewer/` | how the viewer reads a page (`MANIFEST.md`), how its pieces fit (`HOOKS.md`), and the page the checks use |
| `_fixture/` | the empty page that every new page starts from |
| `vendor/` | one file of three.js that only the builders need: the meshoptimizer simplifier, with its license |
| `DOWNLOADS.md` | files to fetch again: what, license, address |

What is wrong or missing in the models is listed in `../KNOWN-GAPS.md`. Notes and remarks between the people who made it are left out. Some comments still name helpers or pictures that are not here.

## You need

Node, Python 3 with numpy, scipy and Pillow (some scripts of the body also use numba and networkx), and Blender (made with 5.3; set `BLENDER_BIN` if `tools/blender-run.sh` does not find it). The scripts were written on a Mac and use zsh.

## Steps

Run everything from this folder (`source/`).

1. Copy the site to where the scripts expect it, and what only the builders need into it. `npm install` fetches three.js and playwright-core for the checks:
   ```
   cp -R ../site web
   cp viewer/* web/kit/
   cp -R vendor/ web/vendor/
   cp -R _fixture web/
   npm install
   ```
2. Fetch the files of the first table in `DOWNLOADS.md` into the folders named there. Read their licenses first. `tools/hra_catalog.py` writes the list that `tools/hra_fetch.py` works from. The lymph node, the skin and the eye without its two photographs need no download.
3. Unpack the shapes of the body map once (130 MB; needed for the body and for most organs):
   ```
   python3 -I tools/bp3d_pack.py research/body/bodyparts3d/isa_BP3D_4.0_obj_99.zip research/body/bp3d-notes/packed
   ```
4. An organ. There are three kinds:

   | Organs | Command |
   |---|---|
   | brain, heart, knee, lungs | `models/inside/brain/make.sh` does everything |
   | liver, lymph-node, muscle, pancreas, skin, stomach | `models/inside/liver/make.sh`, then `models/inside/build.sh liver` |
   | eye, female, female-pelvis, kidney, male | `models/inside/build.sh eye` |
   | ear | the nine scripts named in the head of `models/inside/ear/parts.py`, then `models/inside/build.sh ear` |

   `female-pelvis` needs `female` first.
5. The body: `models/body/build.sh`. Organs come first, because the body takes a few texts from them.
6. The lists, in this order, since the second reads the first: `node tools/build_review.mjs`, `node tools/build_gallery.mjs`, `node tools/build_search.mjs body`, `node tools/build_study.mjs body`, `node tools/build_quizfacts.mjs`. After them `node tools/build_pages.mjs` writes the heads of the pages and the page about the atlas. After a new poster, `node tools/build_share.mjs` makes the picture for sharing; it needs Chrome.
7. Bring your change back. `web/` is a copy that Git leaves out; only what you copy to `../site` can be sent. For the viewer:
   ```
   cp web/kit/*.js web/kit/*.css ../site/kit/
   ```
   `HOOKS.md` and `MANIFEST.md` in `web/kit` belong to `viewer/`, not to the site. For a page, copy the files that changed, such as `web/liver/manifest.json` to `../site/liver/`. Then `git status` shows what you are about to send.

**What was tried.** On December 29, 2026, the lymph node was built from a copy of this folder by steps 1 and 4, on the Mac the atlas was made on. The lists of step 6 and the checks below ran there too, except the one for the names. The other organs and the body were not built this way. Expect to find something missing, and please tell us.

`node tools/build_release.mjs --try` repeats the test with the lymph node.

**What cannot be repeated.** The soft inner ear on the page of the ear: the script that fitted its shapes into the bone was not kept, see the row `membranes-in-zeta` in `DOWNLOADS.md`.

## Checks

```
node tools/serve.mjs                                   the pages at http://localhost:4173
python3 tools/check_facts.py liver research/inside     every fact of a batch has a source; the batch is the file's name without .json
python3 tools/check_names.py                           names against the list; first make research/names/ta2.json, see `DOWNLOADS.md`
node tools/check_subject.mjs liver                     a page and its model fit together
node tools/check_tasks.mjs --body body --kit kit       the five tasks by mouse, taps and keyboard; in Chrome, while tools/serve.mjs runs
node tools/check_quiz.mjs --check                       every quiz part can be reached; without --check it writes web/quiz.json anew
node tools/check_quizmake.mjs                          every quiz one can put together works, and comes back from its link
```
