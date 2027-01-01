# What has been checked

Most facts were compared with their sources a second time, with AI tools. No anatomist has reviewed the pages so far, and they have not been tried with students.

| Page | Facts | Read by a second reader | Only the abstract read | From Gray 1918 | Reviewed by an anatomist | Tried with students |
|---|---|---|---|---|---|---|
| The human body | 3463 | yes, 2026-12-29 | 126 | 1365 | not yet | not yet |
| The human brain | 250 | yes, 2026-12-29 | 2 | 1 | not yet | not yet |
| The human ear | 125 | yes, 2026-12-27 | 9 | 20 | not yet | not yet |
| The human eye | 112 | yes, 2026-12-23 | 0 | 8 | not yet | not yet |
| Female reproductive organs | 136 | yes, 2026-12-29 | 33 | 11 | not yet | not yet |
| Female pelvis | 131 | yes, 2026-12-29 | 32 | 12 | not yet | not yet |
| The human heart | 158 | yes, 2026-12-29 | 18 | 20 | not yet | not yet |
| The human kidney | 58 | yes, 2026-12-29 | 0 | 6 | not yet | not yet |
| The human knee | 141 | yes, 2026-12-28 | 26 | 29 | not yet | not yet |
| The human liver | 118 | yes, 2026-12-29 | 22 | 10 | not yet | not yet |
| The human lungs | 138 | yes, 2026-12-29 | 0 | 10 | not yet | not yet |
| A human lymph node | 85 | yes, 2026-12-29 | 18 | 14 | not yet | not yet |
| Male reproductive organs | 148 | yes, 2026-12-29 | 23 | 22 | not yet | not yet |
| A human muscle | 125 | yes, 2026-12-29 | 25 | 4 | not yet | not yet |
| The human pancreas | 133 | yes, 2026-12-28 | 31 | 30 | not yet | not yet |
| Human skin | 89 | yes, 2026-12-29 | 19 | 0 | not yet | not yet |
| The human stomach | 88 | yes, 2026-12-29 | 22 | 12 | not yet | not yet |

## What the words mean

**Facts.** A fact has a label, a value and a named source. Facts of parts, joints, landmarks, spaces and muscle groups are counted; left and right share theirs. All pages together have 5,498: 5,176 from named sources, and 322 on the whole body about the model itself, nearly all of them sizes a script measured on it.

**Second reader.** The source was opened again and compared with the fact, separately from the writing. Both the writing and this second reading were done with AI tools. No physician or teacher has reviewed the facts so far. The date is that of the newest reading on the page; other facts of the page may have been read earlier. This is a check of the texts against their sources. It is not a review by an expert, and we do not call it one.

**Open.** Facts without a record of such a reading: 0. The texts about sports are not in this count; part of them was compared only once, see [KNOWN-GAPS.md](KNOWN-GAPS.md). A fact counts as open as soon as it is new, reworded or rests on another source, until a second reader has compared it. The record of what was read is kept fact by fact in `source/research/release/facts-read.json`.

**Only the abstract.** For about 410 facts only the abstract of the paper could be read, not the paper itself. The license line of the source, or its title, says so.

**Gray 1918.** About 1,570 facts rest on Gray's Anatomy of 1918. Most anatomy has not changed since then, but ages, lengths and shares may have.

**Anatomist.** An expert has gone through the page: names, shapes, facts. When that has happened it will say here who, when, which version and what was looked at, with their written consent:

> Reviewed by [name, qualification, institution] on [date], version [version]: names, shapes, facts. Open points: [link].

If the page changes later, the line gets the words "changed since this review".

**Students.** Students have done the five tasks of [review/students.md](review/students.md) while someone watched.

## How much comes from a scan

A part can say that it is not a true copy of a real one. This is how many do:

| Page | Parts | Schematic | Approximate | Reconstruction | Adjusted shape | False color | No mark |
|---|---|---|---|---|---|---|---|
| The human body | 892 | 274 | 5 | 0 | 44 | 0 | 569 |
| The human brain | 118 | 12 | 101 | 0 | 0 | 5 | 0 |
| The human ear | 29 | 9 | 10 | 10 | 0 | 0 | 0 |
| The human eye | 23 | 0 | 0 | 23 | 0 | 0 | 0 |
| Female reproductive organs | 46 | 0 | 0 | 46 | 0 | 0 | 0 |
| Female pelvis | 45 | 0 | 0 | 45 | 0 | 0 | 0 |
| The human heart | 39 | 8 | 25 | 6 | 0 | 0 | 0 |
| The human kidney | 13 | 0 | 0 | 13 | 0 | 0 | 0 |
| The human knee | 34 | 7 | 0 | 27 | 0 | 0 | 0 |
| The human liver | 26 | 6 | 15 | 0 | 0 | 5 | 0 |
| The human lungs | 46 | 4 | 17 | 0 | 0 | 25 | 0 |
| A human lymph node | 21 | 6 | 5 | 10 | 0 | 0 | 0 |
| Male reproductive organs | 46 | 16 | 2 | 28 | 0 | 0 | 0 |
| A human muscle | 31 | 21 | 0 | 10 | 0 | 0 | 0 |
| The human pancreas | 30 | 0 | 0 | 30 | 0 | 0 | 0 |
| Human skin | 35 | 0 | 14 | 21 | 0 | 0 | 0 |
| The human stomach | 22 | 6 | 0 | 16 | 0 | 0 | 0 |

- **Schematic:** a drawing that explains, not a likeness.
- **Approximate:** the size or the place does not come from a measured drawing.
- **Reconstruction:** built from published sizes or descriptions.
- **Adjusted shape:** a piece of the shape was added or redrawn by us. The note says which.
- **False color:** the color is a code.
- **No mark:** no part of the page's making says otherwise. On the whole body the shape follows a scan, but it may have been joined, smoothed, moved, cut or colored by us.

The known limits are listed page by page in [KNOWN-GAPS.md](KNOWN-GAPS.md).

## For programs

`site/review.json` holds the same data for each page. `tools/build_review.mjs` writes it and explains every field in its head. In short: `facts`; `measured`; `abstract_only`; `gray_1918`; `second_reader` with `done`, `date` and `open`; `anatomist` and `students`, both `null` until it has happened.
