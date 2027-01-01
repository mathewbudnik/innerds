# What has been checked

Most facts were compared with their sources a second time, with AI tools. No anatomist has reviewed the pages so far, and they have not been tried with students.

{{review_table}}

## What the words mean

**Facts.** A fact has a label, a value and a named source. Facts of parts, joints, landmarks, spaces and muscle groups are counted; left and right share theirs. All pages together have {{facts}}: {{sourced}} from named sources, and {{measured}} on the whole body about the model itself, nearly all of them sizes a script measured on it.

**Second reader.** The source was opened again and compared with the fact, separately from the writing. Both the writing and this second reading were done with AI tools. No physician or teacher has reviewed the facts so far. The date is that of the newest reading on the page; other facts of the page may have been read earlier. This is a check of the texts against their sources. It is not a review by an expert, and we do not call it one.

**Open.** Facts without a record of such a reading: {{open}}. The texts about sports are not in this count; part of them was compared only once, see [KNOWN-GAPS.md](KNOWN-GAPS.md). A fact counts as open as soon as it is new, reworded or rests on another source, until a second reader has compared it. The record of what was read is kept fact by fact in `source/research/release/facts-read.json`.

**Only the abstract.** For about {{abstract_only}} facts only the abstract of the paper could be read, not the paper itself. The license line of the source, or its title, says so.

**Gray 1918.** About {{gray_1918}} facts rest on Gray's Anatomy of 1918. Most anatomy has not changed since then, but ages, lengths and shares may have.

**Anatomist.** An expert has gone through the page: names, shapes, facts. When that has happened it will say here who, when, which version and what was looked at, with their written consent:

> Reviewed by [name, qualification, institution] on [date], version [version]: names, shapes, facts. Open points: [link].

If the page changes later, the line gets the words "changed since this review".

**Students.** Students have done the five tasks of [review/students.md](review/students.md) while someone watched.

## How much comes from a scan

A part can say that it is not a true copy of a real one. This is how many do:

{{status_table}}

- **Schematic:** a drawing that explains, not a likeness.
- **Approximate:** the size or the place does not come from a measured drawing.
- **Reconstruction:** built from published sizes or descriptions.
- **Adjusted shape:** a piece of the shape was added or redrawn by us. The note says which.
- **False color:** the color is a code.
- **No mark:** no part of the page's making says otherwise. On the whole body the shape follows a scan, but it may have been joined, smoothed, moved, cut or colored by us.

The known limits are listed page by page in [KNOWN-GAPS.md](KNOWN-GAPS.md).

## For programs

`site/review.json` holds the same data for each page. `tools/build_review.mjs` writes it and explains every field in its head. In short: `facts`; `measured`; `abstract_only`; `gray_1918`; `second_reader` with `done`, `date` and `open`; `anatomist` and `students`, both `null` until it has happened.
