# Help to make it better

The most useful thing you can send is a mistake you found. Write to hello@innerds.org, or [open an issue](https://github.com/mathewbudnik/innerds/issues), which needs a free GitHub account. The questions in [review/form.md](review/form.md) help, but a plain message is fine. What we already know about is in [KNOWN-GAPS.md](KNOWN-GAPS.md).

## Rules for facts

1. **Every fact has a source.** A page a reader can open, with the exact place. A textbook in your memory is a good reason to look, but not a source.
2. **Prefer good and recent.** Studies that measured people first, then current open reviews, then old books. If only an old book has it, say so.
3. **Take facts, not sentences.** Write in your own words. Much of what we read may not be copied.
4. **Where sources disagree, say so.** Give the range, or the value you chose and why.
5. **Say what was not measured in people.** Animals, other muscles, models: name them.
6. **A second reader checks it.** Someone else opens the source and compares. Their name or role and the day go into the log beside the text (`.check.json`). Without a log the fact counts as open.
7. **Off limits:** sources that forbid this use. Right now these include one large open textbook that bars use with AI tools and the encyclopedia of a health site that allows personal viewing only. Ask before you use a source whose terms you have not read.

## Rules for shapes

- Say where a shape comes from and under which license. Only CC BY, CC0 or public domain. Nothing with "share alike", "noncommercial" or "no derivatives".
- Mark what is not from a scan: `reconstruction`, `approximate` or `schematic`. Say in the part's note what you decided yourself.
- Compare sizes with published ones and write down where they miss.

## Rules for words

- The anatomical name in English, one name for each part, the same on every page. Everyday names go under "Also called". The rule is in `source/research/names/RULE.md`.
- American spelling. Short sentences. Explain a hard word where it first stands.
- No advice to patients. No promise about grades.

## Where to change what

Many files here are written by a script. A change in one of those is lost at the next release, so change what it is made from.

| To change | Edit | Written from it, do not edit |
|---|---|---|
| the viewer: buttons, search, quiz, sheets | `site/kit/` | |
| the home page | `site/index.html`, `site/kit/home.css` | the lines between `<!-- head -->` and `<!-- /head -->` in every page |
| the page about the atlas | the words in `source/tools/build_pages.mjs`; the part for teachers in `site/about/index.html` | the rest of `site/about/index.html` |
| the text or a fact of a part | `source/research/body/facts/`, `source/research/body/facts-new/`, `source/research/inside/` | `site/*/manifest.json`, `site/search.json`, `site/quizfacts.json` |
| everyday words and groups for the search | `source/research/body/study.json` | `site/study.json` |
| a document such as this one | `source/release-docs/` | the same document in the main folder, `site/licences/`, `site/review/`, the known limits on `site/about/` |
| a shape | `source/models/` | `site/*/model.glb`, `site/*/poster.jpg` |

`ATTRIBUTION.md`, `source/DOWNLOADS.md`, `source/viewer/` and `.gitignore` are written too, by `source/tools/build_release.mjs`.

You need not run the scripts to send a changed text. Change the file in the middle column and say so; we make the rest.

## Code

Plain JavaScript, no build step, no new library without a talk first. For a small change edit `site/kit/`, look at it with any web server, and send that. To run the checks, work in the copy that [source/BUILD.md](source/BUILD.md) makes in `source/web/`; its last step says how to bring your change back to `site/`. Git leaves that copy out, so a change that stays in it is not sent.

## AI tools

You may use them. Say so, check the result yourself, and never let a tool be its own second reader.

## License of what you send

By sending something you agree that it is shared under the licenses of the atlas: MIT for code, CC BY 4.0 for models and texts. You must have the right to share it. If you want to be named, say how. Otherwise you are not.

## Be kind

Say what is wrong with the work, not with the person.
