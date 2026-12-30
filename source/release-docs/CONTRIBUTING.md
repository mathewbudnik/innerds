# Help to make it better

The most useful thing you can send is a mistake you found. [Open an issue](https://github.com/mathewbudnik/innerds/issues); you need a free GitHub account for that. The questions in [review/form.md](review/form.md) help, but a plain message is fine. What we already know to be wrong is in [KNOWN-GAPS.md](KNOWN-GAPS.md).

## Rules for facts

1. **Every fact has a source.** A page a reader can open, with the exact place. A textbook in your memory is a good reason to look, but not a source.
2. **Prefer good and recent.** Studies that measured people first, then current open reviews, then old books. If only an old book has it, say so.
3. **Take facts, not sentences.** Write in your own words. Much of what we read may not be copied.
4. **Where sources disagree, say so.** Give the range, or the value you chose and why.
5. **Say what was not measured in people.** Animals, other muscles, models: name them.
6. **A second reader checks it.** Someone else opens the source and compares. Their name or role and the day go into the log beside the text (`.check.json`). Without a log the fact counts as open.
7. **Off limits:** sources that forbid this use. Right now these include one large open textbook that bars use with AI tools and the encyclopedia of a health site that allows personal viewing only. Ask before you use a source whose terms you have not read.

## Rules for shapes

- Say where a shape comes from and under which licence. Only CC BY, CC0 or public domain. Nothing with "share alike", "noncommercial" or "no derivatives".
- Mark what is not from a scan: `reconstruction`, `approximate` or `schematic`. Say in the part's note what you decided yourself.
- Compare sizes with published ones and write down where they miss.

## Rules for words

- The anatomical name in English, one name for each part, the same on every page. Everyday names go under "Also called". The rule is in `source/research/names/RULE.md`.
- American spelling. Short sentences. Explain a hard word where it first stands.
- No advice to patients. No promise about grades.

## Code

Plain JavaScript, no build step, no new library without a talk first. After a change run the checks named in [source/BUILD.md](source/BUILD.md).

## AI tools

You may use them. Say so, check the result yourself, and never let a tool be its own second reader.

## Licence of what you send

By sending something you agree that it is shared under the licences of the atlas: MIT for code, CC BY 4.0 for models and texts. You must have the right to share it. If you want to be named, say how. Otherwise you are not.

## Be kind

Say what is wrong with the work, not with the person.
