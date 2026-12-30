# What happens to a remark

1. **Answer.** Say thank you and when you will look at it.
2. **Write it down** in a list with a number: page, part, remark, source, how sure, how bad, date. Use the reviewer's name only with written consent; otherwise write "a teacher of anatomy".
3. **Look it up.** Open the source we used and the one the reviewer names.
   - The reviewer is right: change it.
   - Sources disagree: say so on the page, with both.
   - We think it is right as it is: write why, and ask the reviewer again. Two experts who differ need a third.
4. **"Teaches something false" comes first.** If it cannot be mended soon, put a note on the part, or take the part or fact out until it is.
5. **Change it at the root:** the texts in `research/`, the shapes in `models/`, never only the finished page. A changed fact goes to a second reader again.
6. **Tell the reviewer** what changed and what did not, with the reasons.
7. **Record the review** when a whole page was looked at. In `web/review.json`, under that page:

   ```json
   "anatomist": {
     "name": "[name, or: a teacher of anatomy]",
     "qualification": "[qualification, institution]",
     "date": "[date]",
     "version": "[version]",
     "looked_at": ["names", "shapes", "facts"],
     "open": 0,
     "consent": true
   }
   ```

   `open` counts remarks not yet settled. Then run `node tools/build_review.mjs`; it keeps this entry.
8. **If the page changes later,** add `"changed_since": "[date]"`. The page then has to say "changed since this review".

One teacher who looks at three parts has not reviewed a page. Say what was looked at, no more.
