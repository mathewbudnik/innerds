# Watching 5 to 8 students

**Why.** Until this has happened, the atlas says that it has not been tried with students. We want to see where people get stuck. We do not test the students, and this does not show whether anybody learns more.

**Who.** 5 to 8 adults who study anatomy or start soon. They use their own phones, one at a time, about 20 minutes each. Ask first whether your school wants to approve this. For anyone under 18 the school and the parents have to agree.

**Bring.** The address of the atlas, this sheet, one copy of the notes for each person, a watch. No recording of picture or sound.

## Before you start: consent, in plain words

Read this out and wait for a clear "yes":

> I would like to watch you use an anatomy atlas on your phone for about 20 minutes. I want to find out what is wrong with the atlas, not how good you are. I write down what you tap and what you say. I do not write down your name, your age, your school or anything about your health, and I record nothing. The atlas itself sends nothing anywhere. The whole body is shown, without clothes, as in an anatomy book. You can stop at any moment and need not say why. If you stop, I throw your notes away if you want. Is that all right with you?

If the answer is not a clear yes, thank them and stop. Do not write down who said no.

## What to say

> Please think out loud. If you get stuck, I will wait a while before I help. That is not rude, it is the most useful part.

Then the tasks, one at a time, in these words. Do not name buttons.

1. "Find the femoral nerve."
2. "Now show only the bones."
3. "Pick a muscle and look at what lies underneath it."
4. "Read what that muscle does. Where does that information come from?"
5. "Make yourself a quiz about the nervous system and answer three questions."

Go back to the opening view between tasks (Reset). Start the next task after 3 minutes even if the last one is not done.

**Do not** explain, point, nod toward a button, or defend the atlas. If they ask, say: "What would you try?"

After that, three questions:

- "What was the hardest?"
- "What did you expect to find and did not?"
- "What do you think the atlas tells you about how far you can trust it?"

## What to note down

One sheet for each person. Number the sheets 1 to 8, nothing else.

| Task | Done alone / with help / not done | About how long | First thing tapped | Where stuck, own words |
|---|---|---|---|---|
| 1 Femoral nerve | | | | |
| 2 Only the bones | | | | |
| 3 Underneath a muscle | | | | |
| 4 What it does, and the source | | | | |
| 5 Quiz | | | | |

Also: kind of phone and browser, held upright or sideways, anything that was slow, cut off or unreadable.

## Afterward

- Put the sheets together the same day. For each task: how many did it alone, and the places where two or more got stuck.
- Mend those places first. If a task was not done alone by most, change it and try with new people.
- Throw the single sheets away after the summary is written. Keep no list of who took part.
- Write only what you saw: "6 students did the five tasks; 2 did not find Hide." With so few people do not give percentages, and do not write that the atlas works or helps learning.
- Enter it in `web/review.json` under the page that was used: `"students": { "date": "[date]", "how_many": [number] }`, then run `node tools/build_review.mjs`. If you change the atlas much afterward, say so.
