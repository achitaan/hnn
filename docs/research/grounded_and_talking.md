# One brain that talks and knows everyday things (PR 38)

One brain that has both the language skills of #36 and the everyday world of #21. 

You can talk with it: `python -m neurogenesis.grounding.whole` (raising it takes about 40 minutes the first time). `/look cat box` shows it things and `/film` shows it a short film.

## How the two work together
- The talking half answers until an everyday thing comes up that only the grounded half knows. Then the grounded half goes through all that was said and carries on.
- What it is shown always goes to the grounded half.
- The grounded half looks up unfamiliar real words in the talking half's dictionary: "I think scarlet means red. It is the box."

## Results (8 fresh brains)

| | Before | Together |
|---|---|---|
| Told, nothing in view: "who was chased?" | 7.8% (talking half) | 97.5% |
| Told, nothing in view: where something is | 10.8% (talking half) | 99.0% |
| "Which one is scarlet?" | 13.5% (grounded half) | 33.2% |
| "Is the box scarlet?" | 0% (grounded half) | 43.0% |
| Asks about a word it can't sense, such as "annual" | 69.5% (grounded half) | 86.5% |
| 30 kinds of question about what it sees or is told | 90.3% (grounded half) | 90.3% |
| Shared language test | 88.9 (talking half) | 88.9 |

- **A second run:** a first run showed two mistakes in the joining code. They were mended, #21's newest version was brought in, and everything but the language test was measured again. That version came with new test questions, so the two runs can't be compared kind by kind. The table is the second run.
- **The language test** was taken once, before those changes. Nothing in it makes the talking half hand over.

## Limits
- "Who did it?" about something told is right only 44% to 50% of the time in fresh wordings, against 91% in practice wordings.
- "Which one is not wet?" is right 53.8% of the time and "how many" 70.8%. Both come from the grounded half.
- When only told about a new thing, it gets 95.2%, and the grounded half alone 99.5%.
- They are still two brains with separate meanings for the same word. Which half speaks is a fixed rule.
- The grounded half keeps #14's original lessons and listener as copies, because learning from the newer ones made it worse.

One test brain in `test_grounding.py` is taught a little longer than on #21, where that test fails.

