# All metrics of the combined brain

PR 12: https://github.com/achitaan/hnn/pull/12. Written 24 December 2026.

How to read it:
- "Before" is PRs 1 to 11 as they work by default. "PR 12" is the combined brain in the pull request. "With the fixes" adds the plain-picture fixes, which came later and are in `main` now.
- All figures are percentages unless marked. "±" is the spread between brains (standard deviation).
- Section 1 is the main result. Sections 2, 4 and 5 are separate experiments, with other brains or older versions, so don't compare their figures directly with section 1.
- Section 3 is a single brain, so small differences there mean little. Section 4 comes from tuning brains, which were used to make choices, so it is weaker evidence.

## 1. The combined brain, 8 fresh brains

Each brain grew up once and did every test. "Before" has PRs 1 to 11 as they work by default: the old sight, and question words wired in by hand. Before and PR 12 ran on PR 12's code. "Better" and "worse" mean the change is larger than chance would explain across the 8 brains. With this many measures, a few of those will still be chance.

Against PR 12, the fixes made 60 of 88 measures better and 0 worse, with 28 showing no clear change. Against before, the brain with the fixes is better on 12, worse on 13 and unclear on 63. Many measures overlap, so the counts are not a score.

### Which object is meant? (questions such as "the red one")

| Measure | Before (%) | PR 12 (%) | With the fixes (%) | Fixes against PR 12 | Fixes against before |
|---|---|---|---|---|---|
| One quality ("the hot one") | 99.2 ± 0.7 | 97.4 ± 0.9 | 98.4 ± 0.9 | **better** | **worse** |
| Place ("the first one") | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | no clear change | no clear change |
| Two qualities ("the red soft one") | 97.8 ± 1.8 | 94.8 ± 4.1 | 97.1 ± 1.6 | no clear change | no clear change |
| "not" ("the one that is not hot") | 97.2 ± 2.0 | 94.0 ± 2.7 | 96.4 ± 2.6 | **better** | no clear change |
| A quality and "not" ("the red not soft one") | 95.9 ± 1.7 | 88.2 ± 5.5 | 89.5 ± 2.7 | no clear change | **worse** |
| Next to, left of, right of | 98.4 ± 1.2 | 94.0 ± 3.4 | 95.1 ± 3.2 | no clear change | **worse** |
| "the other one" | 99.4 ± 0.9 | 97.5 ± 1.7 | 99.0 ± 1.2 | no clear change | no clear change |
| What to do ("bite", "listen to") | 99.8 ± 0.1 | 99.4 ± 0.2 | 99.4 ± 0.2 | no clear change | **worse** |
| Right object, sentences phrased in new ways | 97.9 ± 0.7 | 94.8 ± 1.8 | 96.4 ± 1.4 | **better** | **worse** |
| What to do, sentences phrased in new ways | 100.0 ± 0.1 | 100.0 ± 0.0 | 100.0 ± 0.0 | no clear change | no clear change |

### Describing named objects

| Measure | Before (%) | PR 12 (%) | With the fixes (%) | Fixes against PR 12 | Fixes against before |
|---|---|---|---|---|---|
| Told before (mostly memory): picks and names the right object | 99.7 ± 0.7 | 98.0 ± 1.4 | 99.5 ± 0.4 | **better** | no clear change |
| Told before (mostly memory): describes it correctly | 98.7 ± 1.4 | 97.3 ± 1.7 | 99.0 ± 0.8 | **better** | no clear change |
| Told before (mostly memory): uses the exact expected words | 96.8 ± 1.4 | 94.7 ± 2.7 | 96.5 ± 1.2 | **better** | no clear change |
| Told before (mostly memory): says something false (lower is better) | 1.3 ± 1.4 | 2.1 ± 1.1 | 1.0 ± 0.8 | **better** | no clear change |
| Never told (has to work it out from the senses): picks and names the right object | 99.4 ± 0.6 | 96.9 ± 2.1 | 98.9 ± 0.6 | **better** | **worse** |
| Never told (has to work it out from the senses): describes it correctly | 85.0 ± 2.8 | 82.6 ± 2.8 | 85.3 ± 2.6 | **better** | no clear change |
| Never told (has to work it out from the senses): uses the exact expected words | 49.9 ± 4.0 | 47.0 ± 3.8 | 50.3 ± 3.0 | **better** | no clear change |
| Never told (has to work it out from the senses): says something false (lower is better) | 9.8 ± 2.4 | 11.7 ± 2.3 | 9.3 ± 2.1 | **better** | no clear change |

### Unnamed objects on plain pictures

| Measure | Before (%) | PR 12 (%) | With the fixes (%) | Fixes against PR 12 | Fixes against before |
|---|---|---|---|---|---|
| All senses, clear: picks and names the right object | 99.7 ± 0.7 | 98.0 ± 1.4 | 99.5 ± 0.4 | **better** | no clear change |
| All senses, clear: describes it correctly | 98.7 ± 1.4 | 97.1 ± 1.8 | 99.0 ± 0.8 | **better** | no clear change |
| All senses, clear: says only true qualities, whatever the name | 98.7 ± 1.4 | 97.5 ± 1.5 | 99.0 ± 0.8 | **better** | no clear change |
| All senses, clear: says something false (lower is better) | 1.3 ± 1.4 | 2.2 ± 1.1 | 1.0 ± 0.8 | **better** | no clear change |
| All senses, noisy: picks and names the right object | 99.7 ± 0.7 | 97.9 ± 1.5 | 99.5 ± 0.6 | **better** | no clear change |
| All senses, noisy: describes it correctly | 97.9 ± 1.8 | 96.2 ± 1.8 | 98.2 ± 1.3 | **better** | no clear change |
| All senses, noisy: says only true qualities, whatever the name | 97.9 ± 1.8 | 96.6 ± 1.5 | 98.2 ± 1.2 | **better** | no clear change |
| All senses, noisy: says something false (lower is better) | 2.1 ± 1.8 | 3.1 ± 1.2 | 1.7 ± 1.1 | **better** | no clear change |
| All senses, very noisy: picks and names the right object | 99.1 ± 0.9 | 95.2 ± 1.5 | 96.4 ± 1.3 | no clear change | **worse** |
| All senses, very noisy: describes it correctly | 91.1 ± 1.9 | 86.5 ± 1.5 | 88.2 ± 1.8 | no clear change | **worse** |
| All senses, very noisy: says only true qualities, whatever the name | 91.3 ± 2.0 | 88.7 ± 0.9 | 89.9 ± 1.9 | no clear change | no clear change |
| All senses, very noisy: says something false (lower is better) | 8.7 ± 2.0 | 10.7 ± 1.1 | 9.5 ± 1.7 | no clear change | no clear change |
| Sight alone, clear: picks and names the right object | 99.7 ± 0.7 | 92.6 ± 3.8 | 99.0 ± 0.6 | **better** | no clear change |
| Sight alone, clear: describes it correctly | 98.7 ± 1.4 | 91.7 ± 4.5 | 98.4 ± 0.8 | **better** | no clear change |
| Sight alone, clear: says only true qualities, whatever the name | 98.7 ± 1.4 | 93.0 ± 3.9 | 98.5 ± 0.7 | **better** | no clear change |
| Sight alone, clear: says something false (lower is better) | 1.3 ± 1.4 | 6.6 ± 3.5 | 1.4 ± 0.7 | **better** | no clear change |
| Sight alone, grainy: picks and names the right object | 99.5 ± 0.7 | 92.9 ± 4.2 | 98.8 ± 0.7 | **better** | no clear change |
| Sight alone, grainy: describes it correctly | 98.5 ± 1.4 | 91.9 ± 5.0 | 98.2 ± 0.9 | **better** | no clear change |
| Sight alone, grainy: says only true qualities, whatever the name | 98.6 ± 1.4 | 93.8 ± 3.6 | 98.5 ± 0.8 | **better** | no clear change |
| Sight alone, grainy: says something false (lower is better) | 1.4 ± 1.4 | 5.9 ± 3.3 | 1.4 ± 0.8 | **better** | no clear change |
| Sight and touch: picks and names the right object | 99.7 ± 0.7 | 98.0 ± 1.4 | 99.5 ± 0.4 | **better** | no clear change |
| Sight and touch: describes it correctly | 98.7 ± 1.4 | 97.1 ± 1.8 | 99.0 ± 0.8 | **better** | no clear change |
| Sight and touch: says only true qualities, whatever the name | 98.7 ± 1.4 | 97.5 ± 1.5 | 99.0 ± 0.8 | **better** | no clear change |
| Sight and touch: says something false (lower is better) | 1.3 ± 1.4 | 2.2 ± 1.1 | 1.0 ± 0.8 | **better** | no clear change |
| Everything but sight: picks and names the right object | 99.7 ± 0.7 | 98.0 ± 1.4 | 99.5 ± 0.4 | **better** | no clear change |
| Everything but sight: describes it correctly | 98.7 ± 1.4 | 97.1 ± 1.8 | 99.0 ± 0.8 | **better** | no clear change |
| Everything but sight: says only true qualities, whatever the name | 98.7 ± 1.4 | 97.5 ± 1.5 | 99.0 ± 0.8 | **better** | no clear change |
| Everything but sight: says something false (lower is better) | 1.3 ± 1.4 | 2.2 ± 1.1 | 1.0 ± 0.8 | **better** | no clear change |
| Half hidden, all senses: picks and names the right object | 99.7 ± 0.7 | 98.0 ± 1.4 | 99.5 ± 0.4 | **better** | no clear change |
| Half hidden, all senses: describes it correctly | 98.7 ± 1.4 | 97.1 ± 1.8 | 99.0 ± 0.8 | **better** | no clear change |
| Half hidden, all senses: says only true qualities, whatever the name | 98.7 ± 1.4 | 97.5 ± 1.5 | 99.0 ± 0.8 | **better** | no clear change |
| Half hidden, all senses: says something false (lower is better) | 1.3 ± 1.4 | 2.2 ± 1.1 | 1.0 ± 0.8 | **better** | no clear change |
| Noisy, one sense missing: picks and names the right object | 99.7 ± 0.7 | 96.9 ± 1.5 | 98.4 ± 1.1 | **better** | **worse** |
| Noisy, one sense missing: describes it correctly | 98.6 ± 1.4 | 95.8 ± 1.8 | 97.7 ± 1.6 | **better** | no clear change |
| Noisy, one sense missing: says only true qualities, whatever the name | 98.6 ± 1.4 | 96.6 ± 1.6 | 98.1 ± 1.4 | **better** | no clear change |
| Noisy, one sense missing: says something false (lower is better) | 1.4 ± 1.4 | 3.0 ± 1.2 | 1.8 ± 1.3 | **better** | no clear change |
| Never met, clear: says only true qualities, whatever the name | 79.6 ± 3.7 | 78.9 ± 3.0 | 79.8 ± 4.7 | no clear change | no clear change |
| Never met, noisy: says only true qualities, whatever the name | 75.7 ± 3.3 | 75.1 ± 2.4 | 76.3 ± 4.2 | no clear change | no clear change |
| A familiar object that is oddly hot or cold: picks and names the right object | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | no clear change | no clear change |
| A familiar object that is oddly hot or cold: mentions the odd temperature | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | no clear change | no clear change |

### Unnamed objects in busy pictures

| Measure | Before (%) | PR 12 (%) | With the fixes (%) | Fixes against PR 12 | Fixes against before |
|---|---|---|---|---|---|
| Short film, sight alone: picks and names the right object | 4.7 ± 0.8 | 64.1 ± 1.4 | 66.8 ± 2.5 | **better** | **better** |
| Short film, sight alone: describes it correctly | 4.7 ± 0.8 | 63.7 ± 1.3 | 66.5 ± 2.8 | **better** | **better** |
| Short film, sight alone: says something false (lower is better) | 77.1 ± 1.9 | 28.0 ± 3.1 | 25.5 ± 2.9 | no clear change | **better** |
| Still picture, sight alone: picks and names the right object | 4.7 ± 0.8 | 54.0 ± 4.6 | 57.6 ± 5.1 | **better** | **better** |
| Still picture, sight alone: describes it correctly | 4.7 ± 0.8 | 53.6 ± 4.4 | 57.2 ± 4.9 | **better** | **better** |
| Still picture, sight alone: says something false (lower is better) | 77.1 ± 1.9 | 34.2 ± 5.3 | 32.7 ± 6.5 | no clear change | **better** |
| Short film, all senses: picks and names the right object | 99.5 ± 0.8 | 97.8 ± 2.3 | 99.7 ± 0.5 | **better** | no clear change |
| Short film, all senses: describes it correctly | 98.6 ± 1.1 | 96.7 ± 2.6 | 99.1 ± 0.7 | **better** | no clear change |
| Short film, all senses: says something false (lower is better) | 1.3 ± 0.7 | 2.3 ± 1.9 | 0.7 ± 0.8 | **better** | no clear change |
| Still picture, all senses: picks and names the right object | 99.5 ± 0.8 | 97.8 ± 2.3 | 99.7 ± 0.5 | **better** | no clear change |
| Still picture, all senses: describes it correctly | 98.6 ± 1.1 | 96.7 ± 2.6 | 99.1 ± 0.7 | **better** | no clear change |
| Still picture, all senses: says something false (lower is better) | 1.3 ± 0.7 | 2.3 ± 1.9 | 0.7 ± 0.8 | **better** | no clear change |

### Asking "what is it?"

| Measure | Before (%) | PR 12 (%) | With the fixes (%) | Fixes against PR 12 | Fixes against before |
|---|---|---|---|---|---|
| Plain pictures: asks about new objects | 98.7 ± 1.2 | 95.2 ± 4.5 | 96.6 ± 2.3 | no clear change | **worse** |
| Plain pictures: asks about objects it knows (lower is better) | 0.1 ± 0.2 | 0.1 ± 0.4 | 0.0 ± 0.0 | no clear change | no clear change |
| Busy films: asks about new objects | 99.5 ± 1.0 | 94.3 ± 4.9 | 95.8 ± 2.9 | no clear change | **worse** |
| Busy films: asks about objects it knows (lower is better) | 83.6 ± 6.5 | 0.1 ± 0.4 | 0.0 ± 0.0 | no clear change | **better** |

### After one answer about each of 6 new objects

| Measure | Before (%) | PR 12 (%) | With the fixes (%) | Fixes against PR 12 | Fixes against before |
|---|---|---|---|---|---|
| Plain pictures: asked before being told | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | no clear change | no clear change |
| Plain pictures: names the new objects | 96.5 ± 1.9 | 94.3 ± 5.3 | 90.8 ± 3.5 | no clear change | **worse** |
| Plain pictures: describes the new objects | 90.1 ± 6.3 | 88.3 ± 7.9 | 85.0 ± 5.9 | no clear change | **worse** |
| Plain pictures: still names the old objects | 99.2 ± 0.8 | 97.3 ± 1.5 | 99.3 ± 0.6 | **better** | no clear change |
| Plain pictures: still describes the old objects | 98.4 ± 1.4 | 96.2 ± 1.8 | 98.8 ± 0.5 | **better** | no clear change |
| Busy films: asked before being told | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | no clear change | no clear change |
| Busy films: names the new objects | 86.7 ± 5.8 | 93.2 ± 5.2 | 89.6 ± 3.7 | no clear change | no clear change |
| Busy films: describes the new objects | 75.0 ± 7.0 | 86.7 ± 6.1 | 83.1 ± 6.6 | no clear change | **better** |
| Busy films: still names the old objects | 15.6 ± 6.3 | 97.5 ± 2.3 | 99.5 ± 0.8 | **better** | **better** |
| Busy films: still describes the old objects | 15.5 ± 6.2 | 96.6 ± 2.6 | 98.8 ± 0.7 | **better** | **better** |

### After exploring alone (36 experiences it chose itself)

| Measure | Before (%) | PR 12 (%) | With the fixes (%) | Fixes against PR 12 | Fixes against before |
|---|---|---|---|---|---|
| Plain pictures: names the new objects | 96.2 ± 1.8 | 76.8 ± 17.4 | 94.9 ± 1.7 | **better** | no clear change |
| Plain pictures: still names the old objects | 99.6 ± 0.7 | 97.9 ± 1.6 | 99.3 ± 0.5 | **better** | no clear change |
| Plain pictures: share of time spent on new objects | 67.0 ± 4.8 | 67.7 ± 7.0 | 57.6 ± 5.7 | neither good nor bad | neither good nor bad |
| Busy films: names the new objects | 46.9 ± 15.8 | 68.5 ± 10.6 | 74.7 ± 12.6 | no clear change | **better** |
| Busy films: still names the old objects | 87.1 ± 12.4 | 97.7 ± 2.1 | 99.3 ± 0.8 | **better** | **better** |
| Busy films: share of time spent on new objects | 16.0 ± 2.9 | 41.3 ± 7.6 | 39.2 ± 8.7 | neither good nor bad | neither good nor bad |

## 2. Separate experiment: naming invented objects by sight, 8 fresh brains

These brains only learned to see and name 30 invented objects. They don't speak. Guessing gives 3.3%.

**Raised on the hardest pictures, tested on every kind.** The two comparison columns, pixels and old sight, are for brains raised on each kind, which is the best case for them.

| Kind of picture | Comparing pixels, still | Old sight, still | PR 11, still | Learned from films, still | PR 11, film | Learned from films, film |
|---|---|---|---|---|---|---|
| Plain ground | 98.8 ± 1.2 | 76.1 ± 6.1 | 67.1 ± 7.0 | 76.0 ± 8.5 | 69.6 ± 6.0 | 79.2 ± 8.4 |
| Anywhere in the picture | 70.2 ± 3.9 | 75.8 ± 6.7 | 68.2 ± 6.7 | 75.9 ± 9.0 | 69.3 ± 6.3 | 79.2 ± 8.7 |
| Near or far | 94.0 ± 2.4 | 68.5 ± 3.9 | 67.4 ± 7.4 | 75.8 ± 7.7 | 69.4 ± 6.0 | 78.4 ± 9.1 |
| Turned any way | 89.1 ± 3.2 | 43.6 ± 4.2 | 65.4 ± 9.3 | 73.3 ± 8.6 | 69.8 ± 6.6 | 77.0 ± 9.3 |
| Partly covered | 54.0 ± 6.7 | 3.2 ± 1.8 | 64.1 ± 4.4 | 72.8 ± 4.1 | 60.9 ± 4.8 | 69.2 ± 2.5 |
| Busy background | 24.6 ± 2.5 | 3.2 ± 2.1 | 38.0 ± 5.6 | 60.8 ± 4.3 | 71.4 ± 5.1 | 70.4 ± 8.1 |
| All of these at once | 5.3 ± 2.0 | 3.2 ± 1.2 | 38.2 ± 4.4 | 61.8 ± 3.2 | 68.4 ± 4.2 | 67.0 ± 3.1 |

| Hardest pictures (all at once) | Old sight | PR 11 | Learned from films |
|---|---|---|---|
| All senses, still | 93.4 ± 4.5 | 98.3 ± 0.9 | 99.6 ± 0.7 |
| 6 new objects, still | 5.4 ± 4.4 | 30.4 ± 15.5 | 44.6 ± 10.0 |
| Old objects after the new ones, still | 1.5 ± 1.0 | 36.4 ± 4.6 | 60.3 ± 3.3 |
| All senses, film | – | 99.7 ± 0.5 | 99.8 ± 0.3 |
| 6 new objects, film | – | 54.2 ± 9.8 | 47.9 ± 11.2 |
| Old objects after the new ones, film | – | 66.5 ± 3.6 | 66.1 ± 2.7 |

**Raised on easy pictures.** The last column is the version in PR 12. I did not run the hardest pictures again after that change, because it only affects objects on a plain ground.

| Easy pictures, brains raised on them | Old sight | Learned from films | PR 12 (also centres close-ups) |
|---|---|---|---|
| Close-ups, clear | 82.2 ± 5.5 | 98.0 ± 1.3 | 95.4 ± 2.2 |
| Close-ups, grainy | 12.0 ± 4.6 | 26.7 ± 2.9 | 94.6 ± 2.9 |
| Close-ups, 6 new objects | 62.5 ± 14.2 | 95.4 ± 6.4 | 91.7 ± 7.3 |
| Close-ups, old objects after the new ones | 78.8 ± 6.6 | 97.8 ± 1.1 | 95.5 ± 1.7 |
| Plain ground, still | 76.1 ± 6.1 | 95.2 ± 2.8 | 96.2 ± 2.5 |
| Plain ground, film | – | 94.9 ± 3.2 | 96.2 ± 2.5 |

## 3. The saved brain in the repository, one brain

The first group is the older stress test, with 12 to 28 questions in each part, so one answer is 4 to 8 points.

| Measure | In PR 11 | In PR 12 | With the fixes |
|---|---|---|---|
| Older stress test, overall (out of 100) | 98.5 | 98.4 | 99.4 |
| Three or four objects at once: right object | 100.0% | 100.0% | 100.0% |
| Three or four objects at once: correct description | 100.0% | 100.0% | 100.0% |
| Three or four objects at once: says something false | 0.0% | 0.0% | 0.0% |
| Two qualities at once: right object | 100.0% | 95.0% | 100.0% |
| Two qualities at once: correct description | 100.0% | 95.0% | 100.0% |
| Two qualities at once: says something false | 0.0% | 0.0% | 0.0% |
| Noisy senses: right object | 100.0% | 100.0% | 100.0% |
| Noisy senses: correct description | 100.0% | 100.0% | 100.0% |
| Noisy senses: says something false | 0.0% | 0.0% | 0.0% |
| Same scene in another order: right object | 92.9% | 100.0% | 100.0% |
| Same scene in another order: correct description | 92.9% | 100.0% | 100.0% |
| Same scene in another order: says something false | 0.0% | 0.0% | 0.0% |
| "not": right object | 100.0% | 100.0% | 100.0% |
| "not": correct description | 100.0% | 100.0% | 100.0% |
| "not": says something false | 0.0% | 0.0% | 0.0% |
| Next to, left of, right of: right object | 100.0% | 100.0% | 100.0% |
| Next to, left of, right of: correct description | 100.0% | 100.0% | 100.0% |
| Next to, left of, right of: says something false | 0.0% | 0.0% | 0.0% |
| Follow-up questions: right object | 100.0% | 100.0% | 100.0% |
| Follow-up questions: correct description | 100.0% | 100.0% | 100.0% |
| Follow-up questions: says something false | 0.0% | 0.0% | 0.0% |
| 6 new objects: right object | 100.0% | 95.8% | 95.8% |
| 6 new objects: correct description | 100.0% | 95.8% | 95.8% |
| 6 new objects: says something false | 0.0% | 4.2% | 0.0% |
| Old objects after the new ones: right object | 100.0% | 100.0% | 100.0% |
| Old objects after the new ones: correct description | 95.8% | 100.0% | 100.0% |
| Old objects after the new ones: says something false | 4.2% | 0.0% | 0.0% |
| 80 locked questions: right object | 100.0% | 100.0% | 100.0% |
| 80 locked questions: correct description | 100.0% | 100.0% | 100.0% |
| 80 locked questions: exact wording | 98.8% | 98.8% | 98.8% |
| 80 locked questions: says something false | 0.0% | 0.0% | 0.0% |
| Continual-learning test, new objects: right object | 100.0% | 95.8% | 100.0% |
| Continual-learning test, new objects: correct description | 100.0% | 91.7% | 95.8% |
| Word neurons name it, all senses | 100.0% | 100.0% | 100.0% |
| Word neurons name it, sight | 97.5% | 99.2% | 99.2% |
| Word neurons name it, touch and taste | 95.8% | 94.2% | 94.2% |
| Imagines how it feels from seeing it: how often anything comes to mind | 100.0% | 82.5% | 100.0% |
| Imagines how it tastes from seeing it: how often anything comes to mind | 100.0% | 83.3% | 100.0% |
| Imagines how it sounds from seeing it: how often anything comes to mind | 100.0% | 86.7% | 100.0% |
| Imagined touch from sight, likeness (1 is perfect) | 0.94 | 0.88 | 0.92 |
| Imagined taste from sight, likeness | 0.92 | 0.85 | 0.89 |
| Imagined sound from sight, likeness | 0.94 | 0.91 | 0.93 |
| Imagined picture from the word, likeness | 0.89 | 0.80 | 0.80 |
| Imagined touch from the word, likeness | 0.95 | 0.95 | 0.95 |
| Imagined taste from the word, likeness | 0.92 | 0.93 | 0.93 |
| Imagined sound from the word, likeness | 0.96 | 0.96 | 0.96 |
| Neurons | 3,079 | 3,413 | 3,413 |
| Synapses | 351,510 | 366,918 | 366,918 |
| Neurons active per question, 80 locked questions | 12.0% | 11.3% | 11.3% |
| Two neurons firing at the same instant | never | never | never |

PR 12's saved brain got worse at imagining other senses from sight. The fixes bring something to mind every time again, and most of the likeness.

The imagined picture scores lower only because it is compared with the picture as painted, while this brain remembers things centred and upright. Compared with the centred picture it scores 0.89 to 0.90, as before (4 tuning brains).

In PR 12's stress test, one answer took about 2 ms before and 3 to 5 ms with everything on.

## 4. Tuning brains only, 4 brains

These were used to make choices. "Everything on, early version" is from before curiosity was adjusted.

| Measure | Before | Only learned question words | Everything on, early version |
|---|---|---|---|
| "the red not soft one" | 95.8 ± 2.5 | 92.5 ± 1.7 | 86.8 ± 4.9 |
| Correct description, told before | 98.7 ± 1.2 | 98.7 ± 0.9 | 98.2 ± 1.8 |
| Correct description, never told | 83.2 ± 2.0 | 82.9 ± 1.9 | 83.1 ± 3.6 |
| Right object by sight, plain pictures | 100.0 ± 0.0 | 99.7 ± 0.3 | 95.0 ± 4.0 |
| Right object, very noisy senses | 99.2 ± 0.3 | 99.0 ± 0.6 | 95.2 ± 1.7 |
| Right object by sight, busy films | 4.6 ± 0.5 | 4.6 ± 0.5 | 62.2 ± 7.2 |
| Right object by sight, busy stills | 4.6 ± 0.5 | 4.6 ± 0.5 | 51.3 ± 3.5 |
| New objects after exploring alone, plain pictures | 96.6 ± 2.6 | 97.7 ± 2.7 | 59.6 ± 20.3 |

Learned question words cost little by themselves, so most of the loss on plain pictures comes with the new sight.

## 5. Earlier separate experiments, 8 fresh brains, older versions

**Exploring (PRs 8 and 9)**

| New objects named, invented world | 33 experiences | 66 | 132 |
|---|---|---|---|
| Chooses for itself | 52.8 ± 8.7 | 89.6 ± 3.9 | 96.0 ± 2.9 |
| Random | 10.6 ± 5.0 | 28.0 ± 9.0 | 46.2 ± 13.0 |
| Lesson plan, one sense at a time | 0.0 ± 0.0 | 11.4 ± 8.8 | 80.1 ± 4.8 |
| Lesson plan, one object at a time | 19.5 ± 4.0 | 44.7 ± 11.7 | 83.0 ± 6.5 |
| Random, new objects only | 36.6 ± 8.3 | 71.0 ± 5.2 | 92.4 ± 4.2 |

**Asking (PR 9)**

| Senses | Asks about new objects | Asks about known ones | Then names them | Then describes them |
|---|---|---|---|---|
| Clear | 98.7 ± 1.2 | 0.1 ± 0.2 | 96.5 ± 1.9 | 90.1 ± 6.3 |
| Noisy | 98.7 ± 1.3 | 4.3 ± 1.0 | 90.8 ± 2.3 | 84.8 ± 5.8 |
| Very noisy | 96.0 ± 1.0 | 17.2 ± 3.1 | 79.2 ± 4.2 | 72.8 ± 6.4 |
| Sight only | 86.1 ± 2.1 | 3.6 ± 1.3 | 91.0 ± 3.0 | 84.8 ± 6.0 |

## Where the raw numbers are

In `results/`: `whole_brain_final.json` (section 1, before and PR 12, with every brain), `whole_brain_final_more_memories.json` (section 1, with the fixes), `sight_final.json`, `sight_final_learned.json` and `sight_final_one_look.json` (section 2), `stress_retrained_checkpoint.json`, `gpt_benchmark_report.json` and `benchmark_report.json` (section 3), `exploration_final_big.json` and `asking_final.json` (section 5).
