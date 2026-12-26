# PR 34: the brain with learned "not" and "next to" against a transformer

These are historical results. The optional comparison code now retains every training target in dense batches and gives the answer conditions independent copies of the same random state. See the [development checks](../integration.md#comparing-with-an-ordinary-transformer) before comparing a new run with these figures.

## Brain against transformer

| Mean of 8 fresh seeds, % | Brain | Transformer |
|---|---|---|
| Never told: describes correctly | **85.5** | 51.7 |
| Never told: says something false (lower is better) | **9.2** | 34.9 |
| Told before: describes correctly | **99.3** | 88.7 |
| One answer about each of 6 new objects: names them | **93.0** | 80.3 |
| One answer: describes them | **87.9** | 58.3 |
| Still names old objects afterwards | **99.7** | 94.9 |
| Right object: clear senses | **99.9** | 96.2 |
| Right object: noisy senses | **99.8** | 95.8 |
| Right object: very noisy senses | **96.5** | 93.4 |
| Describes correctly: noisy senses | **98.6** | 87.6 |
| Describes correctly: very noisy senses | 88.5 | 85.4 (no clear difference) |
| Right object: noisy, one sense missing | **98.8** | 90.4 |
| Right object: sight alone, plain pictures | **99.3** | 84.4 |
| Right object: sight alone, busy films | **67.1** | 23.3 |
| Mentions that a familiar object is oddly hot or cold | **100.0** | 4.2 |
| One describing word ("the hot one") | 98.5 | 99.2 (no clear difference) |
| Two describing words | **96.5** | 69.5 |
| What to do ("bite", "listen to") | 99.4 | **99.9** |
| "not" ("the one that is not hot") | **97.1** | 51.8 |
| "the red not soft one" | **93.6** | 36.9 |
| Next to, left of, right of | **96.5** | 64.2 |
| "the other one" | **99.4** | 52.5 |
| In no lesson: "next to the one that is not hot" | **98.8** | 37.7 |
| In no lesson: "left of the one that is not hot" | **98.0** | 43.1 |
| In no lesson: "next to the red not soft one" | **96.8** | 39.5 |
| In no lesson: "left of the red not soft one" | **94.7** | 42.1 |
| In no lesson: "left of the one left of the hot one" | **97.9** | 52.3 |

Bold is the better one. "No clear difference" means the gap across the 8 seeds is within what chance would explain. The main transformer condition mixes new targets with old lessons. The historical `only_new` condition kept 12.8% of the old names. It also used fewer updates at a lower learning rate, and could still see familiar objects as distractors. That comparison cannot isolate rehearsal.

## Learning "not" and "next to" from lessons
Until now the brain learned which word means "not" or "next to", but what those do was a fixed list. Now a word that describes nothing learns its effect from sentences said while someone points at the meant object.

| Right object on fresh pairs, mean of 8 fresh seeds, % | Built in | Learned |
|---|---|---|
| "not" | 96.4 | 97.1 |
| "the red not soft one" | 89.5 | 93.6 |
| Next to, left of, right of | 95.1 | 96.5 |
| Invented words for two places over, after 300 lessons | 13.7 | 97.0 |
| In no lesson: "next to the one that is not hot" | 87.4 | 98.8 |
| In no lesson: "left of the one left of the hot one" | 2.5 | 97.9 |

- **It really comes from the lessons.** Before any lesson with whole sentences, the learned brain gets 1 to 8% on "not", "next to" and "the other one".
- **It learns places more slowly than the first version did.** "Next to", "left of" and "right of" are at 27.8% after 70 lessons (94.2% in the first version), 60.2% after 210 and 95.0% after 700. The full 3,000 are used.
- **Still built in:** a word acts on what is described after it, an effect is a strengthening, a weakening or a step to the side, effects apply in turn, and qualities add up. The rule is local but computed, not done by spiking neurons.
- **It took three versions.** The first could not combine two such words. The second took the filler word "one" to mean "not". All choices were made on tuning seeds, but the final seeds were looked at after each version, so these figures may be slightly flattering.
- **Every other skill:** none got worse by more than chance, compared with the same brain using the list. Never-told descriptions stay level (85.3% to 85.5%). New objects described after one answer rise from 85.0% to 87.9%, since that also depends on picking the right object.

## Trying learned effects
The saved brain in `checkpoints/` uses the built-in list, and so does `gpt-train --everything`. Add `--learned-operations` to learn the effects from pointing. This changes the route for "next to". The original comparison did not measure the brain with every skill. See [the integration experiments](../integration.md#learning-what-words-do) for the current protocol.

## What the comparison does and does not show
- **It is not a clean win for the design.** Some of the brain is still written by hand: that such effects exist and apply in turn, how it finds objects in a picture, and how it compares sensations with memories. The transformer had to learn all of that from the lessons.
- **One hand-written part explains little.** The brain is built knowing which qualities go with which act. Giving the transformer the same hint only moves never-told descriptions from 51.7% to 53.4%.
- **It is one small transformer on few lessons.** A larger or pretrained one was not tried, and it was not taught the invented words.

## How the transformer was tuned
Settings were chosen on tuning seeds 1 to 3. A first version ran on 4 final seeds before I noticed that never-told descriptions had not been tuned, so I stopped it, tuned on the tuning seeds and ran all 8 again. On those 4 seeds the first version described better than the final one: 95.1% told, 58.5% never told, and 89.6% with very noisy senses, where it beat the brain's 86.5%. It kept fewer old names (86.1%). Its results are in `results/ordinary_transformer_first_version.json`.

## The first version of learned "not" and "next to"
It was made on an older brain, and could combine two such words only after a fix. With the fix, after 300 lessons, it got invented words for two places over 96.1% right and "left of the one left of the hot one" 96.3% (4.8% with the built-in list). Learning was less steady: after 70 lessons "not" stood at 73.6%, with large differences between brains. A version that added the effects of two words up got only 5.3% on "next to the one that is not hot"; applying them in turn, from the last word to the first, is what works.
