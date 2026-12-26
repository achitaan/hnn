# What did the new direction words change?

When a teacher says “blick” while pointing two places to the right, several other words are present every time. A learner can improve on this task by changing what it does with those other words. Ask the original questions again to find out what changed.

The [four development runs](../results/directions_familiar_dev.json) use the fixed word rules at `2257606`, with the saved random streams and calibration. Each seed starts from the speech model before skill training. A copy learns from 300 pointing lessons, then takes the [balanced test](integration.md#can-a-direction-alone-give-away-the-answer). A separate copy gets those lessons with every previously heard word held fixed.

The usual rule protects words that already evoke a meaning. A previously heard word such as “the” can still lack a meaning and change during the lessons. In the second copy only “wug” and “blick” are eligible to change. Holding more words fixed also changes the number of random draws. To isolate the effect of one word, the checks below change its weights **after** training.

## Which familiar questions changed?

| Development seed | Direct before | Direct after | Direct with familiar words fixed | Familiar word that acquired the meaning “other” |
|---|---:|---:|---:|---|
| 1 | 762/848 | 762/848 | 762/848 | None |
| 2 | 552/624 | 23/624 | 552/624 | “i” |
| 3 | 652/784 | 42/784 | 652/784 | “the” |
| 4 | 700/768 | 700/768 | 700/768 | “how”, absent from these questions |

The first two columns use the same model before and after the usual lessons. Across four seeds, 1,196 right answers became wrong and 57 wrong answers became right. Holding all familiar words fixed preserved every original choice on all 3,024 direct and 3,024 repeated English questions. The scores measure which object the model selected. They give no credit for the wording of the reply.

## Did one word account for the difference?

Yes, for these two seeds and these questions. A direct question begins with “i touch the”. The [fixed parser](../neurogenesis/transformer/spiking_transformer.py) keeps the first relation evoked by the words it hears. “Other” directs attention away from the reference. The 300 lessons used “i” 239 times on seed 2, and “the” 600 times on seed 3.

1. After training, copy back just the weights from the affected word to the possible meanings. Use the rows of `HEARD_WORD->MEANING` whose presynaptic index equals the start of `HEARD_WORD` plus `model.heard_words[word]`. First check that both networks have the same connections and the same index for this word.
2. In the opposite direction, copy just those trained weights into the model that never received the 300 lessons.
3. Leave the weights alone and change the questions instead. On seed 2 replace “i touch” with “she touches”. On seed 3 remove “the” from the direct questions.

The first intervention recovered every original choice on direct and two-step English questions, including wrong choices. The second reproduced every choice after training. With the wording change, both models made the same choices on all 624 direct questions for seed 2 and all 784 for seed 3. The affected words were selected after inspecting these runs. The checks explain these particular failures.

## Did fixing the familiar words help?

It protected earlier answers. It also cost the fixed-rule model some apparent gains. Rates average the four seeds equally. The paired 95% intervals use the four seed differences. Only two seeds changed on these questions, so the intervals are wide.

| Question | Usual lessons | Familiar words held fixed | Difference in points, held minus usual |
|---|---:|---:|---:|
| Direct | 47.51% | 88.16% | +40.65 (−34.17 to +115.46) |
| Repeated English direction | 24.91% | 10.42% | −14.49 (−44.09 to +15.11) |
| Invented direction | 19.40% | 6.54% | −12.86 (−40.24 to +14.53) |

The fixed vocabulary of relations has no way to express a two-place move as a single word. “Wug” evoked the first position in all four runs. “Blick” evoked the last position on three seeds and the third position on one. Neither version answered any complete group of four invented-word questions correctly. The usual training rule remains unchanged.

## What if the brain learns what each word does?

A [second test](../results/directions_transfer_dev.json) used both sets of four base checkpoints, with and without learned word operations. After the usual lessons, the models with learned operations did well on the new directions. Repeating an English direction twice became much harder. Here are the correct choices on each seed. Every test in a row uses the same number of questions.

| Seed | Questions | Direct, before → after | Twice in English, before → after | Invented, after | Keep only new effects | Hide the two words |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 848 | 762 → 748 | 788 → 10 | 780 | 690 | 48 |
| 2 | 624 | 564 → 515 | 579 → 34 | 572 | 580 | 280 |
| 3 | 784 | 664 → 157 | 708 → 40 | 699 | 442 | 228 |
| 4 | 768 | 710 → 231 | 728 → 8 | 710 | 420 | 602 |

Across seeds, the mean score on repeated English directions fell from 92.70% to 3.19%, a change of −89.51 points (paired 95% interval −95.76 to −83.26). Of the 3,024 choices, 2,773 went from correct to incorrect and 62 improved. The direct score fell from 89.35% to 55.21%. Each seed gets equal weight in the percentages. Counts refer to individual trials.

The last two columns test the **same learned effects after training** with one intervention at a time.

- Start from a copy of the original model and copy just `operations.weights["wug"]` and `operations.weights["blick"]` from the trained model. This leaves the other words as they were before the lessons. Accuracy was 71.35%, against 91.31% when keeping every update.
- Use the trained model and replace both invented words with the same unfamiliar string, “zayvex”, in the questions. This removes the direction cue but leaves the reference object in the question. The score was 39.50% on average and 78.39% on seed 4. The reference alone still narrows the choice.

As a control, with fixed word rules the invented-word score fell from 19.40% to 18.89% when the two words were hidden. Replacing the two weights after learning cannot tell us how the learner would have adapted if its familiar word effects had stayed fixed during the lessons. The [distance test](integration.md#can-the-same-word-switch-from-one-step-to-two) also asks whether new words can select different distances from the very same reference.

## Reproduce the comparison

Use the `minds` directory from [the mixed-skill commands](integration.md#comparing-the-same-minds-across-skills). The script reads the fixed-rule base checkpoints only. The printed rates are for direct questions and repeated directions in English, followed by invented directions after the lessons.

```bash
python - "$minds" <<'PY'
import copy
import sys
from pathlib import Path

import numpy as np

from neurogenesis.transformer import direction_benchmark as directions
from neurogenesis.transformer.episodes import build_reasoning_datasets
from neurogenesis.transformer.operations_benchmark import INVENTED, teach_invented
from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer
from neurogenesis.transformer.word_learning import build_word_lessons

for seed in (1, 2, 3, 4):
    path = Path(sys.argv[1]) / str(seed) / "together.npz"
    base = SpikingCorticalTransformer.load_checkpoint(path)
    assert base.operations is None
    lessons = build_word_lessons(
        build_reasoning_datasets(seed=seed)["train"], 300, seed + 2,
        kinds=("relation",), relation_phrases=INVENTED,
    )
    usual = teach_invented(base, lessons)
    held = copy.deepcopy(base)
    familiar = frozenset(held.heard_words)
    rates = np.geomspace(held.WORD_LR, held.WORD_LR_END, len(lessons))
    for lesson, rate in zip(lessons, rates, strict=True):
        ties = held.learn_words(lesson, rate, familiar)
        assert ties == 0
    scenes = directions.scenes(seed)
    words = ["i", "the", "how", "blick", "wug"]
    for name, model in (("before", base), ("after", usual), ("held", held)):
        assert model.cortex.verify_dales_law() and model.sensory_brain.net.verify_dales_law()
        kinds = ["direct", "twice"] if model is base else ["direct", "twice", "invented"]
        scores = [directions.score(directions.ask(model), scenes, k)["accuracy"] for k in kinds]
        print(seed, name, model.hear(words), scores)
PY
```
