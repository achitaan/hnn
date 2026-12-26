# Early language and action experiments

The reports linked here came from earlier branches. They record the model and test items used at the time. A later run with the current brain can give different scores. The standalone experiments below do not change how `gpt-talk --every-skill` handles a conversation.

## Grounding and the shared language test

[PR 21](https://github.com/achitaan/hnn/pull/21) revised the sensory thresholds to distinguish events such as shrinking and disappearing. It also taught the brain again when it mixed up two verbs. Commit `fb8c624` brought those changes into the joined brain. The final report arrived later in `33f04a6`.

* [Grounding](../results/grounding_fourth_final.json) keeps that report's `grounding_final.json` under a separate name. It reuses the questions from the [first report](../results/grounding_final.json). On eight seeds, accuracy on new combinations went from 94.0% to 94.7%, and accuracy on reworded questions went from 90.3% to 92.0%.
* [Conversation](../results/grounded_talk_fourth_final.json) compares the third and fourth versions on the same set of fresh questions. Overall accuracy rose from 88.7% to 90.5% across 30 kinds of questions. Identifying who acted in a reported event fell from 47.4% to 40.2%. Without hearing the question, the fourth version scored 15.8%.

The [usage log](../results/language_test_final_uses.jsonl) includes six historical measurements recovered from two branches. Four came from `results/language_test_final_uses_verbs.jsonl` in [PR 20](https://github.com/achitaan/hnn/pull/20) (`6d01df4`). They cover a baseline and three runs with the event listener on the earlier test (`d9a4f790384e`). Two came from [PR 23](https://github.com/achitaan/hnn/pull/23) (`a5b97fc`). They record the second and third tests of the grounded talker on the later items (`9a7cdd955153`). Topic scores informed further work on each branch. Treat these as repeated uses. The [test guide](../neurogenesis/language_test/README.md) explains which items to use for development.

## Acting on an invented verb

[PR 20](https://github.com/achitaan/hnn/pull/20) also included a second experiment. In the six-room home, a [person](../neurogenesis/world/home_people.py) does three things and describes one using a new verb. The [Doer](../neurogenesis/brain/doing.py) then gets a command such as “gorp the lemon” on a new day. It has 40 actions. The brain learns which event the verb describes and how its own actions change the world. A hand-written rule treats the observed change as a goal and uses the same vocabulary of effects for the other person and the brain.

The [original report](../results/doing_final.json) used eight independently trained brains and eight verbs. With one demonstration per verb, success was 40.9% with the whole sentence and 45.1% with names alone. After ten demonstrations the scores were 77.3% and 65.9%. With the correct goal supplied, success was 85.9%. These scores used the earlier `Actor`. The recovered code comes from the final files at `6d01df4` and uses the hand-written verb table already on the main branch.

To run the current [benchmark](../neurogenesis/benchmarks/doing_benchmark.py) on development seeds 1–4, use

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -m neurogenesis.benchmarks.doing_benchmark --workers 1 --out /tmp/doing-dev.json
```

The separate event-listener experiment used different question sets in each report. In order, the [first](../results/events_final_fewer_wordings.json), [second](../results/events_final_before_reminding.json), [third](../results/events_final_fewer_questions.json) and [fourth](../results/events_final.json) measured 54.6%, 67.7%, 96.3% and 96.9% across all questions. The first three sets became development material.
