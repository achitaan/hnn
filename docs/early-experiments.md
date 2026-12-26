# Early language and action experiments

The reports linked here came from earlier branches. They record the model and test items used at the time. A later run with the current brain can give different scores. The standalone experiments below do not change how `gpt-talk --every-skill` handles a conversation.

## Grounding and the shared language test

[PR 21](https://github.com/achitaan/hnn/pull/21) revised the sensory thresholds to distinguish events such as shrinking and disappearing. It also taught the brain again when it mixed up two verbs. Commit `fb8c624` brought those changes into the joined brain. The final report arrived later in `33f04a6`.

* [Grounding](../results/grounding_fourth_final.json) keeps that report's `grounding_final.json` under a separate name. It reuses the questions from the [first report](../results/grounding_final.json). On eight seeds, accuracy on new combinations went from 94.0% to 94.7%, and accuracy on reworded questions went from 90.3% to 92.0%.
* [Conversation](../results/grounded_talk_fourth_final.json) compares the third and fourth versions on the same set of fresh questions. Overall accuracy rose from 88.7% to 90.5% across 30 kinds of questions. Identifying who acted in a reported event fell from 47.4% to 40.2%. Without hearing the question, the fourth version scored 15.8%.

The [usage log](../results/language_test_final_uses.jsonl) includes six historical measurements recovered from two branches. Four came from `results/language_test_final_uses_verbs.jsonl` in [PR 20](https://github.com/achitaan/hnn/pull/20) (`6d01df4`). They cover a baseline and three runs with the event listener on the earlier test (`d9a4f790384e`). Two came from [PR 23](https://github.com/achitaan/hnn/pull/23) (`a5b97fc`). They record the second and third tests of the grounded talker on the later items (`9a7cdd955153`). Topic scores informed further work on each branch. Treat these as repeated uses. The [test guide](../neurogenesis/language_test/README.md) explains which items to use for development.
