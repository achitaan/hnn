# How brains learn language, and what that means for the hnn brain

24 December 2026. A literature review, not an experiment: nothing here was run on the brain. The repo was read at commit `6c58ca8` (PR 14, on top of PR 12).

## The short answer

1. **Keep tying words to things sensed and done.** It is the best supported idea here, and the closest published brain-like model learns this way too.
2. **The biggest gap is learning what kind of word a word is, and what a sentence means, without labels.** Today the lessons state both.
3. **Let the brain learn from words around words.** The contexts "the _ is" or "i _ the" say a lot about an unknown word. This is cheap, local, and aimed at the weakest score: using a newly explained word (47%).
4. **Do not count on a spiking brain with local learning becoming a general language model.** None of the sources read here shows that. The spiking language models that write open text were trained with backpropagation, which this repo forbids.
5. **Do not spend much on ordering lessons from easy to hard.** It is popular and has mostly disappointed. Changing what is learned, or how, has helped more.

This is a hobby project, not language-model research, so the ideas below are small and need no book reading or big text collections. The first experiment to run is number 1 in the list below: learn word kinds from their neighbours, and test whether that improves the use of new words.

## Where the brain stands

| Part | What it does now | What is missing |
|---|---|---|
| Word meaning | Links words to objects, 28 qualities, places, relations and acts, from pointing or one explanation | Words outside that fixed list of meanings |
| Understanding sentences | Two spiking circuits learn from 530 sentence forms: 90.7% of turns right in unheard wordings | Each lesson states what the sentence wants and what each word does |
| New words | An unusual explanation is understood 70.0% of the time, and the word is then used rightly 47.2% | Transfer: both reached 100% on the practice wordings |
| Speaking | Picks each word from the kind of sentence, the position in it, and the word just before | No memory of earlier words, no phrases inside phrases, no agreement |
| Kinds of words | Nouns and qualities are looked up in lists when speaking | Discovering the kinds from use |

Figures are from PR 14 and `AGENTS.md`. The speaking row comes from `_learn_sentence` and `_speak` in `spiking_transformer.py`.

## What children do

**Words are tied to the world early.** Infants of 6 to 9 months already look towards the right picture for common food and body words, though the effect is small [1]. At 12 and 14 months they can learn six new word and shape pairs in under four minutes, although every single scene is ambiguous [2].
*For this brain:* learning from pointing fits. A harder and more natural version drops the pointing.

**How they resolve ambiguity is disputed.** One view is that they add up evidence over many scenes. In a study of adults, people instead kept one guess and dropped it when it failed; after a wrong guess they were at chance on the next trial [3].
*For this brain:* both can be built, so compare them. The current rule adds up evidence over all candidate meanings.

**One hearing is not lasting knowledge.** Two-year-olds pick the right object for a new name very well, but remember little five minutes later unless the object is also named directly [4].
*For this brain:* test a new word after a delay and after other lessons, not only at once.

**Sentences start from particular words.** Early speech is built around specific words and phrases. In one study, 92% of the first multi-word utterances came from each child's first 25 patterns. New nouns are used freely at 22 months, but most children under three do not use a new verb in a full "who does what to whom" sentence [5].
*For this brain:* let it store whole phrases first, then open slots in them. Expect nouns to generalise before verbs.

**Neighbouring words reveal kinds of words.** In English speech to children, the 45 most common frames (such as "you _ it") group words into kinds with 91 to 98% accuracy. Each frame covers little, so frames must be merged [6]. In German it works clearly worse [7].
*For this brain:* a good first cue for English, but not a complete answer.

**Rules survive a limited number of exceptions.** The Tolerance Principle says a rule over N words holds with at most N / ln N exceptions, so about 4 for 9 words and 21 for 100. In a small experiment, children extended a plural ending 92% of the time with 4 exceptions out of 9, and 17% with 6. Adults did not switch like this [8]. There were only 15 children.
*For this brain:* a clear, testable prediction for word endings.

**Meaning and structure can be learned together.** A model given each utterance with its possible meanings learned English word order from 5,320 utterances, hearing each once. It survived up to 12 wrong candidate meanings, but on a smaller Hebrew set it failed with 2 [9].
*For this brain:* the strongest evidence that labels for each word are unnecessary. It is a statistical grammar, not a neural model.

**Time and people matter.** New words began to compete with similar known words only a day after learning. The authors point to sleep but did not test it directly [10]. Nine-month-olds learned better from video with another baby present [11].
*For this brain:* sleep is worth testing on *words*, with a waiting control. Earlier sleep replay of imagined objects made naming worse here, so the literature does not promise a gain.

## Spiking and brain-like models of language

**Closest match: assemblies of neurons.** Mitropolsky and Papadimitriou's model uses simple Hebbian learning, inhibition and no backpropagation. From sentences paired with scenes it learns concrete nouns, verbs, and then word order, and it can produce new sentences [12, 13]. The points that matter here:

- It needs roughly 10 to 20 sentences per word, growing in a straight line with vocabulary. One-to-one teaching cut that by over 40% early on.
- Nouns and verbs separate because nouns come with sights and verbs with actions, in different areas.
- Word order is learned by who acts and who is acted on, not by position in the sentence.
- Some word orders fail unless enough sentences have an object.
- It has no adjectives, little words or abstract words. Phrases inside phrases are a proposal, not a result.

This brain already goes further on qualities, conversation and noisy senses. The model is ahead in learning noun against verb, and roles, without labels.

**Spiking language models are not evidence for local learning.** SpikeGPT (46 and 216 million parameters) is trained with backpropagation through an approximate gradient. On a standard text test it was somewhat behind an ordinary transformer of similar size (1.26 against 1.14 bits per character), and its energy saving is calculated, not measured on a chip [14]. NeuronSpark (0.9 billion) also uses gradients and reports no standard benchmarks. It got 0 of 8 arithmetic questions right [15].
*For this brain:* spikes are not the obstacle. Learning useful inner representations with local rules is.

**Storing sequences by simple association is possible.** An older spiking memory stores sequences in one shot with a local rule and recalls them by similarity [16]. This suits exact phrases and episodes. It has not been shown to give grammar.

## Small models that learn from little text

This section is only here for its lessons on what helps and what does not. Nothing in it is a plan to train on text.

**BabyLM** trains models on 10 or 100 million words, about what a child hears. Three yearly rounds agree on a good deal:

| Idea | Result |
|---|---|
| New architectures and training goals | Best results in all three rounds [17, 18, 19] |
| Easy-to-hard lessons | Very popular, largely unsuccessful in round 1 [17]; estimated effect negative but not quite significant in round 2 [18]; again not among the winners in round 3 [19] |
| Building in linguistic knowledge | Significantly negative in round 2 [18] |
| Adding pictures | No entry beat the baselines in round 2 [18]; still hard to train in round 3 [19] |
| Learning with a teacher model | Good models, and better than the baselines, but below the ordinary track [19] |

The best round 2 model came within 2.5 points of people on grammar judgements, but the best score on basic world knowledge was only 58.4%, with most near chance [18]. That is where a brain with senses could do better.

These models use backpropagation and at least 10 million words, so their scores are no target for this brain. What carries over is which *kinds* of change paid off.

**One child's experience goes a long way for nouns.** A model trained on 61 hours of head-camera video (37,500 utterances) chose the right picture out of four 61.6% of the time, where chance is 25%. On new-looking examples it fell to 34.7%. It learned from still frames, so verbs were a known weakness [20].

**"Starting small" is contested.** Rohde and Plaut found that simple recurrent networks learned language-like sentences without simplified input, and that simplifying could hurt [21].
*For this brain:* one local finding points the other way. Mixing all sentence kinds from the start left it near chance, while describing words first worked. So keep that one step, which gives the network something to build on, and do not add finer ones without a control.

## What suits this brain, and what does not

| Idea | Verdict | Why |
|---|---|---|
| Kinds of words from neighbouring words | **Do first** | Local counting; strong evidence in English |
| Scenes with several possible meanings, no labels | **Do** | Strong evidence; removes the biggest crutch |
| Roles: who acts, who is acted on | **Do** | Shown in the closest brain-like model |
| Phrases first, then slots | **Do** | How children start; the brain already has slots |
| Rule for exceptions in word endings | **Do, small** | Sharp prediction, cheap to test |
| Asking and being corrected | **Do** | The brain already asks. The evidence read here is indirect |
| Sleep for new words | **Test with a control** | Fits people, but replay has failed here |
| Reading books or bulk text | **Leave out** | Not a goal of this project, and text alone cannot tie words to things |
| Easy-to-hard lesson plans | **Skip** | Mostly failed elsewhere |
| Copying a spiking transformer | **Skip** | Needs backpropagation, which the repo rules out |
| Open-ended writing from local learning | **Skip for now** | No working example among the sources read |

For wide knowledge, tools are the better route to "small but strong". The notebook already took naming of 100 invented objects from 5.8% to 99.2%. Language then has a narrower job: understand the question, know when to look something up, and say the answer.

## The most promising experiments, in order

Each compares with the present brain on the 8 final seeds, in wordings written beforehand. PR 14's final wordings are used up, so a new set is needed. Thresholds are proposals.

**1. Learn kinds of words from their neighbours.**
Give each word a trace of the words before and after it, and let words with similar traces share one "kind" cell. Merge overlapping frames.
- *Test:* sort words never labelled into noun, verb and quality. Then feed the kind to the listener when a word is new.
- *Compare with:* counting frames in plain code, and shuffled sentences.
- *Worth keeping if:* use of a just-explained word rises from 47% to over 60%.
- *Stop if:* the spiking version is far below plain counting.

**2. Learn sentence meaning without labels.**
Give a sentence with a scene and 2, 4 or 8 possible meanings, one of them right. Nobody says which.
- *Compare:* adding up evidence against keeping one guess and checking it.
- *Worth keeping if:* it reaches within 10 points of the labelled lessons with 4 candidates.

**3. Learn who does what to whom.**
Add cells for doer, deed and receiver, set by watched events ("the dog pushes the ball"). Learn the order in which they are spoken.
- *Test:* reversed pairs ("the ball pushes the dog"), new nouns, and new verbs, reported separately.
- *Control:* a made-up language with another word order. If only English order works, it is built in, not learned.

**4. Guess a new verb from its sentence.**
"The dog blicks the ball" and "the dog blicks" suggest different kinds of event. Show two events and ask which one is meant. Needs 3.
- *Worth keeping if:* clearly above 50% on verbs never seen, with the scene alone giving no clue.

**5. Speak from phrases with slots, with longer memory.**
Store whole phrases, open a slot where words vary, and let the choice of a word depend on the phrase as well as the last word.
- *Test:* agreement across a gap ("the dogs near the ball *are*") against the present speech, which only sees the last word.

**6. When does an ending become a rule?**
Teach a made-up plural with 9 nouns and 2 to 6 exceptions, then ask for new nouns.
- *Prediction:* a jump between 4 and 5 exceptions. A smooth slope would mean the brain copies frequency, as the adults did.

**7. Do new words last?**
Test new words at once, after 50 other lessons, and after sleep or equal quiet time.
- *Worth keeping if:* sleep beats quiet time without harming old names.

Experiments 1 to 3 matter most. If they work, the brain learns structure from use, not from labels.

### What became of them

| Experiment | Outcome (scores in section 6 of `AGENTS.md`) |
|---|---|
| 1. Kinds of words | PR 24: 87.0% agree with linguists; in talk, worth it only for words heard often and used clearly alike |
| 2. Meaning without labels | PR 28: works from real speech with made-up scenes, much weaker on real ones |
| 3. Who does what to whom | PRs 20 and 35: 96.9% in talk; word order 72.2% on the grammar part of the language test |
| 4. Verbs from sentences | PR 20: speeds learning up more than it improves it |
| 5. Phrases with slots | PRs 25 and 52 |
| 6. Word endings | PR 19: exceptions and rule both learned, without the dip described for children |
| 7. Sleep for new words | PR 29: new words do not fade, so sleep adds nothing there; it saves kinds of sentences |

## Testing it fairly

- **Always include a plain counting baseline**, such as word pairs or frames counted in ordinary code. Without it, "the brain learned grammar" may only mean "the sentences were easy".
- **Hold out words, combinations and wordings separately.** Practice wordings overstated scores here by 7 to 8 points.
- **Shuffle word order as a control.** If the score survives, the brain is not using structure.
- **Report how many sentences each word needed.** The assembly model gives a yardstick: 10 to 20.
- **Say what was given**, such as word boundaries, lists of nouns, or labels.

## How far to trust this

- Studies of children are mostly small and mostly in English.
- I read most sources through automated page summaries, not line by line, so check a figure against the paper before quoting it elsewhere. For [21] I saw only a summary of the abstract, and for [17] and [4] only the abstracts.
- The brain-model section is narrow. I did not get to large brain-constrained word-learning networks, reservoir models of sentence understanding, or newer local learning rules for recurrent spiking networks. "No working example" means none in the sources listed here.
- "Suits this brain" is my judgement from reading the code. Only the experiments can settle it.

## Sources

1. Bergelson and Swingley 2012, [infants of 6 to 9 months know common nouns](https://pmc.ncbi.nlm.nih.gov/articles/PMC3295309)
2. Smith and Yu 2008, [infants learn words across ambiguous scenes](https://pmc.ncbi.nlm.nih.gov/articles/PMC2271000)
3. Trueswell and others 2013, [propose but verify](https://pmc.ncbi.nlm.nih.gov/articles/PMC3529979)
4. Horst and Samuelson 2008, [fast mapping but poor retention](https://research-portal.uea.ac.uk/en/publications/fast-mapping-but-poor-retention-by-24-month-old-infants/)
5. Tomasello 2000, [item-based early syntax](https://archive.illc.uva.nl/LaCo/CLAS/clc13/papers/tomasello00tics.pdf)
6. Mintz 2003, [frequent frames](https://www.ling.upenn.edu/courses/ling5700/Mintz2003.pdf)
7. Stumper and others 2011, [frequent frames in German](https://sites.socsci.uci.edu/~lpearl/courses/readings/StumperEtAl2011_FFsGerman.pdf)
8. Schuler, Yang and Newport 2016, [testing the Tolerance Principle](https://www.ling.upenn.edu/courses/ling5700/Schuler2016.pdf)
9. 2024 preprint, [a language-agnostic model of child language acquisition](https://arxiv.org/html/2408.12254v1), re-implementing Abend and others 2017
10. Davis, Di Betta, Macdonald and Gaskell 2009, [learning and consolidation of novel spoken words](https://pmc.ncbi.nlm.nih.gov/articles/PMC2832742)
11. Lytle, Garcia-Sierra and Kuhl 2018, [infants learn better from video with a peer](https://pmc.ncbi.nlm.nih.gov/articles/PMC6176610)
12. Mitropolsky and Papadimitriou 2023, [a biologically plausible language organ](https://arxiv.org/abs/2306.15364)
13. 2025 preprint, [simulated language acquisition](https://arxiv.org/html/2507.11788v1)
14. SpikeGPT, 2023, [paper](https://arxiv.org/html/2302.13939v5)
15. NeuronSpark, 2026, [paper](https://arxiv.org/html/2603.16148v1)
16. Bose 2026, [spiking sequence machines and transformers](https://arxiv.org/pdf/2605.00662)
17. BabyLM round 1, [findings](https://arxiv.org/abs/2504.08165v1)
18. BabyLM round 2, [findings](https://arxiv.org/html/2412.05149v1)
19. BabyLM round 3, [findings](https://aclanthology.org/2025.babylm-main.28)
20. Vong and others 2024, [language through the eyes and ears of one child](https://gwern.net/doc/ai/nn/cnn/2024-vong.pdf)
21. Rohde and Plaut 1999, [how important is starting small](https://www.cnbc.cmu.edu/~plaut/papers/abstracts/RohdePlaut99Cog.startingSmall.html)
