# A shared test of real language

One test that every line of work on language can take, so that their results can be compared. It
asks four things of a model, in real English:

| Section | What is asked | Where the items come from |
|---|---|---|
| **Vocabulary** | Which thing is "sour"? What does a word mean that was explained a moment ago? Which of "you wear a shoe" and "you wear an ear" is right? | The brain's world, and common words of early childhood |
| **Grammar** | Which of two sentences is English? "the bell is loud" or "the loud is bell"? | The brain's world, plus published pairs from Zorro and BLiMP in words that children hear |
| **Understanding** | Questions about a scene with one right answer: "not", "and", "the one that is ...", "it", who does what to whom, what was just said to have changed, how many | The brain's world |
| **Speaking** | Describe a thing, say how it feels or tastes, answer yes or no, name the one that is meant, in its own words | The brain's world |

There are 102 topics. A section's score is the mean over its sources (world, real words, Zorro,
BLiMP) of the mean over each source's topics, and the overall score is the mean of the four
sections. Chance is 50% for sentence pairs, 33 to 50% for questions, and about 1% for speaking.

## Taking it

```bash
python3 -m neurogenesis.language_test.run pr14                 # practice items, tuning seeds 1-4
python3 -m neurogenesis.language_test.run chance trigram transformer
python3 -m neurogenesis.language_test.run pr14 --final --note "finished: plural endings"
```

To test something new, write a `Model` (see `models.py`) and hand a function that makes one to
`take_test`:

```python
from neurogenesis.language_test.models import Model
from neurogenesis.language_test.run import take_test

class Mine(Model):
    name = "mine"
    def judge(self, sentences):               # how acceptable each sentence is; leave out if it cannot say
        ...
    def reply(self, scene, context, text):    # what it says back, as words separated by spaces
        ...

print(take_test(lambda seed: Mine(seed), seeds=(1, 2, 3, 4))["sections"])
```

The scene (`item.scene`, a few of the 24 things) is seen, not told: show it to your model in
whatever way it perceives things. `context` and `text` are sentences it hears. A model that answers
in words is taken to choose the one option it mentions; a model may instead define `choose` and rank
the options. A model without `judge` gets 50% on sentence pairs, and the result says so.

## Practice and final

- **Practice items** (`items.dev_items()`, 2,627 of them) are for tuning. Look at them, break them
  down by topic, do what helps.
- **Final items** (5,152) are in `data/final.lock`, scrambled. They were made by the same code from
  wordings, words and a seed that are in no file, and their Zorro and BLiMP pairs share no good
  sentence with the practice ones. `run --final` reports scores per topic, never an item or a reply,
  and writes each use to `results/language_test_final_uses.jsonl`.
- Take the final test **once, to report a finished change**, on the final seeds, and commit the line
  it adds to the list of uses together with your result. Never choose
  between versions with it, and never open the lock to look. If it has been used for tuning after
  all, write new wordings, seal them with `lock.seal`, and do not commit the wordings.

## What a model may learn from

- Anything it senses in its world, and any real text or speech that is not a test of grammar.
  `baselines.child_directed_speech()` fetches about 5 million words said to children (AO-CHILDES).
- `lessons.world_text(n, seed)`: a textbook of the brain's world in plain English, with questions
  and answers. Its wordings are in neither test.
- **Never** the wordings in `items.py`, the pairs in `data/`, or anything from Zorro or BLiMP.
- Say what it learned from when you report a score. A model that read `world_text` has been told
  facts that a model with senses has to find out.

## Results

Final items, taken once by each. The brains are the mean of the 8 final seeds; chance is 8 runs;
there are two transformers and one trigram model. (50) means the model has no way to say which of
two sentences is better, so those count as guessed. Files: `results/language_test_final_*.json`.

| | Chance | Trigram | Small transformer | PR 12 brain | PR 14 brain |
|---|---|---|---|---|---|
| **Overall** | 36.4 | 47.4 | 74.6 | 50.8 | 69.6 |
| Vocabulary | 50.5 | 64.3 | 78.6 | 65.0 | 73.7 |
| &nbsp;&nbsp;in its world | 49.8 | 55.8 | 90.4 | 80.1 | 97.4 |
| &nbsp;&nbsp;common real words | 51.3 | 72.9 | 66.8 | (50) | (50) |
| Grammar | 49.4 | 73.0 | 71.7 | (50) | (50) |
| &nbsp;&nbsp;in its world | 48.4 | 91.7 | 94.8 | (50) | (50) |
| &nbsp;&nbsp;Zorro | 49.7 | 66.5 | 60.7 | (50) | (50) |
| &nbsp;&nbsp;BLiMP | 49.9 | 60.9 | 59.5 | (50) | (50) |
| Understanding | 44.4 | 43.9 | 73.0 | 29.5 | 56.0 |
| Speaking | 1.1 | 8.3 | 75.2 | 58.5 | 98.7 |
| Different sentence shapes when speaking | 139 | 3 | 16 | 7 | 9 |

PR 14's brain with further lessons on "not", counting, sides and order
(`results/language_test_final_not_count_where.json`, one run): overall 75.9, vocabulary 73.7, grammar (50),
understanding 81.5, speaking 98.7. Questions with "not" in them reach only 48%.
With more ways of asking (`results/language_test_final_more_wordings.json`, a second run, after choosing what to work on
from the scores of the first): overall 77.8, vocabulary 73.7, grammar (50), understanding 91.0, speaking 96.4.
With leaving, mentioning and describing told apart (`results/language_test_final_leaving.json`, a third run): overall 78.2,
vocabulary 73.7, grammar (50), understanding 90.3, speaking 98.7. This version knows the words of `data/child_words.txt` by sight.

**Every language skill in one brain** (`joined`, `results/language_test_final_joined.json`, 8 final seeds, one run):
overall 88.9, vocabulary 89.2 (its world 92.8, real words 85.5), grammar 72.0 (its world 86.1, Zorro 67.2, BLiMP 62.7),
understanding 98.0, speaking 96.2. It learned from its senses and lessons, 5 million words said to children, and a
dictionary. The skills in it were developed in other branches, some of which had used the final items before (see
`results/language_test_final_uses.jsonl`), so this is not a first look at them.
Joined with the grounded brain (`whole`, `results/language_test_final_whole.json`, 8 final seeds, one run) it scores the same, 88.9.

Practice items, 4 tuning seeds for the brains (`results/language_test_practice_*.json`):

| | Chance | Trigram | Small transformer | PR 12 brain | PR 14 brain |
|---|---|---|---|---|---|
| **Overall** | 37.1 | 45.6 | 73.4 | 54.4 | 67.9 |
| Vocabulary | 50.3 | 57.2 | 74.7 | 62.3 | 73.8 |
| &nbsp;&nbsp;in its world | 51.7 | 48.3 | 90.8 | 74.6 | 97.5 |
| &nbsp;&nbsp;common real words | 49.0 | 66.0 | 58.6 | (50) | (50) |
| Grammar | 50.3 | 73.4 | 72.0 | (50) | (50) |
| &nbsp;&nbsp;in its world | 49.9 | 93.0 | 95.5 | (50) | (50) |
| &nbsp;&nbsp;Zorro | 49.8 | 67.0 | 61.8 | (50) | (50) |
| &nbsp;&nbsp;BLiMP | 51.2 | 60.2 | 58.6 | (50) | (50) |
| Understanding | 46.3 | 46.0 | 71.7 | 31.4 | 60.3 |
| Speaking | 1.2 | 5.8 | 75.4 | 73.8 | 87.5 |
| Different sentence shapes when speaking | 78 | 3 | 12 | 6 | 8 |

- **"PR 12 brain"** is the brain that `gpt-train --everything` raises, answering through
  `think_turn`. **"PR 14 brain"** is the same brain after its conversation lessons. Both run on
  PR 14's code.
- **Neither brain can judge a sentence**, and neither knows a real word outside its world. That is
  half of this test. The trigram model, which only counts which words follow which in 5 million
  words of child-directed speech, is ahead of both there, but it cannot read a scene (44% on
  understanding, where guessing gets 44%) or answer in words.
- **The small transformer is ahead of PR 14 overall** (74.6% against 69.6%), in grammar and in
  understanding (73% against 56%). PR 14 is ahead in speaking (99% against 75%) and in the words of
  its world (97% against 90%). The comparison is not even: the transformer has two layers and 96
  units, was trained for two hours by backpropagation, and read 600,000 words of child-directed
  speech and a textbook of 40,000 lines that tells it the facts of the brain's world and asks the
  same kinds of question as this test, in other wordings. The brain found the facts out by sensing,
  and its lessons were not written for this test. The two transformers also differ a lot in
  speaking (86% and 65%).
- A brain can score **below chance** on understanding: it answers in words, and an answer that names
  none of the options counts as wrong, while guessing always picks one.
- Where PR 14 fails, on the final items, with the transformer in brackets: "which one is **not**
  rough" 7% (92%), who **does** something to whom 0% (52%), a question with "not" in it 0% (59%),
  "how many" 0% (48%), "are they all" 51% (83%), where something was said to be put 23% (43%), "it"
  after another sentence 59% (89%; PR 14 gets 99% in the practice wordings). PR 14 does well on what
  a word means (99%), a word explained a moment ago (96%), two qualities at once (92%), yes or no
  (99%), and what was just said to have changed (100%, the transformer 55%).
- Nothing here gets who does what to whom: the transformer guesses both ways, and PR 14 is right
  about who it is done to (83%) but never about who does it, so it is not reading the question.
- PR 14 speaks in 9 sentence shapes over 240 replies, PR 12 in 7, the transformer in 16.
- **A guess at grammar for PR 14** (`pr14_probe`): counting a sentence as better the sooner the
  listening circuit settles on what it wants gives 72% on the brain's own sentences, 59% on Zorro
  and 52% on BLiMP. It is all or nothing: 100% on six of the eleven contrasts in its world, 0% on two
  (adjective before noun, plural after "two"), identical in all 8 brains. So it reflects which word
  orders the lessons used, not a sense of grammar. It is not counted in the table.
- After a quarter of an hour of training (1,100 steps) the transformer was at 73% on grammar but
  still guessing on scene questions. It took 6,200 steps, with the answer of each textbook line
  counting five times as much as the other words, to get the scores above. Those settings were
  chosen on the practice items.
- Scores on a single topic come from 60 questions or fewer, so they can be off by 6 points or more.
- Other work that tunes on the practice items should expect less on the final ones: one thread
  reported 95% on understanding in practice and 75% on the final items.
- A first sealed version of the final items was replaced before any tuning. A check of every kind of
  question showed that on two-quality questions some things were the answer more often than others
  (knowing only that gave 46%, guessing 33%). The earlier runs are still in the list of uses.

## What the test does not do

- Its world is still 24 things and 23 qualities. Real words beyond that appear only in sentence
  pairs, where a model has to say which sentence is better but not what it means.
- Speaking is checked by rules: the reply must answer what was asked, say nothing false, end with a
  full stop, not stutter, and unless a short answer will do, have a verb. That would pass some
  odd sentences. The number of different sentence shapes is reported next to it, because a model
  that fills in six set sentences can score well.
- What counts as true follows the same table of things as the older benchmarks, and only clear cases
  are asked (a quality at 0.7 or more counts as there, at 0.25 or less as not there).
- The lock keeps people from seeing the final items by accident. It does not stop anyone who wants
  to open it.
- Zorro and BLiMP are public, so nothing but the rule above keeps them out of training text.
