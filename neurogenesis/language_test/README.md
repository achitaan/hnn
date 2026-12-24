# A shared test of real language

One test that every line of work on language can take, so that their results can be compared. It
asks four things of a model, in real English:

| Section | What is asked | Where the items come from |
|---|---|---|
| **Vocabulary** | Which thing is "sour"? What does a word mean that was explained a moment ago? Which of "you wear a shoe" and "you wear an ear" is right? | The brain's world, and common words of early childhood |
| **Grammar** | Which of two sentences is English? "the bell is loud" or "the loud is bell"? | The brain's world, plus published pairs from Zorro and BLiMP in words that children hear |
| **Understanding** | Questions about a scene with one right answer: "not", "and", "the one that is ...", "it", who does what to whom, what was just said to have changed, how many | The brain's world |
| **Speaking** | Describe a thing, say how it feels or tastes, answer yes or no, name the one that is meant, in its own words | The brain's world |

There are 101 topics. A section's score is the mean over its sources (world, real words, Zorro,
BLiMP) of the mean over each source's topics, and the overall score is the mean of the four
sections. Chance is 50% for sentence pairs, 25 to 50% for questions, and about 0% for speaking.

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

- **Practice items** (`items.dev_items()`, 2,601 of them) are for tuning. Look at them, break them
  down by topic, do what helps.
- **Final items** (5,153) are in `data/final.lock`, scrambled. They were made by the same code from
  wordings, words and a seed that are in no file, and their Zorro and BLiMP pairs share no good
  sentence with the practice ones. `run --final` reports scores per topic, never an item or a reply,
  and writes each use to `results/language_test_final_uses.jsonl`.
- Take the final test **once, to report a finished change**, on the final seeds. Never choose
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

RESULTS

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
