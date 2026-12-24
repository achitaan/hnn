# Where the data here comes from

- `grammar_dev.json.gz`: sentence pairs for practice, as `[topic, good, bad]`, lower-cased.
  - 30 pairs from each of the 23 paradigms of **Zorro** (Huebner et al. 2021, MIT licence,
    https://github.com/phueb/Zorro, `sentences/babyberta`). Zorro was written for models raised on
    child-directed speech and uses its vocabulary.
  - 20 pairs from each of 43 paradigms of **BLiMP** (Warstadt et al. 2020, CC BY 4.0,
    https://github.com/alexwarstadt/blimp). Only pairs whose every word occurs at least 20 times in
    AO-CHILDES were eligible, and only paradigms with at least 60 such pairs. The other 24 paradigms
    need words that children rarely hear.
- `final.lock`: the final test, scrambled (see `lock.py`). Its Zorro and BLiMP pairs come from the
  same paradigms and share no good sentence with the practice pairs.
- `child_words.txt`: the 5,000 most frequent words of **AO-CHILDES** (Huebner & Willits 2021), most
  frequent first. It is used to make sure that invented words such as "blick" are not real ones.

The baselines read AO-CHILDES itself: about 5 million words said to children in American English,
ordered by the child's age. It is fetched on first use from
https://github.com/phueb/BabyBERTa (`data/corpora/aochildes.txt`) and is not part of this repository.
It comes from CHILDES (MacWhinney 2000), whose transcripts are shared for research.

Never train a model on Zorro or BLiMP sentences, or on the wordings in `items.py`.
