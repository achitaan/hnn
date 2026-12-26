# Does batching change the book reader’s predictions?

A reader with fixed weights should give the same answer to a context in a batch and by itself. With the original 3 seconds of simulated time between contexts, batching changed the full ranking in 126 of 128 trials. At 12 seconds (30 membrane time constants), all 128 matched. The number of mismatched lists of expected words fell from 108 to zero. First guesses changed in 2 cases at 3 seconds and none at 12 seconds.

For this check, use the corrected reader with gist, the standard 1,000-entry vocabulary, and seeds 1 and 2. For each seed, set `rng = np.random.default_rng(seed)`, shuffle the 52 reading stories with `rng.permutation(52)`, take the first 513 entries of the longest encoded story (440 predictable tokens) and learn once at rate 0.05. Sample development positions from the same generator with `rng.choice(len(places), 64, replace=False)`. Hold weights fixed, vary only `Reader.GAP_MS` and compare `guess`, `expect` and `order` on that batch with 64 individual calls. The regression test in [test_reading.py](../tests/test_reading.py) uses a smaller synthetic example.

## Full development runs

The [original reader](../results/book_reader_dev_before.json) and [corrected reader](../results/book_reader_dev.json) each read the same 52 stories once. Both used the first 6,000 eligible positions from eight tuning stories to map each rank to a probability. Seven other tuning stories provided 8,321 positions (6,919 words and 1,402 punctuation marks) and 268 pairs of possible next sentences. Both runs excluded 1,371 unknown tokens from scoring and used the same questions. Neither run scored the final stories.

| Version | Model | First choice | First five | Perplexity | 1 of 4 words | 1 of 2 sentences |
|---|---|---:|---:|---:|---:|---:|
| Original | with gist | 19.38% | 40.94% | 89.42 | 50.01% | 49.63% |
| Corrected | with gist | 19.38% | 40.88% | 89.28 | 49.91% | 50.19% |
| Original | last three words only | 19.68% | 41.25% | 93.70 | 54.26% | 48.69% |
| Corrected | last three words only | 19.70% | 41.27% | 93.21 | 54.04% | 49.25% |
| Corrected | how common each word is | 8.11% | 25.59% | 194.99 | 26.58% | 50.00% |
| Corrected | counts after one word | 18.65% | 41.11% | 81.36 | 51.28% | 50.00% |
| Corrected | counts after two words | 19.96% | 43.13% | 75.34 | 54.80% | 49.63% |

Reader rows average seeds 1 and 2. Gist adds up to four uncommon words from positions 4–40 back. Perplexity uses rank calibration for all rows, with lower values better. Count models use their own probabilities for sentence choices.

With gist, the corrected reader got six fewer first choices right on seed 1 and six more on seed 2. The paired difference was 0.00 percentage points (95% interval −0.92 to +0.92, using [paired](../neurogenesis/shared/scoring.py)). All ten paired intervals across the two variants and five scores include zero. These two seeds establish no accuracy gain. Counts after two words still gave the best first choices and perplexity, and sentence choices stayed near chance.

Along with the longer gap, the corrected run allows enough spikes to replay every wrong guess and the right word, checks for complete rankings, and assigns probability only to the 998 predictable tokens. It reuses each real continuation's ranking when scoring sentences. These runs measure the combined changes. The [historical final report](../results/book_reader_final.json) predates them.

## Reproduce

Run in separate checkouts of `32184d2` and `44a7d1f` with development dependencies and a C++17 compiler. The runs used Python 3.12.14 and NumPy 2.3.5. The corrected run began before the final input checks were added. All scores use valid ranks and matching inputs. The first run downloads three NLTK Gutenberg texts to `~/.cache/hnn-books` or `$HNN_BOOKS`.

```bash
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -m pytest -q tests/test_reading.py
python3 -m neurogenesis.reading.benchmark --workers 1 --out "/tmp/book-reader-$(git rev-parse --short HEAD).json"
```
