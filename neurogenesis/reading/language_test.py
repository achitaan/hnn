"""
The spiking reader on the shared language test (`neurogenesis.language_test`).

It has only read three children's books, so all it can do there is say which of two sentences
sounds more like English: the one whose words its neurons expected sooner. It sees no scene and
does not speak, so it takes no part in the other sections.

  python3 -m neurogenesis.reading.language_test            # practice items
  python3 -m neurogenesis.reading.language_test --final    # once, for a finished change
"""

from __future__ import annotations

import argparse
import json
from typing import List, Sequence

import numpy as np

from neurogenesis.language_test.models import Model
from neurogenesis.language_test.run import DEV_SEEDS, FINAL_SEEDS, show, take_test
from neurogenesis.reading import benchmark, corpus


class BookReader(Model):
    name = "book_reader"

    def __init__(self, seed: int):
        stories, tuning, _ = corpus.load()
        vocab, read, common = benchmark.training_data(stories, benchmark.N_WORDS)
        self.index = {w: i for i, w in enumerate(vocab)}
        self.reader = benchmark.raise_reader(seed, read, benchmark.N_WORDS, -common)
        tune = corpus.as_numbers(tuning, vocab)
        places = benchmark.known(tune)[:6000]
        at = benchmark.reader_places(self.reader, tune, places)[np.arange(len(places)), [tune[s][i] for s, i in places]]
        self.calibration = benchmark.Calibration(at, benchmark.N_WORDS)
        self.unknown = float(self.calibration.chance.min())

    def judge(self, sentences: Sequence[str]) -> List[float]:
        out = []
        for sentence in sentences:
            text = [1] + [self.index.get(w, 0) for w in corpus.words_of(sentence) if w != corpus.START]
            here = [(0, i) for i in range(1, len(text)) if text[i] > 1]
            chance = np.full(len(text) - 1, self.unknown)
            if here:
                got = benchmark.reader_places(self.reader, [text], here)
                chance[[i - 1 for _, i in here]] = self.calibration(got[np.arange(len(here)), [text[i] for _, i in here]])
            out.append(float(np.mean(np.log(chance))) if len(chance) else 0.0)
        return out

    def reply(self, scene: Sequence[str], context: Sequence[str], text: str) -> str:
        return ""   # it has no eyes and no voice


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--note", default="")
    parser.add_argument("--out")
    args = parser.parse_args()
    corpus.fetch()  # Populate the shared book cache before forking the workers.
    result = take_test(BookReader, seeds=FINAL_SEEDS if args.final else DEV_SEEDS, final=args.final, note=args.note, workers=4)
    print(show([result]))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
