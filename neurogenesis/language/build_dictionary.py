"""
Makes `dictionary.json.gz` from WordNet 3.0 and a list of words by frequency. Only needed to change it.

    npm pack wordnet-db && tar xzf wordnet-db-*.tgz && pip install wordfreq
    python3 -m neurogenesis.language.build_dictionary package/dict

Unlike `words.json.gz`, which a brain learns by heart, this is only paper: a word keeps up to
`MOST_SENSES` meanings, the most common first, with the definition as it is printed.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

from neurogenesis.language.dictionary import DICTIONARY_FILE

FILES = {"noun": "n", "verb": "v", "adj": "a", "adv": "r"}
SENSE_KIND = {"1": "n", "2": "v", "3": "a", "4": "r", "5": "a"}
MOST_WORDS, MOST_SENSES = 80000, 6
ABOUT = (
    "Most frequent English words that WordNet describes. Each has its senses, the most common first: kind of word, "
    "words for the same, similar words, opposites, broader words, definition. "
    "WordNet 3.0 Copyright 2006 by Princeton University. All rights reserved. Used under the WordNet license: "
    "https://wordnet.princeton.edu/license-and-commercial-use"
)
Sense = Tuple[str, List[str], List[str], List[str], List[str], str]


def build(wordnet: Path) -> Dict[str, List[Sense]]:
    from wordfreq import top_n_list

    synsets: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for name, kind in FILES.items():
        for line in open(wordnet / f"data.{name}"):
            if line.startswith(" "):
                continue
            fields, gloss = line.split(" | ", 1)
            f = fields.split()
            n = int(f[3], 16)
            at = 4 + 2 * n
            synsets[kind, f[0]] = {
                "words": [re.sub(r"\(.*\)", "", w).lower() for w in f[4:at:2]],
                "links": [(f[at + 1 + 4 * i], (f[at + 3 + 4 * i], f[at + 2 + 4 * i]), f[at + 4 + 4 * i]) for i in range(int(f[at]))],
                "text": re.split('; "|: "', gloss.strip())[0].lower(),
            }
    listed: Dict[str, List[Tuple[int, int, Tuple[str, str]]]] = defaultdict(list)
    for line in open(wordnet / "index.sense"):
        key, offset, number, count = line.split()
        word, rest = key.split("%")
        listed[word].append((-int(count), int(number), (SENSE_KIND[rest[0]], offset)))

    out: Dict[str, List[Sense]] = {}
    for w in top_n_list("en", MOST_WORDS):
        if not re.fullmatch("[a-z]{2,}", w) or w not in listed:
            continue
        out[w] = []
        for _, _, at in sorted(listed[w])[:MOST_SENSES]:
            here = synsets[at]

            def linked(sign: str) -> List[str]:
                found = []
                for s, to, which in here["links"]:
                    if s != sign:
                        continue
                    mine, theirs = int(which[:2], 16), int(which[2:], 16)
                    if mine and here["words"][mine - 1] != w:
                        continue    # said of another word for the same
                    words = synsets[to]["words"]
                    found += [words[theirs - 1]] if theirs else words
                return [x for x in dict.fromkeys(found) if x != w and x.isalpha()]

            same = [x for x in here["words"] if x != w and x.isalpha()]
            out[w].append((at[0], same, linked("&"), linked("!"), linked("@") + linked("@i"), here["text"]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("wordnet", type=Path, help="folder with WordNet's data and index files")
    ap.add_argument("--out", type=Path, default=DICTIONARY_FILE)
    args = ap.parse_args()
    words = build(args.wordnet)
    with gzip.GzipFile(args.out, "wb", mtime=0) as f:
        f.write(json.dumps({"about": ABOUT, "words": words}, separators=(",", ":")).encode())
    print(f"{len(words)} words")


if __name__ == "__main__":
    main()
