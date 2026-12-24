"""
Makes `words.json.gz` from WordNet 3.0 and a list of words by frequency. Only needed to change the list.

    npm pack wordnet-db && tar xzf wordnet-db-*.tgz && pip install wordfreq
    python3 -m neurogenesis.language.build_words package/dict

A word is described by its most common sense (by WordNet's counts): the broader word and the content
words of the definition. A describing word ("scarlet") also gets the words that WordNet lists as alike
or related in its first 3 senses, the most frequent of them first. At most 12 words, all of them
in the list themselves.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, NamedTuple, Set, Tuple

from neurogenesis.language.word_store import WORDS_FILE

FILES = {"noun": "n", "verb": "v", "adj": "a", "adv": "r"}
SENSE_KIND = {"1": "n", "2": "v", "3": "a", "4": "r", "5": "a"}
MOST = 12
MOST_ALIKE = 8
SENSES_ALIKE = 3
LITTLE_WORDS: Set[str] = set(
    "a an the of or and to in on for with by from at as is are be been being was were that which who whom whose it its this these those "
    "his her their one ones you your i he she they them him not no any some such other others than then into onto up out over under about "
    "after before between so if when where while how what there do does did done has have had having can could may might must will would "
    "should used usually especially something someone somebody very more most much many each e.g i.e etc also but only made make making "
    "often relating".split()
)
ENDINGS = (("ies", "y"), ("es", ""), ("s", ""), ("ing", ""), ("ing", "e"), ("ed", ""), ("ed", "e"), ("d", ""))
ABOUT = (
    "Most frequent English words that WordNet describes, in order of frequency (order from the wordfreq package). "
    "Descriptions are the content words of the most common sense's definition, its broader word, and for adjectives similar and related words. "
    "WordNet 3.0 Copyright 2006 by Princeton University. All rights reserved. Used under the WordNet license: "
    "https://wordnet.princeton.edu/license-and-commercial-use"
)


class Sense(NamedTuple):
    words: List[str]
    gloss: str
    broader: List[Tuple[str, str]]
    alike: List[Tuple[str, str]]


def build(wordnet: Path) -> List[Tuple[str, List[str]]]:
    from wordfreq import top_n_list

    senses = {}
    for name, kind in FILES.items():
        for line in open(wordnet / f"data.{name}"):
            if line.startswith(" "):
                continue
            fields, gloss = line.split(" | ", 1)
            f = fields.split()
            n = int(f[3], 16)
            at = 4 + 2 * n
            links = [f[at + 1 + 4 * i: at + 5 + 4 * i] for i in range(int(f[at]))]
            senses[kind, f[0]] = Sense(
                [re.sub(r"\(.*", "", f[4 + 2 * i]).lower() for i in range(n)], gloss,
                [(ln[2].replace("s", "a"), ln[1]) for ln in links if ln[0] in ("@", "@i")],
                [(ln[2].replace("s", "a"), ln[1]) for ln in links if ln[0] in ("&", "+", "\\")],
            )
    counts: Dict[str, Dict[Tuple[str, str], int]] = defaultdict(dict)
    as_adjective: Dict[str, List[Tuple[int, str]]] = defaultdict(list)
    for line in open(wordnet / "index.sense"):
        key, offset, number, count = line.split()
        word, rest = key.split("%")
        counts[word][SENSE_KIND[rest[0]], offset] = int(count)
        if SENSE_KIND[rest[0]] == "a" and int(number) <= SENSES_ALIKE:
            as_adjective[word].append((int(number), offset))

    found = {}
    ranked = top_n_list("en", 80000)
    rank = {w: i for i, w in enumerate(ranked)}
    for w in ranked:
        if re.fullmatch("[a-z]{2,}", w) and w not in LITTLE_WORDS and counts.get(w):
            best = max(counts[w], key=lambda s: (counts[w][s], -"nvar".index(s[0])))
            if best in senses:
                sense = senses[best]
                alike = [t for _, at in sorted(as_adjective[w]) for t in senses["a", at].words]
                alike += [t for _, at in sorted(as_adjective[w]) for other in senses["a", at].alike if other in senses for t in senses[other].words]
                alike = sorted({t for t in alike if t in rank and t != w}, key=rank.__getitem__)
                found[w] = (re.split('[;"]', sense.gloss)[0], [senses[b].words[0] for b in sense.broader if b in senses][:1], alike)

    def base_form(word: str) -> str:
        if word in found:
            return word
        return next((word[:-len(a)] + b for a, b in ENDINGS if word.endswith(a) and word[:-len(a)] + b in found), "")

    out = {}
    for w, (gloss, broader, alike) in found.items():
        plain = re.findall("[a-z]+", re.sub(r"\(.*?\)", "", gloss.lower()))
        said = [base_form(t) for t in [b.split("_")[-1].lower() for b in broader] + plain if t not in LITTLE_WORDS]
        alike = [t for t in alike if t in found and t not in LITTLE_WORDS][:MOST_ALIKE]
        out[w] = [t for t in dict.fromkeys(alike + said) if t and t != w and t not in LITTLE_WORDS][:MOST]
    while True:   # until every describing word is described itself
        kept = {w: d for w, d in ((w, [t for t in d if t in out]) for w, d in out.items()) if d}
        if kept == out:
            return list(out.items())
        out = kept


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("wordnet", type=Path, help="folder with WordNet's data and index files")
    ap.add_argument("--out", type=Path, default=WORDS_FILE)
    args = ap.parse_args()
    words = build(args.wordnet)
    with gzip.GzipFile(args.out, "wb", mtime=0) as f:
        f.write(json.dumps({"about": ABOUT, "words": [[w, " ".join(d)] for w, d in words]}).encode())
    print(f"{len(words)} words")


if __name__ == "__main__":
    main()
