"""
Makes `words.json.gz` from WordNet 3.0 and a list of words by frequency. Only needed to change the list.

    npm pack wordnet-db && tar xzf wordnet-db-*.tgz && pip install wordfreq
    python3 -m neurogenesis.language.build_words package/dict

A word keeps its most common sense (by WordNet's counts). It is described by the broader word and
the content words of the definition, at most 8, that are themselves in the list.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

from neurogenesis.language.word_store import WORDS_FILE

FILES = {"noun": "n", "verb": "v", "adj": "a", "adv": "r"}
SENSE_KIND = {"1": "n", "2": "v", "3": "a", "4": "r", "5": "a"}
MOST = 8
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
    "Descriptions are the content words of the most common sense's definition and of its broader word. "
    "WordNet 3.0 Copyright 2006 by Princeton University. All rights reserved. Used under the WordNet license: "
    "https://wordnet.princeton.edu/license-and-commercial-use"
)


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
            senses[kind, f[0]] = (f[4], gloss, [(ln[2], ln[1]) for ln in links if ln[0] in ("@", "@i")])
    counts: Dict[str, Dict[Tuple[str, str], int]] = defaultdict(dict)
    for line in open(wordnet / "index.sense"):
        key, offset, _, count = line.split()
        word, rest = key.split("%")
        counts[word][SENSE_KIND[rest[0]], offset] = int(count)

    found = {}
    for w in top_n_list("en", 80000):
        if re.fullmatch("[a-z]{2,}", w) and w not in LITTLE_WORDS and counts.get(w):
            best = max(counts[w], key=lambda s: (counts[w][s], -"nvar".index(s[0])))
            if best in senses:
                _, gloss, broader = senses[best]
                found[w] = (re.split('[;"]', gloss)[0], [senses[b][0] for b in broader if b in senses][:1])

    def base_form(word: str) -> str:
        if word in found:
            return word
        return next((word[:-len(a)] + b for a, b in ENDINGS if word.endswith(a) and word[:-len(a)] + b in found), "")

    out = {}
    for w, (gloss, broader) in found.items():
        plain = re.findall("[a-z]+", re.sub(r"\(.*?\)", "", gloss.lower()))
        said = [base_form(t) for t in [b.split("_")[-1].lower() for b in broader] + plain if t not in LITTLE_WORDS]
        out[w] = [t for t in dict.fromkeys(said) if t and t != w and t not in LITTLE_WORDS][:MOST]
    while True:   # until every describing word is described itself
        kept = {w: d for w, d in ((w, [t for t in d if t in out]) for w, d in out.items()) if len(d) >= 2}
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
