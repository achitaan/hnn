"""
Makes data/english_forms.tsv: real English words with their forms, and how often each is heard.

  python3 -m neurogenesis.word_forms.collect     # downloads about 40 MB

A pair such as "go went" is kept when people tagging real sentences marked "went" as the past of
"go" (Universal Dependencies English Web Treebank), or when Wiktionary lists it (UniMorph) and the
form can be nothing else. How often it is heard comes from film subtitles (FrequencyWords, from
OpenSubtitles); a form with several uses ("saw", "leaves") is shared out as in the treebank.
"""

from __future__ import annotations

import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import DefaultDict, Dict, List, Optional, Set, Tuple

RAW = "https://raw.githubusercontent.com/"
UNIMORPH = RAW + "unimorph/eng/master/eng"
DERIVED = RAW + "unimorph/eng/master/eng.derivations.tsv"
SUBTITLES = RAW + "hermitdave/FrequencyWords/master/content/2018/en/en_50k.txt"
TREEBANK = RAW + "UniversalDependencies/UD_English-EWT/master/en_ewt-ud-{}.conllu"
DATA = Path(__file__).parent / "data" / "english_forms.tsv"

TAGS = {"NNS": "many", "VBZ": "now", "VBD": "before", "VBG": "going on", "JJR": "more", "JJS": "most"}
CELLS = {"N;PL": "many", "V;PRS;3;SG": "now", "V;PST": "before", "V;V.PTCP;PRS": "going on", "ADJ;CMPR": "more", "ADJ;SPRL": "most"}
BASE = {"many": "NOUN", "now": "VERB", "before": "VERB", "going on": "VERB", "more": "ADJ", "most": "ADJ", "who does": "VERB"}
NOT_WORDS = {"be"}      # was, were, am, is: more forms than any other word, so it is left out
SLIPS = {("go", "gon"), ("know", "new"), ("minute", "min"), ("minute", "mins"), ("lb", "lbs"), ("year", "yrs")}   # typing, not grammar
MIN_HEARD = 40


def _get(url: str) -> str:
    with urllib.request.urlopen(url) as f:
        return f.read().decode("utf-8")


def collect() -> List[Tuple[str, str, str, int]]:
    heard = {w: int(n) for w, n in (line.split() for line in _get(SUBTITLES).splitlines())}
    tagged: DefaultDict[str, Counter] = defaultdict(Counter)    # form -> (lemma, use)
    bases: Dict[str, Set[str]] = defaultdict(set)
    for part in ("train", "dev", "test"):
        for line in _get(TREEBANK.format(part)).splitlines():
            col = line.split("\t")
            if len(col) < 6 or not col[0].isdigit():
                continue
            form, lemma = col[1].lower(), col[2].lower()
            tagged[form][(lemma, TAGS.get(col[4], col[4]))] += 1
            bases[col[3]].add(lemma)

    def good(w: str) -> bool:
        return w.isascii() and w.isalpha() and w.islower() and len(w) > 1

    listed: DefaultDict[str, Set[Tuple[str, str]]] = defaultdict(set)
    for line in _get(UNIMORPH).splitlines():
        base, form, cell = line.split("\t")[:3]
        if form != base or cell not in ("N;SG", "ADJ"):
            listed[form].add((base, CELLS.get(cell, cell)))
    pairs: Dict[Tuple[str, str, str], int] = {}
    for form, uses in listed.items():
        n = heard.get(form, 0)
        if n < MIN_HEARD or not good(form):
            continue
        total = sum(tagged[form].values()) if form in tagged else 0
        likely = {(b, c) for b, c in uses if c in BASE and b in bases[BASE[c]] and b in heard}
        for base, cell in likely:
            if not good(base) or base in NOT_WORDS:
                continue
            seen = tagged[form][(base, cell)] if total else 0
            if seen:
                pairs[(base, cell, form)] = round(n * seen / total)
            elif not total and len({b for b, _ in likely}) == 1 and len({c for _, c in likely}) == 1:
                pairs[(base, cell, form)] = n
    # Wiktionary's list lacks some of the commonest words, such as "find" and "child"
    for form, uses in tagged.items():
        n, total = heard.get(form, 0), sum(uses.values())
        for (base, cell), seen in uses.items():
            if cell in BASE and seen > 1 and n >= MIN_HEARD and form != base and good(form) and good(base) and base in heard and base not in NOT_WORDS and (base, form) not in SLIPS:
                pairs.setdefault((base, cell, form), round(n * seen / total))
    for line in _get(DERIVED).splitlines():
        base, form, kind, ending = line.split("\t")[:4]
        if kind == "V:N" and ending in ("-er", "-or") and good(base) and base not in NOT_WORDS and good(form) and base in bases["VERB"] and base in heard:
            if heard.get(form, 0) >= MIN_HEARD:
                pairs[(base, "who does", form)] = heard[form]
    return sorted((b, c, f, n) for (b, c, f), n in pairs.items() if n >= MIN_HEARD)


if __name__ == "__main__":
    rows = collect()
    DATA.parent.mkdir(exist_ok=True)
    DATA.write_text("".join(f"{b}\t{c}\t{f}\t{n}\n" for b, c, f, n in rows))
    print(len(rows), Counter(c for _, c, _, _ in rows))
