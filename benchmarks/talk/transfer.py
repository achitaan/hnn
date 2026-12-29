"""Probe transfer across varied positions, words and word order in HNN's listener."""

import argparse
import json
from copy import deepcopy
from pathlib import Path
from random import Random

from neurogenesis.mind.benchmark import JOINED, get_mind
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS

SCHEMES = (
    "{a} {q} {n} {b} ?",
    "{q} {a} {b} {n} ?",
    "{b} {n} {a} {q} ?",
    "{n} {a} {q} {b} ?",
    "{b} {a} {n} {q} ?",
    "{a} {n} {b} {q} ?",
)
TARGET = "is the {n} {q} ?"
THINGS = ("apple", "bread", "lemon", "honey", "ice", "coffee", "bell", "pillow")
STATES = ("cold", "hot", "hard", "soft", "wet", "dry")


def probe(ear, seed):
    rng = Random(73300 + seed)

    def nonce():
        return "".join(rng.choice("fkmnz") + rng.choice("aeiou") for _ in range(4))

    rows = []
    for template in SCHEMES:
        local = deepcopy(ear)
        a, b = nonce(), nonce()
        ns = rng.sample(THINGS, len(THINGS))
        qs = rng.sample(STATES, len(STATES))

        def question(n, q):
            return template.format(n=n, q=q, a=a, b=b).split(), TARGET.format(n=n, q=q).split()

        probes = [question(n, q) for n in ns[2:] for q in qs[2:]]

        def counts():
            # Count exact normalization of the corrected form and unintended
            # changes to a similar question with one different cue.
            rewrites = changes = 0
            for x, y in probes:
                rewrites += local.plain(x) == y
                control = ["fuvorepi" if t == a else t for t in x]
                changes += local.plain(control) != control
            return [rewrites, changes]

        row = [counts()]
        for i in (0, 0, 1):
            local.compare(*question(ns[i], qs[i]))
            row.append(counts())
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("brains", type=Path, help="Directory containing minds/<seed>-all.npz")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    scores = {seed: probe(get_mind(seed, JOINED, args.brains).listener, seed) for seed in DEV_SEEDS}
    print("Canonical rewrites and changes to control questions")
    for i, label in enumerate(("Before", "Once", "Repeated", "Varied")):
        print(label, [sum(row[i][j] for rows in scores.values() for row in rows) for j in (0, 1)])
    args.output.write_text(json.dumps(scores) + "\n")


if __name__ == "__main__":
    main()
