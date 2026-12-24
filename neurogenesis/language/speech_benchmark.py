"""
What a growing vocabulary costs speech: size, time per sentence, and whether new words are said right.

The same brain gets more and more real words to say, once with synapses that sprout when needed and once with
every new word linked to every other from the start (`sprouts_speech = False`, as before). After each
growth it learns kinds of sentence that need new words, and is asked for its old ones.

    python3 -m neurogenesis.language.speech_benchmark --out results/words_speech.json
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from neurogenesis.language.word_store import real_words
from neurogenesis.transformer.spiking_transformer import N_PLANS, N_VOCAB, SpikingCorticalTransformer
from neurogenesis.world.sensory_world import ATTRIBUTE_WORDS

SIZES = (N_VOCAB, 1000, 3000, 10000)
MOST_WITH_ALL_LINKED = 3000    # 10,000 words would need 100 million synapses
N_KINDS = 20
OLD = [
    "i see a apple next to a coffee . i bite the cold one .", "i see a bell next to a pillow . i listen to the loud one .",
    "i see a cactus next to a sponge . is the sharp one safe ?", "i see a ice next to a honey . i touch the wet one .",
]


def run(model: SpikingCorticalTransformer, size: int, sprouts: bool, words: Sequence[str], seed: int = 0) -> Dict[str, float]:
    brain = copy.deepcopy(model)
    brain.sprouts_speech = sprouts
    rng = np.random.default_rng(seed)
    before = [brain.think_and_generate(q).generated_text for q in OLD]
    # Room for the words, and for a few spare ones, so that both ways are the same size
    brain.grow(n_vocab=size + (24 if size > N_VOCAB else 0))
    new = [w for w in words if w not in brain.tok2id][:max(0, size - N_VOCAB)]
    for w in new:
        brain.add_spoken_word(w)
    pool = new or [w for w in brain.vocab if w.isalpha() and w not in ATTRIBUTE_WORDS and w not in brain.sensory_brain.noun_word_to_slot]

    # Kinds of sentence made of random words around a thing and a quality, such as "copper {n} walks under {q} rain"
    kinds: List[str] = []
    for _ in range(N_KINDS):
        w = [str(x) for x in rng.choice(pool, 4, replace=False)]
        kinds.append(f"{w[0]} {{n}} {w[1]} {w[2]} {{q}} {w[3]}")
    t0 = time.perf_counter()
    for k, sentence in enumerate(kinds):
        brain.learn_reply(sentence, N_PLANS + k)
    learn_s = (time.perf_counter() - t0) / N_KINDS

    things = list(brain.sensory_brain.noun_word_to_slot.items())
    right, ms = [], []
    for k, sentence in enumerate(kinds):
        for _ in range(3):
            noun, slot = things[int(rng.integers(len(things)))]
            q = int(rng.integers(len(ATTRIBUTE_WORDS)))
            t0 = time.perf_counter()
            said, _, (_, _, ties), _ = brain._speak(N_PLANS + k, slot, q, q)
            ms.append(1000 * (time.perf_counter() - t0))
            assert ties == 0
            right.append(" ".join(said) == sentence.replace("{n}", noun).replace("{q}", ATTRIBUTE_WORDS[q]))
    assert brain.cortex.verify_dales_law()
    return {
        "words": size, "neurons": brain.cortex.n_neurons, "synapses": brain.cortex.n_synapses,
        "new_sentences_right": float(np.mean(right)), "ms_per_sentence": float(np.median(ms)), "learn_s_per_kind": learn_s,
        "old_sentences_unchanged": float(np.mean([brain.think_and_generate(q).generated_text == b for q, b in zip(OLD, before)])),
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--brain", type=Path, default=Path("checkpoints/gpt_latest.npz"))
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    model = SpikingCorticalTransformer.load_checkpoint(args.brain)
    words = [w for w, _ in real_words()]
    rows: Dict[str, List[Dict[str, float]]] = {"sprouting": [], "all_linked": []}
    for name, sprouts in (("sprouting", True), ("all_linked", False)):
        for size in SIZES:
            if not sprouts and size > MOST_WITH_ALL_LINKED:
                continue
            rows[name].append(run(model, size, sprouts, words))
            print(name, json.dumps(rows[name][-1]), flush=True)
    if args.out:
        args.out.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
