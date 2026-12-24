"""
Keep a grounded, talking brain in one file, and wake it up again.

Everything that it learned is kept: what words mean to each sense, how the sorters weigh their
cues, the phrases and forms it knows. What it sees and was told in the conversation at hand is not.

    save(talk, "brain.npz")
    talk = load("brain.npz")
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Dict

import numpy as np

from neurogenesis.conversation.sorting import Sorter
from neurogenesis.grounding.brain import GroundedBrain
from neurogenesis.grounding.judging import Choice, WordCells
from neurogenesis.grounding.meaning import Lexicon, Meanings
from neurogenesis.grounding.senses import SENSES
from neurogenesis.grounding.talk import GROUP, Talk
from neurogenesis.world.everyday_world import EverydayWorld

VERSION = 2
_STATS = ("heard", "together", "common", "fits", "other", "wary", "share")
_EAR_SETS = ("little", "places", "ends", "before_names", "doing", "double")


def _sorters(talk: Talk) -> Dict[str, Sorter]:
    return {
        "order": talk.brain.sorter, **{f"wants{k}": m for k, m in enumerate(talk.ear.wants.members)}, **{f"plays{k}": m for k, m in enumerate(talk.ear.plays.members)}, "voice": talk.voice.next,
        "asks_for": talk.asks_for, "takes": talk.takes,
    }


def save(talk: Talk, path: str | Path) -> None:
    brain, ear = talk.brain, talk.ear
    # What it works out from its memories now and then, it works out anew, just like the brain that is loaded
    for kept, name in ((brain, "_names"), (talk, "_known")):
        if hasattr(kept, name):
            delattr(kept, name)
    n = len(talk.lexicon)
    arrays: Dict[str, np.ndarray] = {f"sorter/{k}": s.net.syn_weight for k, s in _sorters(talk).items()}
    for sense, m in talk.lexicon.senses.items():
        for name in _STATS:
            x = getattr(m, name)
            arrays[f"meaning/{sense}/{name}"] = x[:n] if name not in ("common", "share") else x
    arrays["meaning_together"] = np.array([m.all for m in talk.lexicon.senses.values()])
    for sense in SENSES:
        arrays[f"cells/{sense}"] = brain.cells[sense].thresholds
    meta = {
        "version": VERSION, "seed": brain.seed, "talk_seed": talk.seed, "words": list(talk.lexicon.ids), "senses": list(talk.lexicon.senses),
        "usual_size": [[int(i), k, float(x)] for i, (k, x) in brain.usual_size.items()],
        "sorters": {k: s.state() for k, s in _sorters(talk).items()},
        "ear": {**{k: sorted(getattr(ear, k)) for k in _EAR_SETS}, "acts": ear.acts, "denying": ear.denying},
        "phrases": talk.phrases, "counts": talk.counts, "ways": sorted(talk.ways), "usual": talk.usual, "endings": talk.endings,
        "doubtful": sorted(talk.doubtful), "between": [[a, b, dict(c)] for (a, b), c in talk.voice.between.items()],
    }
    with open(path, "wb") as f:           # so that the name stays as it was given
        np.savez_compressed(f, meta_json=json.dumps(meta), **arrays)


def _tuples(x):
    """Cues are tuples, some with tuples in them, which JSON keeps as lists."""
    return tuple(_tuples(y) for y in x) if isinstance(x, list) else x


def load(path: str | Path) -> Talk:
    with np.load(path, allow_pickle=False) as data:
        kept = {k: data[k] for k in data.files}
    meta = json.loads(str(kept["meta_json"]))
    if meta["version"] != VERSION:
        raise ValueError(f"this brain was saved in another way (version {meta['version']}, not {VERSION})")
    seed = meta["seed"]
    brain = GroundedBrain(EverydayWorld(seed), seed)
    for sense in SENSES:
        brain.cells[sense].thresholds, brain.cells[sense].share = kept[f"cells/{sense}"], kept[f"meaning/{sense}/share"]
    brain.lexicon = lexicon = Lexicon(brain.cells)
    lexicon.ids = {w: i for i, w in enumerate(meta["words"])}
    lexicon.senses = {}
    for sense, together in zip(meta["senses"], kept["meaning_together"]):
        lexicon.senses[sense] = m = Meanings(kept[f"meaning/{sense}/share"])
        for name in _STATS:
            setattr(m, name, kept[f"meaning/{sense}/{name}"])
        m.all = float(together)
    brain.usual_size = {i: (k, x) for i, k, x in meta["usual_size"]}
    brain.word_cells = {s: WordCells(brain.cells[s].n, seed + 2) for s in SENSES}
    brain.choice = Choice(seed + 3)
    talk = Talk(brain, meta["talk_seed"])
    if GROUP in lexicon.senses:
        brain.word_cells[GROUP] = WordCells(len(kept[f"meaning/{GROUP}/share"]), talk.seed + 4)
    for name, sorter in _sorters(talk).items():
        state = meta["sorters"][name]
        sorter.restore({**state, "cues": [_tuples(c) for c in state["cues"]]}, kept[f"sorter/{name}"])
    ear = talk.ear
    for name in _EAR_SETS:
        setattr(ear, name, set(meta["ear"][name]))
    ear.acts, ear.denying = meta["ear"]["acts"], meta["ear"]["denying"]
    talk.phrases, talk.counts, talk.endings = meta["phrases"], meta["counts"], meta["endings"]
    talk.ways, talk.doubtful = set(meta["ways"]), set(meta["doubtful"])
    talk.usual = {w: tuple(x) for w, x in meta["usual"].items()}
    for a, b, heard in meta["between"]:
        talk.voice.between[a, b] = Counter(heard)
    return talk
