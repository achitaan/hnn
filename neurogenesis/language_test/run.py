"""
Take the language test.

    python3 -m neurogenesis.language_test.run pr14                  # practice items, tuning seeds
    python3 -m neurogenesis.language_test.run trigram transformer chance
    python3 -m neurogenesis.language_test.run pr14 --final --note "finished: plural endings" --out results/x.json

Models: chance, trigram, transformer, pr12 (the brain as raised), pr14 (after conversation lessons),
pr14_probe (the same, with a guess at grammar), joined (the brain with every language skill), every_skill
(that brain with tools, wishes, events and acting as well), dictionary (the same as pr14, with a dictionary to look words up in). Brains are raised first (3 minutes each, kept in
/tmp/neurogenesis_brains). To test your own model, give `take_test` anything that follows
`models.Model`:

    from neurogenesis.language_test.run import take_test
    print(take_test(lambda seed: MyModel(seed), seeds=(1, 2, 3, 4))["sections"])
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from neurogenesis.language_test import lock
from neurogenesis.language_test.items import Item, dev_items
from neurogenesis.language_test.models import Chance, Describer, Joined, Model, Reader, Talker, TalkerProbe
from neurogenesis.language_test.scoring import averaged, evaluate, without_judging

DEV_SEEDS: Tuple[int, ...] = (1, 2, 3, 4)                       # the same as `fair_benchmark`
FINAL_SEEDS: Tuple[int, ...] = (1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008)
BRAINS = "/tmp/neurogenesis_brains"


def _brain(seed: int) -> Any:
    from neurogenesis.conversation.benchmark import raised_brain

    return raised_brain(seed, Path(os.environ.get("NEUROGENESIS_BRAINS", BRAINS)))


def _talking(seed: int) -> Any:
    from neurogenesis.conversation.conversation import learn_to_converse

    return learn_to_converse(_brain(seed), seed)


def _joined(seed: int) -> Any:
    from neurogenesis.conversation.benchmark import joined_brain

    return joined_brain(seed, Path(os.environ.get("NEUROGENESIS_BRAINS", BRAINS)))


def _every_skill(seed: int) -> Any:
    """Raised by `mind.benchmark`, or raised now, which takes about half an hour."""
    from neurogenesis.mind.benchmark import JOINED, get_mind, raise_minds

    folder = Path(os.environ.get("NEUROGENESIS_BRAINS", BRAINS))
    if not (folder / "minds" / f"{seed}-{JOINED}.npz").exists():
        raise_minds(seed, folder)
    return get_mind(seed, JOINED, folder)


class EverySkill(Joined):
    name = "every_skill"


def _reading(seed: int) -> Any:
    from neurogenesis.language.dictionary import Dictionary

    talk = _talking(seed)
    talk.dictionary = Dictionary()
    return talk


def _trigram(seed: int) -> Model:
    from neurogenesis.language_test.baselines import NGram, reading_matter

    return NGram(reading_matter(seed))


def _transformer(seed: int) -> Model:
    """Trained once per seed and reading matter (about two hours on two cores), then kept next to the downloaded speech."""
    from neurogenesis.language_test.baselines import SmallTransformer, cache_folder, reading_matter

    lines = reading_matter(seed, speech_words=600_000, world_lines=40_000)
    settings = dict(epochs=16, answer_weight=5.0)
    mark = hashlib.sha256(("\n".join(lines) + repr(settings)).encode()).hexdigest()[:12]
    path = cache_folder() / f"language_test_transformer_{seed}_{mark}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    model = SmallTransformer(lines, seed=seed, verbose=bool(os.environ.get("NEUROGENESIS_VERBOSE")), **settings)
    path.write_bytes(pickle.dumps(model))
    return model


MODELS: Dict[str, Callable[[int], Model]] = {
    "chance": Chance, "trigram": _trigram, "transformer": _transformer,
    "pr12": lambda seed: Describer(_brain(seed)), "pr14": lambda seed: Talker(_talking(seed)),
    "joined": lambda seed: Joined(_joined(seed)), "every_skill": lambda seed: EverySkill(_every_skill(seed)),
    "pr14_probe": lambda seed: TalkerProbe(_talking(seed)),
    "dictionary": lambda seed: Reader(_reading(seed)),
}
# The text baselines are not tuned on anything here, so they keep their own seeds for both tests
_OWN_SEEDS: Dict[str, Tuple[int, ...]] = {"trigram": (0,), "transformer": (0, 1)}


_MAKE: Optional[Callable[[int], Model]] = None     # handed to worker processes by forking, so that any function will do


def _one(job: Tuple[int, bool]) -> Dict[str, Any]:
    seed, final = job
    items: Sequence[Item] = lock.final_items() if final else dev_items()
    assert _MAKE is not None
    return {"seed": seed, **evaluate(_MAKE(seed), items)}


def _summary(runs: Sequence[Dict[str, Any]], name: str, seeds: Sequence[int], final: bool, note: str) -> Dict[str, Any]:
    out = averaged(runs)
    out.update(model=name, seeds=list(seeds), test="final" if final else "practice",
               per_seed=[{k: r[k] for k in ("seed", "overall", "sections")} for r in runs])
    if final:
        lock.record_use(name, {"overall": out["overall"][0], "sections": {k: v[0] for k, v in out["sections"].items()}}, note)
    return out


def take_test(make: Callable[[int], Model], seeds: Sequence[int] = DEV_SEEDS, final: bool = False,
              workers: Optional[int] = None, note: str = "", name: Optional[str] = None, runs_too: bool = False) -> Any:
    """Mean and spread of the scores of `make(seed)` over the seeds. With `final`, on the locked items, and noted in the ledger."""
    global _MAKE
    _MAKE = make
    jobs = [(seed, final) for seed in seeds]
    if workers == 1 or len(jobs) == 1:
        runs = [_one(job) for job in jobs]
    else:
        fork = multiprocessing.get_context("fork")
        with ProcessPoolExecutor(workers or min(len(jobs), os.cpu_count() or 1), mp_context=fork) as pool:
            runs = list(pool.map(_one, jobs))
    out = _summary(runs, name or runs[0]["model"], seeds, final, note)
    return (out, runs) if runs_too else out


def show(results: Sequence[Dict[str, Any]]) -> str:
    names = [r["model"] for r in results]
    rows: List[Tuple[str, List[str]]] = []

    def row(label: str, key: str, name: str) -> None:
        cells = []
        for r in results:
            value = r[key] if name == "" else r[key].get(name)
            cells.append("-" if value is None else f"{100 * value[0]:.1f}" + (f"±{100 * value[1]:.1f}" if r["brains"] > 1 else ""))
        rows.append((label, cells))

    row("overall", "overall", "")
    for section in results[0]["sections"]:
        row(section, "sections", section)
        for part in (p for p in results[0]["parts"] if p.startswith(section + "/")):
            if len([p for p in results[0]["parts"] if p.startswith(section + "/")]) > 1:
                row("  " + part.split("/")[1], "parts", part)
    for extra in ("answers", "true", "sentence"):
        row(f"  replies: {extra}", "speaking", extra)
    rows.append(("  replies: sentence shapes", [f"{r['speaking']['different_sentence_shapes'][0]:.0f}" for r in results]))
    rows.append(("judges sentences", ["yes" if r["judges_sentences"] else "no (50)" for r in results]))
    width = max(len(label) for label, _ in rows) + 2
    lines = [" " * width + "".join(f"{n:>14s}" for n in names)]
    lines += [f"{label:{width}s}" + "".join(f"{c:>14s}" for c in cells) for label, cells in rows]
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+", choices=sorted(MODELS))
    ap.add_argument("--final", action="store_true", help="the locked final items and the final seeds; every use is recorded")
    ap.add_argument("--note", default="", help="with --final: what finished change this reports")
    ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    results = []
    wanted = list(dict.fromkeys(args.models))
    for name in wanted:
        seeds = tuple(args.seeds or _OWN_SEEDS.get(name) or (FINAL_SEEDS if args.final else DEV_SEEDS))
        if name == "pr14" and "pr14_probe" in wanted:
            continue    # the probe answers every question the same way, so one run gives both
        result, runs = take_test(MODELS[name], seeds, args.final, args.workers, args.note, name, runs_too=True)
        if name == "pr14_probe" and "pr14" in wanted:
            results.append(_summary([without_judging(r) for r in runs], "pr14", seeds, args.final, args.note))
        results.append(result)
        print(show(results), flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"test": results[0]["test"], "results": results}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
