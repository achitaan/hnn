"""
Talking about real photos with the brain that has every skill, in sentences no lesson used.

Every brain is shown photos it never saw and is asked in plain English. All of it goes through `Mind.say`:

  either       "is it a dog , a cat , ... or a bird ?", ten things of which one is there (guessing 10%)
  seen_alone   the same trials without any language: which of the ten words fits best. The upper limit for `either`
  there        "is there a dog ?", half of them yes (guessing 50%)
  which        "which picture has a dog ?", one of four photos (guessing 25%)
  say          "what do you see ?": how many of the content words of its sentence one of five people used, against
               the same sentence with another photo (`say_luck`)
  feel         "is it cold ?" about a photo of snow, which it knows by touch but is not told that it sees (guessing 50%, and more by always
               thinking of the same thing, since these have much in common: see `wiped`); `feel_right_thing`: that it speaks of snow then;
               `feel_admits_nothing`: that it does not know, about photos with nothing it ever touched
  means        "is there a zorp ?" after "a zorp is a dog ." (guessing 50%)
  called_*     an invented word said of five photos ("this is a zorp ."), then "is there a zorp ?" and "which one
               has a zorp ?" about others. `_named`: things it already has a word for; `_unnamed`: things it has no single word for

Something counts as there for `either` and `seen_alone` if COCO marked it, as in `benchmark`; for all others if it
is marked and two of five people mention it, and as not there if it is not marked and nobody does.

    whole      the brain with photos
    never      the same brain without them
    wiped      its words lost what they had to do with photos
    swapped    every word is tied to what belongs to another one (`say` stays, as the `Talker` goes by neurons, not by words)
    talk       ten-turn conversations about other things, said while a photo is in view (`talk_with_photo`) and without one

Seeds follow `fair_benchmark`. DEV_SEEDS see COCO's `dev` half in DEV wordings, FINAL_SEEDS the `fresh` photos in FINAL ones.
Needs brains saved by `mind.benchmark` (--minds) and by `photos.benchmark --keep` and `photos.tell --talk` (--photos).
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # one process per core instead

import argparse
import copy
import json
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.conversation.benchmark import evaluate
from neurogenesis.mind.mind import Mind
from neurogenesis.photos import held_out_asking
from neurogenesis.photos.asking import PhotoTalk
from neurogenesis.photos.held_out_asking import KNOWN_THINGS, THINGS, UNNAMED
from neurogenesis.photos.talking_benchmark import LITTLE
from neurogenesis.photos.words import said_about
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS, FINAL_SEEDS
from neurogenesis.world.photo_world import Photos, load, words_of
from neurogenesis.world.sensory_world import CONCEPT_SPECS

CONDITIONS = ("whole", "never", "wiped", "swapped")
PLACES = ("first", "second", "third", "fourth")
OPPOSITES = (("hot", "cold"), ("soft", "hard"), ("smooth", "rough"), ("wet", "dry"), ("loud", "quiet"))
SHOWN = 5           # photos of which a new word is said


def article(noun: str) -> str:
    return f"{'an' if noun[0] in 'aeiou' else 'a'} {noun}"


def say_with(wording: str, **slots: str) -> str:
    text = wording.format(**slots)
    return re.sub(r"\ba (?=[aeiou])", "an ", text)


def mentions(captions: Sequence[Sequence[str]], names: Sequence[str]) -> np.ndarray:
    """How many of the people who described each photo used one of these names."""
    said = re.compile(rf"\b(?:{'|'.join(names)})\b")
    return np.array([sum(bool(said.search(c.lower())) for c in photo) for photo in captions])


class Marked:
    """What is in the photos, only for marking."""

    def __init__(self, photos: Photos):
        self.photos = photos
        self.kind = {k: i for i, k in enumerate(photos.kinds)}
        self._sides: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    def sides(self, noun: str) -> Tuple[np.ndarray, np.ndarray]:
        """Photos where it clearly is, and where it clearly is not."""
        if noun not in self._sides:
            there = self.photos.objects[:, self.kind[noun]]
            said = mentions(self.photos.captions, (noun, THINGS.get(noun, noun + "s")))
            self._sides[noun] = np.flatnonzero(there & (said >= 2)), np.flatnonzero(~there & (said == 0))
        return self._sides[noun]


class Examiner:
    def __init__(self, mind: Mind, seed: int, final: bool, each: int):
        self.mind, self.seed, self.each = mind, seed, each
        self.rng = np.random.default_rng([seed, 11])
        self.words = held_out_asking.FINAL if final else held_out_asking.DEV
        self.test = Marked(load("fresh" if final else "dev"))
        self.log: List[Tuple[str, str, str, bool]] = []

    def phrase(self, group: str, **slots: str) -> str:
        return say_with(str(self.rng.choice(self.words[group])), **slots)

    def about(self, noun: str) -> Dict[str, str]:
        return {"n": noun, "ns": THINGS.get(noun, noun + "s")}

    def show(self, which: Sequence[int], photos: Optional[Photos] = None) -> None:
        if self.mind.photos is None:
            self.mind.start_over()
        else:
            self.mind.look_at((photos or self.test.photos).pictures[np.asarray(which)])

    def ask(self, part: str, text: str, right: Any) -> bool:
        reply = self.mind.say(text)
        if reply.simultaneous_count:
            raise AssertionError("simultaneous spikes while talking about photos")
        ok = bool(right(reply.text.split()))
        self.log.append((part, text, reply.text, ok))
        return ok

    # -- One part each ----------------------------------------------------------------
    def either(self) -> Dict[str, float]:
        photos, talked, alone = self.test.photos, [], []
        nouns = [n for n in THINGS if photos.objects[:, self.test.kind[n]].any()]
        there = photos.objects[:, [self.test.kind[n] for n in nouns]]
        for j, noun in enumerate(nouns):
            for i in self.rng.choice(np.flatnonzero(there[:, j]), self.each):
                others = [nouns[k] for k in self.rng.choice(np.flatnonzero(~there[i]), 9, replace=False)]
                options = [str(x) for x in self.rng.permutation([noun, *others])]
                self.show([i])
                *most, last = map(article, options)
                wording = str(self.rng.choice(self.words["either"]))
                talked.append(self.ask("either", wording.format(list=f"{' , '.join(most)} or {last}"),
                                       lambda said: noun in said and not set(others) & set(said)))
                seen = self.mind.photos
                if seen is not None:
                    fit = [seen.fits[0][seen.words.index[n]] if n in seen.words.index else -np.inf for n in options]
                    alone.append(options[int(np.argmax(fit))] == noun)
        return {"either": float(np.mean(talked)), **({"seen_alone": float(np.mean(alone))} if alone else {})}

    def _is_there(self, part: str, noun: str, slots: Dict[str, str], n: int) -> List[bool]:
        out = []
        for side, start in zip(self.test.sides(noun), ("yes", "no")):
            for i in self.rng.choice(side, n):
                self.show([i])
                out.append(self.ask(part, self.phrase("there", **slots), lambda said: said[:1] == [start]))
        return out

    def _which(self, part: str, noun: str, slots: Dict[str, str], n: int) -> List[bool]:
        out = []
        for _ in range(n):
            yes, no = self.test.sides(noun)
            order = self.rng.permutation([self.rng.choice(yes), *self.rng.choice(no, 3, replace=False)])
            place = next(p for p, i in zip(PLACES, order) if i in yes)
            self.show(order)
            out.append(self.ask(part, self.phrase("which", **slots), lambda said: [p for p in PLACES if p in said] == [place]))
        return out

    def there(self) -> Dict[str, float]:
        by = {n: self._is_there("there", n, self.about(n), self.each // 2) for n in THINGS}
        half = self.each // 2
        return {"there": float(np.mean([x for v in by.values() for x in v])),
                "there_yes": float(np.mean([v[:half] for v in by.values()])), "there_no": float(np.mean([v[half:] for v in by.values()]))}

    def which(self) -> Dict[str, float]:
        return {"which": float(np.mean([x for n in THINGS for x in self._which("which", n, self.about(n), self.each)]))}

    def say(self, n: int = 200) -> Dict[str, float]:
        photos = self.test.photos
        shown = self.rng.choice(len(photos), n, replace=False)
        used = [{w for c in photos.captions[i] for w in words_of(c)} for i in shown]
        hit, luck, total = 0, 0, 0
        for k, i in enumerate(shown):
            self.show([i])
            self.ask("say", self.phrase("say"), lambda said: bool(({*said} - LITTLE) & used[k]))
            content = [w for w in words_of(self.log[-1][2]) if w not in LITTLE and w not in ("see", "do", "not", "understand", "i")]
            hit += sum(w in used[k] for w in content)
            luck += sum(w in used[k - 1] for w in content)
            total += len(content)
        return {"say": hit / max(1, total), "say_luck": luck / max(1, total), "say_words": total / n}

    def feel(self, n: int = 30) -> Dict[str, float]:
        out, named = {}, []
        for thing, names in KNOWN_THINGS.items():
            shown = np.flatnonzero(mentions(self.test.photos.captions, names) >= 3)
            others = np.flatnonzero(sum(mentions(self.test.photos.captions, x) for k, x in KNOWN_THINGS.items() if k != thing) == 0)
            is_so = CONCEPT_SPECS[thing].attributes
            asked = [(q, q in is_so) for pair in OPPOSITES if len({*pair} & {*is_so}) == 1 for q in pair]
            right = []
            for i in self.rng.choice(np.intersect1d(shown, others), n):
                q, yes = asked[int(self.rng.integers(len(asked)))]
                self.show([i])
                right.append(self.ask(f"feel {thing}", self.phrase("feel", q=q), lambda said: {"yes", "no"} & {*said} == {"yes" if yes else "no"}))
                named.append(thing in self.log[-1][2].split())
            out[f"feel_{thing}"] = float(np.mean(right))
        # Of photos with nothing it ever touched it should not claim to know
        nothing = np.flatnonzero(sum(mentions(self.test.photos.captions, x) for x in (*KNOWN_THINGS.values(), ("fire", "wood", "wooden"))) == 0)
        humble = []
        for i in self.rng.choice(nothing, 2 * n):
            self.show([i])
            humble.append(self.ask("feel nothing", self.phrase("feel", q=str(self.rng.choice(np.ravel(OPPOSITES)))), lambda said: not {"yes", "no"} & {*said}))
        return {"feel": float(np.mean(list(out.values()))), "feel_right_thing": float(np.mean(named)), **out, "feel_admits_nothing": float(np.mean(humble))}

    def _learned(self) -> Tuple[Any, ...]:
        seen = self.mind.photos
        return () if seen is None else (copy.deepcopy(seen.new), dict(seen.stands_for))

    def _unlearn(self, before: Tuple[Any, ...]) -> None:
        if before:
            self.mind.photos.new, self.mind.photos.stands_for = copy.deepcopy(before[0]), dict(before[1])

    def invent(self) -> str:
        return "".join(str(self.rng.choice(list(x))) for x in ("bdfgkmptvz", "aeiou", "rlnv", "aeiou", "bdgmtz"))

    def means(self) -> Dict[str, float]:
        out, before = [], self._learned()
        for noun in THINGS:
            word = self.invent()
            self.show([0])
            self.mind.say(self.phrase("means", w=word, n=noun))
            out += self._is_there("means", noun, {"n": word, "ns": word}, 1)
            self._unlearn(before)
        return {"means": float(np.mean(out))}

    def called(self, taught: str = "rightly", each: int = 5) -> Dict[str, float]:
        """`taught`: rightly, wrongly (photos of something else) or never."""
        lessons, out = Marked(load("talk")), {}
        before = self._learned()
        rng = np.random.default_rng([self.seed, 12])
        for group, kinds in (("named", [str(k) for k in rng.choice(list(THINGS), 12, replace=False)]), ("unnamed", list(UNNAMED))):
            there, which = [], []
            for k, kind in enumerate(kinds):
                word = self.invent()
                shown = {"rightly": kind, "wrongly": kinds[k - 1]}.get(taught)
                for i in rng.choice(lessons.sides(shown)[0], SHOWN, replace=False) if shown else ():
                    self.show([i], lessons.photos)
                    self.mind.say(self.phrase("called", w=word))
                there += self._is_there(f"called {group}", kind, {"n": word, "ns": word}, each)
                which += self._which(f"called {group}", kind, {"n": word, "ns": word}, each)
                self._unlearn(before)
            out[f"called_there_{group}"], out[f"called_which_{group}"] = float(np.mean(there)), float(np.mean(which))
        return out


def talk_as_before(mind: Mind, seed: int, final: bool) -> Dict[str, float]:
    """The same conversations with and without a photo in view."""
    photo = load("fresh" if final else "dev").pictures[:1]
    out = {}
    for name, look in (("without_photo", False), ("with_photo", True)):
        def start(look: bool = look):
            fresh = copy.deepcopy(mind)
            fresh.look_at(photo) if look else fresh.start_over()
            return lambda text: fresh.say(text).text
        out[f"talk_{name}"] = evaluate(start, seed, "third" if final else "second", 40)["every turn"]
    return out


def get_mind(seed: int, minds: Path, brains: Path) -> Mind:
    """The brain with every skill, taught to talk about photos (kept next to its photo part)."""
    mind, kept = Mind.load(minds / f"{seed}-all.npz"), brains / f"{seed}-asks.npz"
    if not kept.exists():
        PhotoTalk.raised_on(brains / f"after{seed}.npz", mind.listener, seed).save(kept)
    mind.photos = PhotoTalk.load(kept, mind.listener)
    return mind


def prepare(job: Tuple[int, Path, Path]) -> None:
    get_mind(*job)


def run_seed(seed: int, condition: str, final: bool, minds: Path, brains: Path, parts: Sequence[str], each: int) -> Dict[str, Any]:
    begun = time.time()
    mind = get_mind(seed, minds, brains)
    if condition == "never":
        mind.photos = None
    elif condition == "wiped":
        mind.photos.words.forget()
    elif condition == "swapped":
        mind.photos.words.mix_up(seed)
    examiner = Examiner(mind, seed, final, each)
    scores: Dict[str, float] = {}
    for part in parts:
        if part == "called":
            scores.update(examiner.called())
            if condition == "whole":
                for taught in ("wrongly", "never"):
                    scores.update({f"{k}_{taught}": v for k, v in examiner.called(taught).items()})
        elif part == "talk":
            if condition == "whole":
                scores.update(talk_as_before(mind, seed, final))
        else:
            scores.update(getattr(examiner, part)())
    return {"seed": seed, "condition": condition, "scores": scores, "seconds": time.time() - begun, "log": examiner.log}


PARTS = ("either", "there", "which", "say", "feel", "means", "called", "talk")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="*")
    parser.add_argument("--conditions", nargs="*", default=list(CONDITIONS), choices=CONDITIONS)
    parser.add_argument("--parts", nargs="*", default=list(PARTS), choices=PARTS)
    parser.add_argument("--minds", type=Path, required=True)
    parser.add_argument("--photos", type=Path, required=True)
    parser.add_argument("--each", type=int, default=10, help="trials per thing")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--log", type=Path, help="write every question and reply here")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    runs: List[Dict[str, Any]] = []
    seeds = args.seeds or (FINAL_SEEDS if args.final else DEV_SEEDS)
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(prepare, [(s, args.minds, args.photos) for s in seeds]))
        jobs = [pool.submit(run_seed, s, c, args.final, args.minds, args.photos, args.parts, args.each)
                for s in seeds for c in args.conditions]
        for job in as_completed(jobs):
            r = job.result()
            log = r.pop("log")
            if args.log:
                with open(args.log, "a") as f:
                    f.writelines(json.dumps([r["seed"], r["condition"], *x]) + "\n" for x in log)
            runs.append(r)
            print(r["condition"], r["seed"], {k: round(v, 3) for k, v in r["scores"].items()}, f"{r['seconds']:.0f} s", flush=True)
    runs.sort(key=lambda r: (CONDITIONS.index(r["condition"]), r["seed"]))
    summary = {}
    for c in dict.fromkeys(r["condition"] for r in runs):
        mine = [r["scores"] for r in runs if r["condition"] == c]
        summary[c] = {k: {"mean": float(np.mean([s[k] for s in mine])), "std": float(np.std([s[k] for s in mine], ddof=1)) if len(mine) > 1 else 0.0} for k in mine[0]}
        print(c, len(mine), {k: f"{v['mean']:.3f}±{v['std']:.3f}" for k, v in summary[c].items()})
    if args.out:
        args.out.write_text(json.dumps({"summary": summary, "runs": runs}, indent=1))


if __name__ == "__main__":
    main()
