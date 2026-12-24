"""
The grounded, talking brain takes the project's shared language test.

The test lives in `neurogenesis/language_test`, on the branch of its own pull request; without that folder this
module does nothing. Its scenes consist of the older world's 24 things. They are shown here as
drawn pictures with the feel, taste and sound that `CONCEPT_SPECS` gives them, painted if the
test takes them to be of one colour, or of others than the picture. The brain names what it sees by itself; it is not
told. It does not judge whether sentences are English, which counts as guessing.

With `--whole` the test goes to the `Whole` brain instead, which is told what is in view, like the talking
brain by itself, and which does judge sentences.

    python -m neurogenesis.grounding.language_test [--whole] [--final --note "..."] [--out FILE]
"""

from __future__ import annotations

import argparse
import copy
import json
from typing import Sequence

import numpy as np

from neurogenesis.grounding.brain import GroundedBrain
from neurogenesis.grounding.talk import Talk
from neurogenesis.world.everyday_things import USUAL_COLOR
from neurogenesis.world.everyday_world import _SOUND, _TASTE, _TOUCH, PAINTS, EverydayWorld, Thing
from neurogenesis.world.sensory_world import CONCEPT_SPECS


def as_thing(word: str, seed: int) -> Thing:
    spec = CONCEPT_SPECS[word]
    values = {**dict(zip(_TOUCH, spec.touch)), **dict(zip(_TASTE, spec.taste)), **dict(zip(_SOUND, spec.sound))}
    colors = [c for c in spec.attributes if c in PAINTS]
    paint = colors[0] if len(colors) == 1 or colors and USUAL_COLOR.get(word) not in (None, *colors) else None
    return Thing(word, values, paint=paint, dirt=0.15, seen_as=seed)


def test_taker(seed: int):
    from neurogenesis.language_test.models import Model

    class Grounded(Model):
        name = "grounded_talk"

        def __init__(self, talk: Talk):
            self.talk, self.before, self.rng = talk, talk.remember(), np.random.default_rng(seed)

        def reply(self, scene: Sequence[str], context: Sequence[str], text: str) -> str:
            self.talk.forget_since(self.before)       # what one question teaches does not leak into the next
            self.talk.look([as_thing(w, int(self.rng.integers(2**31))) for w in scene])
            said = ""
            for sentence in (*context, text):
                said = self.talk.say(sentence)
            return said

    return Grounded(Talk(GroundedBrain(EverydayWorld(seed), seed).grow_up(), seed).learn())


def whole_test_taker(seed: int):
    from neurogenesis.grounding.whole_benchmark import whole_brain
    from neurogenesis.language_test.models import Model, shown

    class Both(Model):
        name = "whole"

        def __init__(self, whole):
            self.whole, self.before = whole, whole.talk.remember()

        def reply(self, scene: Sequence[str], context: Sequence[str], text: str) -> str:
            self.whole.talk.forget_since(self.before)       # what one question teaches does not leak into the next
            whole = copy.deepcopy(self.whole)
            whole.start_over()
            return [whole.say(sentence) for sentence in (shown(scene), *context, text)][-1]

        def judge(self, sentences: Sequence[str]):
            return self.whole.judge(sentences)

    return Both(whole_brain(seed))


def main() -> None:
    from neurogenesis.language_test.run import DEV_SEEDS, FINAL_SEEDS, show, take_test

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--whole", action="store_true", help="the brain that also has the talking half")
    parser.add_argument("--final", action="store_true", help="the locked final items; every use is recorded")
    parser.add_argument("--note", default="")
    parser.add_argument("--out")
    args = parser.parse_args()
    result = take_test(whole_test_taker if args.whole else test_taker, FINAL_SEEDS if args.final else DEV_SEEDS, args.final, note=args.note, name="whole" if args.whole else "grounded_talk")
    print(show([result]))
    print("\n".join(f"{100 * v[0]:6.1f}  {k}" for k, v in result["topics"].items() if "/world/" in k and not k.startswith("grammar")))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
