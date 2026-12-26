# Overhearing

These scripts are historical records. Some rely on old code, local files or untrusted input. For supported commands, see the [research index](../../README.md).

## `language_test_for_overhearer.py`

```python
"""The shared language test for a brain that has only overheard talk (no lessons). python3 lt.py TALK [--final]"""
import sys, json, numpy as np
import neurogenesis.benchmarks.overhearing_benchmark as b
from neurogenesis.language_test.models import Model, words_of
from neurogenesis.language_test.run import take_test, show, DEV_SEEDS, FINAL_SEEDS
class Overheard(Model):
    name = "overheard"
    def __init__(self, seed):
        self.senses, self.rng = b._Senses(seed), np.random.default_rng(seed)
        met = list(b.CONCEPT_SPECS); self.ear = b.Overhearer.for_brain(self.senses.brain, seed)
        for i in self.rng.permutation(len(b._talk["learn"])):
            m = b._talk["learn"][i]; around = [self.senses.around(c, self.rng) for c in b.make_scene(m, met, self.rng)]
            for u in m: self.ear.overhear(u.words, around)
    def choose(self, item):
        if sorted(item.options) != sorted(item.scene): return None     # it can only point
        words = [w for s in (*item.context, item.question) for w in words_of(s)]
        at = self.ear.which(words, [self.senses.new(c, self.rng) for c in item.scene])
        return None if at is None else list(item.options).index(item.scene[at])
    def speak(self, item): return ""
if __name__ == "__main__":
    final = "--final" in sys.argv
    b._talk.update(learn=b.read_talk(sys.argv[1]))
    r = take_test(Overheard, FINAL_SEEDS if final else DEV_SEEDS, final, workers=4, note="finished: words overheard from child-directed speech" if final else "")
    print(show([r])); json.dump(r, open("/tmp/w/lt_%s.json" % ("final" if final else "dev"), "w"), indent=1)
    print({k: v for k, v in r.get("topics", {}).items() if "world/" in k})
```
