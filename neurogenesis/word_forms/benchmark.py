"""
Does the brain learn how words change, the way children do?

A brain hears words with their forms one after another, as often as people use them in films
("got" often, "sought" rarely), and is asked now and then along the way. Words kept from it, whole
families of forms at a time, and made-up words show whether it learned endings or a list.

  held-out words   real words never heard in any form ("lantern", many)
  made-up words    invented ("wug", many), against the spelling rules of English; and Berko's own from 1958
  exceptions       words like "go" and "mouse": said right ("went"), with a rule ("goed") or otherwise

Compared with always using the commonest change for a meaning, and with copying the heard word that
ends most alike. Tune on DEV_SEEDS, whose held-out words are not those of FINAL_SEEDS.

    python3 -m neurogenesis.word_forms.benchmark
    python3 -m neurogenesis.word_forms.benchmark --final --out results/word_forms_final.json
"""

from __future__ import annotations

import argparse
import json
import os
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, DefaultDict, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from neurogenesis.transformer.fair_benchmark import DEV_SEEDS, FINAL_SEEDS
from neurogenesis.word_forms.lessons import load_forms, stream
from neurogenesis.word_forms.word_forms import MEANINGS, Example, WordForms, apply, difference, shape

HEARD = 20_000     # as many as `learn_word_forms`
ASK_AT = (250, 500, 1000, 2000, 4000, 7000, 10_000, 15_000, 20_000)

# Berko (1958), "The child's learning of English morphology", with the answer adults give in writing
BERKO: Tuple[Tuple[str, str, Tuple[str, ...]], ...] = (
    ("wug", "many", ("wugs",)), ("lun", "many", ("luns",)), ("tor", "many", ("tors",)), ("heaf", "many", ("heafs", "heaves")),
    ("cra", "many", ("cras",)), ("tass", "many", ("tasses",)), ("gutch", "many", ("gutches",)), ("kazh", "many", ("kazhes",)),
    ("niz", "many", ("nizzes", "nizes")), ("spow", "before", ("spowed",)), ("rick", "before", ("ricked",)), ("mot", "before", ("motted",)),
    ("bod", "before", ("bodded",)), ("gling", "before", ("glinged", "glang", "glung")), ("bing", "before", ("binged", "bang", "bung")),
    ("zib", "going on", ("zibbing",)), ("zib", "who does", ("zibber",)), ("naz", "now", ("nazzes", "nazes")), ("loodge", "now", ("loodges",)),
)


def by_rule(word: str, meaning: str) -> str:
    """How English spells the regular form of a word of one beat (or any that is not doubled)."""
    s = shape(word)
    doubles = len(word) > 2 and s.endswith("vc") and not s.endswith("vvc") and word[-1] not in "wxy" and s.count("v") == 1
    if meaning in ("many", "now"):
        if s.endswith("cv") and word.endswith("y"):
            return word[:-1] + "ies"
        return word + ("es" if word.endswith(("s", "x", "z", "ch", "sh")) else "s")
    end = {"before": "ed", "going on": "ing", "who does": "er", "more": "er", "most": "est"}[meaning]
    if meaning == "going on":
        if word.endswith("e") and not word.endswith(("ee", "oe", "ye")):
            return word[:-1] + end
    elif word.endswith("e"):
        return word + end[1:]
    elif s.endswith("cv") and word.endswith("y"):
        return word[:-1] + "i" + end
    return word + (word[-1] if doubles else "") + end


def is_exception(e: Example) -> bool:
    """Neither regular nor merely a matter of whether a letter is doubled or left out ("visited", "potatoes")."""
    rule = by_rule(e.base, e.meaning)
    allowed = {rule, by_rule(e.base, "before") if e.meaning == "before" else rule}
    if e.meaning == "who does":
        return not e.form.endswith(("er", "or"))
    ends = {"many": ("s", "es"), "now": ("s", "es"), "before": ("ed", e.base[-1] + "ed"), "going on": ("ing", e.base[-1] + "ing"),
            "more": ("er", e.base[-1] + "er"), "most": ("est", e.base[-1] + "est")}[e.meaning]
    return e.form not in allowed | {e.base + x for x in ends}


def with_rule(base: str, meaning: str) -> Set[str]:
    """Every way of putting the regular ending on, however clumsily: "goed", "runed", "runned"."""
    end = {"many": "s", "now": "s", "before": "ed"}[meaning]
    return {base + end, base + "es" if end == "s" else base + base[-1] + "ed", by_rule(base, meaning), base + "d" if base.endswith("e") else base + end}


def split(forms: Sequence[Tuple[Example, int]], final: bool) -> Tuple[List[Tuple[Example, int]], List[Example]]:
    """
    Words to hear, and held-out words. Words held out for the other kind of seeds are left out of
    both. The first version was reported on fold 0, which is for tuning since.
    """
    folds = [zlib.crc32(e.base.encode()) % 10 for e, _ in forms]
    return [x for x, k in zip(forms, folds) if k > 2], [e for (e, _), k in zip(forms, folds) if (k == 2 if final else k < 2)]


def made_up(seed: int, n: int, real: Set[str]) -> List[str]:
    rng = np.random.default_rng(seed + 77)
    onsets = "b bl br ch cl cr d dr f fl fr g gl gr h j k kl l m n p pl pr r s sh sk sl sm sn sp spl st str t th tr v w z".split()
    codas = "b ck d ff g ll m n nd nk mp p rk rn sh ss st t tch x zz ft lp ng rm nge ve ze te ke ne".split()
    out: List[str] = []
    while len(out) < n:
        w = str(rng.choice(onsets)) + str(rng.choice(list("aeiou"))) + str(rng.choice(codas))
        if rng.random() < 0.15:
            w += "y" if not w.endswith("e") else ""
        if w not in real and w not in out:
            out.append(w)
    return out


class Copying:
    """The change of the heard word that ends most alike, or the commonest one for the meaning."""

    def __init__(self, heard: Set[Example], commonest_only: bool = False):
        self.best: Dict[Tuple[str, str], Counter] = defaultdict(Counter)
        for e in heard:
            for k in range(1 if commonest_only else len(e.base) + 1):
                self.best[(e.meaning, e.base[len(e.base) - k:])][difference(e.base, e.form)] += 1

    def say(self, words: Sequence[Tuple[str, str]]) -> List[Optional[str]]:
        out = []
        for w, m in words:
            said = None
            for k in range(len(w), -1, -1):
                for change, _ in self.best.get((m, w[len(w) - k:]), Counter()).most_common():
                    said = said or apply(change, w)
            out.append(said)
        return out


def grow_up(seed: int, heard: int = HEARD, final: bool = False, itself: Optional[int] = None) -> Dict[str, Any]:
    forms = load_forms()
    lessons, unheard = split(forms, final)
    brain = WordForms(seed)
    if itself is not None:
        brain.ITSELF = itself
    exceptions = [e for e, _ in lessons if e.meaning in ("many", "before") and is_exception(e)]
    regular = [e for e in unheard if not is_exception(e)]
    odd = [e for e in unheard if is_exception(e)]
    met: Counter = Counter()
    path, before_heard = [], Counter()
    history: DefaultDict[Example, List[str]] = defaultdict(list)
    said_first: Dict[str, List[Tuple[int, str]]] = {w: [] for w in ("go", "teach", "mouse", "child", "foot", "run", "eat", "come", "bring", "fall")}
    watched = [e for e in exceptions if e.base in said_first]
    n = 0
    for batch in stream(lessons, heard, seed):
        brain.hear(batch)
        met.update(batch)
        n += len(batch)
        for e, form in zip(watched, brain.say([(e.base, e.meaning) for e in watched])):
            log = said_first[e.base]
            if not log or log[-1][1] != form:
                log.append((n, form))
        if len(path) < len(ASK_AT) and n >= min(ASK_AT[len(path)], heard):
            said = brain.say([(e.base, e.meaning) for e in exceptions])
            count = Counter()
            for e, form in zip(exceptions, said):
                how = "right" if form == e.form else "rule" if form in with_rule(e.base, e.meaning) else "other"
                if met[e]:
                    count[how] += 1
                    count["right_by_use"] += met[e] * (how == "right")
                    count["rule_by_use"] += met[e] * (how == "rule")
                    count["use"] += met[e]
                    history[e].append(how)
                else:
                    before_heard[how] += 1
            total = max(1, count["right"] + count["rule"] + count["other"])
            new = brain.say([(e.base, e.meaning) for e in regular])
            path.append({
                "heard": n, "exceptions_met": total, **{k: count[k] / total for k in ("right", "rule", "other")},
                "rule_by_use": count["rule_by_use"] / max(1, count["use"]),
                "held_out": float(np.mean([a == e.form for a, e in zip(new, regular)])),
                "changes": len(brain.changes),
            })
    real = {e.base for e, _ in forms} | {e.form for e, _ in forms}
    invented = [(w, m) for w in made_up(seed + 5000 * final, 60, real) for m in MEANINGS]
    held = {"brain": brain, "copying": Copying(set(met)), "commonest": Copying(set(met), True)}
    out: Dict[str, Any] = {"seed": seed, "path": path, "said_first": said_first, "kinds_met": len(met)}
    for name, who in held.items():
        said = who.say([(e.base, e.meaning) for e in regular])
        ok = [a == e.form for a, e in zip(said, regular)]
        row = {f"held_out/{m}": float(np.mean([x for x, e in zip(ok, regular) if e.meaning == m])) for m in MEANINGS}
        row["held_out"] = float(np.mean(ok))
        said = who.say([(e.base, e.meaning) for e in odd])
        row["held_out_exceptions"] = float(np.mean([a == e.form for a, e in zip(said, odd)]))
        said = who.say(invented)
        ok = [a == by_rule(*x) for a, x in zip(said, invented)]
        row.update({f"made_up/{m}": float(np.mean([a for a, x in zip(ok, invented) if x[1] == m])) for m in MEANINGS})
        row["made_up"] = float(np.mean(ok))
        said = who.say([(w, m) for w, m, _ in BERKO])
        row["berko"] = float(np.mean([a in good for a, (_, _, good) in zip(said, BERKO)]))
        out[name] = row
        if name == "brain":
            out["berko_said"] = {f"{w} ({m})": a for a, (w, m, _) in zip(said, BERKO)}
            wrong = [(w, m, a) for a, (w, m) in zip(brain.say(invented), invented) if a != by_rule(w, m)]
            out["made_up_wrong"] = wrong[:40]
            wrong = [(*e, a) for a, e in zip(brain.say([(e.base, e.meaning) for e in regular]), regular) if a != e.form]
            out["held_out_wrong"] = wrong[:60]
            mix = brain.say([(e.base, e.meaning) for e in exceptions])
            out["exceptions_wrong"] = [(*e, a, met[e]) for a, e in zip(mix, exceptions) if a != e.form and met[e]]
    out["before_heard"] = {k: before_heard[k] / max(1, sum(before_heard.values())) for k in ("right", "rule", "other")}
    runs = [h for h in history.values() if h[-1] == "right"]
    out["exceptions_learned"] = len(runs)
    out["rule_then_right"] = float(np.mean(["rule" in h for h in runs]))
    out["right_rule_right"] = float(np.mean([any(a == "right" and "rule" in h[i:] for i, a in enumerate(h)) for h in runs]))
    if not brain.sorter.net.verify_dales_law():
        raise AssertionError("Dale's law is broken")
    return out


def _job(job: Tuple[int, int, bool, Optional[int]]) -> Dict[str, Any]:
    return grow_up(*job)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true", help="report on the reserved final seeds and words")
    ap.add_argument("--heard", type=int, default=HEARD, help="words heard")
    ap.add_argument("--itself", type=int, help="cells that know each word itself (0: none)")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    seeds = FINAL_SEEDS if args.final else DEV_SEEDS
    with ProcessPoolExecutor(args.workers or os.cpu_count() or 1) as pool:
        rows = list(pool.map(_job, [(s, args.heard, args.final, args.itself) for s in seeds]))
    names = ("brain", "copying", "commonest")
    summary = {w: {k: [round(float(f([r[w][k] for r in rows])), 4) for f in (np.mean, np.std)] for k in rows[0][w]} for w in names}
    print(f"{'':24s}" + "".join(f"{w:>13s}" for w in names))
    for k in summary["brain"]:
        print(f"{k:24s}" + "".join(f"{100 * summary[w][k][0]:7.1f}±{100 * summary[w][k][1]:4.1f} " for w in names))
    path = [{k: round(float(np.mean([r["path"][i][k] for r in rows])), 4) for k in rows[0]["path"][0]} for i in range(len(rows[0]["path"]))]
    print("exceptions already met, by words heard:")
    for p in path:
        print("  ", *(f"{k} {v:g}" for k, v in p.items()))
    extra = {k: round(float(np.mean([r[k] for r in rows])), 4) for k in ("exceptions_learned", "rule_then_right", "right_rule_right", "kinds_met")}
    extra["before_heard"] = {k: round(float(np.mean([r["before_heard"][k] for r in rows])), 4) for k in rows[0]["before_heard"]}
    print(extra)
    for r in rows[:2]:
        print({w: " ".join(f"{f}@{t}" for t, f in log) for w, log in r["said_first"].items()})
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"seeds": list(seeds), "heard": args.heard, "summary": summary, "path": path, "exceptions": extra, "per_seed": rows}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
