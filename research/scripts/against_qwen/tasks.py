"""The same questions for a brain and for a language model that reads."""
import json, re, zipfile
import numpy as np
from neurogenesis.language_test import world as w
from neurogenesis.transformer.episodes import build_reasoning_datasets, expected_action_attributes, format_grounded_response, concept_sensory_profile
from neurogenesis.transformer.word_learning import ALL_KINDS, build_word_lessons, related_slots
from neurogenesis.transformer.fair_benchmark import _actions_for, build_fair_questions
from neurogenesis.world.sensory_world import CONCEPT_SPECS, CORE_CONCEPTS, ATTRIBUTE_WORDS
ACT = {"taste_bite": "biting or tasting", "touch_feel": "touching", "look_see": "looking at", "listen_hear": "listening to", "safety_check": "whether it is safe:"}

def facts():
    """What the brain knows about its 24 things, as a list: everything the tests take to be true."""
    out = []
    for t in CORE_CONCEPTS:
        p = concept_sensory_profile(CONCEPT_SPECS[t])
        yes = [q for q in ATTRIBUTE_WORDS if p[q] >= 0.7]; no = [q for q in ATTRIBUTE_WORDS if p[q] <= 0.25]
        out.append(f"{t}: is {', '.join(yes)}; is not {', '.join(no)}")
    return "\n".join(out)

SHORT = {"taste_bite": "taste", "touch_feel": "touch", "look_see": "look", "listen_hear": "listen", "safety_check": "safe?"}
def descriptions(without=()):
    out = []
    for t in CORE_CONCEPTS:
        said = [f"{SHORT[a]}: \"{format_grounded_response(t, a, expected_action_attributes(CONCEPT_SPECS[t], a, max_k=2))}\"" for a in _actions_for(t) if (t, a) not in without]
        out.append(f"{t} - " + " ".join(said))
    return "\n".join(out)

def combined_questions(seed, n):        # as in PR 34's operations_benchmark
    train = build_reasoning_datasets(seed=seed)["train"]; rng = np.random.default_rng(seed + 71_000)
    said = {"rel_adjacent": ("next to", "beside", "near", "adjacent to"), "rel_left": ("left of", "before"), "rel_right": ("right of", "after")}
    out = {}
    def add(kind, lesson, phrase, target):
        start = re.search(r"the (one that is|\w+ not \w+ one|not \w+ one|\w+ one)", lesson.question).start()
        q = f"{lesson.question[:start]}the one {phrase} {lesson.question[start:]}"
        if len(out.setdefault(kind, [])) < n: out[kind].append((lesson.scene, q, target))
    for base in ("not", "quality_not"):
        for q in build_word_lessons(train, 6 * n, seed, (base,), held_out=True):
            size = len(q.scene)
            for relation in ("rel_adjacent", str(rng.choice(["rel_left", "rel_right"]))):
                found = related_slots(relation, q.target_slot, size)
                if size > 2 and len(found) == 1:
                    add(f"{'next_to' if relation == 'rel_adjacent' else 'left_or_right_of'}_{base}", q, str(rng.choice(said[relation])), found[0])
    for q in build_word_lessons(train, 6 * n, seed, ("quality",), held_out=True):
        for relation, step in (("rel_left", -2), ("rel_right", 2)):
            if 0 <= q.target_slot + step < len(q.scene):
                first, second = rng.choice(said[relation], 2)
                add("left_of_left_of", q, f"{first} the one {second}", q.target_slot + step)
    return out

def which_one(seed, per_kind=20):
    """(kind, scene, sentence, place of the thing meant)"""
    train = build_reasoning_datasets(seed=seed)["train"]
    kinds = ("quality", "position", "two_qualities", "not", "quality_not", "relation")
    rows = [(q.kind, q.scene, q.question, q.target_slot) for q in build_word_lessons(train, per_kind * len(kinds), seed, kinds, held_out=True)]
    return rows + [(k, *r) for k, v in combined_questions(seed, per_kind).items() for r in v]

def withheld(seed, fold, folds=4):      # as in fair_benchmark.untold_learners
    combos = [(c, a) for c in CORE_CONCEPTS for a in _actions_for(c)]
    order = np.random.default_rng(seed + 80_000).permutation(len(combos))
    return {combos[int(i)] for i in order[fold::folds]}

def never_told(seed, fold):
    held = withheld(seed, fold)
    return held, [q for q in build_fair_questions(seed, CORE_CONCEPTS, CORE_CONCEPTS) if (q.target_noun, q.action_mode) in held]

def science(which, n, seed=0):
    z = zipfile.ZipFile("/tmp/data/ARC-V1-Feb2018.zip")
    rows = [json.loads(l) for l in z.read(f"ARC-V1-Feb2018-2/ARC-{which}/ARC-{which}-Test.jsonl").splitlines()]
    pick = np.random.default_rng(seed).permutation(len(rows))[:n]
    out = []
    for i in pick:
        q = rows[int(i)]["question"]; labels = [c["label"] for c in q["choices"]]
        out.append((q["stem"], [c["text"] for c in q["choices"]], labels.index(rows[int(i)]["answerKey"])))
    return out
