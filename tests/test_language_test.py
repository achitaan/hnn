"""The shared language test: its questions are sound, its scoring is right, and its final items stay locked away."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from neurogenesis.language_test import items as it
from neurogenesis.language_test import lessons, lock, scoring
from neurogenesis.language_test import world as w
from neurogenesis.language_test.models import Chance, Model, said_option, words_of
from neurogenesis.language_test.run import take_test


def _frames(*tables):
    return {frame for table in tables for frames in table.values() for frame in frames}


class Knowing(Model):
    """Answers from the truth table, in whole sentences: what a perfect score looks like."""
    name = "knowing"

    def __init__(self, items):
        self.items = {(x.scene, x.context, getattr(x, "question", getattr(x, "prompt", ""))): x for x in items if not isinstance(x, it.Pair)}
        self.good = {x.good for x in items if isinstance(x, it.Pair)}
        self.rng = np.random.default_rng(0)

    def judge(self, sentences):
        return [float(s in self.good) for s in sentences]

    def reply(self, scene, context, text):
        x = self.items[tuple(scene), tuple(context), text]
        if isinstance(x, it.Choice):
            return f"it is {x.options[x.answer]} ."
        if x.wants == "describe":
            return lessons.reference_reply(x, self.rng).replace(f"the {x.about}", "it")
        return lessons.reference_reply(x, self.rng)


def test_the_practice_test_covers_every_section_and_repeats_nothing():
    items = it.dev_items()
    assert {x.section for x in items} == set(it.SECTIONS)
    assert len(items) == len(set(items)) > 2500
    per_topic = {}
    for x in items:
        per_topic[x.section, x.topic] = per_topic.get((x.section, x.topic), 0) + 1
    assert min(per_topic.values()) >= 20
    assert it.dev_items() == items                      # the same every time


def test_every_question_has_one_right_answer():
    for x in it.scene_questions(30, 5):
        assert len(set(x.options)) == len(x.options) and 0 <= x.answer < len(x.options)
        if x.topic == "world/word_meaning":
            quality = next(q for q in w.QUALITIES if q in x.question.split())
            assert [t for t in x.scene if w.is_clearly(t, quality)] == [x.options[x.answer]]
            assert all(w.is_clearly_not(t, quality) for t in x.scene if t != x.options[x.answer])
        if x.topic == "world/how_many":
            quality = next(q for q in w.QUALITIES if q in x.question.split())
            assert ("none", "one", "two", "three")[sum(w.is_clearly(t, quality) for t in x.scene)] == x.options[x.answer]


def test_yes_and_no_are_right_equally_often_whatever_is_asked():
    """Otherwise the quality alone ("spicy" is rarely true) would give the answer away."""
    for topic in ("yes_no", "all_of_them", "negated_question"):
        asked = [x for x in it.scene_questions(400, 9, {topic: it.DEV_CHOICE_FRAMES[topic]})]
        yes = np.mean([x.options[x.answer] == "yes" for x in asked])
        assert 0.42 < yes < 0.58


def test_sentence_pairs_differ_and_good_ones_are_true():
    pairs = [x for x in it.dev_items() if isinstance(x, it.Pair)]
    assert all(x.good != x.bad for x in pairs)
    assert {x.topic.split("/")[0] for x in pairs} == {"world", "real", "zorro", "blimp"}
    for x in it.world_grammar(30, 3):
        if x.topic == "world/negation_place":
            thing, quality = (words := x.good.split())[words.index("the") + 1], x.good.split()[-2]
            assert w.is_clearly_not(thing, quality)


def test_invented_words_are_not_real_words():
    rng = np.random.default_rng(0)
    common = set(it.common_words())
    assert {"dog", "the", "isn't"} <= common
    assert not {it.invented_word(rng) for _ in range(300)} & common


def test_chance_scores_what_guessing_should_and_knowing_scores_everything():
    items = it.dev_items()
    guess = scoring.evaluate(Chance(0), items)
    assert 0.42 < guess["sections"]["grammar"] < 0.58
    assert 0.38 < guess["sections"]["understanding"] < 0.52      # some questions have three options
    assert guess["sections"]["speaking"] < 0.05
    know = scoring.evaluate(Knowing(items), items)
    assert know["overall"] == 1.0 and know["speaking"]["different_sentence_shapes"] > 5


def test_free_replies_are_checked_for_truth_form_and_the_right_thing():
    cold = it.Speak("speaking", "world/sense", ("ice", "fire"), (), "how does the ice feel ?", "ice", "describe", "feel")
    check = lambda reply: scoring.check_reply(cold, reply)
    assert check("it feels cold and hard .")["right"]
    assert check("the ice is cold .")["right"]
    assert not check("it feels hot .")["true"]
    assert check("it is not hot , it feels cold .")["right"]
    assert not check("the fire feels hot .")["answers"]            # about the wrong thing
    assert not check("it looks white .")["answers"]                # true, but not how it feels
    assert not check("cold cold .")["sentence"] and not check("it feels cold")["sentence"]
    asked = it.Speak("speaking", "world/confirm", ("ice", "fire"), (), "is the ice hot ?", "ice", "confirm", "hot")
    assert scoring.check_reply(asked, "no , the ice is cold .")["right"]
    assert scoring.check_reply(asked, "no .")["right"]
    assert not scoring.check_reply(asked, "yes , the ice is hot .")["right"]
    assert not scoring.check_reply(asked, "yes , no .")["answers"]


def test_a_reply_chooses_the_one_option_it_mentions():
    assert said_option("it is the apple .", ("bell", "apple")) == 1
    assert said_option("the apple , not the bell .", ("bell", "apple")) is None
    assert said_option("i do not understand .", ("yes", "no")) is None
    assert words_of("Isn't it hot?") == ["isn't", "it", "hot", "?"]


def test_a_model_that_cannot_judge_sentences_gets_what_guessing_gets():
    class Mute(Model):
        def reply(self, scene, context, text):
            return ""

    result = scoring.evaluate(Mute(), it.dev_items())
    assert not result["judges_sentences"] and result["sections"]["grammar"] == 0.5
    judged = scoring.evaluate(Chance(1), it.dev_items())
    assert scoring.without_judging(judged)["sections"]["grammar"] == 0.5
    assert scoring.without_judging(judged)["sections"]["understanding"] == judged["sections"]["understanding"]


def test_lessons_use_none_of_the_practice_wordings():
    practice = _frames(it.DEV_CHOICE_FRAMES, it.DEV_SPEAK_FRAMES)
    assert not practice & _frames(lessons.CHOICE_FRAMES, lessons.SPEAK_FRAMES)
    text = lessons.world_text(600, 0)
    assert len(text) == 600 and all(line.endswith(".") for line in text)
    asked = {x.question for x in it.dev_items() if isinstance(x, it.Choice)} | {x.prompt for x in it.dev_items() if isinstance(x, it.Speak)}
    assert not [line for line in text if any(f" {q} " in f" {line} " for q in asked)]


def test_the_final_test_is_sealed_and_shares_nothing_with_practice_or_lessons():
    assert hashlib.sha256(lock.LOCK.read_bytes()).hexdigest() == lock.SHA256
    final = lock.final_items()
    assert len(final) > 5000 and {x.section for x in final} == set(it.SECTIONS)
    practice = it.dev_items()
    assert {x.topic for x in final} == {x.topic for x in practice}

    def text(x):
        return x.good if isinstance(x, it.Pair) else (x.scene, x.context, getattr(x, "question", getattr(x, "prompt", "")))

    assert not {text(x) for x in final} & {text(x) for x in practice}
    # No wording of a final question is one of the practice test or of the lessons
    def wording(x):
        thing_or_quality = {*w.THINGS, *w.SENSE_OF}
        return " ".join("_" if word in thing_or_quality else word for word in " ".join((*x.context, getattr(x, "question", getattr(x, "prompt", "")))).split())

    asked = lambda items: {wording(x) for x in items if not isinstance(x, it.Pair) and "new_" not in x.topic}
    lesson_questions = it.scene_questions(40, 1, lessons.CHOICE_FRAMES) + it.speaking_prompts(40, 1, lessons.SPEAK_FRAMES)
    assert not asked(final) & (asked(practice) | asked(lesson_questions))
    # Nothing readable in the file itself
    assert b"apple" not in lock.LOCK.read_bytes() and b"which" not in lock.LOCK.read_bytes()


def test_sealing_and_opening_give_the_items_back(tmp_path):
    items = it.scene_questions(3, 1) + it.speaking_prompts(2, 2) + it.world_grammar(2, 3)
    path = tmp_path / "x.lock"
    lock.seal(items, path)
    assert lock.final_items(path) == items


def test_a_changed_final_test_is_refused(tmp_path, monkeypatch):
    changed = tmp_path / "final.lock"
    changed.write_bytes(lock.LOCK.read_bytes()[:-1] + b"x")
    monkeypatch.setattr(lock, "LOCK", changed)
    with pytest.raises(ValueError):
        lock.final_items()


def test_every_final_run_is_written_down(tmp_path, monkeypatch):
    monkeypatch.setattr(lock, "LEDGER", tmp_path / "uses.jsonl")
    result = take_test(Chance, seeds=(1, 2), final=True, workers=1, note="a test")
    assert result["test"] == "final" and result["brains"] == 2 and 0.2 < result["overall"][0] < 0.5
    line = json.loads((tmp_path / "uses.jsonl").read_text().splitlines()[-1])
    assert line["model"] == "chance" and line["note"] == "a test" and line["lock"] == lock.SHA256[:12]
    assert "topics" in result and not any("examples" in str(k) for k in result)     # scores only, never items or replies


def test_trigrams_learn_local_grammar_from_text():
    from neurogenesis.language_test.baselines import NGram

    model = NGram(lessons.world_text(4000, 0))
    result = scoring.evaluate(model, it.world_grammar(20, 3))
    assert result["sections"]["grammar"] > 0.8
    assert model.reply(("apple", "bell"), (), "which of them is red ?").endswith(".")


def test_the_small_transformer_trains_judges_chooses_and_speaks():
    from neurogenesis.language_test.baselines import SmallTransformer

    lines = lessons.world_text(400, 0)
    model = SmallTransformer(lines, seed=0, width=32, length=48, epochs=1, batch=16, answer_weight=5.0)
    assert "<unk>" in model.words and "apple" in model.ids
    scores = model.judge(["the apple is red .", "red is apple the ."])
    assert len(scores) == 2 and all(np.isfinite(scores))
    question = it.scene_questions(1, 3, {"yes_no": it.DEV_CHOICE_FRAMES["yes_no"]})[0]
    assert model.choose(question) in (0, 1)
    assert len(model.reply(("apple", "bell"), (), "which one is red ?").split()) <= model.max_reply
    # What comes after the question counts five times as much as the rest of the line
    row = [1, *model.encode("i see a bell . is the bell loud ? yes .")]
    assert model.log_probability(row[1:], start=len(row) - 3) < 0
