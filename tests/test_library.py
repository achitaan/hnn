"""Looking things up: searching, weighing, remembering, and staying out of talk about its own world."""

from types import SimpleNamespace

import numpy as np
import pytest

from neurogenesis.conversation.conversation import LOST, NEW, Reply
from neurogenesis.library.encyclopedia import Encyclopedia, _article_rows, stem, words_in, write
from neurogenesis.library.judging import Judge
from neurogenesis.library.looking_up import DO_NOT_KNOW, LOOK_UP, Elsewhere, LookingUp
from neurogenesis.library.reader import Reader
from neurogenesis.library.reading import candidates, compare_options, look_again, read_for, what_is_asked
from neurogenesis.library.remembering import Finding, Findings, Knowing, asked_words, reworded

ARTICLES = [
    ("Nepal", "Nepal is a country in Asia. The national flower of Nepal is the Rhododendron. Its capital is Kathmandu."),
    ("Kathmandu", "Kathmandu is the capital city of Nepal. It is in a valley."),
    ("Iron", "Iron is a metal. Magnets attract iron."),
    ("Wood", "Wood comes from trees. Wood floats on water."),
    ("Norway", "Norway is a country in Europe. The capital of Norway is Oslo."),
]


@pytest.fixture(scope="module")
def shelf(tmp_path_factory):
    folder = tmp_path_factory.mktemp("library")
    write([_article_rows(ARTICLES[:3]), [], _article_rows(ARTICLES[3:])], folder)
    return Encyclopedia(folder)


def test_search_finds_the_page_and_counts(shelf):
    assert [shelf[i].title for i, _ in shelf.search(words_in("What is the national flower of Nepal?"), 2)][0] == "Nepal"
    first = shelf.search(["capital", "norway"], 5)
    assert shelf[first[0][0]].title == "Norway" and first == shelf.search(["capital", "norway"], 5)      # nothing is left over from the search before
    assert shelf.search(["zebra"], 5) == [] and shelf.search(["the"], 5) == []
    assert shelf.together(["capital"], ["nepal", "iron"]).tolist() == [[2, 0]]
    assert shelf.rarity("zebra") > shelf.rarity("capital")
    assert stem("planets") == stem("planet") and stem("orbiting") == stem("orbits")


def test_searching_with_several_words_in_turn_is_the_same_as_one_by_one(shelf):
    asked, others = ["capit", "nepal"], [["oslo"], ["asia", "countri"], ["nepal"], ["zebra"], []]
    one_by_one = [shelf.search(asked + o, 3, [1.0] * 2 + [1.5] * len(o)) for o in others]
    assert shelf.search_each(asked, others, 3, 1.5) == one_by_one
    assert not shelf._score.any()


def test_a_second_look_finds_the_passage_that_has_both(shelf):
    cues, pages = look_again("What is the capital of Norway?", ["Oslo", "Kathmandu"], [[("x",)], []], [2.0, 1.0], [shelf])
    assert not any(isinstance(part, tuple) for c in cues for cue in c for part in cue)      # else they are not read back as they were saved
    assert ("x",) in cues[0] and ("first", 1) in cues[1] and ("behind", 4) in cues[1]
    assert shelf[pages[0][1]].title == "Norway"


def test_what_is_asked_and_what_may_be_the_answer():
    assert what_is_asked("In which English county is Chilham Castle?") == ("which", ("english", "county"))
    assert what_is_asked("How many legs has a spider?").sort == "how many"
    words = words_in("The capital of Norway is Oslo.")
    assert {" ".join(words[i:j]) for i, j, _ in candidates(words)} >= {"Oslo", "Norway"}


def test_reading_notices_the_same_for_every_brain(shelf):
    read = read_for("What is the capital of Norway?", shelf)
    assert "Oslo" in read.texts and len(read.texts) == len(read.cues) == len(read.pages)
    cues, fits, pages = compare_options("Which of these do magnets attract?", ["iron", "wood"], [shelf])
    assert fits[0] > fits[1] and shelf[pages[0][1]].title == "Iron" and len(cues) == 2


def test_judge_learns_which_cue_matters():
    judge, rng = Judge(3, n_cues=16), np.random.default_rng(0)
    lessons = []
    for _ in range(300):
        right = int(rng.integers(4))
        lessons.append(([[("good", i == right), ("noise", int(rng.integers(5)))] for i in range(4)], [right]))
    for candidates_, right in lessons[:200]:
        judge.learn(candidates_, right, 0.05)
    assert np.mean([int(np.argmax(judge.weigh(c))) in r for c, r in lessons[200:]]) > 0.95
    pre = judge.net.syn_weight[judge.net.groups["CUE->KIND"].slice]
    assert (pre >= 0).all()          # Dale's law


def test_findings_come_back_in_other_words_and_after_saving(tmp_path):
    findings = Findings(1)
    questions = ["What is the national flower of Nepal?", "Who wrote the 1968 novel A Kestrel for a Knave?", "In which year did Columbus reach America?"]
    for i, q in enumerate(questions):
        findings.keep(Finding(asked_words(q), what_is_asked(q).sort, f"answer {i}"))
    findings.save(tmp_path / "x.npz")
    for kept in (findings, Findings.load(tmp_path / "x.npz")):
        assert kept.recall("tell me , nepal 's national flower ?").answer == "answer 0"
        assert kept.recall("who wrote a kestrel for a knave ?").answer == "answer 1"
        assert kept.recall("how tall is a giraffe ?") is None
    findings.keep(Finding(asked_words(questions[0]), what_is_asked(questions[0]).sort, "corrected"))
    assert len(findings) == 3 and findings.recall(questions[0]).answer == "corrected"
    rng = np.random.default_rng(1)
    assert all(len(asked_words(reworded(q, rng))) >= 2 for q in questions for _ in range(10))


class _Talk:
    def __init__(self):
        self.heard, self.nights = [], 0

    def say(self, text):
        self.heard.append(text)
        return Reply("yes , the pillow is soft .", "talk")

    def sleep(self):
        self.nights += 1

    def start_over(self):
        pass


@pytest.fixture(scope="module")
def circuits():
    ear = SimpleNamespace(sort_of=lambda w: "thing" if w in ("bell", "pillow") else "quality" if w in ("hot", "soft") else None if w in ("is", "the", "what", "?", ".", "a", "of", "which", "one", "in") else NEW,
                          model=SimpleNamespace(backend="cpp"))
    elsewhere, knowing = Elsewhere(ear, 1), Knowing(1)
    own = ["is the bell hot ?", "which one is soft ?", "the pillow is hot .", "what is the pillow ?"] * 20
    elsewhere.learn(own, ["What is the capital of Peru?", "Which planet is the largest?", "In what year was the wheel invented?", "What is the chemical symbol of lead?"] * 20)
    kept = Finding(asked_words("What is the capital of Peru?"), "what is", "Lima")
    knowing.learn([("tell me , what is the capital of Peru ?", kept, True), ("What is the capital of Chad?", kept, False)] * 60)
    return elsewhere, knowing


def test_it_looks_up_remembers_and_can_be_corrected(shelf, circuits):
    talk = _Talk()
    reader = Reader([shelf], 1)
    reader.finds.learn([[("looks", "name 1")], [("looks", "word")]], [0], 0.1)
    brain = LookingUp(talk, *circuits, reader, seed=1)
    assert brain.say("Is the pillow soft ?").text == "yes , the pillow is soft ." and talk.heard == ["Is the pillow soft ?"]
    said = brain.say("What is the national flower of Nepal?")
    assert said.kind == LOOK_UP and brain.looked_up == 1 and len(brain.findings) == 1
    assert "nepal" in brain.say("how do you know ?").text.lower()
    assert brain.say("no , it is the rhododendron .").text.startswith("okay , the rhododendron")
    brain.reader = None
    for _ in range(3):
        brain.sleep()
    assert talk.nights == 3
    assert brain.say("What is the national flower of Nepal?").text == "the rhododendron ."
    assert brain.say("how do you know ?").text == "you told me three days ago ."
    assert brain.say("What is the chemical symbol of gold?").text == DO_NOT_KNOW
    assert len(talk.heard) == 1


def test_a_question_that_leaves_it_lost_is_looked_up_if_a_word_is_unknown(shelf, circuits):
    talk = _Talk()
    talk.say = lambda text: Reply(LOST, "lost")
    brain = LookingUp(talk, *circuits, Reader([shelf], 1), seed=1)
    brain.elsewhere = SimpleNamespace(is_at_large=lambda text: False, has_strange=circuits[0].has_strange)
    assert brain.say("is the bell soft ?").text == LOST and brain.looked_up == 0
    assert brain.say("is the bell of Norway soft ?").kind == LOOK_UP and brain.looked_up == 1


def test_everything_it_found_out_is_saved(shelf, circuits, tmp_path):
    talk = _Talk()
    talk.save = lambda path: None
    brain = LookingUp(talk, *circuits, Reader([shelf], 1), seed=1)
    brain.say("What is the capital of Norway?")
    brain.sleep()
    brain.save(tmp_path / "b.npz")
    again = LookingUp.load(tmp_path / "b.npz", talk, circuits[0].ear)
    assert again.day == 1 and again.findings.kept == brain.findings.kept
    assert again.say("What is the capital of Norway?").text == brain.say("What is the capital of Norway?").text
    brain.reader.save(tmp_path / "r.npz")
    assert Reader.load(tmp_path / "r.npz", [shelf]).answer("What is the capital of Norway?") == brain.reader.answer("What is the capital of Norway?")
