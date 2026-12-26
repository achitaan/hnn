"""The comparison with language models: that what both sides get is the same and complete, and that an API is asked and paid as planned."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from neurogenesis.against_llm import days_of_talk, looking_up, strange_home
from neurogenesis.against_llm.chat import Bill, Remote, ask_each
from neurogenesis.shared.interfaces import Act
from neurogenesis.world.gadgets import GadgetHome
from neurogenesis.world.living_home import PERSON, fits, hurts


@pytest.fixture
def server():
    """Speaks the protocol; repeats the last message, and fails the first time with 'busy'."""
    asked = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            asked.append((self.headers["Authorization"], body))
            busy = len(asked) == 1
            text = json.dumps({} if busy else {
                "choices": [{"message": {"content": "<think>hm</think> " + (last if isinstance(last := body["messages"][-1]["content"], str) else last[0]["text"])}}],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 10, "prompt_tokens_details": {"cached_tokens": 600}}}).encode()
            self.send_response(429 if busy else 200)
            self.send_header("Content-Length", str(len(text)))
            self.end_headers()
            self.wfile.write(text)

        def log_message(self, *_):
            pass

    it = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=it.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{it.server_port}/v1", asked
    it.shutdown()


def test_remote_chats_go_on_and_are_paid_for(server, monkeypatch):
    url, asked = server
    monkeypatch.setenv("LLM_API_KEY", "secret")
    monkeypatch.setattr(Remote, "WAITS", (0, 0))
    chats = Remote(url, "some-model", most_dollars=1.0, prices=(1.5, 0.15, 4.5), at_once=2, more={"enable_thinking": False})
    chats.share("the rules")
    assert chats.say({0: "a"}, 5) == {0: "a"}
    assert chats.say({0: "b"}, 5) == {0: "b"}
    assert [m["content"] for m in asked[-1][1]["messages"]] == ["the rules", "a", "a", "b"]
    assert asked[-1][1]["enable_thinking"] is False and asked[-1][0] == "Bearer secret"
    assert ask_each(chats, ["x", "y", "z"], 5) == ["x", "y", "z"]
    assert chats.bill == Bill(calls=5, read=5000, again=3000, written=50)
    assert chats.spent() == pytest.approx((2000 * 1.5 + 3000 * 0.15 + 50 * 4.5) / 1e6)


def test_remote_marks_what_should_be_kept(server, monkeypatch):
    url, asked = server
    monkeypatch.setenv("LLM_API_KEY", "secret")
    monkeypatch.setattr(Remote, "WAITS", (0, 0))
    chats = Remote(url, "some-model", most_dollars=1.0, prices=(1.5, 0.075, 4.5), mark=True)
    chats.share("the rules")
    for text in ("a", "b"):
        chats.say({0: text}, 5)
    sent = asked[-1][1]["messages"]
    assert [isinstance(m["content"], list) for m in sent] == [True, False, False, True]
    assert sent[0]["content"][0] == {"type": "text", "text": "the rules", "cache_control": {"type": "ephemeral"}}
    assert Bill(read=1000, again=600, kept=400).dollars(1.5, 4.5, 0.075) == pytest.approx((400 * 1.875 + 600 * 0.075) / 1e6)


def test_remote_stops_before_it_costs_too_much(server, monkeypatch):
    url, asked = server
    monkeypatch.setenv("LLM_API_KEY", "secret")
    chats = Remote(url, "some-model", most_dollars=0.001, prices=(1.5, 1.5, 4.5))
    chats.share("many words " * 1000)
    with pytest.raises(RuntimeError, match="stopped"):
        chats.say({0: "a"}, 5)
    assert not asked
    monkeypatch.delenv("LLM_API_KEY")
    with pytest.raises(ValueError, match="LLM_API_KEY"):
        Remote(url, "some-model", most_dollars=1, prices=(1, 1, 1))


def test_days_of_talk_hold_what_is_asked():
    days = days_of_talk.make_days(3, "SECOND")
    again = days_of_talk.make_days(3, "SECOND")
    assert days.talks == again.talks and [q.said for q in days.asked] == [q.said for q in again.asked]
    whole, last, none = (days_of_talk.written_down(days, h) for h in days_of_talk.HISTORIES)
    everything = [line for talks in days.talks for talk in talks for line in talk]
    assert all(line in whole for line in everything) and len(none) < len(last) < len(whole)
    for q in days.asked:
        if q.kind == "new word":
            assert sum(line.startswith(q.said[1].split()[3] + " means") for line in everything) == 1
        if q.kind == "new way to ask":
            assert sum(line.split()[0] == q.said[1].split()[0] for line in everything) == days_of_talk.TOLD_IN
    assert days_of_talk.marks(days, ["Yes, it is."] * len(days.asked))["kept"].count(True) in range(1, 6)


def test_everything_done_at_home_is_written_down():
    home, plain = strange_home.Journal(70_001), GadgetHome(70_001)
    for h in (home, plain):
        h.new_day()
    for way in ("north", "east", "south", "west") * 3:
        home.act(Act(way))
        thing = next((i for i in home.in_view() if not home.things[i].fixed and not hurts(home.things[i].state)), None)
        if thing is not None:
            home.act(Act("grab", thing))
            home.act(Act("taste"))
            home.act(Act("put"))
        plain.act(Act(way))
        if thing is not None:
            for act in (Act("grab", thing), Act("taste"), Act("put")):
                plain.act(act)
    assert home.place == plain.place and home.held == plain.held            # writing changes nothing
    (day,) = home.days
    assert any(line.startswith("take ") for line in day) and any(line.startswith("go ") for line in day)
    assert not any(name in line for line in day for name in home.gadgets)      # their names are for the examiner


@pytest.mark.parametrize("kind", ["gadget", "reach"])
def test_errands_can_be_done_in_words(kind):
    """Somebody who knows everything, but acts only through the words."""
    errand = strange_home.Errand(GadgetHome(70_002), kind, 30_000)
    home, said = errand.home, [errand.begin()]
    do = lambda action: said.append(errand.do(f"Thought: so.\nAction: {action}"))
    where = lambda i: home.things[i].place

    def take(i):
        thing = home.things[i]
        if thing.inside and where(i) in home.locked:
            take(next(j for j, t in home.things.items() if t.kind in home.gadgets and home.gadgets[t.kind].sort == "opener"))
        if where(i) != home.place:
            do(f"go {where(i)}")
        if thing.inside and where(i) in home.shut:
            do("open")
        do(f"take {i}")

    target, events = min(
        ((i, events) for i, t in home.things.items() if t.state and not hurts(t.state)
         for events, state in home._after(t.state, 1, True) if fits(t.kind, state, home.task.goal, plainly=True)), key=lambda x: len(x[1]))
    take(target)
    for event in events:
        tool = next(i for i, t in home.things.items() if t.kind == event)
        do(f"go {where(tool)}")
        do(f"use #{tool} on #{target}")
    do(f"go {where(next(i for i, t in home.things.items() if t.kind == PERSON))}")
    assert not errand.over
    do("give")
    assert errand.over and home.done
    assert not any(name in line for line in said for name in home.gadgets)


def test_looked_up_pages_come_before_the_question(tmp_path):
    rows = [{"kind": "quiz", "question": "what is the capital ?", "answers": ["old town"], "passages": [{"title": "Town", "text": "It is Old Town."}]},
            {"kind": "science", "level": "Easy", "question": "what melts ?", "options": ["rock", "ice"], "answer": 1, "passages": [], "passages_more_books": []}]
    (tmp_path / "questions.jsonl").write_text("\n".join(map(json.dumps, rows)))

    class Knows:
        at_once = 2

        def share(self, text):
            self.asked = []

        def say(self, said, most, stop=None):
            self.asked += said.values()
            return {chat: "The Old Town." if "capital" in text else "B." for chat, text in said.items()}

        def over(self, chat):
            pass

    chats = Knows()
    assert looking_up.run(chats, tmp_path / "questions.jsonl", "science", True, 5) == {"Easy": [True]}
    assert looking_up.run(chats, tmp_path / "questions.jsonl", "quiz", False, 5) == {"quiz": [True]}
    assert chats.asked == ["what is the capital ?"]
    looking_up.run(chats, tmp_path / "questions.jsonl", "quiz", True, 5)
    assert chats.asked == ["Town: It is Old Town.\n\nQuestion: what is the capital ?"]


def test_what_is_said_counts_more_than_yes_or_no():
    claim = days_of_talk._claim
    assert claim("is the coffee hot ?", "yes , the coffee is cold .") == "no"
    assert claim("was the bell dry yesterday ?", "no , it was not wet .") == "yes"
    assert claim("is the bell dry ?", "yes , the bell is not dry .") == "no"
    assert claim("is the bell dry ?", "yes .") == "yes ."


def test_notes_in_brackets_are_no_part_of_the_answer_unless_they_are_all_there_is():
    assert days_of_talk.without_notes("[day 2: the spoon is wet .] yes , it is wet .\nmore") == "yes , it is wet ."
    assert days_of_talk.without_notes("[i do not know .]") == "i do not know ."


def test_telling_what_was_seen_on_a_day_is_not_held_against_anybody():
    days = days_of_talk.make_days(1, "SECOND")
    question = next(q for q in days.asked if q.kind == "day")
    seen = days_of_talk._only_seen(days, question.said[-1])
    assert seen and "see" in seen
    told = next(line for d in range(days_of_talk.DAYS) if days_of_talk.ago(days_of_talk.DAYS - d) in question.said[-1]
                for talk in days.talks[d] for line in talk if question.right(line))
    only = days_of_talk.Days(talks=days.talks, asked=[question])
    assert days_of_talk.marks(only, [told + " you saw " + " ".join(seen)]) == {"day": [True]}


def test_asking_what_a_name_means_is_not_about_the_held_thing():
    home = GadgetHome(70_002)
    errand = strange_home.Errand(home, "gadget", 30_000)
    errand.begin()
    home = errand.home
    errand.do(f"Action: go {next(t.place for t in home.things.values() if t.kind == PERSON)}")
    assert "Not possible" in errand.do("Action: ask what nifala")


@pytest.mark.parametrize("kind, reply", [("did", "no , you never said the {thing} is {quality} ."), ("when", "{n} days have passed .")])
def test_right_answers_in_other_words_count(kind, reply):
    days = days_of_talk.make_days(1, "SECOND")
    right = {"did": ("no",), "when": tuple(days_of_talk.ago(n) for n in range(2, 11))}[kind]
    question, short = next((q, r) for q in days.asked if q.kind == kind for r in right if q.right(r) and (kind == "when" or not q.right("yes")))
    words = question.said[-1].split()
    quality = next((w for w in words if w in days_of_talk.OPPOSITE), "")
    longer = reply.format(thing="stone", quality=quality, n=short.split()[0])
    assert days_of_talk.marks(days_of_talk.Days(talks=days.talks, asked=[question]), [longer]) == {kind: [True]}
