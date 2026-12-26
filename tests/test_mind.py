"""One brain with every skill, and one way to talk to it."""

import copy

import numpy as np
import pytest

from neurogenesis.benchmarks.carry_over_benchmark import chat_about, invent_words
from neurogenesis.brain.notebook import Notebook
from neurogenesis.conversation.conversation import Conversation
from neurogenesis.family.talk import Talk, raise_speaker
from neurogenesis.hearing.talk import gist_of, in_view
from neurogenesis.mind import held_out_wordings
from neurogenesis.mind.benchmark import what_happens, workshop
from neurogenesis.mind.lessons import COMPARE, HAPPEN, HOW, LESSONS, MAKE, TALK, WHY, WISH
from neurogenesis.mind.mind import WHAT_IS_IT, Mind, learn_everything
from neurogenesis.training.tool_practice import CLEAR, bench_with, two_takes, two_that_differ
from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer
from neurogenesis.transformer.tool_talk_benchmark import a_scene
from neurogenesis.world.home_world import Goal, HomeWorld
from neurogenesis.world.sensory_world import EmbodiedWorld
from neurogenesis.world.workbench import TOOLS, Workbench

SEED = 3


@pytest.fixture(scope="module")
def raised():
    model = SpikingCorticalTransformer.load_checkpoint("checkpoints/gpt_latest.npz")
    return learn_everything(model, SEED, workshop=workshop(SEED), play=1500, talks=60)


@pytest.fixture
def mind(raised):
    fresh = copy.deepcopy(raised)
    fresh.start_over()
    return fresh


def come_upon(mind, kinds, condition="clear", odd=(None, None), seed=0):
    rng = np.random.default_rng(seed)
    things, sensed = a_scene(EmbodiedWorld(SEED), rng, condition, list(odd), kinds)
    return things, mind.meet([sensed[0], sensed[1]], bench_with(Workbench(SEED), TOOLS, things, rng)).text


def test_no_held_out_wording_is_in_the_lessons():
    taught = {t for ways in LESSONS.values() for t in ways}
    assert not taught & {t for words in (held_out_wordings.DEV, held_out_wordings.SECOND, held_out_wordings.THIRD, held_out_wordings.FOURTH, held_out_wordings.FIFTH, held_out_wordings.SIXTH, held_out_wordings.SEVENTH, held_out_wordings.FINAL) for ways in words.values() for t in ways}


def test_small_talk_is_answered_as_without_the_other_skills(mind):
    lines = ["there is a bell and a pillow .", "which one is loud ?", "is it soft ?", "the pillow is wet now .", "is the pillow dry ?"]
    only_talk = copy.deepcopy(Conversation(mind.model, mind.listener))
    for line in lines:
        reply = mind.say(line)
        assert (reply.text, mind.calls[:1]) == (only_talk.say(line).text, [TALK])
        assert reply.simultaneous_count == 0


def test_what_happens_counts_for_every_later_question(mind):
    mind.say("i see a pillow and a bell .")
    assert mind.say("is the pillow wet ?").text.startswith("no")
    mind.say("i soak the pillow .")
    assert mind.calls == [HAPPEN]
    assert mind.say("is it wet ?").text.startswith("yes")
    assert "soak" in mind.say("why is it wet ?").text and mind.calls == [WHY]
    assert mind.say("is the bell wet ?").text.startswith("no")


def test_what_was_said_before_is_changed_by_what_happens(mind):
    mind.say("i see a coffee .")
    mind.say("the coffee is cold now .")
    assert mind.say("is it hot ?").text.startswith("no")
    mind.say("i heat it .")
    assert mind.say("is it hot ?").text.startswith("yes")


def test_plans_are_told_or_carried_out(mind):
    mind.say("i see a pillow .")
    assert "soak" in mind.say("how do i make it wet ?").text and mind.calls == [HOW]
    assert mind.say("is it wet ?").text.startswith("no")
    assert mind.say("make it wet .").text.endswith("is wet .") and mind.calls == [MAKE]
    assert mind.say("is it wet ?").text.startswith("yes")


def test_compares_what_is_really_there_with_a_tool(mind):
    things, _ = come_upon(mind, ("ice", "coffee"), "very_noisy")
    hotter = int(things[1].really("touch", 0) > things[0].really("touch", 0))
    assert ("first", "second")[hotter] in mind.say("which one is hotter ?").text
    assert mind.calls == [COMPARE] and mind.used_tool in (None, "thermometer")


def test_learns_what_a_new_thing_is_and_uses_it_with_every_skill(mind):
    things, said = come_upon(mind, ("soup", "feather"), seed=1)
    assert said.endswith(WHAT_IS_IT)
    while mind.unknown:
        mind.say(f"it is a {things[mind.places[mind.unknown[0]]].kind} .")
    first = things[0].kind
    assert first in mind.say("what is the first one ?").text
    mind.say(f"i soak the {first} .")
    assert mind.calls == [HAPPEN] and mind.say("is it wet ?").text.startswith("yes")


def test_a_word_heard_while_comparing_is_understood_everywhere(mind):
    world, rng = Workbench(SEED), np.random.default_rng(SEED)
    assert mind.say("i see a fire .") and "plomy" in mind.say("is it plomy ?").text.split()[-3:]     # what does plomy mean ?
    mind.start_over()
    for _ in range(25):
        pair = two_that_differ(world, rng, "touch", 0, 1)
        mind.tools.tools.hear("this one is more plomy .", *(two_takes(world, t, rng, CLEAR) for t in pair))
    for thing, answer in (("fire", "yes"), ("ice", "no")):
        mind.start_over()
        mind.say(f"i see a {thing} .")
        assert mind.say("is it plomy ?").text.split()[0] == answer
    assert "heat" in mind.say("how do i make it plomy ?").text


def test_a_word_told_in_talk_compares(mind):
    mind.say("plomy means hot .")
    things, _ = come_upon(mind, ("ice", "coffee"))
    hotter = int(things[1].really("touch", 0) > things[0].really("touch", 0))
    assert ("first", "second")[hotter] in mind.say("which one is more plomy ?").text


def test_walks_off_to_get_what_is_wished_for(mind):
    world = HomeWorld.large(SEED).copy(5)
    world.new_day(Goal("touch", (), thing="pillow"))
    mind.actor.move_to(world)
    said = mind.say("i want to touch the pillow .")
    assert mind.calls == [WISH] and said.text == "here is the pillow ."
    assert world.things[world.held] == "pillow"
    assert mind.say("is it soft ?").text.startswith("yes")


def test_reads_up_on_what_is_only_in_its_notebook(mind, tmp_path):
    rng = np.random.default_rng(4)
    things, sensed = a_scene(EmbodiedWorld(SEED), rng, "clear", [None, None], ("soup", "feather"))
    look = mind.model._look_at(sensed[0])
    book = Notebook(tmp_path / "notes.json")
    book.write(things[0].kind, [{k: v for k, v in look.items() if k != "again"}, look["again"]])
    mind.model.notebook = Notebook(tmp_path / "notes.json")
    assert things[0].kind not in mind.model.sensory_brain.noun_word_to_slot
    assert mind.meet([sensed[0]]).text == f"i see the {things[0].kind} ."
    assert things[0].kind in mind.model.sensory_brain.noun_word_to_slot


def test_a_saved_mind_answers_and_acts_the_same(raised, tmp_path):
    raised.save(tmp_path / "mind.npz")
    lines = ["i see a pillow and a bell .", "i soak the pillow .", "is it wet ?", "why is it wet ?", "i want to touch the ice ."]
    said = []
    for path in (None, tmp_path / "mind.npz"):
        home = HomeWorld.large(SEED).copy(SEED + 7)
        fresh = copy.deepcopy(raised) if path is None else Mind.load(path, home=home, workshop=workshop(SEED))
        fresh.start_over()
        world = home.copy(5)
        world.new_day()
        fresh.actor.move_to(world)
        said.append([fresh.say(line).text for line in lines])
    assert said[0] == said[1]


def test_learning_every_skill_leaves_the_brain_it_grew_up_with_alone(raised):
    before = SpikingCorticalTransformer.load_checkpoint("checkpoints/gpt_latest.npz")
    for prompt in ("i see a apple next to a coffee . i bite the cold one .", "i see a bell next to a pillow . i listen to the loud one ."):
        assert raised.model.think_and_generate(prompt).generated_text == before.think_and_generate(prompt).generated_text
    for net in (raised.model.cortex, raised.model.sensory_brain.net, raised.switch.calls.net):
        assert net.verify_dales_law()


def test_what_somebody_did_is_talk_and_no_wish(mind):
    mind.say("i see a bell and a pillow .")
    assert mind.say("the bell kicked the pillow .").text and mind.calls == [TALK]
    assert "bell" in mind.say("who kicked the pillow ?").text and mind.calls == [TALK]
    assert mind.say("you made the pillow wet .").text.startswith("okay") and mind.calls == [TALK]


def test_nothing_is_explained_before_the_words_are(mind):
    mind.say("i see a pillow .")
    assert mind.say("why is the rizudi hot ?").text == "what does rizudi mean ?"
    assert mind.say("it means bell .").text


def test_only_what_became_so_has_a_reason(mind):
    mind.say("i see a pillow .")
    assert mind.say("why is the pillow wet ?").text.startswith("no")
    mind.say("i soak it .")
    assert "soak" in mind.say("why is the pillow wet ?").text


def test_a_word_hardly_heard_in_talk_rules_talk_out(mind):
    assert {"make", "why"} <= set(mind.switch.decisive) and not {"made", "is", "how"} & set(mind.switch.decisive)
    mind.say("i see a pillow .")
    mind.say("the pillow is not wet , so please make it wet .")
    assert mind.calls == [MAKE]
    assert mind.say("why , is the pillow big ?").text and mind.calls == [TALK]      # nothing it could give a reason for


def test_picks_up_a_word_that_somebody_says_in_passing(mind):
    new, _ = invent_words(SEED)
    chat_about({q: new[q] for q in ("hot", "cold", "wet", "dry")}, SEED, mind, "against", times=12)
    assert not any(w in mind.model.heard_words for w in new.values())          # nobody explained them
    for thing, answer in (("fire", "yes"), ("ice", "no")):
        mind.start_over()
        mind.say(f"i see a {thing} .")
        assert mind.say(f"is it {new['hot']} ?").text.split()[0] == answer


def test_a_name_is_no_quality(mind):
    come_upon(mind, ("bread", "ice"))
    mind.say("the first one is a dax .")
    mind.say("i fep the first one .")           # that is something to do
    mind.start_over()
    mind.say("the zup one is blick .")          # nothing is there
    assert not {"dax", "fep", "blick", "zup"} & set(mind.meanings.links)


def test_a_quality_goes_by_the_right_sense(mind):
    places = {quality: mind._felt_as(quality) for quality in ("hot", "cold", "wet", "dry", "loud", "quiet")}
    assert places["hot"] == places["cold"] and places["wet"] == places["dry"] and places["loud"] == places["quiet"]
    assert len(set(places.values())) == 3


def test_can_be_corrected_and_still_has_every_skill(mind):
    talk = Talk(mind, raise_speaker(SEED, 400))
    assert "girl" in talk.say("the girl found a coin yesterday .").text and "girl" in talk.say("who found a coin ?").text
    talk.start_over()
    talk.say("i see a pillow .")
    talk.say("i soak it .")
    assert mind.calls == [HAPPEN] and talk.say("is it wet ?").text.startswith("yes")
    talk.say("how do i make it hard ?")
    assert mind.calls == [HOW]
    talk.start_over()
    talk.say("i want to drink something cold .")
    assert mind.calls == [WISH]
    for sentence, story in (("i soak the pillow .", False), ("the girl opened the door .", True)):
        assert talk._about_events(tuple(sentence.split())) is None or story


def test_says_where_to_do_what_it_only_did_at_home(mind):
    known = mind.model.consequences
    known.events = {e: i for e, i in known.events.items() if e in known.doings}       # there never was a workbench
    mind.say("i see a pillow .")
    mind.say("the pillow is cold now .")
    assert what_happens(mind.say("how do i make it hot ?").text, HomeWorld.large(SEED)) == ["heat"]


def test_learns_from_the_day_while_it_sleeps(mind):
    mind.sleep()
    assert mind._learned_from == len(mind.diary)
    world = HomeWorld.large(SEED).copy(6)
    world.new_day(Goal("touch", (), "hot"))
    mind.actor.move_to(world)
    mind.say("i want something hot .")
    assert mind._learned_from < len(mind.diary)
    lived = mind.actor.consequences.lived
    mind.sleep()
    assert mind._learned_from == len(mind.diary) and mind.actor.consequences.lived > lived


def test_still_hears_where_things_are_put(mind):
    mind.say("i see a bell and a pillow .")
    assert mind.say("the bell is on the left of the pillow .").text == "the bell is on the left . the pillow is on the right ."
    assert "pillow" in mind.say("what is on the right ?").text


def test_what_misheard_words_would_change(mind):
    """For hearing: another word only matters if the brain would do something else, and finding that out changes nothing."""
    mind.say("i see a pillow and a bell .")
    stood = {k: copy.deepcopy(getattr(mind, k)) for k in ("scene", "last", "changed", "states", "story", "happened", "puzzle", "question", "claim")}

    def alike(a: str, b: str) -> bool:
        return gist_of(mind, a.split()) == gist_of(mind, b.split())
    assert alike("i soak the pillow .", "now i soak the pillow .")
    assert not alike("i soak the pillow .", "i heat the pillow .") and not alike("i soak the pillow .", "i soak the bell .")
    assert not alike("how do i make the pillow wet ?", "how do i make the pillow hot ?")
    assert not alike("i want to drink something cold .", "i want to drink something hot .")
    assert not alike("is the bell loud ?", "is the pillow loud ?")
    assert in_view(mind) == ["pillow", "bell"]
    assert stood == {k: getattr(mind, k) for k in stood}
    assert mind.say("is it wet ?").text.startswith("no")
