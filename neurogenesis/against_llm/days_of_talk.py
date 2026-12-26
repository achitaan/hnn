"""
Ten days of talk, the same for the brain and for a language model, and then questions about them.

Every day has some short conversations. Facts are told, denied, changed and done (`mind.memory_benchmark`), among small talk
about the same things. On top of that people here

  name new things       "a zuvi is hot and dry ."                               said once, asked days later
  have their own words  "tabo means wet ."                                      said once, then used to point something out
  have their own ways   "morga the bell liku ?", then "in other words , how does the bell taste ?"
                        of asking, three times with other things; then used on things it was not used on

All of these are invented for each life, so nobody can know them from anywhere else. Then each question is asked in a conversation of its own.

The brain hears the days one sentence after another, and sleeps after each. The language model reads what was said, day by day,
before every question: all of it (`all`), what was said on the last three days (`last`), or nothing (`none`), to see what can be guessed.
What the brain has known since it was raised (what a bell tastes like) the language model is told where a question needs it.
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Callable, Dict, List, Sequence, Set, Tuple

import numpy as np

from neurogenesis.against_llm.chat import Chats, ask_each
from neurogenesis.conversation.benchmark import OPPOSITE, QUALITIES, _Bookkeeper, _says, WORDINGS
from neurogenesis.conversation.conversation import AGAIN
from neurogenesis.mind.memory_benchmark import DAYS, _small_talk, _yes, ago, make_life
from neurogenesis.transformer.episodes import concept_sensory_profile, expected_action_attributes, format_grounded_response
from neurogenesis.world.sensory_world import ATTRIBUTE_WORDS, CONCEPT_SPECS, CORE_CONCEPTS

LAST = 3
HISTORIES = ("all", "last", "none")
NEW_THINGS, NEW_WORDS, TOLD_IN = 6, 6, 3
MEANT = {                                # the plain wordings are from the brain's lessons
    "taste": "how does the {n} taste ?",
    "whether": "is the {n} {q} ?",
    "which": "which one is {q} ?",
}


@dataclass
class Question:
    kind: str
    said: Tuple[str, ...]                # one after another; the last one is to be answered
    right: Callable[[str], bool]
    here: Tuple[str, ...] = ()           # things in front of them


@dataclass
class Days:
    talks: List[List[List[str]]] = field(default_factory=list)       # day, conversation, sentence
    asked: List[Question] = field(default_factory=list)


def make_days(seed: int, wordings: str) -> Days:
    life = make_life(seed, wordings)
    rng = np.random.default_rng((seed, 250_000))
    book = _Bookkeeper(seed, *WORDINGS["lesson"])
    more: Dict[int, List[List[str]]] = {d: [] for d in range(DAYS)}
    asked = [Question(kind, (text,), right) for kind, text, right in life.asked]
    pick = lambda options: options[int(rng.integers(len(options)))]
    new = lambda: "".join(rng.choice([c + v for c in "bdfgklmnprstvz" for v in "aeiou"], 3))
    see = lambda things: "i see " + " and ".join(f"a {t}" for t in things) + " ."

    lines = [set(line.split()) for said in life.said.values() for line in said]
    changes = {"heat": "hot", "cool": "cold", "soak": "wet"}

    def spoken_of(thing: str, q: str) -> bool:
        """Whether anybody ever says something here that could change that."""
        return any(thing in line and line & {q, OPPOSITE.get(q, q), *(e for e, x in changes.items() if q in (x, OPPOSITE[x]))} for line in lines)

    def plainly(q: str) -> Tuple[List[str], List[str]]:
        level = {c: concept_sensory_profile(CONCEPT_SPECS[c])[q] for c in CORE_CONCEPTS if not spoken_of(c, q)}
        return [c for c, v in level.items() if v >= 0.7], [c for c, v in level.items() if v <= 0.25]

    def one_that_is(q: str, not_: Sequence[str] = ()) -> Tuple[str, str]:
        """One thing that plainly is so, and one that plainly is not."""
        so, not_so = plainly(q)
        return pick([c for c in so if c not in not_] or so), pick([c for c in not_so if c not in not_] or not_so)

    # New things
    for _ in range(NEW_THINGS):
        w, (q, q2) = new(), (str(x) for x in rng.choice(sorted(OPPOSITE), 2, replace=False))
        while OPPOSITE[q] == q2:
            q2 = str(rng.choice(sorted(OPPOSITE)))
        life.said[int(rng.integers(DAYS))].append(f"a {w} is {q} and {q2} ." if q != q2 else f"a {w} is {q} .")
        is_so = bool(rng.random() < 0.5)
        asked.append(Question("new thing", (f"is the {w} {q if is_so else OPPOSITE[q]} ?",), partial(_yes, yes=is_so)))
    # Words of their own
    several = [q for q in QUALITIES if min(map(len, plainly(q))) >= 2]
    for q in rng.choice(several, NEW_WORDS, replace=False):
        w, (yes, no) = new(), one_that_is(str(q))
        life.said[int(rng.integers(DAYS))].append(f"{w} means {q} .")
        here = tuple(str(x) for x in rng.permutation([yes, no]))
        asked.append(Question("new word", (see(here), f"which one is {w} ?"), _says(yes, never=(no,)), here))
    # Ways of asking of their own
    for meant, plain in MEANT.items():
        a, b, used = new(), new(), set()
        way = {"taste": f"{a} the {{n}} {b} ?", "whether": f"{a} the {{n}} {b} {{q}} ?", "which": f"{a} {{q}} {b} ?"}[meant]
        for k, day in enumerate([*sorted(int(d) for d in rng.choice(DAYS, TOLD_IN, replace=False)), None, None]):
            q = pick([q for q in several if q not in used])
            thing, other = one_that_is(q, used)
            if meant == "taste":
                thing = pick([c for c in CORE_CONCEPTS if c not in used and c != other and expected_action_attributes(CONCEPT_SPECS[c], "taste_bite", max_k=2)])
            used |= {q, thing, other} if meant != "which" else {q}
            here = tuple(str(x) for x in rng.permutation([thing, other]))
            if day is not None:
                more[day].append([see(here), way.format(n=thing, q=q), " ".join((*AGAIN, ",", plain.format(n=thing, q=q)))])
                continue
            about = thing if k % 2 else other                                # so that one answer is yes and one is no
            right = (book.described(thing, "taste_bite") if meant == "taste" else _says(thing, never=(other,)) if meant == "which"
                     else _says("yes" if about == thing else "no", never=("no" if about == thing else "yes", "what")))
            asked.append(Question("new way to ask", (see(here), way.format(n=about if meant == "whether" else thing, q=q)), right, here))

    out = Days(asked=asked)
    for day in range(DAYS):
        said = [life.said[day][int(i)] for i in rng.permutation(len(life.said[day]))]
        talks = [t for t in (said[::2], said[1::2]) if t] + more[day] + [_small_talk(rng, CORE_CONCEPTS) for _ in range(3)]
        out.talks.append([talks[int(i)] for i in rng.permutation(len(talks))])
    return out


def marks(days: Days, replies: Sequence[str]) -> Dict[str, List[bool]]:
    out: Dict[str, List[bool]] = {}
    for question, reply in zip(days.asked, replies):
        said = plain_words(reply)
        if question.kind == "when":                      # "on day 7" is as good as "four days ago"
            said = re.sub(r"\bday (\d+)\b", lambda m: ago(DAYS + 1 - int(m[1])), said)
            said = re.sub(r"\b(\w+) days\b(?! ago)", r"\1 days ago", re.sub(r"\bone day\b(?! ago)", "yesterday", said))     # "seven days have passed"
        if question.kind == "never":
            said = re.sub(r"^(no one|nobody)\b", "never", said)
        if question.kind != "did" and question.right("yes") != question.right("no"):      # "no , you never said it is hard" claims nothing of it
            said = _claim(question.said[-1], said)
        if question.kind == "day":                       # true, though not asked: what was to be seen that day
            said = " ".join(w for w in said.split() if w not in _only_seen(days, question.said[-1]))
        out.setdefault(question.kind, []).append(bool(question.right(said)))
    return out


def _only_seen(days: Days, asked: str) -> Set[str]:
    lines = [line.split() for d in range(DAYS) if ago(DAYS - d) in asked for talk in days.talks[d] for line in talk]
    seen = {w for line in lines if line[:2] == ["i", "see"] for w in line}
    return seen - {w for line in lines if line[:2] != ["i", "see"] and line[-1] != "?" for w in line}


def _claim(asked: str, said: str) -> str:
    """"yes , the coffee is cold" says that it is not hot: what is said of the thing counts more than the word before it."""
    quality = next((w for w in asked.split() if w in OPPOSITE), None)
    found = re.search(rf"\b(?:is|was|are|were) (not )?({quality}|{OPPOSITE.get(quality)})\b", said)
    return said if found is None else "yes" if (found[2] == quality) != bool(found[1]) else "no"


def plain_words(reply: str) -> str:
    """As the brain writes: small letters, and a space before each mark."""
    return " ".join(re.findall(r"[a-z0-9']+|[^\w\s]", reply.lower()))


# -- The brain ---------------------------------------------------------------------------------

def brain_replies(brain: Any, days: Days) -> List[str]:
    """`brain` has `say`, `sleep` and `start_over`, and lives through the days."""
    for talks in days.talks:
        for talk in talks:
            brain.start_over()
            for line, following in zip(talk, [*talk[1:], ""]):
                if brain.say(line).text.startswith("what does ") and not following.startswith(" ".join(AGAIN)):
                    brain.say("never mind .")
        brain.sleep()
    out = []
    for question in days.asked:
        fresh = copy.deepcopy(brain)
        fresh.start_over()
        out.append([fresh.say(line).text for line in question.said][-1])
    return out


# -- The language model --------------------------------------------------------------------------

RULES = """You have talked with somebody on ten days in a row. Today is the day after the tenth, so day 10 was yesterday and day 1 was ten days ago. Below is what they said to you, conversation by conversation. {left_out}Now they begin a new conversation. Answer the last thing they say, from what you were told.

How things are here:
- What you are told about a thing stays so until you are told something else. "Hot" and "cold" are opposites, so are wet and dry, hard and soft, rough and smooth, loud and quiet, heavy and light.
- If somebody heats a thing it is hot from then on, if somebody cools it it is cold, if somebody soaks it it is wet. Heating also dries most things, and what is frozen melts and becomes soft and wet. Soaking also makes a thing cold. Cooling makes wet things freeze hard.
- Some invented words mean something here, and some people ask in a way of their own and then say the same "in other words". Work out from that what is meant.
- What the things in front of you are usually like stands in brackets.

How to answer:
- first, in square brackets, copy the few lines that matter from what was said, each with its day, and the newest last; then the answer
- the answer is one short sentence in plain small words, with nothing after it
- if you can answer with yes or no, begin with yes or no
- if you were never told, say: i do not know .
- say days as people do: yesterday, two days ago, ten days ago
- if you are asked what you were told about a thing, say only what still holds
- if you are asked who did something, or what somebody did it to, name only that one
- if you are asked what happened on a day, tell every fact and event of that day, and only those; leave out what was only seen or asked
- if you are asked which one, name only that one
- if you are asked how something tastes, say: the lemon tastes sour and juicy .

Examples, from another life:
"is the spoon wet ?" -> [day 2: the spoon is wet . day 6: the spoon is dry now .] no , the spoon is dry .
"was the spoon wet eight days ago ?" -> [eight days ago is day 3. day 2: the spoon is wet . day 6: the spoon is dry now .] yes , it was wet then .
"when did i say that the spoon is dry ?" -> [day 6: the spoon is dry now .] five days ago .
"who took the spoon ?" -> [nothing] i do not know .
"which one is lopi ?" -> [day 4: lopi means loud . the drum is loud, the wool is not] it is the drum .

What was said to you:
{days}"""


def written_down(days: Days, history: str) -> str:
    kept = range(DAYS) if history == "all" else range(DAYS - LAST, DAYS) if history == "last" else ()
    text = "\n\n".join(f"DAY {d + 1} ({ago(DAYS - d)})\n" + "\n--\n".join("\n".join(talk) for talk in days.talks[d]) for d in kept)
    left_out = {"all": "", "last": f"You only remember the last {LAST} days. ", "none": "You remember nothing of it. "}[history]
    return RULES.format(days=text or "(you remember nothing)", left_out=left_out)


def what_is_here(things: Sequence[str]) -> str:
    out = []
    for t in things:
        level = concept_sensory_profile(CONCEPT_SPECS[t])
        taste = expected_action_attributes(CONCEPT_SPECS[t], "taste_bite", max_k=2)
        out.append(f"the {t} is usually {', '.join(q for q in ATTRIBUTE_WORDS if level[q] >= 0.7)}" + (f". If you taste it you say: {format_grounded_response(t, 'taste_bite', taste)}" if taste else " ."))
    return f"\n[{' '.join(out)}]" if out else ""


def model_replies(chats: Chats, days: Days, history: str) -> List[str]:
    chats.share(written_down(days, history))
    said = [q.said[0] + what_is_here(q.here) + "".join("\n" + s for s in q.said[1:]) for q in days.asked]
    return [without_notes(reply) for reply in ask_each(chats, said, 320)]


def without_notes(reply: str) -> str:
    """What comes after the notes in brackets. Some put the whole answer in there."""
    answer = re.sub(r"^\s*\[.*?(\]|$)", "", reply, flags=re.S).strip()
    return (answer or reply.strip(" []\n")).split("\n")[0]
