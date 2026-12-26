"""
Living in a strange home with tools nobody explains, the same for the brain and for a language model, and then errands there.

The brain lives alone in a `world.gadgets.GadgetHome` for some days, as `brain.discovering.Discoverer`. All that it does and senses
is written down in words (`Journal`). The language model reads that before every errand: all of it, the last three days, or
nothing. So both have been through the same, in the same order; what to try was the brain's choice.
Then both go on the same errands in the same home.

What the language model gets done for it, so that it is not a test of finding its way or of spelling:

  walking         "go 7" takes it there by the shortest way
  slips           whatever goes wrong by chance is tried again
  recognising     everyday things and furniture are named; the brain has to recognise pictures of them. What nobody has named is
                  described by its looks
  feeling         comes in words, and as numbers for warmth, weight and loudness
  what is where   what stands in this home it finds in the journal, as the brain did by living there. With less than the whole
                  journal it is told where the furniture stands
"""

from __future__ import annotations

import re
from typing import Any, Callable, Collection, Dict, List, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.against_llm.chat import Chats
from neurogenesis.shared.interfaces import Act, Sensed
from neurogenesis.world.gadgets import GadgetHome
from neurogenesis.world.living_home import (
    CUPBOARD, DOES, FREEZER, HOME_TOOLS, NOTEBOOK, PERSON, QUALITIES, SINK, STOVE, _is)
from neurogenesis.world.big_world import _COLORS

LAST = 3
HISTORIES = ("all", "last", "none")
WAYS = ("north", "south", "east", "west")
FURNITURE = (STOVE, FREEZER, SINK, CUPBOARD)
COLORS = ("red", "yellow", "green", "blue", "brown", "white", "orange", "purple", "pink", "turquoise")
NUMBERS = (("warmth", "touch", 0), ("weight", "touch", 4), ("loudness", "sound", 0))


def in_words(state: Dict[str, np.ndarray], senses: Collection[str] = ("touch", "taste", "sound")) -> str:
    """How something feels: what it plainly is, what it may be, and three numbers."""
    there = [q for q, (sense, *_) in QUALITIES.items() if sense in state and sense in senses and _is(state, q)]
    plain = [q for q in there if _is(state, q, plainly=True)]
    barely = [q for q in there if q not in plain]
    numbers = [f"{name} {100 * float(state[sense][i]):.0f}" for name, sense, i in NUMBERS if sense in state and sense in senses]
    return " ".join(x for x in (", ".join(plain), f"(barely {', '.join(barely)})" if barely else "", f"[{', '.join(numbers)}]" if numbers else "") if x) or "nothing special"


def looks_of(home: GadgetHome, kind: str) -> Optional[str]:
    """What something looks like that has no name yet; None for what everybody knows."""
    world = home._shelf if kind in home.gadgets else home._strange if kind in home._new_names else None
    if world is None:
        return None
    look = world._looks[kind]
    color, accent = (COLORS[int(np.abs(_COLORS - look[k]).sum(1).argmin())] for k in ("color", "accent"))
    return f"{color}-{look['shape']}-{look['pattern']}" + ("" if look["pattern"] == "plain" else f"-{accent}")


def name_of(home: GadgetHome, i: int) -> str:
    kind = home.things[i].kind
    if kind == CUPBOARD:
        return f"cupboard ({home.lid(home.things[i].place)})"
    return kind if kind in FURNITURE or kind == PERSON else f"{looks_of(home, kind) or kind} #{i}"


class Journal(GadgetHome):
    """A home in which all that is done and sensed is written down."""

    def __init__(self, *args: Any, **more: Any):
        self.days: List[List[str]] = []
        super().__init__(*args, **more)
        self.days = []

    def write(self, line: str) -> None:
        if self.days:
            self.days[-1].append(line)

    def _here(self) -> str:
        there = ", ".join(name_of(self, i) for i in self.in_view() if i != self.held) or "nothing"
        if self._seen.get(self.place) == there:
            return ""
        self._seen[self.place] = there
        return f": {there}"

    def new_day(self) -> Sensed:
        out = super().new_day()
        self._seen: Dict[int, str] = {}
        self.days.append([])
        self.write(f"wake up in room {self.place}{self._here()}")
        return out

    def act(self, act: Act) -> Sensed:
        place, held, lid = self.place, self.held, self.lid(self.place)
        name = name_of(self, held) if held is not None else "nothing"
        before = None if act.thing is None or act.thing not in self.things else self.things[act.thing].state
        out = super().act(act)
        if act.name in WAYS:
            if self.place != place:
                self.write(f"go {self.place}{self._here()}")
        elif act.name == "grab" and act.thing is not None:
            if out.hurt:
                self.write(f"take {name_of(self, act.thing)}: it hurts, let go")
            elif self.held == act.thing != held:
                self.write(f"take {name_of(self, act.thing)}: {in_words(out.felt)}")
        elif act.name == "open" and lid != "open":
            opened = self.lid(self.place) == "open"
            if opened or lid == "locked":
                self.write(f"open {lid} cupboard holding {name}: {'it opens' + self._here() if opened else 'stays locked'}")
        elif act.name == "use" and act.thing in self.things and act.using in self.things and act.using in out.seen and act.thing in out.seen:
            what = f"use {name_of(self, act.using)} on {name_of(self, act.thing)}"
            if out.dial is not None:
                self.write(f"{what}: dial shows {100 * out.dial:.0f}")
            elif before is not self.things[act.thing].state:
                self.write(f"{what}: {in_words(out.felt) if self.held == act.thing else 'done'}")
        elif act.name in ("put", "drop") and held is not None and self.held is None:
            self.write(f"{act.name} {name}")
            self._seen.pop(self.place, None)
        elif act.name in ("taste", "listen") and out.felt is not None and ("taste" if act.name == "taste" else "sound") in out.felt:
            self.write(f"{act.name}: {in_words(out.felt, ('taste' if act.name == 'taste' else 'sound',))}")
        elif act.name == "give" and held is not None and self.held is None:
            self.write(f"give {name}: \"{' '.join(out.heard)}\"")
        elif act.name == "read" and out.notes is not None:
            self.write("read notebook")
        return out

    def ask(self, words: Sequence[str] | str, about: Optional[int] = None) -> Sensed:
        out = super().ask(words, about)
        said = words if isinstance(words, str) else " ".join(words)
        if out.heard:
            it = about if about is not None else self.held
            self.write(f"ask {said!r}" + (f" about {name_of(self, it)}" if it in self.things and " it " in f" {said} " or "this" in said else "") + f": \"{' '.join(out.heard)}\"")
        return out


def written_down(journal: Sequence[Sequence[str]], history: str) -> str:
    n = len(journal)
    kept = range(n) if history == "all" else range(max(0, n - LAST), n) if history == "last" else ()
    return "\n\n".join(f"DAY {d + 1}\n" + "\n".join(journal[d]) for d in kept)


RULES = """You live in a home with 12 rooms (0 to 11). You have lived there alone for {days} days and tried things out. {remember}Now somebody in one of the rooms, the person, sends you on an errand: find what they want, make it as wanted if needed, and give it to them. Only the first thing you give counts, so be sure. You have one hand.

How things are here:
- What stands in the rooms (stove, freezer, sink, cupboards) is always in the same place. Everything else, and the person, is somewhere else every day, and has another number (#).
- Things without a name are called by their looks, such as red-star-spots-blue. The ones that turn up every day are tools of some kind: they always do the same, and nobody explains them. Some change what they are used on, some have a dial, one opens locked cupboards, some do nothing. What you found out about them is in your journal.
- A dial shows more, or less, the more a thing is of what the tool measures; which of the two, and what it measures, you can tell from things you have used it on. The thermometer measures warmth, the scales weight, the sound_meter loudness. The toy shows anything.
- An event changes only some things: what does not melt or freeze only gets hot or cold, for example.
- What is told as "barely" is too little to count for sure.
- Hands and tongues are rough. To tell alike things apart, find all four of them and use the fitting tool on each.
- What is in a shut cupboard is not seen before it is opened.

Each time, say what to do in one line. You can:
go ROOM (for example: go 4)
take NUMBER (the number behind the # of a thing in this room)
put
open (the cupboard in this room; a locked one opens only if you hold the right thing)
use stove, use freezer, use sink (in that room, on what you hold)
use NUMBER on NUMBER (one of the two in your hand, the other in this room: use the first on the second)
drop
taste, listen (what you hold)
read (when the notebook is in this room or in your hand: what it says about names)
ask where NAME, ask what NUMBER (when the person is in this room)
give (what you hold, when the person is in this room)

A name you do not know: look it up in the notebook or ask the person where it is.
Reply with one short thought of at most 30 words, then the action, like this:
Thought: the bread must be wet, so i take it to the sink.
Action: go 7
{furniture}
{journal}"""


def rules(home: GadgetHome, journal: Sequence[Sequence[str]], history: str) -> str:
    remember = {"all": "Your journal of these days is below. ", "last": f"You only remember the last {LAST} days; your journal of them is below. ", "none": "You remember nothing of it. "}[history]
    stands = "" if history == "all" else "\nWhat stands where: " + "; ".join(f"{k} in room {p}" + (" (locked)" if p in home.locked else "") for k, p in home.furniture) + "."
    return RULES.format(days=len(journal), remember=remember, furniture=stands, journal="\nYour journal:\n\n" + written_down(journal, history) if history != "none" else "")


class Errand:
    """One errand, as a talk about what to do next."""
    SOON = 25           # turns after which what is not possible costs an act as well

    def __init__(self, home: GadgetHome, kind: str, number: int):
        self.home, self.kind, self.turns = home, kind, 0
        self.seen: set = set()
        home.begin(kind, number)
        self.person = next(i for i, t in home.things.items() if t.kind == PERSON)
        self._unseen: List[int] = []

    def begin(self) -> str:
        return f"The person wants: \"{self.home.task.words}\"\n{self._now()}"

    @property
    def over(self) -> bool:
        return self.home.done is not None

    def _room(self) -> str:
        home = self.home
        self.seen.add(home.place)
        return f"Room {home.place}: " + (", ".join(name_of(home, i) for i in home.in_view() if i != home.held) or "nothing")

    def _now(self, note: str = "") -> str:
        home, room = self.home, self._room()
        holds = name_of(home, home.held) if home.held is not None else "nothing"
        unseen = [r for r in range(home.n_places) if r not in self.seen]
        rooms = "" if unseen == self._unseen else "\nRooms not seen yet: " + (", ".join(map(str, unseen)) or "none") + "."
        self._unseen = unseen
        return (note + "\n" if note else "") + f"{room}.\nYou hold: {holds}.{rooms}"

    def _until(self, act: Act, worked, tries: int = 8) -> Optional[Sensed]:
        for _ in range(tries):
            if self.over:
                return None
            sensed = self.home.act(act)
            if worked(sensed):
                return sensed
        return None

    def _not(self, why: str) -> str:
        if self.turns > self.SOON:
            self.home._step()
        return self._now(f"Not possible: {why}.")

    def _felt(self, sensed: Optional[Sensed]) -> str:
        return "" if sensed is None or sensed.felt is None else f"It feels: {in_words(sensed.felt)}."

    def do(self, said: str) -> str:
        """Carry out what was said; returns what came of it."""
        self.turns += 1
        found = re.findall(r"action\s*:\s*(.+)", said, re.I)
        line = re.sub(r"[#\"'().:,*`\[\]]", " ", (found[0] if found else (said.strip().split("\n") or [""])[-1]).lower())
        words, numbers = line.split(), [int(x) for x in re.findall(r"(?<![a-z\-])\d+", line)]
        does = {"go": self._go, "take": self._take, "grab": self._take, "pick": self._take, "open": self._open, "read": self._read, "ask": self._ask,
                "use": self._use, "measure": self._use, "put": self._put, "drop": self._put, "taste": self._sense, "listen": self._sense, "give": self._give}
        if not words or words[0] not in does:
            return self._not("say one of the actions")
        return does[words[0]](words, numbers)

    def _go(self, words: List[str], numbers: List[int]) -> str:
        home = self.home
        if not numbers or not 0 <= numbers[0] < home.n_places:
            return self._not("say the number of a room, 0 to 11")
        if numbers[0] == home.place:
            return self._not("you are in that room already")
        passed = []
        while home.place != numbers[0] and not self.over:
            old = home.place
            home.act(Act(home.route(home.place, numbers[0])[0]))
            if home.place not in (old, numbers[0]) and home.place not in self.seen:
                passed.append(self._room())
        return self._now("On the way you saw: " + ". ".join(passed) + "." if passed else "")

    def _take(self, words: List[str], numbers: List[int]) -> str:
        home, view = self.home, self.home.in_view()
        i = numbers[0] if numbers else next((i for i in view if len(words) > 1 and words[-1] in (home.things[i].kind, looks_of(home, home.things[i].kind))), None)
        if i not in view or home.things[i].fixed:
            return self._not("no such thing to take in this room")
        if i == home.held:
            return self._not("you hold it already")
        if home.held is not None:
            self._until(Act("put"), lambda s: s.held is None)
        sensed = self._until(Act("grab", i), lambda s: s.held == i or s.hurt)
        return self._now("It hurts, so you let it go. It cannot be held." if sensed is not None and sensed.hurt else self._felt(sensed))

    def _open(self, words: List[str], numbers: List[int]) -> str:
        home = self.home
        if numbers and numbers[0] != home.place and numbers[0] < home.n_places:
            return self._not(f"you are in room {home.place}, go to room {numbers[0]} first")
        if home.place not in home.shut:
            return self._not("no shut cupboard here")
        opened = self._until(Act("open"), lambda s: home.place not in home.shut, 3 if home.lid(home.place) == "locked" else 8)
        return self._now("The cupboard is open." if opened is not None else "The cupboard stays locked.")

    def _read(self, words: List[str], numbers: List[int]) -> str:
        home = self.home
        if not any(home.things[i].kind == NOTEBOOK for i in home.in_view()):
            return self._not("the notebook is not here")
        sensed = self._until(Act("read"), lambda s: s.notes is not None)
        pages = {n: sensed.notes.page(n) for n in home._new_names} if sensed is not None else {}
        return self._now(" ".join(f"The notebook says: {n} is what looks like {looks_of(home, n)}." for n, page in pages.items() if page) or "The notebook says nothing about any name.")

    def _ask(self, words: List[str], numbers: List[int]) -> str:
        home = self.home
        if self.person not in home.in_view():
            return self._not("the person is not here")
        if "where" in words:
            heard, place = home.ask(f"where is the {words[-1]} ?").heard, home.place
            for x in heard:
                place = home.doors.get((place, x), place)
            return self._now(f"The person says: {' '.join(heard)}" + (f" (that is room {place})" if "go" in heard else ""))
        if not numbers and set(words) - {"ask", "what", "is", "it", "this", "the", "person"}:      # "ask what nifala" is not about the held thing
            return self._not("ask where NAME, or ask what NUMBER with a thing that is here")
        about = numbers[0] if numbers else home.held
        if about not in home.in_view():
            return self._not("say what you mean: ask where NAME, or ask what NUMBER with a thing that is here")
        return self._now(f"The person says: {' '.join(home.ask('what is this ?', about).heard)}")

    def _use(self, words: List[str], numbers: List[int]) -> str:
        home, view, held = self.home, self.home.in_view(), self.home.held
        kind = next((x for x in words if x in DOES), None)
        if kind is not None:
            device = next((i for i in view if home.things[i].kind == kind), None)
            if device is None:
                return self._not(f"the {kind} is not in this room")
            if held is None:
                return self._not("you hold nothing")
            before = home.state_of(held)
            return self._now(self._felt(self._until(Act("use", held, device), lambda s: home.state_of(held) is not before)))
        named = [i for x in words for i in view if x == home.things[i].kind and x in HOME_TOOLS]
        if words[0] == "measure":                                  # measure THING with TOOL
            numbers = [*(i for i in numbers[1:] or named or [held]), *numbers[:1]]
        elif len(numbers) == 1:
            numbers = [*named[:1], *numbers] if named and named[0] != numbers[0] else [*numbers, held]
        if len(numbers) < 2 or None in numbers:
            return self._not("say: use NUMBER on NUMBER")
        tool, thing = numbers[:2]
        if held is None or held not in (tool, thing):
            return self._not("you must hold one of the two")
        if tool not in view or thing not in view or tool == thing or home.things[thing].fixed or home.things[tool].fixed:
            return self._not("both must be here, one of them in your hand")
        before = home.state_of(thing)
        sensed = self._until(Act("use", thing, tool), lambda s: s.dial is not None or home.state_of(thing) is not before, 4)
        what = f"{name_of(home, tool)} on {name_of(home, thing)}: "
        if sensed is None:
            return self._now(what + "nothing happens.")
        if sensed.dial is not None:
            return self._now(what + f"the dial shows {100 * sensed.dial:.1f}.")
        if thing != held:
            return self._now(what + "done. (Take it to feel it.)")
        return self._now(what + "done. " + self._felt(self._until(Act("taste"), lambda s: s.felt is not None and "taste" in s.felt)))

    def _put(self, words: List[str], numbers: List[int]) -> str:
        held = self.home.held
        if held is None or numbers and numbers[0] != held:
            return self._not("you do not hold that")
        self._until(Act(words[0]), lambda s: s.held is None)
        return self._now(f"You {'dropped' if words[0] == 'drop' else 'put down'} {name_of(self.home, held)}." + (" (Take it to feel what came of it.)" if words[0] == "drop" else ""))

    def _sense(self, words: List[str], numbers: List[int]) -> str:
        if self.home.held is None or numbers and numbers[0] != self.home.held:
            return self._not("you do not hold that")
        sense = "taste" if words[0] == "taste" else "sound"
        return self._now(self._felt(self._until(Act(words[0]), lambda s: s.felt is not None and sense in s.felt)))

    def _give(self, words: List[str], numbers: List[int]) -> str:
        if self.person not in self.home.in_view():
            return self._not("the person is not here")
        if self.home.held is None or numbers and numbers[0] != self.home.held:
            return self._not("you do not hold that")
        self._until(Act("give"), lambda s: self.over)
        return ""


def run_errands(chats: Chats, home: GadgetHome, journal: Sequence[Sequence[str]], errands: Sequence[Tuple[str, int]], history: str,
                most_turns: int = 50, finished: Callable[[Dict[str, Any]], None] = lambda errand: None) -> None:
    """Calls `finished` with each errand as soon as it is over, since a run may take hours."""
    chats.share(rules(home, journal, history))
    waiting, going = list(errands), {}
    while waiting or going:
        for chat in range(chats.at_once):
            if chat not in going and waiting:
                going[chat] = Errand(home.with_help(), *(errand := waiting.pop(0)))
                going[chat].asked = errand
                going[chat].next, going[chat].told = going[chat].begin(), []
        replies = chats.say({chat: e.next for chat, e in going.items()}, 110)
        for chat, reply in replies.items():
            errand = going[chat]
            errand.told.append((errand.next, reply))
            errand.next = errand.do(reply)
            warned = "\nYou have done exactly this before. Do something else." if [r for _, r in errand.told].count(reply) > 2 else ""
            errand.next += warned
            if errand.over or errand.turns >= most_turns:
                finished({"errand": errand.asked, "right": bool(errand.home.done), "turns": errand.turns, "told": errand.told})
                chats.over(chat)
                del going[chat]


def shown_errands(asked: Collection[Tuple[str, int]], per_kind: int) -> List[Tuple[str, int]]:
    """The first few of each kind."""
    out: Dict[str, List[Tuple[str, int]]] = {}
    for kind, number in asked:
        out.setdefault(kind, []).append((kind, number))
    return [e for some in out.values() for e in some[:per_kind]]
