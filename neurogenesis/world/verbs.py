"""
Everyday verbs, written by hand for this project: which sentences they are used in, and what can
be seen of everybody who takes part. Verbs in one row mean something of the same kind.

    kind: verbs / sentences / what is seen of whom

In the sentences V is the verb and every letter somebody or something: A and B are people, T is what
it is done to, P a place or another thing, I a tool. Those a sentence does not mention are there
all the same, except in sentences marked with "!", where nobody takes part but the ones named.
"P=is_end" after a sentence says what is seen there on top.
"""

from __future__ import annotations

from typing import Dict, List

TABLE = """
giving: give hand / A V T to B, A V B T / A acts had, T moves changes_hands, B gets is_end
getting: get buy catch / A V T, A V T from B / A acts gets, T moves changes_hands, B had is_start
taking: take steal / A V T, A V T from B / A acts gets touches, T touched changes_hands, B had
bringing: bring / A V T, A V T to B, A V B T / A acts moves, T moves, B is_end
feeding: feed / A V B, A V T to B, A V B with T / A acts, B swallows, T swallowed
carrying: carry / A V T !, A V T to P !P=is_end, A V T from P !P=is_start / A acts moves touches, T moves touched
holding: hold / A V T / A acts touches strains, T touched
hugging: hug / A V B / A acts touches embraces, B touched embraces
stroking: kiss lick tickle touch / A V T !, A V T with I !I=used / A acts touches, T touched
hitting: hit kick knock / A V T !, A V T with I !I=used I=swings / A acts swings, T touched
bumping: bump / A V into P / A moves touches, P touched
biting: bite / A V T, A V into T / A acts touches, T touched comes_apart
eating: eat drink / A V T / A acts swallows, T swallowed vanishes
breaking: break / A V T !, A V T with I !I=used, T V ! / A acts, T changes breaks
tearing: rip tear / A V T !, T V ! / A acts touches strains, T touched changes comes_apart
cutting: cut / A V T, A V T with I / A acts uses, T touched comes_apart, I used touches
opening: open close / A V T !, T V !, A V T with I !I=used / A acts, T changes
waking: wake / A V B !, B V ! / A acts, B changes sleeps
cleaning: wash wipe sweep clean dry / A V T !, A V T with I !I=used / A acts touches wiggles, T touched changes
cooking: cook / A V T !, A V T for B !B=gets, T V ! / A acts, T changes cooks
building: build make / A V T !, A V T from P !P=used, A V T for B !B=gets / A acts, T changes appears
drawing: draw write paint / A V T !, A V !, A V T on P !P=touched, A V on P !P=touched / A acts wiggles, T appears
covering: cover / A V P, A V P with T / A acts, P gets_covered, T moves touches
hiding: hide / A V T !, A V T from B !B=looks, A V !A=vanishes / A acts, T vanishes
putting: put / A V T on P, A V T in P / A acts, T moves settles, P is_end
dropping: drop / A V T !, A V T on P !P=is_end, T V ! / A acts had, T moves falls
pouring: pour spill dump / A V T !, A V T into P !P=is_end, T V into P !P=is_end / A acts, T moves flows
throwing: throw / A V T !, A V T to B !B=is_end, A V B T !B=is_end, A V T at P !P=is_end / A acts swings, T moves flies
pushing: push pull / A V T !, A V T to P !P=is_end, A V T from P !P=is_start / A acts strains touches, T moves touched
running: run walk hurry jump swim / A V !, A V to P !P=is_end, A V from P !P=is_start, A V across P !P=is_way / A acts moves
climbing: climb / A V !, A V P !P=touched P=is_way, A V on P !P=touched P=is_end / A acts moves strains
falling: fall / T V !, A V !, A V off P !P=is_start, T V on P !P=is_end / T moves falls, A moves falls
leaving: go leave / A V !, A V from P !P=is_start, A V to P !P=is_end / A moves vanishes
riding: ride skate / A V !, A V P !P=moves P=touched, A V on P !P=moves P=touched / A acts moves touches
sliding: slide swing / T V !, A V T !, T V across P !P=is_way / A acts, T moves swings
dancing: dance / A V !, A V with B !B=acts B=wiggles, A V across P !P=is_way / A acts wiggles moves
chasing: chase / A V B, A V after B / A acts moves looks, B moves
sitting: sit stand / A V !, A V on P !P=is_end, A V in P !P=is_end / A acts settles
sleeping: sleep / A V !, A V in P !P=is_place, A V on P !P=is_place / A sleeps
crying: cry smile laugh / A V !, A V at B !B=looks / A makes_a_face
singing: sing / A V !, A V to B !B=looks, A V for B !B=looks / A acts performs
looking: look / A V at T, A V at B / A looks, T looked_at, B looked_at
splashing: splash / A V P, A V P with T, A V T on P / A acts swings, P gets_covered changes, T moves flows
clapping: clap / A V !, A V for B !B=looks / A acts performs swings
"""


def read_table(text: str = TABLE) -> Dict[str, dict]:
    """verb -> its class, and its frames: the sentence, and what is seen of each one who takes part."""
    verbs: Dict[str, dict] = {}
    for row in filter(None, text.splitlines()):
        kind, rest = row.split(": ")
        words, sentences, seen = rest.split(" / ")
        sights = {who: more for who, *more in (part.split() for part in seen.split(", "))}
        frames = []
        for sentence in sentences.split(", "):
            sentence, only_named, extra = sentence.partition("!")
            parts: List = []
            prep = None
            for w in sentence.split():
                if w == "V":
                    parts.append("VERB")
                elif w.isupper():
                    parts.append([prep and [prep], w])
                    prep = None
                else:
                    prep = w
            named = [p[1] for p in parts if p != "VERB"]
            # Two that would do alike, as in "look at T" and "look at B", are never there together
            there = {
                who: list(more) for who, more in sights.items()
                if who in named or not only_named and more not in [sights.get(n) for n in named]
            }
            for item in extra.split():
                who, sight = item.split("=")
                there.setdefault(who, []).append(sight)
            frames.append({"sentence": parts, "seen": there})
        verbs.update({w: {"class": kind, "frames": frames} for w in words.split()})
    return verbs


VERBS: Dict[str, dict] = read_table()
CLASS_OF: Dict[str, str] = {v: d["class"] for v, d in VERBS.items()}

# Past and "is ... by" forms that do not follow the rule
IRREGULAR: Dict[str, str] = {
    "bite": "bit bitten", "break": "broke broken", "bring": "brought brought", "build": "built built", "buy": "bought bought",
    "catch": "caught caught", "cut": "cut cut", "draw": "drew drawn", "drink": "drank drunk", "eat": "ate eaten",
    "fall": "fell fallen", "feed": "fed fed", "get": "got got", "give": "gave given", "go": "went gone",
    "hide": "hid hidden", "hit": "hit hit", "hold": "held held", "leave": "left left", "make": "made made",
    "put": "put put", "ride": "rode ridden", "rip": "ripped ripped", "run": "ran run", "sing": "sang sung",
    "sit": "sat sat", "sleep": "slept slept", "slide": "slid slid", "stand": "stood stood", "steal": "stole stolen",
    "sweep": "swept swept", "swim": "swam swum", "swing": "swung swung", "take": "took taken", "tear": "tore torn",
    "throw": "threw thrown", "wake": "woke woken", "write": "wrote written",
}
_DOUBLED = frozenset("cut get hit hug put rip run sit swim clap drop knit".split())


def forms(verb: str) -> Dict[str, str]:
    """plain, s ("she eats"), ing ("eating"), past ("ate") and done ("is eaten") of a verb, also an invented one."""
    doubled = verb + verb[-1] if verb in _DOUBLED else verb
    stem = doubled[:-1] if verb.endswith("e") else doubled
    if verb.endswith("y") and verb[-2] not in "aeiou":
        s, regular = verb[:-1] + "ies", verb[:-1] + "ied"
    else:
        s, regular = verb + ("es" if verb.endswith(("s", "sh", "ch", "x", "o")) else "s"), stem + "ed"
    past, done = IRREGULAR.get(verb, f"{regular} {regular}").split()
    return {"plain": verb, "s": s, "ing": stem + "ing", "past": past, "done": done}
