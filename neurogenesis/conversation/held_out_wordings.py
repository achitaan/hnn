"""
Wordings that no lesson uses, for testing whether the brain understands what is meant.

Written before the conversation code existed. DEV may be used while tuning. FINAL is only for
reporting a finished change: never tune on it, and never copy from it into the lessons.

  {r}  what is talked about ("the hot one", "it", "the bell")      {n}  an object's name
  {s}  taste, feel, look or sound     {v}  bite, touch, look at, listen to     {q}  a quality
  {w}  a word never heard before          {m}  what it means
"""

from __future__ import annotations

from typing import Dict, Tuple

Wordings = Dict[str, Tuple[str, ...]]

DEV: Wordings = {
    "scene": (
        "in front of me there is a {a}", "today i found a {a}", "look , a {a}", "we have got a {a}",
    ),
    "describe": (
        "could you say how {r} {s}s ?", "so what would {r} {s} like ?", "what happens when i {v} {r} ?",
        "suppose i {v} {r} .", "i am going to {v} {r} now .", "how might {r} {s} ?",
        "any idea how {r} would {s} ?", "we should {v} {r} .",
    ),
    "safe": ("would you call {r} safe ?", "so is {r} really safe ?", "can we say {r} is safe ?"),
    "confirm": (
        "would you say {r} is {q} ?", "so is {r} {q} or not ?", "are you sure {r} is {q} ?",
        "is {r} really {q} ?", "could {r} be {q} ?", "{r} is {q} , right ?",
    ),
    "identify": (
        "show me which one is {q} .", "can you name the {q} one ?", "so which of them would be {q} ?",
        "what do you call the {q} one ?", "one of these is {q} , which ?", "i wonder which one is {q} .",
    ),
    "same": (
        "okay , now {r} ?", "and how about {r} then ?", "sorry , i was asking about {r} .", "same for {r} ?",
    ),
    "add": (
        "oh , here comes a {n} .", "someone brings a {n} .", "i just put a {n} on the table .", "we also have a {n} now .",
    ),
    "remove": (
        "somebody took the {n} .", "we do not have the {n} any more .", "i just threw away the {n} .", "the {n} has left .",
    ),
    "tell": (
        "look , the {n} has become {q} .", "careful , the {n} is {q} today .", "by now the {n} is {q} .", "i made the {n} {q} .",
    ),
    "define": (
        "when i say {w} i mean {m} .", "{w} is just another word for {m} .", "you can say {w} for {m} .",
    ),
    "new_thing": ("some {w} is {q} and {q2} .", "you should know that a {w} is {q} and {q2} ."),
}

FINAL: Wordings = {
    "scene": (
        "on the table i notice a {a}", "guess what i brought , a {a}", "the box contains a {a}", "my friend gave me a {a}",
        "right here you can find a {a}",
    ),
    "describe": (
        "i would love to know how {r} {s}s .", "if you {v} {r} , what do you notice ?", "describe to me how {r} must {s} .",
        "what is it like to {v} {r} ?", "imagine that you {v} {r} .", "and what if somebody were to {v} {r} ?",
        "do you remember how {r} {s}s ?", "how do you think {r} {s}s ?", "why not {v} {r} ?",
        "give me an idea of how {r} {s}s .", "my sister wants to {v} {r} .", "in what way does {r} {s} ?",
    ),
    "safe": (
        "are you certain that {r} is safe ?", "would {r} be safe for a baby ?", "how safe is {r} ?",
        "my mother asks whether {r} is safe .",
    ),
    "confirm": (
        "do you believe {r} is {q} ?", "i think {r} is {q} , am i right ?", "has {r} always been {q} ?",
        "tell me honestly , is {r} {q} ?", "might {r} be a bit {q} ?", "{r} is {q} , is it not ?",
        "is it true that {r} is {q} ?", "would {r} be {q} if i checked ?", "people say {r} is {q} , do you agree ?",
        "does {r} seem {q} to you ?",
    ),
    "identify": (
        "pick out the {q} one for me .", "do you see anything {q} ?", "which thing here is {q} ?",
        "what would you say is {q} here ?", "i am looking for something {q} .", "point to whatever is {q} .",
        "there is something {q} here , what is it ?", "who knows which of those is {q} ?", "find me something {q} .",
        "what is that {q} thing called ?",
    ),
    "same": (
        "what of {r} ?", "oh and {r} too ?", "hang on , i really meant {r} .", "fine , but {r} ?",
        "let us do {r} next .", "no no , {r} .",
    ),
    "add": (
        "my friend just handed me a {n} .", "a {n} appears .", "let us bring in a {n} .", "oh look , somebody left a {n} here .",
        "i am adding a {n} .", "there , a {n} has joined them .",
    ),
    "remove": (
        "i gave the {n} to my friend .", "the dog ran off with the {n} .", "forget about the {n} , it is not here now .",
        "say goodbye to the {n} .", "the {n} disappeared .", "i will hide the {n} .",
    ),
    "tell": (
        "since this morning the {n} has been {q} .", "you know what , the {n} turned {q} .", "the {n} got {q} overnight .",
        "strangely , this {n} is {q} .", "somebody made the {n} {q} .", "it so happens that the {n} is {q} now .",
    ),
    "define": (
        "people who say {w} want to say {m} .", "{w} , that is like {m} .", "if something is {m} we call it {w} .",
        "do you know {w} ? it is the same as {m} .", "the word {w} stands for {m} .",
    ),
    "new_thing": (
        "every {w} is {q} and also {q2} .", "at home i have a {w} , it is {q} and {q2} .", "imagine a {w} , {q} and {q2} .",
    ),
}

# Ways of pointing out an object that lessons do not use
DEV_REFERENCES: Wordings = {
    "quality": ("that {q} one", "the thing that is {q}"),
    "name": ("that {n}", "this {n} here"),
    "place": ("the very {p} one",),
    "beside": ("the one just next to the {n}", "whatever is beside the {n}"),
    "it": ("it",),
    "other": ("that other one",),
}
FINAL_REFERENCES: Wordings = {
    "quality": ("the {q} thing", "the one which is {q}", "whichever is {q}"),
    "name": ("my {n}", "the {n} over there", "your {n}"),
    "place": ("the {p} thing", "the {p} of them"),
    "beside": ("the thing right beside the {n}", "the one standing next to the {n}"),
    "it": ("it",),
    "other": ("the other thing", "the other of the two"),
}
