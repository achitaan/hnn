"""
Wordings that no lesson uses, for testing whether the brain understands what is meant.

DEV, SECOND and THIRD may be used while tuning, but never copied into the lessons. SECOND was the
final set for the first version of the conversation code, THIRD the one for the wider lessons and the
first two versions with word forms. FINAL was written after those. It is only for reporting a finished
change: never tune on it.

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

SECOND: Wordings = {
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
SECOND_REFERENCES: Wordings = {
    "quality": ("the {q} thing", "the one which is {q}", "whichever is {q}"),
    "name": ("my {n}", "the {n} over there", "your {n}"),
    "place": ("the {p} thing", "the {p} of them"),
    "beside": ("the thing right beside the {n}", "the one standing next to the {n}"),
    "it": ("it",),
    "other": ("the other thing", "the other of the two"),
}

THIRD: Wordings = {
    "scene": (
        "my basket holds a {a}", "grandma left us a {a}", "can you see it , a {a}", "beside the window stands a {a}",
        "all i own is a {a}", "picture this , a {a}",
    ),
    "describe": (
        "were you to {v} {r} , what would happen ?", "remind me how {r} {s}s .", "it is time to {v} {r} .",
        "nobody told me how {r} {s}s .", "the baby tries to {v} {r} .", "does it feel nice to {v} {r} ?",
        "have you ever wanted to {v} {r} ?", "what a joy to {v} {r} !", "whenever we {v} {r} , what do we learn ?",
        "speaking of {r} , how does it {s} ?", "please explain how {r} {s}s .", "help me {v} {r} .",
        "what might {r} {s} like to a child ?", "just {v} {r} for a moment .",
    ),
    "safe": (
        "should we worry or is {r} safe ?", "is it safe , {r} ?", "promise me that {r} is safe .", "could anybody say {r} is safe ?",
        "for a child , is {r} safe ?",
    ),
    "confirm": (
        "doctor , is {r} {q} ?", "it seems to me {r} is {q} , true ?", "do we agree that {r} is {q} ?", "was {r} {q} all along ?",
        "i heard {r} is {q} , is that so ?", "should {r} be {q} ?", "honestly now , is {r} at all {q} ?", "must {r} be {q} ?",
        "did you notice whether {r} is {q} ?", "i bet {r} is {q} , correct ?", "is {r} what you would call {q} ?",
        "am i wrong or is {r} {q} ?",
    ),
    "identify": (
        "name the thing that is {q} .", "whichever is {q} , tell me its name .", "i need the {q} one , which is that ?",
        "who can spot the {q} one ?", "guess which one is {q} .", "out of all these , which is {q} ?", "is anything around here {q} ?",
        "one thing is {q} , but which one ?", "let me have something {q} .", "take me to the {q} one .", "can anybody see something {q} ?",
        "so , the {q} one is called what ?",
    ),
    "same": (
        "then {r} ?", "right , and {r} ?", "tell me the same about {r} .", "{r} as well ?", "and if it were {r} ?",
        "could you repeat that for {r} ?", "wait , not that one , {r} !", "let us turn to {r} .", "is that also true of {r} ?",
        "my question was about {r} .",
    ),
    "add": (
        "surprise , a {n} !", "we just got a {n} .", "a {n} falls from the sky .", "i have brought you a {n} .",
        "now watch , i set down a {n} .", "grandma sends a {n} .", "next to them i place a {n} .", "in walks my sister with a {n} .",
        "the postman delivered a {n} .",
    ),
    "remove": (
        "i sold the {n} .", "the {n} got lost .", "a bird stole the {n} .", "someone has eaten the {n} .", "no more {n} for us .",
        "i am taking the {n} back to the shop .", "the {n} is no longer with us .", "they carried the {n} out of the room .",
        "where did the {n} go ? it is gone .", "oh no , the {n} vanished .",
    ),
    "tell": (
        "after the rain the {n} is {q} .", "the {n} feels rather {q} now .", "believe it or not , the {n} is {q} .",
        "the {n} used to be different , now it is {q} .", "watch out , the {n} became {q} .", "my brother left the {n} {q} .",
        "from now on the {n} is {q} .", "all of a sudden the {n} was {q} .", "the {n} ended up {q} .",
    ),
    "define": (
        "by {w} i mean {m} .", "{w} describes things that are {m} .", "in my family {w} means {m} .", "a thing is {w} when it is {m} .",
        "you did not know ? {w} is {m} .", "let me teach you a word , {w} , it means {m} .", "everything {m} is {w} .",
        "{w} , in other words {m} .",
    ),
    "new_thing": (
        "a {w} would be {q} and {q2} .", "have a look at my {w} , so {q} and {q2} .", "all {w} are {q} and {q2} .",
        "a {w} is always {q} , and it is {q2} .", "there exists a {w} which is {q} and {q2} .",
    ),
}
THIRD_REFERENCES: Wordings = {
    "quality": ("the {q} object", "the one i find {q}", "our {q} friend", "the one that feels {q}"),
    "name": ("our {n}", "the {n} there", "that old {n}", "her {n}"),
    "place": ("the {p} object", "the {p} one of all"),
    "beside": ("the object beside the {n}", "the one right next to the {n}", "its friend beside the {n}"),
    "it": ("it",),
    "other": ("the other object", "the other one there", "the other of these"),
}

FINAL: Wordings = {
    "scene": (
        "behind the door i spy a {a}", "uncle tom packed a {a}", "someone has drawn a {a}", "what do we have , a {a}",
        "under my bed there is a {a}", "good morning , today we have a {a}",
    ),
    "describe": (
        "suppose we {v} {r} , what then ?", "do tell me how {r} {s}s .", "nothing is better than to {v} {r} .",
        "could anyone say how {r} {s}s ?", "it is fun to {v} {r} .", "let the baby {v} {r} .", "may i {v} {r} please ?",
        "is it nice to {v} {r} ?", "write down how {r} {s}s .", "in your own words , how does {r} {s} ?",
        "you had better {v} {r} .", "how did you find it to {v} {r} ?", "close your eyes and {v} {r} .", "how exactly does {r} {s} ?",
    ),
    "safe": (
        "can i trust that {r} is safe ?", "is {r} safe at home ?", "they told me {r} is safe , is that right ?",
        "before we play , is {r} safe ?", "surely {r} is safe ?",
    ),
    "confirm": (
        "excuse me , is {r} {q} ?", "in your view , is {r} {q} ?", "some claim {r} is {q} , is that true ?", "is {r} by any chance {q} ?",
        "could you check if {r} is {q} ?", "are you saying {r} is {q} ?", "i cannot tell , is {r} {q} ?", "would you agree that {r} is {q} ?",
        "is {r} even a bit {q} ?", "since when is {r} {q} ?", "is it a fact that {r} is {q} ?", "let me know whether {r} is {q} .",
    ),
    "identify": (
        "what among these is {q} ?", "i cannot find the {q} one , which is it ?", "say the name of the {q} one .",
        "which one would you call {q} ?", "help me find the {q} one .", "somewhere here is something {q} , what is it ?",
        "only one is {q} , which ?", "if i want something {q} , what do i take ?", "pass me the {q} one .",
        "what is the thing called that is {q} ?", "tell me the {q} one .", "do any of these seem {q} ?",
    ),
    "same": (
        "next question , {r} ?", "ah , and {r} ?", "what would you say about {r} ?", "again , but for {r} .", "how does it stand with {r} ?",
        "same thing , {r} ?", "not this , i meant {r} .", "let us look into {r} .", "does that go for {r} too ?", "i am curious about {r} too .",
    ),
    "add": (
        "guess what , a {n} !", "daddy brought home a {n} .", "a {n} drops onto the table .", "please welcome a {n} .",
        "i will place a {n} here .", "a {n} is new here .", "my aunt gave me a {n} .", "there is one more thing , a {n} .",
        "out of the bag comes a {n} .",
    ),
    "remove": (
        "i lent the {n} to a friend .", "the {n} is lost .", "a dog grabbed the {n} and ran .", "we finished the {n} .",
        "there goes the {n} , bye .", "i returned the {n} .", "the {n} is no longer here .", "she carried the {n} away .",
        "nobody can find the {n} any more .", "the {n} slipped away .",
    ),
    "tell": (
        "in the sun the {n} got {q} .", "please note that the {n} is {q} .", "to my surprise the {n} is {q} .",
        "the {n} changed , it is {q} now .", "take care , the {n} is really {q} .", "my father made the {n} {q} .",
        "as of today the {n} is {q} .", "the {n} is suddenly {q} .", "the {n} went {q} .",
    ),
    "define": (
        "to say {w} is to say {m} .", "{w} is used for things that are {m} .", "at my school {w} means {m} .",
        "you call something {w} if it is {m} .", "here is a new word , {w} , it means {m} .", "what is {m} is {w} .",
        "{w} , that is to say {m} .", "listen , {w} is the word for {m} .",
    ),
    "new_thing": (
        "a {w} must be {q} and {q2} .", "take my {w} , it is {q} and {q2} .", "a real {w} is {q} and {q2} .",
        "a {w} is {q} , and {q2} as well .", "somewhere there is a {w} , it is {q} and {q2} .",
    ),
}
FINAL_REFERENCES: Wordings = {
    "quality": ("the {q} item", "the one i call {q}", "that lovely {q} one", "the one that seems {q}"),
    "name": ("the big {n}", "the {n} right here", "this old {n}", "my dear {n}"),
    "place": ("the {p} item", "the {p} one you see"),
    "beside": ("the item beside the {n}", "the one just beside the {n}", "the neighbour next to the {n}"),
    "it": ("it",),
    "other": ("the other item", "the other one over there", "the remaining other one"),
}
