"""
Wordings that no lesson uses, for testing whether the brain understands what is meant.

DEV, SECOND and THIRD may be used while tuning, but never copied into the lessons. SECOND was the
final set for the first version of the conversation code, THIRD the one for the wider lessons and the
first two versions with word forms. FINAL was written after those, FINAL_2 too; both were used for several reports, and FINAL for tuning after
round 3. FINAL_3 was written then. FINAL_2 and FINAL_3 are only for reporting a finished
change: never tune on them. NIGHTS was written before anything about sleep (`nights`) was tried, for
reporting that; the same holds for it. TALK is for tuning, like DEV and SECOND, but as hard as THIRD and NIGHTS.
WATCHED was written before the brain learned what verbs do to things (`outcomes`), and has been used once, for
reporting that. FINAL_2 was looked at while tuning that, so with `outcomes` it is no longer unseen.
FINAL_4 was written before the brain could ask whether a thing is gone, and used twice for reporting that. Since then it
is for tuning. FINAL_5 was written before looking for the turns that the knowledge of verbs had cost, and has been used
twice, for reporting that and follow-ups.

GONE and STILL_THERE are sentences in which something happens to a thing. After the first it is out of
reach, after the others it is not. GONE_FINAL and STILL_THERE_FINAL are only for reporting, and have been used
more than once. The _TWICE sets are pairs of sentences with the same verb, for tuning; GONE_TWICE_FINAL and
STILL_THERE_TWICE_FINAL are only for reporting, and have been used twice.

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

NIGHTS: Wordings = {
    "scene": (
        "under the tree lies a {a}", "the drawer is full , i count a {a}", "uncle showed me a {a}", "what a day , we got a {a}",
        "behind the door waits a {a}",
    ),
    "describe": (
        "once you {v} {r} , tell me everything .", "i forgot how {r} {s}s .", "would it be fun to {v} {r} ?",
        "teacher , how does {r} {s} ?", "the children all want to {v} {r} .", "suppose nobody ever told you how {r} {s}s .",
        "it must be strange to {v} {r} .", "how exactly does {r} {s} ?", "so you {v} {r} , and then ?", "let him {v} {r} for once .",
        "i am curious how {r} {s}s .", "first you {v} {r} .",
    ),
    "safe": (
        "grandpa says {r} is safe , true ?", "since when is {r} safe ?", "is {r} safe enough for us ?", "swear to me that {r} is safe .",
    ),
    "confirm": (
        "am i dreaming or is {r} {q} ?", "why , is {r} {q} ?", "to your mind , is {r} {q} ?", "has {r} turned {q} ?",
        "let me guess , {r} is {q} ?", "is {r} by any chance {q} ?", "everybody claims {r} is {q} , is it so ?",
        "surely {r} is {q} ?", "can we agree {r} is {q} ?", "is {r} truly {q} ?",
    ),
    "identify": (
        "pass me the {q} one .", "one of you is {q} , who ?", "which would you pick if you wanted something {q} ?",
        "is one of those {q} ?", "get me whatever feels {q} .", "i spy something {q} .", "say the name of the {q} one .",
        "what around here is {q} ?", "there , the {q} one , what is it ?", "touch nothing but tell me what is {q} .",
    ),
    "same": (
        "next question , {r} ?", "alright , {r} then .", "and what would you say of {r} ?", "forget that , {r} .",
        "same thing , but {r} .", "how do things stand with {r} ?", "fine , {r} now .", "and does that go for {r} ?",
    ),
    "add": (
        "a {n} lands beside us .", "guess who comes , a {n} .", "i pulled a {n} out of the box .", "they handed us a {n} .",
        "make room for a {n} .", "a new thing , a {n} .", "uncle carries in a {n} .", "we are getting a {n} .",
    ),
    "remove": (
        "the {n} was stolen .", "nobody has the {n} now .", "uncle walked away with the {n} .", "the {n} sank into the river .",
        "i returned the {n} to its owner .", "the {n} is out of sight .", "we handed the {n} back .", "the baby swallowed the {n} .",
        "farewell , dear {n} .",
    ),
    "tell": (
        "overnight the {n} became {q} .", "feel this , the {n} is {q} .", "somehow the {n} turned out {q} .",
        "as of today the {n} is {q} .", "mother keeps the {n} {q} .", "it happened , the {n} is {q} .", "the {n} suddenly went {q} .",
        "the {n} is {q} for a change .",
    ),
    "define": (
        "{w} , you know , is {m} .", "where i live {w} means {m} .", "by the way , {w} is {m} .", "take {w} to mean {m} .",
        "a {w} thing is a {m} thing .", "in short , {w} is {m} .", "remember , {w} stands for {m} .",
    ),
    "new_thing": (
        "a good {w} is {q} and {q2} .", "nothing beats a {w} , it is {q} and {q2} .", "at school we have a {w} , {q} and {q2} .",
        "a {w} should be {q} and {q2} .",
    ),
}
NIGHTS_REFERENCES: Wordings = {
    "quality": ("the {q} piece", "the one you find {q}", "that rather {q} one"),
    "name": ("your {n} there", "their {n}", "this old {n}"),
    "place": ("the {p} piece", "the {p} one we saw"),
    "beside": ("the piece next to the {n}", "the one close beside the {n}"),
    "it": ("it",),
    "other": ("the other piece", "that other one there"),
}

# Written after FINAL had been seen and used, and before the brain could tell kinds of words from how
# they are used in real speech. For reporting that change; like FINAL it is not for tuning. It was
# looked at on the tuning brains 1 to 4 to see whether the change was worth keeping, which stayed as it was.
FRESH: Wordings = {
    "scene": (
        "grandpa carries a {a}", "daddy hides a {a}", "under the bed lies a {a}", "yesterday mommy bought a {a}",
        "inside this bag you find a {a}", "we borrowed a {a}",
    ),
    "describe": (
        "daddy forgot how {r} {s}s .", "maybe we can {v} {r} later .", "hurry , {v} {r} !", "grandpa always wanted to {v} {r} .",
        "explain to your brother how {r} {s}s .", "careful when you {v} {r} .", "why does {r} {s} like that ?",
        "who wants to {v} {r} first ?", "guess how {r} {s}s .", "sweetie , {v} {r} again .", "did you already {v} {r} ?",
        "before lunch we {v} {r} .", "she remembers how {r} {s}s .", "i bet you love to {v} {r} .",
    ),
    "safe": (
        "mommy worries , is {r} safe ?", "can babies have {r} , is it safe ?", "swear that {r} is safe .", "is {r} safe enough for kids ?",
        "grandpa says {r} is safe , really ?",
    ),
    "confirm": (
        "hey , is {r} {q} ?", "daddy claims {r} is {q} , correct ?", "is {r} getting {q} ?", "did {r} ever feel {q} ?",
        "sweetie , is {r} {q} today ?", "why , is {r} {q} ?", "suppose {r} is {q} , true ?", "does {r} usually feel {q} ?",
        "is {r} probably {q} ?", "would grandpa call {r} {q} ?", "is {r} too {q} for you ?", "{r} is pretty {q} , huh ?",
    ),
    "identify": (
        "grab the {q} one .", "pass me the {q} one .", "where did the {q} one go ?", "daddy wants something {q} .",
        "try finding the {q} one .", "which toy is {q} ?", "whose is the {q} one ?", "who took the {q} one , what is it ?",
        "i dropped the {q} one , which is it ?", "bring grandpa whatever is {q} .", "touch only what is {q} .", "hey , what is so {q} ?",
    ),
    "same": (
        "hey , and {r} ?", "alright , {r} now .", "hm , {r} ?", "daddy means {r} .", "forget that , {r} .",
        "same thing with {r} .", "again , but with {r} .", "oops , i wanted {r} .", "how come not {r} ?", "maybe {r} instead ?",
    ),
    "add": (
        "yay , a {n} !", "daddy made us a {n} .", "grandpa carried in a {n} .", "wow , a {n} popped up .", "mommy hands you a {n} .",
        "i pulled a {n} out of the closet .", "your brother built a {n} .", "today we picked up a {n} .", "whoops , there sits a {n} .",
    ),
    "remove": (
        "daddy dropped the {n} and it broke .", "grandpa grabbed the {n} and left .", "the {n} fell behind the couch .",
        "mommy washed the {n} away .", "your brother swallowed the {n} .", "we returned the {n} .", "the {n} drove off .",
        "a monkey snatched the {n} .", "all the {n} is finished .", "they threw the {n} into the garbage .",
    ),
    "tell": (
        "yikes , the {n} is {q} .", "daddy painted the {n} and now it is {q} .", "the {n} suddenly turned {q} .", "wow , the {n} feels so {q} .",
        "mommy keeps the {n} {q} .", "the {n} went all {q} .", "remember , the {n} is {q} .", "grandpa left the {n} {q} .",
        "the {n} is extremely {q} tonight .",
    ),
    "define": (
        "grandpa says {w} for {m} .", "{w} , sweetie , means {m} .", "kids say {w} when something is {m} .", "yes , {w} is really {m} .",
        "when daddy says {w} he means {m} .", "{w} basically means {m} .", "a {w} thing feels {m} .", "guess what , {w} means {m} .",
    ),
    "new_thing": (
        "daddy built a {w} , it is {q} and {q2} .", "wow , a {w} , it is so {q} and {q2} .", "grandpa owns a {w} that is {q} and {q2} .",
        "my {w} feels {q} and {q2} .", "careful , a {w} is {q} and {q2} .",
    ),
}
FRESH_REFERENCES: Wordings = {
    "quality": ("the {q} toy", "the one that feels {q}", "daddy 's {q} one"),
    "name": ("our {n}", "grandpa 's {n}", "that silly {n}"),
    "place": ("the {p} toy", "the {p} one we saw"),
    "beside": ("the one close beside the {n}", "the toy next to the {n}"),
    "it": ("it",),
    "other": ("the other toy", "that other one there"),
}
TALK: Wordings = {
    "scene": (
        "my pocket holds a {a}", "look at all this , a {a}", "the shelf carries a {a}", "a gift for you , a {a}",
        "inside the bag hides a {a}", "what have we got , a {a}",
    ),
    "describe": (
        "go ahead and {v} {r} .", "nobody dares to {v} {r} .", "what was it like to {v} {r} ?", "i can never remember how {r} {s}s .",
        "tell the class how {r} {s}s .", "quickly , {v} {r} !", "how badly does {r} {s} ?",
        "grandpa used to {v} {r} .", "were i to {v} {r} , then what ?", "enough talk , {v} {r} .", "it is said that you should {v} {r} .",
    ),
    "safe": (
        "nothing wrong with {r} , it is safe ?", "is {r} safe at all ?", "can a baby have {r} , is it safe ?", "i hope {r} is safe .",
    ),
    "confirm": (
        "are you telling me {r} is {q} ?", "say , is {r} {q} ?", "or is {r} {q} after all ?", "everyone thinks {r} is {q} , true or false ?",
        "how come {r} is {q} ?", "no way , {r} is {q} ?", "in your opinion is {r} {q} ?",
        "{r} , {q} or not ?", "{r} cannot be {q} , or can it ?",
    ),
    "identify": (
        "fetch the {q} one .", "somewhere here is something {q} .", "bring the one you think is {q} .", "who is the {q} one ?",
        "which among them feels {q} ?", "the {q} one , please .", "any {q} ones ?", "one must be {q} , tell me which .",
        "i lost something {q} , have you seen it ?", "guess what is {q} .",
    ),
    "same": (
        "moving on , {r} ?", "ask yourself the same of {r} .", "likewise {r} ?", "and as for {r} ?", "again , for {r} .",
        "that was the wrong one , take {r} .", "it applies to {r} too ?", "once more with {r} .",
    ),
    "add": (
        "hooray , a {n} !", "a {n} joins the party .", "dad hands over a {n} .", "out of nowhere came a {n} .",
        "i drew a {n} from the bag .", "there goes a {n} onto the table .", "they delivered a {n} .",
    ),
    "remove": (
        "dad packed up the {n} .", "a fox grabbed the {n} .", "i mailed the {n} to a friend .", "so long , {n} .",
        "nobody can find the {n} .", "the {n} drowned .", "we traded the {n} .",
    ),
    "tell": (
        "since breakfast the {n} is {q} .", "touch it , the {n} went {q} .", "dad left the {n} {q} .", "alas , the {n} is {q} .",
        "the {n} appears {q} today .", "the {n} came back {q} .", "from here the {n} is {q} .", "with time the {n} grew {q} .",
    ),
    "define": (
        "{w} translates to {m} .", "{w} equals {m} .", "whatever is {m} is {w} .", "{w} is how we say {m} .",
        "note this , {w} means {m} .", "to me {w} sounds like {m} .", "{w} is our word for {m} .",
    ),
    "new_thing": (
        "i dreamed of a {w} , {q} and {q2} .", "a {w} was {q} and {q2} .",
    ),
}

# Like FRESH full of everyday words that no lesson has. Written after the kinds of words were finished
# and their stand-ins given up where they lead nowhere, which was found with FRESH. Only for reporting.
EVERYDAY: Wordings = {
    "scene": (
        "auntie keeps a {a}", "behind the door stands a {a}", "somebody left a {a} outside", "the baby holds a {a}",
        "this morning i bumped into a {a}", "on your chair sits a {a}",
    ),
    "describe": (
        "honey , please {v} {r} once more .", "nobody told me how {r} {s}s .", "quick , {v} {r} !", "shall we {v} {r} ?",
        "the baby tries to {v} {r} .", "how exactly does {r} {s} ?", "after your nap you can {v} {r} .", "auntie asked how {r} {s}s .",
        "come here and {v} {r} .", "were you hoping to {v} {r} ?", "just {v} {r} for a minute .", "describe how {r} {s}s .",
    ),
    "safe": (
        "should the baby have {r} , is it safe ?", "auntie thinks {r} is safe , does she have a point ?", "is {r} still safe ?",
        "promise me {r} is safe .", "do you believe {r} is safe ?",
    ),
    "confirm": (
        "honey , is {r} {q} ?", "is {r} still {q} ?", "auntie thinks {r} is {q} , does she have a point ?", "do you believe {r} is {q} ?",
        "is {r} always {q} ?", "was {r} {q} before ?", "is {r} even {q} ?", "gosh , is {r} that {q} ?", "{r} is quite {q} , no ?",
        "is {r} a bit {q} ?", "does the baby find {r} {q} ?",
    ),
    "identify": (
        "fetch the {q} one .", "point to the {q} one .", "where is the {q} one hiding ?", "the baby wants the {q} one .",
        "please find something {q} .", "which thing is {q} ?", "honey , where is the {q} one ?", "pick up whatever is {q} .",
        "auntie lost the {q} one , which was it ?", "is there anything {q} here ?", "only one of these is {q} , find it .",
    ),
    "same": (
        "honey , and {r} ?", "next , {r} .", "well , {r} ?", "not that , {r} .", "try {r} instead .", "the baby means {r} .",
        "once more , with {r} .", "and now for {r} .", "actually , {r} please .",
    ),
    "add": (
        "auntie sent us a {n} .", "gosh , a {n} !", "the baby found a {n} .", "uncle drops off a {n} .", "a {n} fell from the shelf .",
        "surprise , a {n} !", "we got a {n} from the store .", "somebody parked a {n} here .",
    ),
    "remove": (
        "auntie packed up the {n} .", "the baby ate the {n} .", "uncle sold the {n} .", "the {n} rolled under the couch .",
        "we lost the {n} .", "the {n} went home .", "somebody stole the {n} .", "no more {n} now .", "we gave the {n} back .",
    ),
    "tell": (
        "gosh , the {n} is {q} .", "auntie made the {n} {q} .", "the {n} is all {q} now .", "after lunch the {n} was {q} .",
        "somehow the {n} became {q} .", "honey , the {n} is {q} again .", "the {n} is awfully {q} .", "since yesterday the {n} is {q} .",
    ),
    "define": (
        "auntie says {w} instead of {m} .", "{w} , honey , is the same as {m} .", "babies say {w} , they mean {m} .",
        "{w} just means {m} .", "if something is {w} it is {m} .", "remember , {w} means {m} .",
    ),
    "new_thing": (
        "auntie bought a {w} , it is {q} and {q2} .", "gosh , a {w} is {q} and {q2} .", "uncle has a {w} that feels {q} and {q2} .",
        "every {w} is both {q} and {q2} .", "the baby has a {w} , {q} and {q2} .",
    ),
}
EVERYDAY_REFERENCES: Wordings = {
    "quality": ("the {q} thing", "that {q} one", "auntie 's {q} one"),
    "name": ("your {n}", "auntie 's {n}", "this little {n}"),
    "place": ("the {p} thing", "the {p} one there"),
    "beside": ("the one right by the {n}", "the thing next to the {n}"),
    "it": ("it",),
    "other": ("the other thing", "the other one over there"),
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

# Written for telling leaving, mentioning and describing apart, at the same time as FINAL by somebody else.
# Only for reporting, too.
FINAL_2: Wordings = {
    "scene": (
        "what i have with me is a {a}", "say hello to a {a}", "my room is full , it has a {a}", "we begin with a {a}",
        "on the shelf stands a {a}",
    ),
    "describe": (
        "would it be fun to {v} {r} ?", "tell the others how {r} {s}s .", "dad is going to {v} {r} .",
        "how come {r} {s}s that way ?", "today you get to {v} {r} .", "how {s}s {r} , would you say ?",
        "after you {v} {r} , tell me about it .", "i forgot how {r} {s}s .", "guess how {r} {s}s .",
        "everybody should {v} {r} once .", "close your eyes and {v} {r} .", "what comes to mind when you {v} {r} ?",
    ),
    "safe": (
        "can a small child have {r} , is it safe ?", "i hope {r} is safe , is it ?", "who says {r} is safe ?",
        "before we play , is {r} safe ?",
    ),
    "confirm": (
        "is it known whether {r} is {q} ?", "tell the truth , is {r} {q} ?", "{r} must be {q} , or not ?",
        "would people call {r} {q} ?", "is {r} by any chance {q} ?", "to you , is {r} {q} ?", "had you thought {r} was {q} ?",
        "is {r} {q} , do you reckon ?", "i cannot tell , is {r} {q} ?", "is {r} in fact {q} ?",
    ),
    "identify": (
        "somebody wants the {q} one , which is it ?", "of all the things here , what is {q} ?", "i lost sight of the {q} one , what was it ?",
        "help me find the {q} one .", "touch the {q} one and say its name .", "what have we got that is {q} ?",
        "which one did they call {q} ?", "bring the {q} one over here .", "is one of them {q} ?", "what would be {q} among these ?",
    ),
    "same": (
        "how does that go for {r} ?", "good , and what of {r} then ?", "let me ask that about {r} .", "and in the case of {r} ?",
        "once more , but for {r} .", "oops , i wanted {r} .", "same thing with {r} ?", "and for {r} ?",
    ),
    "add": (
        "a {n} joins us .", "from my pocket i pull a {n} .", "dad comes in with a {n} .", "there , now we own a {n} .",
        "one more thing , a {n} .", "look what the cat dragged in , a {n} .", "a {n} lands on the table .", "let a {n} be here too .",
    ),
    "remove": (
        "the {n} is out of the game .", "dad has carried off the {n} .", "we wave goodbye to the {n} .", "the {n} slipped out of the door .",
        "nobody can find the {n} , it is gone .", "the {n} has been thrown away .", "my cousin walked away with the {n} .",
        "i no longer have the {n} .", "the {n} is off to another house .", "a fox grabbed the {n} and ran .",
        "that was the last of the {n} , all gone .", "i mailed the {n} to grandma .",
    ),
    "tell": (
        "the {n} has turned out {q} .", "since noon the {n} is {q} .", "guess what , the {n} is {q} now .", "after lunch the {n} was {q} .",
        "dad says the {n} is {q} from today .", "for some reason the {n} is {q} .", "bit by bit the {n} became {q} .",
    ),
    "define": (
        "the meaning of {w} is {m} .", "grandma says {w} for {m} .", "{w} , you know , {m} .", "to me {w} and {m} mean one thing .",
        "in plain words , {w} is {m} .", "{m} things are what we call {w} .", "think of {w} as {m} .",
    ),
    "new_thing": (
        "one finds that a {w} is {q} and {q2} .", "a real {w} is {q} and {q2} .", "you will like a {w} , it is {q} and {q2} .",
        "here , a {w} , rather {q} and {q2} .",
    ),
}
FINAL_2_REFERENCES: Wordings = {
    "quality": ("the {q} guy", "the one that is so {q}", "the {q} item", "the one known to be {q}"),
    "name": ("the good old {n}", "our little {n}", "the {n} we have"),
    "place": ("the {p} item", "the {p} one we saw"),
    "beside": ("the item next to the {n}", "the one that lies beside the {n}"),
    "it": ("it",),
    "other": ("the other item", "the other one we have"),
}

# Written after round 3 had made small talk with FINAL worse, before anybody looked into why. Only for reporting.
FINAL_3: Wordings = {
    "scene": (
        "in the attic i discovered a {a}", "let us imagine a {a}", "the postman delivered a {a}", "in the garden there stands a {a}",
        "for you i have brought a {a}",
    ),
    "describe": (
        "what will it be like to {v} {r} ?", "can you put into words how {r} {s}s ?", "shall we {v} {r} together ?", "i would love to {v} {r} .",
        "can you remember how {r} {s}s ?", "grandpa wants to {v} {r} .", "what do you expect if i {v} {r} ?", "in one sentence , how does {r} {s} ?",
        "now it is your turn to {v} {r} .", "i have always asked myself how {r} {s}s .", "try and {v} {r} .", "what is it like when you {v} {r} ?",
    ),
    "safe": (
        "is it okay to play with {r} , is it safe ?", "tell me honestly , is {r} safe ?", "do we know that {r} is safe ?", "would you say that {r} is safe for kids ?",
    ),
    "confirm": (
        "am i right that {r} is {q} ?", "what do you think , is {r} {q} ?", "i heard {r} is {q} , is it ?", "does it look to you as if {r} is {q} ?",
        "is {r} usually {q} ?", "one question , is {r} {q} ?", "is it correct that {r} is {q} ?", "we were arguing , is {r} {q} ?",
        "is {r} {q} , yes or no ?", "should i call {r} {q} ?",
    ),
    "identify": (
        "which of these things is {q} ?", "please give me the name of the {q} one .", "what here would you call {q} ?", "where do i find the {q} one ?",
        "who can tell me which one is {q} ?", "my friend likes the {q} one , which one is that ?", "i am thinking of the {q} one , which is that ?",
        "which one is {q} , do you know ?", "point at the {q} one .", "one is {q} , the others are not , which one ?",
    ),
    "same": (
        "fine , but what about {r} ?", "now the same question for {r} .", "and is it like that with {r} ?", "all right , next is {r} .",
        "what if i asked about {r} ?", "no wait , {r} i mean .", "and {r} , what about that ?", "please answer that for {r} .",
    ),
    "add": (
        "my sister hands us a {n} .", "i have one more , a {n} .", "surprise , here is a {n} !", "a {n} rolls into the room .",
        "next to it i put a {n} .", "our guest has a {n} with him .", "a {n} was added just now .", "suddenly there is a {n} too .",
    ),
    "remove": (
        "i brought the {n} back to its owner .", "all of a sudden the {n} was gone .", "a bird flew off with the {n} .", "the {n} is not on the table any more .",
        "they came and took the {n} .", "we have no {n} any longer .", "i put the {n} away .", "the {n} got lost on the way .",
        "the {n} does not live here any more .", "the {n} had to leave .",
    ),
    "tell": (
        "the {n} is no longer the same , it is {q} .", "over night the {n} got {q} .", "what a pity , the {n} is {q} now .", "it seems that the {n} is {q} now .",
        "word has it that the {n} is {q} .", "little by little the {n} turned {q} .", "the {n} turned {q} in the end .", "oh , the {n} is {q} today .",
    ),
    "define": (
        "do you know the word {w} ? it means {m} .", "{w} is a funny word for {m} .", "in our street {w} means {m} .", "if something is {w} then it is {m} .",
        "{w} is how my brother says {m} .", "remember this , {w} means {m} .", "some people say {w} instead of {m} .",
    ),
    "new_thing": (
        "every {w} is {q} and {q2} .", "have you heard of a {w} ? it is {q} and {q2} .", "my neighbour owns a {w} , it is {q} and {q2} .",
        "a {w} is always {q} and {q2} .", "imagine a {w} that is {q} and {q2} .",
    ),
}
FINAL_3_REFERENCES: Wordings = {
    "quality": ("the {q} thingy", "the {q} one we have here", "the one that is really {q}", "the one we know is {q}"),
    "name": ("this nice {n}", "the {n} of yours", "the {n} by my side"),
    "place": ("the {p} thingy", "the {p} one along the row"),
    "beside": ("the object next to the {n}", "the one right beside the {n}"),
    "it": ("it",),
    "other": ("the other thingy", "the other one of the lot"),
}
# FINAL_3 on the branch that taught what verbs do to things; renamed, since round 3 had a FINAL_3 of its own
WATCHED: Wordings = {
    "scene": (
        "what do we have today , a {a}", "come and see , a {a}", "under the bed i spy a {a}", "my pocket holds a {a}",
        "this morning i woke up to a {a}", "somebody lent me a {a}",
    ),
    "describe": (
        "shall we {v} {r} ?", "ever wondered how {r} {s}s ?", "mommy lets me {v} {r} .", "i cannot remember how {r} {s}s .",
        "be so kind and {v} {r} .", "with your own words , how does {r} {s} ?", "what surprises you when you {v} {r} ?",
        "a baby would love to {v} {r} .", "dare to {v} {r} ?", "it has been long since we {v} {r} .",
        "how {r} {s}s is what i want to hear .", "quick , {v} {r} !",
    ),
    "safe": (
        "nothing bad happens with {r} , it is safe , no ?", "do grown ups think {r} is safe ?", "am i allowed near {r} , is it safe ?",
        "how do you know {r} is safe ?",
    ),
    "confirm": (
        "suppose i asked , is {r} {q} ?", "is it a fact that {r} is {q} ?", "{r} , {q} or no ?", "grandpa claims {r} is {q} , what do you think ?",
        "one question , is {r} {q} ?", "is {r} truly {q} ?", "you would agree {r} is {q} , yes ?", "would you bet that {r} is {q} ?",
        "might it be that {r} is {q} ?", "is {r} feeling {q} ?", "look again , is {r} {q} ?",
    ),
    "identify": (
        "where can i see something {q} ?", "tell mommy which one is {q} .", "of these toys , which is {q} ?", "i spy something {q} , what is it ?",
        "please name whatever is {q} .", "the {q} one , do you know what it is ?", "who is the {q} one here ?", "pass me the {q} one .",
        "can you tell which one is {q} ?", "one of them must be {q} , which one ?", "quick , what is {q} ?",
    ),
    "same": (
        "alright , {r} now ?", "does the same go for {r} ?", "um , and {r} ?", "let us ask that of {r} .", "sorry , not that , {r} .",
        "forget that one , what about {r} ?", "now over to {r} .", "how would it be for {r} ?", "try that with {r} .",
    ),
    "add": (
        "mommy hands me a {n} .", "ta da , a {n} !", "a {n} walks in .", "we went to the shop and got a {n} .", "i am bringing out a {n} .",
        "here you go , a {n} .", "it is my birthday and i got a {n} .", "now a {n} sits here as well .", "out of the box comes a {n} .",
    ),
    "remove": (
        "mommy packed the {n} into her bag .", "the {n} is nowhere to be seen .", "my brother snatched the {n} .", "we returned the {n} to its owner .",
        "the {n} rolled under the fence and was gone .", "i swapped the {n} for some candy .", "daddy drove off with the {n} .", "the {n} has moved to another town .",
        "the baby swallowed the {n} .", "poof , the {n} is gone .", "they shipped the {n} far away .", "the garbage man took the {n} .",
        "i buried the {n} in the garden .", "no {n} here any longer .",
    ),
    "tell": (
        "my goodness , the {n} is {q} .", "the {n} was left in the yard and is now {q} .", "after its nap the {n} feels {q} .",
        "mommy says the {n} has gotten {q} .", "bad news , the {n} is {q} .", "as you can see the {n} is {q} .", "the {n} is {q} , i just checked .",
        "little by little the {n} got {q} .",
    ),
    "define": (
        "{w} , i was told , is {m} .", "a fancy word for {m} is {w} .", "{w} has the same meaning as {m} .", "kids say {w} if something is {m} .",
        "daddy taught me that {w} means {m} .", "do not worry , {w} is only {m} .", "if you hear {w} , think {m} .",
    ),
    "new_thing": (
        "guess what , a {w} is {q} and {q2} .", "i once held a {w} , it was {q} and {q2} .", "your average {w} is {q} and {q2} .",
        "a {w} , as we know , is {q} and {q2} .", "mommy says a {w} is {q} and {q2} .",
    ),
}
WATCHED_REFERENCES: Wordings = {
    "quality": ("the {q} toy", "the one with the {q} feel", "that {q} friend of ours", "the one that seems {q}"),
    "name": ("the {n} of ours", "this lovely {n}", "daddy's {n}", "the {n} from before"),
    "place": ("the {p} toy", "the {p} one you saw"),
    "beside": ("the toy next to the {n}", "the one that is right beside the {n}"),
    "it": ("it",),
    "other": ("the other toy", "the other one over there"),
}

GONE: Tuple[str, ...] = (
    "a thief took the {n} .", "my uncle has eaten the {n} .", "the mouse stole the {n} .", "i gave the {n} to the neighbor .",
    "she sold the {n} at the market .", "i lost the {n} .", "a crow grabbed the {n} .", "my sister hid the {n} .",
    "the {n} was stolen last night .", "the {n} got eaten .", "the {n} has been sold .", "i will mail the {n} to my aunt .",
    "he is throwing the {n} into the river .", "a giant drank the {n} .", "grandpa finished the {n} .", "the wind took the {n} .",
    "the {n} was sent to grandpa .", "i donated the {n} .", "a robber grabbed the {n} .", "my cousin kept the {n} for himself .",
    "the {n} left with the train .", "somebody pinched the {n} from us .", "the teacher confiscated the {n} .", "the {n} was lost at sea .",
    "the cook used up the {n} .", "my aunt bought the {n} from me .", "the fish swallowed the {n} .", "the {n} was given to the poor .",
)
STILL_THERE: Tuple[str, ...] = (
    "a thief watched the {n} .", "my uncle has cleaned the {n} .", "the mouse sniffed the {n} .", "i showed the {n} to the neighbor .",
    "she painted the {n} at the market .", "i found the {n} .", "a crow pecked the {n} .", "my sister washed the {n} .",
    "the {n} was painted last night .", "the {n} got scratched .", "the {n} has been washed .", "i will describe the {n} to my aunt .",
    "he is turning the {n} around .", "a giant tickled the {n} .", "grandpa fixed the {n} .", "the wind shook the {n} .",
    "the {n} was admired by grandpa .", "i patted the {n} .", "a robber saw the {n} .", "my cousin drew the {n} for himself .",
    "the {n} played with the train .", "somebody pinched the {n} .", "the teacher measured the {n} .", "the {n} was cleaned at noon .",
    "the cook wiped the {n} .", "my aunt hugged the {n} .", "the fish kissed the {n} .", "the {n} was shown to the children .",
)
GONE_FINAL: Tuple[str, ...] = (
    "a monkey took the {n} .", "the king has eaten the {n} .", "my neighbor stole the {n} .", "the girl gave the {n} to her teacher .",
    "yesterday he sold the {n} .", "the pirate lost the {n} .", "a boy grabbed the {n} .", "the clown is hiding the {n} .",
    "the {n} was bought by a lady .", "the {n} got thrown into the lake .", "the {n} was taken by the police .", "tomorrow i will send the {n} to a friend .",
    "a goat ate the {n} for lunch .", "the queen drank the {n} .", "mommy finished the {n} .", "the storm blew the {n} into the sea .",
    "the {n} was mailed this morning .", "the farmer traded the {n} for a pig .", "a dragon burned the {n} to ashes .", "the {n} sailed away .",
    "a lion gobbled the {n} .", "the {n} flew to the moon .", "my grandma gave the {n} to the zoo .", "the thieves carried the {n} to their cave .",
    "the magician made the {n} disappear .", "a stranger pocketed the {n} .", "the river swept the {n} along .", "the witch smuggled the {n} out .",
)
STILL_THERE_FINAL: Tuple[str, ...] = (
    "a monkey touched the {n} .", "the king has seen the {n} .", "my neighbor cleaned the {n} .", "the girl showed the {n} to her teacher .",
    "yesterday he washed the {n} .", "the pirate found the {n} .", "a boy tickled the {n} .", "the clown is shaking the {n} .",
    "the {n} was painted by a lady .", "the {n} got wiped with a cloth .", "the {n} was watched by the police .", "tomorrow i will show the {n} to a friend .",
    "a goat licked the {n} for fun .", "the queen loves the {n} .", "mommy fixed the {n} .", "the storm shook the {n} a little .",
    "the {n} was polished this morning .", "the farmer brushed the {n} for an hour .", "a dragon stared at the {n} .", "the {n} danced around .",
    "a lion scratched the {n} .", "the {n} smiled at the moon .", "my grandma knitted the {n} a hat .", "the thieves counted the {n} twice .",
    "the magician tapped the {n} .", "a stranger admired the {n} .", "the river splashed the {n} .", "the witch poked the {n} .",
)

FINAL_4: Wordings = {
    "scene": (
        "ooh , i can spot a {a}", "in this drawer lives a {a}", "well well , a {a}", "today we will play with a {a}", "my backpack has a {a}",
        "on the carpet you find a {a}",
    ),
    "describe": (
        "let us find out how {r} {s}s .", "who would like to {v} {r} ?", "it might be good to {v} {r} .", "my little sister asked how {r} {s}s .",
        "remember the day we {v} {r} ?", "with eyes shut , how does {r} {s} ?", "you must {v} {r} now .", "never before did i {v} {r} .",
        "what is so special when you {v} {r} ?", "the best thing is to {v} {r} .", "say in a few words how {r} {s}s .", "if only i could {v} {r} .",
    ),
    "safe": (
        "my son wants {r} , is it safe ?", "will nobody get hurt , is {r} safe ?", "is {r} a safe thing ?", "daddy wonders if {r} is safe .",
    ),
    "confirm": (
        "check for me , is {r} {q} ?", "were you aware that {r} is {q} ?", "{r} is quite {q} , or am i mistaken ?", "is {r} as {q} as they say ?",
        "auntie thinks {r} is {q} , is she right ?", "please tell me , is {r} {q} ?", "is {r} even {q} ?", "would you describe {r} as {q} ?",
        "is there a chance that {r} is {q} ?", "between us , is {r} {q} ?",
    ),
    "identify": (
        "i need to know which one is {q} .", "any of these {q} ?", "to find the {q} one , where do i look ?", "which toy is {q} ?",
        "what do we have that is {q} ?", "one is {q} , can you say which ?", "let us hunt for something {q} .", "your job is to find the {q} one .",
        "did you spot something {q} ?", "tell me the name of the {q} one there .", "who among them is {q} ?",
    ),
    "same": (
        "cool , and {r} ?", "next up , {r} .", "is it any different for {r} ?", "hm , {r} then ?", "i would like to hear that about {r} .",
        "oh no , i was speaking of {r} .", "and speaking of {r} ?", "apply that to {r} .", "how do things stand with {r} ?",
    ),
    "add": (
        "a {n} rolls up to us .", "my teacher lends us a {n} .", "knock knock , a {n} .", "i unpack a {n} .", "we have a new friend , a {n} .",
        "see what i dug up , a {n} .", "a {n} was hiding here all along .", "grandpa shows up with a {n} .", "let me fetch you a {n} .",
    ),
    "remove": (
        "the plumber took the {n} .", "a whale swallowed the {n} .", "uncle bob ate the {n} .", "the tide dragged the {n} out to sea .",
        "somebody nabbed the {n} .", "the {n} evaporated .", "we shipped off the {n} .", "a squirrel stole the {n} .", "she tossed the {n} .",
        "the {n} was auctioned yesterday .", "the {n} ran away from home .", "my aunt lost the {n} on the bus .", "the wolf devoured the {n} .",
        "they demolished the {n} .", "the {n} is history .", "i gave the {n} to the nurse .",
    ),
    "tell": (
        "whoa , the {n} is {q} .", "the {n} was fine , but now it is {q} .", "somehow the {n} got all {q} .", "after a bath the {n} is {q} .",
        "yes yes , the {n} is {q} .", "just look how the {n} is {q} .", "the {n} woke up {q} today .", "i report that the {n} is {q} .",
    ),
    "define": (
        "{w} and {m} , same thing .", "where i come from , {w} means {m} .", "the old folks say {w} for {m} .", "it is easy , {w} is {m} .",
        "{w} is a funny word that means {m} .", "a baby would say {m} , a poet says {w} .", "take {w} to mean {m} .",
    ),
    "new_thing": (
        "surprise , a {w} is {q} and {q2} .", "nobody told you ? a {w} is {q} and {q2} .", "a proper {w} is {q} and {q2} .",
        "touch a {w} , it is {q} and {q2} .", "at school they keep a {w} , it is {q} and {q2} .",
    ),
}
FINAL_4_REFERENCES: Wordings = {
    "quality": ("the {q} little one", "the one everybody calls {q}", "the {q} piece"),
    "name": ("grandma's {n}", "the {n} we saw", "this very {n}"),
    "place": ("the {p} piece", "the {p} one you see"),
    "beside": ("the piece next to the {n}", "the one that waits beside the {n}"),
    "it": ("it",),
    "other": ("the other piece", "the other one you see"),
}
FINAL_5: Wordings = {
    "scene": (
        "peep under the blanket , a {a}", "at the bottom of the box sits a {a}", "guess what came in the mail , a {a}", "my desk has room for a {a}",
        "tada , a {a}", "we are sitting in front of a {a}",
    ),
    "describe": (
        "i would give anything to {v} {r} .", "it puzzles me how {r} {s}s .", "make a note of how {r} {s}s .", "my turn to {v} {r} .",
        "what goes on when you {v} {r} ?", "babies love to {v} {r} .", "grandma forgot how {r} {s}s .", "be brave and {v} {r} .",
        "if you {v} {r} , what then ?", "describe to a stranger how {r} {s}s .", "why not {v} {r} for a while ?", "hm , how might {r} {s} ?",
    ),
    "safe": (
        "could {r} hurt a baby , or is it safe ?", "my dad has to know , is {r} safe ?", "the nurse asks if {r} is safe .", "is {r} safe for everyone here ?",
    ),
    "confirm": (
        "quick question , is {r} {q} ?", "i bet {r} is {q} , am i right ?", "any truth in it that {r} is {q} ?", "everyone says {r} is {q} , is it ?",
        "would it be fair to call {r} {q} ?", "is {r} by any means {q} ?", "so {r} is {q} , yes ?", "can one tell whether {r} is {q} ?",
        "and is {r} {q} in your eyes ?", "my brother says {r} is {q} , do you agree ?",
    ),
    "identify": (
        "hand over the {q} one .", "one of them must be {q} , which ?", "where might the {q} one hide ?", "i am after something {q} .",
        "which would you call {q} ?", "help me choose the {q} one .", "what here counts as {q} ?", "say which one is the {q} one .",
        "quick , something {q} .", "do we own anything {q} ?", "whichever is {q} , name it .",
    ),
    "same": (
        "right , now {r} .", "would that hold for {r} ?", "yes , and with regard to {r} ?", "let us give {r} a turn .", "okay but {r} ?",
        "silly me , i had {r} in mind .", "what would you say for {r} ?", "then what of {r} ?", "now do that for {r} , will you .",
    ),
    "add": (
        "a {n} fell from the sky .", "the postman hands me a {n} .", "abracadabra , a {n} .", "i pull a {n} from my hat .", "somebody left us a {n} .",
        "a {n} would like to join us .", "from the attic comes a {n} .", "my cousin lends me a {n} .", "whoops , here is a {n} as well .",
    ),
    "remove": (
        "the baker sold the {n} .", "a pelican gulped down the {n} .", "the {n} has left the building .", "my niece swiped the {n} .",
        "the flood carried off the {n} .", "we had to get rid of the {n} .", "a customer bought the {n} .", "the {n} burned to ashes .",
        "the {n} slipped away in the dark .", "grandpa ate up the {n} .", "the {n} is nowhere now .", "a crook pinched the {n} and fled .",
        "the garbage truck took the {n} .", "the {n} sailed off .", "i returned the {n} to the library .", "the hippo gobbled the {n} .",
    ),
    "tell": (
        "ouch , the {n} is {q} .", "since this morning the {n} is {q} .", "the {n} came out {q} .", "as it happens the {n} is {q} .",
        "would you believe it , the {n} is {q} .", "the {n} is {q} by now .", "i just learned that the {n} is {q} .", "the {n} went all {q} on us .",
    ),
    "define": (
        "if it is {m} , then it is {w} .", "my granny says {w} when she means {m} .", "folks here mix up {w} and {m} , it is one thing .", "in other places they say {w} for {m} .",
        "read {w} as {m} .", "write {w} , think {m} .", "by {w} people mean {m} .",
    ),
    "new_thing": (
        "ever met a {w} ? it is {q} and {q2} .", "a {w} , you should know , is {q} and {q2} .", "my book says a {w} is {q} and {q2} .",
        "a typical {w} is {q} and {q2} .", "they sell a {w} here , it is {q} and {q2} .",
    ),
}
FINAL_5_REFERENCES: Wordings = {
    "quality": ("the one that looks {q} to you", "the {q} fellow", "that {q} piece of ours"),
    "name": ("dad's {n}", "the {n} over yonder", "the famous {n}"),
    "place": ("the {p} lump", "the {p} one on the table"),
    "beside": ("the thing beside the {n}", "the one right beside the {n}"),
    "it": ("it",),
    "other": ("the other lump", "the other fellow"),
}
# Follow-ups: the last question again, about another thing. The first set is for tuning, the second only for reporting, used once
SAME_AGAIN: Tuple[str, ...] = (
    "alright , and {r} ?", "how is {r} in that respect ?", "and if you look at {r} instead ?", "let me hear it for {r} .", "and {r} , what of that ?",
    "now , {r} , is it the same ?", "over to {r} .", "make that {r} .", "forget it , {r} .", "and {r} , please ?", "hey , what of {r} ?",
    "swap it for {r} .", "oh , and {r} .", "i also wonder about {r} .", "and then there is {r} .", "try {r} .", "can i ask that about {r} ?",
    "how does {r} compare ?", "{r} , same question .", "wait , i wanted {r} .", "it was {r} i had in mind .", "fine , but how about {r} ?",
    "what if i pick {r} ?", "repeat that with {r} .",
)
SAME_AGAIN_FINAL: Tuple[str, ...] = (
    "great , and {r} ?", "and as far as {r} goes ?", "suppose we switch to {r} .", "the next one is {r} .", "and in your opinion {r} ?",
    "is {r} any better ?", "hang on , {r} .", "replace it by {r} .", "no no , {r} was my question .", "aha , and {r} then ?", "well , what of {r} ?",
    "change of plan , {r} .", "may i hear the answer for {r} ?", "and coming to {r} ?", "give {r} a go .", "could the same be said of {r} ?",
    "i am curious about {r} as well .", "and {r} , by the way ?", "ask yourself that about {r} .", "what is the answer with {r} ?",
    "my mistake , {r} .", "actually , make it {r} .", "or let us say {r} .", "how will it be with {r} ?",
)
# Two sentences with the same verb, which the brain has not watched. It may ask about the first
GONE_TWICE: Tuple[Tuple[str, str], ...] = (
    ("the snake swallowed the {n} .", "yesterday a frog swallowed the {n} ."), ("a girl sold the {n} .", "my boss sold the {n} at noon ."),
    ("the robber snatched the {n} .", "look , a seagull snatched the {n} ."), ("we traded the {n} .", "the sailors traded the {n} long ago ."),
    ("the {n} vanished .", "in the night the {n} vanished ."), ("my uncle donated the {n} .", "the lady donated the {n} to a school ."),
)
STILL_THERE_TWICE: Tuple[Tuple[str, str], ...] = (
    ("the snake sniffed the {n} .", "yesterday a frog sniffed the {n} ."), ("a girl poked the {n} .", "my boss poked the {n} at noon ."),
    ("the robber admired the {n} .", "look , a seagull admired the {n} ."), ("we measured the {n} .", "the sailors measured the {n} long ago ."),
    ("the {n} sneezed .", "in the night the {n} sneezed ."), ("my uncle tapped the {n} .", "the lady tapped the {n} at school ."),
)
GONE_TWICE_FINAL: Tuple[Tuple[str, str], ...] = (
    ("a shark devoured the {n} .", "this morning the troll devoured the {n} ."), ("my boss auctioned the {n} .", "the museum auctioned the {n} last week ."),
    ("the maid discarded the {n} .", "oh dear , a guest discarded the {n} ."), ("the spy smuggled the {n} .", "some bandits smuggled the {n} at night ."),
    ("the {n} evaporated .", "in the heat the {n} evaporated ."), ("the acid dissolved the {n} .", "slowly the rain dissolved the {n} ."),
    ("they exported the {n} .", "the company exported the {n} in may ."), ("a pickpocket nabbed the {n} .", "guess what , a raccoon nabbed the {n} ."),
)
STILL_THERE_TWICE_FINAL: Tuple[Tuple[str, str], ...] = (
    ("a shark nudged the {n} .", "this morning the troll nudged the {n} ."), ("my boss inspected the {n} .", "the museum inspected the {n} last week ."),
    ("the maid dusted the {n} .", "oh dear , a guest dusted the {n} ."), ("the spy photographed the {n} .", "some bandits photographed the {n} at night ."),
    ("the {n} shivered .", "in the cold the {n} shivered ."), ("the painter sketched the {n} .", "slowly the student sketched the {n} ."),
    ("they praised the {n} .", "the company praised the {n} in may ."), ("a tailor decorated the {n} .", "guess what , a raccoon decorated the {n} ."),
)
