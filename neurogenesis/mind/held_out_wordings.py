"""
Ways of asking a brain with every skill to use one of them, which no lesson uses.

Written before the code that understands them. DEV, SECOND, THIRD, FOURTH, FIFTH, SIXTH and SEVENTH may be used while tuning. FINAL is only for
reporting a finished change: never tune on it, and never copy from it into the lessons.
Wordings for talking about things and for wishes are in `conversation.held_out_wordings` and
`conversation.held_out_goals`.

  {r}  "the pillow" or "it"    {q}  a quality    {e}  heat, cool, soak or drop    {c}  hotter, heavier ...
"""

from __future__ import annotations

from typing import Dict, Tuple

Wordings = Dict[str, Tuple[str, ...]]

DEV: Wordings = {
    "happen": ("look how i {e} {r} .", "you and i {e} {r} .", "watch me {e} {r} ."),
    "how": ("how can i make {r} {q} ?", "what can i do to make {r} {q} ?"),
    "why": ("why is {r} {q} now ?", "so why did {r} become {q} ?"),
    "make": ("please make {r} {q} .", "try to make {r} {q} ."),
    "compare": ("which of them is {c} ?", "please tell me which one is {c} ."),
}

# Were FINAL for the first report (`results/joined_final.json`), and may be used while tuning since
SECOND: Wordings = {
    "happen": (
        "suppose we {e} {r} .", "let me {e} {r} for you .", "next i {e} {r} .", "in the kitchen i {e} {r} .",
        "somebody had to {e} {r} .",
    ),
    "how": (
        "how would you get {r} {q} ?", "tell me a way to make {r} {q} .", "is there a way to make {r} {q} ?",
        "what must happen so that {r} gets {q} ?", "how might {r} turn {q} ?",
    ),
    "why": (
        "how come {r} is {q} now ?", "what made {r} {q} ?", "do you know why {r} is {q} ?",
        "what happened that {r} is {q} ?", "explain why {r} got {q} .",
    ),
    "make": (
        "can you get {r} {q} ?", "i need you to make {r} {q} .", "see to it that {r} gets {q} .",
        "go on , make {r} {q} .", "i would love {r} to be made {q} .",
    ),
    "compare": (
        "of the two , which is {c} ?", "say which of these is {c} .", "can you tell which one is {c} ?",
        "i wonder which one is {c} .", "one of them must be {c} , but which ?",
    ),
}

# Were FINAL for `results/joined_final_varied.json` and `joined_final_tuned_eye.json`, and may be used while tuning since
THIRD: Wordings = {
    "happen": (
        "quickly i {e} {r} .", "here , i {e} {r} for a while .", "my friend asks me to {e} {r} .", "what a day , i {e} {r} .",
        "it is time to {e} {r} .",
    ),
    "how": (
        "in which way can {r} be made {q} ?", "what would make {r} {q} ?", "any idea how {r} could get {q} ?",
        "how to make {r} {q} ?", "teach me how to turn {r} {q} .",
    ),
    "why": (
        "what is it that made {r} so {q} ?", "for what reason did {r} turn {q} ?", "why on earth is {r} {q} ?",
        "who or what made {r} {q} ?", "{r} is {q} , how did that happen ?",
    ),
    "make": (
        "just make {r} {q} already .", "it would be nice if you made {r} {q} .", "be so kind and make {r} {q} .",
        "do something to make {r} {q} .", "your turn , get {r} {q} .",
    ),
    "compare": (
        "between these , which one is {c} ?", "one last question , which one is {c} ?", "do tell , which is the {c} one ?",
        "if you had to say , which one is {c} ?", "one of the two is {c} , which one ?",
    ),
}

# Were FINAL for `results/together_final.json` and `joined_final_new_wordings.json`, and may be used while tuning since
FOURTH: Wordings = {
    "happen": (
        "slowly i {e} {r} .", "before we go on , i {e} {r} .", "nobody minds if i {e} {r} .", "there , now i {e} {r} too .",
        "as you can see i {e} {r} .",
    ),
    "how": (
        "how does one go about making {r} {q} ?", "what could turn {r} {q} ?", "suppose i want {r} {q} , how do i do that ?",
        "is it possible to make {r} {q} , and how ?", "by what means can {r} get {q} ?",
    ),
    "why": (
        "i am curious why {r} is {q} .", "why oh why is {r} {q} ?", "how can it be that {r} is {q} ?",
        "what happened here , why is {r} {q} ?", "and what made {r} so very {q} ?",
    ),
    "make": (
        "kindly make {r} {q} .", "how about you make {r} {q} ?", "if you can , make {r} {q} .",
        "{r} is not {q} , so make it {q} .", "show me that you can make {r} {q} .",
    ),
    "compare": (
        "take both , which one is {c} ?", "i have to know which one is {c} .", "which one here is {c} , do you think ?",
        "one is {c} than the other , which ?", "only one of them is {c} , which one ?",
    ),
}

# Were FINAL for `results/joined_final_newest_wordings.json` (written before "make" and "why" were taught to rule out plain talk)
# and for two later reports, and may be used while tuning since
FIFTH: Wordings = {
    "happen": (
        "without a word i {e} {r} .", "at last i {e} {r} .", "all by myself i {e} {r} .", "oh dear , i {e} {r} again .",
        "to pass the time i {e} {r} .",
    ),
    "how": (
        "which steps make {r} {q} ?", "what is a good way of making {r} {q} ?", "how on earth would i make {r} {q} ?",
        "if {r} must be {q} , how can i do it ?", "what is the trick to get {r} {q} ?",
    ),
    "why": (
        "may i ask why {r} is {q} ?", "why has {r} turned so {q} ?", "{r} feels {q} , but why ?",
        "what is behind {r} being {q} ?", "why would {r} be {q} all of a sudden ?",
    ),
    "make": (
        "hurry up and make {r} {q} .", "you are the one who can make {r} {q} , do it .", "why not make {r} {q} for a change ?",
        "it is your task to get {r} {q} .", "next , make {r} {q} if you please .",
    ),
    "compare": (
        "look at the two , which one is {c} ?", "one more thing , which one is {c} ?", "help me , which one of them is {c} ?",
        "is there one that is {c} , and which ?", "between you and me , which one is {c} ?",
    ),
}

# Written before the diary, shared word meanings and the planner were tried in one brain
SIXTH: Wordings = {
    "happen": (
        "with great care i {e} {r} .", "since you ask , i {e} {r} .", "both of us {e} {r} .", "for fun i {e} {r} .",
        "mind you , i {e} {r} right here .",
    ),
    "how": (
        "what do you suggest to make {r} {q} ?", "how would a clever person make {r} {q} ?", "i have no idea how to get {r} {q} , do you ?",
        "what should be done with {r} until it is {q} ?", "say i need {r} {q} by tonight , how do i manage that ?",
    ),
    "why": (
        "why , of all things , is {r} {q} ?", "i never understood why {r} is {q} .", "{r} was not {q} before , why is it now ?",
        "to what do we owe it that {r} is {q} ?", "why must {r} be so {q} ?",
    ),
    "make": (
        "quick , make {r} {q} !", "i bet you can not make {r} {q} , try it .", "would you be able to make {r} {q} by yourself ?",
        "do me a favour and get {r} {q} .", "from now on you make {r} {q} , so begin .",
    ),
    "compare": (
        "if i asked you which one is {c} , what would you say ?", "forget the rest , which one is {c} ?", "touch both and say which one is {c} .",
        "so which of the pair is {c} ?", "they are not the same , which one is {c} ?",
    ),
}

# Were FINAL for `results/round_3_joined_final.json`, and may be used while tuning since: "how" and "make" were worse than before there
SEVENTH: Wordings = {
    "happen": (
        "now that you are here , i {e} {r} .", "just so you know , i {e} {r} .", "my friend and i {e} {r} .", "without asking anybody i {e} {r} .",
        "right in front of you i {e} {r} .",
    ),
    "how": (
        "give me a recipe for making {r} {q} .", "any tips on how to get {r} {q} ?", "i wish i knew how to make {r} {q} , can you help ?",
        "what steps make {r} {q} ?", "could you explain how {r} could become {q} ?",
    ),
    "why": (
        "{r} is {q} and i can not think why , can you ?", "{r} is {q} , how did that happen ?", "why on earth is {r} {q} now ?",
        "i wonder why {r} turned {q} .", "what on earth could have made {r} {q} ?",
    ),
    "make": (
        "i need you to make {r} {q} .", "go and get {r} {q} for me .", "see to it that {r} is {q} .",
        "it would be nice if you made {r} {q} .", "how about you make {r} {q} ?",
    ),
    "compare": (
        "between the two , which one is {c} ?", "which one would you call {c} ?", "one of them is {c} , which one ?",
        "look closely , which one is {c} ?", "who wins if we ask which one is {c} ?",
    ),
}

# Written after the losses with SEVENTH had been seen, before anybody looked into why, and before the code was changed because of them
FINAL: Wordings = {
    "happen": (
        "pay attention , i {e} {r} .", "in no time i {e} {r} .", "with both hands i {e} {r} .", "to be on the safe side i {e} {r} .",
        "please do not laugh when i {e} {r} .",
    ),
    "how": (
        "which is the quickest way to get {r} {q} ?", "what do people do when they want {r} {q} ?", "my plan is to have {r} {q} , how does that work ?",
        "say , how do we get {r} {q} ?", "i want to learn how to make {r} {q} .",
    ),
    "why": (
        "i would like to know why {r} is {q} .", "what could be the reason that {r} is {q} ?", "why did {r} have to become {q} ?",
        "{r} got {q} , do you know how come ?", "what did somebody do so that {r} is {q} ?",
    ),
    "make": (
        "somebody should make {r} {q} , how about you ?", "i want you to get {r} {q} .", "use your skills and make {r} {q} .",
        "{r} should be {q} , please take care of that .", "do not stop before {r} is {q} .",
    ),
    "compare": (
        "tell me , which one is {c} ?", "if you compare them , which one is {c} ?", "we have a bet , which one is {c} ?",
        "which one turns out to be {c} ?", "take your time , which one is {c} ?",
    ),
}
