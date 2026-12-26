"""
Ways of asking for what was said on earlier days, which no lesson uses.

Written before the code that understands them. DEV, SECOND, THIRD and FOURTH may be used while tuning; the last three were FINAL for the
first three reports (`results/told_first_final.json`, `results/told_final.json`, `results/round_3_joined_final.json`). FINAL is only for reporting a finished change: never tune on it, and never copy from it into the lessons (`mind.recalling`).

  {n}  a thing    {q}  a quality    {a} {past} {b}  who did what to whom ({plain}, {done}: other forms of the verb)
  {when}  "yesterday", "three days ago"    {day}  the same, for a whole day
"""

from __future__ import annotations

from typing import Dict, Tuple

Wordings = Dict[str, Tuple[str, ...]]

DEV: Wordings = {
    "tell": ("the {n} is {q} .", "the {n} is {q} now .", "you know , the {n} is {q} ."),
    "deny": ("the {n} is not {q} .",),
    "do": ("i {e} the {n} .", "now i {e} the {n} ."),
    "event": ("the {a} {past} the {b} .", "the {b} was {done} by the {a} ."),
    "now": ("is the {n} {q} ?", "is the {n} still {q} ?"),
    "was": ("was the {n} {q} {when} ?", "how about {when} , was the {n} {q} ?"),
    "when": ("when did i say that the {n} is {q} ?", "how long ago did you hear that the {n} is {q} ?"),
    "about": ("what have i told you about the {n} ?", "what do you still know about the {n} ?"),
    "did": ("have i told you that the {n} is {q} ?", "did i ever say that the {n} is {q} ?"),
    "who": ("who {past} the {b} ?", "do you remember who {past} the {b} ?"),
    "whom": ("what did the {a} {plain} ?",),
    "day": ("what happened {day} ?", "what did i tell you {day} ?"),
}

SECOND: Wordings = {
    "tell": ("the {n} is {q} .", "by the way , the {n} is {q} .", "the {n} is {q} today ."),
    "deny": ("the {n} is not {q} .", "the {n} is not {q} now ."),
    "do": ("i {e} the {n} .", "we {e} the {n} ."),
    "event": ("the {a} {past} the {b} .", "the {b} got {done} by the {a} .", "today the {a} {past} the {b} ."),
    "now": ("is the {n} {q} ?", "tell me , is the {n} {q} ?", "do you think the {n} is {q} ?"),
    "was": ("{when} , was the {n} {q} ?", "do you remember if the {n} was {q} {when} ?", "what about {when} ? was the {n} {q} then ?"),
    "when": ("on which day did i tell you that the {n} is {q} ?", "since when do you know that the {n} is {q} ?", "when was it that i called the {n} {q} ?"),
    "about": ("what was it that i said about the {n} ?", "remind me what you heard about the {n} .", "all that i told you about the {n} , what was it ?"),
    "did": ("do you remember me saying that the {n} is {q} ?", "was there a time when i told you that the {n} is {q} ?", "you heard from me that the {n} is {q} , right ?"),
    "who": ("who {past} the {b} ?", "can you still tell who {past} the {b} ?", "who was it that {past} the {b} ?"),
    "whom": ("what did the {a} {plain} ?", "do you still know what the {a} {past} ?"),
    "day": ("what went on {day} ?", "remind me what i told you {day} .", "tell me about {day} ."),
}

# Things that no skill has any use for: what is said, what is asked later, and what must be in the answer
Free = Tuple[Tuple[str, str, str], ...]

DEV_FREE: Free = (
    ("my name is robin .", "what is my name ?", "robin"),
    ("my sister lives in paris .", "where does my sister live ?", "paris"),
    ("the shop is closed on monday .", "when is the shop closed ?", "monday"),
    ("my birthday is in june .", "when is my birthday ?", "june"),
    ("the train leaves at nine .", "when does the train leave ?", "nine"),
    ("our teacher is called miss green .", "what is our teacher called ?", "green"),
    ("i work at the library .", "where do i work ?", "library"),
    ("the keys are in the drawer .", "where are the keys ?", "drawer"),
)
SECOND_FREE: Free = (
    ("my brother is called tom .", "what is my brother called ?", "tom"),
    ("the meeting starts at noon .", "when does the meeting start ?", "noon"),
    ("i was born in lisbon .", "where was i born ?", "lisbon"),
    ("my favourite number is seven .", "what is my favourite number ?", "seven"),
    ("grandma comes to visit on friday .", "when does grandma visit us ?", "friday"),
    ("the ladder stands behind the garage .", "where is the ladder ?", "garage"),
    ("my dog is afraid of thunder .", "what is my dog afraid of ?", "thunder"),
    ("the password for the game is umbrella .", "what is the password for the game ?", "umbrella"),
)
# The same sort of questions about things that nobody ever mentioned
DEV_NEVER = ("what is my uncle called ?", "when is the party ?", "where is the hammer ?", "who feeds the horse ?")
SECOND_NEVER = ("what is my cousin called ?", "when does the concert begin ?", "where did i put the scissors ?", "what is the colour of my bicycle ?")


# Written after the first report and before anything was changed because of it
THIRD: Wordings = {
    "tell": ("the {n} is {q} .", "listen , the {n} is {q} .", "i just noticed that the {n} is {q} .", "the {n} has become {q} ."),
    "deny": ("the {n} is not {q} .", "sorry , but the {n} is not {q} ."),
    "do": ("i {e} the {n} .", "then i {e} the {n} ."),
    "event": ("the {a} {past} the {b} .", "the {b} has been {done} by the {a} .", "this morning the {a} {past} the {b} ."),
    "now": ("is the {n} {q} ?", "so is the {n} {q} ?", "would you say the {n} is {q} ?"),
    "was": ("can you recall whether the {n} was {q} {when} ?", "{when} the {n} was {q} , right ?", "if you think back to {when} , was the {n} {q} ?"),
    "when": ("what day was it when i told you the {n} is {q} ?", "how many days have passed since i said the {n} is {q} ?", "tell me when you first heard that the {n} is {q} ."),
    "about": ("what have you been told about the {n} ?", "sum up what i said about the {n} .", "is there anything you remember about the {n} ?"),
    "did": ("am i right that i told you the {n} is {q} ?", "did i mention that the {n} is {q} ?", "has it ever come up that the {n} is {q} ?"),
    "who": ("who {past} the {b} ?", "do you happen to know who {past} the {b} ?", "which one {past} the {b} ?"),
    "whom": ("what did the {a} {plain} ?", "what was it that the {a} {past} ?"),
    "day": ("what did you find out {day} ?", "give me the news from {day} .", "what all happened {day} ?"),
}
THIRD_FREE: Free = (
    ("my daughter is called emma .", "what is my daughter called ?", "emma"),
    ("the bakery opens at six .", "when does the bakery open ?", "six"),
    ("i grew up in norway .", "where did i grow up ?", "norway"),
    ("my lucky number is forty .", "what is my lucky number ?", "forty"),
    ("the plumber comes on thursday .", "when does the plumber come ?", "thursday"),
    ("the bicycle is parked behind the school .", "where is the bicycle parked ?", "school"),
    ("my son is allergic to peanuts .", "what is my son allergic to ?", "peanuts"),
    ("we moved here in march .", "when did we move here ?", "march"),
)
THIRD_NEVER = ("what is my nephew called ?", "when does the museum close ?", "where is my umbrella ?", "what is the name of my boss ?")


# Written when the pieces of round 3 were joined, before they were scored together
FOURTH: Wordings = {
    "tell": ("the {n} is {q} .", "good to know : the {n} is {q} .", "it turns out that the {n} is {q} .", "the {n} feels {q} today ."),
    "deny": ("the {n} is not {q} .", "no , the {n} is not {q} at all ."),
    "do": ("i {e} the {n} .", "a moment ago i {e} the {n} ."),
    "event": ("the {a} {past} the {b} .", "guess what , the {a} {past} the {b} .", "the {b} was just {done} by the {a} ."),
    "now": ("is the {n} {q} ?", "is the {n} {q} right now ?", "could you check if the {n} is {q} ?"),
    "was": ("{when} , did we have a {q} {n} ?", "was the {n} {q} or not {when} ?", "as of {when} , was the {n} {q} ?"),
    "when": ("which day did i mention that the {n} is {q} ?", "how long have you been aware that the {n} is {q} ?", "when did you find out that the {n} is {q} ?"),
    "about": ("anything i told you about the {n} ?", "what is new with the {n} ?", "bring me up to date about the {n} ."),
    "did": ("was it ever mentioned that the {n} is {q} ?", "i told you that the {n} is {q} , did i ?", "are you aware of me saying that the {n} is {q} ?"),
    "who": ("who {past} the {b} ?", "any idea who {past} the {b} ?", "by whom was the {b} {done} ?"),
    "whom": ("what did the {a} {plain} ?", "tell me what the {a} {past} ."),
    "day": ("what was up {day} ?", "how did things go {day} ?", "list what i told you {day} ."),
}
FOURTH_FREE: Free = (
    ("my aunt is called rosa .", "what is my aunt called ?", "rosa"),
    ("the pool opens in may .", "when does the pool open ?", "may"),
    ("we spent our holiday in greece .", "where did we spend our holiday ?", "greece"),
    ("the spare key hangs in the shed .", "where does the spare key hang ?", "shed"),
    ("my flight lands at midnight .", "when does my flight land ?", "midnight"),
    ("the neighbours are moving to boston .", "where are the neighbours moving ?", "boston"),
    ("my grandfather was a carpenter .", "what was my grandfather ?", "carpenter"),
    ("the dentist is closed on wednesday .", "when is the dentist closed ?", "wednesday"),
)
FOURTH_NEVER = ("what is my neighbour called ?", "when does the pharmacy open ?", "where is my passport ?", "who waters the garden ?")

FINAL: Wordings = {
    "tell": ("the {n} is {q} .", "just so you know , the {n} is {q} .", "i found out that the {n} is {q} .", "the {n} is {q} , i noticed ."),
    "deny": ("the {n} is not {q} .", "the {n} is certainly not {q} ."),
    "do": ("i {e} the {n} .", "just now i {e} the {n} ."),
    "event": ("the {a} {past} the {b} .", "imagine , the {a} {past} the {b} .", "the {b} was {done} by the {a} this morning ."),
    "now": ("is the {n} {q} ?", "do you know if the {n} is {q} ?", "is the {n} {q} these days ?"),
    "was": ("supposing we went back to {when} , would the {n} be {q} ?", "think back to {when} , was the {n} {q} ?", "{when} the {n} was {q} , was it not ?"),
    "when": ("what day was it when i said the {n} is {q} ?", "how old is the news that the {n} is {q} ?", "the {n} is {q} , when did that reach your ears ?"),
    "about": ("what did you learn from me about the {n} ?", "do you recall anything i said about the {n} ?", "is there any news of the {n} that came from me ?"),
    "did": ("did you hear from me that the {n} is {q} ?", "have you been told that the {n} is {q} ?", "is it something i said , that the {n} is {q} ?"),
    "who": ("who {past} the {b} ?", "which of them {past} the {b} ?", "can you tell me who {past} the {b} ?"),
    "whom": ("what did the {a} {plain} ?", "do you know what the {a} {past} ?"),
    "day": ("which news did i bring {day} ?", "what is there to tell about {day} ?", "what did you hear from me {day} ?"),
}
FINAL_FREE: Free = (
    ("my teacher is called oscar .", "what is my teacher called ?", "oscar"),
    ("the bakery closes at noon .", "when does the bakery close ?", "noon"),
    ("we bought our sofa in denmark .", "where did we buy our sofa ?", "denmark"),
    ("the old map lies in the drawer .", "where does the old map lie ?", "drawer"),
    ("my boat leaves on sunday .", "when does my boat leave ?", "sunday"),
    ("my sister is flying to lisbon .", "where is my sister flying ?", "lisbon"),
    ("my uncle was a sailor .", "what was my uncle ?", "sailor"),
    ("the library is closed in august .", "when is the library closed ?", "august"),
)
FINAL_NEVER = ("what is my doctor called ?", "when does the train arrive ?", "where is my wallet ?", "who feeds the cat ?")
