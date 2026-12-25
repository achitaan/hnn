"""
Ways of asking for what was said on earlier days, which no lesson uses.

Written before the code that understands them. DEV and SECOND may be used while tuning; SECOND was FINAL for the
first report (`results/told_first_final.json`). FINAL is only for reporting a finished change: never tune on it, and never copy from it into the lessons (`mind.recalling`).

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
FINAL: Wordings = {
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
FINAL_FREE: Free = (
    ("my daughter is called emma .", "what is my daughter called ?", "emma"),
    ("the bakery opens at six .", "when does the bakery open ?", "six"),
    ("i grew up in norway .", "where did i grow up ?", "norway"),
    ("my lucky number is forty .", "what is my lucky number ?", "forty"),
    ("the plumber comes on thursday .", "when does the plumber come ?", "thursday"),
    ("the bicycle is parked behind the school .", "where is the bicycle parked ?", "school"),
    ("my son is allergic to peanuts .", "what is my son allergic to ?", "peanuts"),
    ("we moved here in march .", "when did we move here ?", "march"),
)
FINAL_NEVER = ("what is my nephew called ?", "when does the museum close ?", "where is my umbrella ?", "what is the name of my boss ?")
