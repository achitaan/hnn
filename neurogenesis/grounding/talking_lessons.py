"""
What people say to and around the brain while it learns to talk (`talk.py`).

The wordings of PR 14's conversation lessons are kept (`conversation/lessons.py`). Added are
questions about several things at once, about what is not so and about what happens, and the
answers that grown-ups give, from which the brain learns to form its own.

None of these wordings may come from the shared language test (`tests/test_grounded_talk.py` checks
the practice ones). `DEV_ASKED` and `FINAL_ASKED` are for testing and appear in no lesson.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np

from neurogenesis.conversation.lessons import (
    ACT, ADD, CONFIRM, DEFINE, DEFINED, DESCRIBE, IDENTIFY, LESSONS, LITTLE, MEANS, PHRASE, PICKS, REFERENCES, REMOVE, SAID, SAME, TELL, THING, Lesson,
    build_lessons, tag_reference,
)
from neurogenesis.grounding.sentences import does, doing, done
from neurogenesis.world.everyday_world import ACTING, ADJECTIVES, GOING, PATHS, PLACES, STAYING

# Further things a sentence can want, and further parts a word can play: saying how something
# happens or where it is, and turning what is said into its opposite
EITHER, EVERY, COUNT, WHO, WHERE_IS, DOING, SO, HAPPENS, EVENT, REALLY = MORE_KINDS = (
    "either", "every", "count", "who", "where is", "doing", "so", "happens", "event", "really",
)
WAY, DENIES = MORE_PARTS = ("way", "denies")
# What it takes over from the conversations about fewer words, by name, as these may learn more
KINDS = (DESCRIBE, CONFIRM, IDENTIFY, SAME, ADD, REMOVE, TELL, DEFINE)
GROUPS = ("scene", "describe", "confirm", "identify", "same", "add", "remove", "tell", "define", "new_thing")
ALL_KINDS, ALL_PARTS = KINDS + MORE_KINDS, (THING, PICKS, SAID, ACT, DEFINED, MEANS, PHRASE, LITTLE) + MORE_PARTS

# {r} a phrase for a thing, {q} {q2} qualities; the rest as in `sentences.py`: {A} {B} are "the dog",
# {p} a place, {does} {doing} {done} {do} forms of a verb
ASKED: Dict[str, Tuple[str, ...]] = {
    CONFIRM: (
        "is {r} {q} ?", "does {r} seem very {q} ?", "do you call {r} {q} ?", "is {r} a {q} thing ?", "is it right that {r} is {q} ?", "{r} is {q} , true ?",
        "do you think that {r} is {q} ?", "would {r} feel {q} ?", "{r} , is it {q} ?", "does {r} seem to be {q} ?", "you see {r} , is it {q} ?",
        "yes or no , is {r} {q} ?", "{r} is {q} , am i right ?", "might {r} be {q} ?",
    ),
    IDENTIFY: (
        "what do you see here that is {q} ?", "take the {q} one .", "which one seems {q} ?", "one thing here is {q} , which is it ?",
        "show me one that is {q} .", "which of all these is {q} ?", "tell me the name of something {q} .", "get me the {q} one please .",
        "there is something {q} here , which one is it ?", "touch the {q} one .",
    ),
    EITHER: (
        "would you say {r} is {q} or {q2} ?", "{q} or {q2} , what do you think {r} is ?", "tell me if {r} is {q} or {q2} .",
        "does {r} feel {q} or {q2} ?", "i can not tell if {r} is {q} or {q2} .", "what is {r} , {q} or {q2} ?",
        "do you call {r} {q} or {q2} ?", "well , is {r} more {q} or more {q2} ?", "{r} , is that {q} or {q2} ?", "which of these is {r} , {q} or {q2} ?", "{q} and {q2} , which of them is {r} ?", "out of {q} and {q2} , what is {r} ?",
        "is {r} {q} , or maybe {q2} ?", "is {r} {q} or {q2} ?", "is it {q} or {q2} , {r} ?", "{r} is {q} or {q2} , say which .", "does {r} seem {q} , or does it seem {q2} ?", "is it {q} that {r} is , or {q2} ?", "you say {r} is {q} , or did you say {q2} ?",
    ),
    EVERY: (
        "are they all {q} ?", "is each of them {q} ?", "is every one here {q} ?", "does every one look {q} ?", "is each one you see {q} ?", "everything i see is {q} , right ?", "is everything here {q} ?", "all of these are {q} , right ?",
        "is every one of them {q} ?", "would you say they are all {q} ?", "are all these things {q} ?", "tell me if everything is {q} .",
        "do all of them look {q} ?", "all of them are {q} , is that true ?", "they are all {q} , are they not ?", "everything is {q} , yes ?", "all {q} , are they ?", "is it true that all these are {q} ?", "are both of them {q} ?",
        "is each and every one {q} ?", "is every last one {q} ?", "there is nothing that is not {q} , right ?", "can you see nothing that is not {q} ?", "are they {q} , each of them ?",
        "every one you see is {q} , yes ?", "is every little one {q} ?", "is there not one here that is not {q} ?", "nothing here is not {q} , right ?",
    ),
    COUNT: (
        "how many {q} ones are there ?", "count the {q} ones .", "how many things here are {q} ?", "tell me how many are {q} .",
        "can you count what is {q} ?", "how many {q} things do you see ?", "of these , how many are {q} ?", "say how many {q} ones we have .",
        "what is the number of {q} things ?", "how many would you call {q} ?",
    ),
    "not so": (
        "is {r} not {q} ?", "so {r} is not {q} ?", "you mean {r} is not {q} ?", "do you agree that {r} is not {q} ?",
        "is it so that {r} is not {q} ?", "they say {r} is not {q} , are they right ?", "tell me if {r} is not {q} .",
        "am i right that {r} is not {q} ?", "could it be true that {r} is not {q} ?", "{r} is not {q} , true ?",
        "i think {r} is not {q} , am i right ?", "is it right to say that {r} is not {q} ?",
        "he says {r} is not {q} , is he right ?", "she thinks {r} is not {q} , is that so ?", "are we sure that {r} is not {q} ?",
        "{r} is not {q} at all , yes ?", "they told us {r} is not {q} , is it so ?", "are you sure that {r} is not {q} ?",
        "{r} does not look {q} , right ?", "does {r} look not {q} at all ?", "{r} is not {q} , do you see that too ?", "may i say that {r} is not {q} ?",
        "you agree that {r} is not {q} , yes ?", "she believes {r} is not {q} , do you believe it too ?", "is it known that {r} is not {q} ?",
        "people say {r} is not {q} , what do you say ?", "{r} is not {q} , yes or no ?", "do we both think {r} is not {q} ?",
    ),
    # Here "not" turns nothing around: "isn't it hot ?" asks whether it is hot, and so does "it is not hot , is it ?"
    "is not": (
        "is not {r} {q} ?", "is not {r} very {q} ?", "does not {r} look {q} ?", "does not {r} feel {q} ?", "and is not {r} {q} ?", "is not it so that {r} is {q} ?",
        "is not it true that {r} is {q} ?", "do not you think {r} is {q} ?", "would not you say that {r} is {q} ?", "can not {r} be {q} ?",
        "do not you see that {r} is {q} ?", "is it not so that {r} is {q} ?", "is it not right that {r} is {q} ?", "would not {r} be {q} ?", "why , is not {r} {q} ?",
        "do you not think that {r} is {q} ?", "do you not find {r} {q} ?", "is it not true to say that {r} is {q} ?", "is it not also true that {r} is {q} ?",
    ),
    "is it": (
        "so {r} is not {q} , is it ?", "{r} is not very {q} , is it ?", "surely {r} is not {q} , is it ?", "{r} does not look {q} , does it ?",
        "{r} is not at all {q} , is it ?", "you do not think {r} is {q} , do you ?", "{r} was not {q} , was it ?", "{r} does not seem {q} , or does it ?",
        "you would not call {r} {q} , would you ?", "{r} can not be {q} , can it ?", "{r} is not {q} now , or is it ?", "you know {r} is not {q} , is it ?",
        "oh , {r} is not {q} either , is it ?", "{r} is not {q} at all , is it ?", "{r} is not so {q} , is it ?", "i think {r} is not {q} , is it ?", "{r} is not that {q} , or is it ?",
    ),
    "false": (
        "is it {false} that {r} is {q} ?", "is it {false} to say {r} is {q} ?", "it is {false} that {r} is {q} , right ?", "{r} is {q} , is that {false} ?",
        "do you think it is {false} that {r} is {q} ?", "they say {r} is {q} , are they {false} ?", "it is {false} that {r} is {q} , yes ?", "tell me if it is {false} that {r} is {q} .",
        "it would be {false} to say that {r} is {q} , would you agree ?", "am i {false} to think that {r} is {q} ?", "he says {r} is {q} , but is that {false} ?",
        "is he {false} if he says {r} is {q} ?", "could it be {false} that {r} is {q} ?",
        "am i {false} when i say that {r} is {q} ?", "it would be {false} if i find {r} {q} , yes ?", "is it {false} if she calls {r} {q} ?", "would it be {false} if i say {r} is {q} ?",
        "{r} is {q} , or is that {false} ?", "i say {r} is {q} , am i {false} ?",
    ),
    REALLY: (
        "is that so ?", "is that right ?", "is she right ?", "are they right ?", "is this true ?", "is it true ?", "is this right ?", "right ?", "true ?", "really ?",
        "is that really so ?", "is that really true ?", "do you agree with that ?", "would you say so too ?", "do you say the same ?", "do you believe it ?",
        "do you believe that ?", "can that be ?", "could it be true ?", "what do you think , is it true ?", "yes or no ?", "tell me if that is true .", "tell me if it is so .",
        "i want to know if that is true .", "is it as they say ?", "was that right ?", "do you find that too ?", "what do you think of that ?", "are you sure ?", "does that seem right to you ?",
        "do you see that too ?", "was she right about it ?", "can you believe it ?",
    ),
    "they say": (
        "people say {r} is {q} .", "my mother says that {r} is {q} .", "i read that {r} is {q} .", "he believes {r} is {q} .", "somebody said {r} was {q} .", "i think {r} is {q} .",
        "we all find {r} {q} .", "he calls {r} {q} .", "she told me that {r} is {q} .", "you said {r} is {q} .", "i find {r} {q} .", "my friend is sure that {r} is {q} .", "everyone thinks {r} is {q} .",
        "people say {r} is not {q} .", "my mother says that {r} is not {q} .", "i read that {r} is not {q} .", "he believes {r} is not {q} .", "i think {r} is not {q} .", "{r} is not {q} .",
        "she told me that {r} is not {q} .", "you said {r} is not {q} .", "now {r} is not {q} any more .", "somebody said {r} was not {q} .", "{r} does not look {q} .",
    ),
    "not that": (
        "which of them is not {q} ?", "show me something not {q} .", "what here is not {q} ?", "give me the one which is not {q} .",
        "point at whatever is not {q} .", "i want something that is not {q} .", "which thing is not {q} ?", "tell me what is not {q} .",
        "choose one that is not {q} .", "do you see anything not {q} ?", "pass me the one that is not {q} .", "bring me something which is not {q} .",
        "i would like the one that is not {q} .", "look for a thing that is not {q} .", "give her one that is not {q} .", "i need one that is not {q} .",
    ),
    "all but one": (
        "they are {q} but for one , which one ?", "only one is not {q} , which is it ?", "the others are {q} , but which one is not ?",
        "the rest are {q} , which one is not ?",
    ),
    "both": (
        "which one is both {q} and {q2} ?", "what is {q} and {q2} ?", "show me the {q} and {q2} one .", "find something {q} that is {q2} too .",
        "which of them is {q} and {q2} ?", "i want the one that is {q} but not {q2} .", "what here is {q} but not {q2} ?",
        "show me the {q} {q2} one .", "tell me which is {q} as well as {q2} .", "which thing is {q} and {q2} at once ?",
    ),
    "what is it": (
        "something here is {q} , what do you call it ?", "one of them is {q} , what is its name ?", "i think of a thing that is {q} , what is it ?",
        "the {q} one , what is its name ?", "you see the {q} thing , what is it called ?", "what is the thing called that is {q} ?",
        "that {q} one , which is it ?", "the thing which is {q} , what do we call it ?",
    ),
    "in the row": (
        "which one is {p} ?", "what comes {p} here ?", "what is the {p} one ?", "name the {p} one .", "which thing is the {p} one ?",
        "tell me what comes {p} .", "who is {p} in the row ?", "what stands {p} ?", "what is {p} ?",
    ),
    DESCRIBE: (
        "say something about {r} .", "what can you tell me about {r} ?", "describe {r} .", "what kind of thing is {r} ?",
        "what do you know about {r} ?", "tell us about {r} .", "what is special about {r} ?", "talk about {r} .",
        "how is {r} ?", "what sort of thing is {r} , what is it like ?",
    ),
    WHO: (
        "who {does} {B} ?", "who is {doing} {B} ?", "what is {doing} {B} ?", "which of them is {doing} {B} ?", "who {did} {B} ?",
        "what is {A} {doing} ?", "who is {A} {doing} ?", "who does {A} {do} ?", "what does {A} {do} ?", "who is {done} by {A} ?",
        "what is {done} by {A} ?", "which of them is {done} ?", "who was {done} ?", "who gets {done} by {A} ?", "what got {done} ?",
        "who is {doing} ?", "what is {doing} ?", "which of them is {doing} ?", "who did the {doing} ?", "who is doing the {doing} ?",
        "tell me who {does} {B} .", "tell me who is {done} .", "who {does} here ?", "the one who is {done} , who is it ?",
        "the one who is {doing} , who is it ?", "by whom is {B} {done} ?", "who will {do} {B} ?", "who has {done} {B} ?", "who can {do} {B} ?",
        "what has {A} {done} ?", "who will be {done} ?", "what will {A} {do} ?", "who was {doing} {B} ?", "what was {A} {doing} ?", "who had {done} {B} ?",
        "what is being {done} ?", "who was being {done} by {A} ?", "which thing did {A} {do} ?", "who was {doing} ?", "which one is {doing} ?",
        "which one was {done} by {A} ?", "which one {did} {B} ?", "who wants to {do} {B} ?", "who does all the {doing} ?", "what did the {doing} ?",
        "which of these {did} {B} ?", "who is the one that {does} {B} ?", "what is the one that {A} {does} ?", "who gets {done} ?", "what gets {done} ?",
        "who is the one that gets {done} ?", "what will be {done} ?", "who will get {done} ?", "which thing was the one {done} ?", "who ends up being {done} ?", "what is it that {A} is {doing} ?",
        "which one is it that {A} {does} ?", "who is the one that was {done} ?", "which one is to be {done} ?", "who is the one {done} there ?", "which is the one {done} ?", "who is the one {doing} there ?", "who will {do} the other one ?", "who wants to {do} the other ?", "who {does} the other ?", "who was the one that {did} it ?", "what {did} it ?", "who is it that {does} it ?", "who is {done} by the other ?",
        "who is going to be {done} ?", "which of them will be {done} ?", "what did {A} {do} ?", "who was {done} there ?",
    ),
    "who did it": ("who did that ?", "what did it ?", "who has done it ?", "who is doing that ?", "who began ?", "which of them did that ?", "who does it ?"),
    "done to whom": ("whom did it happen to ?", "who was it done to ?", "to whom was that done ?", "who got it ?", "which of them had it done ?", "what was it done to ?"),
    "who is where": (
        "what is {side} ?", "who is {side} ?", "what do you see {side} ?", "what stands {side} ?", "tell me what is {side} .", "which of them is {side} ?",
        "{side} , what is there ?", "who is standing {side} ?", "what was {side} ?", "what have you got {side} ?", "what did she put {side} ?",
    ),
    "who goes": (
        "who is {doing} {p} {B} ?", "what {does} {p} {B} ?", "{p} what is {A} {doing} ?", "what is {A} {doing} {p} ?", "who is {doing} ?",
        "which of them {does} {p} {B} ?", "tell me who is {doing} {p} {B} .",
    ),
    "who is there": (
        "what is {p} {B} ?", "who is {p} {B} ?", "what stands {p} {B} ?", "which of them is {p} {B} ?", "what is {A} {p} ?",
        "what do you see {p} {B} ?", "{p} what is {A} ?", "tell me what is {p} {B} .", "is there something {p} {B} ?",
    ),
    WHERE_IS: (
        "where is {A} ?", "what place is {A} in ?", "at which place is {A} ?", "tell me where {A} is .", "where do you see {A} ?", "do you know where {A} is ?", "and where is {A} now ?",
        "where can i find {A} ?", "i am looking for {A} , where is it ?", "where does {A} stand ?", "say where {A} is .",
        "here is {A} , but where is it ?", "at what place do you see {A} ?", "in which place is {A} now ?", "what is the place where {A} is ?", "in what place do i find {A} ?", "in which place did you find {A} ?", "where has {A} gone ?", "where was {A} put ?", "where did you see {A} ?", "look for {A} , where is it now ?",
    ),
    DOING: (
        "what is {A} doing ?", "tell me what {A} is doing .", "what does {A} do ?", "do you see what {A} is doing ?", "what is {A} up to ?",
        "say what {A} does .", "and what is {A} doing now ?", "what do you see {A} do ?",
        "here is {A} , what does it do ?", "you see {A} , what is it doing there ?", "watch {A} , what does it do ?", "look at {A} and tell me what it does .", "now look at {A} , what does it do there ?", "see {A} , tell me what it does .",
    ),
    SO: (
        "is {A} {p} {B} ?", "do you see {A} {p} {B} ?", "is it so that {A} is {p} {B} ?", "do you think {A} is {p} {B} ?", "{A} is {p} {B} , right ?",
        "is {A} {doing} {B} ?", "is {B} {done} by {A} ?", "does {A} {do} {B} ?", "do you think {A} is {doing} {B} ?", "did {A} {do} {B} ?",
        "is it possible that {A} is {p} {B} ?", "they say {A} is {p} {B} , is that right ?", "you think that {A} is {p} {B} , yes ?",
        "they say that {A} is {doing} {B} , is it true ?", "he says that {A} is {doing} {B} , is he right ?", "she told me {A} is {doing} {B} , is that so ?",
        "somebody said that {A} is {p} {B} , is it true ?", "i think that {A} is {doing} {B} , is that right ?", "is it {A} who is {doing} {B} ?", "is it {A} that is {p} {B} ?", "so {A} is {doing} {B} , yes ?", "is it right that {A} is {doing} {B} ?", "do you agree that {A} is {p} {B} ?",
        "is not {A} {doing} {B} ?", "is not {A} {p} {B} ?", "did not {A} {do} {B} ?",
        "tell me if {A} is {doing} {B} .", "{A} {does} {B} , right ?", "was {B} {done} by {A} ?", "is it so that {B} is {done} by {A} ?",
    ),
    "goes so": (
        "is {A} {doing} {p} {B} ?", "does {A} {do} {p} {B} ?", "is {A} {doing} ?", "does {A} {do} ?", "do you see {A} {doing} {p} {B} ?",
        "tell me if {A} is {doing} .", "{A} {does} {p} {B} , right ?",
    ),
    HAPPENS: (
        "what happens ?", "what do you see ?", "tell me what you see .", "what is going on ?", "say what happens .", "what is happening here ?",
        "what can you see now ?", "tell me what is going on .", "describe what you see .", "and what happens now ?", "what are you watching ?", "what is this about ?", "what is all this ?", "what have we here ?", "what is to be seen here ?", "what is there for us to see ?", "can you say what this is about ?",
    ),
    EVENT: (
        "{A} {does} {B} .", "{B} is {done} by {A} .", "{A} is {doing} {B} .", "{A} is {p} {B} .", "{A} {did} {B} .", "{B} was {done} by {A} .",
        "look , {A} {does} {B} .", "now {A} is {p} {B} .", "i saw that {A} {did} {B} .", "yesterday {B} was {done} by {A} .",
        "{A} stands {p} {B} .", "oh , {B} gets {done} by {A} .", "{A} was {doing} {B} .", "{B} got {done} by {A} .", "{B} is being {done} by {A} .",
        "{A} can {do} {B} .", "{A} has {done} {B} .", "{A} had {done} {B} before .", "i think {A} {did} {B} .", "we saw {A} {doing} {B} .",
        "i watched {A} {do} {B} .", "{A} wants to {do} {B} .", "{A} must {do} {B} .", "{B} had been {done} by {A} .", "{B} can be {done} by {A} .",
        "we saw how {B} was {done} by {A} .", "you remember how {A} {did} {B} .", "first {A} {did} {B} .", "{A} came and {did} {B} .",
        "{A} lies {p} {B} .", "{A} was {p} {B} .", "she put {A} {p} {B} .", "he has put {A} {p} {B} .", "we found {A} {p} {B} .",
        "{p} {B} there is {A} .", "{p} {B} you see {A} .", "she keeps {A} {p} {B} .", "they left {A} {p} {B} .", "{A} is standing {p} {B} .",
        "{A} will be {p} {B} .", "my mother puts {A} {p} {B} .", "i know that {A} is {p} {B} .",
    ),
    "events": (
        "{A} is {side} and {B} is {side2} .", "{side} you see {A} and {side2} you see {B} .", "she put {A} {side} and {B} {side2} .",
        "{A} stands {side} , {B} stands {side2} .", "{side} is {A} , {side2} is {B} .", "you see {A} {side} and {B} {side2} .",
        "{A} is here {side} , and {B} is there {side2} .", "we have {A} {side} and {B} {side2} .",
        "{A} is {doing} and {B} is {doing} .", "{A} {does} and {B} {does} .", "{A} is {p} me and {B} is {p} you .", "{A} is {p} us .",
        "{A} is up there and {B} is down here .", "{A} was {p} me , {B} was {p} him .", "{A} stands {p} here and {B} stands {p} there .",
    ),
    "told more": (
        "it is {q} .", "it is {q} and {q2} .", "it feels {q} .", "it has become {q} .", "it is very {q} .", "it is a {q} one .", "now it is {q} .",
        "it looks {q} and {q2} .", "it is {q} and also {q2} .", "this one is {q} and {q2} .", "it is always {q} .",
    ),
    "named": (       # nothing is said of it, but it is what one talks of next
        "here is {A} .", "this is {A} .", "there is {A} .", "you see {A} .", "i give you {A} .", "that over there is {A} .", "take {A} .",
        "she holds {A} .", "we play with {A} .", "{A} is mine .", "my brother likes {A} .", "do you know {A} ?", "i have got {A} here .",
        "there you have {A} .", "you have {A} in front of you .", "do you like {A} ?", "he has {A} in his bag .", "she shows us {A} .",
        "now to {A} .", "i am thinking of {A} .", "my sister wants {A} .", "do you see {A} over here ?", "we have {A} on the table .",
    ),
    "define": (
        "{q} is what {w} means .", "{q} things we call {w} .", "all {q} things are {w} .", "her word for {q} is {w} .", "she has a word for {q} , it is {w} .",
        "{w} and {q} mean the same .", "say {w} for {q} .", "when she says {w} she means {q} .", "you say {w} if something is {q} .",
        "a {q} thing is a {w} thing .", "there is a word for {q} , and that is {w} .", "whatever is {q} is {w} .", "the word {w} stands for {q} .", "something {w} is always something {q} .", "a {w} thing , that is a {q} thing .", "learn this , {w} means {q} .",
    ),
    "event of one": ("{A} {does} .", "{A} is {doing} .", "{A} {does} {p} {B} .", "{A} is {doing} {p} {B} .", "now {A} {does} .", "{A} was {doing} ."),
}
# Which kind each of these is, what they are about, and whether qualities pick the thing out
_AS = {
    "not so": CONFIRM, "is not": CONFIRM, "is it": CONFIRM, "false": CONFIRM, "they say": TELL, "not that": IDENTIFY, "all but one": IDENTIFY, "both": IDENTIFY, "what is it": IDENTIFY, "in the row": IDENTIFY,
    "who goes": WHO, "who is there": WHO, "who did it": WHO, "done to whom": WHO, "who is where": WHO, "named": ADD, "told more": TELL, "define": DEFINE, "goes so": SO, "event of one": EVENT, "events": EVENT,
}
_PICKED = frozenset({"not that", "both", "what is it"})
_TURNED_AROUND = ("false", "wrong", "untrue", "mistaken", "a lie", "not true", "not so", "not right")
_GOES = frozenset({"who goes", "goes so", "event of one"})
ORDER_WORDS = ("first", "second", "third", "last")
SIDES = ("on the left", "on the right", "to the left", "to the right", "left", "right", "on the left side", "on the right side", "at the top", "below", "above", "in front", "behind")

# Most questions can also be put into another sentence: "tell me", "can you say", ... and what follows
ASKING = (
    "tell me", "please tell me", "can you tell me", "do you know", "i want to know", "say", "i would like to know", "we want to know", "can you see",
    "find out", "please find out", "she asks", "he asks you", "they ask", "i do not know", "i am not sure", "have a look", "look and tell me",
    "my friend asks", "try to say", "it is not clear", "nobody knows", "i wonder", "i ask", "i asked", "he wonders", "we ask you", "let me hear", "let us find out", "let her know", "answer me", "may i know", "it would be good to know", "think", "will you tell us", "i have to know", "you can surely say", "guess",
)
INSIDE: Dict[str, Tuple[str, ...]] = {
    CONFIRM: ("if {r} is {q}", "whether {r} is {q}", "if {r} looks {q}", "if {r} feels {q} or not", "whether {r} is {q} or not", "if you find {r} {q}"),
    "not so": ("if {r} is not {q}", "whether it is true that {r} is not {q}", "if it is right that {r} is not {q}"),
    EITHER: ("if {r} is {q} or {q2}", "whether {r} is {q} or {q2}", "what {r} is , {q} or {q2}"),
    EVERY: ("if all of them are {q}", "whether they are all {q}", "if everything here is {q}", "if each one is {q}", "whether every one of them is {q}"),
    COUNT: ("how many are {q}", "how many of them are {q}", "how many {q} ones there are", "how many {q} things you see"),
    IDENTIFY: ("which one is {q}", "what is {q}", "which of them is {q}", "what the {q} one is", "which is the {q} one", "what here is {q}"),
    "not that": ("which one is not {q}", "what is not {q}", "which of them is not {q}"),
    "in the row": ("which one is {p}", "what the {p} one is", "which is the {p} one"),
    WHO: (
        "who {does} {B}", "who is {doing} {B}", "what is {doing} {B}", "who {did} {B}", "who is {done} by {A}", "what {A} is {doing}", "whom {A} {does}",
        "what {A} {did}", "who was {done}", "which one is {done}", "which one is {doing}", "who was {doing}", "who has {done} {B}", "who is being {done}",
    ),
    "who is there": ("what is {p} {B}", "who is {p} {B}", "which one is {p} {B}", "what you see {p} {B}", "what stands {p} {B}"),
    WHERE_IS: ("where {A} is", "where {A} stands", "where i can see {A}", "where to look for {A}", "at what place {A} is", "what place {A} is in", "where {A} went", "where {A} was put"),
    DOING: ("what {A} is doing", "what {A} does", "what it is that {A} is doing", "what {A} is doing now"),
    SO: ("if {A} is {p} {B}", "whether {A} is {p} {B}", "if {A} is {doing} {B}", "if {A} {does} {B}", "whether {B} is {done} by {A}", "if {B} was {done} by {A}"),
    HAPPENS: ("what happens", "what is happening", "what you see", "what is going on", "what there is to see"),
}
# What people say before or after that changes nothing
BEFORE = ("so", "now", "well ,", "hey ,", "please ,", "and", "but", "look ,", "oh ,", "okay ,", "listen ,", "you there ,", "then", "good ,", "um ,", "wait ,")
AFTER = ("now", "here", "then", ", please", ", do you think", "today", ", tell me", ", what do you say", "right now", "really", ", my dear", "for me", "at all", "again", "after all", ", or what")

# Like PR 14's, plus some with "not"
POINTERS = {**REFERENCES, "not": ("something not {q}", "whichever one is not {q}", "the thing which is not {q}", "that one , not the {q} one")}

# For tuning. The second half of each was the final test of the brain's first version.
DEV_ASKED: Dict[str, Tuple[str, ...]] = {
    CONFIRM: (
        "hey , is {A} {q} at all ?", "can you say if {A} is {q} ?", "please tell me , is {A} {q} ?", "i ask you if {A} is {q} .",
        "is that right , {A} is {q} ?", "i wonder whether {A} is {q} .", "{A} is {q} , is it not ?", "could you check if {A} is {q} ?",
        "do you find {A} {q} ?", "does {A} seem {q} to you ?",
    ),
    "not so": (
        "so is it true , {A} is not {q} ?", "you think that {A} is not {q} , right ?", "is it a fact that {A} is not {q} ?",
        "can we say that {A} is not {q} ?", "{A} is not {q} , is it ?", "somebody says {A} is not {q} , is that true ?",
        "do you also find that {A} is not {q} ?",
    ),
    EITHER: (
        "now is {A} {q} , or is it {q2} ?", "what would you call {A} , {q} or {q2} ?", "{q} or {q2} , which is {A} ?",
        "should i say {A} is {q} or {q2} ?", "which is true , {A} is {q} or {A} is {q2} ?", "{A} must be {q} or {q2} , but which ?",
    ),
    IDENTIFY: (
        "i need the {q} one , which is it ?", "what in here is {q} ?", "please find me the {q} one .", "what do you see that is {q} ?",
        "name one thing that is {q} .", "pick out the {q} one for me .", "which would you call {q} ?", "is there anything {q} ?",
        "one of these is {q} , but which ?", "help me find the one that is {q} .",
    ),
    "not that": (
        "one of these is not {q} , which one ?", "find me one thing that is not {q} .", "what do you see that is not {q} ?",
        "which would you say is not {q} ?", "pick out the one that is not {q} .", "all but one are {q} , which one is not ?",
    ),
    COUNT: (
        "so how many are {q} here ?", "how many of these things are {q} ?", "please count all the {q} ones .", "how many {q} things can you find ?",
        "give me the number of {q} ones .", "do you know how many are {q} ?",
    ),
    EVERY: (
        "are all three of these {q} ?", "is every thing you see {q} ?", "all three are {q} , is that so ?", "would you call all of them {q} ?",
        "can we say that everything here is {q} ?", "is every single one {q} ?",
    ),
    "in the row": (
        "who stands {p} here ?", "which of these is the {p} ?", "now what is the {p} one here ?", "can you name the {p} thing ?",
        "what do you see {p} ?", "please tell me the {p} one .",
    ),
    WHO: (
        "can you see who is {doing} {B} ?", "and who is {done} by {A} ?", "who do you see {doing} {B} ?", "please tell me who is {done} by {A} .",
        "which thing {does} {B} ?", "which one does the {doing} ?", "which one gets {done} ?", "who was it that {did} {B} ?",
        "do you know who {did} {B} ?", "which one was {doing} the other ?", "which of the two is being {done} ?", "what did {A} {do} just now ?",
        "who has been {done} ?", "what was {doing} {B} ?", "so who got {done} in the end ?",
    ),
    "who is there": (
        "now what do we have {p} {B} ?", "which thing is {p} {B} ?", "can you see what is {p} {B} ?", "what can you find {p} {B} ?",
        "which one stands {p} {B} ?", "do you know what is {p} {B} ?",
    ),
    "sensed": (
        "how does {A} {sense} to you ?", "can you say how {A} {sense}s ?", "so how did {A} {sense} ?",
        "do you know what {A} {sense}s like ?",
    ),
    WHERE_IS: (
        "so where did {A} go ?", "where is {A} standing ?", "i can not find {A} , where is it ?", "please say where {A} is now .",
        "can you tell me where {A} is ?", "in what place is {A} ?", "where would i look for {A} ?",
    ),
    DOING: (
        "look at {A} , what is it doing ?", "what do you think {A} is doing here ?", "can you tell me what {A} is doing ?",
        "do you know what {A} does ?", "please say what {A} is doing now .", "what is it that {A} does ?",
    ),
    SO: (
        "so is {A} {p} {B} now ?", "is {A} really {doing} {B} ?", "would you say that {A} is {p} {B} ?", "do you believe {A} is {doing} {B} ?",
        "is it true that {B} is {done} by {A} ?", "can you see {A} {p} {B} ?", "i ask you if {A} is {p} {B} .", "am i right that {A} is {doing} {B} ?",
    ),
    HAPPENS: (
        "and what do you see here ?", "now tell me what is happening .", "what are you looking at ?", "can you tell me what happens here ?",
        "please say what you see .", "so what is this all about ?",
    ),
}
# Kept aside until the second version of the brain was finished and tested. Since then for tuning, too.
WAS_FINAL_ASKED: Dict[str, Tuple[str, ...]] = {
    CONFIRM: (
        "do you happen to know if {A} is {q} ?", "answer me this , is {A} {q} ?", "i heard that {A} is {q} , is that true ?", "let me know if {A} is {q} .",
        "is {A} what you would call {q} ?",
    ),
    "not so": (
        "is {A} really not {q} ?", "i heard {A} is not {q} , is it true ?", "you do not find {A} {q} , do you ?", "it seems that {A} is not {q} , yes or no ?",
    ),
    EITHER: (
        "tell me , is {A} rather {q} or rather {q2} ?", "of {q} and {q2} , which one is {A} ?", "i forgot if {A} is {q} or {q2} .", "is {A} {q} or perhaps {q2} ?",
    ),
    IDENTIFY: (
        "let me see the {q} one .", "could you say which one is {q} ?", "which of these would be {q} ?", "which one do i take if i like {q} things ?", "where do you see something {q} ?",
    ),
    "not that": (
        "which one here is certainly not {q} ?", "let me see the one that is not {q} .", "i am after something that is not {q} .", "hand me the one which is not {q} .",
    ),
    COUNT: ("in all , how many are {q} ?", "let me know how many of them are {q} .", "how many can you see that are {q} ?", "out of these , how many would be {q} ?"),
    EVERY: ("is it so that all of them are {q} ?", "do you find every one of these {q} ?", "tell me , are they {q} , all of them ?", "is there nothing here that is not {q} ?"),
    "in the row": ("let me know what is {p} .", "which thing do you see {p} ?", "what have we got as the {p} one ?"),
    WHO: (
        "let me know who is {doing} {B} .", "which one do you see {doing} {B} ?", "who would you say {did} {B} ?", "which one has {A} {done} ?",
        "which thing is it that {A} is {doing} ?", "which one ended up {done} ?", "whom did {A} {do} ?", "so which one did the {doing} here ?",
    ),
    "who is there": ("let me know what is {p} {B} .", "what have we got {p} {B} ?", "do you see which one is {p} {B} ?", "what would i find {p} {B} ?"),
    "sensed": ("let me know how {A} {sense}s .", "what would {A} {sense} like ?", "when you try it , how does {A} {sense} ?", "how do you think {A} {sense}s ?"),
    WHERE_IS: ("have you seen {A} , where is it ?", "let me know where {A} is .", "where has {A} got to ?", "show me where {A} is ."),
    DOING: ("let me know what {A} is doing .", "what would you say {A} is doing ?", "what has {A} been doing ?", "do you see {A} , what is it doing ?"),
    SO: (
        "let me know if {A} is {p} {B} .", "i heard that {A} is {doing} {B} , is that true ?", "could it be that {A} is {p} {B} ?", "do you see {B} being {done} by {A} ?",
        "is it {A} that is {doing} {B} ?",
    ),
    HAPPENS: ("let me know what you see .", "what is there to see ?", "can you describe what is going on ?", "so what is it that happens here ?"),
}

# Short talks: what is said first, then the question. {x} is a word that it does not know.
DEV_TALKS: Dict[str, Tuple[Tuple[Tuple[str, ...], str], ...]] = {
    "it": (
        (("look at {A} .",), "is it {q} ?"), (("here we have {A} .",), "do you think it is {q} ?"), (("i am holding {A} .",), "is it {q} then ?"),
        (("now take {A} .",), "would you call it {q} ?"), (("what about {A} ?",), "is it {q} at all ?"), (("i like {A} .",), "is that one {q} ?"),
        (("see {A} over there ?",), "tell me if it is {q} ."), (("i have {A} in my hand .",), "does it seem {q} ?"),
    ),
    "new thing": (
        (("this is a {x} .", "the {x} is {q} and {q2} ."), "is the {x} {q} ?"), (("a {x} is {q} and {q2} .",), "is the {x} {q} ?"),
        (("i have a {x} at home , it is {q} and {q2} .",), "would you say the {x} is {q} ?"), (("every {x} is {q} and {q2} .",), "is a {x} {q} ?"),
        (("you know , a {x} is always {q} and {q2} .",), "do you think a {x} is {q} ?"), (("there is a {x} too . it is {q} and {q2} .",), "tell me if the {x} is {q} ."),
    ),
    "new word": (
        (("{x} is another word for {q} .",), "which one is {x} ?"), (("if something is {q} we call it {x} .",), "find the {x} one ."),
        (("we say {x} for {q} .",), "what here is {x} ?"), (("{x} is the same as {q} .",), "please show me the {x} one ."),
        (("{q} things are called {x} .",), "which of them is {x} ?"), (("my word for {q} is {x} .",), "i want the {x} one ."),
    ),
    "told sides": (
        (("{A} is on the left , {B} is on the right .",), "what is on the {side} ?"), (("on the left there is {A} , on the right there is {B} .",), "which one is on the {side} ?"),
        (("i put {A} to the left and {B} to the right .",), "what did i put to the {side} ?"), (("{A} stands on the left .", "{B} stands on the right ."), "who stands on the {side} ?"),
        (("you find {A} on the left side and {B} on the right side .",), "what is on the {side} side ?"), (("left is {A} and right is {B} .",), "what is {side} ?"),
    ),
    "told place": (
        (("{A} is {p} {B} .",), "what is {p} {B} ?"), (("i put {A} {p} {B} .",), "which one is {p} {B} ?"), (("{A} was put {p} {B} .",), "tell me what is {p} {B} ."),
        (("you can find {A} {p} {B} .",), "what is there {p} {B} ?"), (("somebody left {A} {p} {B} .",), "and what is {p} {B} ?"),
    ),
    "told doer": (
        (("{A} {does} {B} .",), "which one does the {doing} ?"), (("{B} is {done} by {A} .",), "who is it that {does} ?"), (("{A} {did} {B} .",), "which one did the {doing} ?"),
        (("{B} was {done} by {A} .",), "who {did} {B} ?"), (("{A} is {doing} {B} .",), "which of them is {doing} ?"), (("today {B} got {done} by {A} .",), "who did it ?"),
        (("{A} will {do} {B} .",), "which one will {do} the other ?"), (("i saw {A} {do} {B} .",), "who was {doing} ?"),
    ),
    "told done to": (
        (("{A} {does} {B} .",), "which one gets {done} ?"), (("{B} is {done} by {A} .",), "who is being {done} ?"), (("{A} {did} {B} .",), "which one was {done} ?"),
        (("{B} was {done} by {A} .",), "what did {A} {do} ?"), (("{A} is {doing} {B} .",), "which of them is {done} ?"), (("today {B} got {done} by {A} .",), "who had to take it ?"),
        (("{A} will {do} {B} .",), "which one will be {done} ?"), (("i saw {A} {do} {B} .",), "what was {done} there ?"),
    ),
}
WAS_FINAL_TALKS: Dict[str, Tuple[Tuple[Tuple[str, ...], str], ...]] = {
    "it": (
        (("somebody gave me {A} .",), "and is it {q} ?"), (("let us talk about {A} .",), "do you find it {q} ?"), (("do you see {A} ?",), "is it a {q} one ?"),
        (("my friend has {A} .",), "can you tell if it is {q} ?"), (("over here is {A} .",), "it is {q} , right ?"),
    ),
    "new thing": (
        (("we call this a {x} , and it is {q} and {q2} .",), "so is the {x} {q} ?"), (("my own {x} is {q} and {q2} , you know .",), "is it true that the {x} is {q} ?"),
        (("listen , any {x} is {q} and also {q2} .",), "would a {x} be {q} ?"), (("yesterday i found a {x} , {q} and {q2} .",), "was the {x} {q} ?"),
    ),
    "new word": (
        (("people here say {x} when they mean {q} .",), "so which one is {x} ?"), (("something {x} is something {q} .",), "hand me the {x} one ."),
        (("remember , {x} stands for {q} .",), "do you see something {x} ?"), (("i call {q} things {x} .",), "which of these would be {x} ?"),
    ),
    "told sides": (
        (("{A} sits left and {B} sits right .",), "which one sits {side} ?"), (("to the left we have {A} and to the right we have {B} .",), "what do we have to the {side} ?"),
        (("left of us is {A} , right of us is {B} .",), "what is {side} of us ?"), (("{A} goes on the left .", "{B} goes on the right ."), "which goes on the {side} ?"),
    ),
    "told place": (
        (("we keep {A} {p} {B} .",), "what do we keep {p} {B} ?"), (("there is {A} {p} {B} .",), "let me know what is {p} {B} ."), (("look , {A} sits {p} {B} .",), "which one sits {p} {B} ?"),
    ),
    "told doer": (
        (("yesterday {A} {did} {B} .",), "which one did it ?"), (("{B} has been {done} by {A} .",), "who has done the {doing} ?"), (("see how {A} {does} {B} .",), "which one {does} the other ?"),
        (("poor {B} , it was {done} by {A} .",), "who was it that {did} it ?"), (("{A} just {did} {B} .",), "who was the one {doing} ?"),
    ),
    "told done to": (
        (("yesterday {A} {did} {B} .",), "which one got {done} ?"), (("{B} has been {done} by {A} .",), "which one has been {done} ?"), (("see how {A} {does} {B} .",), "whom does it {do} ?"),
        (("poor {B} , it was {done} by {A} .",), "who was the one {done} ?"), (("{A} just {did} {B} .",), "who did it {do} ?"),
    ),
}
# "It is not hot , right ?" asks whether it is so that it is not hot, "it is not hot , is it ?" and "isn't it hot ?"
# whether it is hot. These were counted as the former before
_TAGS = frozenset({"{A} is not {q} , is it ?", "you do not find {A} {q} , do you ?"})
DEV_ASKED = {k: tuple(f for f in (*forms, *WAS_FINAL_ASKED[k]) if f not in _TAGS) for k, forms in DEV_ASKED.items()}
DEV_ASKED.update({
    "is not": (
        *sorted(_TAGS), "isn't {A} {q} ?", "doesn't {A} seem {q} ?", "and isn't {A} just {q} ?", "don't you find {A} {q} ?", "isn't it so that {A} is {q} ?",
        "is it not true that {A} is {q} ?", "so {A} isn't {q} , is it ?", "wouldn't you say {A} is {q} ?", "surely {A} is not {q} at all , is it ?", "{A} is not what you call {q} , is it ?",
    ),
    "false": (
        "is it false that {A} is {q} ?", "is it wrong to call {A} {q} ?", "somebody says {A} is {q} , is that wrong ?", "it is not true that {A} is {q} , right ?",
        "am i wrong if i say {A} is {q} ?", "would it be a lie that {A} is {q} ?",
    ),
})
DEV_TALKS = {k: (*some, *WAS_FINAL_TALKS[k]) for k, some in DEV_TALKS.items()}
DEV_TALKS.update({
    "claimed": (
        (("they say {A} is {q} .",), "is that true ?"), (("my brother thinks {A} is {q} .",), "is he right ?"), (("i heard that {A} is {q} .",), "is it so ?"),
        (("{A} is {q} .",), "do you agree ?"), (("somebody told me {A} is {q} .",), "can that be true ?"), (("i would say {A} is {q} .",), "am i right ?"),
        (("she calls {A} {q} .",), "what do you say , is that right ?"),
    ),
    "claimed not": (
        (("they say {A} is not {q} .",), "is that true ?"), (("my brother thinks {A} is not {q} .",), "is he right ?"), (("i heard that {A} isn't {q} .",), "is it so ?"),
        (("{A} is not {q} .",), "do you agree ?"), (("somebody told me {A} is not {q} .",), "can that be true ?"),
    ),
})
# Written before the third version was worked on, for reporting it once
THIRD_ASKED: Dict[str, Tuple[str, ...]] = {
    CONFIRM: ("would it be fair to call {A} {q} ?", "say , is {A} {q} or not ?", "i can not see if {A} is {q} , is it ?", "you there , do you find {A} is {q} ?", "in your view , is {A} {q} ?"),
    "not so": (
        "am i to believe that {A} is not {q} ?", "my sister claims {A} is not {q} , is she right ?", "{A} isn't {q} , correct ?", "so you tell me that {A} is not {q} ?",
        "would you agree if i say {A} is not {q} ?",
    ),
    "is not": (
        "isn't {A} rather {q} ?", "but {A} isn't {q} , or is it ?", "wouldn't you call {A} {q} ?", "isn't it the case that {A} is {q} ?", "now {A} is not really {q} , is it ?",
        "doesn't {A} strike you as {q} ?",
    ),
    "false": ("would you say it is false that {A} is {q} ?", "is it untrue that {A} is {q} ?", "he calls {A} {q} , is he wrong ?", "it isn't true that {A} is {q} , is that right ?"),
    EITHER: ("which one fits {A} , {q} or {q2} ?", "i can not decide , is {A} {q} or {q2} ?", "between {q} and {q2} , what is {A} ?", "do you see {A} as {q} or as {q2} ?"),
    IDENTIFY: ("which one looks {q} to you ?", "i lost the {q} one , which was it ?", "tell me which of them you find {q} .", "if i want something {q} , which one is it ?", "where is the {q} one hiding ?"),
    "not that": ("which one do you find not {q} ?", "tell me the one that isn't {q} .", "which one isn't {q} at all ?", "name the thing that is not {q} .", "there is one here that is not {q} , who is it ?"),
    COUNT: ("how many of the things here do you find {q} ?", "go through them , how many are {q} ?", "tell me , how many {q} ones do you see ?", "what would you say , how many are {q} ?"),
    EVERY: ("would you say that each one is {q} ?", "are they {q} , every one of them ?", "do they all seem {q} to you ?", "is it true for all of them that they are {q} ?"),
    "in the row": ("can you say what is {p} ?", "whom do you see {p} ?", "which one did i put {p} ?"),
    WHO: (
        "could you say who is {doing} {B} ?", "do you see who {does} {B} ?", "who seems to be {doing} {B} ?", "who was it that {A} {did} ?", "which one does {A} seem to {do} ?",
        "is there someone {doing} {B} , who is it ?", "what do you see being {done} ?",
    ),
    "who is there": ("could you say what is {p} {B} ?", "which one do i find {p} {B} ?", "so what is it that you see {p} {B} ?", "who seems to be {p} {B} ?"),
    "sensed": ("could you say how {A} {sense}s ?", "and {A} , how does it {sense} ?", "i want to know how {A} {sense}s .", "to you , how does {A} {sense} ?"),
    WHERE_IS: ("could you say where {A} is ?", "do you see where {A} is ?", "so where would {A} be now ?", "i want {A} , where do i find it ?", "where did they put {A} ?"),
    DOING: ("could you say what {A} is doing ?", "so what does {A} do there ?", "i want to know what {A} is doing .", "what is it {A} is doing now ?"),
    SO: ("could you say if {A} is {doing} {B} ?", "do i see it right that {A} is {p} {B} ?", "isn't {A} {doing} {B} ?", "it looks as if {A} is {p} {B} , is that so ?", "was it {A} that {did} {B} ?"),
    HAPPENS: ("could you say what is going on ?", "i can not see it , what is happening ?", "so what are they up to ?", "what is it that you see there ?"),
}
THIRD_TALKS: Dict[str, Tuple[Tuple[Tuple[str, ...], str], ...]] = {
    "it": (
        (("this here is {A} .",), "would you say it is {q} ?"), (("she gave {A} to me .",), "isn't it {q} ?"), (("you know {A} ?",), "so is it {q} or not ?"),
        (("i was thinking about {A} .",), "it isn't {q} , is it ?"), (("i dropped {A} .",), "do you believe it is {q} ?"),
    ),
    "new thing": (
        (("she showed me a {x} . it was {q} and {q2} .",), "is a {x} {q} or not ?"), (("to touch , a {x} feels {q} and {q2} .",), "do you believe that the {x} is {q} ?"),
        (("have you heard of the {x} ? it is {q} and {q2} .",), "do you know if the {x} is {q} ?"),
    ),
    "new word": (
        (("some people say {x} , but i say {q} .",), "which one do they call {x} ?"), (("to be {x} , you have to be {q} .",), "which of them do you find {x} ?"), (("{x} , that is just {q} .",), "now show me the {x} one ."),
        (("he says {x} for things that are {q} .",), "do you know which one is {x} ?"),
    ),
    "told sides": (
        (("{A} went to the left , {B} went to the right .",), "what went to the {side} ?"), (("{A} is the one on the left , {B} the one on the right .",), "tell me which one is on the {side} ."),
        (("see , on the left {A} , on the right {B} .",), "so what do you have on the {side} ?"),
    ),
    "told place": (
        (("he hid {A} {p} {B} .",), "what did he hide {p} {B} ?"), (("last night {A} was {p} {B} .",), "do you remember what was {p} {B} ?"), (("they want {A} {p} {B} .",), "so what do they want {p} {B} ?"),
    ),
    "told doer": (
        (("once {A} {did} {B} .",), "can you say who was {doing} ?"), (("it was {A} that {did} {B} .",), "who {did} the other one ?"), (("{B} never got {done} until {A} {did} it .",), "so who did the {doing} ?"),
        (("he said {A} is {doing} {B} .",), "which one is it that {does} ?"),
    ),
    "told done to": (
        (("once {A} {did} {B} .",), "can you say who was {done} ?"), (("it was {A} that {did} {B} .",), "which one had to be {done} ?"), (("{A} likes to {do} {B} .",), "whom does {A} {do} ?"),
        (("he said {A} is {doing} {B} .",), "which one is it that gets {done} ?"),
    ),
    "claimed": (
        (("he told us {A} is {q} .",), "is he right about that ?"), (("everybody says {A} is {q} .",), "do you think so too ?"), (("i believe {A} is {q} .",), "is that correct ?"), (("they told me {A} was {q} .",), "is it really ?"),
    ),
    "claimed not": (
        (("he told us {A} is not {q} .",), "is he right about that ?"), (("everybody says {A} isn't {q} .",), "do you think so too ?"), (("i believe {A} is not {q} .",), "is that correct ?"),
    ),
}
DEV_ASKED = {k: (*forms, *THIRD_ASKED[k]) for k, forms in DEV_ASKED.items()}
DEV_TALKS = {k: (*some, *THIRD_TALKS[k]) for k, some in DEV_TALKS.items()}
# The fourth set, for the version that learns from its mix-ups
FINAL_ASKED: Dict[str, Tuple[str, ...]] = {
    CONFIRM: ("have you noticed if {A} is {q} ?", "should i expect {A} to be {q} ?", "if you had to say , is {A} {q} ?", "between us , is {A} {q} ?", "do you suppose {A} is {q} ?"),
    "not so": ("do i hear that {A} is not {q} ?", "my uncle insists {A} is not {q} , is that so ?", "suppose i say {A} is not {q} , am i right ?", "so in the end {A} is not {q} , right ?"),
    "is not": ("isn't {A} a bit {q} ?", "surely {A} isn't {q} , is it ?", "wouldn't you find {A} {q} ?", "why , isn't {A} {q} ?", "isn't it clear that {A} is {q} ?"),
    "false": ("would i lie if i say {A} is {q} ?", "could it be false that {A} is {q} ?", "is it a lie that {A} is {q} ?", "do you think it is untrue that {A} is {q} ?"),
    EITHER: ("what word fits {A} , {q} or {q2} ?", "{A} , would that be {q} or rather {q2} ?", "is it a {q} or a {q2} thing , {A} ?", "help me out , is {A} {q} or {q2} ?"),
    IDENTIFY: ("which one would you call {q} ?", "someone wants the {q} one , which is that ?", "say which one seems {q} .", "point me to the {q} one .", "what do they call the one that is {q} ?"),
    "not that": ("which one would you never call {q} ?", "someone wants the one that is not {q} , which is that ?", "say which one is not at all {q} .", "point me to the one that isn't {q} ."),
    COUNT: ("say the number of {q} things .", "how many here would you call {q} ?", "if you look at them , how many are {q} ?", "how many {q} things did i bring ?"),
    EVERY: ("could one say they are all {q} ?", "is there none that is not {q} ?", "are these all {q} , what do you say ?", "does every single one count as {q} ?"),
    "in the row": ("what would you call the {p} one ?", "the {p} one , say what it is .", "do you know the {p} one ?"),
    WHO: (
        "whom do you see {doing} {B} ?", "someone {does} {B} , who ?", "who might be {doing} {B} ?", "would you tell me who {does} {B} ?", "whom would {A} be {doing} ?",
        "what does {A} {do} over there ?", "who has been {done} by {A} ?",
    ),
    "who is there": ("what might be {p} {B} ?", "something is {p} {B} , what ?", "would you tell me what is {p} {B} ?", "whom do you see {p} {B} ?"),
    "sensed": ("how would you say {A} {sense}s ?", "tell him how {A} {sense}s .", "is there a word for how {A} {sense}s ?", "how must {A} {sense} ?"),
    WHERE_IS: ("would you tell me where {A} is ?", "where might {A} be ?", "somebody lost {A} , where is it ?", "so {A} , where is that ?", "where should i look for {A} ?"),
    DOING: ("would you tell me what {A} is doing ?", "what might {A} be doing ?", "look at {A} , what does it do ?", "so {A} , what is that doing ?"),
    SO: (
        "would you say {A} is {doing} {B} ?", "have you noticed if {A} is {p} {B} ?", "it seems that {A} is {doing} {B} , or am i wrong ?", "my uncle says {A} is {p} {B} , is that so ?",
        "is {B} the one {done} by {A} ?", "tell him if {A} is {doing} {B} .", "do you suppose {A} is {p} {B} ?",
    ),
    HAPPENS: ("would you tell me what goes on ?", "what might be going on here ?", "i was not looking , what happens ?", "tell him what you see .", "what is all that ?"),
}
FINAL_TALKS: Dict[str, Tuple[Tuple[Tuple[str, ...], str], ...]] = {
    "it": (
        (("my uncle has {A} .",), "do you suppose it is {q} ?"), (("this one is {A} .",), "is it a bit {q} ?"), (("they talked of {A} .",), "could one call it {q} ?"),
        (("she keeps {A} .",), "surely it is {q} , isn't it ?"),
    ),
    "new thing": (
        (("my uncle has a {x} , {q} and {q2} .",), "do you suppose the {x} is {q} ?"), (("a {x} has to be both {q} and {q2} .",), "would you call a {x} {q} ?"),
        (("he found a {x} . they say it is {q} and {q2} .",), "so , is that {x} {q} ?"),
    ),
    "new word": (
        (("my uncle says {x} when he means {q} .",), "which one would he call {x} ?"), (("if something is {q} , then it is {x} too .",), "which one is that , the {x} one ?"),
        (("where i live , {x} means {q} .",), "point me to the {x} one ."),
    ),
    "told sides": (
        (("{A} sleeps on the left and {B} sleeps on the right .",), "who sleeps on the {side} ?"), (("they put {A} on the left , but {B} on the right .",), "say what they put on the {side} ."),
        (("you find {A} on the left and {B} on the right .",), "what would i find on the {side} ?"),
    ),
    "told place": (
        (("my uncle left {A} {p} {B} .",), "what did he leave {p} {B} ?"), (("for a while {A} was {p} {B} .",), "what was it that was {p} {B} ?"), (("we keep {A} {p} {B} .",), "do you know what we keep {p} {B} ?"),
    ),
    "told doer": (
        (("this morning {A} {did} {B} .",), "do you know who {did} whom , who was {doing} ?"), (("my uncle saw {A} {doing} {B} .",), "who was seen {doing} ?"), (("poor {B} got {done} by {A} .",), "who is to blame for the {doing} ?"),
        (("{A} would not stop {doing} {B} .",), "which one was {doing} ?"),
    ),
    "told done to": (
        (("this morning {A} {did} {B} .",), "do you know which one got {done} ?"), (("my uncle saw {A} {doing} {B} .",), "who was seen being {done} ?"), (("poor {B} got {done} by {A} .",), "say who was {done} ."),
        (("{A} would not stop {doing} {B} .",), "whom was {A} {doing} ?"),
    ),
    "claimed": (
        (("my uncle says {A} is {q} .",), "would you say so ?"), (("i would call {A} {q} .",), "have i got that right ?"), (("people think {A} is {q} .",), "is that how it is ?"), (("she is sure {A} is {q} .",), "is she right about it ?"),
    ),
    "claimed not": (
        (("my uncle says {A} is not {q} .",), "would you say so ?"), (("i would say {A} isn't {q} .",), "have i got that right ?"), (("she is sure {A} is not {q} .",), "is she right about it ?"),
    ),
}
# Things to do to something that no lesson has, for talks about who did what: {do} {does} {doing} {did} {done}
NEW_VERBS: Tuple[Tuple[str, str, str, str, str], ...] = tuple(tuple(x.split()) for x in (
    "tickle tickles tickling tickled tickled", "help helps helping helped helped", "greet greets greeting greeted greeted",
    "blick blicks blicking blicked blicked", "fool fools fooling fooled fooled", "praise praises praising praised praised",
    "steal steals stealing stole stolen", "beat beats beating beat beaten", "teach teaches teaching taught taught", "gorp gorps gorping gorped gorped",
))

def did(verb: str) -> str:
    return {
        "throw": "threw", "eat": "ate", "bite": "bit", "break": "broke", "catch": "caught", "hold": "held", "hit": "hit", "fall": "fell",
        "spin": "spun", "shake": "shook", "rise": "rose", "sleep": "slept", "sing": "sang", "grow": "grew", "shrink": "shrank",
        "run": "ran", "fly": "flew", "slide": "slid",
    }.get(verb) or done(verb)


def verb_slots(verb: str) -> Dict[str, str]:
    return {"does": does(verb), "doing": doing(verb), "done": done(verb), "do": verb, "did": did(verb)}


_PART = {"false": DENIES, "q": SAID, "q2": SAID, "p": WAY, "does": WAY, "doing": WAY, "done": WAY, "do": WAY, "did": WAY}
_PART.update({"side": WAY, "side2": WAY, "w": DEFINED})


def asked(template: str, slots: Mapping[str, str], reference: Sequence[Tuple[str, str]] = (), part=_PART) -> Tuple[List[str], List[str]]:
    """The words of a sentence with the part of each. {A} and {B} come from `slots` as "red dog"."""
    words: List[str] = []
    parts: List[str] = []
    for token in template.split():
        name = token.strip("{}") if token[0] == "{" else ""
        if name == "r":
            found = list(reference)
        elif name in ("A", "B"):
            *qualities, noun = slots[name].split()
            found = [("the", PHRASE), *((q, PICKS) for q in qualities), (noun, THING)]
        elif name:
            said = slots[name].split()
            found = [(w, LITTLE if len(said) > 1 and (w in ("the", "of", "to", "from", "at", "side") or name == "false" and w in ("a", "true", "so", "right")) else part[name]) for w in said]
        else:
            found = [(token, DENIES if token == "not" else LITTLE)]
        words += [w for w, _ in found]
        parts += [p for _, p in found]
    return words, parts


# The practice wordings of the shared language test (neurogenesis/language_test, on the branch of its own pull request).
# They are only listed to be kept out of the lessons here; PR 14's lessons have "which one is {q} ?" of their own.
SHARED_FORMS = (
    "which one is {q} ?", "show me the one that is {q} .", "which one is not {q} ?", "find the one that is not {q} .", "which one is {q} and also {q2} ?",
    "the one that is {q} , what is it called ?", "i want the thing that is {q} .", "is it true that {A} is not {q} ?", "which one comes {p} ?",
    "which one does the {doing} ?", "which one gets {done} ?", "are all of them {q} ?", "how many of them are {q} ?", "tell me about {A} .", "what is {A} like ?",
    "{A} is on the left and {B} is on the right .", "what is on the left ?", "what is on the right ?", "when i say {w} i mean {q} .",
)


def _alike(form: str) -> str:
    """A wording without its punctuation, and with one name for all kinds of things."""
    return " ".join(w for w in form.replace("{r}", "{A}").split() if w not in (".", "?", ","))


_TEST_FORMS = [
    f for asked_ in (DEV_ASKED, FINAL_ASKED) for forms in asked_.values() for f in forms
] + [f for some in (*WAS_FINAL_TALKS.values(), *THIRD_TALKS.values(), *FINAL_TALKS.values()) for before, question in some for f in (*before, question)] + list(SHARED_FORMS)
_TESTED = frozenset(_alike(f) for f in _TEST_FORMS)


def talking_lessons(n: int, seed: int, things: Sequence[str]) -> List[Lesson]:
    """PR 14's lessons, as far as they are about something in this world, mixed with the new ones."""
    rng = np.random.default_rng(seed + 62_000)
    adjectives = list(ADJECTIVES)

    def pick(options):
        return options[int(rng.integers(len(options)))]

    old = build_lessons(n, seed, {k: LESSONS[k] for k in GROUPS}, things=things)
    known = {*adjectives}
    from neurogenesis.world.sensory_world import ATTRIBUTE_WORDS      # some of these are unknown in this world

    strange = {a: pick(adjectives) for a in ATTRIBUTE_WORDS if a not in known}
    out = []
    for lesson in old:
        swap = {a: pick(adjectives) for a in strange}
        words = tuple(swap.get(w, w) for w in lesson.words)
        # What is denied of a thing is not said of it
        parts = tuple(DENIES if w == "not" and p == LITTLE and SAID in lesson.parts[i:i + 3] and words[-3:] != ("is", "it", "?") else p for i, (w, p) in enumerate(zip(words, lesson.parts)))
        out.append(Lesson(lesson.kind, words, parts, lesson.act))
    groups = [*ASKED, "not so", "not so", "is it", "false", EVERY]          # these take the most practice
    for i in range(n):
        group = groups[i % len(groups)]
        kind = _AS.get(group, group)
        place = pick(PATHS) if group in _GOES else pick(ORDER_WORDS) if group == "in the row" else pick(PLACES)
        verb = pick(GOING if group in _GOES and rng.random() < 0.7 else STAYING if group in _GOES else ACTING)
        a, b = (str(x) for x in rng.choice(things, 2, replace=False))
        q, q2 = (str(x) for x in rng.choice(adjectives, 2, replace=False))
        side, side2 = (SIDES[int(x)] for x in rng.choice(len(SIDES), 2, replace=False))
        dressed = [f"{pick(adjectives)} {x}" if rng.random() < 0.15 else x for x in (a, b)]
        refer = pick([k for k in POINTERS if k != "beside"])
        reference = tag_reference(pick(POINTERS[refer]), q=pick(adjectives), n=pick(things), p=pick(ORDER_WORDS))
        part = {**_PART, **({"q": PICKS, "q2": PICKS} if group in _PICKED else {"q": MEANS} if group == "define" else {}), **({"p": PICKS} if group == "in the row" else {})}
        form = _TEST_FORMS[0]
        while _alike(form) in _TESTED:       # put together by chance as in a test
            form = pick(ASKED[group])
            if group in INSIDE and rng.random() < 0.4:
                form = f"{pick(ASKING)} {pick(INSIDE[group])} {pick(('.', '.', '?'))}"
            if rng.random() < 0.2:
                form = f"{pick(BEFORE)} {form}"
            if group in INSIDE and rng.random() < 0.15:
                form = f"{form[:-1]}{pick(AFTER)} {form[-1]}"
        slots = {"A": dressed[0], "B": dressed[1], "q": q, "q2": q2, "p": place, "side": side, "side2": side2, "w": pick([x for x in adjectives if x != q])}
        words, parts = asked(form, {**slots, **verb_slots(verb), "false": pick(_TURNED_AROUND)}, reference, part)
        if group in ("is not", "is it", SO):
            parts = [LITTLE if p == DENIES else p for p in parts]
        if group in _PICKED or group == IDENTIFY:
            parts = [PICKS if p in (DENIES, SAID) else p for p in parts]
        out.append(Lesson(kind, tuple(words), tuple(parts)))
    # "an apple", which PR 14's wordings leave at "a"
    out = [replace(x, words=tuple("an" if w == "a" and n[0] in "aeiou" else w for w, n in zip(x.words, (*x.words[1:], ".")))) for x in out]
    return [out[int(i)] for i in rng.permutation(len(out))]


# What grown-ups answer. Slots stand for what is on their mind: 1 and 2 are the things, "act" is how
# it was sensed, "how" what happens, "where" the place, "n" how many of them, "word" one they do not know.
ANSWERS: Dict[str, Tuple[str, ...]] = {
    "name": ("it is the <1> .",),
    "yes quality": ("yes , the <1> is <q> .",),
    "no quality": ("no , the <1> is not <q> .",),
    "no quality other": ("no , the <1> is <q> .",),
    "yes not": ("yes , the <1> is not <q> .",),
    "quality": ("the <1> is <q> .", "the <1> is <q> and <q> ."),
    "sensed": ("the <1> <act> <q> .", "the <1> <act> <q> and <q> ."),
    "count": ("<n> is <q> .", "<n> are <q> ."),
    "count none": ("no , they are not <q> .",),
    "yes all": ("yes , all of them are <q> .",),
    "place": ("the <1> is <where> the <2> .",),
    "doing": ("the <1> is <how> .", "the <1> is <how> the <2> .", "the <1> is <how> <where> the <2> ."),
    "yes place": ("yes , the <1> is <where> the <2> .",),
    "no place": ("no , the <1> is <where> the <2> .",),
    "yes doing": ("yes , the <1> is <how> .", "yes , the <1> is <how> the <2> .", "yes , the <1> is <how> <where> the <2> ."),
    "no doing": ("no , the <1> is <how> .", "no , the <1> is <how> the <2> .", "no , the <1> is <how> <where> the <2> ."),
    "no": ("no .",),
    "yes": ("yes .",),
    "see": ("i see the <1> .",),
    "noted": ("okay , the <1> is <q> .",),
    "okay": ("okay .",),
    "gone": ("okay , the <1> is gone .",),
    "means": ("okay , <word> means <q> .",),
    "ask": ("what does <word> mean ?",),
    "lost": ("i do not know .",),
}
