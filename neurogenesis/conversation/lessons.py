"""
Sentences heard in conversations while growing up, for learning what a sentence wants.

A lesson is a sentence together with what the grown-up shows by how they react: what kind of
answer it wants, and which part each word plays in it. Nothing here says how the brain should
decide that; it has to find cues that also hold for sentences it never heard.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.conversation.outcomes import EVERYDAY, GONE, STILL_THERE, outcome
from neurogenesis.word_forms.lessons import load_forms
from neurogenesis.world.more_verbs import all_forms
from neurogenesis.world.sensory_world import ATTRIBUTE_WORDS, CORE_CONCEPTS

# What a sentence wants
DESCRIBE, CONFIRM, IDENTIFY, SAME, ADD, REMOVE, TELL, DEFINE, COUNT, ALL, PUT, WHERE, EITHER, REALLY = KINDS = (
    "describe", "confirm", "identify", "same", "add", "remove", "tell", "define", "count", "all", "put", "where",
    "either", "really",
)
# What a word does in it: names a thing, helps to pick one out, is asked or said of it, says what
# is done, is a word being explained, is the explanation, is the side where something is, turns what
# is said around ("not"), or is a little word: one that belongs to the phrase for a thing ("the",
# "one"), or any other
THING, PICKS, SAID, ACT, DEFINED, MEANS, SIDE, TURNS, PHRASE, LITTLE = PARTS = (
    "thing", "picks", "said", "act", "defined", "means", "side", "turns", "phrase", "little",
)

SENSE_VERBS: Dict[str, str] = {
    "taste_bite": "taste", "touch_feel": "feel", "look_see": "look", "listen_hear": "sound",
}
ACT_VERBS: Dict[str, Tuple[str, ...]] = {
    "taste_bite": ("bite", "taste"), "touch_feel": ("touch", "hold"), "look_see": ("look at",), "listen_hear": ("listen to",),
}

# The same, going on ({ving}) and done ({ved})
ACT_FORMS: Dict[str, Tuple[str, str]] = {
    "bite": ("biting", "bit"), "taste": ("tasting", "tasted"), "touch": ("touching", "touched"), "hold": ("holding", "held"),
    "look": ("looking", "looked"), "listen": ("listening", "listened"),
}

# Several of each: those it has heard of, except that nobody counts waters
MANY: Dict[str, str] = {
    e.base: e.form for e, _ in load_forms() if e.meaning == "many" and e.base in CORE_CONCEPTS and e.base != "water"
}

Tagged = List[Tuple[str, str]]   # words with the part each one plays

LESSONS: Dict[str, Tuple[str, ...]] = {
    "scene": (
        "i see a {a}", "there is a {a}", "here is a {a}", "you see a {a}", "i have a {a}", "this is a {a}",
        "now you see a {a}", "here we have a {a}",
        "look around , there is a {a}", "we have a {a}", "in front of you is a {a}", "on the floor there is a {a}",
        "you can see a {a}", "let us start with a {a}", "these are a {a}", "in my hand is a {a}",
    ),
    # Many of something, the way `Listener.plain` leaves "bells and coins"
    "several": (
        "look around , there is {ns}", "in front of you is {ns}", "you get {ns}", "these is {ns}", "in my hand is {ns}",
        "she brings {ns}", "i give you {ns}", "on the floor there is {ns}", "let us start with {ns}", "this is {ns}",
    ),
    "describe": (
        "what does {r} {s} like ?", "how does {r} {s} ?", "tell me how {r} {s}s .", "i {v} {r} .", "now i {v} {r} .",
        "i want to {v} {r} .", "please {v} {r} .", "you {v} {r} .", "let me {v} {r} .", "can you {v} {r} ?",
        "do you know how {r} {s}s ?", "what do you feel when you {v} {r} ?", "and how does {r} {s} ?",
        "now {v} {r} .", "she wants to {v} {r} .", "say how {r} {s}s .", "will you {v} {r} ?", "what is it like when i {v} {r} ?",
        "if i {v} {r} , how does it {s} ?", "tell me what {r} {s}s like .",
        "how would {r} {s} ?", "what happens if we {v} {r} ?",
        "could you {v} {r} for me ?", "i would like to {v} {r} .", "would you like to {v} {r} ?", "go on , {v} {r} .",
        "let us {v} {r} .", "we {v} {r} together .", "he wants to know how {r} {s}s .", "my friend asks how {r} {s}s .",
        "try to {v} {r} .", "you should {v} {r} .", "i wonder how {r} {s}s .", "what is {r} like to {v} ?",
        "when you {v} {r} , what is it like ?", "they {v} {r} every day .", "you may {v} {r} .",
        "what would you say if you had to {v} {r} ?", "think about how {r} {s}s .",
        "so how does {r} really {s} ?", "what do you think {r} {s}s like ?", "it is your turn to {v} {r} .",
        "are you able to {v} {r} ?", "whoever wants to can {v} {r} .", "does anyone know how {r} {s}s ?",
        "talk about how {r} {s}s .", "somebody is about to {v} {r} .", "how about we {v} {r} ?", "you never {v} {r} .",
        "why do people {v} {r} ?", "how did {r} {s} when you had it ?", "show me how to {v} {r} .",
        "what can you say about how {r} {s}s ?",
        "why do we not {v} {r} ?", "why do you not {v} {r} ?", "you could {v} {r} , could you not ?",
        "help her {v} {r} .", "it is nice to {v} {r} .",
        "just {v} {r} .", "{v} {r} for me .",
        "{v} {r} once more .", "oh , to {v} {r} .", "did you ever {v} {r} ?",
        "have they told you how {r} {s}s ?", "nobody knows how {r} {s}s .", "explain to him how {r} {s}s .",
        "each time i {v} {r} , what is it like ?", "the girl wants to {v} {r} .", "my friend tries to {v} {r} .",
        "it is my turn to {v} {r} .",
    ),
    "doing": (
        "i am {ving} {r} .", "i was {ving} {r} .", "she is {ving} {r} .", "he was {ving} {r} .", "now i am {ving} {r} .",
        "you are {ving} {r} .", "we are {ving} {r} .", "they were {ving} {r} .", "my sister is {ving} {r} .", "are you {ving} {r} ?",
        "what do you feel when you are {ving} {r} ?", "what if you were {ving} {r} ?", "somebody is {ving} {r} .",
        "i {ved} {r} .", "she {ved} {r} .", "now he {ved} {r} .", "you {ved} {r} .", "we {ved} {r} together .", "they {ved} {r} .",
        "my mother {ved} {r} .", "somebody {ved} {r} .", "today i {ved} {r} .", "i have {ved} {r} .",
    ),
    # Not in which way it is meant: then it is what one sees
    "what_like": (
        "tell me what {r} is like .", "i wonder what {r} is like .", "what do you think {r} is like ?", "describe {r} .",
        "please describe {r} for me .", "say something about {r} .", "do you remember what {r} is like ?", "i forgot what {r} is like .",
        "what was {r} like ?", "what would {r} be like ?", "can you describe {r} ?", "describe {r} to my friend .", "now describe {r} .",
        "my sister asks what {r} is like .", "what do you know about {r} ?", "talk about {r} .", "let us talk about {r} .",
        "i want to talk about {r} .",
        "tell me all you know about {r} .", "what is there to say about {r} ?",
        "talk to me about {r} .", "i ask you about {r} .", "what about telling me of {r} ?", "tell us of {r} .",
        "tell me a little about {r} .", "tell me everything about {r} .", "tell him about {r} .", "say what {r} is like .",
        "what is it that you know of {r} ?", "do you know anything about {r} ?", "what can you tell about {r} ?",
        "can you tell us about {r} ?", "i want to learn about {r} .", "i want to know what {r} is like .", "how is {r} ?",
        "how would you tell about {r} ?", "how do you find {r} ?", "what do you think of {r} ?", "what do you say of {r} ?",
        "speak about {r} .", "give me a word or two about {r} .", "what sort of thing is {r} ?", "what does one know about {r} ?",
        "so , tell me of {r} .", "tell a story about {r} .", "what is {r} like today ?", "of what kind is {r} ?",
        "and what is {r} like then ?", "what can one say of {r} ?", "what makes {r} special to you ?",
    ),
    "safe": (
        "is {r} safe ?", "and is {r} safe ?", "do you think {r} is safe ?", "tell me if {r} is safe .", "i want to know if {r} is safe .",
        "is it true that {r} is safe ?", "{r} is safe , is it ?",
        "would you say {r} is safe ?", "can {r} be safe ?", "is {r} really safe for me ?",
        "are we sure that {r} is safe ?", "i wonder whether {r} is safe .", "my friend wants to know if {r} is safe .",
        "is {r} safe to play with ?", "how can i tell if {r} is safe ?", "will {r} be safe for my little sister ?",
        "safe or not , what about {r} ?", "he thinks {r} is safe , is he right ?", "does {r} look safe to you ?",
        "so {r} is safe , right ?", "how safe do you think {r} is ?", "tell me how safe {r} is .",
        "i hope {r} is safe to have .", "say that {r} is safe .", "is {r} safe for him ?",
        "can you say that {r} is safe ?", "you say {r} is safe ?", "safe , is {r} that ?",
        "is it safe to have {r} ?",
    ),
    "confirm": (
        "is {r} {q} ?", "and is {r} {q} ?", "do you think {r} is {q} ?", "tell me if {r} is {q} .", "is {r} very {q} ?",
        "does {r} feel {q} ?", "can {r} be {q} ?", "i want to know if {r} is {q} .", "{r} is {q} , yes ?", "is {r} {q} now ?",
        "will {r} be {q} ?", "do you know if {r} is {q} ?", "is {r} still {q} ?", "but is {r} {q} ?", "{r} is {q} , no ?",
        "is it so that {r} is {q} ?",
        "i wonder whether {r} is {q} .", "could it be that {r} is {q} ?",
        "is {r} a little {q} ?", "does {r} look {q} to you ?", "has {r} become {q} ?",
        "he says {r} is {q} , is he right ?", "she thinks {r} is {q} , is that right ?", "so {r} is {q} , right ?",
        "my friend wants to know if {r} is {q} .", "is it possible that {r} is {q} ?", "would you call {r} {q} ?",
        "can you tell me whether {r} is {q} ?", "do they say that {r} is {q} ?", "are we sure that {r} is {q} ?",
        "if you look closely , is {r} {q} ?", "you said {r} is {q} , did you not ?", "does it look as if {r} is {q} ?",
        "do people find {r} {q} ?", "may i ask if {r} is {q} ?", "and would {r} be {q} too ?", "is {r} always {q} ?",
        "did {r} get {q} ?", "is {r} {q} or not ?", "how sure are you that {r} is {q} ?",
        "i think that {r} is {q} , or is it not ?", "is {r} supposed to be {q} ?", "were you told that {r} is {q} ?",
        "was {r} {q} before ?", "was {r} always {q} ?", "has {r} been {q} all the time ?",
        "is {r} {q} all day ?", "shall {r} be {q} ?", "ought {r} to be {q} ?",
        "did you know {r} is {q} ?", "did you see if {r} is {q} ?", "do you call {r} {q} ?",
        "is {r} something you call {q} ?", "i say {r} is {q} , is that right ?", "is {r} at all {q} ?",
        "would you find {r} {q} ?",
        "is it right or wrong that {r} is {q} ?", "or is {r} {q} ?", "tell me , or is {r} {q} ?",
    ),
    "identify": (
        "which one is {q} ?", "what is {q} ?", "which is the {q} one ?", "what is the {q} one ?", "what is {r} ?", "which one is {r} ?",
        "tell me which one is {q} .", "find the {q} one .", "show me {r} .", "and which one is {q} ?", "do you see the {q} one ?",
        "which of them is {q} ?", "what is {r} called ?", "can you find something {q} ?", "is there something {q} ?",
        "give me the {q} one .", "do you know which one is {q} ?", "tell me what {r} is .", "something is {q} , what is it ?",
        "is there anything {q} ?", "is there anything {q} in here ?", "do you have something {q} ?",
        "do we have anything {q} ?", "i want something {q} .", "i would like the {q} one .",
        "i am thinking of the {q} one .", "i am thinking of something {q} , what is it ?",
        "we are searching for the {q} one .", "he is searching for something {q} .", "can you point at the {q} one ?",
        "point at the one that is {q} .", "look for something {q} .", "could you find the {q} one for me ?",
        "which of these is {q} ?", "which of those would you say is {q} ?", "which things are {q} ?",
        "what is the name of the {q} one ?", "what is the name of {r} ?",
        "how do you call {r} ?", "hand me whatever is {q} .", "choose the {q} one .", "choose something {q} .",
        "show us what is {q} .", "show me anything that is {q} .", "what here is {q} ?", "what could be {q} ?",
        "who has the {q} one ?", "say which one is {q} .", "please bring me something {q} .",
        "my sister needs something {q} .", "there must be something {q} , where is it ?",
        "i see something that is {q} , what could it be ?", "are any of them {q} ?", "does any of them feel {q} ?",
        "what are you calling the {q} one ?", "tell us the name of {r} .", "so which one of them is {q} ?",
        "you know what is {q} , right ?",
        "of all these things , which one is {q} ?", "which one of them all is {q} ?", "out of them all , find the {q} one .",
        "if one is {q} , name it .", "whatever is {q} , say what it is .", "tell me the name of whatever is {q} .",
        "do we have anything here that is {q} ?", "is something here {q} ?", "is there one that is {q} ?",
        "see if you can find something {q} .", "i need something {q} .", "let me see something {q} .",
        "show me where the {q} one is .", "how is the {q} one called ?",
        "is there anything near us that is {q} ?", "is anything we have {q} ?", "does anything here feel {q} ?",
        "does anything look {q} ?", "which of all of them is {q} ?",
    ),
    "same": (
        "and {r} ?", "what about {r} ?", "and what about {r} ?", "now {r} .", "how about {r} ?", "no , {r} .", "no , i mean {r} .",
        "{r} ?", "and now {r} ?", "but what about {r} ?", "i mean {r} .", "and then {r} ?", "not that , {r} .",
        "and how about {r} ?", "so what about {r} ?", "well , and {r} ?", "okay , and {r} ?",
        "also {r} ?", "and {r} too ?", "what about {r} then ?", "{r} next .", "next , {r} .", "now do {r} .",
        "now the same for {r} .", "the same question for {r} .", "do the same for {r} .", "and the same for {r} ?",
        "sorry , i meant {r} .", "oh , i meant {r} .", "actually , {r} .", "actually i am talking about {r} .",
        "no , not it , {r} .", "i was asking about {r} .", "i am asking about {r} now .",
        "i would rather know about {r} .", "what if it is {r} ?", "and what if we take {r} ?", "let us try {r} .",
        "now let us try {r} .", "let us move on to {r} .", "let us go on with {r} .", "then what about {r} ?",
        "so , {r} ?", "but {r} ?", "yes , but what about {r} ?", "good , and {r} ?", "and with {r} ?",
        "is it the same with {r} ?", "you know i mean {r} .", "wrong one , i mean {r} .",
        "that is not the one , i mean {r} .", "can you do {r} too ?", "please do {r} now .", "how is it with {r} ?",
        "i want to hear about {r} .", "what do you say about {r} ?", "or {r} ?", "or maybe {r} ?", "maybe {r} ?",
        "and , well , {r} ?", "not it but {r} .", "we did not talk about {r} yet .", "did you think of {r} ?",
        "it is {r} that i mean .", "after that , {r} .",
        "we take {r} next .", "i choose {r} next .", "now it is the turn of {r} .",
        "no , no , not that , {r} .", "well , i was thinking of {r} .", "oh sorry , i was thinking of {r} , not it .",
        "what then of {r} ?", "what do you make of {r} ?", "and what becomes of {r} ?",
        "let us take {r} next .",
        "what about {r} , what do you say ?", "then on to {r} .", "well , {r} then .",
        "good , but {r} ?", "no wait , {r} .", "and next comes {r} .",
        "oh , and what about {r} ?", "so and {r} ?", "now i mean {r} .",
        "is it so for {r} as well ?", "is that so with {r} too ?", "does {r} do that too ?",
        "and if i take {r} ?", "and if we take {r} , what then ?", "i ask the same about {r} .",
        "say the same of {r} .", "the same for {r} please .", "go back to {r} .",
        "now think of {r} instead .", "let us go to {r} .", "i asked about {r} .",
        "not this one , {r} .", "and what do you say of {r} ?", "is {r} like that too ?",
        "now turn to {r} .", "turn to {r} please .", "and is {r} that too ?",
        "say , {r} ?", "and what if it is {r} ?",
        "is that also so of {r} ?", "is it also like that with {r} ?", "no , no , my other one , {r} .",
        "no , {r} , please .", "and also {r} ?",
    ),
    "add": (
        "now there is a {n} too .", "there is also a {n} .", "here is a {n} .", "i put a {n} next to it .", "now i have a {n} .",
        "look , there is a {n} .", "and a {n} comes .", "i give you a {n} .", "she brings a {n} too .", "here comes a {n} .",
        "now we get a {n} .", "i also see a {n} .", "someone puts a {n} here .", "i found a {n} .",
        "oh , a {n} .", "and here we have a {n} .", "he gives me a {n} .", "he gave us a {n} .",
        "my friend brought a {n} .", "my mother bought a {n} today .", "i bought a {n} .", "i just found a {n} .",
        "a {n} is coming .", "a {n} is here now .", "a {n} rolls in .", "a {n} has arrived .", "then a {n} came along .",
        "let me put a {n} here .", "let me show you a {n} .", "let us add a {n} .", "we add a {n} to them .",
        "i want to add a {n} .", "somebody has put a {n} on the table .", "there comes another thing , a {n} .",
        "they are bringing a {n} .", "another one , a {n} .", "you get a {n} from me .", "i am holding a {n} .",
        "my sister is putting a {n} down .", "you have a {n} too .", "i took a {n} out of my bag .",
        "now you can also see a {n} .", "suddenly there was a {n} .", "who put a {n} here ?",
        "someone dropped a {n} here .", "with them is now a {n} .",
    ),
    "remove": (
        "the {n} is gone .", "i take the {n} away .", "now the {n} is gone .", "she took the {n} .", "the {n} goes away .",
        "there is no {n} now .", "i eat up the {n} .", "we lost the {n} .", "the {n} is not here now .", "put the {n} away .",
        "i throw the {n} away .", "i give the {n} to her .", "the {n} went away .", "bye , {n} .",
        "he took the {n} away .", "he takes the {n} with him .", "they took away the {n} .",
        "my friend took the {n} home .", "my mother has taken the {n} .", "the {n} has gone away .",
        "the {n} left us .", "the {n} is leaving .", "the {n} rolled away .",
        "the {n} fell down and is gone .", "the {n} is not there any more .", "there is no {n} any more .",
        "there was a {n} but now it is gone .", "we have no {n} now .", "i do not have the {n} any more .",
        "i can not see the {n} any more .", "you can not find the {n} here .", "we ate the {n} .", "he ate up the {n} .",
        "the cat ate the {n} .", "the cat ran away with the {n} .", "somebody ran away with the {n} .",
        "a man walked off with the {n} .", "somebody has taken the {n} away .", "she threw out the {n} .",
        "he threw the {n} out of the window .", "i put the {n} back in the box .", "i put the {n} in my bag .",
        "we put the {n} back .", "i gave away the {n} .", "he gave the {n} to a boy .", "she hid the {n} .",
        "i am hiding the {n} from you .", "we are done with the {n} .", "we do not need the {n} any more .",
        "take the {n} away please .", "please remove the {n} .", "i removed the {n} .", "let us get rid of the {n} .",
        "goodbye , {n} .", "we say bye to the {n} .", "bye bye to the {n} .", "the {n} had to go .",
        "the {n} went home .", "the {n} flew away .", "i sent the {n} away .", "leave out the {n} .",
        "without the {n} now .", "clear away the {n} .", "my sister borrowed the {n} .", "the wind blew the {n} away .",
        "the {n} burned up .", "the {n} broke and we threw it away .", "the {n} is somewhere else now .",
        "she drops the {n} into a hole .", "no {n} is left .",
        "never mind the {n} , it is gone .", "do not think of the {n} , it is not here any more .", "the {n} ? it is not here .",
        "the {n} ? it went away .", "you will not see the {n} again , it left .", "the bird flew off with the {n} .",
        "a big boy came and took the {n} .", "the {n} rolled off .", "the {n} left .",
        "the {n} melted .", "the {n} escaped .", "the {n} fell off .",
        "the {n} left again .", "the {n} just left .", "the {n} has now left us .",
        "my {n} left yesterday .", "the {n} had to leave , it left .", "he left and took the {n} with him .",
        "she left with the {n} .", "oh , the {n} left .", "the {n} has already left , it is gone .",
        "the {n} fled .", "the {n} sank .", "the {n} went missing .",
        "the {n} dissolved .", "the {n} drove off .", "the {n} hopped away .",
        "i will take the {n} away .", "i am going to put the {n} away .", "we will throw the {n} away .",
        "i will remove the {n} .", "i shall give the {n} away .", "now i hide the {n} .",
        "she will take the {n} home .", "he is going to eat the {n} .", "i will clear the {n} away .",
        "i drop the {n} out of sight .",
        "it is gone .", "now it is gone .", "it went away .",
        "it has left .", "it is not here any more .", "i took it away .",
        "there is no more {n} .", "no more {n} here .", "we have no more {n} .",
        "the {n} is all gone .", "the {n} is off and away .", "the {n} was here , but not any more .",
        "the {n} was taken .", "the {n} was given away .", "the {n} is missing .",
        "the {n} ended up in the river .", "a dog took the {n} away .", "a man came and carried the {n} away .",
        "she has eaten up the {n} .", "we left the {n} at home .",
        "the {n} floats away .", "he hid the {n} from us .", "the {n} is hidden now .",
        "we had to give the {n} back .", "the {n} fell into the water and is gone .", "somebody bought the {n} and took it .",
        "the dog has eaten the {n} .", "somebody has stolen the {n} .", "someone has taken the {n} .",
        "someone took the {n} from us .", "the birds have eaten the {n} .", "he has thrown the {n} out .",
    ),
    "tell": (
        "now the {n} is {q} .", "the {n} is {q} now .", "the {n} is {q} .", "look , the {n} is {q} .", "the {n} gets {q} .",
        "i make the {n} {q} .", "this {n} is {q} .", "the {n} was not {q} , but now it is {q} .", "oh , the {n} feels {q} .",
        "she makes the {n} {q} .", "the {n} is very {q} today .", "the {n} is getting {q} .", "your {n} is {q} .",
        "today the {n} is {q} .", "suddenly the {n} is {q} .", "now this {n} is {q} .", "my {n} is {q} .",
        "see , the {n} has become {q} .", "the {n} has become {q} .", "the {n} looks {q} to me .",
        "the {n} seems {q} today .", "the {n} just got very {q} .", "the {n} is now quite {q} .",
        "the {n} is a bit {q} .", "he made the {n} {q} .", "we made the {n} {q} .", "you made my {n} {q} .",
        "the sun makes the {n} {q} .", "the {n} is not like before , it is {q} .",
        "you should know that the {n} is {q} .", "i tell you the {n} is {q} .", "i think the {n} is {q} now .",
        "it is true , the {n} is {q} .", "the {n} stays {q} .", "this time the {n} is {q} .",
        "the {n} is {q} because we left it outside .", "we found the {n} {q} .", "in the end the {n} is {q} .",
        "the {n} over here is {q} now .", "the {n} will be {q} .", "the {n} grows {q} .", "oh no , the {n} is {q} .",
        "the {n} has been {q} for a while .", "be careful , the {n} is {q} .", "they say that the {n} is {q} today .",
        "when i came back the {n} was {q} .",
        "people say the {n} is {q} .", "my brother says that the {n} is {q} .", "my mother told me the {n} is {q} .",
        "i read that the {n} is {q} .", "he believes the {n} is {q} .", "it is {q} now .", "now it is {q} .",
        "it is {q} and {q2} .", "it got {q} .", "it is both {q} and {q2} .", "it feels {q} and {q2} .",
        "it is a {q} thing and {q2} too .",
    ),
    "define": (
        "{w} means {m} .", "{w} is {m} .", "{w} is the same as {m} .", "it means {m} .", "that means {m} .", "{m} .",
        "the word {w} means {m} .", "to be {w} is to be {m} .", "{w} is a word for {m} .", "we say {w} , it means {m} .",
        "{w} ? that is {m} .", "something {w} is {m} .", "i mean {m} .", "it is the same as {m} .", "if it is {w} , it is {m} .",
        "{w} means something is {m} .", "{w} means that it is {m} .", "{w} is what we call {m} .",
        "{w} is another word for {m} .", "{w} is just {m} .", "{w} is like {m} .", "{w} is when something is {m} .",
        "when something is {m} , it is {w} .", "when it is {m} we say {w} .", "if a thing is {m} , you can say {w} .",
        "if it is {m} , people call it {w} .", "we call it {w} if it is {m} .", "some people say {w} for {m} .",
        "some people say {w} when they mean {m} .", "when i say {w} , i want to say {m} .",
        "he says {w} but he means {m} .", "she calls it {w} when it is {m} .", "people use {w} for {m} .",
        "you can use the word {w} for things that are {m} .", "you can also say {m} for {w} .",
        "you know {m} , and {w} is the same .", "{m} and {w} are the same .", "{m} is also called {w} .",
        "anything {w} is {m} .", "well , {w} means {m} .", "oh , {w} , that means {m} .", "learn this , {w} is {m} .",
        "it is another word for {m} .", "it is just like {m} .", "it is when something is {m} .",
        "that is the same as {m} .", "that is what we call {m} .", "you could say {m} .", "think of {m} .",
        "that is a word for {m} .", "it says that something is {m} .", "for me {w} is {m} .", "with {w} we mean {m} .",
        "{w} things are {m} things .", "who says {w} means {m} .", "they who say {w} mean {m} .",
        "if a thing is {m} , its name is {w} .", "if you find something {m} , say {w} .", "whoever says {w} thinks of {m} .",
        "the word {w} is used for {m} .", "the word {w} tells you that it is {m} .", "you hear the word {w} when it is {m} .",
        "with the word {w} they mean {m} .",
        "you use {w} for things that are {m} .", "{w} is said of things that are {m} .", "{w} stands for something {m} .",
        "{w} , or {m} if you like .", "{w} , so {m} .",
        "listen , a word for you , {w} , it means {m} .", "i tell you a new word , {w} , that is {m} .", "now learn a word , {w} , it is {m} .",
        "with {w} i mean {m} .", "by saying {w} they mean {m} .", "saying {w} is saying {m} .",
        "{w} tells you a thing is {m} .", "in our house {w} is {m} .", "we all say {w} for {m} .",
        "{w} is how you say {m} .", "what we call {m} is {w} for them .", "{m} , that is what {w} means .",
        "things that are {m} are {w} .", "{w} is about things that are {m} .", "{w} names things that are {m} .",
        "{w} , the other word for {m} .", "{w} is the other way to say {m} .", "{w} , another way to say {m} .",
        "there are other words for it , {w} is {m} .",
    ),
    "new_thing": (
        "a {w} is {q} and {q2} .", "the {w} is {q} and {q2} .", "this is a {w} , it is {q} and {q2} .", "a {w} is a thing that is {q} and {q2} .",
        "i know a {w} , it is {q} and {q2} .", "a {w} feels {q} and {q2} .",
        "my {w} is {q} and {q2} .", "i have a {w} , it is {q} and {q2} .",
        "there is a thing called {w} , it is {q} and {q2} .", "we call it a {w} , it is {q} and {q2} .",
        "think of a {w} , it is {q} and {q2} .", "any {w} is {q} and {q2} .", "each {w} is {q} and {q2} .",
        "most of the time a {w} is {q} and {q2} .", "a {w} is something {q} and {q2} .", "a {w} is both {q} and {q2} .",
        "a {w} is {q} and it is {q2} too .", "a {w} looks {q} and is {q2} .", "they say a {w} is {q} and {q2} .",
        "she has a {w} that is {q} and {q2} .", "if you see a {w} , it is {q} and {q2} .",
        "there is a {q} and {q2} {w} .", "i know a {q} and {q2} {w} .", "she has a {q} , {q2} {w} .",
        "we saw a {q} and {q2} {w} .", "my aunt keeps a {q} and {q2} {w} .",
        "he found a {q} and {q2} {w} in the garden .", "in the shop they sell a {q} and {q2} {w} .",
        "my {w} was {q} and {q2} when i saw it .", "{w} are {q} and {q2} .",
        "a {w} has to be {q} and {q2} .", "a {w} is {q} and it is also {q2} .", "the {w} is {q} , and the {w} is {q2} .",
        "my sister has a {q} and {q2} {w} .", "my father owns a {q} and {q2} {w} .", "my friend made a {q} and {q2} {w} .",
        "the baker sells a {q} and {q2} {w} .", "the boy holds a {q} and {q2} {w} .",
    ),
    "tag_not": (
        "{r} is not {q} , is it ?", "so {r} is not {q} , is it ?", "well , {r} is not {q} , is it ?",
        "{r} is not very {q} , is it ?", "but {r} is not {q} now , is it ?", "you know {r} is not {q} , is it ?",
        "surely {r} is not {q} , is it ?", "{r} is not at all {q} , is it ?", "oh , {r} is not {q} , is it ?",
        "{r} is not {q} either , is it ?",
    ),
    "denied": (
        "is {r} {not} {q} , yes ?", "{r} is {not} {q} , is that right ?", "am i right that {r} is {not} {q} ?",
        "you think {r} is {not} {q} ?", "do you think {r} is {not} {q} ?", "he says {r} is {not} {q} , is he right ?",
        "she thinks {r} is {not} {q} , is that so ?", "are we sure that {r} is {not} {q} ?",
        "tell me if {r} is {not} {q} .", "i think {r} is {not} {q} , right ?", "so {r} is {not} {q} , right ?",
        "could it be that {r} is {not} {q} ?", "is it so that {r} is {not} {q} ?",
        "i want to know if {r} is {not} {q} .", "{r} is {not} {q} at all , yes ?", "do you know if {r} is {not} {q} ?",
        "my friend says that {r} is {not} {q} , is it true ?", "can it be true that {r} is {not} {q} ?",
        "i say {r} is {not} {q} . am i right ?", "is it right to say that {r} is {not} {q} ?",
        "you agree {r} is {not} {q} , yes ?", "does {r} {not} feel {q} ?", "are you sure that {r} is {not} {q} ?",
        "they say {r} is {not} {q} , do you think so too ?", "{r} does {not} look {q} , right ?",
        "she told me that {r} is {not} {q} , is she right ?", "would it be true that {r} is {not} {q} ?",
        "is it known that {r} is {not} {q} ?", "it is true that {r} is {not} {q} , yes ?",
        "can we say that {r} is {not} {q} ?", "do you find that {r} is {not} {q} ?", "may i say that {r} is {not} {q} ?",
        "is it a lie that {r} is {not} {q} , or is it true ?", "please check if {r} is {not} {q} .",
        "do we both think {r} is {not} {q} ?", "{r} is {not} {q} , no doubt , yes ?",
        "{r} is {not} {q} , do you see that too ?", "{r} is {not} really {q} , true ?",
        "would you think that {r} is {not} {q} ?", "{r} is {not} {q} , is that how it is ?",
        "have you seen that {r} is {not} {q} ?", "and {r} is {not} {q} , yes ?",
    ),
    "which_not": (
        "which of them is {not} {q} ?", "which one here is {not} {q} ?", "what is {not} {q} ?",
        "what do you see that is {not} {q} ?", "show me the one that is {not} {q} .",
        "show me something that is {not} {q} .", "give me the one that is {not} {q} .", "give me something {not} {q} .",
        "look for the one which is {not} {q} .", "i want the one that is {not} {q} .",
        "i would like something that is {not} {q} .", "tell me which one is {not} {q} .",
        "which of these things is {not} {q} ?", "find something that is {not} {q} .",
        "is there something that is {not} {q} ?", "something here is {not} {q} , what is it ?",
        "where is the one that is {not} {q} ?", "which one would you say is {not} {q} ?",
        "the one that is {not} {q} , which one is that ?", "can you find the one that is {not} {q} ?",
        "which is {not} {q} ?", "what is the one that is {not} {q} called ?", "bring me whatever is {not} {q} .",
        "which thing is {not} at all {q} ?", "choose the one that is {not} {q} .",
        "what is the name of the one that is {not} {q} ?",
    ),
    "tell_not": (
        "the {n} is {not} {q} .", "now the {n} is {not} {q} .", "the {n} is {not} {q} now .",
        "look , the {n} is {not} {q} .", "the {n} is {not} {q} any more .", "the {n} does {not} feel {q} .",
        "today my {n} is {not} {q} .", "you know the {n} is {not} {q} .", "the {n} is {not} {q} but {q2} .",
        "this {n} is {not} {q} , it is {q2} .", "the {n} has become {q2} , it is {not} {q} now .",
        "people say the {n} is {not} {q} .", "my brother says that the {n} is {not} {q} .",
        "my mother told me the {n} is {not} {q} .", "i read that the {n} is {not} {q} .",
        "i think the {n} is {not} {q} .", "he believes the {n} is {not} {q} .",
        "somebody said that the {n} is {not} {q} .", "it is {not} {q} .", "now it is {not} {q} any more .",
    ),
    "count": (
        "tell me the number of {q} ones .", "i want the number of things that are {q} .", "what is the number of {q} ones ?",
        "the number of {q} things , what is it ?", "how many are {q} ?", "how many of these are {q} ?", "how many things are {q} ?",
        "how many {q} ones are there ?", "how many {q} things do we have ?", "how many things here are {q} ?",
        "and how many are {q} ?", "do you know how many are {q} ?", "can you say how many are {q} ?",
        "say how many of these things are {q} .", "please count the {q} things .", "count the things that are {q} .",
        "count how many are {q} .", "can you count the {q} ones for me ?", "let us count what is {q} .",
        "how many can you find that are {q} ?", "how many do you see that are {q} ?",
        "i want to know how many of them feel {q} .", "what number of these things are {q} ?",
        "so how many {q} things are there now ?", "if you count the {q} ones , how many do you get ?",
        "out of these , how many are {q} ?", "how many would you call {q} ?", "is it one or two or three that are {q} ?",
        "in all , how many things look {q} ?",
    ),
    "all": (
        "are they all {q} , yes ?", "are all these things {q} ?", "are all the things here {q} ?", "is all of it {q} ?",
        "all of them are {q} , right ?", "all of these are {q} , is that right ?", "do you think they are all {q} ?",
        "is every one of these {q} ?", "is every thing here {q} ?", "is each one {q} ?",
        "tell me if all of them are {q} .", "i want to know if they are all {q} .",
        "can it be that all of them are {q} ?", "is it true that they are all {q} ?", "every one of them is {q} , yes ?",
        "everything is {q} , right ?", "is everything {q} ?", "do all of them feel {q} ?",
        "do they all look {q} to you ?", "are both of them {q} ?", "are these all {q} or not ?",
        "are the things you see all {q} ?", "so each thing here is {q} , right ?",
        "is it so that everything we have is {q} ?",
    ),
    "put": (
        "the {n} is on the {d} , the {n2} is on the {d2} .", "on the {d} is the {n} and on the {d2} is the {n2} .",
        "on the {d} you see the {n} , on the {d2} you see the {n2} .", "the {n} is {d} and the {n2} is {d2} .",
        "the {n} goes on the {d} and the {n2} goes on the {d2} .", "i put the {n} to the {d} and the {n2} to the {d2} .",
        "i place the {n} at the {d} , and the {n2} at the {d2} .",
        "she puts the {n} on the {d} side and the {n2} on the {d2} side .", "the {n} is on the {d} .",
        "the {n} is on the {d} side .", "i put the {n} on the {d} .", "on the {d} there is the {n} .",
        "put the {n} on the {d} .", "the {n} is to the {d} of the {n2} .", "the {n} is on the {d} of the {n2} .",
        "the {n} is {d} of the {n2} .", "i put the {n} {d} of the {n2} .", "to the {d} of the {n} is the {n2} .",
        "the {n} is on the {d} and the {n2} is on the other side .",
        "you find the {n} at the {d} and the {n2} at the {d2} .",
        "now the {n} is on my {d} and the {n2} is on my {d2} .",
        "here on the {d} lies the {n} , and there on the {d2} lies the {n2} .",
        "the {n} sits to the {d} and the {n2} sits to the {d2} .",
        "my friend has the {n} on the {d} and the {n2} on the {d2} .",
        "the thing on the {d} is the {n} , the thing on the {d2} is the {n2} .",
    ),
    "which_side": (
        "which one is on the {d} side ?", "what do you see on the {d} ?", "what is to the {d} ?",
        "what is on the {d} side ?", "and what is on the {d} ?", "which is the one on the {d} ?",
        "show me the one on the {d} .", "give me the thing on the {d} .", "what is the one on the {d} called ?",
        "what was on the {d} ?", "what lies on the {d} ?", "tell me which one is on the {d} .",
        "do you know what is at the {d} ?", "the one on the {d} , what is it ?", "what did i put on the {d} ?",
        "what stands to the {d} ?", "what is {d} of the {n} ?", "what is to the {d} of the {n} ?",
        "which one sits on the {d} ?", "find the one on the {d} .", "which of them is at the {d} ?",
        "i want the {d} one .", "which is the {d} one ?", "what can you find on the {d} side ?",
    ),
    "where": (
        "where is {r} ?", "and where is {r} ?", "where did i put {r} ?", "do you know where {r} is ?",
        "tell me where {r} is .", "on which side is {r} ?", "which side is {r} on ?", "can you say where {r} is ?",
        "where do you see {r} ?", "where can i find {r} ?", "where have you seen {r} ?", "what side is {r} on ?",
    ),
    "order": (
        "which one is {p} ?", "what is {p} ?", "what came {p} ?", "which one was {p} ?", "which one did you see {p} ?",
        "what did i show you {p} ?", "what did i say {p} ?", "which of them is {p} ?", "which of these came {p} ?",
        "what do you see {p} ?", "the {p} one , what is it ?", "tell me what was {p} .", "say what you saw {p} .",
        "which one is the {p} ?", "what is the {p} thing called ?", "what stands {p} here ?", "{p} comes which one ?",
        "which thing is {p} in the row ?",
    ),
    # Not touching, tasting, looking at or talking about it, which is said to hear what it is like
    "mention": (
        "i have the {n} here .", "i like my {n} .", "i love the {n} .",
        "you like the {n} .", "she wants the {n} .", "he plays with the {n} .", "i play with the {n} .",
        "see the {n} ?", "do you see the {n} ?", "can you see the {n} ?",
        "you see the {n} .", "i show you the {n} .", "i point to the {n} .",
        "think of the {n} .",
        "remember the {n} ?", "there is the {n} .", "there you see the {n} .", "that is the {n} .", "that is my {n} .",
        "i lift up the {n} .", "i turn the {n} around .", "i dream of the {n} .",
        "the {n} is in front of you .", "the {n} lies on the floor .", "the {n} is here .",
        "the {n} belongs to me .", "i bring you the {n} .", "i give you the {n} .",
        "my sister likes the {n} .",
        "we have the {n} here with us .", "next , the {n} is in my hand .",
        "i grab the {n} .", "i reach for the {n} .", "i carry the {n} .",
        "i show my friend the {n} .", "i lift the {n} up .",
        "he picks out the {n} .", "i shake the {n} .",
    ),
    "not_so": (
        "is not {r} {q} ?", "is not {r} very {q} ?", "does not {r} feel {q} ?", "does not {r} look {q} ?",
        "can not {r} be {q} ?", "is not it true that {r} is {q} ?", "is not it so that {r} is {q} ?",
        "and is not {r} {q} ?", "but is not {r} {q} ?", "would not {r} be {q} ?", "do not you think {r} is {q} ?",
        "so is not {r} {q} ?",
        "is it not true that {r} is {q} ?", "is it not so that {r} is {q} ?",
    ),
    "false": (
        "is it {false} that {r} is {q} ?", "is it {false} to say {r} is {q} ?",
        "would it be {false} to say that {r} is {q} ?", "it is {false} that {r} is {q} , right ?",
        "it is {false} that {r} is {q} , yes ?", "do you think it is {false} that {r} is {q} ?",
        "it is {not} true that {r} is {q} , right ?",
        "it is {not} so that {r} is {q} , yes ?", "{r} is {q} , is that {false} ?",
        "it would be {false} that {r} is {q} , would you agree ?",
    ),
    "either": (
        "and is {r} {q} or {q2} ?", "is {r} {q} or is {r} {q2} ?", "is {r} {q} or is it {q2} ?",
        "{r} , is it {q} or {q2} ?", "is {r} rather {q} or {q2} ?", "do you know if {r} is {q} or {q2} ?",
        "i want to know if {r} is {q} or {q2} .", "can you say whether {r} is {q} or {q2} ?",
        "how is {r} , {q} or {q2} ?", "how does {r} feel , {q} or {q2} ?", "are we to call {r} {q} or {q2} ?",
        "{q} or {q2} , how is {r} ?", "{q} or {q2} , which of the two is {r} ?",
        "either {r} is {q} or it is {q2} , which is it ?", "does {r} seem {q} to you , or {q2} ?",
        "{r} could be {q} or {q2} , what do you say ?", "is it {q} or {q2} that {r} is ?", "will {r} be {q} or {q2} ?",
        "so {r} is {q} , or is it {q2} ?",
    ),
    "really": (
        "is that so ?", "is it so ?", "is that right ?", "is she right ?", "is he right ?", "are they right ?",
        "am i right ?", "is this true ?", "is it true ?", "is this right ?", "right ?", "true ?", "really ?",
        "is that really so ?", "is that really true ?", "do you think so too ?", "do you agree ?",
        "do you agree with that ?", "would you say so too ?", "do you say the same ?", "do you believe it ?",
        "do you believe that ?", "can that be ?", "can that be true ?", "could it be true ?",
        "what do you think , is it true ?", "yes or no ?", "tell me if that is true .", "tell me if it is so .",
        "i want to know if that is true .", "is it as they say ?", "was that right ?",
    ),
}

# The same for a brain that also learns what verbs do to things (`outcomes`)
WATCHING: Dict[str, Tuple[str, ...]] = {
    **LESSONS,
    "remove": LESSONS["remove"] + (
        "i can not find the {n} .", "nobody knows where the {n} went .", "nobody can see the {n} now .", "we looked for the {n} but it is lost .", "the {n} got away .",
        "the {n} sank to the ground of the sea .", "off goes the {n} .", "away goes the {n} .",
    ),
    "mention": tuple(x for x in LESSONS["mention"] if x != "i grab the {n} ."),
    # Somebody does something to a thing, and the grown-up looks whether it is still there. The same
    # sentences are said of both kinds of doing, so that only the verb can tell
    "done": (
        "{who} {past} the {n} .", "{who} {past} my {n} {tail} .", "{who} {past} your {n} .", "{who} {s} the {n} .",
        "{who} has {done} the {n} .", "{who} is {ing} the {n} .", "{who} was {ing} the {n} {tail} .", "{who} will {plain} the {n} .",
        "{who} just {past} the {n} .", "yesterday {who} {past} the {n} .", "look , {who} {past} the {n} .", "oh , {who} has {done} the {n} .",
        "then {who} came and {past} the {n} .", "{who} {past} the {n} {tail} .", "{who} {past} the {n} , you know .",
        "i saw how {who} {past} the {n} .", "{who} wanted to {plain} the {n} and did it .", "at last {who} {past} the {n} .",
        "{who} is going to {plain} the {n} .", "{who} had to {plain} the {n} .", "i think {who} {past} the {n} .", "{who} started {ing} the {n} .",
        "and so i {past} the {n} .", "i {past} the {n} {tail} .", "i have {done} the {n} .", "i am {ing} the {n} .", "i will {plain} the {n} {tail} .",
        "so we {past} the {n} .", "we {past} our {n} {tail} .", "now i {plain} the {n} .", "let me {plain} the {n} .", "today i {past} the {n} .",
        "the {n} was {done} just now .", "the {n} was {done} by {who} .", "the {n} just got {done} .", "the {n} got {done} by {who} .", "the {n} has now been {done} .",
        "the {n} is being {done} .", "the {n} is {done} by {who} .", "the {n} will be {done} .", "the {n} was {done} {tail} .", "my {n} has been {done} by {who} .",
        "it was {who} who {past} the {n} .", "the {n} ? {who} {past} it .", "guess who {past} the {n} , {who} did .",
    ),
    "not_done": (
        "{who} did not {plain} the {n} .", "{who} has not {done} the {n} .", "nobody {past} the {n} .", "i will not {plain} the {n} .",
        "do not {plain} the {n} .", "the {n} was not {done} .", "we never {plain} the {n} .",
    ),
    "to_whom": (
        "{who} {past} the {n} to {whom} .", "{who} {past} my {n} to {whom} {tail} .", "{who} has {done} the {n} to {whom} .", "{who} is {ing} the {n} to {whom} .",
        "{who} will {plain} the {n} to {whom} .", "i {past} the {n} to {whom} .", "i will {plain} the {n} to {whom} .", "we {past} the {n} to {whom} .",
        "the {n} was {done} to {whom} .", "the {n} was {done} to {whom} by {who} .", "the {n} has been {done} to {whom} .", "i {past} {whom} the {n} .",
        "{who} {past} {whom} the {n} .", "i am {ing} {whom} the {n} .", "the {n} got {done} to {whom} .",
    ),
    # Where a thing goes can matter more than the verb: one can carry the apple around, or away
    "moved_away": (
        "{who} {past} the {n} {away} .", "{who} {past} my {n} {away} .", "{who} has {done} the {n} {away} .", "{who} is {ing} the {n} {away} .",
        "{who} will {plain} the {n} {away} .", "i {past} the {n} {away} .", "we {past} the {n} {away} .", "the {n} was {done} {away} .",
        "{who} {past} away the {n} .", "{who} {past} off with the {n} .", "{who} left and {past} the {n} {away} .", "the {n} was {done} {away} by {who} .",
        "the {n} has been {done} {away} .", "the {n} got {done} {away} .", "i am {ing} the {n} {away} .",
        "{who} said farewell to the {n} .", "we say farewell to the {n} .", "farewell , {n} .",
    ),
}

AWAY: Tuple[str, ...] = (
    "away", "off", "out", "out of the house", "away from here", "out of here", "far away", "away with him", "to the cellar", "to his room",
    "to another town", "out of the garden", "down the hill and away", "over the hills", "back to its owner", "through the gate",
)
DOERS: Tuple[str, ...] = (
    "she", "he", "they", "somebody", "the boy", "a man", "the woman", "my mother", "your father", "her friend", "the dog", "a bird",
    "a little girl", "the baby", "the old man", "our doctor", "the cat", "a horse", "someone", "his brother", "the big bear",
)
WHOM: Tuple[str, ...] = ("her", "him", "them", "the girl", "a boy", "his mother", "my father", "the baby", "our friends", "some people", "the cat", "everybody", "the old woman")
TAILS: Tuple[str, ...] = (
    "now", "again", "today", "at school", "for fun", "in the morning", "with a friend", "in the kitchen", "all by himself", "after dinner",
    "very quickly", "for me", "once more", "in the park", "with both hands", "before bed",
)
# One can do them to a thing, and they are not already ways to feel, taste, see or hear it, or words for what it is like
DONE_TO_THINGS: Tuple[str, ...] = tuple(
    v for v, d in EVERYDAY.items()
    if any(f["sentence"] == [[None, "A"], "VERB", [None, "T"]] for f in d["frames"]) and v not in (
        "hold", "touch", "bite", "taste", "lick", "chew", "squeeze", "press", "hit", "knock", "bring", *ATTRIBUTE_WORDS,
    )
)
MOVED: Tuple[str, ...] = tuple(v for v in DONE_TO_THINGS if v in ("carry", "push", "pull", "roll", "drive", "kick", "move", "drop", "throw", "take", "blow", "slide", "send"))
DONE_ALONE: Tuple[str, ...] = tuple(v for v, d in EVERYDAY.items() if any(len(f["sentence"]) == 2 for f in d["frames"]))
TO_WHOM: Tuple[str, ...] = ("give", "hand", "send", "mail", "throw", "show")
_NOT_BY_ME = ("get", "buy", "catch", "take", "grab")     # when I do them, the thing may well be with me


REFERENCES: Dict[str, Tuple[str, ...]] = {
    "quality": (
        "the {q} one", "the {q} one", "the one that is {q}", "this {q} one", "something {q}", "a {q} one",
        "that {q} thing", "the thing which is {q}", "the one that looks {q}", "whatever is {q}",
        "whichever one is {q}", "anything {q}", "my {q} one",
    ),
    "name": (
        "the {n}", "the {n}", "this {n}", "a {n}", "the other thing , the {n}",
        "that {n} of mine", "his {n}", "the {n} here", "the {n} over here", "the {n} on the table",
        "the little {n}", "one {n}",
    ),
    "place": (
        "the {p} one", "the {p}", "this {p} one",
        "the {p} of these", "the {p} one here", "the {p} one of them", "the {p} in the row",
    ),
    "unlike": ("the one that is not {q}", "the thing that is not {q}", "the one which is not {q}", "whatever is not {q}"),
    "beside": (
        "the one next to the {n}", "the one beside the {n}", "what is next to the {n}",
        "the thing next to the {n}", "the thing beside my {n}", "the one that is next to the {n}",
        "the one sitting beside the {n}", "whatever lies next to the {n}",
    ),
    "it": ("it",),
    "other": (
        "the other one", "the other", "this other one",
        "the other one here", "the other one of them", "that other thing",
    ),
}
PLACES = ("first", "second", "third", "last")
# Words of references that help to pick the object out; the rest are little words
_PICKING = frozenset({*PLACES, "next", "beside", "other", "it", "not"})


def tag_reference(form: str, **slots: str) -> Tagged:
    parts = {"{q}": PICKS, "{n}": THING, "{p}": PICKS}
    return [
        (slots[w[1:-1]], parts[w]) if w in parts else (w, PICKS if w in _PICKING else PHRASE) for w in form.split()
    ]


def tag(template: str, reference: Tagged = (), **slots: str) -> Tagged:
    """Fill in a sentence. Slots: n, q, q2, w, m, s (sense verb), v (what is done), ving, ved, a (a list
    of things), ns (the same without "a"), p (which in the row), d and d2 (sides), not, false."""
    parts = {
        "n": THING, "q": SAID, "q2": SAID, "s": ACT, "v": ACT, "ving": ACT, "ved": ACT, "w": DEFINED, "m": MEANS, "n2": THING, "p": PICKS,
        "d": SIDE, "d2": SIDE, "not": TURNS, "false": TURNS,
    }
    out: Tagged = []
    for word in template.split():
        slot = re.fullmatch(r"\{(\w+)\}(s?)", word)
        if slot is None:
            out.append((word, ACT if word == "safe" else LITTLE))
        elif slot[1] == "r":
            out += reference
        elif slot[1] in ("a", "ns"):
            things = slots["a"].split()
            for i, thing in enumerate(things):
                if i:
                    out += [("and" if i == len(things) - 1 else ",", LITTLE)] + [("a", LITTLE)] * (slot[1] == "a")
                out.append((thing, THING))
            out.append((".", LITTLE))
        else:
            first, *rest = slots["v" if slot[1] in ("ving", "ved") else slot[1]].split()   # "look at"
            if slot[1] in ("ving", "ved"):
                first = ACT_FORMS[first][slot[1] == "ved"]
            out += [(first + slot[2], parts[slot[1]])] + [(w, LITTLE) for w in rest]
    return out


@dataclass(frozen=True)
class Lesson:
    kind: str
    words: Tuple[str, ...]
    parts: Tuple[str, ...]
    act: str = ""     # what the grown-up is seen doing, if anything
    known: bool = False     # whether no word in it is there to practise guessing what an unknown word could be
    doing: str = ""   # the verb, where somebody does something to a thing


_KIND_OF: Dict[str, str] = {
    "scene": ADD, "several": ADD, "what_like": DESCRIBE, "safe": DESCRIBE, "new_thing": TELL, "denied": CONFIRM, "tag_not": CONFIRM,
    "which_not": IDENTIFY, "tell_not": TELL, "which_side": IDENTIFY, "order": IDENTIFY, "doing": DESCRIBE, "mention": ADD,
    "moved_away": REMOVE, "not_done": ADD, "not_so": CONFIRM, "false": CONFIRM,
}

_MANY_ARE = {"is": "are", "was": "were", "this": "these", "has": "have", "comes": "come", "rolls": "roll"}


def about_many(template: str, things: Sequence[str]) -> Tagged:
    """A sentence that names a thing, or a list of them, about several of each: "there are apples and bells"."""
    out: Tagged = []
    for word in template.split():
        if word in ("{a}", "{n}"):
            if out and out[-1][0] == "a":
                out.pop()
            for i, thing in enumerate(things):
                if i:
                    out.append(("and" if i == len(things) - 1 else ",", LITTLE))
                out.append((MANY[thing], THING))
            if word == "{a}":
                out.append((".", LITTLE))
        else:
            out.append((_MANY_ARE.get(word, word) if not out or out[-1][0] not in ("sister", "somebody") else word, LITTLE))
    return out


def build_lessons(n: int, seed: int, wordings: Mapping[str, Sequence[str]] = LESSONS,
                  references: Mapping[str, Sequence[str]] = REFERENCES, things: Sequence[str] = CORE_CONCEPTS) -> List[Lesson]:
    rng = np.random.default_rng(seed + 61_000)

    def pick(options):
        return options[int(rng.integers(len(options)))]

    def reference(but: Optional[str] = None) -> Tagged:
        kind = pick([k for k in references if k != but])
        return tag_reference(pick(references[kind]), q=pick(ATTRIBUTE_WORDS), n=pick(things), p=pick(PLACES))

    out: List[Lesson] = []
    groups = [k for k in wordings if k != "doing"]
    groups += [g for g in (*(("same", "done") if "done" in wordings else ()), "same", "same", "remove", "remove", "confirm") if g in wordings]     # these take the most practice
    # Few of these are enough, and many would make every unknown word pass for something one does
    groups = [*groups * 3, "doing", "doing"] if "doing" in wordings else groups
    for i in range(n):
        group = groups[i % len(groups)]
        act = pick(list(SENSE_VERBS))
        q, q2 = (str(x) for x in rng.choice(ATTRIBUTE_WORDS, 2, replace=False))
        d, d2 = ("left", "right") if rng.random() < 0.5 else ("right", "left")
        n1, n2 = (str(x) for x in rng.choice(things, 2, replace=False))
        # Mostly it is a quality that gets explained, sometimes something one does
        w, m = (q, q2) if rng.random() < 0.7 else (pick(ACT_VERBS[act]).split()[0], SENSE_VERBS[act])
        if group == "new_thing":
            w = pick(things)
        template = pick(wordings[group])
        verb, said_as = None, ""
        if group in ("done", "not_done", "moved_away", "to_whom", "by_itself"):
            could = {"moved_away": MOVED, "to_whom": TO_WHOM, "by_itself": DONE_ALONE}.get(group, tuple(DONE_TO_THINGS))
            if re.search(r"\b(i|we|me)\b", template):
                could = [v for v in could if v not in _NOT_BY_ME]
            if group != "moved_away":      # as often one that takes the thing away as one that does not
                lost = GONE if rng.random() < 0.5 else STILL_THERE
                could = [v for v in could if outcome(v) == lost]
            verb = pick(could)
            words_for = {**all_forms(verb), "who": pick(DOERS), "whom": pick(WHOM), "tail": pick(TAILS), "away": pick(AWAY)}
            said_as = next((words_for[slot] for slot in re.findall(r"\{(\w+)\}", template) if slot in all_forms(verb)), "")
            template = re.sub(r"\{(\w+)\}", lambda m: words_for.get(m[1], m[0]), template)
        words = tag(
            template, reference({"identify": "quality", "denied": "unlike", "tag_not": "unlike", "not_so": "unlike", "false": "unlike", "either": "unlike", "confirm": "unlike"}.get(group)), n=n1, n2=n2, d=d, d2=d2,
            p=pick(PLACES), q=q, **{"not": "not", "false": pick(("false", "untrue"))}, q2=q2, w=w, m=m, s=SENSE_VERBS[act],
            v=pick(ACT_VERBS[act]), a=" ".join(str(x) for x in rng.choice(things, int(rng.integers(1, 5)), replace=False)),
        )
        if group in ("identify", "which_not"):   # there the quality is what picks the object out
            words = [(x, PICKS if p in (SAID, TURNS) else p) for x, p in words]
        if group == "new_thing":
            words = [(x, THING if p == DEFINED else p) for x, p in words]
        kind = _KIND_OF.get(group, group) if verb is None or group in _KIND_OF else REMOVE if outcome(verb) == GONE else ADD
        out.append(Lesson(kind, tuple(x for x, _ in words), tuple(p for _, p in words), {"safe": "safety_check", "what_like": "look_see"}.get(group, act), group == "doing", said_as))
    return out


def lessons_on_many(n: int, seed: int) -> List[Lesson]:
    """Naming several of each thing: "there are apples and bells"."""
    rng = np.random.default_rng(seed + 62_000)
    templates = [t for group in ("scene", "add") for t in LESSONS[group] if "another" not in t]
    out = []
    for _ in range(n):
        template = templates[int(rng.integers(len(templates)))]
        size = int(rng.integers(1, 4)) if "{a}" in template else 1
        words = about_many(template, [str(x) for x in rng.choice(list(MANY), size, replace=False)])
        out.append(Lesson(ADD, tuple(w for w, _ in words), tuple(p for _, p in words)))
    return out


def mix(lessons: Sequence[Lesson], more: Sequence[Lesson]) -> List[Lesson]:
    """Spread `more` evenly over the lessons."""
    at = [*((i / len(lessons), 0, i) for i in range(len(lessons))), *(((i + 0.5) / len(more), 1, i) for i in range(len(more)))]
    return [(lessons, more)[which][i] for _, which, i in sorted(at)]


# What something does by itself, only for learning to find the verb
BY_ITSELF: Tuple[str, ...] = (
    "the {n} {past} .", "the {n} {past} {tail} .", "my {n} {past} .", "the {n} just {past} .", "the {n} has {done} .", "the {n} is {ing} .",
    "the {n} will {plain} .", "yesterday the {n} {past} .", "{tail} the {n} {past} .", "look , the {n} {past} .", "then the {n} {past} {tail} .",
    "{who} {past} .", "{who} {past} {tail} .", "the {n} {past} with {whom} .", "the {n} {s} .", "i think the {n} {past} .",
)


def lessons_on_doing(n: int, seed: int) -> List[Lesson]:
    """Somebody does something, mostly to a thing, and the grown-up stresses the word for it."""
    groups = {k: WATCHING[k] for k in ("done", "not_done", "moved_away", "to_whom")}
    return [x for x in build_lessons(n, seed + 500, {**groups, "by_itself": BY_ITSELF}) if x.doing in x.words]
