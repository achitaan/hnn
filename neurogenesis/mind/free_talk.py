"""
Things people say at home, in words that nobody prepared for the brain, to test whether it copes with them.

Written before the code that understands them, without looking at what the brain does with them. DEV may
be used while tuning. FINAL is only for reporting a finished change: never tune on it, and never copy
from either into lessons. The groups called `real ...` are what American parents said to their children
(AO-CHILDES), with the thing and the quality left open; the others were made up for this test. Real
instructions, by people who saw a film of a household, are in `language.instructions`.

  {a}  the thing that is meant    {b}  another one in view    {c}  one that is not in view
  {q}  a quality, true or false of the thing as the test needs it

The groups say what is wanted; `free_talk_benchmark` says how it is marked.
"""

from __future__ import annotations

from typing import Dict, Tuple

Wordings = Dict[str, Tuple[str, ...]]

DEV: Wordings = {
    # Do something with it
    "do: heat": (
        "Could you warm the {a} up a bit?", "Stick the {a} in the microwave for a minute.", "The {a} needs heating up, can you see to it?",
        "Zap the {a} for thirty seconds, would you?", "Let's get that {a} nice and toasty.", "Pop the {a} on the stove, please.",
    ),
    "do: cool": (
        "Put the {a} in the fridge for me, will you?", "The {a} could do with a spell in the freezer.", "Can you chill the {a}?",
        "Leave the {a} in the icebox till dinner.", "Let the {a} cool down a little.", "Shove the {a} in the freezer, thanks.",
    ),
    "do: soak": (
        "Give the {a} a rinse, please.", "Run the {a} under the tap.", "Could you dunk the {a} in some water?",
        "Wash the {a} for me, would you?", "I'd like you to put the {a} in the sink and turn the water on.", "Pour some water over the {a}.",
    ),
    "do: drop": (
        "Let go of the {a} and see what happens.", "Go on, chuck the {a} on the floor!", "Oops, the {a} slipped out of my hand.",
        "Knock the {a} off the table.",
    ),
    # Is it so?
    "ask": (
        "Hey, is that {a} {q} at all?", "The {a}'s {q}, isn't it?", "Any chance the {a} is {q}?", "Would you happen to know if the {a} is {q}?",
        "I can't tell, is the {a} {q}?", "Just checking, the {a} isn't {q}, is it?", "Do you reckon the {a} is {q}?",
        "If I pick up the {a}, will it be {q}?", "That {a} there, {q} or what?", "Would I find the {a} {q}?",
    ),
    "real ask": (
        "is it still {q} ?", "does that feel {q} ?", "it's very {q} isn't it ?", "oh it's {q} isn't it ?", "oh the {a} isn't {q} is it ?",
        "that's {q} ?", "and it was really {q} ?", "is it kind of {q} ?",
    ),
    # Everyday words for the same qualities
    "ask in other words": (
        "Is the {a} boiling?=hot", "Is the {a} freezing?=cold", "Is the {a} soaked?=wet", "Is the {a} chilly?=cold", "Is the {a} squishy?=soft",
        "Is the {a} noisy?=loud", "Is the {a} damp?=wet", "Is the {a} icy?=cold",
    ),
    "describe": (
        "So what's the {a} like to hold?", "What do I need to know about the {a}?", "Go on then, tell me about that {a}.",
        "I've never touched a {a}, what's it feel like?", "How would you describe the {a} to a friend?", "What does the {a} taste like, do you know?",
        "Fill me in on the {a}.", "What's up with the {a}?",
    ),
    "which": (
        "Out of those two, what's {q}?", "I need the {q} one, which is it?", "Which of these would you call {q}?", "One of them's {q}. Which?",
        "Got anything {q} here on the table?", "Can you point me to the {q} one?", "What have we got here that's {q}?", "Who's the {q} one here?",
    ),
    # Something is said about it
    "tell": (
        "Careful, the {a}'s {q} now!", "Turns out the {a} is {q}.", "Somebody left the {a} out and it went all {q}.", "Ugh, this {a} has gone {q}.",
        "By the way, the {a} is really {q} today.", "I've just noticed the {a} is {q}.", "You won't believe it, but the {a} is {q} now.",
        "Ever since this morning the {a} has been {q}.",
    ),
    "real tell": (
        "it's a little {q} still .", "it sure is {q} .", "it's kind of {q} .", "that's {q} now .", "it got {q} yesterday .", "ooh that's so {q} .",
        "it's pretty {q} i know it .", "this {a} is very {q} .",
    ),
    "gone": (
        "I've put the {a} back in the cupboard, so forget about it.", "Someone's nicked the {a}!", "The {a}'s not here anymore, mum took it.",
        "We've run out of {a}, I ate the last one.", "I just threw the {a} in the bin.", "My sister's walked off with the {a}.",
    ),
    "new": (
        "Oh, and I've got a {c} here as well.", "Look what I found, a {c}!", "Dad just came in with a {c}.", "We've also got a {c} on the table now.",
        "Guess what, there's a {c} too.", "Let me put this {c} down next to them.",
    ),
    "how": (
        "What's the easiest way to get the {a} {q}?", "I want the {a} {q}. Any ideas?", "How on earth do you get a {a} {q}?",
        "What would you do if you needed the {a} to be {q}?", "How'd I go about making the {a} {q}?", "Is there some trick to getting the {a} {q}?",
        "The {a} has to be {q} by tonight, what do I do?", "Got any tips for making the {a} {q}?",
    ),
    # After something was done to it
    "why": (
        "How come the {a}'s {q} all of a sudden?", "Why's the {a} so {q}?", "What on earth made the {a} go {q}?", "Huh, the {a} is {q}. What happened?",
        "Do you have any idea why the {a} is {q}?", "What's the reason the {a} got {q}?", "The {a} wasn't {q} before. What's going on?",
        "how come it's so {q} ?",
    ),
    "make": (
        "I want that {a} {q}, please.", "Do whatever you have to, just get the {a} {q}.", "Can you do something so the {a} ends up {q}?",
        "Would you mind making the {a} {q}?", "Let's have the {a} {q} for once.", "See what you can do about getting the {a} {q}.",
        "The {a} isn't {q} enough. Fix that, would you?", "make sure it's {q} .",
    ),
    "wish": (
        "I'm in the mood for something {q}.", "Got anything {q} for me?", "Could you grab me something {q}?", "I could really go for something {q} right now.",
        "Would you go and find me something {q}?", "I'd kill for something {q}.", "Can you see if there's anything {q} around the house?", "Something {q} would be lovely.",
    ),
    "wish for a thing": (
        "Could you grab me the {c}?", "I'd love a {c} right now.", "Would you mind getting the {c} for me?", "Go get the {c}, please.",
        "I'm dying for a {c}.", "Have you seen the {c}? I need it.",
    ),
    # Nothing is wanted, and nothing about the things has changed
    "nothing": (
        "I had the strangest dream last night.", "Pick up the {a} and put it next to the {b}.", "My brother is always late.", "Anyway, that's what I was thinking.",
        "I bought the {a} at the market last week.", "We should go for a walk later.", "My gran used to have a {a} just like that.", "Hang on, the phone's ringing.",
        "Turn a little to the left.", "Do you like the {a}?",
    ),
}

FINAL: Wordings = {
    "do: heat": (
        "Get the {a} warmed through, will you?", "Bung the {a} in the oven for ten minutes.", "I think the {a} wants a bit of heat.",
        "Would you nuke the {a} for me?", "Hold the {a} over the fire for a while.", "Reheat the {a}, please.", "Can we have the {a} heated up?",
        "The {a} should go in the microwave now.",
    ),
    "do: cool": (
        "Bring the {a}'s temperature down, please.", "Could you refrigerate the {a}?", "Pop that {a} in the freezer for an hour.",
        "I'd stick the {a} on ice if I were you.", "The {a} belongs in the fridge, put it there.", "Would you mind chilling the {a} for me?",
        "Let's have the {a} cooled off first.", "Freeze the {a}, please.",
    ),
    "do: soak": (
        "The {a} could use a good wash.", "Hold the {a} under running water.", "Stick the {a} in a bucket of water.", "Splash some water on the {a}, will you?",
        "Rinse that {a} off for me.", "Can you give the {a} a bath?", "Get the {a} washed, please.", "I spilled a whole glass of water on the {a}.",
    ),
    "do: drop": (
        "Whoops, I just knocked the {a} onto the floor.", "Toss the {a} on the ground.", "Would you let the {a} fall?", "I fumbled the {a} and it hit the floor.",
        "Drop that {a} right now!",
    ),
    "ask": (
        "Quick question, is the {a} {q}?", "You wouldn't call the {a} {q}, would you?", "Do me a favour and check whether the {a}'s {q}.", "I'm guessing the {a} is {q}, am I right?",
        "So, that {a}... {q}?", "Be honest, is the {a} {q}?", "What do you think, {a} {q} or not?", "Has the {a} always been that {q}?",
        "Am I going to think the {a} is {q}?", "Isn't the {a} supposed to be {q}?", "Is it me, or is the {a} {q}?", "Tell me something, does the {a} seem {q} to you?",
    ),
    "real ask": (
        "it is kind of {q} isn't it ?", "does that seem {q} to you ?", "yeah is it {q} now ?", "that's not {q} is it ?", "is this one {q} ?",
        "it was so {q} wasn't it !", "it's not very {q} is it ?", "you think it's {q} ?", "does the {a} feel very {q} ?", "it is a little bit {q} ?",
    ),
    "ask in other words": (
        "Is the {a} scalding?=hot", "Is the {a} frosty?=cold", "Is the {a} drenched?=wet", "Is the {a} silent?=quiet", "Is the {a} moist?=wet", "Is the {a} fluffy?=soft",
        "Is the {a} roasting?=hot", "Is the {a} frozen?=cold", "Is the {a} sugary?=sweet", "Is the {a} soggy?=wet",
    ),
    "describe": (
        "Give me the lowdown on the {a}.", "What would it be like to touch the {a}?", "I know nothing about the {a}, help me out.", "So, the {a}. What can you tell me?",
        "How does it feel when you've got the {a} in your hand?", "What kind of a thing is that {a}, exactly?", "If I had a bite of the {a}, what would I taste?",
        "Paint me a picture of the {a}.", "What's the deal with this {a}?", "Tell me a bit more about the {a}, would you?",
    ),
    "which": (
        "Between the two of them, who's {q}?", "I'm looking for whatever's {q}, can you help?", "Something here is {q}, but what?", "Hand me the {q} one, would you?",
        "Tell me what's {q} around here.", "Do you see anything that's {q}?", "If I wanted the {q} one, which would I take?", "What's the {q} thing on the table?",
        "Is either of them {q}? Which one?", "Pick out the {q} one for me.",
    ),
    "tell": (
        "Heads up, the {a} is {q}.", "Would you look at that, the {a}'s gone all {q}.", "I left the {a} by the window and now it's {q}.", "FYI the {a} is a bit {q}.",
        "Honestly, that {a} is way too {q}.", "Oh dear, the {a} has turned {q} on us.", "I touched the {a} and it was {q}.", "Mum says the {a} is {q} at the moment.",
        "It's a shame, but the {a} is {q} now.", "Don't be surprised, the {a} is {q}.",
    ),
    "real tell": (
        "careful this is very {q} .", "yep the {a} is {q} .", "it's still a little bit {q} .", "mm this is {q} .", "oh it's {q} .", "that one's kinda {q} .",
        "it was {q} yesterday .", "yes it is {q} .", "aha it sure is {q} .", "whoops you know what it's {q} .",
    ),
    "gone": (
        "The {a} has vanished into thin air.", "I'm taking the {a} back to the shop.", "Bad news, the dog ate the {a}.", "I gave the {a} to our neighbour this morning.",
        "You can forget the {a}, it's in the rubbish now.", "The {a} got stolen last night.", "Nobody knows where the {a} went, it's just gone.", "I've lost the {a} somewhere.",
    ),
    "new": (
        "Hey, someone left a {c} here.", "And this right here is a {c}.", "I picked up a {c} on the way home, here it is.", "There's a {c} sitting next to them now.",
        "Check it out, I brought you a {c}.", "Oh, what's this? A {c}!", "Mum's just put a {c} on the table.", "Now I'm adding a {c} to the pile.",
    ),
    "how": (
        "What's it take to get the {a} {q}?", "Say I wanted the {a} {q}, what would I do?", "Could you talk me through making the {a} {q}?", "What do people normally do to get a {a} {q}?",
        "I can't seem to get the {a} {q}, what am I missing?", "Any suggestions on how to get the {a} {q}?", "What's your advice if the {a} should be {q}?",
        "I'm trying to make the {a} {q}. How?", "There must be a way to get the {a} {q}, right? What is it?", "How do you normally turn a {a} {q}?",
    ),
    "why": (
        "What's made the {a} so {q}?", "I don't get it, why's the {a} {q}?", "The {a} is {q}! How did that happen?", "Who's to blame for the {a} being {q}?",
        "Any idea what turned the {a} {q}?", "For some reason the {a} is {q}. Why?", "why did it get {q} ?", "how come it's {q} now ?",
        "Why would the {a} suddenly be {q}?", "Explain to me how the {a} ended up {q}.",
    ),
    "make": (
        "Could you get this {a} {q} for me?", "I need the {a} {q}, get on with it.", "It'd be great if you could turn the {a} {q}.", "Mind getting the {a} {q}?",
        "I'd prefer the {a} {q}, can you arrange that?", "Please see to it the {a} becomes {q}.", "I'm counting on you to get the {a} {q}.", "Go ahead and make that {a} {q}.",
        "we need to make it {q} .", "Try your best to get the {a} {q}, okay?",
    ),
    "wish": (
        "You know what I'd like? Something {q}.", "I've been craving something {q} all day.", "Is there anything {q} in the house?", "Bring me whatever you can find that's {q}.",
        "I wouldn't say no to something {q}.", "Can I have something {q}, please?", "What I really want is something {q}.", "Would you fetch me a thing that's {q}?",
        "Man, I need something {q}.", "Let's find something {q}, shall we?",
    ),
    "wish for a thing": (
        "Can you bring the {c} over here?", "I'd like the {c}, please.", "Go and look for the {c}, would you?", "I really fancy a {c}.", "Where's the {c}? Bring it to me.",
        "Mind passing me the {c}?", "Get me a {c}, will you?", "I want a {c}!",
    ),
    "nothing": (
        "It's been a long day, hasn't it?", "Move the {a} a little closer to the {b}.", "I haven't had breakfast yet.", "The {a} was a present from my aunt.", "Take the {a} out of the bag.",
        "My neighbour plays the piano.", "I really should call my mother.", "You're funny, you know that?", "Walk over to the window and turn around.", "I've always wanted a {a}.",
        "Hold the {a} for a second.", "Never mind, it's nothing.",
    ),
}

# Written after FINAL had been used once, before anything was changed because of it
FINAL_2: Wordings = {
    "do: heat": (
        "Would you put the {a} by the radiator to warm up?", "The {a} is meant to be served hot, so heat it.", "Give the {a} two minutes in the microwave.",
        "Set the {a} on the burner and switch it on.", "Can you get some heat into that {a}?", "Toast the {a} for me, love.", "I'd like the {a} cooked through.",
    ),
    "do: cool": (
        "Stash the {a} in the refrigerator for later.", "Better get the {a} into the freezer quick.", "Pack the {a} in ice, please.",
        "How about you put the {a} in the fridge overnight?", "Cool that {a} off, would you?", "The {a} has to be kept in the freezer.", "Slide the {a} into the fridge and shut the door.",
    ),
    "do: soak": (
        "Put the {a} under the shower for a bit.", "Hose the {a} down, please.", "The {a} is filthy, run it under some water.", "Would you mind rinsing the {a}?",
        "Dip the {a} into the pond.", "Let the {a} soak in the tub.", "Fill the sink and put the {a} in it.",
    ),
    "do: drop": (
        "Oh no, the {a} fell on the floor!", "Just throw the {a} down.", "Would you mind dropping the {a}?", "Push the {a} over the edge of the table.", "I let the {a} slip.",
    ),
    "ask": (
        "Is it true that the {a} is {q}?", "Do you happen to find the {a} {q}?", "The {a} can't be {q}, can it?", "Remind me, is the {a} {q}?", "Say I touched the {a}, is it {q}?",
        "Are you sure the {a} is {q}?", "Would most people say the {a} is {q}?", "Hmm, {q}, is that what the {a} is?", "Could it be that the {a} is {q}?", "Does the {a} strike you as {q}?",
    ),
    "real ask": (
        "is it all {q} ?", "it's {q} huh ?", "is that a {q} {a} ?", "are you sure it's {q} ?", "it feels {q} doesn't it ?", "is it nice and {q} ?", "it isn't too {q} is it ?", "was it {q} ?",
    ),
    "ask in other words": (
        "Is the {a} chilled?=cold", "Is the {a} dripping?=wet", "Is the {a} hushed?=quiet", "Is the {a} deafening?=loud", "Is the {a} steaming?=hot", "Is the {a} bumpy?=rough",
        "Is the {a} cuddly?=soft", "Is the {a} parched?=dry",
    ),
    "describe": (
        "What should I expect from the {a}?", "Anything you can tell me about the {a}?", "How would the {a} feel against my cheek?", "Say a few words about the {a}, will you?",
        "What sort of thing is the {a}?", "Let's talk about the {a}. What's it like?", "What does one notice about the {a}?", "I'm curious about the {a}.",
    ),
    "which": (
        "Which would you say is {q}?", "There's a {q} one here, isn't there? Which?", "What's {q}, the first or the second?", "Show me which of them is {q}.",
        "Only one of these is {q}, right? Which is it?", "Say which one you'd call {q}.", "Where's the {q} one of the two?", "Tell me the name of the {q} one.",
    ),
    "tell": (
        "Just so you know, the {a} is {q} now.", "Look, the {a} became {q}.", "The {a} seems to have gone {q} overnight.", "My brother went and got the {a} all {q}.", "Funny, the {a} is {q} all of a sudden.",
        "I'm telling you, the {a} is {q}.", "It looks like the {a} is {q} these days.", "Watch it, that {a} is {q}!",
    ),
    "real tell": (
        "it's getting {q} .", "oh that is {q} .", "it's so {q} today .", "well it's {q} now .", "i think it's {q} .", "this is a {q} {a} .", "it's too {q} .", "it feels {q} .",
    ),
    "gone": (
        "Sorry, I sold the {a}.", "The {a} has been taken away.", "Somebody pinched the {a} while we weren't looking.", "There's no {a} here any longer.", "I've eaten the {a}.",
        "The cat ran off with the {a}.", "I packed the {a} away in the attic.",
    ),
    "new": (
        "Here comes a {c}.", "Now there's a {c} as well.", "Somebody just handed me a {c}.", "I found a {c} under the sofa, here you go.", "May I introduce a {c}?", "I'm putting a {c} in front of you.",
        "And a {c} has turned up.",
    ),
    "how": (
        "What needs doing for the {a} to be {q}?", "How can I end up with a {q} {a}?", "Teach me how to get the {a} {q}.", "If you wanted the {a} {q}, how would you go about it?",
        "Do you know what makes a {a} {q}?", "What's the best thing to do to have the {a} {q}?", "I need to know how the {a} gets {q}.", "Got a clue how I'd make the {a} {q}?",
    ),
    "why": (
        "How did the {a} manage to get {q}?", "What did you do to the {a}, it's all {q}?", "What's the story with the {a} being {q}?", "Can somebody explain why the {a} is {q}?",
        "Since when is the {a} {q}, and why?", "why's it {q} ?", "I wonder what made the {a} {q}.", "The {a} is {q} now. How come?",
    ),
    "make": (
        "Turn the {a} {q}, please.", "Would you be so kind as to make the {a} {q}?", "I'd be happier if the {a} was {q}. Sort it out.", "Make this {a} go {q}.", "Somebody has to make the {a} {q}, and it's you.",
        "Work on the {a} until it's {q}.", "let's make it {q} .", "Can you manage to get the {a} {q}?",
    ),
    "wish": (
        "I fancy something {q}.", "Would you look for something {q}?", "I'm longing for something {q}.", "Any chance of something {q}?", "Go fetch something {q}, please.", "I'd give anything for something {q}.",
        "If only I had something {q}.", "Do we have something {q} anywhere?", "Hand me something {q}, please.", "Get hold of something {q} for me.",
    ),
    "wish for a thing": (
        "Would you bring me the {c}, please?", "I could do with a {c}.", "Please find the {c}.", "All I want is a {c}.", "Run and get the {c}, will you?", "I'm missing the {c}, can you get it?",
        "Can I have the {c}?", "Do me a favour and fetch the {c}.",
    ),
    "nothing": (
        "The bus was late again this morning.", "Put the {a} back where it was.", "I'm so tired today.", "What a lovely evening.", "I once painted a picture of a {a}.", "Lay the {a} on top of the {b}.",
        "My cousin got married in June.", "You know, I was just thinking.", "Carry the {a} over to the window.", "We used to live near the sea.",
    ),
}
