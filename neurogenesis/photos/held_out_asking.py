"""
Test sentences for talking about real photos, written before the code that understands them. DEV and SECOND may be
used while tuning, FINAL only for reporting (used once so far, if results/photo_talk_final.json is there). Never copy any into `asking.LESSONS`.

  {n}  a thing     {ns}  several of it     {list}  "a dog , a cat or a bird"     {w}  a word never heard before

THINGS are COCO's kinds with a one-word name that captions use often enough to be learned, without "person"
(captions rather say "man") and "orange" (mostly a colour). UNNAMED are kinds without a one-word name of
their own among the words most brains learned; both serve for teaching invented words.
"""

from __future__ import annotations

from typing import Dict, Tuple

THINGS: Dict[str, str] = {
    "airplane": "airplanes", "bear": "bears", "bed": "beds", "bench": "benches", "bicycle": "bicycles", "bird": "birds", "boat": "boats",
    "bowl": "bowls", "broccoli": "broccoli", "bus": "buses", "cake": "cakes", "car": "cars", "cat": "cats", "chair": "chairs",
    "clock": "clocks", "couch": "couches", "cup": "cups", "dog": "dogs", "elephant": "elephants", "frisbee": "frisbees",
    "giraffe": "giraffes", "horse": "horses", "keyboard": "keyboards", "kite": "kites", "laptop": "laptops", "motorcycle": "motorcycles",
    "oven": "ovens", "pizza": "pizzas", "refrigerator": "refrigerators", "sandwich": "sandwiches", "sheep": "sheep", "sink": "sinks",
    "skateboard": "skateboards", "skis": "skis", "snowboard": "snowboards", "surfboard": "surfboards", "tie": "ties", "toilet": "toilets",
    "train": "trains", "truck": "trucks", "tv": "tvs", "umbrella": "umbrellas", "vase": "vases", "zebra": "zebras",
}

UNNAMED: Tuple[str, ...] = (
    "traffic light", "stop sign", "parking meter", "cow", "suitcase", "carrot", "donut", "tennis racket", "banana", "teddy bear",
    "fire hydrant", "hot dog",
)

# Things the brain grew up touching and tasting, and how captions call them
KNOWN_THINGS: Dict[str, Tuple[str, ...]] = {
    "water": ("water",), "snow": ("snow", "snowy"), "banana": ("banana", "bananas"), "coffee": ("coffee",),
}

Wordings = Dict[str, Tuple[str, ...]]

DEV: Wordings = {
    "there": (
        "can you see a {n} ?", "is there a {n} in this picture ?", "do you spot any {ns} ?", "are there {ns} here ?", "is a {n} in it ?",
        "tell me if there is a {n} .",
    ),
    "either": ("is this {list} ?", "what is that , {list} ?", "do you think it is {list} ?", "would you say this is {list} ?"),
    "which": (
        "which picture has a {n} ?", "where do you see a {n} ?", "show me the one with the {n} .", "in which of them is there a {n} ?",
    ),
    "say": ("what can you see ?", "tell me what is in this picture .", "describe the photo .", "what is going on here ?"),
    "called": ("look , this is a {w} .", "that is called a {w} .", "here you can see a {w} .", "this thing is a {w} ."),
    "means": ("a {w} is a {n} .", "{w} is another word for {n} .", "we call a {n} a {w} ."),
    "feel": ("is it {q} ?", "would it feel {q} ?", "do you think it is {q} ?"),
}

# Written after the first lessons, since DEV was understood completely; for tuning too
SECOND: Wordings = {
    "there": (
        "hey , is that a {n} over there ?", "are you able to see a {n} ?", "somebody told me there are {ns} here .", "can i see a {n} on this one ?", "is a {n} part of it ?",
        "would you find a {n} if you looked ?", "please check for a {n} .", "it has a {n} , does it not ?", "so there is a {n} ?", "you do not see a {n} , do you ?",
    ),
    "either": (
        "tell me , is it {list} ?", "one of them is right , {list} .", "could you say if you see {list} ?", "hm , {list} , what is it ?", "what does it show , {list} ?",
        "which would you pick , {list} ?",
    ),
    "which": (
        "where is that {n} ?", "is the {n} in the first or in the second one ?", "say where the {n} is .", "which one do you think has a {n} ?", "only one has a {n} , which ?",
        "take me to the {n} .", "please show the {n} to me .",
    ),
    "say": (
        "what is it that you see ?", "now what is that ?", "could you describe it for me ?", "what is in there ?", "i can not see it , what is it ?", "how would you put it ?", "what is new ?",
        "please describe what is there .",
    ),
    "called": (
        "do you see it ? it is a {w} .", "everybody calls this a {w} .", "a {w} , that is what you are looking at .", "this is what a {w} looks like .", "my dad says this is a {w} .",
        "yes , this too is a {w} .", "i took this photo of a {w} .",
    ),
    "means": ("did you know that a {w} is a {n} ?", "think of a {w} as a {n} .", "a {w} is nothing but a {n} .", "in our house a {n} is called {w} .", "{w} is short for {n} .", "let us call a {n} a {w} ."),
    "feel": ("how {q} is it ?", "does it feel {q} to you ?", "can it be {q} ?", "it must be {q} , no ?", "is this thing {q} ?"),
}

FINAL: Wordings = {
    "there": (
        "has this photo got a {n} in it ?", "could that be a {n} there ?", "did you notice a {n} ?", "any {ns} around ?", "i wonder if there is a {n} .",
        "does the picture show a {n} ?", "am i looking at a {n} ?", "do any {ns} appear in it ?",
    ),
    "either": (
        "so is that {list} ?", "what have we got here , {list} ?", "which is it , {list} ?", "guess what this is , {list} ?",
        "does it look more like {list} ?", "am i right that it is {list} ?",
    ),
    "which": (
        "point to the picture of a {n} .", "one of these shows a {n} , which one ?", "find me a {n} .", "which photo was taken of a {n} ?",
        "on which one can i find a {n} ?", "i am looking for the {n} , where is it ?",
    ),
    "say": (
        "so what does it show ?", "what is happening in this one ?", "give me a sentence about this photo .", "what did they take a picture of ?",
        "talk to me about what you see .", "anything interesting in there ?",
    ),
    "called": (
        "see , a {w} .", "people call this a {w} .", "what you see there is a {w} .", "we say {w} to this .", "remember this , it is a {w} .",
        "by the way , that is a {w} .",
    ),
    "means": ("{w} means {n} .", "when i say {w} i mean a {n} .", "a {n} is also called a {w} .", "my word for a {n} is {w} ."),
    "feel": ("so is it {q} ?", "if i touched it , would it be {q} ?", "is that {q} , what you see ?", "i guess it is {q} , right ?"),
}
