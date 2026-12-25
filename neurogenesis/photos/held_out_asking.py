"""
Test sentences for talking about real photos, written before the code that understands them. DEV may be used
while tuning, FINAL only for reporting (used once so far, if results/photo_talk_final.json is there). Never copy either into `asking.LESSONS`.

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
