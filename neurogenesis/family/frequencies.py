"""
How often each word, in any of its forms, comes up in a million words of English.

Rounded from the `wordfreq` package 3.1.1 (Robyn Speer, https://github.com/rspeer/wordfreq; its data are
under CC BY-SA 4.0). "like", "cut", "orange" and others include uses as another kind of word.
"""

PER_MILLION = {
    "go": 2423, "come": 1399, "run": 622, "sleep": 169, "sit": 211, "fall": 294, "swim": 46, "sing": 94, "fly": 134,
    "stand": 288, "cry": 99, "laugh": 116, "jump": 91, "play": 880, "walk": 260, "talk": 540, "dance": 128, "smile": 73,
    "wait": 362, "work": 1534, "climb": 39, "shout": 30, "eat": 237, "cook": 90, "taste": 75, "bake": 25, "drink": 167,
    "pour": 28, "spill": 16, "see": 1628, "take": 1552, "find": 1165, "give": 939, "make": 2667, "break": 306, "bring": 423,
    "buy": 355, "hold": 446, "throw": 134, "catch": 178, "draw": 144, "hide": 67, "lose": 449, "hear": 428, "feed": 106,
    "cut": 241, "hit": 308, "bite": 266, "get": 3273, "keep": 673, "leave": 793, "sell": 266, "like": 2691, "want": 1534,
    "need": 1328, "touch": 127, "push": 126, "pull": 146, "open": 487, "close": 346, "wash": 57, "kick": 103, "drop": 173,
    "carry": 194, "help": 753, "hug": 23, "love": 836, "clean": 130, "smell": 49, "watch": 389, "call": 886,
    "paint": 100, "show": 797, "apple": 67, "lemon": 15, "strawberry": 9, "banana": 15, "chili": 6, "honey": 23,
    "coffee": 72, "bread": 32, "pretzel": 2, "mint": 8, "watermelon": 3, "chocolate": 31, "ice": 100, "fire": 215,
    "water": 331, "snow": 46, "rock": 131, "cactus": 3, "wood": 60, "flower": 70, "pillow": 12, "bell": 47, "coin": 34,
    "sponge": 5, "egg": 60, "orange": 45, "cookie": 25, "milk": 46, "soup": 14, "box": 132, "door": 155, "ball": 143,
    "book": 410, "cup": 142, "umbrella": 9, "knife": 33, "leaf": 78, "shelf": 16, "tooth": 50, "foot": 172, "man": 985,
    "woman": 596, "child": 495, "boy": 255, "girl": 388, "baby": 210, "friend": 503, "aunt": 16, "mouse": 33, "goose": 9,
    "fish": 79, "sheep": 16, "dog": 185, "cat": 89, "bird": 82, "elephant": 18, "duck": 24,
}
