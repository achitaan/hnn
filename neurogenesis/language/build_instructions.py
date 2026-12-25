"""
Makes `instructions.tsv.gz` from ALFRED (Shridhar et al. 2020, MIT licence): what people wrote who watched a
film of somebody doing a household task and were asked to tell somebody else what to do, step by step.

Each line is the split, what became of the thing in that step (heat, cool, soak or nothing), and the
sentence with the thing as {a}. That is all the brain gets to know: the words, which thing was handled, and what happened to
it. Left out are steps in which the thing is put into a fridge, microwave, sink or the like and left there (the film does
not show what became of it), and steps whose sentence does not call the thing by a usual name.

    pip install py7zr
    curl -O https://ai2-vision-alfred.s3-us-west-2.amazonaws.com/json_2.1.0.7z
    python3 -c "import py7zr; py7zr.SevenZipFile('json_2.1.0.7z').extractall('alfred')"
    python3 -m neurogenesis.language.build_instructions alfred/json_2.1.0
"""

from __future__ import annotations

import collections
import gzip
import json
import random
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

from neurogenesis.language.instructions import FILE

NAMES: Dict[str, str] = {
    "mug": "mug|cup", "cup": "cup|glass", "potato": "potato", "apple": "apple", "bread": "bread|loaf", "tomato": "tomato",
    "lettuce": "lettuce|cabbage", "egg": "egg", "plate": "plate|dish", "bowl": "bowl", "pan": "pan|skillet", "pot": "pot",
    "kettle": "kettle", "winebottle": "bottle", "cloth": "cloth|rag|towel", "dishsponge": "sponge", "soapbar": "soap",
    "spoon": "spoon", "fork": "fork", "knife": "knife", "butterknife": "knife", "ladle": "ladle", "spatula": "spatula",
    "handtowel": "towel", "pillow": "pillow", "book": "book", "pen": "pen", "pencil": "pencil", "candle": "candle", "vase": "vase",
    "box": "box", "watch": "watch", "cellphone": "phone", "creditcard": "card", "keychain": "keys|key", "newspaper": "newspaper|paper",
    "laptop": "laptop", "remotecontrol": "remote", "statue": "statue", "tissuebox": "tissue", "spraybottle": "bottle",
    "soapbottle": "bottle", "saltshaker": "shaker", "peppershaker": "shaker", "basketball": "basketball|ball", "tennisracket": "racket",
    "baseballbat": "bat", "alarmclock": "clock", "cd": "cd|disc", "plunger": "plunger", "toiletpaper": "paper",
}
WHAT = {"HeatObject": "heat", "CoolObject": "cool", "CleanObject": "soak"}
UNNAMED = ("GotoLocation", "ToggleObject")
OTHERS = ("PickupObject", "PutObject", "SliceObject", *UNNAMED)
CHANGING_PLACES = re.compile("microwave|fridge|sink|stove|bath|toaster|coffeemachine")
KEEP = {"train": 9000}         # so many steps in which nothing changes; 400 of the others


def steps(folder: Path) -> Dict[Tuple[str, str], List[str]]:
    out: Dict[Tuple[str, str], List[str]] = collections.defaultdict(list)
    for split in ("train", "valid_seen", "valid_unseen"):
        for path in sorted((folder / split).glob("*/*/traj_data.json")):
            film = json.loads(path.read_text())
            for told in film["turk_annotations"]["anns"]:
                for step, sentence in zip(film["plan"]["high_pddl"], told["high_descs"]):
                    act, args = step["discrete_action"]["action"], "/".join(step["discrete_action"]["args"]).lower()
                    if act not in WHAT and act not in OTHERS or act == "PutObject" and CHANGING_PLACES.search(args):
                        continue
                    text = " ".join(sentence.split()).lower()
                    if act not in UNNAMED:
                        names = NAMES.get(args.split("/")[0])
                        named = re.search(rf"\b({names})(es|s)?\b", text) if names else None
                        if named is None:
                            continue
                        text = re.sub(rf"\b{re.escape(named[0])}\b", "{a}", text)
                    if len(text) > 5:
                        out[split, WHAT.get(act, "nothing")].append(text)
    return out


def main() -> None:
    random.seed(5)
    with gzip.GzipFile(FILE, "wb", mtime=0) as file:
        for (split, what), told in sorted(steps(Path(sys.argv[1])).items()):
            told = list(dict.fromkeys(told))
            if what == "nothing":
                random.shuffle(told)
                told = told[:KEEP.get(split, 400)]
            for text in told:
                file.write(f"{split}\t{what}\t{text}\n".encode())


if __name__ == "__main__":
    main()
