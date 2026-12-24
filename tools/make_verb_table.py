"""
Makes `neurogenesis/world/verbs.json` from VerbNet 3.

VerbNet (https://verbs.colorado.edu/verbnet/, University of Colorado) lists for thousands of
English verbs the sentences they occur in and what happens to whom. This keeps the verbs from the
MacArthur-Bates list of words that toddlers use, each in its everyday sense, and only what could be
seen of an event. Which sense is the everyday one (`SENSES`) was chosen by hand.

    curl -O https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/verbnet3.zip
    unzip verbnet3.zip && python3 tools/make_verb_table.py verbnet3
"""

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

SENSES = """
bite swat-18.2, break break-45.1, bring bring-11.3-1, build build-26.1-1, bump bump-18.4-1, buy get-13.5.1,
carry carry-11.4, catch get-13.5.1, chase chase-51.6, clap wink-40.3.1, clean other_cos-45.4, climb run-51.3.2,
close other_cos-45.4, cook cooking-45.3, cover fill-9.8-1, cry nonverbal_expression-40.2, cut cut-21.1-1,
dance waltz-51.5, draw scribble-25.2-1, drink eat-39.1-2, drop put_direction-9.4, dry other_cos-45.4-1,
dump funnel-9.3-1-1, eat eat-39.1-1, fall escape-51.1-1, feed feeding-39.7, get get-13.5.1-1, give give-13.1-1,
go escape-51.1-1, hide concealment-16-1, hit hit-18.1-1, hold hold-15.1, hug marry-36.2, hurry run-51.3.2-2,
jump run-51.3.2-2-1, kick hit-18.1-1, kiss touch-20-1, knock hit-18.1-1, lick touch-20-1, look peer-30.3,
make build-26.1-1, open other_cos-45.4, paint coloring-24, pick get-13.5.1, pour pour-9.5, pull push-12-1,
push push-12-1-1, put put-9.1-2, ride nonvehicle-51.4.2, rip split-23.2, run run-51.3.2-2-1, sing performance-26.7-1,
sit assuming_position-50, skate vehicle-51.4.1-1, sleep snooze-40.4-1, slide slide-11.2-1,
smile nonverbal_expression-40.2, spill pour-9.5, splash spray-9.7-1, stand assuming_position-50,
sweep wipe_manner-10.4.1-1, swim run-51.3.2-1, swing roll-51.3.1, take steal-10.5, tear split-23.2,
throw throw-17.1-1-1, tickle touch-20-1, touch touch-20-1, wake other_cos-45.4, walk run-51.3.2-2-1,
wash wipe_manner-10.4.1-1, wipe wipe_manner-10.4.1-1, write scribble-25.2-1
"""
EVERYDAY = ("to", "into", "on", "at", "from", "with", "in", "across", "off", "after", "for")
FREE_PREP = {   # where VerbNet leaves the preposition open
    "Destination": ("to", "into", "on"), "Initial_Location": ("from",), "Source": ("from",), "Trajectory": ("across",),
    "Location": ("on", "in"), "Recipient": ("at",), "Theme": ("at",), "Goal": ("to",),
}
PERSONS = {"Agent", "Co-Agent", "Recipient", "Experiencer", "Beneficiary"}
THINGS = {"Instrument", "Patient", "Destination"}   # even where VerbNet would also allow a body part or a person
OWN = {   # what can be seen of the one (or two) that a predicate is about
    "cause": ("acts",), "body_motion": ("wiggles",), "contact": ("touches", "touched"), "exert_force": ("strains", "forced"),
    "degradation_material_integrity": ("breaks",), "cooked": ("cooks",), "apart": ("comes_apart", "comes_apart"),
    "take_in": ("swallows", "swallowed"), "perceive": ("looks", "looked_at"), "express": ("makes_a_face",),
    "social_interaction": ("embraces", "embraces"), "perform": ("performs",), "utilize": ("uses", "used"),
    "created_image": ("appears",), "exist": ("appears",), "covered": (None, "gets_covered"), "sleep": ("sleeps",),
    "position": ("settles",), "location": ("is_there", "is_place"), "motion": ("moves",),
}


def frames_of(root):
    """Class id -> (its frames, its members, its roles), with what subclasses inherit."""
    out = {}

    def walk(node, frames, roles):
        frames = frames + node.findall("FRAMES/FRAME")
        roles = roles + node.findall("THEMROLES/THEMROLE")
        out[node.get("ID")] = frames, {m.get("name") for m in node.findall("MEMBERS/MEMBER")}, roles
        for sub in node.findall("SUBCLASSES/VNSUBCLASS"):
            walk(sub, frames, roles)
    walk(root, [], [])
    return out


def sentence(frame):
    """[[preposition options or None, role], ...] with "VERB" in its place, or None if it is not kept."""
    parts, preps = [], None
    for piece in frame.find("SYNTAX"):
        value = piece.get("value") or ""
        if piece.tag == "VERB":
            parts.append("VERB")
        elif piece.tag == "PREP" or piece.tag == "LEX" and value == "at":
            preps = value.replace("|", " ").split()
        elif piece.tag == "NP" and value and value[0] != "?":
            if value in ("Result", "Asset", "Attribute", "Extent"):
                return None                      # "wiped it clean" and prices
            if preps is not None:
                options = [p for p in EVERYDAY if p in preps] if preps else FREE_PREP.get(value, ())
                if not options:
                    return None
                parts.append([list(options), value])
            else:
                parts.append([None, value])
            preps = None
        else:
            return None                          # adverbs, "there", "together"
    noun_after_phrase = any(a != "VERB" and a[0] and b[0] is None for a, b in zip(parts, parts[1:]))   # "put upon me a helm"
    there = any(a[0] is None and b[0] is None and b[1] in ("Destination", "Goal") for a, b in zip(parts[2:], parts[3:]))   # "put it there"
    ok = not noun_after_phrase and not there and preps is None and parts.count("VERB") == 1 and parts.index("VERB") == 1 and parts[0][0] is None
    return parts if ok and len(parts) <= 5 else None


def seen(frame):
    """Role -> what can be seen of it. Roles that the sentence leaves out are there too."""
    out = {}
    same = {"Form": "Patient", "Result": "Agent"}    # "cooked(Form, Patient)", and falling asleep
    preds = [
        (p.get("bool") == "!", p.get("value"), [a.get("value").strip("\\ ") for a in p.findall("ARGS/ARG")])
        for p in frame.findall("SEMANTICS/PRED")
    ]
    for _, name, args in preds:
        if name == "equals" and args[0] == "Agent":
            same[args[1]] = "Agent"

    def add(role, what):
        role = role.lstrip("?")
        role = same.get(role, role)
        if what and what not in out.setdefault(role, []):
            out[role].append(what)

    for negated, name, args in preds:
        when = next((a for a in args if a.startswith(("start", "during", "end", "result", "E"))), "")
        args = [a for a in args if a != when]
        if name == "path_rel":
            kind = next(a for a in args if a.startswith(("ch_", "tr_")))
            roles = [a for a in args[:2]]
            roles.sort(key=lambda r: r.lstrip("?") not in ("Theme", "Patient", "Material", "Product"))
            thing, place = (roles + [""])[:2]
            if kind == "ch_of_state":
                add(thing, "changes")
            elif kind in ("ch_of_loc", "ch_of_poss"):
                own = kind == "ch_of_poss"
                if when.startswith("start"):
                    add(place, "had" if own else "is_start")
                elif when.startswith("during"):
                    add(place, "is_way")
                else:
                    add(place, "gets" if own else "is_end")
                add(thing, "changes_hands" if own else "moves")
        elif name == "manner" and args and args[0].lower() in ("directedmotion", "motion"):
            add(args[1], "swings")
        elif name == "visible" and negated:
            add(args[0], "vanishes")
        elif name in OWN and not negated:
            for role, what in zip(args, OWN[name]):
                add(role, what)
    out = {r: w for r, w in out.items() if r and w and not r.endswith(("_j", "_State", "Adv"))}
    return {r.removesuffix("_i"): w for r, w in out.items()}


def main(folder):
    classes = {}
    for path in sorted(Path(folder).glob("*.xml")):
        classes.update(frames_of(ET.parse(path).getroot()))
    verbs = {}
    for entry in SENSES.replace("\n", " ").split(","):
        verb, name = entry.split()
        frames, members, roles = classes[name]
        assert verb in members, (verb, name)
        animate = {
            r.get("type") for r in roles
            for s in r.iter("SELRESTR") if s.get("type") in ("animate", "human", "body_part") and s.get("Value") == "+"
        }
        kept = []
        for frame in frames:
            words, events = sentence(frame), seen(frame)
            if words is None or name == "marry-36.2" and len(words) == 2:
                continue                         # "Bill and Kathy married"
            if any(p[1] == "Patient" for p in words if p != "VERB") and name == "wink-40.3.1":
                continue                         # "winked her eye"
            if not events or any(p != "VERB" and p[1] not in events and p[1] != "Beneficiary" for p in words):
                continue
            for p in words:
                if p != "VERB":
                    events.setdefault(p[1], [])
            if name == "steal-10.5" and ["Beneficiary"] != [p[1] for p in words if p[1] == "Beneficiary"]:
                events["Agent"] = ["gets", "acts"]    # who steals for nobody else has it afterwards
                events.pop("Beneficiary")
            item = {"sentence": words, "seen": events, "example": frame.find("EXAMPLES/EXAMPLE").text}
            if all((k["sentence"], k["seen"]) != (words, events) for k in kept):
                kept.append(item)
        everyone = {r for k in kept for r in k["seen"]}
        owners = {r for k in kept for r, seen in k["seen"].items() if {"had", "gets"} & set(seen)}
        # The number names the family of classes with a common meaning, and the first part of it the class
        verbs[verb] = {"class": "-".join(name.split("-")[:2]), "persons": sorted(everyone & (PERSONS | owners | animate - THINGS)), "frames": kept}
    return verbs


if __name__ == "__main__":
    table = main(sys.argv[1])
    out = Path(__file__).resolve().parents[1] / "neurogenesis" / "world" / "verbs.json"
    rows = ",\n".join(f'  "{v}": {json.dumps(d)}' for v, d in table.items())
    out.write_text('{\n' + rows + '\n}\n')
