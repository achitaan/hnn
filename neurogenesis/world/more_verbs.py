"""
More everyday verbs, in the notation of `verbs.py`, for learning what becomes of the thing they are done to.

They are the ones among the 1,800 most frequent words in talk to children (`language_test/data/child_words.txt`) that
one can do to a thing, as far as `verbs.py` does not have them. They have a table of their own so that everything
learned from `verbs.py` stays as it is.
"""

from __future__ import annotations

from typing import Dict

from neurogenesis.world.verbs import forms, read_table

MORE_TABLE = """
losing: lose / A V T / A had, T vanishes
sending: send mail / A V T, A V T to B / A acts had, T moves changes_hands, B gets is_end
grabbing: grab / A V T / A acts gets touches, T touched changes_hands
finishing: finish / A V T / A acts, T vanishes
blowing: blow / A V T / A acts, T moves flies
seeing: see find / A V T / A looks, T looked_at
watching: watch visit check / A V T / A acts looks, T looked_at
showing: show / A V T to B, A V B T / A acts, T looked_at, B looks
liking: like love want need know miss remember forget / A V T / A thinks, T
turning: turn roll spin / A V T !, T V ! / A acts, T moves turns
shaking: shake squeeze stir squish / A V T / A acts strains touches, T touched wiggles
lifting: lift pick / A V T / A acts strains touches, T moves touched
fixing: fix / A V T / A acts touches, T touched changes
hurting: hurt scratch / A V T / A acts, T touched
petting: pet rub pat brush / A V T / A acts touches wiggles, T touched
pressing: press bang hammer / A V T / A acts touches strains, T touched
wrapping: wrap fold tie / A V T / A acts touches, T gets_covered changes
filling: fill / A V T / A acts, T changes
wearing: wear / A V T / A touches, T touched
using: use / A V T / A acts uses, T touched used
driving: drive / A V T / A acts moves, T moves
chewing: chew / A V T / A acts, T touched changes
calling: call name ask / A V T / A acts makes_a_face, T looked_at
moving: move / A V T !, T V ! / A acts, T moves
keeping: keep save / A V T / A had, T
packing: pack / A V T, A V T in P / A acts, T moves vanishes, P gets_covered
hanging: hang set stack / A V T, A V T on P / A acts touches, T moves settles, P is_end
"""
MORE_VERBS: Dict[str, dict] = read_table(MORE_TABLE)
# "seen", "known": past and "is ... by" forms that do not follow the rule
MORE_IRREGULAR: Dict[str, str] = {
    "lose": "lost lost", "keep": "kept kept", "hang": "hung hung", "set": "set set", "send": "sent sent", "blow": "blew blown", "see": "saw seen", "find": "found found", "show": "showed shown",
    "know": "knew known", "forget": "forgot forgotten", "spin": "spun spun", "shake": "shook shaken", "hurt": "hurt hurt",
    "wear": "wore worn", "drive": "drove driven", "grab": "grabbed grabbed", "stir": "stirred stirred", "pet": "petted petted",
    "rub": "rubbed rubbed", "pat": "patted patted", "wrap": "wrapped wrapped",
}


def all_forms(verb: str) -> Dict[str, str]:
    """`verbs.forms`, also for the verbs in this table."""
    out = forms(verb)
    if verb in MORE_IRREGULAR:
        out["past"], out["done"] = MORE_IRREGULAR[verb].split()
        doubles = out["done"].startswith(2 * verb[-1] + "ed", len(verb) - 1) or verb in ("spin", "set", "forget")
        out["ing"] = verb + "ing" if verb == "see" else verb + verb[-1] + "ing" if doubles else out["ing"]
    if verb == "tie":
        out["ing"] = "tying"
    return out
