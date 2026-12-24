"""
Things that can happen to an object, and what that does to it.

`happen` is the real world: it is used to show the brain what happens and to mark its answers,
never by the brain itself. What an object becomes follows only from what it is like at that
moment, so someone who has watched a few objects can work it out for others:

  heat   everything gets hot; frozen things melt; damp things dry, liquids stay wet
  cool   everything gets cold; wet things freeze hard, dry ones stay as they are
  soak   everything gets wet and loses its heat
  drop   hard things are loud and soft ones quiet; hard, stiff things that crunch break into sharp bits
"""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np

EVENTS: Tuple[str, ...] = ("heat", "cool", "soak", "drop")
State = Dict[str, np.ndarray]   # touch (8), taste (10) and sound (6), as in `ConceptSpec`

_TEMP, _HARD, _ROUGH, _MOIST, _SHARP, _ELASTIC = 0, 1, 2, 3, 5, 7   # places in touch
_LOUD, _CRUNCH, _LIQUID = 0, 2, 5                                   # places in sound


def happen(state: State, event: str) -> State:
    """What `state` is like after `event`."""
    touch = np.array(state["touch"], dtype=np.float32)
    sound = np.array(state["sound"], dtype=np.float32)
    temp, hard, moist, elastic = (float(touch[i]) for i in (_TEMP, _HARD, _MOIST, _ELASTIC))
    if event == "heat":
        touch[_TEMP] = 0.95
        if temp <= 0.10 and moist > 0.50:
            touch[[_HARD, _ROUGH, _MOIST, _SHARP, _ELASTIC]] = 0.05, 0.05, 0.97, 0.02, 0.10
            sound[[_LOUD, _CRUNCH, _LIQUID]] = 0.30, 0.10, 0.92
        elif moist < 0.80:
            touch[_MOIST] = min(moist, 0.10)
    elif event == "cool":
        touch[_TEMP] = 0.05
        if moist > 0.50:
            touch[[_HARD, _ELASTIC]] = 0.92, 0.04
            sound[[_LOUD, _CRUNCH, _LIQUID]] = 0.64, 0.88, 0.10
    elif event == "soak":
        touch[_TEMP] = 0.25
        touch[_MOIST] = 0.96
    elif event == "drop":
        sound[_LOUD] = 0.92 if hard > 0.55 else 0.08
        if hard > 0.70 and elastic < 0.15 and float(sound[_CRUNCH]) > 0.845:
            touch[[_SHARP, _ROUGH]] = 0.92, 0.85
    else:
        raise ValueError(f"unknown event {event!r}; known: {', '.join(EVENTS)}")
    return {"touch": touch, "taste": np.array(state["taste"], dtype=np.float32), "sound": sound}


def happen_in_turn(state: State, events: Sequence[str]) -> State:
    for event in events:
        state = happen(state, event)
    return state
