"""
What the parts of the brain can ask of each other. Anything with these methods will do, so that they can
be built side by side and tried with stand-ins (`tests/test_shared.py`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable, Dict, Mapping, Optional, Protocol, Sequence, Tuple

import numpy as np

from neurogenesis.shared.experience import Episode, Moment

if TYPE_CHECKING:
    from neurogenesis.brain.notebook import Notebook


@dataclass(frozen=True)
class Act:
    """Something to do: `name` of the action, the `thing` it is done to, the thing it is done `using`."""
    name: str
    thing: Optional[int] = None
    using: Optional[int] = None


class Outcomes(Protocol):
    """Knows what follows from what."""

    def live(self, episode: Episode) -> int:
        """Learn from it; returns how much of it came as a surprise."""

    def foresee(self, before: Moment, action: str, using: Optional[str] = None) -> Tuple[Moment, float]:
        """What will be, and how sure it is of that (0 to 1). What it knows nothing about stays as it is, at 0."""

    def way_to(self, now: Moment, fits: Callable[[Moment], float], max_steps: int) -> Optional[Tuple[Tuple[str, Optional[str]], ...]]:
        """The shortest series of (action, using) after which `fits` is foreseen to be above zero, or None."""


class WordMeanings(Protocol):
    """Knows what words for qualities, for comparing and for changes mean. Everything else stays where it is."""

    def hear(self, words: Sequence[str], before: Moment, after: Optional[Moment] = None, *, doing: bool = False) -> None:
        """Words said about a thing (`before` alone), about two things, or about a change; with `doing`, about what is done."""

    def told(self, word: str, means: str) -> None: ...

    def fits(self, word: str, before: Moment, after: Optional[Moment] = None) -> float:
        """Above zero if the word is right for this thing, or for what sets `after` apart from `before`."""


@dataclass(frozen=True)
class Sensed:
    """What reaches the senses at one moment. Things are numbered; what they are, the brain has to find out."""
    place: int
    seen: Mapping[int, np.ndarray]                 # pictures of the things in view
    held: Optional[int] = None
    felt: Optional[Dict[str, np.ndarray]] = None   # touch of what is held; taste and sound only right after acting so
    dial: Optional[float] = None                   # what a tool just showed
    heard: Tuple[str, ...] = ()                    # what somebody just said
    hurt: bool = False
    lids: Mapping[int, str] = field(default_factory=dict)    # of cupboards in view: "shut", "locked" or "open"
    notes: Optional["Notebook"] = None             # the open notebook, right after reading in it


class Home(Protocol):
    """A world to live in."""

    actions: Tuple[str, ...]

    def new_day(self) -> Sensed: ...

    def act(self, act: Act) -> Sensed: ...

    def ask(self, words: Sequence[str], about: Optional[int] = None) -> Sensed:
        """
        Say something to whoever is there, pointing at `about` (else at what is held); the answer is
        in `heard`, and may be wrong.
        """
