"""
Listening to real speech once, and keeping what was learned for every later start.

It takes about two and a half minutes on one core, so `gpt-talk` lets another process do it and
talks meanwhile. That process goes on when the conversation ends; what it learned appears all at
once, so that a start that was interrupted leaves nothing half done.

    python3 -m neurogenesis.language.listening
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Optional, Tuple

from neurogenesis.language.childes import FOLDER, heard_speech
from neurogenesis.language.togetherness import Togetherness
from neurogenesis.language.word_kinds import WordKinds

KEPT = {WordKinds: FOLDER / "word_kinds.npz", Togetherness: FOLDER / "together.npz"}


def _all_kept() -> bool:
    return all(path.exists() for path in KEPT.values())


class Listening:
    """Real speech being listened to in the background; `done` once there is nothing more to wait for."""

    def __init__(self) -> None:
        self.failed: Optional[str] = None      # why nothing came of it
        self.done = _all_kept()
        self._process = None if self.done else subprocess.Popen(
            [sys.executable, "-m", "neurogenesis.language.listening"],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, start_new_session=True,
        )

    def still(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def heard(self) -> Tuple[Optional[WordKinds], Optional[Togetherness]]:
        """How words are used and which are said together, as soon as it is known."""
        if self._process is not None and self._process.poll() is not None:
            _, errors = self._process.communicate()
            if self._process.returncode:
                self.failed = (errors.strip().splitlines() or [f"it stopped with code {self._process.returncode}"])[-1]
            self._process, self.done = None, True
        if not self.done or self.failed is not None:
            return None, None
        return WordKinds.load(KEPT[WordKinds]), Togetherness.load(KEPT[Togetherness])


def _keep(what: WordKinds | Togetherness, path: Path) -> None:
    partial = path.with_name(f"{path.stem}.{os.getpid()}.npz")
    what.save(partial)
    partial.replace(path)


def main() -> int:
    if _all_kept():
        return 0
    try:
        speech = heard_speech()
        for new in (Togetherness(), WordKinds(seed=0)):
            if not KEPT[type(new)].exists():
                new.listen(speech)
                _keep(new, KEPT[type(new)])
    except OSError as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
