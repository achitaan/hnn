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
from typing import Optional

from neurogenesis.language.childes import FOLDER, heard_speech
from neurogenesis.language.word_kinds import WordKinds

KEPT = FOLDER / "word_kinds.npz"


class Listening:
    """Real speech being listened to in the background; `done` once there is nothing more to wait for."""

    def __init__(self) -> None:
        self.failed: Optional[str] = None      # why nothing came of it
        self.done = KEPT.exists()
        self._process = None if self.done else subprocess.Popen(
            [sys.executable, "-m", "neurogenesis.language.listening"],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, start_new_session=True,
        )

    def still(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def heard(self) -> Optional[WordKinds]:
        """How words are used, as soon as it is known."""
        if self._process is not None and self._process.poll() is not None:
            _, errors = self._process.communicate()
            if self._process.returncode:
                self.failed = (errors.strip().splitlines() or [f"it stopped with code {self._process.returncode}"])[-1]
            self._process, self.done = None, True
        return WordKinds.load(KEPT) if self.done and self.failed is None else None


def main() -> int:
    if KEPT.exists():
        return 0
    try:
        kinds = WordKinds(seed=0)
        kinds.listen(heard_speech())
        partial = KEPT.with_name(f"{KEPT.stem}.{os.getpid()}.npz")
        kinds.save(partial)
        partial.replace(KEPT)
    except OSError as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
