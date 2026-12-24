"""
The final test items, locked away from tuning.

`data/final.lock` holds the final items scrambled, so that reading the repository, searching it or
printing a file never shows them. They were made by the functions in `items` from wordings, words
and a seed that are in no file, and with published grammar pairs that the practice test does not
use. This is a seal against looking by accident, not against someone who sets out to break it.

Only `run --final` opens the lock. It reports scores per topic and never an item or a reply, and it
adds a line to `results/language_test_final_uses.jsonl`, so that everyone can see how often the
final test was taken, by what, and on which commit. Take it to report a finished change, never to
choose between versions. When it has been used to tune after all, make a new one with `seal`, from
new wordings that you do not commit.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from neurogenesis.language_test.items import DATA, Item, from_json, to_json

LOCK = DATA / "final.lock"
LEDGER = Path("results") / "language_test_final_uses.jsonl"
SHA256 = "9a7cdd9551539bc524fab4c463a8a40e383b7b2ef69be69900501482951f06be"
_MAGIC = b"hnn-language-test-final-1\n"


def _mask(n: int) -> bytes:
    out, block = bytearray(), _MAGIC
    while len(out) < n:
        block = hashlib.sha256(block).digest()
        out += block
    return bytes(out[:n])


def seal(items: Sequence[Item], path: Path = LOCK) -> str:
    """Write the items scrambled to `path` and return the hash to put into `SHA256`."""
    plain = zlib.compress(json.dumps([to_json(x) for x in items], separators=(",", ":")).encode(), 9)
    data = _MAGIC + bytes(a ^ b for a, b in zip(plain, _mask(len(plain))))
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def final_items(path: Optional[Path] = None) -> List[Item]:
    """The final items. Do not print them, save them or look at single results: see the module's notes."""
    data = (path or LOCK).read_bytes()
    if path is None and hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("the final test is not the one that was sealed; scores would not be comparable")
    body = data[len(_MAGIC):]
    return [from_json(row) for row in json.loads(zlib.decompress(bytes(a ^ b for a, b in zip(body, _mask(len(body))))))]


def record_use(model: str, result: Dict[str, Any], note: str = "") -> None:
    def git(*args: str) -> str:
        try:
            return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return ""

    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    line = {
        "when": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "model": model, "commit": git("rev-parse", "--short", "HEAD"),
        "uncommitted_changes": bool(git("status", "--porcelain", "--untracked-files=no")), "lock": SHA256[:12],
        "overall": result["overall"], "sections": result["sections"], "note": note,
    }
    with LEDGER.open("a") as f:
        f.write(json.dumps(line) + "\n")
