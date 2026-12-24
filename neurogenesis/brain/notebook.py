"""
A notebook: something outside the brain to write in and look things up in.

The brain has a fixed number of neurons for names and for what it was told. A page costs none:
it holds a name, what the thing was like when it was met, and what was said about it. When and
whether to believe a page is up to the brain (`SpikingCorticalTransformer`); this is only paper.
Pages can come from the brain itself, from a person, or from another brain's notebook.
"""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.brain.gaze import FOVEA, GROUND

Sketch = Dict[str, Optional[np.ndarray]]
_SENSES = ("image", "touch", "taste", "sound")


@dataclass
class Page:
    name: str
    sketches: List[Sketch] = field(default_factory=list)               # one per take, by sense
    said: Dict[str, Dict[str, Tuple[str, ...]]] = field(default_factory=dict)  # describing words, by action and who said it


class Notebook:
    SKETCHES_PER_PAGE = 4

    def __init__(self, path: Optional[str | Path] = None):
        """With a `path`, pages already there are read, and every change is written there."""
        self.path = Path(path) if path is not None else None
        self.pages: Dict[str, Page] = {}
        if self.path is not None and self.path.exists():
            for entry in json.loads(self.path.read_text())["pages"]:
                self.pages[entry["name"]] = Page(
                    entry["name"], [_unpack(s) for s in entry["sketches"]],
                    {action: {by: tuple(words) for by, words in notes.items()} for action, notes in entry["said"].items()},
                )

    def __len__(self) -> int:
        return len(self.pages)

    def page(self, name: str) -> Optional[Page]:
        return self.pages.get(name)

    def write(
        self, name: str, takes: Sequence[Mapping[str, np.ndarray]] = (),
        said: Optional[Mapping[str, Sequence[str]]] = None, by: str = "",
    ) -> Page:
        """
        Add to the page of this name. What someone (`by`) says about an action replaces what they
        said before; what others said stays next to it.
        """
        page = self.pages.setdefault(name, Page(name))
        # Kept as it would be read back, so that saving never changes what the brain sees
        page.sketches += [_unpack(_pack(t)) for t in takes]
        del page.sketches[: -self.SKETCHES_PER_PAGE]
        for action, words in (said or {}).items():
            page.said.setdefault(action, {})[by] = tuple(words)
        self._save()
        return page

    def tear_out(self, name: str) -> None:
        self.pages.pop(name, None)
        self._save()

    def _save(self) -> None:
        if self.path is None:
            return
        pages = [
            {"name": p.name, "said": p.said, "sketches": [_pack(s) for s in p.sketches]} for p in self.pages.values()
        ]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        unfinished = self.path.with_name(self.path.name + ".tmp")
        unfinished.write_text(json.dumps({"pages": pages}, indent=1))
        unfinished.replace(self.path)


def _pack(sketch: Mapping[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for sense in _SENSES:
        value = sketch.get(sense)
        if value is None:
            continue
        if sense == "image":
            pixels = np.round(np.clip(value, 0.0, 1.0) * 255).astype(np.uint8)
            if pixels.shape != (FOVEA, FOVEA, 3):
                raise ValueError("a sketch holds what the centre of gaze saw; use NeuroGenesisBrain.look first")
            out[sense] = base64.b64encode(pixels.tobytes()).decode()
        else:
            out[sense] = [round(float(v), 3) for v in value]
    return out


def _unpack(packed: Mapping[str, Any]) -> Sketch:
    out: Sketch = {sense: None for sense in _SENSES}
    for sense, value in packed.items():
        if sense == "image":
            pixels = np.frombuffer(base64.b64decode(value), dtype=np.uint8).reshape(FOVEA, FOVEA, 3)
            image = pixels.astype(np.float32) / 255
            image[pixels == round(GROUND * 255)] = GROUND   # the ground is recognised by its exact shade
            out[sense] = image
        else:
            out[sense] = np.asarray(value, dtype=np.float32)
    return out
