"""
Asking about the world at large: the brain notices that it does not know, looks it up, says it, and remembers it.

    > what is the national flower of nepal ?       rhododendron .
    (good night, days go by, the library is closed)
    > tell me , what is nepal's national flower ?  rhododendron .
    > how do you know ?                            i read it three days ago , under " nepal " : ...

`LookingUp` goes around a conversation (`Talk` or `Mind`), as `Talk` goes around `Mind`: what is about the brain's own
world goes on to that conversation, word for word. `Elsewhere`, a spiking circuit, learned from sentences of both kinds
which is which. Fixed by hand: that it first asks its memory and only then the library, that it also looks up a question with an unknown
word in it that its own world left it lost at, and how it puts its answer.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Hashable, List, Optional, Sequence, Set

import numpy as np

from neurogenesis.conversation.conversation import LOST, NEW, Conversation, Listener, Reply
from neurogenesis.conversation.sorting import Sorter
from neurogenesis.library.encyclopedia import words_in
from neurogenesis.library.questions import plain
from neurogenesis.library.reader import Answer, Reader
from neurogenesis.library.reading import ASKING, what_is_asked
from neurogenesis.library.remembering import Finding, Findings, Knowing, asked_words
from neurogenesis.mind.recalling import ago

LOOK_UP = "look up"
OWN, AT_LARGE = "own", "at large"
NOTHING_FOUND = "i do not know , and i can not find it ."
DO_NOT_KNOW = "i do not know ."
_ORDER = re.compile(r"^(?:please |can you |could you )*(?:look up|look it up ,?|find out|read up on)\s*:?\s*", re.IGNORECASE)
_SOURCE = frozenset(("how do you know", "how do you know that", "where did you read that", "where did you read it", "who told you that", "who told you", "says who", "where is that from"))
_NO = re.compile(r"^no\s*,?\s*(?:it is|it was|it's|the answer is|that is)?\s*(.+?)\s*\.?$", re.IGNORECASE)


class _Roomy(Sorter):
    ROOMY = True


class Elsewhere:
    """Is this about things that the brain lives with, or a question about the world at large?"""

    LR = (0.10, 0.01)
    TELLING = 6          # words heard in fewer lessons count as strange

    def __init__(self, ear: Listener, seed: int = 0):
        self.ear, self.seed = ear, seed
        self.sorter = _Roomy((OWN, AT_LARGE), seed + 61, n_cues=2048, use_cpp=ear.model.backend == "cpp")
        self.heard: Set[str] = set()

    def _shape(self, text: str) -> List[str]:
        shape = []
        for w in words_in(text.lower()):
            sort = self.ear.sort_of(w)
            shape.append("<strange>" if sort == NEW else w if sort is None else f"<{sort}>")
        return shape

    def _cues(self, shape: Sequence[str]) -> List[Hashable]:
        shape = [w if w in self.heard else "<strange>" for w in shape]
        strange = sum(w == "<strange>" for w in shape)
        framed = ["<start>", *shape]
        return [("strange", min(strange, 5)), ("strange share", round(5 * strange / max(len(shape), 1))), ("length", min(len(shape) // 4, 5)), ("asks", shape[-1:] == ["?"]),
                *(("has", w) for w in shape), *(("pair", *p) for p in zip(framed, framed[1:]))]

    def learn(self, own: Sequence[str], at_large: Sequence[str]) -> None:
        lessons = [(self._shape(t), kind) for texts, kind in ((own, OWN), (at_large, AT_LARGE)) for t in texts]
        times = Counter(w for shape, _ in lessons for w in set(shape))
        self.heard = {w for w, n in times.items() if n >= self.TELLING}
        order = np.random.default_rng(self.seed + 290_000).permutation(len(lessons))
        for i, lr in zip(order, np.geomspace(*self.LR, len(order))):
            shape, kind = lessons[int(i)]
            self.sorter.practise([self._cues(shape)], [kind], lr)

    def has_strange(self, text: str) -> bool:
        return any(w.isalnum() and self.ear.sort_of(w) == NEW for w in words_in(text.lower()))

    def is_at_large(self, text: str) -> bool:
        words = words_in(text.lower())
        if not words or words[-1] in (".", "!") and not set(words) & set(ASKING):
            return False         # it is told something
        return self.sorter.sort([self._cues(self._shape(text))])[0][0] == AT_LARGE


class LookingUp:
    """`talk`: what takes everything that is about the brain's own world. `reader` None: there is no library here."""

    def __init__(self, talk: Any, elsewhere: Elsewhere, knowing: Knowing, reader: Optional[Reader] = None, findings: Optional[Findings] = None, seed: int = 0):
        self.talk, self.elsewhere, self.knowing, self.reader = talk, elsewhere, knowing, reader
        self.findings = findings if findings is not None else Findings(seed)
        self.last: Optional[Finding] = None        # what it answered last, if that was about the world at large
        self.day = 0
        self.looked_up = 0

    # -- One utterance ------------------------------------------------------------------
    def _library_turn(self, text: str) -> None:
        conversation = getattr(self.talk, "conversation", self.talk)
        if isinstance(conversation, Conversation):
            conversation.begin_turn(words_in(text.lower()))

    def say(self, text: str) -> Reply:
        text = text.strip()
        if self.last is not None:
            bare = " ".join(w for w in words_in(text.lower()) if w[0].isalnum())
            if bare in _SOURCE:
                self._library_turn(text)
                return Reply(self._source(self.last), LOOK_UP)
            told = _NO.match(text)
            if told and "?" not in text and len(told.group(1).split()) <= 8 and told.group(1).lower() not in ("no", "it is not", "that is wrong"):
                self._library_turn(text)
                return Reply(self._be_told(told.group(1)), LOOK_UP)
        question = _ORDER.sub("", text)
        if question == text and not self.elsewhere.is_at_large(text):
            self.last = None
            reply = self.talk.say(text)
            if reply.text != LOST or not text.endswith("?") or not self.elsewhere.has_strange(text):
                return reply                # else its own world has no answer, and it names something not of that world
        else:
            self._library_turn(text)
        return Reply(self._put(self.find_out(question)), LOOK_UP)

    def find_out(self, question: str, options: Sequence[str] = ()) -> Optional[Finding]:
        """From memory if it had this question before, or else from the library, and then it remembers. `options`: answers to choose from."""
        known = self.findings.recall(question)
        if known is not None and self.knowing.knows(question, known) and (not options or plain(known.answer) in map(plain, options)):
            self.last = known
            return known
        self.last = None
        if self.reader is None:
            return None
        self.looked_up += 1
        found: Optional[Answer] = self.reader.choose(question, options)[1] if options else self.reader.answer(question)
        if found is None:
            return None
        self.last = Finding(asked_words(question), what_is_asked(question).sort, found.text, found.title, found.line, self.day, found.sure)
        self.findings.keep(self.last)
        return self.last

    def _put(self, f: Optional[Finding]) -> str:
        if f is None:
            return NOTHING_FOUND if self.reader is not None else DO_NOT_KNOW
        return f"{f.answer} ." if f.sure else f"i am not sure . maybe {f.answer} ."

    def _source(self, f: Finding) -> str:
        when = ago(self.day - f.day)
        if not f.line:
            return f"you told me {when} ."
        under = f' , under " {f.title} "' if f.title else ""
        return f"i read it {when}{under} : {f.line}"

    def _be_told(self, answer: str) -> str:
        """It was wrong, and somebody says how it is: that is what it remembers from now on."""
        assert self.last is not None
        self.last = Finding(self.last.question, self.last.sort, answer, "", "", self.day, True)
        self.findings.keep(self.last)
        return f"okay , {answer} . i will remember that ."

    # -- Days ----------------------------------------------------------------------------
    def sleep(self) -> None:
        self.day += 1
        self.last = None
        self.talk.sleep()

    def start_over(self) -> None:
        self.last = None
        self.talk.start_over()

    def __getattr__(self, name: str) -> Any:
        if name == "talk":
            raise AttributeError(name)
        return getattr(self.talk, name)

    # -- Saving --------------------------------------------------------------------------
    def save(self, path: Path | str) -> None:
        """What it has to say about its own world is saved with `talk`; this keeps what it found out, and how it tells what is what."""
        path = Path(path)
        self.talk.save(path)
        self.findings.save(path)
        self.save_circuits(path)
        path.with_suffix(".days.json").write_text(json.dumps(self.day))

    def save_circuits(self, path: Path | str) -> None:
        e, k = self.elsewhere, self.knowing
        np.savez_compressed(Path(path).with_suffix(".elsewhere.npz"), elsewhere=e.sorter.net.syn_weight, knowing=k.sorter.net.syn_weight, meta=json.dumps({
            "seed": e.seed, "elsewhere": e.sorter.state(), "heard": sorted(e.heard), "knowing seed": k.seed, "knowing": k.sorter.state(), "idle": sorted(k.idle)}))

    @classmethod
    def load(cls, path: Path | str, talk: Any, ear: Listener, reader: Optional[Reader] = None) -> "LookingUp":
        path = Path(path)
        with np.load(path.with_suffix(".elsewhere.npz"), allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            elsewhere, knowing = Elsewhere(ear, meta["seed"]), Knowing(meta["knowing seed"])
            elsewhere.sorter.restore(meta["elsewhere"], data["elsewhere"])
            knowing.sorter.restore(meta["knowing"], data["knowing"])
            elsewhere.heard, knowing.idle = set(meta["heard"]), set(meta["idle"])
        out = cls(talk, elsewhere, knowing, reader, Findings.load(path))
        days = path.with_suffix(".days.json")
        out.day = json.loads(days.read_text()) if days.exists() else 0
        return out
