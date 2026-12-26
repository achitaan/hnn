"""
Language models to talk with: one on this machine, or one behind an API.

All chats of a `Chats` begin with the same words (`share`), and many go on side by side. Both kinds keep a `Bill`:
what an API would charge for, if every turn sends the whole chat again, as APIs without a memory of their own need it.
So a run on this machine tells what the same run costs elsewhere.

`Local` runs a GGUF file with llama.cpp (`pip install llama-cpp-python`), and is not needed for anything else.
`Remote` speaks the chat protocol that most providers share (POST {url}/chat/completions). It takes its key from an environment
variable, is the only thing here that can cost money, and stops before `most_dollars` is spent.
"""

from __future__ import annotations

import ctypes
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Protocol, Tuple

import numpy as np


@dataclass
class Bill:
    """`again` is the part of `read` that was sent in an earlier turn already; most providers charge less for it.
    `kept` is the part that was put aside for the next turn, where that costs a quarter more than reading (`Remote.mark`)."""
    calls: int = 0
    read: int = 0
    again: int = 0
    written: int = 0
    kept: int = 0

    def dollars(self, reading: float, writing: float, reading_again: Optional[float] = None) -> float:
        """Prices are for a million tokens."""
        cheaper = reading if reading_again is None else reading_again
        return ((self.read - self.again + 0.25 * self.kept) * reading + self.again * cheaper + self.written * writing) / 1e6

    def as_dict(self) -> Dict[str, int]:
        return asdict(self)


class Chats(Protocol):
    name: str
    at_once: int
    bill: Bill

    def share(self, text: str) -> None:
        """What every chat begins with from now on. Ends all chats."""

    def say(self, said: Dict[int, str], most: int, stop: Optional[str] = None) -> Dict[int, str]:
        """Go on with these chats (numbers below `at_once`), or begin them. Returns the replies, of up to `most` tokens."""

    def over(self, chat: int) -> None:
        """Forget this chat; its number can be used for another."""


class Local:
    """
    Greedy replies of a GGUF model. The shared beginning is read once. `size` is how many tokens fit in all chats together.
    `THINKS_NOT` is how Qwen3 and Qwen3.5 are told to answer at once, `THINKS_NOT_4` how Qwen4 is. The big table of word pairs that Qwen4 looks
    things up in stays on the disk, so that the rest fits in memory. Of a model in several files, give the first.
    """
    THINKS_NOT = "<think>\n\n</think>\n\n"
    THINKS_NOT_4 = "<think></think>"

    def __init__(self, path: str, at_once: int = 8, size: int = 32_768, threads: Optional[int] = None, batch: int = 1024):
        import llama_cpp as C
        self.C, self.at_once, self.batch_size = C, at_once, batch
        self.name = re.sub(r"(-\d+-of-\d+)?\.gguf$", "", os.path.basename(path))
        self.thinks_not = self.THINKS_NOT_4 if self.name.lower().startswith("qwen4") else self.THINKS_NOT
        C.llama_backend_init()
        self._quiet = C.llama_log_callback(lambda *_: None)
        C.llama_log_set(self._quiet, ctypes.c_void_p(0))
        m = C.llama_model_default_params()
        m.load_mode, m.lazy_mode = C.LLAMA_LOAD_MODE_MMAP, C.LLAMA_LAZY_MODE_ON
        self.model = C.llama_model_load_from_file(path.encode(), m)
        self.vocab = C.llama_model_get_vocab(self.model)
        self.n_words = C.llama_vocab_n_tokens(self.vocab)
        self.parameters = int(C.llama_model_n_params(self.model))
        p = C.llama_context_default_params()
        p.n_ctx, p.n_batch, p.n_ubatch, p.n_seq_max, p.kv_unified = size, batch, 512, at_once + 1, True
        p.n_threads = p.n_threads_batch = threads or os.cpu_count() or 1
        self.context = C.llama_init_from_model(self.model, p)
        if not self.context:
            raise MemoryError(f"no room for {size} tokens")
        self.memory = C.llama_get_memory(self.context)
        self.batch = C.llama_batch_init(batch, 0, 1)
        self.bill = Bill()
        self._shared, self._shared_billed = 0, False
        self._at: Dict[int, int] = {}

    def tokens(self, text: str) -> List[int]:
        raw = text.encode()
        out = (self.C.llama_token * (len(raw) + 8))()
        n = self.C.llama_tokenize(self.vocab, raw, len(raw), out, len(out), False, True)
        return list(out[:n])

    def _text(self, tokens: List[int]) -> str:
        out = b""
        for t in tokens:
            piece = ctypes.create_string_buffer(256)
            size = self.C.llama_token_to_piece(self.vocab, t, piece, 256, 0, False)
            out += piece.raw[:max(size, 0)]
        return out.decode(errors="replace")

    def _read(self, rows: List[Tuple[int, int, int, bool]]) -> List[np.ndarray]:
        """(token, place, chat, whether to go on from here); what comes next for those, in order."""
        found = []
        for start in range(0, len(rows), self.batch_size):
            part, b = rows[start:start + self.batch_size], self.batch
            b.n_tokens = len(part)
            for i, (token, at, chat, wanted) in enumerate(part):
                b.token[i], b.pos[i], b.n_seq_id[i], b.logits[i] = token, at, 1, int(wanted)
                b.seq_id[i][0] = chat
            if self.C.llama_decode(self.context, b) != 0:
                raise MemoryError("the chats have become too long for the size that was set")
            found += [np.ctypeslib.as_array(self.C.llama_get_logits_ith(self.context, i), (self.n_words,)).copy() for i, r in enumerate(part) if r[3]]
        return found

    def share(self, text: str) -> None:
        self.C.llama_memory_clear(self.memory, True)
        self._at.clear()
        effort = "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n" if self.thinks_not == self.THINKS_NOT_4 else ""
        tokens = self.tokens(f"{effort}<|im_start|>system\n{text}<|im_end|>\n")
        self._read([(t, i, 0, False) for i, t in enumerate(tokens)])
        self._shared, self._shared_billed = len(tokens), False

    def over(self, chat: int) -> None:
        self._at.pop(chat, None)
        self.C.llama_memory_seq_rm(self.memory, chat + 1, -1, -1)

    def say(self, said: Dict[int, str], most: int, stop: Optional[str] = None) -> Dict[int, str]:
        rows: List[Tuple[int, int, int, bool]] = []
        for chat, text in said.items():
            new = chat not in self._at
            if new:
                self.over(chat)
                self.C.llama_memory_seq_cp(self.memory, 0, chat + 1, -1, -1)
                self._at[chat] = self._shared
                again = self._shared if self._shared_billed else 0
                self._shared_billed = True
            else:
                again = self._at[chat]
            tokens = self.tokens(f"{'' if new else '<|im_end|>' + chr(10)}<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n{self.thinks_not}")
            rows += [(t, self._at[chat] + i, chat + 1, i == len(tokens) - 1) for i, t in enumerate(tokens)]
            self._at[chat] += len(tokens)
            self.bill.calls += 1
            self.bill.read += self._at[chat]
            self.bill.again += again
        out: Dict[int, List[int]] = {chat: [] for chat in said}
        going, nxt = list(said), self._read(rows)
        for _ in range(most):
            on = []
            for chat, likely in zip(going, nxt):
                token = int(np.argmax(likely))
                if self.C.llama_vocab_is_eog(self.vocab, token):
                    continue
                out[chat].append(token)
                self.bill.written += 1
                if stop is None or stop not in self._text(out[chat]).lstrip():
                    on.append((chat, token))
            going = [chat for chat, _ in on]
            if not going:
                break
            nxt = self._read([(token, self._at[chat], chat + 1, True) for chat, token in on])
            for chat in going:
                self._at[chat] += 1
        return {chat: self._text(tokens).strip() for chat, tokens in out.items()}


class Remote:
    """`more` goes into every request as it is, such as {"enable_thinking": False}."""
    WAITS = (2, 5, 15, 30, 60)

    def __init__(self, url: str, model: str, *, most_dollars: float, prices: Tuple[float, float, float], key: str = "LLM_API_KEY",
                 at_once: int = 8, more: Optional[Dict[str, Any]] = None, thinks: int = 0, mark: bool = False):
        """
        `prices` for a million tokens read, read again and written. `thinks`: tokens that a reply may take on top, to think.
        `mark`: ask for the shared beginning, and for each chat so far, to be kept, in the way of Alibaba Cloud and others. That is
        then much cheaper to read again.
        """
        if not os.environ.get(key):
            raise ValueError(f"put the key for {url} into the environment variable {key}")
        self.url, self.name, self.at_once, self.thinks = url.rstrip("/") + "/chat/completions", model, at_once, thinks
        self.most_dollars, self.prices, self.more, self._key = most_dollars, prices, more or {}, key
        self.mark = mark
        self.bill = Bill()
        self._shared: List[Dict[str, str]] = []
        self._chats: Dict[int, List[Dict[str, str]]] = {}
        self._lock = threading.Lock()

    def share(self, text: str) -> None:
        self._shared = [{"role": "system", "content": text}]
        self._chats.clear()

    def over(self, chat: int) -> None:
        self._chats.pop(chat, None)

    def spent(self) -> float:
        reading, again, writing = self.prices
        return self.bill.dollars(reading, writing, again)

    def _ask(self, messages: List[Dict[str, str]], most: int, stop: Optional[str]) -> str:
        with self._lock:                 # what this one may cost, with 3 letters to a token, is counted before it is sent
            likely = (sum(len(m["content"]) for m in messages) / 3 * self.prices[0] + (most + self.thinks) * self.prices[2]) / 1e6
            if self.spent() + likely * self.at_once > self.most_dollars:
                raise RuntimeError(f"stopped: ${self.spent():.2f} of ${self.most_dollars:.2f} is spent")
        if self.mark:
            marked = lambda m: {**m, "content": [{"type": "text", "text": m["content"], "cache_control": {"type": "ephemeral"}}]}
            messages = [marked(messages[0]), *messages[1:-1], marked(messages[-1])]
        body = {"model": self.name, "messages": messages, "max_tokens": most + self.thinks, "temperature": 0, **({"stop": [stop]} if stop else {}), **self.more}
        request = urllib.request.Request(self.url, json.dumps(body).encode(), {
            "Content-Type": "application/json", "Authorization": f"Bearer {os.environ[self._key]}"})
        for wait in (*self.WAITS, None):
            try:
                with urllib.request.urlopen(request, timeout=600) as got:
                    reply = json.load(got)
                break
            except urllib.error.HTTPError as e:
                if wait is None or e.code not in (408, 409, 429) and e.code < 500:
                    raise RuntimeError(f"{self.name} answered {e.code}: {e.read().decode(errors='replace')[:300]}") from None
            except (urllib.error.URLError, TimeoutError):
                if wait is None:
                    raise
            time.sleep(wait)
        used = reply.get("usage") or {}
        with self._lock:
            self.bill.calls += 1
            self.bill.read += used.get("prompt_tokens", 0)
            details = used.get("prompt_tokens_details") or {}
            self.bill.again += details.get("cached_tokens") or 0
            self.bill.kept += details.get("cache_creation_input_tokens") or 0
            self.bill.written += used.get("completion_tokens", 0)
        said = reply["choices"][0]["message"].get("content") or ""
        return re.sub(r"<think>.*?(</think>|$)", "", said, flags=re.S).strip()

    def say(self, said: Dict[int, str], most: int, stop: Optional[str] = None) -> Dict[int, str]:
        for chat, text in said.items():
            self._chats.setdefault(chat, list(self._shared)).append({"role": "user", "content": text})
        with ThreadPoolExecutor(max(1, min(self.at_once, len(said)))) as pool:
            replies = list(pool.map(lambda chat: self._ask(self._chats[chat], most, stop), said))
        for chat, reply in zip(said, replies):
            self._chats[chat].append({"role": "assistant", "content": reply})
        return dict(zip(said, replies))


def ask_each(chats: Chats, texts: List[str], most: int, stop: Optional[str] = None) -> List[str]:
    """One question to a chat of its own each."""
    out: List[str] = []
    for start in range(0, len(texts), chats.at_once):
        part = dict(enumerate(texts[start:start + chats.at_once]))
        out += chats.say(part, most, stop).values()
        for chat in part:
            chats.over(chat)
    return out
