"""
The new-world test (neurogenesis.against_llm) with a model behind vLLM on the same machine.

Same prompts, same errands, same marks and same files as `against_llm.benchmark model`, but every question and errand goes on by
itself, so that one that thinks for long does not hold up the others. `--think N` lets it think for up to N tokens before each
reply; in an errand it keeps its earlier thoughts, as Qwen advises. Without it the replies are greedy, as in the runs without a GPU.

    vllm serve Qwen/Qwen4-35B-A3B --served-model-name qwen4-35b-a3b ...
    python3 -m neurogenesis.against_llm.behind_vllm --keep /w/results/new_world --final --history all --parts talk home --think 12000
"""
from __future__ import annotations

import argparse
import json
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from neurogenesis.against_llm import days_of_talk as T, strange_home as H
from neurogenesis.against_llm.benchmark import _kept, journal_home

LOCK = threading.Lock()


class Model:
    def __init__(self, url, name, think):
        self.url, self.name, self.think = url, name, think
        self.bill = dict(calls=0, read=0, again=0, written=0, kept=0)
        self.cut = 0

    def ask(self, messages, most):
        more = ({"temperature": 1.0, "top_p": 0.95, "top_k": 20, "thinking_token_budget": self.think, "chat_template_kwargs": {"reasoning_effort": "high", "preserve_thinking": True}}
                if self.think else {"temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})
        body = {"model": self.name, "messages": messages, "max_tokens": most + self.think, "seed": 1, **more}
        for wait in (3, 10, 30, 60, None):
            try:
                with urllib.request.urlopen(urllib.request.Request(self.url + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=3000) as got:
                    reply = json.load(got)
                break
            except urllib.error.HTTPError as e:
                if e.code < 500 or wait is None:
                    raise RuntimeError(e.read().decode(errors="replace")[:500]) from None
            except OSError:
                if wait is None:
                    raise
            time.sleep(wait)
        used, choice = reply["usage"], reply["choices"][0]
        with LOCK:
            self.bill["calls"] += 1
            self.bill["read"] += used["prompt_tokens"]
            self.bill["again"] += (used.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
            self.bill["written"] += used["completion_tokens"]
            self.cut += choice["finish_reason"] == "length"
        said = choice["message"]
        thought = said.get("reasoning") or said.get("reasoning_content") or ""
        return re.sub(r"<think>.*?(</think>|$)", "", said.get("content") or "", flags=re.S).strip(), thought


def talk(model, seed, final, history, path, at_once):
    if path.exists():
        return
    days = T.make_days(seed, "FINAL" if final else "SECOND")
    shared = {"role": "system", "content": T.written_down(days, history)}

    def one(q):
        said = q.said[0] + T.what_is_here(q.here) + "".join("\n" + s for s in q.said[1:])
        return model.ask([shared, {"role": "user", "content": said}], 320)
    first = one(days.asked[0])                          # so that the shared beginning is read once
    with ThreadPoolExecutor(at_once) as pool:
        got = [first, *pool.map(one, days.asked[1:])]
    replies = [T.without_notes(r) for r, _ in got]
    path.write_text(json.dumps({"marks": T.marks(days, replies), "replies": replies, "raw": [r for r, _ in got], "thoughts": [t for _, t in got], "bill": model.bill}))


def errand(model, home, rules, asked, most_turns=50):
    """As in strange_home.run_errands, for one errand."""
    e = H.Errand(home, *asked)
    messages, told, nxt = [{"role": "system", "content": rules}], [], e.begin()
    while not e.over and e.turns < most_turns:
        messages.append({"role": "user", "content": nxt})
        reply, thought = model.ask(messages, 110)
        messages.append({"role": "assistant", "content": reply, **({"reasoning_content": thought, "reasoning": thought} if thought else {})})
        told.append((nxt, reply))
        nxt = e.do(reply)
        if [r for _, r in told].count(reply) > 2:
            nxt += "\nYou have done exactly this before. Do something else."
    return {"errand": asked, "right": bool(e.home.done), "turns": e.turns, "told": told, "thoughts": [m.get("reasoning", "") for m in messages if m["role"] == "assistant"]}


def at_home(model, seed, final, history, path, brain, per_kind, at_once):
    lived = json.loads(brain.read_text())
    errands = H.shown_errands([tuple(e) for e in lived["asked"]], per_kind)
    found = json.loads(path.read_text()) if path.exists() else {"done": [], "bill": {}}
    earlier = found["bill"]
    rest = [e for e in errands if e not in {tuple(d["errand"]) for d in found["done"]}]
    if not rest:
        return
    home = journal_home(seed, final)
    rules = H.rules(home, lived["journal"], history)
    model.ask([{"role": "system", "content": rules}, {"role": "user", "content": "Say ok."}], 5)    # the shared beginning is read once
    homes = [home.with_help() for _ in rest]
    with ThreadPoolExecutor(at_once) as pool:
        for job in as_completed([pool.submit(errand, model, h, rules, e) for h, e in zip(homes, rest)]):
            found["done"].append(job.result())
            found["bill"] = {k: v + earlier.get(k, 0) for k, v in model.bill.items()}
            right = {tuple(e["errand"]): e["right"] for e in found["done"]}
            found["marks"] = {}
            for e in errands:
                if e in right:
                    found["marks"].setdefault(e[0], []).append(right[e])
            path.write_text(json.dumps(found))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--keep", type=Path, required=True)
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--seeds", nargs="+", type=int)
    ap.add_argument("--parts", nargs="+", default=["talk", "home"])
    ap.add_argument("--history", default="all")
    ap.add_argument("--think", type=int, default=0)
    ap.add_argument("--errands", type=int, default=1, help="of each kind and home")
    ap.add_argument("--at-once", type=int, default=48)
    ap.add_argument("--homes-at-once", type=int, default=1)
    a = ap.parse_args()
    seeds = a.seeds or (range(1001, 1009) if a.final else [1, 2])
    who = f"{a.model}-bf16{'-thinks' if a.think else ''}"

    def one(part, seed):
        path = _kept(a.keep, a.final, part, who, seed, a.history)
        path.parent.mkdir(parents=True, exist_ok=True)
        model, began = Model(a.url, a.model, a.think), time.time()
        if part == "talk":
            talk(model, seed, a.final, a.history, path, a.at_once)
        else:
            at_home(model, seed, a.final, a.history, path, _kept(a.keep, a.final, part, "brain", seed), a.errands, a.at_once)
        marks = json.loads(path.read_text())["marks"]
        print(part, seed, a.history, f"think {a.think}", f"{100 * np.mean([np.mean(v) for v in marks.values()]):.1f}%", {k: round(float(np.mean(v)), 2) for k, v in marks.items()},
              model.bill, f"cut {model.cut}, {time.time() - began:.0f} s", flush=True)

    for part in a.parts:
        if part == "talk":
            for seed in seeds:
                one(part, seed)
        else:
            with ThreadPoolExecutor(a.homes_at_once) as pool:
                list(pool.map(lambda s: one("home", s), seeds))


if __name__ == "__main__":
    main()
