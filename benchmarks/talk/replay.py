"""Reproduce ten-day trials from the HNN checkout using local model servers.

See docs/talk-replay.md. The setting names the marks to check. For an HNN
run, set PYTHONPATH to the root of the revision being tested. No weights
or source code are selected by this script. Only marks are written.
"""

import argparse
import hashlib
import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

from neurogenesis.against_llm import days_of_talk as t
from neurogenesis.family.talk import Talk
from neurogenesis.mind.benchmark import JOINED, get_mind
from neurogenesis.mind.one_brain_benchmark import get_speaker
from neurogenesis.mind.recalling import learn_to_recall

BRAINS = ("original", "updated", "phrasing", "recall")
MODELS = ("direct", "thinking", "small_direct", "small_thinking")
RESULTS = Path(__file__).resolve().parents[2] / "results" / "talk_replay_dev.json"


def brain_answers(days, seed, root):
    mind = get_mind(seed, JOINED, root)
    if mind.recaller is None:
        learn_to_recall(mind, seed)
    return t.brain_replies(Talk(mind, get_speaker(seed, root)), days)


def user_message(q):
    return q.said[0] + t.what_is_here(q.here) + "".join("\n" + s for s in q.said[1:])


def model_answers(days, setting):
    small = setting.startswith("small")
    think = setting.endswith("thinking")
    options = dict(model="eval", seed=1, max_tokens=320)
    if think:
        options.update(max_tokens=4416, temperature=1.0, top_p=0.95, top_k=20, thinking_token_budget=4096)
        if small:
            options.update(chat_template_kwargs={"enable_thinking": True}, presence_penalty=1.5)
        else:
            options.update(chat_template_kwargs={"reasoning_effort": "high", "preserve_thinking": True})
    else:
        options.update(temperature=0.0, chat_template_kwargs={"enable_thinking": False})

    shared = {"role": "system", "content": t.written_down(days, "all")}

    def ask(q):
        content = user_message(q)
        messages = [shared, {"role": "user", "content": content}]
        body = json.dumps(dict(options, messages=messages)).encode()
        req = Request("http://127.0.0.1:9846/v1/chat/completions", body, {"Content-Type": "application/json"})
        with urlopen(req, timeout=900) as c:
            result = json.load(c)["choices"][0]
        answer = re.sub(
            r"<think>.*?(</think>|$)", "", result["message"].get("content") or "", flags=re.S
        ).strip()
        return t.without_notes(answer), result["finish_reason"]

    warm = 0 if small and think else 1
    initial = list(map(ask, days.asked[:warm]))
    with ThreadPoolExecutor(120 if not warm else 96) as pool:
        results = initial + list(pool.map(ask, days.asked[warm:]))
    print(setting, Counter(v[1] for v in results))
    return [r[0] for r in results]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("setting", choices=BRAINS + MODELS)
    p.add_argument("--brains", type=Path, help="Training directory containing minds/ and speakers/")
    p.add_argument("--results", type=Path, default=RESULTS)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, nargs="+", choices=range(1, 5), default=list(range(1, 5)))
    p.add_argument("--wordings", nargs="+", choices=("SECOND", "THIRD"), default=None)
    args = p.parse_args()
    brain = args.setting in BRAINS
    if brain and args.brains is None:
        p.error("Specify --brains for HNN")
    if args.output.exists():
        p.error("Output already exists")
    archived = json.loads(args.results.read_text())
    if args.wordings is None:
        args.wordings = [k for k, rows in archived["sets"].items() if args.setting in rows[0]["marks"]]
    if not args.wordings or any(args.setting not in archived["sets"][w][0]["marks"] for w in args.wordings):
        p.error("No comparison for that setting and wording")
    out = {}
    for version in args.wordings:
        for seed in args.seed:
            days = t.make_days(seed, version)
            ref = next(r for r in archived["sets"][version] if r["seed"] == seed)
            if ref["history_sha256"] != hashlib.sha256(json.dumps(days.talks).encode()).hexdigest():
                raise ValueError("Different history")
            replies = brain_answers(days, seed, args.brains) if brain else model_answers(days, args.setting)
            if len(replies) != len(days.asked):
                raise ValueError("Missing answers")
            row = {k: "".join(str(int(m)) for m in marks) for k, marks in t.marks(days, replies).items()}
            out[f"{version}-{seed}"] = row
            print(
                args.setting,
                version,
                seed,
                sum(v.count("1") for v in row.values()),
                "exact match",
                row == ref["marks"][args.setting],
                flush=True,
            )
    with args.output.open("x") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
