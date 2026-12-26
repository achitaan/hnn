"""The errands that the run which ran out of memory had not finished."""
import sys, re, json, home_text
from engine import Engine
done = {tuple(eval(m)) for m in re.findall(r"errand (\(.*?\)) (?:True|False)", open("/tmp/lm/final2.log").read())}
real = home_text.asked_there
def rest(s):
    first = {}
    for k, n in real(s)[0]: first.setdefault(k, n)
    return [(k, n) for k, n in first.items() if (s, k, n) not in done], None
home_text.asked_there = rest
seeds = range(1001, 1009); print("rest", [(s, *x) for s in seeds for x in rest(s)[0]], flush=True)
e = Engine("/tmp/lm/qwen3.5-9b-q4_K_M.gguf", slots=10, n_ctx=65536, threads=4)
print("rest done", json.dumps(home_text.exam(e, seeds, 1, True, [])), flush=True)
