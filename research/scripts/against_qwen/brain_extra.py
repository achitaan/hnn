import sys, json, copy, re; sys.path.insert(0, '/tmp/lm')
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import tasks as T
from neurogenesis.mind.benchmark import get_mind, JOINED
from neurogenesis.conversation.benchmark import evaluate, talker
from neurogenesis.transformer.fair_benchmark import untold_learners, ask
from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer
def job(a):
    part, seed = a; m = get_mind(seed, JOINED, Path('/tmp/neurogenesis_brains')); model = m.model
    if part == 'which':
        hits = {}
        for kind, scene, q, t in T.which_one(seed):
            r = model.think_and_generate(f"i see a {' , a '.join(scene)} . {q} .", max_gen_tokens=1); hits.setdefault(kind, []).append(int(r.attended_slot == t))
        out = hits
    elif part == 'talk':
        out = evaluate(talker(m), seed, "final", 6)
    elif part == 'untold':
        fold = seed % 4; held, qs = T.never_told(seed, fold)
        for i, (learner, h) in enumerate(untold_learners(model, seed)):
            if i == fold: assert h == held; out = ask(learner, qs); break
    elif part == 'science':
        out = {}
        for which, n in (("Easy", 200), ("Challenge", 100)):
            by_judging = []; by_saying = []
            for q, opts, ans in T.science(which, n):
                clean = lambda s: " ".join(re.findall(r"[a-z0-9']+", s.lower()))
                s = m.judge([f"{clean(q)} {clean(o)} ." for o in opts]); by_judging.append(int(np.argmax(s)) == ans)
            out[which] = {"judging": float(np.mean(by_judging))}
    return part, seed, out
if __name__ == '__main__':
    seeds = [int(s) for s in sys.argv[2].split(',')]; parts = sys.argv[1].split(',')
    with ProcessPoolExecutor(int(sys.argv[3])) as p:
        for r in p.map(job, [(q, s) for q in parts for s in seeds]):
            open(sys.argv[4], 'a').write(json.dumps(r) + '\n'); print(r[0], r[1], str(r[2])[:300], flush=True)
