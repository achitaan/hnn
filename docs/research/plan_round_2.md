# The plan of round 2: one brief per line of work

Written on 24 December 2026 before the work, with notes added as results came in. It became PRs 39 to 50. What came out is in section 6 of `AGENTS.md`; where a figure differs, that one is newer. Branches named here may be gone.

Start lines 1 to 5 now, side by side. Start 6 to 8 only after the check described under "The check".

## For every line (part of each brief)
- **Aim:** a small, strong brain that acts like a human and does better with tools and people around it. It is a project for fun.
- **Start from** PR 33's branch `claude/project-thread-inrpor` (385b8fc) with `claude/project-thread-dp5weu` (PR 39) merged in. When the join of PRs 33 and 36 reaches main, merge main into your branch.
- **Shared forms** are in `neurogenesis/shared/` (PR 39): `Diary`/`Episode`, the interfaces `Outcomes`, `WordMeanings`, `Home`, and `scoring.py`. If one doesn't fit, tell the lines that use it before changing it; line 3 owns `experience.py` and `Outcomes`, line 4 `WordMeanings`, line 1 `Home`, line 2 `scoring.py`.
- **Only edit files your line owns.** Otherwise add new files.
- **Rules in AGENTS.md section 2 hold:** no backpropagation, no simultaneous spikes, Dale's law, no looking up the world's truth at inference (`CONCEPT_SPECS`), same results in C++ and Python, locked tests untouched.
- **Measuring:** tune on seeds 1-4; run seeds 1001-1008 once, at the end, with fresh wordings, since several FINAL sets are used up. Compare brain by brain with `scoring.paired`. An existing skill counts as worse only if the whole interval lies below a loss of 2 points; report every loss anyway.
- **Say what is learned and what is written by hand.** Joining two stores by hand is fine but is "wiring", not evidence that the brain learns more.
- Raising a practice brain takes about 8 to 10 minutes with 3 at once. Set `OPENBLAS_NUM_THREADS=1`.
- Deliver one pull request, with gains, losses and what did not work.

## Line 1. Build a home to live in
**Why:** today's home (`world/home_world.py`) only changes how warm things are, and has no tools and nobody to ask.
**Do:** a new `world/living_home.py` that fulfils `Home`. Don't change `home_world.py`, because the present `Actor` builds its network from its constants.
- Rooms, locked cupboards and slips as in `HomeWorld.large`. Things have all 24 sensations, and what happens to them follows `world.events.happen`.
- Stove, freezer and sink are things that can be seen and named. Using one heats, cools or soaks. Putting down and dropping are different acts.
- Tools lie about as things: thermometer, scales, sound meter (dials as in `world/workbench.py`), one tool that can break and one toy that means nothing.
- A person in the home names things, and answers simple questions from set phrases. They can be set to be wrong a given share of the time.
- A notebook can be carried and read.
- Tasks of graded difficulty: fetch; fetch and change; two changes in a row; tasks where senses are too rough and a tool is needed; tasks where only the person or the notebook knows. Each comes with a hand-written plan that knows everything (upper limit) and random acts (lower limit).
**Owns:** `world/living_home.py`, `Home`.
**Done when:** the all-knowing plan does at least 95% of tasks and random acts under 20%, on every kind of task. For tasks that need a tool, person or notebook, the plan without them must do clearly worse. Push a first usable version early, since lines 2, 3, 5, 7 and 8 use it.
**Depends on:** nothing.

## Line 2. Measure help, and what carries over
**Why:** no score today measures the aim.
**Do:** two benchmarks.
1. *Help score (the main score):* tasks done in the living home with tools, notebook and person, minus the same brain without them. Also with a broken tool and with a person who is wrong a quarter of the time; a good brain falls back towards its score without help, not below it.
2. *What carries over:* teach something in one skill, test another, with `scoring.carried_over` and its controls (never taught, taught directly, taught wrongly, shared store wiped), plus an equally long lesson about something else, the loss in the skill it came from, and how many lessons the second skill saves. Test on things not used in the lesson. Label every direction "wiring" or "learned".
   - Regression only, works today: a word told in talk, used in talk, planning and fetching.
   - Wiring: a word told in talk, used for comparing.
   - Learned: an invented comparing word heard on the workbench, then its quality in talk; the stove used at home, then "how do i make it hot ?" and what heating does to things never heated (melts, dries); things heated on the workbench, then acting at home.
   - Later: a place lived in, then "where is the stove ?"; a tool learned on the bench, used on an errand.
**Known today** (3 practice brains, script [`what_carries_over_today.py`](../../research/scripts/carry_over/README.md)): told words are used rightly 100% of the time in talk, planning and fetching, 57% in comparing (guessing 50%). Asked "where is the stove ?" it says "what does stove mean ?".
**Owns:** new `neurogenesis/benchmarks/help_benchmark.py` and `carry_over_benchmark.py`, `shared/scoring.py`.
**Done when:** both run on PR 33's brain and its scores are recorded as the starting line. Begin with carrying over, which needs no new home; take line 1's first version for the help score.
**Depends on:** line 1 for the help score only.

## Line 3. One diary that both learners of cause and effect learn from
**Why:** `Consequences` (what heating does, `brain/consequences.py`) and `ConsequenceNet` (what acts do at home, `brain/acting.py`) never see each other's experience.
**Do, in this order:**
1. Write episodes to a `Diary` from play on the workbench, "make it ...", play at home and errands. Give both learners the `Outcomes` interface and let them learn from the diary, with replay.
2. *The slice that decides the round:* a brain that has only ever used the stove at home, with no heating on the workbench, is asked "how do i make it hot ?". An answer is right if carrying it out makes the thing hot, whatever words name the act. No hand-written table may say that using the stove is heating; it must come from the diary. Today's home only changes warmth, so whether it also foresees that things melt or dry waits for line 1's first version. Then the other way round, from workbench to home.
3. Keep learning switched on after upbringing (`learn_skill` turns it off for acting) and measure forgetting.
4. Side bet, at most a third of the effort: a single learner for both. Known: ConsequenceNet's rule foresees 22-23% in the graded world against 91% for Consequences; the reverse is untested. Consequences pairs one feeling with one event, has room for 8 events, and cannot learn "locked, and holding a coin". If it doesn't match both, drop it and say so.
**Owns:** `brain/consequences.py`, `brain/acting.py`, `mind/mind.py` (for the slice), `shared/experience.py`, `Outcomes`.
**Done when:** the slice is scored with the controls of line 2, on 8 final seeds, whichever way it comes out.
**Depends on:** nothing to start; line 1's first version for melting and drying. Agree on the controls with line 2.

## Line 4. One meaning for words about qualities, comparisons and changes
**Why:** "hot" (`Listener.meaning`), "hotter" (`ToolUser.words`) and "heat" (event words) are learned and kept apart. Told that "plomy" means hot, the brain compares by it at close to chance (57%).
**Do:** a store that fulfils `WordMeanings`, over the 24 sensations and changes in them. It learns from pointing, comparing, watching changes and being told. Talk, comparing and events then ask it. A word heard only in comparing ("this one is more plomy") should work in talk, and the other way round.
**Leave out:** nouns, places, colours and verbs of movement. They rest on pictures and films, not on the 24 sensations, and stay in the everyday words of PR 38. `ToolUser` also has a 25th quality, how many there are; keep it working.
**Owns:** new `shared/words.py`, `brain/tool_use.py`, `conversation/conversation.py` (meanings only), `WordMeanings`.
**Done when:** both directions between comparing and talk are scored with controls, and talk, wishes and tools lose nothing.
**Depends on:** nothing. PR 36 also changed `conversation.py`, so keep changes there small.

## Line 5. Think two steps ahead, and understand "not"
**Why:** these are what tasks at home will fail on. First plans that need two steps work 52% of the time (varying by about 15 points between brains), and wishes with something unwanted ("not sweet") are understood 46% of the time in fresh wordings, though 100% in the practice ones.
**Do:** a planner that works with anything that fulfils `Outcomes`. It uses how sure each step is, prefers plans that can be checked on the way, acts, feels, and plans again. Known: trying and planning again reaches 97% within 8 events, so ask first why the first plan fails: a wrong forecast or a wrong search. For "not", find out why fresh wordings fail before adding any lesson; lessons on wordings alone have repeatedly gained only on practice wordings. PR 34 learned "not" from pointing, and may carry over.
**Owns:** new `brain/planning.py`, `transformer/reasoning.py`, `transformer/trying.py`, `conversation/goals.py`.
**Done when:** both are measured on 8 final seeds with fresh wordings.
**Depends on:** nothing. Needs a forecast's sureness from line 3 later; use a stand-in until then.

## The check, before lines 6 to 8
Look at lines 3 and 4 together. If at least one *learned* direction carries over with all controls, go on. If neither does, stop: sharing experience is not the lever, and the plan needs rethinking. Lines 1, 2 and 5 are useful either way.

### Verdict, 2026-12-24 21:10 UTC: passed
Judged from PR 43's result files and code, not only its summary.
- **Cleanest evidence:** words for weight, for which the brain had no word it could match them to, heard only in comparing, then right in talk 99.1% (never taught 0%, wrong lessons 35.7%, 8 final seeds). The same figure stood in the first final run.
- **The second final run does not matter for this.** Rows ending in talk, plans, wishes and events are the same in both runs. Only rows ending in comparing changed, and they passed the controls in the first run too, though low (45 to 62%).
- **What it does not show:** the lessons were given straight to the word store, 25 per word, not picked up in talk or at home. Plans and wishes work by matching a new word to a known one. One row of links for all settings is built in, and it is numbers, not spiking neurons. So it shows shared word meanings, not yet shared experience. That is line 3, whose stove test looks good (100% on 8 final seeds, 21% after a stove with random warmth, 0% wiped, by its own checklist) but has no pull request yet.
- **Start line 8 now, line 7 when line 3's pull request is open, line 6 when PRs 41, 38 and 37 are in main and lines 3 and 5 have reported.**

### Addition, 21:25 UTC: experience, from line 3 (PR 44)
Read from its result files, 8 final seeds.
- **Home to talk: carries over, all controls passed.** Living home, 11 qualities: 70.9% of plans work (never played 0, a home where the stove acts at random 17.0, wiped 0, direct lessons 75.3).
- **Workbench to home: not shown.** 40.5% against 29.7% without the workbench, but only 8.6 points over false workbench lessons, interval -3.3 to 20.5.
- What each act does, where and to what is learned. That it reaches talk is wiring: the learner behind talk now reads the same diary.
- Line 7 has started. Line 5 has reported (PR 45), and PRs 38 and 37 are in main, so line 6 has started.

## Line 6. Put it together
**Base: main at c9de28d** (406 tests passed there, by the merging thread's report). It is one codebase, not one brain: `gpt-talk` learns from corrections, `gpt-talk --every-skill` does not, and the everyday things live in `neurogenesis.grounding.whole`.
- **Score first.** No skill was scored again after PR 46, so measure the old skills on main before joining anything. Otherwise losses can't be told from what the merge did.
- Trial merges with c9de28d (text only, no tests): PR 45 and PR 39 clean; PR 44 conflicts in `mind/mind.py`; PR 43 in AGENTS.md, `conversation/conversation.py` and `mind/mind.py`; PR 42 in AGENTS.md. PR 39 is already contained in PRs 40 and 42 to 45.
- Not in main: the last 6 commits of PR 25 (sentences no longer breaking off, sentence building from real speech; conflicts in AGENTS.md and `conversation/conversation.py`). Optional, after the join is scored, as a step of its own.
Bring lines 3, 4 and 5 into the joined brain on main (talk, everyday words and corrections included). Only this line edits `mind/` then, and `grounding/whole.py`. Record what each old skill loses, how many neurons and synapses the brain has, and how much is still decided by hand. Smaller at equal scores is a gain.
- Known conflicts: PR 43 with PR 41 in `conversation/conversation.py`, `mind/mind.py` and AGENTS.md; PR 43 with line 3's branch in `mind/mind.py`. Line 4 reads `model.consequences.lived`; check it against line 3's diary. PR 44 conflicts with main in `mind/mind.py` and with PR 42 in AGENTS.md.
- `learn_everything` does not call `learn_from_diary` yet, and learning at home is off unless `learn_skill(..., go_on=True)`. Join both here.
- PR 44's whole suite was not repeated after its last fix (31 related tests were), nor run for PR 39. Run it on the joined brain.
- Repeat both tests of carrying over on the joined brain, with words and experience picked up *in ordinary talk and at home*, not handed to the store.
- Learning from corrections and the brain with every skill have never been raised as one. Do that here.
- **From line 5 (PR 45, head a3816cd, 8 final seeds):** first two-step plans 46.8 to 70.0%, "why" 79.2 to 87.9% in reasoning's own test, wishes with something unwanted in fresh sentences 3.1 to 66.3%. Textual merges are clean with main, PR 43 and the PR 38/37 branch; with PRs 42 and 44 only AGENTS.md conflicts. No test was run on any of these merges.
  - Connect the planner in `mind/mind.py`: "how" and "why" still call `consequences.ways_to`; use `reasoning.plans_for` there. PR 44 calls `ways_to` too and adds a third field, `needs`, to steps: check that the planner keeps it.
  - It claims a plan too often: impossible goals admitted fell from 70.9 to 48.7%. Plans trusted at least 90% worked 87.5% of the time, those below 50% only 30.8%, so try saying "i do not know" (or asking) below a trust chosen on seeds 1-4. Report both numbers, plans that work and impossible goals admitted.
  - Joined, "why" may have slipped (88.8 to 79.2%, interval -21.7 to +2.5) because such questions go to the wrong skill, and "how" 97.2 to 95.3%. Measure right skill for "why", "how" and "make" after teaching the wish lessons again. Relearning alone moves these by several points, so compare against a brain relearned with the old lessons.
  - Two wanted qualities apart: 83.5 to 66.7% through the new circuit (level with before, 68.5%). 3 of 16 wordings with "not" never work.
  - A plan takes about a second instead of a few hundredths. Record it.
  - `held_out_not.FINAL` is used up: write new sentences before tuning "not".
  - The planner changed nothing on errands in the living home (3 practice brains), so don't expect the help score to rise from it.
- Watch "make it ..." (it fell when PRs 33 and 36 were joined, and was repaired) and where something was said to be put (90.4 instead of 100).
**Depends on:** nothing more. PRs 41, 38 and 37 are in main (c9de28d, PR 46), and lines 3, 4 and 5 have reported (PRs 44, 43, 45).

## Line 7. Live and learn alone
In the living home, with no lessons: it picks its own goals by what it can almost do, asks when stuck, and sleeps on the day. Score: tasks never practised, by days lived, against random play and against practising a fixed list. Watch old skills for forgetting.
- Start from PR 44's branch `claude/project-thread-g2q4oy` with PR 42 merged in (one conflict, in AGENTS.md: keep both sides). Don't edit `mind/mind.py`: give line 6 what has to be called there.
- Learning at home is off by default: use `learn_skill(..., go_on=True)` and `learn_from_diary`. Go over the diary at night: without it home goals fell 3.0 points, with it 0.4 (12 practice homes).
- `LearnedOutcomes` in `brain/outcomes.py` gives forecasts with sureness; steps from `way_to` have a third field, `needs`.
- Don't count on the workbench helping at home (not shown). Two-step plans work 45.9% of the time from home experience.
- Where there is room: errands with two changes are done 46% of the time, with one change 72.5%. Better planning did not help there; many failures are things given though not cold or sharp enough. So let it learn from whether the person accepts a thing.
- Words should be learned by living as well: what the person says while something is shown or changes goes to line 4's store.
**Owns:** new `brain/living.py`. **Depends on:** line 3's pull request; line 1 is done (PR 40).

## Line 8. Choose what helps
Answer, look again, fetch a tool, open the notebook, ask the person, or try it: chosen by learned value, for all skills alike, growing from `ValueCircuit` in `brain/tool_use.py`, where it is now learned separately for comparing and describing. A tool it has never seen should be found useful by playing with it. Score: the help score, with effort counted.
- Start from PR 42's branch with PR 43 merged in (they merge without conflicts).
- Starting line (PR 42, 8 final seeds): 79.7% of tasks with help, 53.6% without. Biggest gap: tasks that need a tool are done 77.0%, but 99.5% when it always takes the tool. The hand is off by the same amount every time, so two touches agree and the brain feels surer than it should. How much touches differ cannot show that; being wrong afterwards can.
- "Always take the tool" and "always ask" are the comparisons to beat once effort counts, and broken tools and a wrong person must not pull it below its score without them (75.6 and 68.1).
- In the help benchmark a hand-written walker moves the brain about. Say which choices are the brain's own.
- PR 42's final seeds have been used for the starting line. Tune on 1-4 and report on 1001-1008 once.
**Owns:** new `brain/choosing.py`, and `transformer/tool_talk.py`. Tell line 4 before changing `brain/tool_use.py`, and don't edit `mind/mind.py`: give line 6 what has to be called there. **Depends on:** nothing more.

## Status, 2026-12-25 01:40 UTC: lines 1 to 8 have all reported
Line 6 is PR 49 (base main, contains PRs 39, 40, 42, 43, 44 and 45; merged later). Line 7 is PR 48, line 8 is PR 47; neither is in PR 49.

## Line 9. The whole brain, scored on the goal
Join PRs 47 and 48 onto PR 49 and answer the question this round began with: how much better does the *one* brain do with help around it, and does living alone raise that?
- **Base:** PR 49's branch `claude/project-thread-xoizf6` (main, once it is merged). In a trial merge of PR 47 and then PR 48 onto it, only AGENTS.md conflicted. That is text only, no tests were run.
- **From PR 47:** `mind.tools.chooser`, `Mind._compare` through `ToolTalk.compare_two`, save and load the chooser. One circuit for talk and home cost comparing in talk 2.7 points (0.9 to 4.5): keep the separate one for talk unless that is mended.
- **From PR 48:** `Dweller(mind, home, mind.meanings).live(days)`; `Dweller.sleep` replaces `Mind.learn_from_diary`. Bring in PR 49's fix that judges by the whole diary (ba430e1), and check no private method name is taken twice: `Mind` is a subclass of `Conversation`.
- **Goals at random are the default.** Choosing its own was not better (85.8 against 88.9%), so the simpler rule stays unless the better one is shown.
- **Score:** errands never practised, with all help and with none, on day 0 and after 20 days alone, in one brain with every skill. Then broken tools and a person wrong a quarter of the time. Compare with the same brain without PR 47's chooser. The tasks behind 87.2 and 79.7% have been used: write new homes and errands, committed before tuning.
- **Say what is hand-written.** Much of the gain in PRs 47 and 48 comes from options, rules for asking and walking about that are written by hand. Give a row for the unpractised player.
- **Old skills:** run line 6's comparison again, plus the shared language test, which was not run on PR 49. Watch goals reached within 8 tries (98.3 to 93.3%, -9.9 to -0.2) and two wanted qualities apart (100 to 80%).
- **Mend if there is time:** a wrong meaning for a word is never given up (54.2% of new words right after 20 days), and two of eight brains stopped asking for names too early.
**Owns:** `mind/`, `brain/living.py`, `brain/choosing.py`. **Depends on:** nothing more.

## After line 9
Real words and sentences, the last 6 commits of PR 25, then the shared language test. Eyes and ears (PRs 30 and 32) can come back too, since sharing works.
