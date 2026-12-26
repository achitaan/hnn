# The plan of round 3: one brief per line of work

Written on 25 December 2026, after PRs 49 and 50 reached main (339dc3f). It became PRs 51 to 58, joined in PR 60. The round before: `plan_round_2.md`.

## For every line
- Aim: a small brain that beats much larger models, acts like a human, and does better with tools and people around it. For fun. The brain is not to be shrunk; growing a memory is fine.
- Start from main at 339dc3f or later. Read AGENTS.md (section 2 rules hold) first.
- Edit mainly the files your line owns. If you need another line's file, keep the change small and list it in your pull request.
- Tune on seeds 1-4. Run 1001-1008 once, at the end, on fresh test items committed before tuning. Compare brain by brain with `shared/scoring.py` `paired`. Report every loss in old skills.
- Say what is learned and what is written by hand. A negative result is a fine result.
- Deliver one pull request to main with gains, losses and what did not work. Merge order is decided afterwards, since the lines have to be joined and scored together.

## A. Remember what it is told
Facts told in talk are wiped by `start_over`, which `sleep` calls, and never reach the diary; only 7 told events are held. Make told facts and events go into the diary and survive sleep and new conversations, and be recalled when asked later. Test over many days, with facts that change, facts that contradict, and distractors; also check that old facts don't leak into unrelated talk.
Owns: `mind/mind.py`, `shared/experience.py`, the fact and event memory in `conversation/`.

## B. Errands that need two changes
Weakest kind at home: 63.5% after 20 days with help. Find out first where they fail (forecast, search, carrying out, the person refusing), then fix that. Also mend foreseeing what two doings change, which slipped 86.2 to 83.3% after living alone.
Owns: `brain/living.py`, `brain/planning.py`, `brain/outcomes.py`.

## C. Hear speech in the whole brain
Bring PR 32 (hearing) onto main, so that the joined brain can be spoken to: answer, wish and errand by ear. Score typed against heard, with strangers' voices.
Owns: hearing and speech files.

## D. See real photos in the whole brain
Bring PR 30 (photos and captions) onto main, so that the joined brain names real photos and can talk about them with the words it already has. Score naming out of ten, and whether a word learned from photos works in talk.
Owns: photo, caption and eye files.

## E. Say fuller sentences
Bring in the last 6 commits of PR 25 (sentences not breaking off, sentence building from real speech; conflicts known in AGENTS.md and `conversation/conversation.py`) and improve from there: longer, correct, varied sentences about what it really sees, did and was told. Run the shared language test.
Owns: sentence building and speaking files.

## F. Understand wordings nobody prepared
Many gains so far held only for practice wordings. Write a test of requests, questions and statements in free everyday English about the home and things, committed before tuning. Then find why the brain fails, and improve how it learns wordings, not by listing more templates. Asking back when unsure counts as better than a wrong guess.
Owns: sentence understanding and skill routing files (not `mind/mind.py`; keep changes there small, line A owns it).

## G. Discover new tools by itself
Much of the gain in choosing help comes from options written by hand. Put tools it has never seen in the home, and let it find out by playing what each is good for, then use them on errands. Score against the hand-written options, useless toys and broken tools.
Owns: `brain/choosing.py`, `brain/tool_use.py`, `transformer/tool_talk.py`, new tools in `world/`.

## Corrections after a separate review of this plan (these win over the text above)
Found by a reviewer reading main at 339dc3f; paths are under `neurogenesis/`.

- **`mind/mind.py` is split.** F has `Switchboard`, `_calls_for`, `_respond`, plus `mind/lessons.py` and `conversation/goals.py`. A has memory, `sleep`, `start_over`, save and load.
- **`conversation/conversation.py` is split.** A: `happened`, `_STANDING`, `start_over`, `_about_events`. F: `Listener.sort_of`, `Listener.understand`. C: `Conversation.say`, `gist`. E: how replies are built. C and E: push your bare merge of PR 32 / PR 25 as a branch first and tell A and F its name; A and F merge it in when it is there.
- **A:** `family/talk.py` (`Talk`) has its own `told` list: `sleep` keeps it, `start_over` wipes it, `save` leaves it out. It is yours too. Store told things as their own kind of entry that cause-and-effect learners skip: `learn_from_diary` and `Dweller.sleep` would otherwise learn hearsay as experience. Test through `Talk`, save and load included.
- **B:** also yours: `brain/consequences.py`, `benchmarks/home_player.py`. Two-change errands are 63.5% with help, 61.5% without, and the same with an unpractised chooser, so help is not the bottleneck. Seeds 1-4 score 83.3% on them with only 12 errands per brain: use many more two-change errands per brain, in fresh homes.
- **C and D:** raise at most 2 or 3 brains at once (an ear takes about 3.4 GB; 4 cores and 15 GB here). Keep every raised ear and eye. Score the join on seeds 1-4 before raising the final eight. C: the FINAL conversation wordings are used up, write new ones.
- **D:** the photo part is a separate circuit the rest of the brain doesn't use, and only about 2 of the brain's 24 things are among COCO's kinds. First deliverable: one bridge, photo to word to talk, for a fixed list of 20 to 50 nouns; agree the hook in `Mind` with A. COCO's `final` half is used up: set aside unused photos.
- **E:** the shared test's speaking part is at 97.3, so use it only as a regression check. Write your own measure of length, variety, grammar and truth.
- **G:** playing with unknown tools is already done: `play_with_new_tools` in `benchmarks/choosing_player.py` gives 96.5% (56.5% unplayed, 98.5% known). That is your baseline, and that file is yours. What is new: tools that change or reach things instead of showing a dial, and the brain forming its own options in place of the hand-written `_prepare`, `_bring_most`, `_bring_named`.
- Practised choosers must be put in `<dir>/goal-choosing/`, or new ones are trained without a word.

## What was planned for after round 3

### Step 1. Join (starts now with what is finished)
Integration branch from main (339dc3f): PR 51, 54, 53, 52, then lines F (wording), D (photos), C (hearing) as they finish. PR 53 conflicts with 51 in one file; its description says how to resolve it. After each addition run the tests and a quick score on seeds 1-4.

### Step 2. Score the one brain
Fresh final items, seeds 1001-1008 once: every old skill, every gain of this round, errands after 20 days alone, the shared language test, and the same questions Qwen got. A skill is worse only if the whole interval lies below a 2-point loss; fix that, or leave the piece out, before going on.

### Step 3. Choose the next round from the results
Reviewed by a separate agent before it is handed out.
- Everyday wording under 80%: this comes first, since every other skill is reached through it. It learns wordings from living and talking, with fewer lessons by hand.
- Loses to Qwen on knowledge (school science is at guessing): let it look things up in something it can read and remember what it found, not store everything. Qwen gets the same source, so the test stays fair.
- Sight and hearing hold up in the join: use them together, by pointing at something real and talking about it out loud, and learn new words that way.
- They don't hold up: mend the weaker sense first.
- Join loses skills: no new skills; find out why pieces disturb each other and share more.
- Afterwards: one long life, 100 days with everything on, to see whether it keeps learning or stalls and forgets.
