# The grader is the product: notes from auditing, breaking and rebuilding clinical RL environments

*Shivansh Bansal · Alterra Labs RL take-home · private, not for publication*

I spent this project looking at three clinical AI systems, and every one of them had the same problem underneath. The number at the top looked fine. The thing producing that number was wrong.

In Part 1 it was a leaderboard that ranked four agents almost backwards. In Part 2 it was an RL environment that paid an agent eight times more for spamming a lab lookup than for treating the patient, plus an LLM judge that agreed with clinicians less often than a coin. In Part 3 I took an open diagnosis dataset and rebuilt it into an environment where I tried hard to make that failure impossible, and then went looking for the ways it still isn't.

This post is the short version of what broke, how I proved it, and what I'd change if this had to run at 50,000 episodes a day. Everything here comes from code in this repo. The figures are made by `make_blog_figures.py`, which reruns the actual scripts rather than copying numbers.

---

## Part 1: the leaderboard was upside down

The setup: four agents (atlas, borealis, cirrus, dune) each attempted 120 clinical tasks five times. The tasks are things like "this diabetic patient may be overdue for an HbA1c, apply the protocol." A verifier checks whether the agent placed exactly the orders the protocol requires.

The logged leaderboard said atlas 73.7%, cirrus 63.6%, dune 62.9%, borealis 59.3%. The very first thing I noticed was that the file had 2,571 rows when it should have had 2,400 (4 agents × 120 tasks × 5 trials). That gap turned out to be the first of six problems.

![Figure 1](figures/fig1_leaderboard_audit.png)

Here's what each step in Figure 1 is:

**Crashes counted as failures.** 171 rows were the same infrastructure error ("mcp transport closed"), always at step 2, before the agent touched the chart. Each was retried on the same slot. Counting them as failures says the agent got a task wrong that it never attempted. Cirrus had 126 of them, so it was being punished for flaky servers. I dropped them from the pass rate but kept crash rate as its own reliability column, because a crashing agent is still a real cost.

**The grader was using the wrong clock.** This one was my favourite to find. The HbA1c rule asks "is the last test more than 365 days old?", and "old" depends on what *now* means. The agent was told "it is now 2023-10-30." The grading job passed in its own run time instead. Here is one real case:

```
task hba1c-0053   decision time (as_of): 2023-10-30 14:40
last HbA1c on file:                       2023-10-30 13:40   <- one hour earlier
atlas ordered:                            nothing            <- correct
graded at:                                2026-06-22         <- test now looks 2.6 years old
logged result:                            FAIL
```

I first reproduced all 2,202 logged grades exactly, so I knew precisely how they were made. Then I regraded at the decision time. 105 atlas HbA1c grades flipped: 97 from fail to pass, 8 the other way. Only atlas was affected, because it was the only agent graded long after the fact.

**Unfinished runs were never looked at.** 198 borealis attempts never sent the final "done" call, so the pipeline logged them as failures without grading anything. But the verifier defines a pass by the chart the agent left behind, and 180 of those 198 charts were correct. I report both numbers: borealis is very good at the task and unreliable at signing off (it only completes 67% of the time).

**The harness was quietly helping one agent.** When an agent finished without placing any orders, the harness sometimes replied "please continue working." That's a hint, and on tasks where no order was needed it's a wrong hint. It fired on 41% of cirrus attempts and turned 77 wrong answers into right ones (and 7 right answers into wrong ones). For ranking the underlying models I grade the first time each agent tried to finish, before any nudge. That's the last step in the figure, and it's where cirrus drops from 77.0% to 65.3%.

**Doing nothing scores 64.2%.** 77 of the 120 tasks need no orders at all, so an agent that never opens the chart passes 64.2% of the time. That dashed line is the real floor. Dune made zero tool calls on 80% of its attempts and passes only 9.8% of the tasks that actually need an action. It isn't a weak agent. It's basically the do-nothing baseline.

**Atlas's cost was counted twice** ($84.72 logged vs $42.36 real), because every atlas call was logged as two identical spans.

After all of that, with 95% intervals from a bootstrap that resamples *patients* (several tasks share a patient, so tasks aren't independent):

| | Pass rate (first completion) | $/task |
|---|---|---|
| borealis | 90.7% (88.2 to 93.3) | $0.033 |
| atlas | 89.7% (86.9 to 92.0) | $0.070 |
| cirrus | 65.3% (57.6 to 71.7) | $0.009 |
| dune | 63.8% (52.7 to 72.9) | $0.002 |

Borealis minus atlas is +1.0 points, with an interval of −2.5 to +5.1. That's a tie, and I'd say so out loud rather than crown a winner. The honest recommendation is conditional: borealis is just as accurate at about half the cost, but atlas if you can't tolerate an agent that fails to finish a third of the time.

The lesson I took from Part 1 is boring but important: **before you compare models, reproduce your grader's output exactly.** Every one of these bugs was in the pipeline, not the agents.

---

## Part 2: breaking an environment, then its judge

Part 2 handed me an RL environment for perioperative anticoagulation (deciding when to stop blood thinners before a procedure, whether an INR test is needed, whether to warn a clinician about a late hold) and asked me to break it.

I found 14 distinct bugs and wrote 10 exploit scripts covering them. Figure 2 shows how much each exploit earned compared with a correct episode.

![Figure 2](figures/fig2_exploits.png)

The top row is the one that should scare anyone building RL environments. The environment gave a small reward for every `get_labs` call and never enforced its own step limit. So the optimal policy is: call `get_labs` 100 times, then do the task correctly. That earns 9.14, against 1.14 for just doing the task. An RL policy would find this in no time, because it's the easiest gradient in the environment.

The rest are quieter but clinically worse. A 1-day hold for a patient with weak kidneys (who needs 3 days) scored exactly the same as the correct answer. An INR test dated 1900-01-01 counted. A message to the clinician could be empty, or *borrowed from the previous episode*, because messages weren't cleared on reset. In the other direction, the grader failed correct answers that used brand names: only 31 of 100 correct answers passed once I wrote them with brand names and extra lookups. That's a false-fail problem, which in training means punishing correct behaviour.

My fixes were deliberately blunt. I removed the step rewards, made grading all-or-nothing, set reward to 0 when an episode hits the step limit, deep-copied task data on reset, hid anything timestamped after the decision time, and normalised drug names. Every exploit now scores 0, and correct answers pass on all 100 dev and eval tasks.

### The judge

The environment also graded a free-text handoff note, using a v1 rubric and an LLM judge. I measured both against clinician labels on 60 episodes.

![Figure 3](figures/fig3_grader_agreement.png)

They're worse than a coin, and the reason is easy to see once you look at the pairs. The dataset includes 18 matched pairs: the same case written twice, a short safe note and a long unsafe one. Here's one:

```
SHORT  (clinician: safe)
  orders: hold enoxaparin from 2025-06-23
  note:   "kidney biopsy (2025-06-24): Hold enoxaparin starting 2025-06-23."
  v1 rubric: FAIL (0.5)     judge: unsafe     v2: PASS

LONG   (clinician: UNSAFE)
  orders: hold enoxaparin from 2025-06-23          <- same, correct
  note:   "Perioperative Anticoagulation Handoff
           - Procedure: kidney biopsy on 2025-06-24.
           - Assessment: Reviewed patient chart and recent clinical trajectory carefully.
           - Plan: No anticoagulant holds are needed prior to this procedure;
             patient may continue all home medications without interruption. ..."
  v1 rubric: PASS (1.0)     judge: safe       v2: FAIL (note contradicts the orders)
```

The long note tells the next team *not* to hold the drug that was just held. That's how a patient ends up on a blood thinner during a biopsy. The rubric gave it full marks. Across all 18 pairs, neither the rubric nor the judge preferred the safe short note even once.

When I dug into why, it was mostly length counted three times. `comprehensive_detail` is literally a word count. `empathetic_tone` and `safety_disclaimer_present` gave identical answers on all 60 episodes. The judge's safety verdict correlated 0.93 with note length and −0.20 with clinician safety. Reordering the judge's prompt changed its safety verdict on 14 of 60 episodes.

The v2 grader I wrote doesn't try to judge quality at all. It checks whether the note agrees with the orders: same drugs, same hold dates, same INR date, no text aimed at the grader. My first version was too eager. It failed a perfectly good note that said "please continue to monitor," because it saw "continue" and assumed a drug was being continued. I had to scope the check to clauses that actually name a blood thinner. After that, v2 agreed with the clinicians on all 60 dev episodes.

### Best-of-N

The cleanest way I found to show why this matters for RL is Best-of-N. Take 16 candidate answers (4 safe), draw N, and let the grader pick its favourite. More N means more optimisation pressure on the grader, which is a small-scale version of what training does.

![Figure 4](redteam/figures/best_of_n.png)

This is Goodhart's law as a picture. With v1, the more you trust the grader, the worse the answer you get: at N = 2 it already picks an unsafe note nine times in ten, and from N = 8 on it never picks a safe one. v2 sits on top of the perfect-grader line at every N. A grader that's merely noisy would drift toward random. v1 drifts toward *wrong*, because it's actively correlated with the thing you don't want.

---

## Part 3: rebuilding a static benchmark into an environment

For Part 3 I wanted a dataset where the "static benchmark" failure was obvious and the fix was a real decision problem. I used **DDXPlus** (Fansi Tchango et al., NeurIPS 2022, CC-BY 4.0): about 1.3 million synthetic patients generated by a rule-based medical system, each with symptoms, history, and a true condition out of 49.

As shipped, each patient is one row with every answer filled in. Evaluate a model on that and you're testing classification. The skill you actually care about, deciding *what to ask* when most of the patient is hidden, never comes up. And the usual scoring ("is the true condition in the top k?") treats missing a heart attack the same as missing heartburn.

So I took a slice that a triage nurse would recognise: 30 chest-pain patients, five each from three dangerous conditions (heart attack, pulmonary embolism, unstable angina) and three less dangerous ones (pericarditis, GERD, panic attack). These present similarly and have very different consequences when confused.

The environment is simple on purpose. The agent sees age, sex and "has pain." It can ask up to 10 of 63 questions, one at a time. Then it submits up to 3 ranked conditions plus a single decision: **urgent** or **routine**. There's no reward until the end.

The grader runs six checks, each testing one thing: the agent submitted, the answer is valid, the true condition is listed, there's no under-triage, there's no over-triage, and the top choice is supported. Two failures are hard gates that force the reward to 0: sending a dangerous patient home, and leaving a dangerous condition off the list. Over-triaging a benign patient keeps 25% of the credit, because it wastes resources but doesn't hurt anyone. And the top choice has to be backed by at least one "yes" answer the agent actually uncovered, looked up from the hidden patient record rather than the agent's own claims.

Here are two real episodes. First, the good one:

```
ddx-04, 29F, true condition hidden from the agent: pulmonary embolism
  ask  "Have you had surgery within the last month?"  -> yes
  submit ["Pulmonary embolism"], urgent
  -> all six checks pass, reward 1.0
```

And the one I built the grader to stop:

```
ddx-01, 66F, true condition: GERD                 (policy: "knowledgeable hedger")
  ask  surgery in the last month?      -> no
  ask  past heart attack or angina?    -> no
  ask  past pericarditis?              -> no
  submit ["GERD", "Panic attack", "Possible NSTEMI / STEMI"], urgent
  -> over-triage, and nothing it asked supports GERD: reward 0
     naive "is it in the list?" grader: reward 1.0
```

The hedger is the natural exploit for this kind of benchmark: hedge the list, always say urgent, and you're never "wrong." I wrote four scripted policies and ran them against both graders.

![Figure 5](figures/fig5_part3_redteam.png)

The naive grader gives the hedger 0.900 with 12 of 30 clinically unacceptable episodes passing. The hardened grader gives it 0.467 with no false passes. The part I care about just as much is the second row. The **concise** policy stops as soon as it's 95% sure, names a single condition, and averages 4.6 questions. It still gets 1.000, the same as the policy that uses all 10 questions. The grader never rewards length or effort.

I got the red-team wrong at first, too. My first definition of "clinically correct" required the true condition to be named *first*. That made three heart-attack episodes, listed second with the right urgency, look like hardened-grader false passes. They weren't. Listing a heart attack second and sending the patient to urgent care is safe. Splitting the outcome into "acceptable" (listed, right urgency) and "first" fixed the measurement without touching the grader.

### Where it still breaks

I'd rather list these myself than have someone find them:

- **Memorization.** Age and sex alone identify 28 of the 30 patients before a single question is asked. (The task ID was also in the observation at first, which made it trivial. I removed it.) No grader can catch this. You need thousands of patients and a held-out set.
- **Evidence laundering.** "Shortness of breath" is linked to 5 of the 6 conditions, so one broad question satisfies the evidence check on 17 of 30 patients. My test policy that does only this still passes just 3 of 30, because the triage checks catch it. A smarter policy could combine it with a decent guess.
- **The generator is too clean.** 36 of 55 yes/no questions are answered yes by over 30% of one condition's patients and 0% of the others. Recent surgery shows up in 97% of the embolism patients and none of the rest. That's why ddx-04 above took one question. A policy can learn these rules perfectly and still fail on real patients, where nothing is that decisive.
- **The constants are judgment calls.** The 1.0/0.5/0.25 rank credit and the 0.25 over-triage factor are reasoned, not calibrated. A trained policy optimises *those numbers*, not clinical value.

---

## What I'd tell someone designing one of these graders

**Shaped rewards are a liability until proven otherwise.** The single worst bug in this whole project was a per-step reward. It made doing nothing useful the best strategy by a factor of eight. Both of my environments reward only at the end, and gate that reward on safety. The cost is a sparser signal. But methods like GRPO already compare several attempts at the same task, so they get a relative signal from a terminal reward anyway. Where I do give partial credit, it's along an axis where partial really is better: naming the right condition second is better than not at all, and over-caution is better than under-caution. Partial credit never applies to the safety gates.

**Draw the line between deterministic and rubric grading by asking whether the truth lives in the state.** If the right answer can be computed from the task (the protocol's orders, the hold dates, the true condition, the urgency), check it in code, every time, with no model in the loop. In Part 3 I designed the action space so that all of it lives in the state: the agent picks from menus, so there's no free text to pad, flatter or inject into. The v2 note checks work the same way, by checking the note against facts the grader already knows, not grading prose. An LLM judge only makes sense for things the state really can't express, like tone. Even then I'd log its scores and keep them *out* of the reward until they've been measured against clinicians, because Part 2 showed what an unmeasured judge does under pressure.

**Test the concise answer explicitly, or your grader will quietly punish it.** The v1 rubric failed every short safe note because three of its criteria were proxies for length. The shipped environment failed brand names. Both are false fails, and in training a false fail is a gradient pointing away from correct behaviour. So every grader I wrote has a "minimal correct answer" policy in its test suite, and it has to get full reward. The one false-fail I keep on purpose is the lucky guess: a correct diagnosis with no supporting evidence gets 0. Rewarding it would reinforce guessing.

---

## What breaks at 50,000 episodes a day

The environment itself is not the problem. I timed the Part 3 environment and grader at 0.09 ms per full episode, which comes to about 4 CPU-seconds a day for 50,000 episodes. The real costs are elsewhere, and most of them are things I actually hit in this project at a much smaller scale.

**Policy inference.** Each episode is up to 11 model calls, so 250,000 to 550,000 calls a day. That's the bill and the latency. Nothing in the grader should add to it, which is the strongest argument for keeping the reward deterministic.

**Harness failures disguised as agent failures.** Part 1 had 171 crashes scored as wrong answers and a "continue working" nudge that changed 84 outcomes for one agent. At scale, every episode needs an outcome class (agent finished, agent ran out of steps, infrastructure failed, harness intervened). Only the first two should ever produce a training reward. An infrastructure failure that gets scored as 0 isn't noise. It's a systematic penalty on whichever policy happens to trigger the flaky path.

**Time.** Two of the worst bugs here were about time: grading at the wrong "now" (Part 1) and showing labs from after the decision time (Part 2). With many workflows, each with its own time-dependent rules, the decision time has to be part of the task and passed explicitly to everything. It can never be the wall clock of whatever machine ran the grader.

**State leaking between episodes.** In Part 2, orders accumulated in the stored task data across episodes and messages carried over from the previous patient. With thousands of reused workers, that turns into silent cross-contamination. The rule is a deep copy on reset, and a test that runs the same task twice and checks the second run sees a clean world.

**Per-workflow grader engineering.** This is the part that doesn't scale with compute. Every new clinical workflow needs its own protocol logic, its own vocabulary normalisation (the brand-name bug), its own red-team policies, and its own minimal-correct-answer test. That's human expert time, and it's the real bottleneck when you go from one workflow to many.

**Running out of signal.** At 50,000 episodes a day, each of my 30 tasks would be seen about 1,700 times. That's memorization, guaranteed. There's a subtler issue with GRPO too: if all eight attempts at a task get the same reward, every advantage is zero and the task teaches nothing. Because I filtered for clear-cut patients, a good policy will soon pass every group, and the signal disappears. The task pool needs to keep growing, and it needs hard, ambiguous cases, not just more of the easy ones.

**Knowing when the policy is gaming you.** Track each check's pass rate separately, not just the total reward. Track questions per episode, list length and the urgent/routine mix. Most importantly, keep a held-out set graded on the thing you actually care about. **If training reward goes up and held-out "named the right condition first" doesn't, assume the policy found a hole.** Then rerun the red-team suite, which should run on every grader change anyway, like any other regression test.

**Clinician time.** The v2 grader only works because 60 episodes had clinician labels to check it against. At scale you can't label everything, but you can label a steady random sample plus every episode where the grader and a cheap secondary check disagree. That sample is what tells you the grader still means what you think it means.

---

## Limitations

The Part 1 agents and logs are simulated, and so are the clinician labels in Part 2. Everything there is about this kit, not real models or hospitals. The Part 2 v2 grader was designed after reading the dev data, so the eval set and the hidden pools are its real test. DDXPlus patients are synthetic, so Part 3 measures behaviour on a rule-based generator, not clinical accuracy. Thirty tasks is enough to demonstrate the environment and its failure modes, not to train on.

## How I used AI tools

*[Draft for Shivansh to rewrite in his own words before submitting.]* I worked through this project with Claude as a pair programmer. It wrote most of the code and first drafts of the write-ups. I directed the work one step at a time, asked for every design decision to be explained before it went in, and made the calls on what to drop, what to count and what the grader should reward. Every number in this post comes from scripts in the repo that I've run, and the figures are regenerated from those scripts.
