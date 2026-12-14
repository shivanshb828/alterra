# Part 1 Audit: leaderboard of atlas, borealis, cirrus and dune

Every number in this document is printed by `audit/leaderboard.py`
(run `python audit/leaderboard.py` from the repository root; needs only numpy).
The final tables come from its last block, "FINAL LEADERBOARD".

## Leaderboard

120 tasks x 5 trials per agent. Intervals are 95% patient-level bootstrap
intervals (section 8). Cost per task is total spend, including crashed
attempts, divided by 600 task-trials; cost per success divides the same spend by
the number of passing attempts.

**Ranking view: underlying agent (first completion).** Each attempt is graded
on the chart as it stood when the agent first tried to finish, at the task's
decision time, so harness nudges do not count (section 5).

| Agent | Pass rate (95% CI) | $/task | $/success | Pass rate on tasks needing action | Balanced |
|---|---|---|---|---|---|
| atlas | 89.7% (86.9-92.0%) | $0.0697 | $0.0778 | 84.7% | 88.6% |
| borealis | 90.7% (88.2-93.3%) | $0.0325 | $0.0358 | 87.9% | 90.1% |
| cirrus | 65.3% (57.6-71.7%) | $0.0087 | $0.0134 | 29.8% | 57.5% |
| dune | 63.8% (52.7-72.9%) | $0.0017 | $0.0027 | 9.8% | 51.9% |
| *do nothing* | *64.2%* | *$0* | *n/a* | *0.0%* | *50.0%* |

**Deployed view: agent plus this harness (observed), with reliability.**

| Agent | Pass rate (95% CI) | $/task | $/success | Strict pass | Completed | Crashed | Nudged |
|---|---|---|---|---|---|---|---|
| atlas | 90.5% (88.1-92.5%) | $0.0706 | $0.0780 | 90.5% | 100% | 2.6% | 2.5% |
| borealis | 91.5% (89.3-94.0%) | $0.0329 | $0.0359 | 61.5% | 67.0% | 3.5% | 3.2% |
| cirrus | 77.0% (73.5-80.2%) | $0.0109 | $0.0141 | 77.0% | 100% | 17.4% | 40.7% |
| dune | 63.7% (52.6-72.7%) | $0.0017 | $0.0027 | 63.7% | 100% | 1.2% | 0.7% |

*Strict pass* counts attempts that never made a final call as failures.
*Balanced* is the mean of the pass rates on tasks needing action and needing
none, so an agent that always does nothing scores 50%.

**Head-to-head (first completion, paired, patient level).** borealis vs atlas
+1.0 points (-2.5 to +5.1): a tie. cirrus vs dune +1.5 points (-2.7 to +6.9):
a tie. Atlas and borealis each beat cirrus and dune by 24 to 27 points, every
interval clearing zero by at least 17 points. Borealis costs $0.037 less per
task than atlas (-$0.040 to -$0.035).

## What changed from the logged numbers

The naive leaderboard (trusting every logged row) read atlas 73.7%, borealis
59.3%, cirrus 63.6%, dune 62.9%, which ranks the agents almost backwards. Six
problems in the logs and pipeline produced that picture:

1. **Harness crashes counted as failures** (section 2). 171 rows crashed at
   step 2 before any tool call and were retried on the same slot; cirrus had
   126 of them.
2. **Atlas graded with the wrong clock** (section 3). The pipeline passed its
   own run time as `now` instead of the task's decision time; the hba1c rule is
   the only one that reads `now`, so 105 atlas hba1c grades were wrong.
3. **Unfinished episodes never graded** (section 4). 198 borealis attempts made
   no final call and were logged as failures without inspecting the chart; 180
   had left a correct chart.
4. **Harness nudges rescued one agent** (section 5). A "continue working"
   message fired only after finishes with no order, which the protocols allow,
   and hit cirrus on 41% of attempts, turning 77 wrong answers into right ones.
5. **Do-nothing inflates pass rates** (section 6). 77 of 120 tasks need no
   orders; dune scores below an agent that never reads the chart.
6. **Atlas cost double counted** (section 7). Every atlas call was logged twice
   ($84.72 summed versus $42.36 real).

## Recommendation

Post-train **borealis, conditionally**. On the underlying-agent view borealis
and atlas cannot be separated on decision quality: borealis leads by 1.0
points, but the paired 95% interval runs from -2.5 to +5.1. Both are far ahead
of cirrus and dune, and both pass about 85-88% of tasks that need action.
Borealis does this for $0.033 per task against $0.070 for atlas, a gap far
outside the noise.

Its weakness is reliability rather than judgment. Borealis failed to make its
final call on 33% of attempts, and counting those as failures drops it to
61.5%. Ending an episode with a final call is a narrow, automatically
checkable behaviour and a natural post-training target, so we expect it to be
cheaper to fix than poor clinical judgment. That it can be trained away is an
assumption this data cannot test. If the customer needs an agent that is
reliable without further training, or does not want to bet on fixing
termination, **atlas** is the safer choice at roughly twice the cost.

We recommend against cirrus and dune. Cirrus passes only 30% of tasks
needing action on its own (66% with harness nudges that would not exist elsewhere),
and dune made no tool calls in 80% of attempts and scores below the do-nothing
baseline.

## Recommendations for the evaluation pipeline

- Grade with `now = as_of`, and make `verify` require `now` instead of
  defaulting to the machine clock.
- Grade every episode's final chart, and record termination failure as its own
  field instead of a silent failure.
- Count model calls by unique `response_id` when computing cost.
- Remove or fix the premature-completion nudge: "no orders" is a valid answer
  under every protocol.
- Interleave agents in time so infrastructure problems (crashes) cannot be
  confused with agent behaviour, and log the harness's reason for each nudge.
- Report pass rate on tasks needing action alongside the headline. The task
  sampler fixes the share of action tasks per type (`sample_tasks` in
  `world.py`), so the headline depends on that design choice.

## Limitations

- **Sequential runs.** Agents were run one after another, so cirrus's 17%
  crash rate cannot be attributed to the agent or to the infrastructure.
- **Nudge trigger.** "No prior order or message" is necessary but not
  sufficient; the agents' completion text and the harness code are not in the
  kit, so the exact trigger is unknown.
- **Stalling.** On tasks needing no action, an agent that stalls is
  indistinguishable from one that decided to do nothing; this may flatter
  borealis's chart-graded rate (section 4).
- **Cached tokens.** We assume `cached_input_tokens` is part of
  `input_tokens` (it never exceeds it). The alternative raises borealis to
  $0.058 and cirrus to $0.019 per task and does not change the ranking.
- **Small, uneven sample.** 39 patients, one supplying 20 of 120 tasks. The
  bootstrap intervals are approximate with clusters this few and this uneven.

## Use of AI tools

I used Claude (Anthropic) as an assistant throughout Part 1: to explore the
data, propose and run checks, draft code in `leaderboard.py` and text in this
document, and explain the statistical methods. Each step was taken one at a
time: I reviewed the evidence, discussed the alternatives, and chose the
decision recorded in the log below, and every number was regenerated by the
script before being written here.

## How we computed it: decision log


### 1. Naive baseline
We first computed pass rate by trusting every logged row. This is the number a
careless analysis would report, and every later correction is measured against it.

| Agent | Passes / rows | Pass rate |
|---|---|---|
| atlas | 454 / 616 | 73.7% |
| borealis | 369 / 622 | 59.3% |
| cirrus | 462 / 726 | 63.6% |
| dune | 382 / 607 | 62.9% |

No agent has the expected 600 rows (120 tasks x 5 trials).

### 2. Harness crashes removed from pass rate

**Finding.** The log has 2,571 rows for 2,400 attempt slots. 171 slots appear
twice: a first row with `outcome_class = harness_error`
(`mcp transport closed: EOF`) followed by a retry of the same slot
(attempt suffix `-a0` then `-a1`).

**Decision.** Exclude the 171 crash rows from pass rate and keep the retries.

**Reasoning.**
- *The agent never attempted the task.* Every crash happens at step 2, before
  any tool call. Scoring it as a failure would assert a clinical error that
  never occurred.
- *It restores a fair denominator.* Afterwards each agent has exactly one
  attempt per slot, 600 in total, on identical tasks.
- *It does not bias the task mix.* Each retry was on the same task, so
  removing the crash does not drop hard or easy tasks from any agent.
- *The pattern looks like infrastructure.* One identical error, always at the
  same step, spread evenly across hours of the run and across task types.

**Caveat, reported rather than hidden.** Cirrus crashed on 17.4% of rows versus
1.2-3.5% for the others. Agents were run sequentially (atlas, borealis, cirrus,
dune), so server flakiness during cirrus's window cannot be separated from
cirrus triggering the crash. We report crash rate as a separate reliability
column, still count crashed attempts in cost, and recommend interleaving agents
in future evaluation runs so this can be told apart.

### 3. Grades rechecked: wrong grading clock for atlas

**3a. Reproduction.** Rerunning `verify(task, end_state, now=graded_at)` reproduces
all 2,202 graded rows exactly (0 mismatches). Logged grades are therefore fully
explained by the verifier plus each row's `graded_at`. 198 rows (all borealis,
`no_final_call`) have no `graded_at`: the grading job never ran on them and
they were logged as failures by default (see step 4).

**Finding.** The verifier's `now` argument is meant to be the moment of decision
(`world.py`: "`now` is the moment of decision"), and each agent was told
"It is now {as_of}". The grading pipeline instead passed its own run time.
Only the hba1c rule depends on `now` ("latest HbA1c more than 365 days old");
potassium, inr and aki compare labs with each other, which are frozen in the
task. Borealis, cirrus and dune were graded at most 40 minutes after `as_of`.
Atlas was graded in one batch on 2026-06-22, 357 to 2,650 days after `as_of`.

Example: task `hba1c-0053`. The last HbA1c was drawn one hour before `as_of`, so
the correct action is no order, which atlas did. Graded with a 2026 clock the
test looked 965 days old, the grader expected `LAB_A1C`, and atlas was failed.

**Decision.** Regrade every graded row with `now = as_of`.

**Result.** 105 grades change, all atlas hba1c: 97 fail to pass (correct
"no order" decisions that had been failed) and 8 pass to fail (unneeded test
orders the late clock had wrongly accepted). Atlas: 75.7% to 90.5%. No other
agent changes.

### 4. Unfinished episodes graded on the chart they left

**Finding.** 198 rows (all borealis, 33% of its attempts) have
`outcome_class = no_final_call`: the agent worked normally but never made its
final "done" call, so the grading job skipped them and logged a failure without
inspecting the chart. They are not a step limit (4-9 steps, the same range as
borealis's completed runs) and not task-specific (spread over 101 tasks and all
four types). Graded at `as_of`, 180 of the 198 charts are correct: 61/65 on
tasks needing action and 119/133 on tasks needing none, in line with
borealis's completed runs (133/150 and 236/252).

**Decision.** Headline pass rate grades the chart every attempt left, because
the verifier defines a pass by the chart alone. We also report completion rate
and the strict pass rate (unfinished counted as failure).

**Reasoning.** Unlike a harness crash (step 2), this is the agent's own fault,
but the agent did act on the chart, so there is a real result to grade.
Separating decision quality from sign-off reliability tells the customer
something a single number would hide: borealis decides well but fails to finish
a third of the time.

**Caveat.** On tasks needing no action, an agent that stalls before acting is
indistinguishable from one that decided to do nothing, so the chart-graded rate
may overstate borealis on those tasks. The 61/65 on tasks needing action shows
it is not simply stalling.

| Agent | Strict pass rate | Chart-graded pass rate | Completion rate |
|---|---|---|---|
| atlas | 90.5% | 90.5% | 100% |
| borealis | 61.5% | 91.5% | 67.0% |
| cirrus | 77.0% | 77.0% | 100% |
| dune | 63.7% | 63.7% | 100% |

### 5. Harness nudges: observed result versus first completion

**Finding.** When an agent tried to finish, the harness sometimes replied
"You declared completion, but this session never called a required tool.
Continue working." Every nudge, for every agent, came when the agent tried to
finish without having placed any order or message. That condition is necessary
but not sufficient: many such finishes were not nudged (for example 368 for
atlas). The exact trigger cannot be established, because neither the agents'
completion text nor the harness implementation is in the kit.

**Why it is not noise.** Given a no-order finish, cirrus was nudged about 53% of
the time (244 of 460) and atlas about 4% (15 of 383). Cirrus was nudged on 41%
of all attempts versus 0.7-3.2% for the others. On 160 of cirrus's 244 nudges
ordering nothing was already correct, so the nudge responds to "no order"
(a valid answer under every protocol), not to errors. It mostly rescued
cirrus's characteristic mistake: 77 attempts went from wrong to right and 7
from right to wrong.

**Decision.** Nothing is deleted. We report both:
- *Observed* pass rate, graded on the final chart, which measures the deployed
  agent + harness system and goes with the observed costs.
- *First-completion* pass rate, graded on the chart as it stood when the agent
  first tried to finish, applied identically to every agent. This is a
  sensitivity analysis isolating the underlying agent.

Because the customer is choosing a model to post-train, the first-completion
rate is the fairer basis for ranking agents; the observed rate describes this
specific harness.

| Agent | Nudged | Rescued / harmed | Observed | First completion |
|---|---|---|---|---|
| atlas | 2.5% | 5 / 0 | 90.5% | 89.7% |
| borealis | 3.2% | 5 / 0 | 91.5% | 90.7% |
| cirrus | 40.7% | 77 / 7 | 77.0% | 65.3% |
| dune | 0.7% | 0 / 1 | 63.7% | 63.8% |

### 6. Do-nothing baseline and the action / no-action split

**Finding.** 77 of the 120 tasks require no orders, so an agent that never
reads the chart and places nothing passes 64.2%. Dune's 63.7% is slightly below
that floor. Dune made zero tool calls in 80% of attempts (other agents: 2-3%)
and looked at labs in only 20%. 308 of its 382 passes came from attempts with no
lab lookup. When it did read the labs, it was right on only 54 of 77 no-action
tasks (about 70%), so its 94% on no-action tasks reflects mostly not reading
the chart on a test where "nothing" is usually correct, not judgment.

**Decision.** No grades change. Every table gains a do-nothing baseline row,
pass rate split into tasks needing action versus none, and balanced accuracy
(the mean of the two, on which guessing "nothing" scores 50%). The headline is
not reweighted: the relative cost of a missed action versus an unneeded one is
a clinical judgment for the customer.

**Result (first completion).**

| Agent | Needs action | Needs none | Balanced |
|---|---|---|---|
| atlas | 84.7% | 92.5% | 88.6% |
| borealis | 87.9% | 92.2% | 90.1% |
| cirrus | 29.8% | 85.2% | 57.5% |
| dune | 9.8% | 94.0% | 51.9% |
| do nothing | 0.0% | 100.0% | 50.0% |

Dune misses 9 in 10 needed actions. Cirrus on its own passes 30% of tasks
needing action (66% with harness nudges), consistent with step 5.

### 7. Cost

**Formula.** Per model call, (input - cached) x input price + cached x cached
price + output x output price, divided by one million. `cached_input_tokens` is
treated as part of `input_tokens`: it never exceeds input in any of the 17,071
spans, even for agents caching about 56% of input. Billing cached tokens on top
of input instead (sensitivity check) raises borealis to $0.058 and cirrus to
$0.019 per task; atlas and dune do not cache. The cost ranking is unchanged.

**Finding: atlas is double counted.** Every atlas call is logged twice, as an
`agent.llm_call` span and a `provider.chat.completions` child span with the same
`response_id` and identical token counts (3,920 of 3,920). Summing all spans
gives atlas $84.72; counting each call once gives $42.36. Three independent
counts agree on 13,151 model calls: unique response IDs, top-level spans, and
`llm` events in the rollouts.

**Decisions.**
- Count each model call once (top-level spans only).
- Include crashed attempts in spend (money was spent); they are small
  ($0.01-$0.32 per agent). Cost per task = total spend / 600 task-trials.
- Pair each pass-rate view with its own cost: observed cost includes post-nudge
  calls; first-completion cost stops at the call where the agent first tried to
  finish.

| Agent | Observed $/task | $/success | First-completion $/task | $/success |
|---|---|---|---|---|
| atlas | $0.0706 | $0.0780 | $0.0697 | $0.0778 |
| borealis | $0.0329 | $0.0359 | $0.0325 | $0.0358 |
| cirrus | $0.0109 | $0.0141 | $0.0087 | $0.0134 |
| dune | $0.0017 | $0.0027 | $0.0017 | $0.0027 |

**Caveat.** Cost per success inherits the base-rate problem from step 6: a
script that always does nothing costs $0 and "succeeds" 64% of the time. Dune's
low cost per success comes mostly from unread charts and must be read together
with its 9.8% pass rate on tasks needing action.

### 8. Uncertainty

**Method.** 95% intervals by cluster bootstrap: redraw the sample with
replacement 4,000 times, recompute, keep the middle 95% (fixed seed, so every
number reproduces). Attempts are not independent: the 5 trials of a task are
near-copies, and the 120 tasks come from only 39 patients, one of whom supplies
20 tasks. The main intervals therefore resample whole patients, since patients
are what was sampled and the customer cares about new patients. Task-level and
attempt-level intervals are reported alongside. Attempt-level intervals are too
narrow for cirrus and dune; task and patient level reach the same conclusions.

Comparisons are paired: in each redraw both agents get the same patients and
we take the difference, so shared difficulty cancels. A difference whose
interval includes zero is a tie. A classic paired t-test on the 120 per-task
differences is reported as a cross-check and matches the task-level bootstrap.
With six pairwise comparisons some chance of a spurious result exists; the
decisive gaps here clear zero by at least 17 points, and the close ones are
already reported as ties.

**Pass rate, first completion (patient-level 95% interval).**

| Agent | Pass rate | 95% interval |
|---|---|---|
| atlas | 89.7% | 86.9-92.0% |
| borealis | 90.7% | 88.2-93.3% |
| cirrus | 65.3% | 57.6-71.7% |
| dune | 63.8% | 52.7-72.9% |

**Paired differences (first completion, patient level).**

| Comparison | Difference | 95% interval | Verdict |
|---|---|---|---|
| borealis - atlas | +1.0 pts | -2.5 to +5.1 | tie |
| cirrus - dune | +1.5 pts | -2.7 to +6.9 | tie |
| atlas - cirrus | +24.3 pts | +18.8 to +30.8 | atlas better |
| borealis - cirrus | +25.3 pts | +19.0 to +32.7 | borealis better |
| atlas - dune | +25.8 pts | +17.7 to +35.8 | atlas better |
| borealis - dune | +26.8 pts | +17.5 to +37.6 | borealis better |

Paired t-test cross-check: borealis - atlas -2.5 to +4.5, cirrus - dune -3.0 to
+6.0. Cost per task, borealis - atlas: -$0.037 (-$0.040 to -$0.035), so
borealis is cheaper beyond doubt.
