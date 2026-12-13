# Part 1 Audit (working draft)

Every number here is printed by `audit/leaderboard.py`.

## Decision log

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
