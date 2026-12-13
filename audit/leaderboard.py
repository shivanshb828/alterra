"""Part 1 leaderboard. Built one step at a time.

Each step prints its numbers so every figure in AUDIT.md can be traced here.
Run from the project root:  python audit/leaderboard.py
"""
import json

AGENTS = ["atlas", "borealis", "cirrus", "dune"]
N_TASKS, N_TRIALS = 120, 5
EXPECTED_PER_AGENT = N_TASKS * N_TRIALS  # 600 attempt slots per agent

# Read the file: one JSON object per line -> a list of Python dicts.
rollouts = [json.loads(line) for line in open("data/rollouts.jsonl")]


def pass_table(rows, title):
    """Print each agent's pass count, row count and pass rate."""
    print(title)
    for agent in AGENTS:
        mine = [r for r in rows if r["model"] == agent]
        passes = sum(r["passed"] for r in mine)  # True counts as 1, False as 0
        print(f"  {agent:9s} {passes:4d} / {len(mine):4d} = {passes / len(mine):.1%}")
    print()


# ---------------------------------------------------------------------------
# STEP 1: naive leaderboard. Trust every logged row exactly as written.
# ---------------------------------------------------------------------------
pass_table(rollouts, "STEP 1: naive pass rate (every row counted as written)")


# ---------------------------------------------------------------------------
# STEP 2: remove harness crashes.
#
# What they are: 171 rows have outcome_class == "harness_error" with the error
# "mcp transport closed: EOF". The connection between the harness and the tool
# server dropped. Every one was retried on the same (agent, task, trial) slot,
# which is why the file has 2,571 rows instead of 2,400.
#
# Why we drop them from the pass rate:
#   1. The agent never attempted the clinical task. All 171 crashes happen at
#      step 2, before any tool call, so there is no clinical decision to grade.
#      Counting them as failures would claim the agent got 171 tasks wrong
#      that it never actually tried.
#   2. Dropping them leaves exactly one attempt per slot, 600 per agent, so
#      every agent is measured on the same 120 tasks x 5 trials.
#   3. Dropping does not bias the task mix: each crash was retried on the SAME
#      task, so no agent loses its hard (or easy) tasks.
#   4. The crashes look like infrastructure, not behaviour: one identical error,
#      always at step 2, spread evenly over hours and task types.
#
# What we do NOT throw away: cirrus crashed on 17% of its rows versus 1-4% for
# the others. The agents ran one after another, so we cannot tell "flaky
# servers on Jan 17" from "cirrus triggers the crash". We report crash rate as
# its own column (reliability), separate from pass rate (skill), and we still
# count the money spent on crashed attempts when we compute cost.
# ---------------------------------------------------------------------------
crashes = [r for r in rollouts if r["outcome_class"] == "harness_error"]
attempts = [r for r in rollouts if r["outcome_class"] != "harness_error"]

print("STEP 2: harness crashes removed")
for agent in AGENTS:
    n_crash = sum(r["model"] == agent for r in crashes)
    n_all = sum(r["model"] == agent for r in rollouts)
    n_kept = sum(r["model"] == agent for r in attempts)
    print(f"  {agent:9s} crash rate {n_crash:3d}/{n_all} = {n_crash / n_all:5.1%}   kept {n_kept} rows")

# Sanity check: one row per slot, 600 per agent. Stop loudly if not.
slots = {(r["model"], r["task_id"], r["trial"]) for r in attempts}
assert len(slots) == len(attempts), "some slot still has more than one row"
for agent in AGENTS:
    assert sum(r["model"] == agent for r in attempts) == EXPECTED_PER_AGENT, agent
print("  check passed: exactly one attempt per slot, 600 per agent\n")

pass_table(attempts, "STEP 2: pass rate with crashes removed")
