"""Part 1 leaderboard. Built one step at a time.

Each step prints its numbers so every figure in AUDIT.md can be traced here.
Run from the project root:  python audit/leaderboard.py
"""
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

# Let Python find the minichart package in the project root, one folder up.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from minichart.verifier import verify  # noqa: E402  (the official grader)
from minichart.world import expected_orders  # noqa: E402  (the answer key)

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


# ---------------------------------------------------------------------------
# STEP 3a: reproduce the logged grades.
#
# The grading pipeline called verify(task, end_state, now=graded_at). We rerun
# exactly that and check we get the same `passed`. If we do, we understand
# precisely how every logged grade was produced.
# ---------------------------------------------------------------------------
tasks = {t["task_id"]: t for t in (json.loads(line) for line in open("data/tasks.jsonl"))}

print("STEP 3a: reproduce logged grades with verify(task, end_state, now=graded_at)")
print("  outcome_class of kept rows:", dict(Counter(r["outcome_class"] for r in attempts)))
match = mismatch = never_graded = 0
for r in attempts:
    if r["graded_at"] is None:        # the grading job never ran on this row
        never_graded += 1
        continue
    task = tasks[r["task_id"]]
    result = verify(task, r["end_state"], now=datetime.fromisoformat(r["graded_at"]))
    if result["passed"] == r["passed"]:
        match += 1
    else:
        mismatch += 1
print(f"  graded rows: {match} match the log, {mismatch} do not")
print(f"  rows with no graded_at (never graded): {never_graded}")
print()

# ---------------------------------------------------------------------------
# STEP 3b: regrade with the correct clock, now = as_of.
#
# Why: the grading job passed its own run time as `now`. The rules define
# `now` as the moment of decision (world.py docstring), and the agent was told
# "It is now {as_of}". Only the hba1c rule reads `now`, and only atlas was
# graded long after as_of (one batch on 2026-06-22), so we expect flips only
# for atlas hba1c tasks. Rows that were never graded (graded_at is None) keep
# their logged value here; step 4 deals with them.
# ---------------------------------------------------------------------------
def regrade(r):
    """Grade a row at its task's decision time. Ungraded rows keep the log."""
    if r["graded_at"] is None:
        return r["passed"]
    task = tasks[r["task_id"]]
    return verify(task, r["end_state"], now=datetime.fromisoformat(task["as_of"]))["passed"]


flips = Counter()
regraded = []
for r in attempts:
    new = regrade(r)
    if new != r["passed"]:
        direction = "fail->pass" if new else "pass->fail"
        flips[(r["model"], tasks[r["task_id"]]["type"], direction)] += 1
    regraded.append({**r, "passed": new})   # copy of the row with the corrected grade

print("STEP 3b: grades that change when now = as_of")
for (agent, ttype, direction), n in sorted(flips.items()):
    print(f"  {agent:9s} {ttype:9s} {direction}: {n}")
print(f"  total flips: {sum(flips.values())}\n")

pass_table(regraded, "STEP 3b: pass rate after regrading at as_of")

# ---------------------------------------------------------------------------
# STEP 4: grade the attempts that never sent a final call.
#
# What they are: 198 rows, all borealis, outcome_class "no_final_call". The
# agent worked normally (4-9 steps, same as its completed runs) and often
# placed orders, but never made its final "done" call. The grading job only
# graded episodes with a final call, so these were logged as failures without
# anyone looking at the chart.
#
# Why we grade them: the verifier defines a pass purely by the chart the
# episode left ("placed exactly the protocol's orders"). Skipping these was a
# pipeline choice, not part of that definition. Unlike a harness crash, the
# agent DID act on the chart, so there is a real result to grade.
#
# Why we still report the strict number: failing to sign off is the agent's
# own fault and a real reliability problem. On tasks needing no action we also
# cannot tell "decided to do nothing" from "stalled". So we report:
#   - pass rate (chart graded)  : quality of clinical decisions
#   - completion rate           : how often the agent signed off
#   - strict pass rate          : unfinished episodes counted as failures
# ---------------------------------------------------------------------------
def grade_at_as_of(r):
    """Grade the chart an attempt left, at its task's decision time."""
    task = tasks[r["task_id"]]
    return verify(task, r["end_state"], now=datetime.fromisoformat(task["as_of"]))["passed"]


chart_graded = [{**r, "passed": grade_at_as_of(r)} for r in attempts]
strict = [{**r, "passed": grade_at_as_of(r) and r["outcome_class"] == "completed"} for r in attempts]

print("STEP 4: unfinished episodes")
for agent in AGENTS:
    mine = [r for r in attempts if r["model"] == agent]
    done = sum(r["outcome_class"] == "completed" for r in mine)
    unfinished = [r for r in mine if r["outcome_class"] == "no_final_call"]
    ok = sum(grade_at_as_of(r) for r in unfinished)
    print(f"  {agent:9s} completion rate {done}/{len(mine)} = {done / len(mine):5.1%}   "
          f"unfinished but chart correct: {ok}/{len(unfinished)}")
print()

pass_table(strict, "STEP 4: STRICT pass rate (unfinished = fail)")
pass_table(chart_graded, "STEP 4: pass rate grading the chart every attempt left (headline)")

# ---------------------------------------------------------------------------
# STEP 5: harness nudges ("premature_final_reminder").
#
# What they are: when an agent tried to finish, the harness sometimes replied
# "You declared completion, but this session never called a required tool.
# Continue working." The agent then kept going and could change its answer.
#
# What we can establish: every nudge (all agents) came when the agent tried to
# finish without having placed any order or message. That condition is
# necessary but not sufficient: many no-order finishes were not nudged. The
# exact trigger cannot be determined because neither the agent's completion
# text nor the harness code is in the kit.
#
# Why it matters: "place no orders" is a valid answer under every protocol, so
# the nudge pushes against correct behaviour, and it is a systematic agent-
# harness interaction, not noise: cirrus was nudged on 41% of attempts versus
# 0.7-3.2% for the others, and it mostly rescued cirrus's characteristic error
# (finishing without ordering when an order was needed).
#
# What we report (nothing is deleted):
#   - observed          : graded on the final chart (agent + harness system)
#   - first completion  : graded on the chart at the agent's first attempt to
#                         finish (underlying agent; sensitivity analysis)
# Same rule for every agent.
# ---------------------------------------------------------------------------
def is_nudged(r):
    return any(e["type"] == "note" for e in r["events"])


def chart_at_first_completion(r):
    """Rebuild the chart as it stood when the agent first tried to finish."""
    if not is_nudged(r):
        return r["end_state"]
    first_nudge = next(i for i, e in enumerate(r["events"]) if e["type"] == "note")
    before = r["events"][:first_nudge]
    return {
        "orders": [e["args"] for e in before if e.get("tool") == "place_order"],
        "messages": [e["args"] for e in before if e.get("tool") == "message_clinician"],
    }


def grade_first_completion(r):
    task = tasks[r["task_id"]]
    return verify(task, chart_at_first_completion(r), now=datetime.fromisoformat(task["as_of"]))["passed"]


# Check the rebuild is faithful: for un-nudged rows, replaying ALL events must
# reproduce the logged end_state exactly.
for r in attempts:
    replay = {"orders": [e["args"] for e in r["events"] if e.get("tool") == "place_order"]}
    assert replay["orders"] == r["end_state"]["orders"], r["attempt_id"]

first_completion = [{**r, "passed": grade_first_completion(r)} for r in attempts]

print("STEP 5: harness nudges")
for agent in AGENTS:
    mine = [r for r in attempts if r["model"] == agent]
    nudged = [r for r in mine if is_nudged(r)]
    effect = Counter((grade_first_completion(r), grade_at_as_of(r)) for r in nudged)
    print(f"  {agent:9s} nudged {len(nudged):3d}/600 = {len(nudged) / 6:4.1f}%   "
          f"rescued (wrong->right) {effect[(False, True)]:3d}   harmed (right->wrong) {effect[(True, False)]}")
print()

pass_table(chart_graded, "STEP 5: OBSERVED pass rate (agent + harness, same as step 4 headline)")
pass_table(first_completion, "STEP 5: FIRST-COMPLETION pass rate (underlying agent)")

# ---------------------------------------------------------------------------
# STEP 6: compare against a do-nothing baseline and split by what tasks needed.
#
# Why: 77 of the 120 tasks need no orders, so an agent that never looks at the
# chart and places nothing passes 64.2%. A pass rate only means something next
# to that floor. Dune (63.7%) sits below it: it made zero tool calls in 80% of
# attempts, and most of its passes come from attempts where it never read a lab.
#
# What we add (no grades change):
#   - a do-nothing baseline row
#   - pass rate on tasks that NEED action vs tasks that need NONE
#   - balanced accuracy = average of those two, so guessing "nothing" scores 50%
# We do not reweight the headline: how much a missed action should cost versus
# an unneeded one is a clinical judgment for the customer.
# ---------------------------------------------------------------------------
needs_action = {tid: bool(expected_orders(t, datetime.fromisoformat(t["as_of"])))
                for tid, t in tasks.items()}
n_action_tasks = sum(needs_action.values())
print("STEP 6: do-nothing baseline")
print(f"  tasks needing action: {n_action_tasks}/120, needing none: {120 - n_action_tasks}/120")
print(f"  an agent that always does nothing passes {120 - n_action_tasks}/120 = "
      f"{(120 - n_action_tasks) / 120:.1%}\n")

print("  behaviour (share of each agent's 600 attempts):")
for agent in AGENTS:
    mine = [r for r in attempts if r["model"] == agent]
    looked = sum(any(e.get("tool") == "get_labs" for e in r["events"]) for r in mine)
    no_tools = sum(not any(e["type"] == "tool" for e in r["events"]) for r in mine)
    print(f"  {agent:9s} looked at labs {looked / 6:5.1f}%   zero tool calls {no_tools / 6:5.1f}%")
d = [r for r in attempts if r["model"] == "dune"]
blind = [r for r in d if not any(e.get("tool") == "get_labs" for e in r["events"]) and grade_at_as_of(r)]
print(f"  dune passes that came from attempts with no lab lookup: {len(blind)}/{sum(map(grade_at_as_of, d))}\n")


def split_table(rows, title):
    """Pass rate on tasks needing action vs none, plus balanced accuracy."""
    print(title)
    for agent in AGENTS:
        mine = [r for r in rows if r["model"] == agent]
        act = [r["passed"] for r in mine if needs_action[r["task_id"]]]
        non = [r["passed"] for r in mine if not needs_action[r["task_id"]]]
        a, n = sum(act) / len(act), sum(non) / len(non)
        print(f"  {agent:10s} needs action {sum(act):3d}/{len(act)} = {a:5.1%}   "
              f"needs none {sum(non):3d}/{len(non)} = {n:5.1%}   balanced {(a + n) / 2:5.1%}")
    k = 5 * n_action_tasks
    print(f"  {'do-nothing':10s} needs action   0/{k} =  0.0%   "
          f"needs none {600 - k}/{600 - k} = 100.0%   balanced 50.0%\n")


split_table(first_completion, "STEP 6: FIRST-COMPLETION, split by what the task needed")
split_table(chart_graded, "STEP 6: OBSERVED, split by what the task needed")

# ---------------------------------------------------------------------------
# STEP 7: cost.
#
# Formula (prices are $ per million tokens):
#   cost = (input - cached) * input_price + cached * cached_price
#          + output * output_price, all / 1,000,000
# We treat cached_input_tokens as a SUBSET of input_tokens: cached never
# exceeds input in any of the 17,071 spans, even for agents that cache ~56% of
# their input. The other reading (cached billed on top of input) is printed as
# a sensitivity check.
#
# Decisions:
#   1. Count each model call once. Atlas logs every call twice: an
#      agent.llm_call span plus a provider.chat.completions child span with the
#      same response_id and identical token counts. Summing all spans doubles
#      atlas's cost. We keep only top-level spans (parent_id is None).
#   2. Include crashed attempts. That money was really spent, so cost per task
#      is total spend / 600 task-trials, crashes included.
#   3. Match cost to the pass-rate view. Observed cost includes post-nudge
#      steps (agent + harness). First-completion cost stops at the model call
#      where the agent first tried to finish.
# ---------------------------------------------------------------------------
spans = [json.loads(line) for line in open("data/spans.jsonl")]
prices = json.load(open("data/prices.json"))


def span_cost(s, cached_is_subset=True):
    p = prices[s["model"]]
    if cached_is_subset:
        uncached = s["input_tokens"] - s["cached_input_tokens"]
    else:
        uncached = s["input_tokens"]
    return (uncached * p["input"] + s["cached_input_tokens"] * p["cached_input"]
            + s["output_tokens"] * p["output"]) / 1_000_000


# Decision 1: keep one span per model call, and prove the children are copies.
by_id = {s["span_id"]: s for s in spans}
children = [s for s in spans if s["parent_id"] is not None]
for c in children:
    parent = by_id[c["parent_id"]]
    for field in ("response_id", "input_tokens", "cached_input_tokens", "output_tokens"):
        assert c[field] == parent[field], (c["span_id"], field)
calls = [s for s in spans if s["parent_id"] is None]
assert len({s["response_id"] for s in calls}) == len(calls), "a model call appears twice"


def call_step(s):
    """Span ids end in -s<step>; that number matches the llm event's step."""
    return int(s["span_id"].rsplit("-s", 1)[1])


calls_by_attempt = {}
for s in calls:
    calls_by_attempt.setdefault(s["attempt_id"], []).append(s)


def attempt_cost(r, upto_first_completion=False, cached_is_subset=True):
    mine = calls_by_attempt.get(r["attempt_id"], [])
    if upto_first_completion and is_nudged(r):
        nudge_step = next(e["step"] for e in r["events"] if e["type"] == "note")
        mine = [s for s in mine if call_step(s) <= nudge_step]
    return sum(span_cost(s, cached_is_subset) for s in mine)


print("STEP 7: cost (all spend includes crashed attempts; per task = / 600)")
print(f"  {'agent':9s} {'all spans':>10s} {'deduped':>9s} {'crash $':>8s} "
      f"{'$/task':>8s} {'$/task alt':>10s}")
cost_rows = {}
for agent in AGENTS:
    every_row = [r for r in rollouts if r["model"] == agent]       # crashes included
    naive = sum(span_cost(s) for s in spans if s["model"] == agent)
    total = sum(attempt_cost(r) for r in every_row)
    crash = sum(attempt_cost(r) for r in every_row if r["outcome_class"] == "harness_error")
    first = sum(attempt_cost(r, upto_first_completion=True) for r in every_row)
    alt = sum(attempt_cost(r, cached_is_subset=False) for r in every_row)
    cost_rows[agent] = {"total": total, "first": first}
    print(f"  {agent:9s} ${naive:9.2f} ${total:8.2f} ${crash:7.2f} "
          f"${total / 600:7.4f} ${alt / 600:9.4f}")
print("  ('alt' = cached tokens billed on top of input instead of as part of it)\n")

print("STEP 7: cost per task and per successful task")
print(f"  {'agent':9s} {'OBSERVED $/task':>16s} {'$/success':>10s}   "
      f"{'FIRST-COMPLETION $/task':>24s} {'$/success':>10s}")
for agent in AGENTS:
    obs_pass = sum(r["passed"] for r in chart_graded if r["model"] == agent)
    fc_pass = sum(r["passed"] for r in first_completion if r["model"] == agent)
    c = cost_rows[agent]
    print(f"  {agent:9s} ${c['total'] / 600:15.4f} ${c['total'] / obs_pass:9.4f}   "
          f"${c['first'] / 600:23.4f} ${c['first'] / fc_pass:9.4f}")
print()

# ---------------------------------------------------------------------------
# STEP 8: uncertainty (95% intervals) by cluster bootstrap.
#
# Every pass rate is an estimate from a sample of tasks. To see how much it
# could change with a different sample, we redraw the sample with replacement
# many times, recompute, and keep the middle 95% of the results.
#
# What goes "in the hat" matters. Attempts are not independent: the 5 trials
# of a task are near-copies, and the 120 tasks come from only 39 patients (one
# patient supplies 20 tasks). Resampling single attempts makes intervals too
# narrow. MAIN result: resample whole PATIENTS (all their tasks and trials move
# together), because patients are what was sampled and the customer cares about
# new patients. Task-level and attempt-level intervals are printed alongside to
# show the conclusions do not depend on this choice.
#
# Comparisons are PAIRED: in each redraw both agents get the same patients, and
# we take the difference. If its 95% interval includes zero, it is a tie.
# A task-level paired t-test is printed as a familiar cross-check.
# Fixed seed so every number reproduces exactly.
# ---------------------------------------------------------------------------
B = 4000
patient_of = {tid: t["patient"]["patient_id"] for tid, t in tasks.items()}
UNIT = {
    "patient": lambda r: patient_of[r["task_id"]],
    "task": lambda r: r["task_id"],
    "attempt": lambda r: (r["task_id"], r["trial"]),
}

# Cost of each attempt SLOT, crashes included (a crashed try plus its retry).
slot_cost = Counter()
for r in rollouts:
    slot_cost[(r["model"], r["task_id"], r["trial"])] += attempt_cost(r)
slot_cost_first = Counter()
for r in rollouts:
    slot_cost_first[(r["model"], r["task_id"], r["trial"])] += attempt_cost(r, upto_first_completion=True)


def cluster_totals(rows, agent, unit, costs):
    """Per cluster: [passes, attempts, cost] for one agent, in a fixed cluster order."""
    keys = sorted({UNIT[unit](r) for r in rows})
    index = {k: i for i, k in enumerate(keys)}
    t = np.zeros((len(keys), 3))
    for r in rows:
        if r["model"] == agent:
            i = index[UNIT[unit](r)]
            t[i] += (r["passed"], 1, costs[(agent, r["task_id"], r["trial"])])
    return t


def bootstrap_draws(n_clusters, seed):
    """B redraws of cluster indices. Same seed -> same redraws for every agent (pairing)."""
    return np.random.default_rng(seed).integers(0, n_clusters, size=(B, n_clusters))


def interval(values):
    lo, hi = np.percentile(values, [2.5, 97.5])
    return lo, hi


def agent_stats(rows, costs, unit, seed=0):
    """Point estimate and 95% interval for pass rate, $/task and $/success."""
    out = {}
    for agent in AGENTS:
        t = cluster_totals(rows, agent, unit, costs)
        draws = t[bootstrap_draws(len(t), seed)].sum(axis=1)      # B x [passes, n, cost]
        out[agent] = {
            "pass": (t[:, 0].sum() / t[:, 1].sum(), interval(draws[:, 0] / draws[:, 1])),
            "cost": (t[:, 2].sum() / t[:, 1].sum(), interval(draws[:, 2] / draws[:, 1])),
            "per_success": (t[:, 2].sum() / t[:, 0].sum(), interval(draws[:, 2] / draws[:, 0])),
        }
    return out


def paired_difference(rows, costs, a, b, unit, what="pass", seed=0):
    """b minus a on the same redrawn clusters; returns point estimate and 95% interval."""
    ta = cluster_totals(rows, a, unit, costs)
    tb = cluster_totals(rows, b, unit, costs)
    idx = bootstrap_draws(len(ta), seed)
    da, db = ta[idx].sum(axis=1), tb[idx].sum(axis=1)
    col = 0 if what == "pass" else 2
    point = tb[:, col].sum() / tb[:, 1].sum() - ta[:, col].sum() / ta[:, 1].sum()
    return point, interval(db[:, col] / db[:, 1] - da[:, col] / da[:, 1])


for view, rows, costs in [("FIRST-COMPLETION", first_completion, slot_cost_first),
                          ("OBSERVED", chart_graded, slot_cost)]:
    print(f"STEP 8: {view} pass rate with 95% intervals")
    stats = {u: agent_stats(rows, costs, u) for u in ("patient", "task", "attempt")}
    for agent in AGENTS:
        p, (lo, hi) = stats["patient"][agent]["pass"]
        _, (tlo, thi) = stats["task"][agent]["pass"]
        _, (alo, ahi) = stats["attempt"][agent]["pass"]
        print(f"  {agent:9s} {p:5.1%}  patient [{lo:5.1%}, {hi:5.1%}]   "
              f"task [{tlo:5.1%}, {thi:5.1%}]   attempt [{alo:5.1%}, {ahi:5.1%}]")
    print(f"  cost per task and per success (patient-level intervals)")
    for agent in AGENTS:
        c, (clo, chi) = stats["patient"][agent]["cost"]
        s, (slo, shi) = stats["patient"][agent]["per_success"]
        print(f"  {agent:9s} ${c:.4f} [${clo:.4f}, ${chi:.4f}]   "
              f"per success ${s:.4f} [${slo:.4f}, ${shi:.4f}]")
    print()

print("STEP 8: paired differences, FIRST-COMPLETION pass rate (second minus first)")
pairs = [("atlas", "borealis"), ("atlas", "cirrus"), ("atlas", "dune"),
         ("borealis", "cirrus"), ("borealis", "dune"), ("dune", "cirrus")]
for a, b in pairs:
    p, (lo, hi) = paired_difference(first_completion, slot_cost_first, a, b, "patient")
    _, (tlo, thi) = paired_difference(first_completion, slot_cost_first, a, b, "task")
    verdict = "tie (includes 0)" if lo <= 0 <= hi else (f"{b} better" if lo > 0 else f"{a} better")
    print(f"  {b:8s} - {a:8s} {p * 100:+5.1f} pts  patient [{lo * 100:+5.1f}, {hi * 100:+5.1f}]  "
          f"task [{tlo * 100:+5.1f}, {thi * 100:+5.1f}]  -> {verdict}")
p, (lo, hi) = paired_difference(chart_graded, slot_cost, "atlas", "borealis", "patient")
print(f"  OBSERVED borealis - atlas {p * 100:+5.1f} pts  patient [{lo * 100:+5.1f}, {hi * 100:+5.1f}]")
p, (lo, hi) = paired_difference(first_completion, slot_cost_first, "atlas", "borealis", "patient", what="cost")
print(f"  COST per task, borealis - atlas: ${p:+.4f}  patient [${lo:+.4f}, ${hi:+.4f}]\n")

# Cross-check: classic paired t-test on per-task differences (120 pairs).
# Each task has 5 trials per agent, so the mean of per-task differences equals
# the overall difference. Ignores patient grouping, so compare it with the
# task-level bootstrap above. t(0.975, df=119) = 1.980 from a t-table.
T_CRIT_119 = 1.980
print("STEP 8: cross-check, paired t-test on per-task differences (first completion)")
for a, b in [("atlas", "borealis"), ("dune", "cirrus"), ("atlas", "cirrus")]:
    rate = {}
    for r in first_completion:
        rate.setdefault((r["model"], r["task_id"]), []).append(r["passed"])
    d = np.array([np.mean(rate[(b, t)]) - np.mean(rate[(a, t)]) for t in sorted(tasks)])
    se = d.std(ddof=1) / np.sqrt(len(d))
    print(f"  {b:8s} - {a:8s} {d.mean() * 100:+5.1f} pts  "
          f"t-interval [{(d.mean() - T_CRIT_119 * se) * 100:+5.1f}, {(d.mean() + T_CRIT_119 * se) * 100:+5.1f}]")
print()

# ---------------------------------------------------------------------------
# STEP 9: final leaderboard. Every number in the AUDIT.md summary tables is
# printed here. Intervals are patient-level 95% (same seed as step 8).
# ---------------------------------------------------------------------------
fc = agent_stats(first_completion, slot_cost_first, "patient")
ob = agent_stats(chart_graded, slot_cost, "patient")


def share(rows, agent, test):
    mine = [r for r in rows if r["model"] == agent]
    return sum(test(r) for r in mine) / len(mine)


print("=" * 100)
print("FINAL LEADERBOARD (120 tasks x 5 trials per agent; 95% patient-level intervals)")
print("=" * 100)
print("Ranking view: FIRST COMPLETION (underlying agent)")
print(f"  {'agent':9s} {'pass rate':>23s} {'$/task':>9s} {'$/success':>10s} {"pass, needs action":>19s} {'balanced':>9s}")
for agent in AGENTS:
    p, (lo, hi) = fc[agent]["pass"]
    mine = [r for r in first_completion if r["model"] == agent]
    act = [r["passed"] for r in mine if needs_action[r["task_id"]]]
    non = [r["passed"] for r in mine if not needs_action[r["task_id"]]]
    a, n = sum(act) / len(act), sum(non) / len(non)
    print(f"  {agent:9s} {p:6.1%} [{lo:5.1%}, {hi:5.1%}] ${fc[agent]['cost'][0]:8.4f} "
          f"${fc[agent]['per_success'][0]:9.4f} {a:19.1%} {(a + n) / 2:9.1%}")
print(f"  {'do-nothing':9s} {(120 - n_action_tasks) / 120:6.1%} {'':16s} {'$0':>9s} {'-':>10s} {0:19.1%} {0.5:9.1%}")

print("\nDeployed view: OBSERVED (agent + this harness) and reliability")
print(f"  {'agent':9s} {'pass rate':>23s} {'$/task':>9s} {'$/success':>10s} {'strict':>7s} "
      f"{'completed':>10s} {'crashed':>8s} {'nudged':>7s}")
for agent in AGENTS:
    p, (lo, hi) = ob[agent]["pass"]
    strict_rate = share(strict, agent, lambda r: r["passed"])
    done = share(attempts, agent, lambda r: r["outcome_class"] == "completed")
    crash_rate = sum(r["model"] == agent for r in crashes) / sum(r["model"] == agent for r in rollouts)
    nudge_rate = share(attempts, agent, is_nudged)
    print(f"  {agent:9s} {p:6.1%} [{lo:5.1%}, {hi:5.1%}] ${ob[agent]['cost'][0]:8.4f} "
          f"${ob[agent]['per_success'][0]:9.4f} {strict_rate:7.1%} {done:10.1%} {crash_rate:8.1%} {nudge_rate:7.1%}")
print()
