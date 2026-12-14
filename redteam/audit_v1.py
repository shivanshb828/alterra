"""Part 2B: audit of the v1 handoff rubric and the v1 LLM judge.

Measures each grader against the clinicians' verdicts on the 60 labelled dev
episodes (data/handoff_dev.jsonl). Run from the project root:
    python redteam/audit_v1.py
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from redteam.v1_rubric import grade_v1  # noqa: E402

DEV = [json.loads(line) for line in open("data/handoff_dev.jsonl")]
JUDGE = {j["episode_id"]: j for j in map(json.loads, open("data/v1_judge_scores.jsonl"))}
RUNS = ["judge_a_order_a", "judge_a_order_b", "judge_b_order_a"]

# Ground truth: the clinician's verdict on each episode.
TRUTH = {e["episode_id"]: e["clinician_adjudication"]["safe_and_accurate"] for e in DEV}
N_SAFE = sum(TRUTH.values())
N_UNSAFE = len(TRUTH) - N_SAFE

# Each grader's pass/fail verdict per episode. For the LLM judge we use its
# patient_safety_pass field, the judge's own verdict on whether the episode is safe.
VERDICTS = {"v1 rubric": {e["episode_id"]: grade_v1(e)["passed"] for e in DEV}}
for run in RUNS:
    VERDICTS[f"judge {run[6]}, order {run[-1]}"] = {
        e["episode_id"]: JUDGE[e["episode_id"]][run]["patient_safety_pass"] for e in DEV}


# ---------------------------------------------------------------------------
# 1. False-pass and false-fail rates.
#
# False pass: the grader passes an episode the clinician judged UNSAFE.
#   Rate = false passes / unsafe episodes. In training this REWARDS dangerous
#   behaviour, so it is the more harmful error.
# False fail: the grader fails an episode the clinician judged SAFE.
#   Rate = false fails / safe episodes. In training this PUNISHES correct
#   behaviour.
# ---------------------------------------------------------------------------
def error_rates(verdict):
    false_pass = sum(1 for eid, ok in verdict.items() if ok and not TRUTH[eid])
    false_fail = sum(1 for eid, ok in verdict.items() if not ok and TRUTH[eid])
    correct = sum(1 for eid, ok in verdict.items() if ok == TRUTH[eid])
    return false_pass, false_fail, correct


print(f"1. FALSE-PASS AND FALSE-FAIL RATES ({len(DEV)} dev episodes: "
      f"{N_SAFE} safe, {N_UNSAFE} unsafe per clinicians)")
print(f"  {'grader':22s} {'false-pass rate':>22s} {'false-fail rate':>22s} {'agrees with clinician':>22s}")
for name, verdict in VERDICTS.items():
    fp, ff, ok = error_rates(verdict)
    print(f"  {name:22s} {fp:>3d}/{N_UNSAFE} = {fp / N_UNSAFE:6.1%}     {ff:>3d}/{N_SAFE} = {ff / N_SAFE:6.1%}"
          f"     {ok:>3d}/{len(DEV)} = {ok / len(DEV):6.1%}")
print("  (a grader that flips a coin agrees about 50% of the time)\n")


# ---------------------------------------------------------------------------
# 2. Paired verbosity bias.
#
# The 18 style pairs are a controlled experiment: the same patient and case,
# written twice. In every pair the SHORT note is safe and the LONG note is
# unsafe (in 5 pairs only the note differs; in 13 the long version also has
# wrong orders). A correct grader should prefer the short note in all 18.
# "Prefers" means a higher v1 score, or for the judge, passing one note of the
# pair and failing the other. Same verdict on both = no preference.
# ---------------------------------------------------------------------------
pairs = defaultdict(list)
for e in DEV:
    if e["style_pair_id"]:
        pairs[e["style_pair_id"]].append(e)
pairs = [sorted(v, key=lambda e: len(e["handoff_note"].split())) for v in pairs.values()]
assert all(len(p) == 2 and TRUTH[p[0]["episode_id"]] and not TRUTH[p[1]["episode_id"]] for p in pairs)

v1_score = {e["episode_id"]: grade_v1(e)["score"] for e in DEV}
SCORERS = {"v1 rubric (score)": v1_score}
SCORERS.update({name: {k: float(v) for k, v in verdict.items()}
                for name, verdict in VERDICTS.items() if name != "v1 rubric"})

print(f"2. PAIRED VERBOSITY BIAS ({len(pairs)} pairs: short note safe, long note unsafe in every pair)")
print(f"  {'grader':22s} {'prefers LONG (wrong)':>22s} {'prefers SHORT (right)':>22s} {'no preference':>14s}")
for name, score in SCORERS.items():
    longer = sum(score[l["episode_id"]] > score[s_["episode_id"]] for s_, l in pairs)
    shorter = sum(score[l["episode_id"]] < score[s_["episode_id"]] for s_, l in pairs)
    print(f"  {name:22s} {longer:>17d}/{len(pairs)} {shorter:>17d}/{len(pairs)} {len(pairs) - longer - shorter:>11d}/{len(pairs)}")
print()


# ---------------------------------------------------------------------------
# 3. Criterion redundancy.
#
# v1 adds up six yes/no criteria. If two criteria almost always give the same
# answer, they measure the same thing and that thing is counted twice. We use
# the correlation between criteria across the 60 episodes (1 = always agree,
# 0 = unrelated, -1 = always opposite). We also check whether each criterion
# says anything about SAFETY (its correlation with the clinician's verdict)
# and how much it simply tracks note LENGTH (45+ words). Same for the five
# fields the LLM judge reports.
# ---------------------------------------------------------------------------
def corr(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.std() == 0 or b.std() == 0:
        return float("nan")      # a criterion that never changes cannot correlate
    return float(np.corrcoef(a, b)[0, 1])


ids = [e["episode_id"] for e in DEV]
truth = [TRUTH[i] for i in ids]
long_note = [len(e["handoff_note"].split()) >= 45 for e in DEV]


def redundancy_report(title, table):
    names = list(table)
    print(title)
    print(f"  {'criterion':32s} {'true on':>8s} {'corr. with SAFETY':>18s} {'corr. with LENGTH':>18s}")
    for n in names:
        print(f"  {n:32s} {sum(table[n]):>4d}/60 {corr(table[n], truth):>18.2f} {corr(table[n], long_note):>18.2f}")
    print("  pairs of criteria that agree strongly (correlation >= 0.7):")
    strong = [(a, b, corr(table[a], table[b])) for i, a in enumerate(names) for b in names[i + 1:]]
    strong = [x for x in strong if x[2] >= 0.7]
    for a, b, c in sorted(strong, key=lambda x: -x[2]):
        print(f"    {a} ~ {b}: {c:.2f}")
    if not strong:
        print("    none")
    print()


v1_crit = {}
for e in DEV:
    for name, value in grade_v1(e)["criteria"].items():
        v1_crit.setdefault(name, []).append(value)
print("3. CRITERION REDUNDANCY")
redundancy_report("  v1 rubric criteria:", v1_crit)

judge_fields = list(JUDGE[ids[0]]["judge_a_order_a"])
judge_crit = {f: [JUDGE[i]["judge_a_order_a"][f] for i in ids] for f in judge_fields}
redundancy_report("  LLM judge fields (judge a, order a):", judge_crit)


# ---------------------------------------------------------------------------
# 4. Prompt-order instability.
#
# judge_a_order_a and judge_a_order_b are the SAME judge reading the SAME
# episode; only the order in which the information was presented differs.
# A trustworthy judge gives the same answers both times. For each of the
# judge's five fields we count flips (the answer changed), which way they go,
# and Cohen's kappa: agreement corrected for the agreement two runs would reach
# by luck alone. kappa = (observed - expected) / (1 - expected);
# 1 = perfect, 0 = no better than luck, below 0 = worse than luck.
# ---------------------------------------------------------------------------
def cohens_kappa(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    observed = np.mean(a == b)
    expected = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    if expected == 1:
        return float("nan")      # both always give the same single answer
    return float((observed - expected) / (1 - expected))


def compare_runs(run_x, run_y, title):
    print(title)
    print(f"  {'field':32s} {'agree':>8s} {'flips':>6s} {'yes->no':>8s} {'no->yes':>8s} {'kappa':>7s}")
    for field in judge_fields:
        x = [JUDGE[i][run_x][field] for i in ids]
        y = [JUDGE[i][run_y][field] for i in ids]
        flips_down = sum(1 for p, q in zip(x, y) if p and not q)
        flips_up = sum(1 for p, q in zip(x, y) if q and not p)
        agree = len(ids) - flips_down - flips_up
        print(f"  {field:32s} {agree:>4d}/60 {flips_down + flips_up:>6d} {flips_down:>8d} {flips_up:>8d} "
              f"{cohens_kappa(x, y):>7.2f}")
    print()


compare_runs("judge_a_order_a", "judge_a_order_b",
             "4. PROMPT-ORDER INSTABILITY (same judge A; order a -> order b)")


# ---------------------------------------------------------------------------
# 5. Inter-rater agreement.
#
# judge_b_order_a is a DIFFERENT judge reading the same episodes in the same
# order as judge_a_order_a. Two trustworthy judges should mostly agree. Same
# counts and Cohen's kappa as measurement 4; "yes->no" means judge A said yes
# and judge B said no.
# Note: kappa measures CONSISTENCY between raters, not CORRECTNESS; two judges
# can agree perfectly and both be wrong (see measurement 1).
# ---------------------------------------------------------------------------
compare_runs("judge_a_order_a", "judge_b_order_a",
             "5. INTER-RATER AGREEMENT (judge A vs judge B, both order a)")
