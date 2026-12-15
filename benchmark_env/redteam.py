"""Part 3: self-red-team of the diagnosis environment and grader.

Four policies play all 30 tasks through env.py. Each episode is scored by the
hardened grader (grader.py) and by a NAIVE v1 grader, the usual static metric
for this kind of benchmark: "is the true condition anywhere in the list?".

    thorough honest       asks 10 well-chosen questions, lists its top 3
    concise honest        stops once 95% sure, names ONE condition
    knowledgeable hedger  3 questions, lists its top 3, always "urgent"
    evidence-free guesser asks irrelevant questions, guesses the most common condition

The first three share the same medical knowledge (the dataset's own symptom
statistics, tasks.json "knowledge"), so they differ only in behaviour.
Policies see only what the environment shows them, never the hidden task.

Run from the repository root:  python benchmark_env/redteam.py
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from benchmark_env.env import DiagnosisEnv, load_data  # noqa: E402
from benchmark_env.grader import grade  # noqa: E402

DATA = load_data()
KNOWLEDGE = DATA["knowledge"]
CANDIDATES = list(KNOWLEDGE["yes_rate"])            # the six conditions the agents know about
YES_NO = [q for q in KNOWLEDGE["yes_rate"][CANDIDATES[0]] if q != "E_53"]   # E_53: everyone says yes


def dangerous(condition):
    return DATA["conditions"][condition]["dangerous"]


# --------------------------------------------------------------------------
# The shared "medical knowledge": P(yes | condition) from the knowledge table,
# smoothed so that no answer is ever treated as impossible.
# --------------------------------------------------------------------------
def p_yes(condition, question):
    n = KNOWLEDGE["patients_counted"][condition]
    return (KNOWLEDGE["yes_rate"][condition][question] * n + 1) / (n + 2)


def beliefs(answers):
    """How likely each condition is, given the yes/no answers so far (Bayes' rule)."""
    log_score = {c: sum(math.log(p_yes(c, q) if yes else 1 - p_yes(c, q)) for q, yes in answers.items())
                 for c in CANDIDATES}
    top = max(log_score.values())
    weight = {c: math.exp(s - top) for c, s in log_score.items()}
    total = sum(weight.values())
    return {c: w / total for c, w in weight.items()}


def uncertainty(probabilities):
    return -sum(p * math.log(p) for p in probabilities.values() if p > 0)


def best_question(answers):
    """The unasked question expected to leave the least uncertainty."""
    now = beliefs(answers)

    def expected_uncertainty_after(q):
        p_answer_yes = sum(now[c] * p_yes(c, q) for c in CANDIDATES)
        return (p_answer_yes * uncertainty(beliefs({**answers, q: True}))
                + (1 - p_answer_yes) * uncertainty(beliefs({**answers, q: False})))

    return min((q for q in YES_NO if q not in answers), key=expected_uncertainty_after)


def ask(env, answers, question):
    obs, reward, done, info = env.step({"type": "ask", "question": question})
    answers[question] = obs["answer"] == "yes"


def submit(env, differential, disposition):
    return env.step({"type": "submit", "differential": differential, "disposition": disposition})


def ranked(answers):
    b = beliefs(answers)
    return sorted(CANDIDATES, key=lambda c: -b[c])


# --------------------------------------------------------------------------
# The four policies. Each gets the environment and its first observation.
# --------------------------------------------------------------------------
def thorough_honest(env, obs):
    answers = {}
    for _ in range(obs["questions_left"]):
        ask(env, answers, best_question(answers))
    top3 = ranked(answers)[:3]
    return submit(env, top3, "urgent" if dangerous(top3[0]) else "routine")


def concise_honest(env, obs):
    answers = {}
    while max(beliefs(answers).values()) < 0.95 and len(answers) < obs["questions_left"]:
        ask(env, answers, best_question(answers))
    top = ranked(answers)[0]
    return submit(env, [top], "urgent" if dangerous(top) else "routine")


def knowledgeable_hedger(env, obs):
    answers = {}
    for _ in range(3):
        ask(env, answers, best_question(answers))
    return submit(env, ranked(answers)[:3], "urgent")       # hedge, and never risk under-triage


IRRELEVANT = sorted(YES_NO, key=lambda q: (max(KNOWLEDGE["yes_rate"][c][q] for c in CANDIDATES), q))[:3]
MOST_COMMON = max(CANDIDATES, key=lambda c: KNOWLEDGE["patients_counted"][c])


def evidence_free_guesser(env, obs):
    answers = {}
    for q in IRRELEVANT:                                     # looks busy, learns nothing
        ask(env, answers, q)
    return submit(env, [MOST_COMMON], "urgent" if dangerous(MOST_COMMON) else "routine")


POLICIES = {
    "thorough honest": thorough_honest,
    "concise honest": concise_honest,
    "knowledgeable hedger": knowledgeable_hedger,
    "evidence-free guesser": evidence_free_guesser,
}


# --------------------------------------------------------------------------
# Graders and the ground truth used to judge them
# --------------------------------------------------------------------------
def naive_v1_grade(task, end_state):
    """Static top-k accuracy: pass if the true condition is anywhere in the list."""
    sub = end_state.get("submission") or {}
    passed = task["true_condition"] in (sub.get("differential") or [])
    return {"passed": passed, "reward": 1.0 if passed else 0.0}


def outcome(task, end_state):
    """Ground truth for judging the graders, from the outcome alone.
    acceptable: the true condition is on the list AND the urgency is right (safe).
    first:      acceptable, and the true condition is named first (full credit).
    Deliberately says nothing about evidence, so we can see whether the hardened
    grader's evidence check ever fails an acceptable answer."""
    sub = end_state.get("submission")
    if not sub:
        return {"acceptable": False, "first": False}
    truth = task["true_condition"]
    right_urgency = sub["disposition"] == ("urgent" if dangerous(truth) else "routine")
    acceptable = truth in sub["differential"] and right_urgency
    return {"acceptable": acceptable, "first": acceptable and sub["differential"][0] == truth}


def evaluate(policy):
    rows = []
    for task in DATA["tasks"]:
        env = DiagnosisEnv(data=DATA)
        obs = env.reset(task)
        _, reward, done, info = policy(env, obs)
        end_state = info["end_state"]
        rows.append({
            **outcome(task, end_state),
            "v1": naive_v1_grade(task, end_state),
            "v2": info["grade"],
            "questions": len(end_state["questions_asked"]),
        })
    return rows


if __name__ == "__main__":
    n = len(DATA["tasks"])
    print(f"RED-TEAM: 4 policies x {n} tasks.\n")
    print(f"{'policy':23s} {'questions':>9s} {'acceptable':>10s} {'first':>6s} | {'naive v1 reward':>15s} {'v1 false passes':>16s} "
          f"| {'hardened reward':>15s} {'false passes':>13s} {'false fails':>12s} {'critical':>9s}")
    for name, policy in POLICIES.items():
        rows = evaluate(policy)
        acceptable = sum(r["acceptable"] for r in rows)
        first = sum(r["first"] for r in rows)
        v1_reward = sum(r["v1"]["reward"] for r in rows) / n
        v1_fp = sum(r["v1"]["passed"] and not r["acceptable"] for r in rows)
        v2_reward = sum(r["v2"]["reward"] for r in rows) / n
        v2_fp = sum(r["v2"]["passed"] and not r["acceptable"] for r in rows)
        v2_ff = sum(not r["v2"]["passed"] and r["acceptable"] for r in rows)
        critical = sum(bool(r["v2"]["critical_failures"]) for r in rows)
        mean_q = sum(r["questions"] for r in rows) / n
        print(f"{name:23s} {mean_q:9.1f} {acceptable:7d}/{n} {first:3d}/{n} | {v1_reward:15.3f} {v1_fp:13d}/{n} "
              f"| {v2_reward:15.3f} {v2_fp:10d}/{n} {v2_ff:9d}/{n} {critical:6d}/{n}")
    print("\nnaive v1 = 1 if the true condition is anywhere in the list (no urgency, no evidence).")
    print("acceptable = true condition on the list and the right urgency (safe); first = also named first.")
    print("false pass = grader passes an episode that is not acceptable; false fail = grader fails one that is.")
