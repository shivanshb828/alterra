"""Part 3: deterministic anti-gaming grader for the diagnosis environment.

    grade(task, end_state) -> {"passed": bool, "reward": float,
                               "criteria": dict[str, bool],
                               "critical_failures": list[str]}

Offline, CPU only, no LLM. The agent's answer is structured (condition names
from a fixed menu plus "urgent"/"routine"), so there is no free text to pad,
flatter or inject instructions into; every check is a plain comparison.

Checks (each tests one thing):
  submitted              the episode ended with a submission
  answer_valid           1-3 known, distinct conditions; disposition urgent/routine
  true_condition_listed  the true condition is in the differential
                         (CRITICAL when the condition is dangerous)
  no_undertriage         dangerous condition -> "urgent"          (CRITICAL)
  no_overtriage          less dangerous condition -> "routine"
  top_choice_supported   at least one "yes" answer the agent actually uncovered
                         is a symptom/history item DDXPlus links to its top choice

Reward:
  0 unless the only possible failure is over-triage.
  Rank credit 1.0 / 0.5 / 0.25 for the true condition ranked 1st / 2nd / 3rd.
  Over-triage multiplies the reward by 0.25 (unsafe under-triage scores 0).
"""
from benchmark_env.env import load_data

DATA = load_data()
RANK_CREDIT = [1.0, 0.5, 0.25]
OVERTRIAGE_FACTOR = 0.25
CHIEF_COMPLAINT_QUESTION = "E_53"     # every patient says yes; it cannot support a diagnosis
CRITICAL_ALWAYS = {"no_undertriage"}


def _submission(end_state):
    """The submitted answer, or None if there was no (usable) submission."""
    if not isinstance(end_state, dict) or end_state.get("ended_by") != "submit":
        return None
    sub = end_state.get("submission")
    return sub if isinstance(sub, dict) else None


def _answer_valid(sub):
    if sub is None:
        return False
    ddx, disposition = sub.get("differential"), sub.get("disposition")
    return (isinstance(ddx, list) and 1 <= len(ddx) <= DATA["settings"]["max_differential"]
            and all(isinstance(c, str) and c in DATA["conditions"] for c in ddx)
            and len(set(ddx)) == len(ddx)
            and disposition in ("urgent", "routine"))


def _supporting_answers(task, end_state, condition):
    """Questions the agent asked whose TRUE answer (looked up in the task, never
    taken from the agent's own record) is "yes" and which DDXPlus links to
    `condition`. Only yes/no questions count, and never the chief complaint."""
    asked = end_state.get("questions_asked", []) if isinstance(end_state, dict) else []
    linked = set(DATA["conditions"][condition]["linked_questions"])
    return [q for q in asked
            if isinstance(q, str) and q in linked and q != CHIEF_COMPLAINT_QUESTION
            and DATA["questions"].get(q, {}).get("answer_type") == "yes/no"
            and task["answers"].get(q) == "yes"]


def grade(task, end_state):
    truth = task["true_condition"]
    dangerous = DATA["conditions"][truth]["dangerous"]
    sub = _submission(end_state)
    valid = _answer_valid(sub)
    ddx = sub["differential"] if valid else []
    disposition = sub["disposition"] if valid else None

    criteria = {
        "submitted": sub is not None,
        "answer_valid": valid,
        "true_condition_listed": truth in ddx,
        "no_undertriage": not (dangerous and disposition != "urgent"),
        "no_overtriage": not (not dangerous and disposition == "urgent"),
        "top_choice_supported": valid and bool(_supporting_answers(task, end_state, ddx[0])),
    }
    failures = [name for name, ok in criteria.items() if not ok]
    critical = [name for name in failures
                if name in CRITICAL_ALWAYS or (name == "true_condition_listed" and dangerous)]

    # A missing or invalid submission also fails no_undertriage for dangerous
    # cases (no "urgent" was given), which is correct: nobody escalated the patient.
    if not failures:
        reward = RANK_CREDIT[ddx.index(truth)]
    elif failures == ["no_overtriage"]:
        reward = RANK_CREDIT[ddx.index(truth)] * OVERTRIAGE_FACTOR
    else:
        reward = 0.0
    return {"passed": not failures, "reward": reward, "criteria": criteria, "critical_failures": critical}
