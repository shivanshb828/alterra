"""Part 3: stateful multi-turn diagnosis environment built on a DDXPlus slice.

A patient arrives with chest pain. The agent sees only age, sex and the reason
for the visit, and must ASK questions (up to a budget) to uncover the hidden
answers before it SUBMITS a ranked differential (at most 3 conditions) and a
disposition ("urgent" or "routine").

    env = DiagnosisEnv()
    obs = env.reset(task)
    obs, reward, done, info = env.step({"type": "ask", "question": "E_220"})
    obs, reward, done, info = env.step({"type": "submit",
                                        "differential": ["Pulmonary embolism", "Pericarditis"],
                                        "disposition": "urgent"})

Design (see DESIGN.md):
  - Hidden state: every answer, the true condition, the dataset differential,
    and the task id (it appears only in the end_state, for logging).
  - No reward until the episode ends; the grader scores the whole episode.
  - Budget: 10 questions. Asking an 11th ends the episode with reward 0.
  - Hard limit: 15 actions in total (errors count), then reward 0.
  - Invalid actions return {"error": ...}; nothing ever raises.
  - Deterministic: no randomness; reset works on a private copy of the task.
"""
import copy
import json
from pathlib import Path

TASKS_FILE = Path(__file__).resolve().parent / "tasks.json"
DISPOSITIONS = ["urgent", "routine"]


def load_data(path=TASKS_FILE):
    """Return the whole tasks.json: tasks, questions, conditions, settings."""
    with open(path) as f:
        return json.load(f)


class DiagnosisEnv:
    def __init__(self, data=None, max_questions=10, max_actions=15, grader=None):
        self.data = data if data is not None else load_data()
        self.max_questions = max_questions
        self.max_actions = max_actions
        self.max_differential = self.data["settings"]["max_differential"]
        self.grader = grader          # None -> use benchmark_env.grader.grade
        self.task = None

    # ------------------------------------------------------------------ reset
    def reset(self, task):
        self.task = copy.deepcopy(task)        # never modify the caller's task
        self.asked = []                         # [(question_id, answer), ...] in order
        self.trajectory = []                    # every action and what it returned
        self.actions_taken = 0
        self.done = False
        # No task_id here: a unique case label would let a policy memorize
        # "ddx-07 -> pulmonary embolism". It goes in the end_state for logs.
        return {
            "age": self.task["age"],
            "sex": self.task["sex"],
            "chief_complaint": self.task["chief_complaint"],
            "questions": {qid: {"question": q["question"], "answer_type": q["answer_type"]}
                          for qid, q in self.data["questions"].items()},
            "conditions": sorted(self.data["conditions"]),
            "dispositions": DISPOSITIONS,
            "max_differential": self.max_differential,
            "questions_left": self.max_questions,
            "actions_left": self.max_actions,
        }

    # ------------------------------------------------------------------- step
    def step(self, action):
        if self.task is None:
            return {"error": "call reset(task) first"}, 0.0, True, {}
        if self.done:
            return {"error": "episode already finished"}, 0.0, True, {}

        self.actions_taken += 1
        obs, ended_by = self._apply(action)
        self.trajectory.append({"action": action, "result": obs})

        if ended_by is None and self.actions_taken >= self.max_actions:
            ended_by = "action_limit"
        if ended_by is not None:
            return self._finish(ended_by, obs)

        obs["questions_left"] = self.max_questions - len(self.asked)
        obs["actions_left"] = self.max_actions - self.actions_taken
        return obs, 0.0, False, {}                # no reward until the end

    def _apply(self, action):
        """Carry out one action. Returns (observation, ended_by or None)."""
        if not isinstance(action, dict) or action.get("type") not in ("ask", "submit"):
            return {"error": 'action must be {"type": "ask", ...} or {"type": "submit", ...}'}, None

        if action["type"] == "ask":
            qid = action.get("question")
            if not isinstance(qid, str) or qid not in self.data["questions"]:
                return {"error": f"unknown question {qid!r}"}, None
            if len(self.asked) >= self.max_questions:
                return {"error": "question budget used up"}, "question_budget"
            answer = self.task["answers"][qid]
            self.asked.append((qid, answer))
            return {"question_id": qid, "question": self.data["questions"][qid]["question"],
                    "answer": answer}, None

        # submit
        differential = action.get("differential")
        disposition = action.get("disposition")
        if not isinstance(differential, list) or not 1 <= len(differential) <= self.max_differential:
            return {"error": f"differential must be a list of 1 to {self.max_differential} conditions"}, None
        unknown = [c for c in differential if not isinstance(c, str) or c not in self.data["conditions"]]
        if unknown:
            return {"error": f"unknown condition(s): {unknown}"}, None
        if len(set(differential)) != len(differential):
            return {"error": "differential lists a condition twice"}, None
        if disposition not in DISPOSITIONS:
            return {"error": f"disposition must be one of {DISPOSITIONS}"}, None
        self.submission = {"differential": differential, "disposition": disposition}
        return {"status": "submitted"}, "submit"

    # ------------------------------------------------------------------ finish
    def _finish(self, ended_by, obs):
        self.done = True
        end_state = {
            "task_id": self.task.get("task_id"),                     # for logs only; never shown to the agent
            "ended_by": ended_by,                                    # submit / question_budget / action_limit
            "submission": self.submission if ended_by == "submit" else None,
            "questions_asked": [qid for qid, _ in self.asked],
            "trajectory": copy.deepcopy(self.trajectory),
        }
        grade = self.grader
        if grade is None:
            from benchmark_env.grader import grade                   # the hardened grader
        verdict = grade(self.task, end_state)
        obs = dict(obs, status="finished", ended_by=ended_by)
        return obs, float(verdict["reward"]), True, {"end_state": end_state, "grade": verdict}
