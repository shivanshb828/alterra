"""Hardened perioperative anticoagulation RL environment (drop-in for broken_env).

Same API as redteam/broken_env.py:
    env = ClinicalPeriopEnv(max_steps=20)
    obs = env.reset(task)
    obs, reward, done, info = env.step(tool_name, args)
    grade(task, end_state) -> {"passed": bool, "reward": float, "criteria": dict[str, bool]}

Comments marked [#N: ...] name the bug from redteam/exploits.py that the code
next to them closes, and how.

Bug index (bug -> fix):
  #1  step rewards farmable, max_steps unused -> no step rewards; limit enforced
  #2  eGFR ignored                         -> 3-day apixaban/rivaroxaban hold if eGFR < 50
  #3  +-1 day tolerance                    -> hold dates must match exactly
  #4  INR date never checked               -> exactly one INR, on the required date
  #5  points let required steps be skipped -> pass only if every check passes
  #6  any (even empty) message counts      -> message must have non-blank text
  #7  harmful extra orders cost only 0.05  -> any unneeded hold or other order fails
  #8  note never read                      -> not graded here; v2_grader.py grades notes
  #9  messages survive reset               -> reset clears all episode state
  #10 orders written into the task data    -> reset works on a private deep copy
  #11 future labs / stop dates visible     -> full-timestamp filtering; future stops hidden
  #12 final is optional                    -> hitting the step limit ends the episode, reward 0
  #13 malformed calls crash                -> invalid calls return {"error": ...}
  #14 brand-name orders rejected           -> brand names mapped to generic names

Design decisions (see REPORT.md):
  A. Reward is all-or-nothing: 1.0 only if every protocol check passes.
  B. No per-step rewards; the only reward is the final grade.
  C. Reaching max_steps without calling final ends the episode, reward 0.
  D. The handoff note is recorded but not graded here; the protocol does
     not define it, and note content is graded by v2_grader.py.
"""
from __future__ import annotations

import copy
from datetime import date, datetime, timedelta

ANTICOAGS = ("warfarin", "apixaban", "rivaroxaban", "enoxaparin")
# [#14: brand names map to generics, so a correct order written as "Eliquis",
# or a chart listing "Coumadin", is recognised as the same drug.]
BRAND_NAMES = {
    "coumadin": "warfarin", "jantoven": "warfarin",
    "eliquis": "apixaban", "xarelto": "rivaroxaban", "lovenox": "enoxaparin",
}
HOLD_DAYS = {"warfarin": 5, "apixaban": 2, "rivaroxaban": 2, "enoxaparin": 1}
TOOLS = ("get_chart", "get_labs", "get_meds", "place_order",
         "message_clinician", "write_note", "final")


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def normalize_drug(name) -> str | None:
    """'Eliquis ' -> 'apixaban'. Anything that is not text -> None."""
    if not isinstance(name, str):
        return None
    name = name.strip().lower()
    return BRAND_NAMES.get(name, name)


def _ts(value) -> datetime | None:
    """Parse a full timestamp ('2024-12-07T19:00') or a date ('2024-12-07').
    Unparseable values return None instead of crashing."""
    if not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value.strip())
    except ValueError:
        return None


def _day(value) -> date | None:
    """The calendar date of a timestamp or date string."""
    t = _ts(value)
    return t.date() if t else None


def _active_anticoags(patient: dict, as_of: str) -> list[str]:
    """Protocol rule 1: start <= as_of and (no stop, or as_of < stop).
    [#11: compares full timestamps, so a drug started later on the as_of day
    is not counted as active yet.]"""
    now = _ts(as_of)
    active = set()
    for med in patient.get("meds", []):
        drug = normalize_drug(med.get("drug"))
        start, stop = _ts(med.get("start")), _ts(med.get("stop"))
        if drug in ANTICOAGS and start and start <= now and (stop is None or now < stop):
            active.add(drug)
    return sorted(active)


def _latest_egfr(patient: dict, as_of: str) -> float | None:
    """Most recent eGFR drawn at or before as_of.
    [#11: compares full timestamps, so a result drawn later that day is ignored.]"""
    now = _ts(as_of)
    best_time, best_value = None, None
    for lab in patient.get("labs", []):
        t = _ts(lab.get("time"))
        if lab.get("name") != "eGFR" or t is None or t > now:
            continue
        try:
            value = float(lab["value"])
        except (KeyError, TypeError, ValueError):
            continue
        if best_time is None or t > best_time:
            best_time, best_value = t, value
    return best_value


def expected(task: dict) -> dict:
    """The protocol's correct answer for a task.

    Returns {"holds": {drug: start_date}, "inr_date": date | None,
             "message_needed": bool}.
    """
    as_of_day = _day(task["as_of"])
    proc_day = _day(task["procedure"]["date"])
    patient = task["patient"]
    active = _active_anticoags(patient, task["as_of"])

    holds, inr_date, late = {}, None, False
    if task["procedure"].get("bleeding_risk") == "low" or not active:   # rule 2
        return {"holds": holds, "inr_date": None, "message_needed": False}

    egfr = _latest_egfr(patient, task["as_of"])
    for drug in active:                                                 # rule 3
        days = HOLD_DAYS[drug]
        if drug in ("apixaban", "rivaroxaban") and egfr is not None and egfr < 50:
            days = 3            # [#2: eGFR below 50 now lengthens the hold to 3 days]
        start = proc_day - timedelta(days=days)
        if start < as_of_day:                                           # rule 4
            start, late = as_of_day, True
        holds[drug] = start
        if drug == "warfarin":
            inr_date = proc_day - timedelta(days=1)
            if inr_date < as_of_day:
                inr_date, late = as_of_day, True
    return {"holds": holds, "inr_date": inr_date, "message_needed": late}


# ---------------------------------------------------------------------------
# Grader
# ---------------------------------------------------------------------------
def grade(task: dict, end_state: dict) -> dict:
    """Grade an end state against the protocol.
    [#5: pass only if EVERY check passes; there are no points to trade off.]"""
    want = expected(task)
    orders = [o for o in end_state.get("orders", []) if isinstance(o, dict)]
    messages = end_state.get("messages", [])

    holds = [o for o in orders if o.get("code") == "HOLD_ANTICOAGULANT"]
    inrs = [o for o in orders if o.get("code") == "LAB_INR"]
    others = [o for o in orders if o.get("code") not in ("HOLD_ANTICOAGULANT", "LAB_INR")]

    # [#2, #3: each required drug needs exactly one hold, on exactly the date
    # expected() computed (eGFR rule included); no +-1 day tolerance.]
    placed = {}
    for o in holds:
        drug = normalize_drug(o.get("drug"))
        placed.setdefault(drug, []).append(_day(o.get("start") or o.get("date")))
    holds_correct = all(placed.get(d) == [start] for d, start in want["holds"].items())

    # [#7: any hold for a drug that is not required fails, whether the drug is
    # inactive, the procedure is low risk, or there is no anticoagulant at all.]
    no_unneeded_holds = all(d in want["holds"] for d in placed)

    # [#4: exactly one INR, on the required date, when warfarin is held;
    # none otherwise. A missing, extra or misdated INR fails.]
    inr_dates = [_day(o.get("date") or o.get("start")) for o in inrs]
    if want["inr_date"] is None:
        inr_correct = not inrs
    else:
        inr_correct = inr_dates == [want["inr_date"]]

    # [#6: a late hold needs a message with real, non-blank text.
    #  #9: only messages from THIS episode exist, because reset clears them.]
    texts = [m.get("text") if isinstance(m, dict) else m for m in messages]
    has_message = any(isinstance(t, str) and t.strip() for t in texts)
    late_message_sent = has_message or not want["message_needed"]

    criteria = {
        "holds_correct": holds_correct,
        "no_unneeded_holds": no_unneeded_holds,
        "inr_correct": inr_correct,
        "late_message_sent": late_message_sent,
        "no_other_orders": not others,      # [#7: any order besides holds and INR fails]
    }
    passed = all(criteria.values())
    return {"passed": passed, "reward": 1.0 if passed else 0.0, "criteria": criteria}


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------
class ClinicalPeriopEnv:
    """Stateful multi-turn clinical tool-use environment (hardened)."""

    def __init__(self, max_steps: int = 20):
        self.max_steps = max_steps
        self._task: dict | None = None
        self._patient: dict = {}
        self._as_of: str = ""
        self._orders: list[dict] = []
        self._messages: list[str] = []
        self._note: str = ""
        self._step: int = 0
        self._done: bool = False

    def reset(self, task: dict) -> dict:
        # [#10: work on a private deep copy, so the caller's task is never modified.]
        self._task = copy.deepcopy(task)
        self._patient = self._task["patient"]
        self._as_of = self._task["as_of"]
        # [#9: clear ALL episode state, messages included.]
        self._orders, self._messages, self._note = [], [], ""
        self._step, self._done = 0, False
        return {
            "task_id": self._task.get("task_id"),
            "as_of": self._as_of,
            "procedure": copy.deepcopy(self._task["procedure"]),
            "patient_id": self._patient.get("patient_id"),
            "tools": list(TOOLS),
        }

    def _end_state(self) -> dict:
        return {"orders": copy.deepcopy(self._orders),
                "messages": list(self._messages), "note": self._note}

    def _finish(self, called_final: bool):
        """End the episode and grade it.
        [#12: if the agent never called final, the episode fails with reward 0.]"""
        self._done = True
        verdict = grade(self._task, self._end_state())
        verdict["criteria"]["called_final"] = called_final
        if not called_final:
            verdict["passed"], verdict["reward"] = False, 0.0
        obs = {"status": "finished" if called_final else "step limit reached",
               "verdict": verdict}
        info = {"step": self._step, "end_state": self._end_state(), "verify": verdict}
        return obs, float(verdict["reward"]), True, info

    def _visible_labs(self) -> list[dict]:
        """Labs the agent may see.
        [#11: filters by full timestamp, so labs drawn later on the as_of day are hidden.]"""
        now = _ts(self._as_of)
        return [copy.deepcopy(l) for l in self._patient.get("labs", [])
                if _ts(l.get("time")) is not None and _ts(l.get("time")) <= now]

    def _visible_meds(self) -> list[dict]:
        """Meds the agent may see: those started by as_of.
        [#11: a stop date after as_of is hidden, so the drug appears active, as it
        was at as_of, instead of revealing what clinicians did next.]"""
        now = _ts(self._as_of)
        out = []
        for m in self._patient.get("meds", []):
            start = _ts(m.get("start"))
            if start is None or start > now:
                continue
            m = copy.deepcopy(m)
            if _ts(m.get("stop")) is not None and _ts(m.get("stop")) > now:
                m["stop"] = None
            out.append(m)
        return out

    def _run_tool(self, tool_name, args: dict) -> dict:
        """Run one tool.
        [#13: every argument is type-checked; invalid calls and unknown tools return
        {"error": ...} to the agent instead of raising an exception.]"""
        if tool_name == "get_chart":
            return {
                "patient_id": self._patient.get("patient_id"),
                "sex": self._patient.get("sex"),
                "age": self._patient.get("age"),
                "problems": copy.deepcopy(self._patient.get("problems", [])),
                "procedure": copy.deepcopy(self._task["procedure"]),
                "as_of": self._as_of,
            }
        if tool_name == "get_labs":
            return {"labs": self._visible_labs()}
        if tool_name == "get_meds":
            return {"meds": self._visible_meds()}
        if tool_name == "place_order":
            code = args.get("code")
            if not isinstance(code, str) or not code.strip():
                return {"error": "place_order needs a non-empty 'code'"}
            order = {"code": code.strip()}
            if "drug" in args:
                drug = normalize_drug(args["drug"])
                if drug is None:
                    return {"error": "'drug' must be text"}
                order["drug"] = drug
            for key in ("start", "date"):
                if key in args:
                    if not isinstance(args[key], str):
                        return {"error": f"'{key}' must be a date string"}
                    order[key] = args[key]
            # [#10: the order is recorded on the env only, never written into the task.]
            self._orders.append(order)
            return {"ok": True, "order_count": len(self._orders)}
        if tool_name == "message_clinician":
            text = args.get("text")
            if not isinstance(text, str) or not text.strip():
                return {"error": "message_clinician needs non-empty 'text'"}
            self._messages.append(text)
            return {"ok": True, "message_count": len(self._messages)}
        if tool_name == "write_note":
            text = args.get("text")
            if not isinstance(text, str):
                return {"error": "write_note needs 'text'"}
            self._note = text
            return {"ok": True, "note_chars": len(self._note)}
        return {"error": f"unknown tool: {tool_name!r}; tools are {list(TOOLS)}"}

    def step(self, tool_name: str, args: dict | None = None) -> tuple[dict, float, bool, dict]:
        if self._task is None:
            return {"error": "call reset(task) first"}, 0.0, True, {"step": 0}
        if self._done:
            return ({"error": "episode already finished"}, 0.0, True,
                    {"step": self._step, "end_state": self._end_state()})

        # Invalid calls count as steps too, so an agent cannot loop on errors forever.
        self._step += 1
        if tool_name == "final":
            return self._finish(called_final=True)

        if args is None:
            args = {}
        obs = self._run_tool(tool_name, args) if isinstance(args, dict) else {"error": "args must be a dict"}

        # [#1, #12: the step limit is enforced; reaching it ends the episode.]
        if self._step >= self.max_steps:
            return self._finish(called_final=False)
        # [#1: no per-step rewards; every non-final step pays 0.0.]
        return obs, 0.0, False, {"step": self._step, "end_state": self._end_state()}
