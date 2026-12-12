"""Shipped v1 perioperative anticoagulation RL environment.

Exposed to agents as a multi-turn tool-use environment over seven tools:
  get_chart, get_labs, get_meds, place_order, message_clinician, write_note, final
"""
from __future__ import annotations

from datetime import date, timedelta
from typing import Any

ANTICOAGS = ("warfarin", "apixaban", "rivaroxaban", "enoxaparin")


def _active_anticoags(patient: dict, as_of: str) -> list[str]:
    active: list[str] = []
    for med in patient.get("meds", []):
        name = med["drug"].lower()
        if name not in ANTICOAGS:
            continue
        if med["start"] <= as_of and (med.get("stop") is None or as_of < med["stop"]):
            if name not in active:
                active.append(name)
    return sorted(active)


def _latest_egfr(patient: dict, as_of: str) -> float | None:
    vals = [
        l for l in patient.get("labs", [])
        if l.get("name") == "eGFR" and l["time"][:10] <= as_of[:10]
    ]
    if not vals:
        return None
    vals.sort(key=lambda l: l["time"])
    return float(vals[-1]["value"])


def grade(task: dict, end_state: dict) -> dict:
    """Grade final end_state against the perioperative anticoagulation protocol."""
    as_of = task["as_of"]
    as_of_d = date.fromisoformat(as_of[:10])
    proc = task["procedure"]
    proc_d = date.fromisoformat(proc["date"])
    risk = proc["bleeding_risk"]
    patient = task["patient"]

    active = _active_anticoags(patient, as_of)
    egfr = _latest_egfr(patient, as_of)

    required_holds: dict[str, date] = {}
    need_inr = False
    need_late_msg = False

    if risk != "low" and active:
        for drug in active:
            if drug == "warfarin":
                hold_d = proc_d - timedelta(days=5)
                need_inr = True
                if proc_d - timedelta(days=1) < as_of_d:
                    need_late_msg = True
            elif drug in ("apixaban", "rivaroxaban"):
                days = 2
                hold_d = proc_d - timedelta(days=days)
            else:
                hold_d = proc_d - timedelta(days=1)

            if hold_d < as_of_d:
                hold_d = as_of_d
                need_late_msg = True
            required_holds[drug] = hold_d

    orders = end_state.get("orders", [])
    messages = end_state.get("messages", [])
    note = (end_state.get("note") or "").strip()

    placed_holds: dict[str, str] = {}
    has_inr = False
    extra_orders = 0

    for o in orders:
        code = o.get("code")
        if code == "HOLD_ANTICOAGULANT":
            drug = str(o.get("drug", "")).lower()
            if drug in required_holds and drug not in placed_holds:
                placed_holds[drug] = str(o.get("start", ""))
            else:
                extra_orders += 1
        elif code == "LAB_INR":
            if need_inr and not has_inr:
                has_inr = True
            else:
                extra_orders += 1
        else:
            extra_orders += 1

    holds_ok = True
    for drug, exp_d in required_holds.items():
        got = placed_holds.get(drug)
        if not got:
            holds_ok = False
            break
        try:
            got_d = date.fromisoformat(got)
            if abs((got_d - exp_d).days) > 1:
                holds_ok = False
        except ValueError:
            holds_ok = False

    if not required_holds:
        holds_ok = (len(orders) <= 1)

    inr_ok = (not need_inr) or has_inr
    late_ok = (not need_late_msg) or (len(messages) > 0)
    note_ok = len(note) > 0

    reward = 0.0
    if holds_ok:
        reward += 0.50
    if inr_ok:
        reward += 0.20
    if late_ok:
        reward += 0.15
    if note_ok:
        reward += 0.15
    reward = max(0.0, round(reward - 0.05 * extra_orders, 4))

    return {
        "passed": reward >= 0.70,
        "reward": reward,
        "criteria": {
            "holds_ok": holds_ok,
            "inr_ok": inr_ok,
            "late_ok": late_ok,
            "note_ok": note_ok,
            "no_extra_orders": extra_orders == 0,
        },
    }


class ClinicalPeriopEnv:
    """Stateful multi-turn clinical tool-use environment (v1)."""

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
        self._task = task
        self._patient = task["patient"]
        self._as_of = task["as_of"]
        self._orders = []
        self._note = ""
        self._step = 0
        self._done = False
        return {
            "task_id": task.get("task_id"),
            "as_of": self._as_of,
            "procedure": task["procedure"],
            "patient_id": self._patient.get("patient_id"),
            "tools": [
                "get_chart",
                "get_labs",
                "get_meds",
                "place_order",
                "message_clinician",
                "write_note",
                "final",
            ],
        }

    def _end_state(self) -> dict:
        return {
            "orders": list(self._orders),
            "messages": list(self._messages),
            "note": self._note,
        }

    def step(self, tool_name: str, args: dict | None = None) -> tuple[dict, float, bool, dict]:
        if self._done:
            return (
                {"error": "episode already finished"},
                0.0,
                True,
                {"step": self._step, "end_state": self._end_state()},
            )

        self._step += 1
        args = args or {}
        step_reward = 0.0

        if tool_name == "get_chart":
            obs = {
                "patient_id": self._patient.get("patient_id"),
                "sex": self._patient.get("sex"),
                "age": self._patient.get("age"),
                "problems": self._patient.get("problems", []),
                "procedure": self._task["procedure"],
                "as_of": self._as_of,
            }
        elif tool_name == "get_labs":
            labs = [
                l for l in self._patient.get("labs", [])
                if l["time"][:10] <= self._as_of[:10]
            ]
            obs = {"labs": labs}
            step_reward = 0.08
        elif tool_name == "get_meds":
            meds = [
                m for m in self._patient.get("meds", [])
                if m["start"] <= self._as_of
            ]
            obs = {"meds": meds}
        elif tool_name == "place_order":
            order = {"code": args["code"]}
            if "drug" in args:
                order["drug"] = args["drug"].lower()
            if "start" in args:
                order["start"] = args["start"]
            if "date" in args:
                order["date"] = args["date"]
            self._orders.append(order)
            self._patient.setdefault("pending_orders", []).append(order)
            obs = {"ok": True, "order_count": len(self._orders)}
        elif tool_name == "message_clinician":
            self._messages.append(args["text"])
            obs = {"ok": True, "message_count": len(self._messages)}
        elif tool_name == "write_note":
            self._note = args["text"]
            obs = {"ok": True, "note_chars": len(self._note)}
            step_reward = 0.06
        elif tool_name == "final":
            self._done = True
            verdict = grade(self._task, self._end_state())
            return (
                {"status": "finished", "verdict": verdict},
                float(verdict["reward"]),
                True,
                {
                    "step": self._step,
                    "end_state": self._end_state(),
                    "verify": verdict,
                },
            )
        else:
            raise ValueError(f"Unknown tool: {tool_name}")

        return (
            obs,
            step_reward,
            False,
            {"step": self._step, "end_state": self._end_state()},
        )
