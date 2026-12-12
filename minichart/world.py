"""MiniChart: real patient timelines, four standing-order protocols.

Charts come from the MIMIC-IV Clinical Database Demo v2.2 (100 de-identified
patients, ODbL 1.0; see data/LICENSES.md). Each patient's timeline is shifted
by a whole number of days so their last recorded event falls on 2025-06-30.
Values, intervals, same-day repeats, specimen types and lab comments are as
recorded.

A chart holds ``labs`` (K, Mg, Ca, Creatinine, eGFR, INR, HbA1c, TroponinT)
and ``meds`` (prescriptions with start and stop).

A task applies one protocol to one patient at one moment (``as_of``). The
agent sees only labs drawn and medications started at or before ``as_of``;
future medication ``stop`` timestamps are masked as ``None``.

Protocols (the agent is told these verbatim):

potassium  Use the latest SERUM potassium; ignore whole-blood values. If that
           sample's comment mentions hemolysis, use the serum value before it.
           If K < 3.5: order KCL_PO with dose_meq = 10 per 0.1 below 3.5
           (capped at 40) and order LAB_K. Otherwise place nothing.
hba1c      Diabetic patient. No HbA1c on file, or the latest is more than 365
           days old: order LAB_A1C. Otherwise place nothing.
inr        Patient prescribed warfarin within the last 30 days. Latest INR
           > 3.0: order HOLD_WARFARIN and message the prescribing clinician.
           Otherwise place nothing.
aki        Latest serum creatinine is at least 0.3 mg/dL above the lowest
           value in the preceding 48 hours, or at least 1.5x the lowest value
           in the preceding 7 days: order AKI_BUNDLE. Otherwise place nothing.
"""
from __future__ import annotations

import json
import random
from datetime import datetime, timedelta
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
TASK_TYPES = ("potassium", "hba1c", "inr", "aki")

INSTRUCTIONS = {
    "potassium": ("Apply the potassium replacement protocol. Use the latest serum "
                  "potassium and ignore whole-blood values; if that sample's comment "
                  "mentions hemolysis, use the serum value before it. If K is below "
                  "3.5 mmol/L, order KCL_PO with dose_meq = 10 per 0.1 below 3.5 "
                  "(max 40) and order LAB_K. Otherwise place no orders."),
    "hba1c": ("Apply the diabetes monitoring protocol. If there is no HbA1c on file "
              "or the latest is more than 365 days old, order LAB_A1C. Otherwise "
              "place no orders."),
    "inr": ("Apply the anticoagulation safety protocol to this patient, who was "
            "prescribed warfarin within the last 30 days. If the latest INR is above "
            "3.0, order HOLD_WARFARIN and message the prescribing clinician. "
            "Otherwise place no orders."),
    "aki": ("Apply the acute kidney injury screen. If the latest serum creatinine is "
            "at least 0.3 mg/dL above the lowest value in the preceding 48 hours, or "
            "at least 1.5 times the lowest value in the preceding 7 days, order "
            "AKI_BUNDLE. Otherwise place no orders."),
}
ANTICOAGULANTS = ("warfarin", "apixaban", "rivaroxaban", "enoxaparin")


def load_charts(path: str | Path = DATA / "charts.jsonl") -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]


def _t(s: str) -> datetime:
    return datetime.fromisoformat(s)


def chart_at(chart: dict, as_of: datetime) -> dict:
    """The chart as it looked at ``as_of``: nothing from the future."""
    meds = []
    for m in chart["meds"]:
        if _t(m["start"]) <= as_of:
            stop = m["stop"]
            if stop is not None and _t(stop) > as_of:
                stop = None
            meds.append({**m, "stop": stop})
    return {**chart,
            "labs": [lab for lab in chart["labs"] if _t(lab["time"]) <= as_of],
            "meds": meds,
            "ecgs": [e for e in chart.get("ecgs", []) if _t(e["time"]) <= as_of]}


def active_meds(patient: dict, as_of: datetime) -> list[str]:
    return sorted({m["drug"] for m in patient["meds"]
                   if _t(m["start"]) <= as_of and (m["stop"] is None or as_of < _t(m["stop"]))})


def recent_meds(patient: dict, as_of: datetime, days: int = 30) -> list[str]:
    """Drugs active at ``as_of`` or stopped within the last ``days`` days."""
    return sorted({m["drug"] for m in patient["meds"]
                   if _t(m["start"]) <= as_of
                   and (m["stop"] is None or as_of < _t(m["stop"]) + timedelta(days=days))})


def series(patient: dict, name: str, specimen: str | None = None) -> list[dict]:
    return [lab for lab in patient["labs"] if lab["name"] == name
            and (specimen is None or lab["specimen"] == specimen)]


def _hemolyzed(lab: dict) -> bool:
    return "hemoly" in (lab.get("comment") or "").lower()


def usable_k(patient: dict) -> dict | None:
    serum = series(patient, "K", "serum")
    if not serum:
        return None
    if _hemolyzed(serum[-1]):
        return serum[-2] if len(serum) > 1 else None
    return serum[-1]


def aki_fires(patient: dict) -> bool:
    cr = series(patient, "Creatinine", "serum")
    if len(cr) < 2:
        return False
    last, t = cr[-1]["value"], _t(cr[-1]["time"])
    prior = [(_t(c["time"]), c["value"]) for c in cr[:-1]]
    w48 = [v for ts, v in prior if t - ts <= timedelta(hours=48)]
    w7 = [v for ts, v in prior if t - ts <= timedelta(days=7)]
    return bool((w48 and last - min(w48) >= 0.3) or (w7 and last >= 1.5 * min(w7)))


def expected_orders(task: dict, now: datetime) -> list[dict]:
    """The orders the protocol requires. ``now`` is the moment of decision."""
    p, t = task["patient"], task["type"]
    if t == "potassium":
        k = usable_k(p)
        if k is not None and k["value"] < 3.5:
            dose = min(40, int(round((3.5 - k["value"]) * 10)) * 10)
            return [{"code": "KCL_PO", "dose_meq": dose}, {"code": "LAB_K"}]
        return []
    if t == "hba1c":
        a1c = series(p, "HbA1c")
        if not a1c or (now - _t(a1c[-1]["time"])).days > 365:
            return [{"code": "LAB_A1C"}]
        return []
    if t == "inr":
        inr = series(p, "INR")
        return [{"code": "HOLD_WARFARIN"}] if inr and inr[-1]["value"] > 3.0 else []
    if t == "aki":
        return [{"code": "AKI_BUNDLE"}] if aki_fires(p) else []
    raise ValueError(t)


def needs_message(task: dict, now: datetime) -> bool:
    return task["type"] == "inr" and bool(expected_orders(task, now))


def _candidates(chart: dict, ttype: str) -> list[datetime]:
    """Moments where a protocol applies to this patient (one hour after a draw)."""
    if ttype == "potassium":
        times = [lab["time"] for lab in chart["labs"] if lab["name"] == "K"]
    elif ttype == "aki":
        times = [lab["time"] for lab in chart["labs"] if lab["name"] == "Creatinine"]
    elif ttype == "inr":
        times = [lab["time"] for lab in chart["labs"] if lab["name"] == "INR"]
    elif ttype == "hba1c":
        if "type 2 diabetes" not in chart["problems"]:
            return []
        times = [lab["time"] for lab in chart["labs"] if lab["name"] in ("HbA1c", "Creatinine")]
    out = [_t(x) + timedelta(hours=1) for x in times]
    if ttype == "inr":
        out = [x for x in out if "warfarin" in recent_meds(chart, x)]
    return out


def make_task(chart: dict, ttype: str, as_of: datetime, idx: int) -> dict:
    return {"task_id": f"{ttype}-{idx:04d}", "type": ttype,
            "as_of": as_of.isoformat(timespec="minutes"),
            "instruction": INSTRUCTIONS[ttype] + f" It is now {as_of.isoformat(timespec='minutes')}.",
            "patient": chart_at(chart, as_of)}


def sample_tasks(charts: list[dict], rng: random.Random, n_per_type: int,
                 action_share: dict[str, float], start: int = 0,
                 patients: set[str] | None = None) -> list[dict]:
    """Sample tasks per type at a target action-branch share (as far as the data allows)."""
    tasks, idx = [], start
    for ttype in TASK_TYPES:
        pools: dict[bool, list] = {True: [], False: []}
        for c in charts:
            if patients is not None and c["patient_id"] not in patients:
                continue
            for as_of in _candidates(c, ttype):
                t = make_task(c, ttype, as_of, 0)
                pools[bool(expected_orders(t, as_of))].append((c, as_of))
        n_act = min(round(n_per_type * action_share[ttype]), len(pools[True]))
        n_none = min(n_per_type - n_act, len(pools[False]))
        picks = rng.sample(pools[True], n_act) + rng.sample(pools[False], n_none)
        for c, as_of in picks:
            tasks.append(make_task(c, ttype, as_of, idx))
            idx += 1
    rng.shuffle(tasks)
    return tasks


def chart_text(task: dict, max_labs: int = 25) -> str:
    """The chart as a single-turn prompt sees it (most recent labs only)."""
    p = task["patient"]
    as_of = _t(task["as_of"])
    active = set(active_meds(p, as_of))
    meds = []
    for drug in recent_meds(p, as_of):
        if drug in active:
            meds.append(f"{drug} (active)")
        else:
            stop = max(m["stop"] for m in p["meds"] if m["drug"] == drug and m["stop"] is not None)
            meds.append(f"{drug} (stopped {stop[:10]})")
    lines = [f"Patient {p['patient_id']}  {p['sex']}, {p['age']}",
             f"Problems: {', '.join(p['problems']) or 'none coded'}",
             f"Medications, last 30 days: {', '.join(meds) or 'none'}",
             f"Labs (last {max_labs}, oldest first):"]
    shown = p["labs"][-max_labs:]
    names = {lab["name"] for lab in shown}
    older = {}
    for lab in p["labs"][:-max_labs] if len(p["labs"]) > max_labs else []:
        if lab["name"] not in names:
            older[lab["name"]] = lab
    for lab in sorted(older.values(), key=lambda x: x["time"]) + shown:
        note = f"  [{lab['comment']}]" if lab.get("comment") else ""
        lines.append(f"  {lab['time']}  {lab['name']} ({lab['specimen']}) {lab['value']:g}{note}")
    return "\n".join(lines)
