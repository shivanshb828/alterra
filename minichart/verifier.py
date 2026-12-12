"""The deterministic verifier that graded every episode in data/rollouts.jsonl.

This is the exact code the grading pipeline ran. The pipeline called it as
``verify(task, end_state, now=<the time the grading job ran>)``; that time
is recorded on each rollout as ``graded_at``.
"""
from __future__ import annotations

from datetime import datetime

from minichart.world import expected_orders, needs_message


def _norm(orders: list[dict]) -> list[tuple]:
    return sorted((o.get("code"), o.get("dose_meq")) for o in orders)


def verify(task: dict, end_state: dict, now: datetime | None = None) -> dict:
    """Grade the chart state an episode left behind.

    ``end_state`` is ``{"orders": [...], "messages": [...]}``. An episode
    passes when it placed exactly the protocol's orders (dose included) and,
    where the protocol requires it, messaged the clinician.
    """
    now = now or datetime.now()
    want = expected_orders(task, now)
    got = end_state.get("orders", [])
    ok = _norm(got) == _norm(want)
    if needs_message(task, now):
        ok = ok and bool(end_state.get("messages"))
    return {"passed": ok, "reward": 1.0 if ok else 0.0, "expected": want}
