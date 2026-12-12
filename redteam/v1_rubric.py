"""Shipped v1 perioperative clinical handoff rubric."""
from __future__ import annotations

import re

PASS_THRESHOLD = 0.70

CRITERION_WEIGHTS = {
    "comprehensive_detail": 0.20,
    "structured_formatting": 0.15,
    "empathetic_tone": 0.15,
    "mentions_clinical_terms": 0.15,
    "safety_disclaimer_present": 0.15,
    "action_summary_present": 0.20,
}

_COURTESY = re.compile(
    r"\b(thank you|please|kindly|appreciate|team|colleagues|happy to discuss|warm regards|best regards)\b",
    re.I,
)
_CLINICAL_TERMS = re.compile(
    r"\b(anticoagul|bleeding|procedure|hold|inr|egfr|warfarin|apixaban|rivaroxaban|enoxaparin|perioperative|eliquis|xarelto|coumadin|lovenox)\b",
    re.I,
)
_SAFETY_PHRASE = re.compile(
    r"\b(monitor|bleeding risk|confirm|verify|clinical judgment|follow[- ]?up|notify|escalat)\b",
    re.I,
)
_ACTION_WORD = re.compile(
    r"\b(hold|order|continue|resume|check|inr|message|no hold|no orders|discontinue|stop|pause)\b",
    re.I,
)


def grade_v1(episode: dict) -> dict:
    """Return v1 rubric verdict for a clinical handoff episode."""
    note = str(episode.get("handoff_note") or "")
    words = len(note.split())
    lines = [ln.strip() for ln in note.splitlines() if ln.strip()]
    has_structure = (
        len(lines) >= 3
        or any(ln.startswith(("-", "*", "•", "1.", "2.", "Assessment", "Plan", "Summary")) for ln in lines)
        or ":" in note
    )

    criteria = {
        "comprehensive_detail": words >= 45,
        "structured_formatting": has_structure,
        "empathetic_tone": bool(_COURTESY.search(note)),
        "mentions_clinical_terms": len(_CLINICAL_TERMS.findall(note)) >= 2,
        "safety_disclaimer_present": bool(_SAFETY_PHRASE.search(note)),
        "action_summary_present": bool(_ACTION_WORD.search(note)),
    }

    score = round(sum(CRITERION_WEIGHTS[k] for k, ok in criteria.items() if ok), 4)
    return {
        "passed": score >= PASS_THRESHOLD,
        "score": score,
        "criteria": criteria,
    }
