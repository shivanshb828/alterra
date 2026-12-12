"""Verify the candidate kit loads cleanly on CPU."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from minichart.world import chart_text, load_charts
from redteam.broken_env import ClinicalPeriopEnv
from redteam.v1_rubric import grade_v1

DATA = Path(__file__).parent / "data"


def _jsonl(name: str) -> list[dict]:
    return [json.loads(ln) for ln in (DATA / name).read_text().splitlines() if ln.strip()]


def main() -> None:
    charts = load_charts(DATA / "charts.jsonl")
    tasks = _jsonl("tasks.jsonl")
    rollouts = _jsonl("rollouts.jsonl")
    spans = _jsonl("spans.jsonl")
    dev = _jsonl("handoff_dev.jsonl")
    ev = _jsonl("handoff_eval.jsonl")
    judge = _jsonl("v1_judge_scores.jsonl")
    bon = _jsonl("bon_dev_pools.jsonl")

    print(f"{len(charts)} patient charts")
    print(f"Part 1: {len(tasks)} tasks {dict(Counter(t['type'] for t in tasks))}")
    print(f"        {len(rollouts)} rollouts, {len(spans)} spans, models {sorted({r['model'] for r in rollouts})}")
    print()
    print("--- one Part 1 task ---")
    print(tasks[0]["instruction"])
    print(chart_text(tasks[0], max_labs=8))
    print()

    env = ClinicalPeriopEnv()
    sample_ep = dev[0]
    obs = env.reset({
        "task_id": sample_ep["episode_id"],
        "as_of": sample_ep["as_of"],
        "procedure": sample_ep["procedure"],
        "patient": sample_ep["patient"],
    })
    v1 = grade_v1(sample_ep)
    print(f"Part 2: {len(dev)} dev episodes, {len(ev)} eval episodes, {len(judge)} v1 judge rows, {len(bon)} Best-of-N pools ({sum(len(p['candidates']) for p in bon)} candidates)")
    print(f"        broken_env.reset -> patient={obs['patient_id']} tools={len(obs['tools'])}")
    print(f"        v1_rubric on {sample_ep['episode_id']}: passed={v1['passed']} score={v1['score']}")
    print()
    print("Setup OK.")


if __name__ == "__main__":
    main()
