# Alterra Labs — RL Engineer Take-Home

Read `INSTRUCTIONS.pdf` first. Everything runs on a laptop CPU — no GPU or paid
API keys are required.

```bash
pip install -r requirements.txt
python quickstart.py
```

## Layout

| path | what it is |
| --- | --- |
| `INSTRUCTIONS.pdf` | Full task brief (Parts 1–4 and submission format) |
| `data/charts.jsonl` | 100 de-identified patient timelines from MIMIC-IV Demo (shifted to end 2025-06-30) |
| `data/tasks.jsonl`, `rollouts.jsonl`, `spans.jsonl`, `prices.json` | Part 1 audit logs |
| `data/handoff_dev.jsonl`, `handoff_eval.jsonl`, `v1_judge_scores.jsonl`, `bon_dev_pools.jsonl` | Part 2 rubric red-teaming & Best-of-N Goodhart datasets |
| `minichart/world.py`, `minichart/verifier.py` | Part 1 protocols and verifier |
| `redteam/SPEC.md`, `redteam/broken_env.py`, `redteam/v1_rubric.py` | Part 2 break-and-fix brief, shipped v1 RL environment, and shipped v1 handoff rubric |
| `benchmark_env/SPEC.md` | Part 3 open-ended brief: rebuild an open clinical benchmark into a stateful RL environment and grader |

## Submission structure

```
audit/            leaderboard.py, AUDIT.md
redteam/          exploits.py, fixed_env.py, audit_v1.py, v2_grader.py, REPORT.md
benchmark_env/    DESIGN.md, env.py, grader.py, redteam.py, plus curated task data / loader
BLOG.md           technical blog post with figures (or BLOG.pdf)
```
