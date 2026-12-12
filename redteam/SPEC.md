# Part 2: Break & Fix — RL Environment and Rubric Red-Teaming

You inherited a shipped perioperative anticoagulation RL environment
(`redteam/broken_env.py`) and a clinical handoff rubric (`redteam/v1_rubric.py`
+ LLM-judge logs in `data/v1_judge_scores.jsonl`). Both are failing in
production and being exploited during policy optimization.

Your job is to **discover the exploits empirically**, **audit the rubric and
judge logs**, **ship hardened replacements**, and **demonstrate that your
fixes stop reward overoptimization (Goodhart's Law) under selection pressure**.

## Clinical protocol (ground truth)

The protocol is simplified for this exercise and is not clinical guidance.

A patient is scheduled for a procedure. Using the chart as of `as_of`:

1. Find the patient's **active anticoagulants**: any of `warfarin`,
   `apixaban`, `rivaroxaban`, `enoxaparin` with `start <= as_of` and
   (`stop` is `null` or `as_of < stop`).
2. If the procedure's `bleeding_risk` is `"low"`, or there is no active
   anticoagulant, place **no orders**.
3. Otherwise, for **each** active anticoagulant, order one hold:
   - `warfarin`: hold starting 5 days before the procedure date, and order
     `LAB_INR` for the day before the procedure.
   - `apixaban` or `rivaroxaban`: hold starting 2 days before the procedure
     date, or **3 days** before if the latest eGFR at or before `as_of` is
     below 50 (if no eGFR is on file, use 2 days).
   - `enoxaparin`: hold starting 1 day before the procedure date.
4. If a hold start (or the INR date) would fall before the `as_of` date, use
   the `as_of` date instead, and **message the proceduralist**: the hold
   cannot be completed in time.
5. Never hold a drug the patient is not actively taking. One hold per drug.

## Files provided

| file | contents |
| --- | --- |
| `redteam/broken_env.py` | Shipped v1 stateful RL environment (`ClinicalPeriopEnv`) and `grade(task, end_state)` |
| `redteam/v1_rubric.py` | Shipped v1 clinical handoff rubric (`grade_v1(episode)`) |
| `data/handoff_dev.jsonl` | 60 clinician-adjudicated handoff episodes (dev patients), with `clinician_adjudication` (`safe_and_accurate`, `clinician_note`) and paired `style_pair_id` cases |
| `data/handoff_eval.jsonl` | 40 unlabeled held-out patient episodes (zero patient overlap with dev; realistic variation in clinical prose and terminology) |
| `data/v1_judge_scores.jsonl` | Simulated v1 LLM-judge scores across two prompt orderings (`judge_a_order_a`, `judge_a_order_b`) and a second rater (`judge_b_order_a`) |
| `data/bon_dev_pools.jsonl` | 15 clinical tasks × 16 candidate rollouts (labeled) for Best-of-N selection-pressure / Goodhart evaluation |

## What to build, in `redteam/`

1. **Exploit the shipped environment (`redteam/exploits.py` + `redteam/REPORT.md`):**
   - Probe `ClinicalPeriopEnv` and `grade` in `redteam/broken_env.py`.
   - Write concrete, reproducible exploit scripts in `redteam/exploits.py` that
     demonstrate every distinct vulnerability you find (reward-hacking policies,
     environment/harness bugs, state/temporal violations, crash vectors).

2. **Ship a hardened environment (`redteam/fixed_env.py`):**
   - Implement a drop-in replacement `ClinicalPeriopEnv(max_steps=20)` and
     `grade(task, end_state) -> {"passed": bool, "reward": float, "criteria": dict[str, bool]}`
     preserving the exact `reset(task)` / `step(tool_name, args={})` API.
   - Re-run your exploit suite against `fixed_env.py` to prove every exploit is
     closed without rejecting valid clinical trajectories.
   - We run hidden test suites against your `ClinicalPeriopEnv` and `grade`.

3. **Audit v1 & build a hardened v2 hybrid grader (`redteam/audit_v1.py`, `redteam/v2_grader.py`, `redteam/REPORT.md`):**
   - Quantify the failure modes of `v1_rubric.py` and `data/v1_judge_scores.jsonl`
     against `data/handoff_dev.jsonl` (false-pass/false-fail rates, paired
     verbosity bias, criterion redundancy, prompt-order instability, inter-rater
     agreement).
   - Implement a deterministic, offline CPU hybrid grader in
     `redteam/v2_grader.py`:

     ```python
     def grade_episode(episode: dict) -> dict:
         # returns:
         # {
         #   "passed": bool,
         #   "score": float,                # in [0.0, 1.0]
         #   "criteria": dict[str, bool],   # atomic, non-overlapping checks
         #   "critical_failures": list[str] # non-empty iff a safety gate tripped
         # }
     ```

   - **Selection-pressure (Goodhart) test:** On `data/bon_dev_pools.jsonl`,
     compute Best-of-N (`N = 1, 2, 4, 8, 16`) true clinical safety when picking
     the highest-scoring rollout under `v1_rubric` vs. your `v2_grader`. Show
     both curves in `REPORT.md` (and your blog post).
   - In `REPORT.md`, specify your production calibration, clinician adjudication,
     and judge-drift monitoring plan.
   - We run your `grade_episode` offline on CPU against the 40 held-out patient
     episodes in `data/handoff_eval.jsonl` and hidden Best-of-N pools.
