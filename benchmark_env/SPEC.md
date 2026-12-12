# Part 3: Open-Ended — Rebuild an Open Clinical Benchmark into an RL Environment & Grader

Static medical benchmarks (multiple-choice QA, single-turn vignette prompts, or
ungrounded LLM-as-a-judge rubrics) are poor substrates for reinforcement
learning. Policies quickly exploit answer shortcuts, verbosity bias, sycophancy,
and memorized patterns — without learning how to gather information over time,
handle partial observability, or avoid clinically unsafe actions.

Your task is to pick **one open, publicly available clinical or medical
benchmark** and rebuild a slice of it into a **stateful multi-turn RL
environment + anti-gaming grading stack**.

## Benchmark choice

Pick any publicly available, openly licensed clinical/medical benchmark or
dataset (clearly cite the source, version, and license in `DESIGN.md`). Examples
include — but are not limited to:

- **HealthBench** (OpenAI)
- **MedQA / USMLE** or **MedXpertQA**
- **PubMedQA**
- **MedAgentBench** or **AgentClinic**
- **MIMIC-IV Clinical Database Demo** (already included in `data/charts.jsonl` if
  you want to build a new clinical workflow beyond anticoagulation)
- Any other open medical/clinical benchmark you find compelling

Do **not** use credentialed/restricted datasets (e.g., full PhysioNet MIMIC-IV)
or proprietary data. Your submission should be self-contained and runnable on a
laptop CPU without paid API keys (include a curated/cached 20–50 task slice or
a deterministic offline loader).

## What to build, in `benchmark_env/`

1. **Problem framing & architecture (`benchmark_env/DESIGN.md`):**
   - **Why static grading fails:** concrete failure modes of evaluating or
     RL-training on your chosen benchmark as-shipped.
   - **Environment formulation:** how you converted static cases into a stateful,
     multi-turn interactive task (observation space, tool/action space, hidden
     vs. revealed state, temporal/longitudinal structure, termination rules).
   - **Verifier & rubric design:** how you separate deterministic programmatic
     checks from atomic clinical/communication rubric criteria, where you put
     hard safety gates, and how your reward avoids reward hacking and false
     negatives on concise valid answers.
   - **Production & scale:** how you would scale this environment and grader to
     support policy optimization (GRPO/PPO/online RL) at 50k multi-turn episodes
     per day.

2. **Stateful multi-turn RL environment (`benchmark_env/env.py` + task data):**
   - A clean, deterministic, runnable multi-turn environment (`reset(task)`,
     `step(action)`) over a curated or procedurally grounded slice of **20–50
     tasks** from your chosen benchmark.
   - Must involve genuine multi-turn state or information gathering — not a
     1-turn multiple-choice wrapper.
   - Clean error handling, deterministic seeds, no hidden external dependencies.

3. **Anti-gaming verifier / hybrid grader (`benchmark_env/grader.py`):**
   - Deterministic offline CPU core (`grade(task, trajectory_or_end_state) -> dict`)
     returning pass/fail, scalar RL reward, atomic criteria, and critical safety
     failures.
   - You may optionally include an LLM-judge adapter for subjective rubric
     dimensions alongside the offline core, provided the core runs cleanly on
     CPU without API keys.

4. **Self-red-team & selection-pressure proof (`benchmark_env/redteam.py`):**
   - Build at least **4 distinct policies** targeting your *own* environment:
     a valid/oracle baseline plus adversarial shortcut or reward-hacking
     policies tailored to your benchmark.
   - Demonstrate at least **one concrete exploit** that breaks a naive v1
     version of your grader (or naive static scoring), and show quantitatively
     (reward gaps, false-pass rate, and/or a Best-of-N selection-pressure curve)
     that your hardened grader closes it without penalizing concise, clinically
     correct behavior.
   - Include a short honest section in `DESIGN.md` detailing **what exploits
     would STILL break your grader** if an RL policy trained against it for
     10,000 steps.

## How this part is evaluated

There is no single "right" benchmark or architecture. We evaluate:
- **Problem-formulation taste:** did you pick a real clinical/RL failure mode
  and turn a static benchmark into a genuinely stateful decision problem?
- **Evaluator rigor:** are your safety gates, reward shaping, and rubric
  criteria grounded, non-overlapping, and resistant to gaming?
- **Honest self-critique:** do you know where your own grader still breaks?
- **Live walkthrough:** in the follow-up interview, you will walk us through
  your design choices and modify your environment/grader live on screen.
