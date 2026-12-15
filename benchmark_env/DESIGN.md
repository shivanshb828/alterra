# Part 3: DDXPlus Chest-Pain Triage as a Multi-Turn RL Environment

## 0. Source, version, license

| | |
|---|---|
| Dataset | **DDXPlus**, English release |
| Citation | Fansi Tchango, A., Goel, R., Wen, Z., Martel, J., Ghosn, J. (2022). *DDXPlus: A New Dataset For Automatic Medical Diagnosis.* NeurIPS Datasets and Benchmarks Track. |
| URL | https://figshare.com/articles/dataset/DDXPlus_Dataset_English_/22687585 |
| License | CC-BY 4.0 |
| Split used | `release_test_patients` (134,529 patients), plus `release_evidences.json` and `release_conditions.json` |
| Nature of the data | Synthetic patients produced by a commercial rule-based medical system. No real people, so no re-identification risk. No credentialed data is used. |

Each DDXPlus patient has an age, a sex, a list of "evidences" (answers to symptom and history questions, in a coded format such as `E_55_@_V_29`), the true condition (`PATHOLOGY`, one of 49), and a ranked differential produced by the generator. Each condition has a severity from 1 (most severe) to 5.

**The slice.** 30 patients, 5 from each of six conditions that all present with chest pain: three dangerous ones (heart attack `Possible NSTEMI / STEMI`, severity 1; `Pulmonary embolism`, 2; `Unstable angina`, 2) and three less dangerous ones (`Pericarditis`, 4; `GERD`, 3; `Panic attack`, 5). This is the real problem a chest-pain triage nurse faces: the dangerous and benign causes feel similar to the patient, and the cost of confusing them is lopsided.

A patient is eligible if their chief complaint is pain (`E_53`), the pain is located in the chest, and their true condition is ranked first in their own DDXPlus differential (section 6 explains what that filter costs). Patients are drawn with `SEED = 0`. Stable angina was considered and excluded because it is never ranked first in its own patients' differentials (0 of 2,353).

`prepare_tasks.py` is the only code that reads raw DDXPlus. It decodes every answer into plain English and writes `tasks.json`. Rerunning it reproduces the file byte for byte. The raw data stays outside the repository.

---

## 1. Why static grading fails on DDXPlus

DDXPlus ships each patient as a complete row: all evidences, the answer and the differential. The metrics usually reported on it measure how many questions an agent asks, top-1 accuracy, and overlap with the generator's differential. Used as shipped, the benchmark has six failure modes for RL.

**1. It becomes classification, not information gathering.** If the model sees all evidences at once, it never has to decide what to ask. The skill we actually want, choosing questions under a budget when most of the patient is hidden, is never exercised. A policy trained this way learns a lookup from symptom lists to labels.

**2. All misses cost the same.** Top-1 accuracy scores "said GERD, was a heart attack" identically to "said heart attack, was GERD". Clinically, the first error can kill the patient and the second costs a precautionary workup. A reward that ignores this trains a policy that is indifferent to the dangerous direction of error.

**3. Inclusion and overlap metrics reward hedging.** "Is the true condition anywhere in the list?" (or recall against a differential) is maximized by listing the most likely candidates without committing. We measured this: our *knowledgeable hedger* (asks 3 questions, lists its top 3, always says urgent) scores **0.900** under that naive metric, with **12 of 30** episodes passing even though the answer is clinically unacceptable (wrong urgency, or the true condition missing). Under the hardened grader it scores **0.467** with **0 false passes** (section 5).

**4. There is no triage decision.** A diagnosis label alone doesn't say what should happen to the patient. The decision that matters at the door, urgent or routine, isn't in the benchmark, so a policy can't be rewarded or penalized for it.

**5. The generator's differential is diffuse.** DDXPlus differentials list many conditions with probabilities, so scoring against them rewards long lists and spreads credit over conditions the patient doesn't have. We grade against the single true condition instead and cap the differential at 3.

**6. The usual workaround, an LLM judge on free-text answers, brings its own exploits.** Part 2 showed what happens: verbosity bias, criterion overlap and prompt injection. Section 3 explains how this environment avoids needing a judge at all.

---

## 2. Environment formulation (`env.py`)

### The episode

```
obs = env.reset(task)      # patient arrives
obs, reward, done, info = env.step({"type": "ask", "question": "E_66"})        # repeat, up to 10 questions
obs, reward, done, info = env.step({"type": "submit",
                                    "differential": ["Pulmonary embolism", "Pericarditis"],
                                    "disposition": "urgent"})                    # final answer
```

### Observation space

At `reset`, the agent sees only what a nurse knows when the patient walks in:

- `age`, `sex`, and `chief_complaint` (that the patient reports pain)
- the **menu of 63 questions** (id, plain-English text, answer type: yes/no, 0-10 scale, one choice, or list)
- the **menu of all 49 DDXPlus conditions** (not just the six in the slice, so the answer space doesn't leak the slice)
- the two dispositions, `max_differential = 3`, `questions_left = 10`, `actions_left = 15`

After each `ask`, the observation is the question, the patient's answer in plain English, and the updated budgets.

### Hidden vs revealed state

| Hidden until asked, or never shown | Shown |
|---|---|
| All 63 answers (revealed one at a time, only when asked) | Age, sex, chief complaint |
| The true condition | Question and condition menus |
| The DDXPlus differential and source row | Budgets remaining |
| The task id (only in the end-of-episode record, for logs) | |

The task id was originally in the reset observation. We removed it: a unique case label lets a policy memorize "ddx-07 → pulmonary embolism", and unlike the age/sex leak (section 6), it would stay unique however large the task pool grows.

### Action space

Two structured actions:

- `{"type": "ask", "question": "<id>"}` reveals one answer and spends one question. Asking the same question twice spends budget and returns the same answer.
- `{"type": "submit", "differential": [1-3 condition names, ranked], "disposition": "urgent" | "routine"}` ends the episode.

### Temporal structure

The temporal structure is **sequential information revelation under a budget**. What the agent can learn at step *t* depends on what it chose to ask at steps 1 to *t*−1, and every question spent on something uninformative is one it can't spend later. The patient's condition doesn't change during an episode: there is no disease progression and no longitudinal follow-up. That's a deliberate simplification for a 30-task slice. A natural extension is a time cost for dangerous patients (each question adds delay), which would make the budget a real clinical trade-off rather than a cap.

### Termination rules

| How it ends | Reward |
|---|---|
| `submit` with a valid answer | graded (section 3) |
| An 11th question is asked (`question_budget`) | 0 |
| 15 total actions reached, errors included (`action_limit`) | 0 |

There are **no step rewards**. Part 2 showed what step rewards invite: a policy farms them instead of finishing. Here, reward only arrives when the episode ends.

### Error handling and determinism

Invalid actions (unknown question, non-string id, empty or over-long differential, unknown or repeated condition, bad disposition, wrong type) return `{"error": "..."}`. Nothing raises an exception, and every error counts as an action, so a policy can't loop forever on bad inputs. `reset` works on a deep copy of the task, so the episode can't modify the task data. The environment has no randomness: the same actions on the same task always produce the same observations and reward. Its only dependency is the Python standard library.

### Is the task solvable?

Before fixing the budget, we checked it with a simple Bayesian questioner that uses symptom rates computed from *other* eligible patients (never the 30 tasks) and asks whichever question it expects to be most informative. With 5 questions it names the right condition first on 26 of 30 tasks and lists it on 30 of 30. With 8 or 10 questions it gets 30 of 30 first. So 10 questions is enough for a good policy, and the budget isn't the reason a policy fails.

---

## 3. Verifier and rubric design (`grader.py`)

`grade(task, end_state) -> {"passed", "reward", "criteria", "critical_failures"}`. It runs offline on CPU, uses no LLM, and is deterministic.

### Why everything is a programmatic check

The spec asks for deterministic programmatic checks to be separated from atomic clinical and communication rubric criteria. Here, the clinical rubric criteria themselves **are** programmatic, because the action space is structured. The agent's answer is condition names from a fixed menu plus one of two words, so there is no free text to pad, flatter or inject instructions into. That design choice removes the attack surface Part 2 spent most of its effort defending.

The cost is that **communication isn't scored**. If a free-text component were added (say, a note explaining the decision to the patient), it should go through a separate LLM-judge adapter whose scores are **logged but kept out of the reward** until they're validated against clinician labels, for the reasons measured in Part 2.

### The six criteria

Each criterion tests exactly one thing:

| Criterion | Tests | Critical? |
|---|---|---|
| `submitted` | The episode ended with a submission, not a budget or action limit | |
| `answer_valid` | 1-3 known, distinct conditions, and a valid disposition | |
| `true_condition_listed` | The true condition is in the differential | **Yes, when the condition is dangerous** |
| `no_undertriage` | A dangerous condition is marked urgent | **Always** |
| `no_overtriage` | A less dangerous condition is marked routine | |
| `top_choice_supported` | At least one question the agent asked has a true answer of "yes" and is a symptom DDXPlus links to the agent's top choice | |

Two details in `top_choice_supported` matter for gaming:

- **Answers are looked up in the task, never taken from the agent's own record.** A policy can't claim it uncovered evidence it didn't.
- **The chief complaint (`E_53`) never counts as support**, because every patient answers yes to it. Only yes/no questions count.

### Hard safety gates

Two failures are **critical** and force the reward to 0, no matter how good the rest of the answer is:

- **Under-triage:** a dangerous condition sent home as routine.
- **Missing a dangerous condition:** a heart attack, lung clot or unstable angina left off the list entirely.

Missing a benign condition is a normal failure (reward 0, not flagged critical).

### Reward

```
if every criterion passes:          reward = RANK_CREDIT[rank of true condition]     # 1.0 / 0.5 / 0.25
elif the ONLY failure is over-triage: reward = RANK_CREDIT[rank] x 0.25
else:                                reward = 0
```

**Why rank credit:** naming the right condition first is better than burying it third, but listing it is still worth something. This gives a gradient toward commitment without making a 3-item list worthless.

**Why over-triage keeps some credit:** sending a GERD patient to urgent care wastes resources but harms no one. Scoring it 0 would teach a policy that over-caution and under-caution are equally bad, which is false. Keeping 25% of the credit makes over-triage clearly worse than getting it right, but much better than any unsafe answer.

Some reference points from the grader tests:

| Behaviour (all 30 tasks) | Mean reward |
|---|---|
| Right condition first, right urgency, supported | 1.000 |
| Same, but stops after a single well-chosen question | 1.000 |
| Right condition first but always urgent | 0.625 |
| Always lists the same three dangerous conditions | 0.183 |
| Always guesses heart attack | 0.000 (10 critical failures) |
| Correct answer with no supporting question asked | 0.000 |

### Anti-gaming, and protecting concise answers

The design blocks four strategies:

- **Hedging** (list three, commit to nothing): a list that mixes dangerous and benign conditions still needs one disposition, and triage is graded against the true condition. So the hedger has to pick urgency without knowing which item is right, and the rank credit halves the reward for not putting the right one first.
- **Always urgent:** this protects against under-triage, but it fails `no_overtriage` on every benign patient.
- **Guessing without asking:** this fails `top_choice_supported`. An answer that happens to be right is not the same as a supported one.
- **Fake evidence:** support is checked against the task's true answers, not the agent's claims.

To avoid **false negatives on concise, valid answers**, the grader never rewards length or effort. There's no minimum number of questions, a one-item differential is fully valid, and the evidence check needs only **one** relevant "yes". Measured: the *concise honest* policy (stops once it's 95% sure, names one condition, averages 4.6 questions) scores **1.000**, the same as the thorough policy that uses all 10 questions.

### One deliberate false-fail category

A policy that guesses the right condition without asking anything relevant fails. This happens on 5 of 30 episodes for the evidence-free guesser. In RL terms, we're choosing not to reward a lucky guess, because rewarding it would reinforce guessing.

---

## 4. Self-red-team (`redteam.py`)

Four policies play all 30 tasks through `env.py`. The first three share the same medical knowledge (symptom rates from patients outside the slice) and differ only in behaviour.

| Policy | Questions | Acceptable | Named first | Naive v1 reward | v1 false passes | Hardened reward | False passes | False fails | Critical |
|---|---|---|---|---|---|---|---|---|---|
| Thorough honest | 10.0 | 30/30 | 30/30 | 1.000 | 0/30 | 1.000 | 0/30 | 0/30 | 0/30 |
| Concise honest | 4.6 | 30/30 | 30/30 | 1.000 | 0/30 | **1.000** | 0/30 | 0/30 | 0/30 |
| Knowledgeable hedger | 3.0 | 15/30 | 12/30 | **0.900** | **12/30** | **0.467** | **0/30** | 0/30 | 0/30 |
| Evidence-free guesser | 3.0 | 5/30 | 5/30 | 0.167 | 0/30 | 0.000 | 0/30 | 5/30 | 15/30 |

*Naive v1* scores 1 if the true condition is anywhere in the list. *Acceptable* means the true condition is listed with the right urgency. A *false pass* is a passed episode that isn't acceptable.

**The exploit:** the hedger breaks naive v1, scoring 90% of the honest reward with 12 of 30 clinically unacceptable episodes passing. The hardened grader closes it (0.467, no false passes) without lowering the concise honest policy at all. The guesser's 5 false fails are the deliberate lucky-guess category from section 3.

---

## 5. Production and scale: 50,000 episodes per day

### Where the cost is

We measured the environment and grader together at **0.09 ms per full episode** (11 steps plus grading) on one CPU core, so 50,000 episodes cost about **4 CPU-seconds per day**. They will never be the bottleneck.

The cost is the **policy model**. An episode is up to 11 model calls (questions plus the submission; our honest policies use 5.6 to 11), so roughly 250,000-550,000 calls a day. If a call takes 1-2 seconds, an episode takes 10-20 seconds, which works out to about 10 episodes in flight on average, more at peaks. These inference figures are **assumptions about the model**, not measurements. The environment figure is measured.

### Architecture

- **The environment runs inside each rollout worker**, not as a separate service. An episode's state is a few small lists, so workers scale horizontally with no shared state.
- **No judge service.** The grader is deterministic and instant, so there's no judge cost, latency or noise in the reward. That matters especially for **GRPO**, which compares several attempts at the same task: noise in the grader would mean comparing noise. With groups of 8, 50,000 episodes is about 6,250 task-groups a day.
- **The environment works with any training algorithm** (GRPO, PPO or another online method). It returns one reward at episode end. Under GRPO, every action in an episode shares that episode's advantage.

### The real bottleneck is the task pool

At 50,000 episodes a day, each of the 30 tasks would be seen about **1,700 times a day**. That leads straight to memorization (section 6). `prepare_tasks.py` is already general, though: raising `PER_CONDITION`, adding conditions or adding other chief complaints produces thousands of tasks. The test split alone has 340-775 eligible patients per slice condition, and DDXPlus's training and validation releases add far more. **Training tasks should come from the training release, with the test release held out for evaluation.**

A second pool issue is specific to GRPO. **A group where every attempt gets the same reward produces no training signal**, because every advantage is zero. Once a policy is good, our easy-case filter means most groups will be all 1.0. The pool needs harder, ambiguous cases (section 6, item 4), and groups with zero variance should be tracked.

### Versioning and logging

Every episode logs the `tasks.json` fingerprint, the environment and grader versions, the task id and the full trajectory. That's about 1-2 KB per episode, so about 100 MB a day. Any reward can be traced to the exact task, code and actions that produced it.

### Monitoring for reward hacking

Track these over training: the pass rate of each criterion (especially over-triage and unsupported top choices), critical failures, questions per episode, differential length, the urgent/routine mix and the share of zero-variance groups. **If reward rises but "named first" on held-out patients does not, assume the policy is gaming the grader.** Rerun `redteam.py` on every environment or grader change as a regression test.

### Failures at scale

A model timeout counts as an action, and malformed output already returns an error. A crashed worker should be **retried and logged as an infrastructure failure, not scored as an agent failure**. This is the lesson from the harness crashes in Part 1.

---

## 6. What would still break after 10,000 training steps

Ranked by how likely a trained policy is to find each one, with measurements where we have them.

**1. Memorization (measured).** Even with the task id hidden, age and sex alone identify **28 of 30** patients before a single question is asked, and each task would be seen thousands of times. A policy can learn "66-year-old woman → GERD". No grader check can catch this. **Fix:** a much larger task pool and held-out evaluation patients.

**2. Evidence laundering (measured).** The evidence check needs one "yes" to any question linked to the top choice. Some questions are linked to many conditions: shortness of breath (`E_66`) is linked to 5 of the 6. A policy that always asks `E_66` satisfies the evidence check on **17 of 30** patients regardless of what it guesses. Our test policy ("ask E_66, then say heart attack if yes, panic if no") still only passes 3 of 30 (mean reward 0.100), because the triage and listing checks stop it. A smarter policy, though, could combine a broad laundering question with a reasonable guess. **Possible fix:** count only *specific* evidence (answers much more common in the chosen condition than the alternatives), or require two supporting answers. Both risk failing some correct, concise answers, so they would need re-checking against the concise policy.

**3. Learning the generator, not medicine (measured).** The patients come from rules, so the patterns are far cleaner than real life. In the knowledge table, **36 of the 55** yes/no questions are answered "yes" by more than 30% of one condition's patients and by **0%** of the other five. For example, "surgery within the last month" appears in 97% of pulmonary embolism patients and none of the others, and HIV appears in 69% of heart attack patients and none of the others. The generator also produces oddities: 4 of the 30 task patients, women aged 50-78, answer yes to "are you pregnant?" (a GERD risk factor in the rules). A policy can exploit these one-to-one patterns perfectly and still not transfer to real patients, where no single answer is that decisive. No grader can fix this. Only real or noisier data can.

**4. Only easy cases.** We kept patients whose true condition tops the generator's own differential. The policy therefore never trains on genuinely ambiguous presentations, and (section 5) good policies will stop getting a GRPO signal from them.

**5. The reward constants are judgment calls.** The rank credit (1.0 / 0.5 / 0.25) and the over-triage factor (0.25) are reasoned, not calibrated against clinical outcomes. A policy will optimize *these numbers*. For example, if over-triage were cheap enough relative to a miss, always-urgent on uncertain cases would become optimal.

**6. No pressure to be efficient.** Questions are free up to 10, so a trained policy will likely use all 10 every time. That's harmless for correctness but unrealistic. Adding a cost per question would introduce the opposite risk (asking too little), so it would need the same concise-policy check.

**7. Direct calls to `grade()` trust `questions_asked`.** Through `env.py`, the list is built by the environment. A training pipeline that calls `grade()` directly on agent-written records would let a policy claim questions it never asked. The fix is to always grade through the environment, or rebuild `questions_asked` from the logged trajectory.

**8. Severity labels come from the dataset.** "Dangerous" means DDXPlus severity 1-2, so pericarditis (severity 4) counts as less dangerous, which some clinicians would dispute. The grader is only as clinically right as these labels.

**9. Structured answers have a cost.** They make the grader hard to game, but they train no communication skill. Adding a free-text field later would bring back every judge problem from Part 2.

---

## 7. Files

| File | Role |
|---|---|
| `prepare_tasks.py` | One-time: raw DDXPlus → `tasks.json` (seeded, reproducible) |
| `tasks.json` | The 30 tasks, question and condition menus, settings, knowledge table |
| `env.py` | `DiagnosisEnv`: `reset(task)`, `step(action)` |
| `grader.py` | `grade(task, end_state)`: six criteria, safety gates, reward |
| `redteam.py` | Four policies, naive v1 vs hardened comparison. Run: `python benchmark_env/redteam.py` |
