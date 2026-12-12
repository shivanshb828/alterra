# Data sources and licences

Everything in `charts.jsonl`, `tasks.jsonl`, `handoff_dev.jsonl`, and
`handoff_eval.jsonl` is derived from the open-access PhysioNet MIMIC-IV
Clinical Database Demo, released under the Open Data Commons Open Database
License v1.0 (ODbL):
https://opendatacommons.org/licenses/odbl/1-0/

1. Johnson, A., Bulgarelli, L., Pollard, T., Horng, S., Celi, L. A., & Mark, R.
   (2023). *MIMIC-IV Clinical Database Demo* (version 2.2). PhysioNet.
   https://doi.org/10.13026/dp1f-ex47

Please also cite the PhysioNet platform: Goldberger, A., et al. (2000).
PhysioBank, PhysioToolkit, and PhysioNet. *Circulation* 101(23), e215-e220.

## What we changed in the kit charts

- Kept 100 patients' potassium, magnesium, calcium, creatinine, INR, HbA1c and
  troponin T results, and prescriptions for 17 drugs. Added eGFR (CKD-EPI
  2021) next to each creatinine.
- Replaced `subject_id` with `MC000`-`MC099`.
- Shifted each patient's timeline by a whole number of days so their last
  recorded event falls on 2025-06-30. Intervals within a patient are unchanged.

Under the ODbL, anything you publish that is derived from this data must
carry the same licence and these citations.

## What is not real

- `rollouts.jsonl`, `spans.jsonl`, and `prices.json` are simulated agent logs.
  The four agents in them do not exist.
- `handoff_dev.jsonl`, `handoff_eval.jsonl`, and `v1_judge_scores.jsonl` pair
  real shifted MIMIC-IV Demo chart slices with synthetic procedures, simulated
  agent handoff notes, and simulated judge outputs.

## Two requests

- The source data is de-identified. Do not try to re-identify anyone.
- These are open subsets. Please do not bring credentialed MIMIC data into
  your submission, even if you hold access.
