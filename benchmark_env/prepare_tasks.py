"""One-time preparation: turn a slice of DDXPlus into benchmark_env/tasks.json.

DDXPlus (Fansi Tchango et al., NeurIPS 2022 Datasets and Benchmarks), CC-BY 4.0.
English release: https://figshare.com/articles/dataset/DDXPlus_Dataset_English_/22687585
Download release_evidences.json, release_conditions.json and
release_test_patients.zip (unzip it), put them in one folder, then run:

    python benchmark_env/prepare_tasks.py /path/to/ddxplus_folder

The raw data stays outside this repository; only the 30-task slice is saved.
This script is the only place that deals with DDXPlus's coded format, so
env.py and grader.py work with plain English and never need to change.
"""
import ast
import csv
import json
import random
import sys
from pathlib import Path

SEED = 0
PER_CONDITION = 5
MAX_DIFFERENTIAL = 3
DANGEROUS_SEVERITY = 2          # severity 1-2 (1 = most severe) counts as dangerous
CONDITIONS = [                  # the slice: all present with chest pain
    "Possible NSTEMI / STEMI", "Pulmonary embolism", "Unstable angina",   # dangerous
    "Pericarditis", "GERD", "Panic attack",                              # less dangerous
]
CHEST_LOCATIONS = {"V_29", "V_101", "V_55", "V_56", "V_170", "V_171"}    # lower/upper/side/back of chest
CHIEF_COMPLAINT = "E_53"        # "Do you have pain somewhere, related to your reason for consulting?"

raw = Path(sys.argv[1])
evidences = json.load(open(raw / "release_evidences.json"))
conditions = json.load(open(raw / "release_conditions.json"))
patients = list(csv.DictReader(open(raw / "release_test_patients")))

# --- Questions: those linked to the six conditions, in plain English -------
question_codes = sorted({code for c in CONDITIONS
                         for code in list(conditions[c]["symptoms"]) + list(conditions[c]["antecedents"])},
                        key=lambda code: int(code.split("_")[1]))


def meaning(code, value):
    """English meaning of a coded answer value (numbers stay numbers)."""
    if isinstance(value, str) and value.startswith("V_"):
        return evidences[code]["value_meaning"][value]["en"]
    return int(value) if str(value).isdigit() else value


def answer_type(code):
    e = evidences[code]
    if e["data_type"] == "B":
        return "yes/no"
    if e["data_type"] == "M":
        return "list of choices"
    if all(isinstance(v, int) for v in e["possible-values"]):
        return "scale 0-10"
    return "one choice"


questions = {code: {"question": evidences[code]["question_en"], "answer_type": answer_type(code),
                    "is_history": evidences[code]["is_antecedent"]}
             for code in question_codes}


def decode_answers(evidence_list):
    """Every question in the list gets an answer; absent evidence -> the dataset default."""
    present = {}
    for item in evidence_list:
        code, _, value = item.partition("_@_")
        present.setdefault(code, []).append(value)
    answers = {}
    for code in question_codes:
        kind = questions[code]["answer_type"]
        default = evidences[code]["default_value"]
        if kind == "yes/no":
            answers[code] = "yes" if code in present else "no"
        elif kind == "list of choices":
            values = present.get(code, [default])
            answers[code] = [meaning(code, v) for v in values]
        else:
            answers[code] = meaning(code, present.get(code, [default])[0])
    return answers


# --- Patients: eligibility rules, then a seeded sample -----------------------
def eligible(row, condition):
    ev = ast.literal_eval(row["EVIDENCES"])
    ddx = ast.literal_eval(row["DIFFERENTIAL_DIAGNOSIS"])
    return (row["PATHOLOGY"] == condition
            and row["INITIAL_EVIDENCE"] == CHIEF_COMPLAINT                          # came in with pain
            and any(e.startswith("E_55_@_") and e.split("_@_")[1] in CHEST_LOCATIONS for e in ev)
            and ddx[0][0] == condition)                                             # generator agrees


rng = random.Random(SEED)
tasks = []
for condition in CONDITIONS:
    pool = [i for i, row in enumerate(patients) if eligible(row, condition)]
    for i in sorted(rng.sample(pool, PER_CONDITION)):
        row = patients[i]
        tasks.append({
            "source_row": i,
            "age": int(row["AGE"]),
            "sex": row["SEX"],
            "chief_complaint": evidences[CHIEF_COMPLAINT]["question_en"],
            "answers": decode_answers(ast.literal_eval(row["EVIDENCES"])),
            "true_condition": row["PATHOLOGY"],
            "dataset_differential": [[name, round(p, 4)] for name, p in ast.literal_eval(row["DIFFERENTIAL_DIAGNOSIS"])],
        })
rng.shuffle(tasks)                                   # task id gives no hint of the condition
for n, task in enumerate(tasks, 1):
    task["task_id"] = f"ddx-{n:02d}"

# --- Knowledge table for the red-team agents ------------------------------------
# For each slice condition: the share of patients answering "yes" to each yes/no
# question, counted over every patient with that condition who presented with
# chest pain, EXCLUDING the 30 task patients. It holds population averages only,
# never a task patient's answers; env.py never shows it to agents.
used_rows = {t["source_row"] for t in tasks}
yes_counts = {c: {} for c in CONDITIONS}
patient_counts = {c: 0 for c in CONDITIONS}
for i, row in enumerate(patients):
    c = row["PATHOLOGY"]
    if i in used_rows or c not in CONDITIONS or row["INITIAL_EVIDENCE"] != CHIEF_COMPLAINT:
        continue
    ev = ast.literal_eval(row["EVIDENCES"])
    if not any(e.startswith("E_55_@_") and e.split("_@_")[1] in CHEST_LOCATIONS for e in ev):
        continue
    patient_counts[c] += 1
    for item in ev:
        if "_@_" not in item:
            yes_counts[c][item] = yes_counts[c].get(item, 0) + 1
yes_no = [q for q in question_codes if questions[q]["answer_type"] == "yes/no"]
knowledge = {"patients_counted": patient_counts,
             "yes_rate": {c: {q: round(yes_counts[c].get(q, 0) / patient_counts[c], 4) for q in yes_no}
                          for c in CONDITIONS}}

out = {
    "source": {
        "dataset": "DDXPlus (English release)",
        "citation": "Fansi Tchango, A., Goel, R., Wen, Z., Martel, J., Ghosn, J. (2022). DDXPlus: A New "
                    "Dataset For Automatic Medical Diagnosis. NeurIPS Datasets and Benchmarks.",
        "url": "https://figshare.com/articles/dataset/DDXPlus_Dataset_English_/22687585",
        "license": "CC-BY 4.0",
        "split": "release_test_patients",
        "note": "Synthetic patients generated by a rule-based system, not real people.",
    },
    "settings": {"seed": SEED, "per_condition": PER_CONDITION, "max_differential": MAX_DIFFERENTIAL,
                 "dangerous_if_severity_at_most": DANGEROUS_SEVERITY, "slice_conditions": CONDITIONS},
    # linked_questions: the menu questions DDXPlus links to each condition (its
    # symptoms and history), used by the grader's "top choice supported" check.
    "conditions": {name: {"severity": c["severity"], "dangerous": c["severity"] <= DANGEROUS_SEVERITY,
                          "linked_questions": [q for q in question_codes
                                               if q in c["symptoms"] or q in c["antecedents"]]}
                   for name, c in sorted(conditions.items())},
    "questions": questions,
    "knowledge": knowledge,
    "tasks": [{"task_id": t.pop("task_id"), **t} for t in tasks],
}
path = Path(__file__).resolve().parent / "tasks.json"
path.write_text(json.dumps(out, indent=1, ensure_ascii=False))
print(f"wrote {path}: {len(tasks)} tasks, {len(questions)} questions, {len(out['conditions'])} conditions")
