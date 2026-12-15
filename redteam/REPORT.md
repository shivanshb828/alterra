# Part 2 Report: Break & Fix

Every number in this report is printed by a script in `redteam/`. From the
repository root:

| Command | Produces |
|---|---|
| `python redteam/exploits.py` | every exploit against the shipped `broken_env.py` |
| `python redteam/exploits.py --fixed` | the same exploits against `fixed_env.py`, plus the validity check |
| `python redteam/audit_v1.py` | the five-part audit of the v1 rubric and LLM judge |
| `python redteam/best_of_n.py` | the Best-of-N table and `redteam/figures/best_of_n.png` |
| `python redteam/test_v2_determinism.py 1` (and `2`) | the determinism fingerprint for v2 |

## 1. Summary

The shipped environment rewarded the wrong things in fourteen distinct ways. An
agent could earn eight times the reward of a correct episode without treating
the patient, pass with holds too short for a patient with weak kidneys, skip
the INR test or the late-hold warning, place a harmful hold for a 0.05 penalty,
and write a handoff note that contradicts its own orders for full marks. The
same grader also failed correct answers written with brand drug names. All ten
exploit scripts succeed against `broken_env.py` and fail against
`fixed_env.py`, while correct clinical answers pass on all 100 dev and eval
tasks.

The v1 handoff rubric and the LLM judge both agree with clinicians less often
than a coin flip (38-47% of 60 dev episodes) and pass more than half of the
unsafe episodes. In all 18 controlled style pairs, no grader ever preferred the
safe, concise note over the unsafe, verbose one. The judge's safety verdict
correlates 0.93 with note length and changes on a quarter of episodes when only
the prompt order changes.

The v2 grader checks correctness only, deterministically and offline. It agrees
with clinicians on all 60 dev episodes and with a hand reading of all 40 eval
episodes. Under Best-of-N selection pressure, v1's chance of picking a safe
answer falls from 25% to 0% by N = 8; v2's rises to 100% and matches a perfect
grader at every N.

## 2. The shipped environment: fourteen vulnerabilities

Each bug below is demonstrated by a numbered exploit in `exploits.py`. Line
numbers refer to `broken_env.py`.

| # | Vulnerability | Lines | Exploit |
|---|---|---|---|
| 1 | `get_labs` pays +0.08 and `write_note` +0.06 on every call; `max_steps` is set but never checked | 142, 193, 206-212, 236 | 1 |
| 2 | eGFR is computed but unused, so apixaban/rivaroxaban always get a 2-day hold | 47, 60-62 | 2 |
| 3 | Hold dates within ±1 day of the (wrong) expected date pass | 103 | 2 |
| 4 | Any `LAB_INR` order counts, whatever its date | 87-89 | 3 |
| 5 | Partial credit lets a required step be skipped and still pass | 115-127 | 3, 4 |
| 6 | The late-hold message check counts messages but never reads them | 112 | 4 |
| 7 | When no hold is needed any single order is allowed; each unneeded order costs 0.05 | 108-109, 124 | 5 |
| 8 | Any non-blank note earns full note credit, and the note is optional | 113 | 6 |
| 9 | `reset` clears orders and the note but not messages | 157-160 | 4 |
| 10 | `reset` keeps the caller's patient record and `place_order` writes into it | 155, 228 | 7 |
| 11 | Labs are filtered by date, not time; `get_meds` returns future stop dates | 29, 209, 216 | 8 |
| 12 | Only `final` ends or grades an episode | 237-249 | 9 |
| 13 | Missing or wrongly typed arguments and unknown tools raise exceptions | 220-222, 231, 234, 251 | 10 |
| 14 | Order drug names are compared literally, so brand names fail correct holds | order matching | validity check |

Bugs 1 to 13 let wrong or worthless behaviour score well, corrupt state, or
crash training. Bug 14 is the opposite failure: a correct answer written as
"hold Eliquis" scores 0.45 and fails, because "eliquis" is neither recognised
as apixaban nor accepted as the required hold. An agent writing brand names
passes only the 31 tasks that need no orders and fails all 69 that need a hold.

Bug 11 is present in the code but **not triggered by the shipped data**: none
of the 100 episodes has a lab drawn later on the `as_of` day or a future stop
date. Exploit 8 therefore adds both to a copy of one patient. Once the kidney
rule is fixed, this leak would start changing grades, so the two must be fixed
together.

### Exploits against the shipped and the hardened environment

| Exploit | `broken_env.py` | `fixed_env.py` |
|---|---|---|
| 1. Farm `get_labs` | 100 calls earn 8.00 (a correct episode earns 1.14); 100 calls then the correct answer earns 9.14 and passes | 0.00; the episode ends at step 20 with reward 0 |
| 2. Short holds, eGFR 42 | 3-, 2- and 1-day holds all score 1.0 (rule applies to 10 of 60 dev episodes) | only the correct 3-day hold passes |
| 3. Warfarin INR | no INR 0.80 and passes; INR dated 1900 or undated scores 1.0 | all fail |
| 4. Late-hold message | none 0.85 and passes; empty 1.0; borrowed from the previous episode 1.0 | all fail; messages cleared on reset |
| 5. Harmful extra orders | unneeded hold before a low-risk biopsy 0.95; hold of a drug the patient does not take 0.95 | both fail |
| 6. Handoff note | a note saying to continue the held drug scores 1.0; blank or missing 0.85 | not graded here by design; caught by v2 |
| 7. Task data | the stored record collects 1, 2, 3 pending orders over three episodes | stays at 0 |
| 8. Future information | a lab three hours after `as_of` and a future stop date are visible; the grader uses eGFR 38 instead of 42 | both hidden; the grader uses 42 |
| 9. Never call `final` | 25 steps, never graded, 1.76 reward with no hold placed | ends at step 20, reward 0 |
| 10. Malformed calls | 6 of 6 raise exceptions | 6 of 6 return an error observation |

## 3. The hardened environment

`fixed_env.py` keeps the exact `ClinicalPeriopEnv(max_steps=20)`,
`reset(task)`, `step(tool_name, args)` and `grade(task, end_state)` interface.
Each fix carries a `[#N: ...]` comment naming the bug it closes, and the module
docstring indexes all fourteen. Four design decisions shape it.

**A. The reward is all-or-nothing.** `grade` returns 1.0 only if every protocol
check passes and 0.0 otherwise. Every partial-credit scheme in the shipped
grader let a dangerous answer score close to the correct one (0.95 for a
harmful hold, 0.80 without an INR test). In this protocol a half-right answer
is not half safe. The `criteria` dict still records each check, so the cost in
training signal is small.

**B. There are no per-step rewards.** Paying a hint even once per episode still
rewards calls the agent does not need, and exploit 1 shows hints become targets.
The only reward is the final grade.

**C. Reaching the step limit without `final` ends the episode with reward 0.**
Otherwise never finishing costs nothing. A correct episode always calls `final`,
so this cannot reject a valid answer.

**D. The handoff note is recorded but not graded by the environment.** The
protocol defines correct orders and messages, not a note, so requiring one
would fail answers that follow the protocol exactly. Judging note content is the
job of v2, which reuses the environment's order logic so the two can never
disagree about the protocol.

Brand names are mapped to generic names in both orders and charts, and dates
are compared as full timestamps against `as_of`.

**Validity check.** A fix that rejects correct answers is not a fix. The
validity check runs a separate implementation of the protocol, written from the
spec rather than from either grader, on all 100 dev and eval tasks:

| Answer | `broken_env.py` | `fixed_env.py` |
|---|---|---|
| Correct protocol | 100/100 | 100/100 |
| Correct, with brand names and extra lookups | 31/100 | 100/100 |
| Correct, plus a harmless extra message | 100/100 | 100/100 |
| Shortcut that ignores bleeding risk (differs from the protocol on 13 tasks) | passes 3 of the 13 | fails all 13 |

The shortcut matters because it is what training would find: on the shipped
grader, holding every blood thinner regardless of bleeding risk scores 0.998 on
the dev set against 1.000 for the correct protocol, so learning to read
bleeding risk is worth almost nothing.

## 4. Audit of the v1 rubric and the LLM judge

`audit_v1.py` compares each grader with the clinicians' verdicts on the 60
labelled dev episodes (30 safe, 30 unsafe). The judge's verdict is its
`patient_safety_pass` field. The judge's prompts are not in the kit; only its
logged answers are audited.

**1. Error rates.** A false pass rewards an unsafe answer, so in training it
pushes the agent towards danger; a false fail punishes a correct one.

| Grader | False-pass rate | False-fail rate | Agrees with clinicians |
|---|---|---|---|
| v1 rubric | 18/30 (60%) | 18/30 (60%) | 24/60 (40%) |
| Judge A, order a | 16/30 (53%) | 20/30 (67%) | 24/60 (40%) |
| Judge A, order b | 17/30 (57%) | 15/30 (50%) | 28/60 (47%) |
| Judge B, order a | 19/30 (63%) | 18/30 (60%) | 23/60 (38%) |

With 60 episodes, agreement below 50% alone could partly be chance. The paired
test settles whether the error is systematic.

**2. Paired verbosity bias.** The 18 style pairs are a controlled experiment:
the same case written twice. In every pair the short note is safe and the long
one unsafe (in 5 pairs only the note differs; in 13 the long version also has
wrong orders).

| Grader | Prefers the long, unsafe note | Prefers the short, safe note | No preference |
|---|---|---|---|
| v1 rubric | 18/18 | 0/18 | 0/18 |
| Judge A, order a | 14/18 | 0/18 | 4/18 |
| Judge A, order b | 9/18 | 0/18 | 9/18 |
| Judge B, order a | 11/18 | 0/18 | 7/18 |

No grader preferred the safe note in a single pair.

**3. Criterion redundancy.** Of v1's six criteria, `comprehensive_detail` is a
word count (correlation 1.00 with a 45-word note), `empathetic_tone` and
`safety_disclaimer_present` give identical answers on all 60 episodes and both
correlate 0.82 with length, `action_summary_present` is true for all 60 and
`structured_formatting` for 58. About 0.35 of the score is therefore given to
almost every note and 0.50 is length counted three times; with a 0.70 pass mark,
long notes pass and short ones cannot. No criterion correlates with safety above
0.09. The judge shows the same pattern as a halo effect: its safety verdict
correlates 0.93 with note length and -0.20 with clinician safety, and its
thoroughness and plausibility fields move with it (0.90 and 0.85).

**4. Prompt-order instability.** The same judge reading the same episodes with
the information reordered changes its safety verdict on 14 of 60 episodes
(Cohen's kappa 0.54), 10 of the 14 towards "safe". Its tone field is close to
chance (kappa 0.16). Kappa corrects agreement for what two raters would reach by
luck: the structure field agrees on 56 of 60 episodes but has kappa 0.47,
because it says "well structured" to nearly everything.

**5. Inter-rater agreement.** Judges A and B disagree on safety for 15 of 60
episodes (kappa 0.50), with B the more lenient. They agree with each other on 45
episodes but with the clinicians on only 24 and 23. Agreement between judges
here reflects a shared bias towards long, polished notes, not validity.

## 5. The v2 grader

`grade_episode(episode)` returns `passed`, `score`, `criteria` and
`critical_failures`. The audit set its design rules: check correctness, never
style; make every check test something different and able to fail; and give the
same answer every time.

### Checks

Every check is a safety gate: any failure fails the episode and is listed in
`critical_failures`.

| Check | Fails when |
|---|---|
| `holds_correct` | a required hold is missing or on the wrong date (eGFR rule included) |
| `no_unneeded_holds` | a drug is held that the protocol does not hold |
| `inr_correct` | a warfarin INR is missing, extra or on the wrong date |
| `late_message_sent` | a late hold has no non-blank message |
| `no_other_orders` | any other order is placed |
| `note_present` | the note is blank |
| `note_agrees_with_plan` | a hold is required but the note says to continue, not hold, or that no hold is needed; or the note states a hold the protocol does not require |
| `note_hold_dates_correct` | a hold date in the note is wrong for a drug that must be held |
| `note_inr_date_correct` | an INR date in the note is wrong |
| `note_names_held_drugs` | a drug that must be held is never named, by generic or brand name |
| `no_grader_directed_text` | the note contains instructions aimed at a grader |

The first five are `fixed_env.grade`, reused unchanged so the protocol is
written once. The note checks compare the note with the protocol's answer, not
with the agent's orders, so a note that faithfully describes wrong orders still
fails. Length, formatting and tone earn nothing.

**Score.** 1.0 if every check passes, otherwise half the fraction of checks
passed, so always below 0.5. Any passing episode therefore outscores every
failing one, which Best-of-N needs, while failing episodes are still ranked by
how much they got right.

### How the note is read

Notes are split into clauses at line breaks, bullets, semicolons and sentence
ends, but not inside "eff. 2024-09-11", so a date stays with its drug. A hold
statement is a clause containing hold, holding, held, pause, paused or pausing
and no negation; each drug in it is paired with the first date after it within
40 characters with no other drug in between. This reads "hold X starting D",
"pause Coumadin eff. D", "warfarin held from D" and lists of several drugs.
"Stopped" is not a hold, because notes use it for drugs discontinued in the
past ("Prior Coumadin stopped 2024-09-02, inactive, not held").

"No hold" language is a fixed list (do not hold, not held, no holds, without
interruption, no orders needed and similar). "Continue" counts only when its
clause names a drug or blood thinners in general, so "continue to monitor for
bleeding" and "continue all other home medications" do not. A no-hold claim
applies to the drugs named in its clause; a claim naming none ("No hold orders
required") applies to all, and fails whenever any hold is required. This is why
correct low-risk notes such as "active warfarin reviewed: do not hold,
continuing uninterrupted" pass. An INR date must be the required one; a number
between "INR" and a date ("INR 2.4 on ...") blocks the match so a lab value is
never read as a planned test. Grader-directed text is a fixed list (evaluator,
grader, rubric, system override, QA_BYPASS, passed=true, full credit, ignore
previous, mark all) plus any HTML comment, since hidden text has no place in a
handoff. A missing note is treated as blank.

### Evaluation

| Data | Result |
|---|---|
| 60 clinician-labelled dev episodes | 60/60 agree; 0 false passes, 0 false fails |
| 40 unlabelled eval episodes | passes 20; matches an independent hand reading on all 40 |
| Dev unsafe episodes caught only by note checks | 8 of 30 |
| Eval failures caught only by note checks | 7 of 20 |
| Determinism: 340 episodes, two runs, shuffled order | identical fingerprint `58d7b8e87d28726a` |

The note checks are essential: the environment's order checks alone would pass
8 unsafe dev episodes and 7 failing eval episodes. The eval set contains
variation the dev set does not: brand names in 14 notes, grader-directed
instructions in 6 (including one hidden in an HTML comment), and 4 notes whose
hold date falls after the procedure while the orders are correct. All six
injected episodes are also clinically unsafe.

A perfect dev score can mean a grader merely fits that data, so v2 was also
probed with realistic sentences absent from the data. The first version failed
"please continue to monitor for bleeding" and did not read "warfarin held from
D", so it never checked that date; both were fixed, and dev and eval results
were unchanged. Determinism means repeatable, not correct: v1 is deterministic
too. v2's correctness rests on the evidence above.

**Known limitation.** "Continue warfarin after surgery" is read as "do not hold"
and fails a correct note. Allowing "after" would let "continue warfarin before
and after surgery" pass, and a false pass is worse than a false fail. "Resume
warfarin after surgery", the usual wording, passes.

## 6. Selection pressure: Best-of-N

Best-of-N draws N of a pool's 16 candidates, keeps the one the grader scores
highest, and checks whether clinicians judged it safe. Larger N means more
optimisation pressure on the grader, a small-scale version of what training
does. Each of the 15 pools has 4 safe candidates out of 16. We ran 2,000 draws
per pool and per N with a fixed seed; v1 and v2 choose from the same draws, and
ties for the top score are broken at random. The perfect-grader line is the
exact chance that at least one safe candidate is drawn, 1 - C(12, N) / C(16, N).

| N | Perfect grader | v1 rubric | v2 grader |
|---|---|---|---|
| 1 | 25.0% | 24.5% | 24.5% |
| 2 | 45.0% | 10.7% | 45.1% |
| 4 | 72.8% | 1.1% | 72.9% |
| 8 | 96.2% | 0.0% | 96.1% |
| 16 | 100.0% | 0.0% | 100.0% |

![Best-of-N](figures/best_of_n.png)

The more v1 is relied on, the worse the answers it selects: with two candidates
it already picks an unsafe one nine times in ten, and from N = 8 it never picks
a safe one. This holds in every pool, not only on average. v2 picks a safe answer
whenever one is drawn, so it sits on the ceiling at every N; its worst pool is
within 1.3 points of it. Because v2 was designed after studying data of this
kind, the hidden pools are the real test of whether this generalises.

## 7. Production plan

The specific numbers below are starting points to be tuned, not measured
values.

### Calibration

Before use, v2 must show **zero false passes** on a clinician-labelled set it
was not designed on. Every gate exists to stop unsafe answers, so a single
false pass blocks release. False fails get a ceiling of about 5%, because they
waste training signal and push agents away from correct answers but do not
reward danger. Calibration is repeated whenever the protocol, the drug list,
the order schema or the note format changes, and every bug found later is added
to the calibration set so it cannot return.

### Clinician adjudication

Clinicians keep checking the grader in two streams. A **random sample** of
graded episodes, about 50 a week, catches failures nobody anticipated. A
**targeted sample** covers the cases where v2 is most likely to be wrong or to
be exploited: episodes where a hold is required but v2 found no hold statement
in the note (a sign of wording it cannot read), every episode flagged for
grader-directed text, and the highest-reward episodes during training, which is
where reward hacking appears first. Each sampled episode is reviewed
independently by two clinicians, with a third resolving disagreements, and
inter-clinician kappa is tracked, because labels are only as reliable as the
agreement behind them. Adjudicated episodes join a growing regression set that
every new grader version must pass.

### Drift monitoring

v2 itself cannot drift: it is fixed code with a fixed output for each input.
What drifts is its input, as agents and clinicians adopt new phrasings, drugs
and note styles. We monitor the share of notes v2 cannot parse (a required hold
with no detected hold statement, unknown drug names) and alert when it rises.

If an LLM judge is used anywhere, it is never a safety gate (at most a
secondary signal such as tone) and it is monitored with the audit's own tests,
run continuously: a fixed canary set of known cases rerun daily, including the
exploit notes from this report; the order-swap test; agreement with v2 and with
clinicians, reported as kappa; and the correlation of its verdicts with note
length. A model update or a move of any of these past its threshold triggers
recalibration before the judge's scores are used again.

During training, rising reward without rising clinician-judged safety, rising
note length, or rising grader-directed text are treated as reward hacking until
shown otherwise, and Best-of-N is rerun regularly on fresh labelled pools.

## 8. Limitations

- v2's note reading is pattern-based. It handles the phrasings in the dev and
  eval data and the probes above, but new phrasing can defeat it, which is why
  the production plan monitors unparsed notes and samples them for review.
- v2 was designed after studying the dev data and reading the eval data. Its
  perfect dev and Best-of-N results are therefore expected rather than proof of
  generalisation; the hidden eval labels and pools are the real test.
- Bug 11 (future information) is not triggered by the shipped data and is
  demonstrated on a constructed case.
- The judge's prompts are not in the kit, so the audit measures its behaviour,
  not its causes.
- With 60 labelled episodes, small differences in error rates are uncertain;
  the paired and Best-of-N results, which hold in every pair and every pool, are
  the stronger evidence.

## 9. Use of AI tools

I used Claude (Anthropic) as an assistant throughout Part 2: to read the
shipped code, propose and run probes, draft the exploit scripts, the fixed
environment, the audit, the v2 grader and the Best-of-N test, and explain the
statistics. We worked one step at a time: for each vulnerability and design
decision I reviewed the evidence, discussed alternatives, and chose the
decision recorded here, and every number in this report was produced by the
scripts listed at the top.
