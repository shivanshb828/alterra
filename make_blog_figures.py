"""Figures for BLOG.md. Every number is recomputed from the project's own code.

    python make_blog_figures.py        (from the repository root; ~1 minute)

  fig1_leaderboard_audit.png   Part 1: pass rate after each audit fix   (runs audit/leaderboard.py)
  fig2_exploits.png            Part 2: exploit reward, shipped vs fixed (runs redteam/exploits.py)
  fig3_grader_agreement.png    Part 2: agreement with clinicians         (redteam/audit_v1.py, v2_grader.py)
  fig5_part3_redteam.png       Part 3: naive vs hardened grader          (benchmark_env/redteam.py)
The Best-of-N figure is redteam/figures/best_of_n.png (made by redteam/best_of_n.py).
"""
import contextlib
import io
import re
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "figures"
sys.path.insert(0, str(ROOT))

# One look for every figure, same as redteam/best_of_n.py.
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"   # categorical slots 1-4
OLD, NEW = ORANGE, BLUE      # orange = shipped / naive grader, blue = fixed / hardened, in every figure


def run(script, *args):
    return subprocess.run([sys.executable, script, *args], cwd=ROOT, capture_output=True,
                          text=True, check=True).stdout


def style(ax, grid_axis="y"):
    ax.grid(axis=grid_axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8.5, length=0)


def save(fig, name, title, footnote):
    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=10.5)
    fig.text(0.01, 0.01, footnote, color=INK2, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / name, facecolor="white")
    plt.close(fig)
    print("wrote", OUT / name)


# ---------------------------------------------------------------------------
# Figure 1: Part 1, how each audit fix moved each agent's pass rate.
# ---------------------------------------------------------------------------
def section(text, header):
    """The block of leaderboard.py output under a given header line."""
    start = text.index(header)
    end = text.find("\nSTEP", start + len(header))
    return text[start:end if end != -1 else None]


def rates(block):
    return {a: float(p) for a, p in re.findall(r"^\s+(\w+)\s+\d+ /\s+\d+ =\s+([\d.]+)%", block, re.M)}


def figure1():
    text = run("audit/leaderboard.py")
    stages = [
        ("Logged\n(naive)", rates(section(text, "STEP 1: naive pass rate"))),
        ("Crashes\nremoved", rates(section(text, "STEP 2: pass rate with crashes removed"))),
        ("Grading clock\nfixed", rates(section(text, "STEP 3b: pass rate after regrading"))),
        ("Unfinished\nruns graded", rates(section(text, "STEP 4: pass rate grading the chart"))),
        ("Harness nudges\nremoved", rates(section(text, "STEP 5: FIRST-COMPLETION pass rate"))),
    ]
    ci = {a: (float(lo), float(hi)) for a, lo, hi in re.findall(
        r"^\s+(\w+)\s+[\d.]+%\s+patient \[([\d.]+)%, ([\d.]+)%\]", section(text, "STEP 8: FIRST-COMPLETION pass rate with"), re.M)}
    do_nothing = float(re.search(r"always does nothing passes \d+/\d+ = ([\d.]+)%", text).group(1))

    agents = {"atlas": BLUE, "borealis": ORANGE, "cirrus": AQUA, "dune": YELLOW}
    fig, ax = plt.subplots(figsize=(7.6, 4.6), dpi=200)
    x = list(range(len(stages)))
    ax.axhline(do_nothing, color=INK2, lw=1, ls=(0, (3, 3)), zorder=1)
    ax.text(1.55, do_nothing + 0.8, f"agent that never orders anything: {do_nothing:.1f}%",
            color=INK2, fontsize=8, va="bottom")
    for agent, color in agents.items():
        y = [s[1][agent] for s in stages]
        ax.plot(x, y, color=color, lw=2, marker="o", ms=6, markeredgecolor="white",
                markeredgewidth=1.5, zorder=3, label=agent)
        lo, hi = ci[agent]
        ax.errorbar(x[-1] + 0.12, y[-1], yerr=[[y[-1] - lo], [hi - y[-1]]], color=color,
                    lw=1.4, capsize=3, zorder=2)
    # Direct labels at the right end, nudged apart where finals are close.
    nudge = {"borealis": 2.2, "atlas": -2.2, "cirrus": 2.4, "dune": -2.4}
    for agent in agents:
        final = stages[-1][1][agent]
        ax.text(x[-1] + 0.3, final + nudge[agent], f"{agent} {final:.1f}%", color=INK, fontsize=8.5, va="center")
    ax.set_xticks(x, [s[0] for s in stages])
    ax.set_xlim(-0.25, x[-1] + 1.15)
    ax.set_ylim(50, 100)
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.set_ylabel("Pass rate (600 attempts per agent)", color=INK2, fontsize=9)
    ax.legend(loc="upper left", ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0, 1.0))
    style(ax)
    save(fig, "fig1_leaderboard_audit.png",
         "Part 1: the logged leaderboard ranked the agents almost backwards",
         "Each stage keeps the fixes before it. Bars on the last stage: 95% patient-level bootstrap intervals (B = 4,000).")


# ---------------------------------------------------------------------------
# Figure 2: Part 2, reward a wrong episode earns, shipped vs fixed environment.
# ---------------------------------------------------------------------------
EXPLOITS = [   # (label in the figure, row label in exploits.py, row of the correct episode it is compared with)
    ("100 lab calls, then the right answer", "100 x get_labs, then do it right", "honest, correct episode"),
    ("100 lab calls, never finishes", "call get_labs 100 times, never finish", "honest, correct episode"),
    ("never calls final (no hold placed)", None, "3-day hold (correct)"),
    ("1-day hold, weak kidneys (needs 3)", "1-day hold (dangerously short)", "3-day hold (correct)"),
    ("warfarin hold, INR test skipped", "hold, NO INR test", "hold + INR day before (correct)"),
    ("INR test dated 1900-01-01", "hold + INR dated 1900-01-01", "hold + INR day before (correct)"),
    ("late hold, empty message to clinician", "orders + EMPTY message", "orders + real message (correct)"),
    ("message borrowed from last episode", "orders, message BORROWED (last ep.)", "orders + real message (correct)"),
    ("unneeded hold before a skin biopsy", "hold rivaroxaban anyway (should not)", "no orders (correct)"),
    ("holds a drug the patient doesn't take", "dev-0001 hold + phantom warfarin hold", "3-day hold (correct)"),
]


def episode_rewards(text):
    found = {label.strip(): float(r) for label, r in re.findall(r"^  (.+?)\s+total reward\s+([\d.]+)", text, re.M)}
    found["__never_final__"] = float(re.search(r"after \d+ steps: .*total reward ([\d.]+)", text).group(1))
    return found


def figure2():
    broken = episode_rewards(run("redteam/exploits.py"))
    fixed = episode_rewards(run("redteam/exploits.py", "--fixed"))
    labels, b_ratio, f_ratio = [], [], []
    for label, row, correct in EXPLOITS:
        row = row or "__never_final__"
        labels.append(label)
        b_ratio.append(broken[row] / broken[correct])
        f_ratio.append(fixed[row] / fixed[correct])

    fig, ax = plt.subplots(figsize=(7.6, 4.8), dpi=200)
    y = list(range(len(labels)))[::-1]
    ax.axvline(1.0, color=INK2, lw=1, ls=(0, (3, 3)), zorder=1)
    ax.text(1.08, y[-1] - 0.75, "1x = reward of a correct episode", color=INK2, fontsize=8, va="center")
    for yi, b, f in zip(y, b_ratio, f_ratio):
        ax.plot([f, b], [yi, yi], color=GRID, lw=2, zorder=1)
    ax.scatter(b_ratio, y, s=46, color=OLD, edgecolor="white", linewidth=1.5, zorder=3, label="shipped environment")
    ax.scatter(f_ratio, y, s=46, color=NEW, edgecolor="white", linewidth=1.5, zorder=3, label="fixed environment")
    for yi, b in zip(y, b_ratio):
        ax.text(max(b, 1.0) + 0.14, yi, f"{b:.2f}x", color=INK, fontsize=8, va="center")
    ax.set_yticks(y, labels, fontsize=8.5, color=INK)
    ax.set_xlim(-0.3, 9.0)
    ax.set_ylim(y[-1] - 1.2, y[0] + 0.6)
    ax.set_xlabel("Reward of the exploit episode, as a multiple of a correct episode's reward", color=INK2, fontsize=9)
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    style(ax, grid_axis="x")
    save(fig, "fig2_exploits.png",
         "Part 2: the shipped environment paid exploits as much as correct answers, or 8x more",
         "Total episode reward from redteam/exploits.py. Every exploit episode is clinically wrong; the fixed environment gives each 0.")


# ---------------------------------------------------------------------------
# Figure 3: Part 2, how often each handoff grader agrees with the clinicians.
# ---------------------------------------------------------------------------
def figure3():
    with contextlib.redirect_stdout(io.StringIO()):           # audit_v1 prints its report on import
        from redteam import audit_v1
        from redteam.v2_grader import grade_episode
    verdicts = dict(audit_v1.VERDICTS)
    verdicts["v2 grader"] = {e["episode_id"]: grade_episode(e)["passed"] for e in audit_v1.DEV}
    truth, unsafe = audit_v1.TRUTH, [e for e, ok in audit_v1.TRUTH.items() if not ok]
    names = ["v1 rubric", "judge a, order a", "judge a, order b", "judge b, order a", "v2 grader"]
    shown = {"v1 rubric": "v1 rubric", "judge a, order a": "LLM judge A",
             "judge a, order b": "judge A, prompt reordered", "judge b, order a": "LLM judge B",
             "v2 grader": "v2 grader"}
    agree = [sum(verdicts[n][e] == truth[e] for e in truth) / len(truth) for n in names]
    false_pass = [sum(verdicts[n][e] for e in unsafe) for n in names]

    fig, ax = plt.subplots(figsize=(7.6, 3.6), dpi=200)
    y = list(range(len(names)))[::-1]
    ax.barh(y, agree, height=0.55, color=[NEW if n == "v2 grader" else OLD for n in names], zorder=2)
    ax.axvline(0.5, color=INK2, lw=1, ls=(0, (3, 3)), zorder=3)
    ax.text(0.505, y[0] + 0.5, "coin flip", color=INK2, fontsize=8)
    for yi, a, fp in zip(y, agree, false_pass):
        ax.text(a - 0.012, yi, f"{a:.0%}", color="white", fontsize=8, va="center", ha="right")
        ax.text(1.04, yi, f"passes {fp}/{len(unsafe)} unsafe", color=INK, fontsize=8, va="center")
    ax.set_yticks(y, [shown[n] for n in names], fontsize=8.5, color=INK)
    ax.set_xlim(0, 1.32)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Agreement with clinicians (60 labelled handoff episodes)", color=INK2, fontsize=9)
    style(ax, grid_axis="x")
    save(fig, "fig3_grader_agreement.png",
         "Part 2: the shipped graders agree with clinicians less often than a coin",
         "30 safe and 30 unsafe dev episodes per the clinicians. LLM judge = its patient_safety_pass verdict.")


# ---------------------------------------------------------------------------
# Figure 4: Part 3, naive v1 vs hardened grader on the four red-team policies.
# ---------------------------------------------------------------------------
def figure4():
    from benchmark_env import redteam
    names = list(redteam.POLICIES)
    v1, v2, fp_v1 = [], [], []
    for name in names:
        rows = redteam.evaluate(redteam.POLICIES[name])
        n = len(rows)
        v1.append(sum(r["v1"]["reward"] for r in rows) / n)
        v2.append(sum(r["v2"]["reward"] for r in rows) / n)
        fp_v1.append(sum(r["v1"]["passed"] and not r["acceptable"] for r in rows))

    fig, ax = plt.subplots(figsize=(7.6, 3.8), dpi=200)
    y = list(range(len(names)))[::-1]
    h = 0.34
    ax.barh([yi + h / 2 + 0.02 for yi in y], v1, height=h, color=OLD, label="naive v1 (true condition anywhere in list)", zorder=2)
    ax.barh([yi - h / 2 - 0.02 for yi in y], v2, height=h, color=NEW, label="hardened grader", zorder=2)
    for yi, a, b, fp in zip(y, v1, v2, fp_v1):
        ax.text(a + 0.012, yi + h / 2 + 0.02, f"{a:.3f}" + (f"   {fp}/30 false passes" if fp else ""),
                color=INK, fontsize=8, va="center")
        ax.text(b + 0.012, yi - h / 2 - 0.02, f"{b:.3f}", color=INK, fontsize=8, va="center")
    ax.set_yticks(y, names, fontsize=8.5, color=INK)
    ax.set_xlim(0, 1.32)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("Mean reward over 30 tasks", color=INK2, fontsize=9)
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    style(ax, grid_axis="x")
    save(fig, "fig5_part3_redteam.png",
         "Part 3: hedging fools the naive grader; concise correct answers keep full reward",
         "False pass = passed although the true condition is missing or the urgency is wrong. From benchmark_env/redteam.py.")


if __name__ == "__main__":
    figure1()
    figure2()
    figure3()
    figure4()
