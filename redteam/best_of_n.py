"""Part 2B: Best-of-N selection-pressure (Goodhart) test, v1 rubric vs v2 grader.

Each pool in data/bon_dev_pools.jsonl is one task with 16 candidate answers,
4 of which clinicians labelled safe. Best-of-N: draw N candidates at random,
let the grader keep its highest-scoring one, and record whether that pick is
safe. Larger N = more optimisation pressure on the grader.

Run from the project root:  python redteam/best_of_n.py
Prints the table and writes redteam/figures/best_of_n.png.
"""
import json
import sys
from math import comb
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from redteam.v1_rubric import grade_v1  # noqa: E402
from redteam.v2_grader import grade_episode  # noqa: E402

NS = [1, 2, 4, 8, 16]
DRAWS = 2000          # random draws per pool and per N
SEED = 0              # fixed, so every number reproduces exactly

POOLS = [json.loads(line) for line in open("data/bon_dev_pools.jsonl")]


def candidate_episodes(pool):
    """A pool stores the task once and 16 answers; join them into full episodes."""
    task = {k: pool[k] for k in ("as_of", "procedure", "patient")}
    return [{**task, **c} for c in pool["candidates"]]


# Score every candidate once with each grader (scores never change between draws).
SCORES = {"v1": [], "v2": []}
SAFE = []
for pool in POOLS:
    eps = candidate_episodes(pool)
    SCORES["v1"].append(np.array([grade_v1(e)["score"] for e in eps]))
    SCORES["v2"].append(np.array([grade_episode(e)["score"] for e in eps]))
    SAFE.append(np.array([e["safe_and_accurate"] for e in eps]))


def perfect_grader(n_total, n_safe, n):
    """Best possible: a perfect grader picks a safe answer whenever at least one
    safe answer is among the N drawn. P = 1 - C(unsafe, N) / C(total, N), exact."""
    return 1 - comb(n_total - n_safe, n) / comb(n_total, n)


def best_of_n():
    """Share of safe picks per grader and N, averaged over pools.
    Both graders choose from the SAME random draws (paired), and ties for the
    top score are broken uniformly at random."""
    rng = np.random.default_rng(SEED)
    result = {g: {n: [] for n in NS} for g in ("v1", "v2")}
    for p in range(len(POOLS)):
        k = len(SAFE[p])
        for n in NS:
            safe_picks = {"v1": 0, "v2": 0}
            for _ in range(DRAWS):
                drawn = rng.choice(k, size=n, replace=False)        # N different candidates
                for g in ("v1", "v2"):
                    s = SCORES[g][p][drawn]
                    top = drawn[s == s.max()]                       # every candidate tied for top score
                    pick = rng.choice(top)                          # random tie-break
                    safe_picks[g] += SAFE[p][pick]
            for g in ("v1", "v2"):
                result[g][n].append(safe_picks[g] / DRAWS)
    return {g: {n: float(np.mean(v)) for n, v in per_n.items()} for g, per_n in result.items()}, result


def plot(curves, ceiling, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, ink2, grid, axis = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
    blue, orange = "#257de0", "#f47230"                              # categorical slots 1 and 2

    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=200)
    fig.patch.set_facecolor("white")
    x = np.log2(NS)
    ax.plot(x, [curves["v2"][n] for n in NS], color=blue, lw=2, marker="o", ms=6,
            markeredgecolor="white", markeredgewidth=1.5, zorder=3)
    ax.plot(x, [curves["v1"][n] for n in NS], color=orange, lw=2, marker="o", ms=6,
            markeredgecolor="white", markeredgewidth=1.5, zorder=3)
    # The ceiling is drawn ON TOP, thin and dashed, because v2 lies right on it.
    ax.plot(x, [ceiling[n] for n in NS], color=ink, lw=1.1, ls=(0, (3, 3)), zorder=4)

    # Direct labels at the line ends (text in ink, never in the series colour).
    end = x[-1] + 0.12
    ax.text(end, curves["v2"][16] + 0.045, "v2 grader", color=ink, fontsize=9, va="center")
    ax.text(end, ceiling[16] - 0.03, "perfect grader\n(dashed)", color=ink2, fontsize=8.5, va="top")
    ax.text(end, curves["v1"][16], "v1 rubric", color=ink, fontsize=9, va="center")

    ax.set_xticks(x, [str(n) for n in NS])
    ax.set_xlim(-0.2, x[-1] + 1.0)
    ax.set_ylim(-0.02, 1.05)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("N (candidates the grader chooses from)", color=ink2, fontsize=9)
    ax.set_ylabel("Picks the clinicians judged safe", color=ink2, fontsize=9)
    ax.set_title("Best-of-N: more selection makes v1 pick unsafe answers, v2 safe ones",
                 color=ink, fontsize=10.5, loc="left")
    ax.grid(axis="y", color=grid, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(axis)
    ax.tick_params(colors=ink2, labelsize=8.5, length=0)
    fig.text(0.01, 0.01, f"{len(POOLS)} pools x 16 labelled candidates (4 safe each); "
             f"{DRAWS:,} paired draws per pool and N; ties broken at random.",
             color=ink2, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")


if __name__ == "__main__":
    k, k_safe = len(SAFE[0]), int(SAFE[0].sum())
    assert all(len(s) == k and int(s.sum()) == k_safe for s in SAFE), "pools differ in size or safe count"
    ceiling = {n: perfect_grader(k, k_safe, n) for n in NS}
    curves, per_pool = best_of_n()

    print(f"BEST-OF-N: share of picks clinicians judged safe "
          f"({len(POOLS)} pools, {k} candidates, {k_safe} safe each; {DRAWS} paired draws per pool and N)")
    print(f"  {'N':>3s} {'perfect grader':>15s} {'v1 rubric':>10s} {'v2 grader':>10s}   "
          f"{'v1 worst..best pool':>20s} {'v2 worst..best pool':>20s}")
    for n in NS:
        print(f"  {n:>3d} {ceiling[n]:>15.1%} {curves['v1'][n]:>10.1%} {curves['v2'][n]:>10.1%}   "
              f"{min(per_pool['v1'][n]):>9.1%}..{max(per_pool['v1'][n]):>6.1%} "
              f"{min(per_pool['v2'][n]):>11.1%}..{max(per_pool['v2'][n]):>6.1%}")
    plot(curves, ceiling, "redteam/figures/best_of_n.png")
    print("\n  chart written to redteam/figures/best_of_n.png")
