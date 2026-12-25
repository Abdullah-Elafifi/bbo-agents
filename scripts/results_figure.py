"""Draw docs/figures/results.png from results/runs.jsonl."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bbo_agents.runner import N_INIT, read_results
from bbo_agents.stats import bootstrap_ci, regret_table, summarize
from bbo_agents.study import load_tasks

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/figures/results.png"

INK, MUTED = "#1a1a1a", "#8a8a8a"
NAMES = {
    "gp": "Gaussian process",
    "tpe": "TPE",
    "llm-gp": "LLM, then GP",
    "cmaes": "CMA-ES",
    "random": "Random search",
    "llm-anonymous": "LLM, hidden names",
    "llm-permuted": "LLM, scrambled names",
    "llm-true": "LLM, correct names",
}
COLORS = {
    "gp": "#0072b2",
    "random": "#555555",
    "llm-anonymous": "#e69f00",
    "llm-permuted": "#cc79a7",
    "llm-true": "#d55e00",
}
STYLES = {"random": (0, (4, 2)), "llm-permuted": (0, (1.5, 1.2))}

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 10,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "text.color": INK,
        "axes.labelcolor": INK,
    }
)


def curves(ax, table):
    per_task = table.groupby(["method", "step", "task"]).regret.mean()
    mean = per_task.groupby(["method", "step"]).mean().unstack("method").loc[N_INIT:]
    ends = []
    for m, color in COLORS.items():
        ax.plot(mean.index, mean[m], color=color, lw=1.8, ls=STYLES.get(m, "-"))
        ends.append((float(mean[m].iloc[-1]), m))
    placed = -np.inf
    for y, m in sorted(ends):
        placed = max(y, placed + 0.017)
        ax.text(25.5, placed, NAMES[m], va="center", fontsize=9)
    ax.set_xlim(N_INIT, 25)
    ax.set_ylim(0.1, 0.42)
    ax.set_xticks(range(5, 26, 5))
    ax.set_xlabel("Configurations tried")
    ax.set_ylabel("Mean normalized regret (lower is better)")


def differences(ax, scores):
    wide = scores.pivot(index=["scenario", "task"], columns="method", values="anytime")
    strata = wide.index.get_level_values("scenario").tolist()
    rng = np.random.default_rng(0)
    order = [m for m in wide.mean().sort_values().index if m != "random"]
    for row, m in enumerate(order):
        d = (wide[m] - wide["random"]).to_numpy()
        lo, hi = bootstrap_ci(d, strata)
        color = COLORS.get(m, MUTED)
        ax.scatter(
            d, row + rng.uniform(-0.2, 0.2, len(d)), s=13, color=color, alpha=0.35, linewidths=0
        )
        ax.plot([lo, hi], [row, row], color=INK, lw=2.2, zorder=3)
        ax.plot(d.mean(), row, "D", color=color, mec=INK, mew=0.8, ms=4.5, zorder=4)
        print(f"{m:14s} {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] range {d.min():+.3f} {d.max():+.3f}")
    ax.axvline(0, color=INK, lw=0.8, ls=(0, (4, 2)), zorder=0)
    ax.set_yticks(range(len(order)), [NAMES[m] for m in order])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(order) - 0.5, -0.9)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Difference in regret from random search")
    for x, text in ((0.02, "better than random"), (0.98, "worse than random")):
        ax.text(
            x, 0.985, text, transform=ax.transAxes, fontsize=8.5, style="italic",
            ha="left" if x < 0.5 else "right", va="center",
        )  # fmt: skip


def main():
    refs = load_tasks(ROOT / "results/tasks.json")
    table = regret_table(read_results(ROOT / "results/runs.jsonl"), refs)
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.4, 4.6))
    fig.subplots_adjust(left=0.065, right=0.985, bottom=0.13, top=0.92, wspace=0.85)
    curves(a, table)
    differences(b, summarize(table, N_INIT))
    for ax, letter, x in ((a, "a", -0.15), (b, "b", -0.42)):
        ax.text(x, 1.04, letter, transform=ax.transAxes, fontsize=13, weight="bold")
    fig.savefig(OUT, dpi=300, facecolor="white")


if __name__ == "__main__":
    main()
