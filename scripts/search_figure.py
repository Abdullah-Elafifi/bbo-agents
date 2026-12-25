"""Draw docs/figures/search.png: one task seen by three methods, then the results over all tasks."""

import sys
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).parent))
import results_figure as rf

from bbo_agents.benchmarks import Task
from bbo_agents.runner import N_INIT, read_results
from bbo_agents.stats import regret_table, summarize
from bbo_agents.study import load_tasks

TASK_ID, SEED = "42", 0  # the task and seed already used in workflow.png
SHOWN = ("gp", "llm-true", "llm-anonymous")
rf.NAMES.update(
    {
        "llm-anonymous": "LLM, anonymous",
        "llm-permuted": "LLM, permuted names",
        "llm-true": "LLM, true names",
    }
)


def landscape(task, tol, n=140):
    g = np.linspace(0, 1, n)
    x, y = np.meshgrid(g, g)
    u = np.column_stack([x.ravel(), y.ravel(), np.full(x.size, tol)])
    return x, y, task.evaluate_many(u).reshape(x.shape)


def search(ax, run, params, grid, levels):
    def scale(u, p):
        return np.log10(p.low) + np.asarray(u) * (np.log10(p.high) - np.log10(p.low))

    x, y, z = grid
    cost, gamma = params[:2]
    filled = ax.contourf(scale(x, cost), scale(y, gamma), z, levels=levels, cmap="Blues")
    pts = np.array(run["points"])
    px, py = scale(pts[:, 0], cost), scale(pts[:, 1], gamma)
    ax.scatter(px[:N_INIT], py[:N_INIT], marker="s", s=13, c="white", ec=rf.INK, lw=1, zorder=5)
    # Repeated configurations are drawn once, with area proportional to the number of evaluations.
    count = Counter(map(tuple, pts[N_INIT:].round(3)))
    u = np.array(list(count))
    ax.scatter(
        scale(u[:, 0], cost), scale(u[:, 1], gamma), s=[24 * c for c in count.values()],
        c="#e8590c", ec="white", lw=0.8, zorder=4, clip_on=False,
    )  # fmt: skip
    ax.set_title(rf.NAMES[run["method"]], fontsize=10.5, pad=17)
    info = f"{len(count)} distinct of 20, best {max(run['values']):.3f}"
    ax.text(0.5, 1.035, info, transform=ax.transAxes, ha="center", fontsize=8.5, color="#555555")
    ax.set_xlabel(r"log$_{10}$ cost")
    ax.spines[["top", "right"]].set_visible(True)
    print(run["method"], info, sorted(count.values())[-5:])
    return filled


def main():
    refs = load_tasks(rf.ROOT / "results/tasks.json")
    records = read_results(rf.ROOT / "results/runs.jsonl")
    table = regret_table(records, refs)
    here = {
        r["method"]: r
        for r in records
        if (r["scenario"], r["task_id"], r["seed"]) == ("svm", TASK_ID, SEED)
    }
    task = Task("svm", TASK_ID)
    print(task.space.names)
    top = max(here.values(), key=lambda r: max(r["values"]))
    tol = top["points"][int(np.argmax(top["values"]))][2]
    grid = landscape(task, tol)
    levels = np.linspace(grid[2].min(), grid[2].max(), 15)

    fig = plt.figure(figsize=(9.6, 8.6))
    maps = fig.add_gridspec(1, 3, left=0.075, right=0.89, top=0.905, bottom=0.6, wspace=0.16)
    axes = [fig.add_subplot(maps[0, i]) for i in range(3)]
    for ax, m in zip(axes, SHOWN, strict=True):
        filled = search(ax, here[m], task.space.params, grid, levels)
    axes[0].set_ylabel(r"log$_{10}$ gamma")
    for ax in axes[1:]:
        ax.set_yticklabels([])
    bar = fig.colorbar(filled, cax=fig.add_axes((0.91, 0.6, 0.015, 0.305)), format="%.1f")
    bar.set_ticks([0.2, 0.4, 0.6, 0.8])
    bar.set_label("Accuracy")

    size = {
        "color": "none",
        "marker": "o",
        "markerfacecolor": "#e8590c",
        "markeredgecolor": "white",
    }
    keys = [
        Line2D(
            [], [], color="none", marker="s", mfc="white", mec=rf.INK, ms=3.6, label="initial point"
        ),
        Line2D([], [], **size, ms=24**0.5, label="proposed once"),
        Line2D([], [], **size, ms=96**0.5, label="proposed 4 times"),
    ]
    fig.legend(
        handles=keys, loc="center", bbox_to_anchor=(0.4825, 0.972), ncol=3,
        frameon=False, fontsize=9,
    )  # fmt: skip

    left = fig.add_axes((0.075, 0.07, 0.3, 0.41))
    right = fig.add_axes((0.72, 0.07, 0.265, 0.41))
    rf.curves(left, table)
    rf.differences(right, summarize(table, N_INIT))
    for text in right.texts:
        text.set_text(text.get_text().removesuffix(" than random"))
    for x, y, s in ((0.012, 0.965, "a"), (0.012, 0.495, "b"), (0.545, 0.495, "c")):
        fig.text(x, y, s, fontsize=13, weight="bold")
    fig.savefig(rf.ROOT / "docs/figures/search.png", dpi=300, facecolor="white")


if __name__ == "__main__":
    main()
