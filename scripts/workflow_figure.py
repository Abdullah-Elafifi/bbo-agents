"""Draw docs/figures/workflow.png: study workflow, label conditions and one real search."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from bbo_agents.benchmarks import Task
from bbo_agents.lens import LENSES, Lens
from bbo_agents.runner import BUDGET, CLASSICAL, N_INIT, read_results
from bbo_agents.stats import regret_table
from bbo_agents.study import load_tasks

TASK, SEED = Task("svm", "42"), 0
MM = 1 / 25.4
BLUE, GREY = "#1f4e79", "#7a7a7a"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "font.size": 7,
        "axes.linewidth": 0.6,
        "axes.labelsize": 7,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
    }
)


def blank(fig, rect, width, height):
    """Axes measured in millimetres."""
    ax = fig.add_axes(rect)
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.axis("off")
    return ax


def box(ax, x, y, w, h, title, lines=(), ls="-"):
    ax.add_patch(Rectangle((x, y), w, h, fill=False, lw=0.7, ls=ls, ec="black"))
    if title:
        ax.text(x + w / 2, y + h - 3.4, title, ha="center", va="center", weight="bold")
    for i, line in enumerate(lines):
        ax.text(x + w / 2, y + h - 7.8 - 3.7 * i, line, ha="center", va="center", fontsize=6.5)


def arrow(ax, start, end):
    style = {"arrowstyle": "-|>,head_width=0.13,head_length=0.28", "lw": 0.7, "color": "black"}
    ax.annotate("", end, start, arrowprops={**style, "shrinkA": 0, "shrinkB": 0})


def letter(fig, x, y, s):
    fig.text(x, y, s, fontsize=9, weight="bold", va="top")


def draw_workflow(ax):
    tasks = [
        "3 learners × 8 datasets",
        r"$f:[0,1]^d \rightarrow$ accuracy",
        "SVM $d$ = 3, MLP $d$ = 7,",
        "XGBoost $d$ = 10",
    ]
    design = ["scrambled Sobol′", f"$n$ = {N_INIT}, 3 seeds", "identical for", "all methods"]
    methods = [
        "Random, TPE, CMA-ES, GP-EI",
        "LLM × {true, anonymous, permuted}",
        "LLM (5 steps), then GP-EI",
    ]
    inference = [
        "normalized regret $r_t$",
        "seeds averaged, $n$ = 24 tasks",
        "paired sign-flip tests",
        "bootstrap 95% CI, Holm",
    ]
    box(ax, 1, 13, 34, 23, "Tuning tasks", tasks)
    box(ax, 42, 13, 30, 23, "Initial design", design)
    ax.add_patch(Rectangle((79, 1), 61, 47, fill=False, lw=0.6, ls=(0, (4, 3)), ec=GREY))
    title = f"sequential search, $t$ = {N_INIT + 1}, …, {BUDGET}"
    ax.text(109.5, 45.3, title, ha="center", va="center", fontsize=6.5, color="#444444")
    box(ax, 83, 23, 53, 19, "Propose $u_t$", methods)
    box(ax, 83, 5, 23, 10, "")
    ax.text(94.5, 10, "history $H_t$", ha="center", va="center")
    box(ax, 113, 5, 23, 10, "")
    ax.text(124.5, 10, "$y_t = f(u_t)$", ha="center", va="center")
    box(ax, 147, 13, 35, 23, "Inference", inference)
    arrow(ax, (124.5, 23), (124.5, 15))
    arrow(ax, (113, 10), (106, 10))
    arrow(ax, (94.5, 15), (94.5, 23))
    for x0, x1 in ((35, 42), (72, 79), (140, 147)):
        arrow(ax, (x0, 24.5), (x1, 24.5))


def draw_lenses(ax, u):
    """Which label each coordinate carries, and how the same point is displayed."""
    left, right = 13, 25
    ax.text(left - 2, 65.5, "coordinate", ha="right", va="center", fontsize=6.5, color="#444444")
    ax.text(right + 2, 65.5, "label and value shown", va="center", fontsize=6.5, color="#444444")
    for k, name in enumerate(LENSES):
        lens = Lens.build(name, TASK.space, SEED)
        top = 60.5 - 21.5 * k
        ax.text(0, top, name, va="center", style="italic")
        rows = [top - 4.5 - 4.3 * i for i in range(TASK.space.dim)]
        shown = lens.show(u)
        for slot, coord in enumerate(lens.order):
            ax.plot([left, right], [rows[coord], rows[slot]], color=BLUE, lw=0.8)
            label = lens.labels[coord].name
            ax.text(right + 2, rows[slot], f"{label} = {shown[label]:.3g}", va="center")
        for i, y in enumerate(rows):
            ax.text(left - 2, y, f"$u_{i + 1}$ = {u[i]:.2f}", ha="right", va="center")
        ax.plot([left] * 3, rows, "o", color="black", ms=2)
        ax.plot([right] * 3, rows, "o", color="black", ms=2)


def draw_search(ax, cax, run):
    """Accuracy at the best tolerance found, with all points projected onto that slice."""
    pts, vals = np.array(run["points"]), np.array(run["values"])
    axis = np.linspace(0, 1, 121)
    a, b = np.meshgrid(axis, axis)
    grid = np.column_stack([a.ravel(), b.ravel(), np.full(a.size, pts[np.argmax(vals), 2])])
    z = TASK.evaluate_many(grid).reshape(a.shape)

    def log10(i, u):
        lo, hi = np.log10([TASK.space.params[i].low, TASK.space.params[i].high])
        return lo + u * (hi - lo)

    filled = ax.contourf(log10(0, a), log10(1, b), z, levels=12, cmap="Greys", alpha=0.75)
    x, y = log10(0, pts[:, 0]), log10(1, pts[:, 1])
    style = {"clip_on": False, "zorder": 5, "ls": "none"}
    first, rest = slice(None, N_INIT), slice(N_INIT, None)
    ax.plot(x[first], y[first], marker="s", color="white", ms=3.6, mec="black", mew=0.7,
            label="initial", **style)  # fmt: skip
    ax.plot(x[rest], y[rest], marker="o", color=BLUE, ms=3.2, mec="white", mew=0.4,
            label="GP-EI", **style)  # fmt: skip
    ax.set_xlabel(r"$\log_{10}$ cost")
    ax.set_ylabel(r"$\log_{10}$ gamma", labelpad=3)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=6.5,
              handletextpad=0.2, columnspacing=1.2, borderaxespad=0.2)  # fmt: skip
    bar = ax.figure.colorbar(filled, cax=cax)
    bar.set_label("accuracy", labelpad=2)
    bar.outline.set_linewidth(0.6)
    bar.set_ticks(np.arange(np.ceil(z.min() * 5) / 5, z.max(), 0.2))


def draw_regret(ax, table):
    """Baselines only: mean over seeds, then over tasks."""
    mean = (
        table.groupby(["method", "task", "step"]).regret.mean().groupby(["method", "step"]).mean()
    )
    ax.axvspan(0.5, N_INIT + 0.5, color="#ececec", lw=0)
    ax.text(N_INIT / 2 + 0.5, 0.03, "initial", ha="center", fontsize=6.5, color="#444444")
    styles = {
        "random": ("random", GREY, "--"),
        "cmaes": ("CMA-ES", GREY, ":"),
        "tpe": ("TPE", "black", "-"),
        "gp": ("GP-EI", BLUE, "-"),
    }
    for name, (label, color, ls) in styles.items():
        curve = mean[name]
        ax.step(curve.index, curve, where="post", color=color, lw=1.0, ls=ls, label=label)
    ax.set_xlim(0.5, BUDGET + 0.5)
    ax.set_ylim(0, None)
    ax.set_xticks([1, 5, 10, 15, 20, 25])
    ax.set_xlabel("evaluation $t$")
    ax.set_ylabel("mean normalized regret $r_t$", labelpad=3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper right", frameon=False, fontsize=6.5, handlelength=2.2)


def main():
    records = [r for r in read_results(Path("results/runs.jsonl")) if r["method"] in CLASSICAL]
    table = regret_table(records, load_tasks(Path("results/tasks.json")))
    key = ("gp", TASK.scenario, TASK.task_id, SEED)
    run = next(r for r in records if (r["method"], r["scenario"], r["task_id"], r["seed"]) == key)
    w, h = 183, 128
    fig = plt.figure(figsize=(w * MM, h * MM))
    draw_workflow(blank(fig, [0, 75 / h, 1, 49 / h], w, 49))
    draw_lenses(blank(fig, [3 / w, 1 / h, 55 / w, 68 / h], 55, 68), np.array([0.7, 0.4, 0.2]))
    contour = fig.add_axes([72 / w, 11 / h, 39 / w, 50 / h])
    draw_search(contour, fig.add_axes([113 / w, 11 / h, 2 / w, 50 / h]), run)
    draw_regret(fig.add_axes([138 / w, 11 / h, 42 / w, 50 / h]), table)
    for x, y, s in ((1, 127, "a"), (1, 71, "b"), (62, 71, "c"), (127, 71, "d")):
        letter(fig, x / w, y / h, s)
    out = Path("docs/figures/workflow.png")
    fig.savefig(out, dpi=600, facecolor="white")
    print(out)


if __name__ == "__main__":
    main()
