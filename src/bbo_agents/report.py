"""Tables and figures from results/runs.jsonl."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .runner import AGENTS, METHODS, N_INIT, read_results
from .stats import compare, regret_table, summarize
from .study import POST_HOC, PRIMARY, SECONDARY, load_tasks

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
NAMES = {
    "random": "Random",
    "gp": "GP",
    "tpe": "TPE",
    "cmaes": "CMA-ES",
    "llm-true": "LLM, true names",
    "llm-anonymous": "LLM, anonymous",
    "llm-permuted": "LLM, permuted names",
    "llm-gp": "LLM then GP",
}
COLORS = {
    "llm-true": "#257de0",
    "llm-anonymous": "#f47230",
    "llm-permuted": "#00b894",
    "gp": "#008a17",
    "llm-gp": "#ee7fac",
}


def _style(ax: plt.Axes) -> None:
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0, labelsize=9)
    ax.set_axisbelow(True)


def _end_labels(ax: plt.Axes, ends: list[tuple[str, float]], x: float) -> None:
    """Label lines at their right end, nudged apart so that they do not overlap."""
    lo, hi = ax.get_ylim()
    gap = (hi - lo) * 0.05
    placed = -np.inf
    for name, y in sorted(ends, key=lambda e: e[1]):
        placed = max(y, placed + gap)
        ax.text(x + 0.4, placed, NAMES[name], color=INK, fontsize=8.5, va="center")


def curves(table: pd.DataFrame, out: Path) -> None:
    means = table.groupby(["method", "task", "step"]).regret.mean()
    mean = means.groupby(["method", "step"]).mean().unstack("method")
    panels = [
        ("Same agent, different labels", ["random", "llm-anonymous", "llm-permuted", "llm-true"]),
        (
            "Agent against standard optimizers",
            ["random", "tpe", "cmaes", "gp", "llm-gp", "llm-true"],
        ),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    top = mean.loc[N_INIT:].max().max() * 1.03
    bottom = max(0.0, mean.min().min() * 0.85)
    for ax, (title, methods) in zip(axes, panels, strict=True):
        _style(ax)
        ax.set_ylim(bottom, top)
        ax.grid(axis="y", color=GRID, lw=0.8)
        for m in methods:
            s = mean[m].loc[N_INIT:]
            ax.plot(s.index, s, color=COLORS.get(m, "#a8a8a8"), lw=2 if m in COLORS else 1.4)
        last = int(mean.index.max())
        _end_labels(ax, [(m, float(mean[m].iloc[-1])) for m in methods], last)
        ax.set_xlim(N_INIT, last + 7)
        ax.set_xticks(range(N_INIT, last + 1, 5))
        ax.set_xlabel("Evaluations used", color=MUTED, fontsize=9)
        ax.set_title(title, loc="left", color=INK, fontsize=11)
    axes[0].set_ylabel("Mean normalized regret (lower is better)", color=MUTED, fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=170, facecolor="white")
    plt.close(fig)


def forest(rows: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.6, 0.5 * len(rows) + 1.5))
    _style(ax)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.axvline(0, color=MUTED, lw=1)
    y = np.arange(len(rows))[::-1]
    ax.hlines(y, rows.lo, rows.hi, color=COLORS["llm-true"], lw=2)
    ax.plot(rows["diff"], y, "o", color=COLORS["llm-true"], ms=8, mec="white", mew=1.5)
    ax.set_yticks(y, [f"{NAMES[a]}  vs  {NAMES[b]}" for a, b in zip(rows.a, rows.b, strict=True)])
    ax.tick_params(axis="y", labelcolor=INK)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_xlabel(
        "Difference in mean regret, 95% interval (negative: first method is better)",
        color=MUTED,
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(out, dpi=170, facecolor="white")
    plt.close(fig)


def agent_health(records: list[dict[str, Any]]) -> pd.DataFrame:
    """How often the agent repeats itself, leaves the search space or replies with junk."""
    rows = []
    for r in records:
        if r["method"] in AGENTS:
            rows += [
                {
                    "method": r["method"],
                    "duplicate": bool(m.get("duplicate")),
                    "clipped": m.get("clipped", 0) > 0,
                    "invalid": "invalid" in m,
                    "retries": m.get("retries", 0),
                }
                for m in r["meta"]
            ]
    return pd.DataFrame(rows).groupby("method").mean()


def markdown(df: pd.DataFrame, digits: int = 3) -> str:
    def cell(name: str, v: Any) -> str:
        if name in ("p", "p_holm") and v < 0.001:
            return "<0.001"
        return f"{v:.{digits}f}" if isinstance(v, float) else str(v)

    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += [
        "| " + " | ".join(map(cell, df.columns, row)) + " |" for row in df.itertuples(index=False)
    ]
    return "\n".join(lines)


def build(results: Path) -> str:
    refs = load_tasks(results / "tasks.json")
    records = read_results(results / "runs.jsonl")
    table = regret_table(records, refs)
    have = [m for m in METHODS if m in set(table.method)]
    scores = summarize(table, N_INIT)

    overall = scores.groupby("method")[["anytime", "final"]].mean()
    by_learner = scores.pivot_table(index="method", columns="scenario", values="anytime")
    board = overall.join(by_learner).loc[have].sort_values("anytime").reset_index()
    board["method"] = board.method.map(NAMES)

    figures = results / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    sections = [
        "# Results",
        "Regret: 0 is the best known score, 1 is a median random configuration.",
    ]
    sections += ["## Leaderboard", markdown(board)]
    families = {
        "Primary comparisons": PRIMARY,
        "Exploratory comparisons": SECONDARY,
        "Post hoc comparison": POST_HOC,
    }
    tested = []
    for title, pairs in families.items():
        usable = [p for p in pairs if set(p) <= set(have)]
        if not usable:
            continue
        for metric in ("anytime", "final"):
            res = compare(scores, usable, metric)
            if metric == "anytime":
                tested.append(res)
            sections += [f"## {title}: {metric} regret", markdown(res, 4)]
    if any(m in AGENTS for m in have):
        sections += ["## Agent behaviour (share of proposals, mean retries)"]
        sections += [markdown(agent_health(records).reset_index())]
    if set(have) == set(METHODS):
        curves(table, figures / "regret_curves.png")
        forest(pd.concat(tested, ignore_index=True), figures / "comparisons.png")
    text = "\n\n".join(sections) + "\n"
    (results / "RESULTS.md").write_text(text, encoding="utf-8", newline="\n")
    return text
