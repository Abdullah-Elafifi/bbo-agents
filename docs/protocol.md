# Study protocol

Written before any LLM run. Changes after that point are listed at the bottom.

## Question

When an LLM agent tunes hyperparameters, how much of its performance comes from reading the
evaluation history, and how much from what it already associates with names such as
`learning_rate`?

## Design

The objective, initial points and budget are identical across methods. For the LLM only the
labels change:

| Method | Labels shown to the model |
|---|---|
| `llm-true` | correct names, ranges and scales |
| `llm-anonymous` | `x1..xd` on [0, 1], learner not named |
| `llm-permuted` | real names and ranges, attached to the wrong coordinates (no label is correct) |

An agent that only searches should not care which labels it sees. An agent that recalls should gain
from true labels and lose from permuted ones.

Baselines: random search, GP with expected improvement, TPE, CMA-ES. `llm-gp` lets the LLM (true
labels) make the first 5 proposals and hands over to the GP.

- **Tasks:** 24 OpenML datasets, 8 for each of three learners (neural network, XGBoost, RBF SVM),
  using YAHPO Gym surrogates. Drawn at random among tasks where the best known score exceeds the
  median random score by at least 0.02.
- **Budget:** 25 evaluations, of which 5 are a shared scrambled Sobol design. 3 seeds.
- **Model:** Qwen3-4B, Q4_K_M, thinking disabled, JSON-schema constrained output. The model writes a
  one-sentence plan, then a configuration. Temperature starts at 0.7. A repeated configuration is
  rejected and the model is asked again, up to 3 times, with the temperature raised by 0.2 each time.
- **Unusable replies** after all retries are replaced by a random point. A configuration that is still
  a repeat after all retries is evaluated again. Both count towards the budget.

## Outcome

Normalized regret: 0 is the best score known for the task, 1 is the median random configuration.
The primary metric is best-so-far regret averaged over evaluations 6 to 25. Final regret is
secondary.

## Analysis

The task is the unit of replication, so seeds are averaged first (n = 24). Two-sided paired sign-flip
tests, 95% bootstrap intervals stratified by learner, Holm correction within each family.

Primary comparisons:

1. `llm-permuted` vs `llm-anonymous`: do wrong labels hurt?
2. `llm-true` vs `llm-anonymous`: do correct labels help?
3. `llm-true` vs `gp`: is the agent competitive with a standard optimizer?

Everything else is exploratory.

## Known differences between conditions

- `llm-anonymous` removes the learner's name and the native scales along with the parameter names,
  so comparison 2 measures all semantic information, not names alone.
- `llm-permuted` keeps the prompt wording and format of `llm-true`, which makes that contrast the
  cleanest one.

## Changes

Before the study, from pilots on three datasets that are not study tasks:

- A first version of the agent had no plan and no retries. It repeated an earlier configuration in 24
  of 32 proposals. Retries and the plan were added so that the comparison would not rest on a weak
  agent. In a pilot of 36 proposals, 5 were still repeats.

The random, GP, TPE and CMA-ES runs were finished before this change and do not depend on it. No agent
had been run on a study task at that point.

During the study:

- 2026-12-25: descriptive means for seed 0 (all 24 tasks, all methods) were looked at while seed 1 was
  running. No tests were run, and the design, sample size and analysis stay as planned.

After the study:

- `llm-true` vs `llm-permuted` was added once the results were known, because the two had nearly equal
  means. It is reported as post hoc and is not part of either Holm family.
