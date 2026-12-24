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
- **Model:** Qwen3-4B, Q4_K_M, thinking disabled, temperature 0.7, JSON-schema constrained output.
- **Unusable replies** are replaced by a random point and count towards the budget.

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

None.
