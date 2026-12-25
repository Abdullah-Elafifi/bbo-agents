# bbo-agents

When an LLM agent tunes hyperparameters, does it search, or does it recall what it knows about names
such as `learning_rate`? This repo tests that with a small local model (Qwen3-4B) on 24 tuning tasks,
against standard optimizers.

**Neither helped here.** The agent did equally well with correct and scrambled parameter names, did
better with no names at all, and lost to random search in all three cases. A Gaussian process (GP) was
the best method.

![Results](docs/figures/search.png)

**a**, One SVM task (OpenML 42, seed 0) searched by three methods. Shading is surrogate accuracy at the
best tolerance found, and all points are projected onto that slice. Dot area is the number of times a
configuration was proposed. **b**, Best-so-far regret averaged over 24 tasks. **c**, Difference from random
search in regret averaged over evaluations 6 to 25. Dots are tasks (mean of 3 seeds), diamonds are means
and bars are 95% bootstrap intervals.

## Results

Mean normalized regret over evaluations 6 to 25: 0 is the best known score, 1 is a median random
configuration. Each method ran on 24 tasks with 3 seeds.

| Method | All tasks | Neural network | RBF SVM | XGBoost |
|---|---|---|---|---|
| GP | **0.218** | 0.255 | 0.048 | 0.350 |
| TPE | 0.258 | 0.370 | 0.067 | 0.338 |
| LLM for 5 proposals, then GP | 0.263 | 0.348 | 0.086 | 0.356 |
| CMA-ES | 0.282 | 0.439 | 0.076 | 0.330 |
| Random search | 0.303 | 0.440 | 0.083 | 0.386 |
| LLM, anonymous names | 0.337 | 0.528 | 0.112 | 0.371 |
| LLM, permuted names | 0.370 | 0.547 | 0.164 | 0.398 |
| LLM, true names | 0.371 | 0.553 | 0.185 | 0.375 |

The three comparisons fixed in the [protocol](docs/protocol.md) before any agent run, plus one added
afterwards. Positive differences mean the first method is worse.

| Comparison | Difference | 95% interval | p (Holm) |
|---|---|---|---|
| Permuted vs anonymous | +0.033 | 0.017 to 0.052 | <0.001 |
| True vs anonymous | +0.034 | 0.014 to 0.055 | 0.011 |
| True names vs GP | +0.153 | 0.118 to 0.190 | <0.001 |
| True vs permuted (post hoc) | +0.001 | -0.021 to 0.023 | 0.91 (unadjusted) |

- **Correct names were worth nothing measurable.** If the agent were using what it knows about each
  parameter, scrambling the names should have hurt it.
- **Real names came with more repeats.** After up to three retries, 35% of proposals with true names
  and 39% with permuted names were still repeats of an earlier configuration, against 5% with
  anonymous names. This may explain part of the gap, but the study was not designed to isolate it.
- **Starting with the LLM did not help the GP.** The hybrid was worse over the whole run (+0.046,
  p = 0.003) and showed no clear difference by the last evaluation (+0.015, p = 0.30).

All tables, including final regret, are in [results/RESULTS.md](results/RESULTS.md).

## Limits

- One 4B model, quantized to 4 bits, with one prompt. Larger models may well behave differently.
- The anonymous condition also hides the learner and rescales every value to [0, 1], so its advantage
  cannot be credited to the names alone. True vs permuted does not have this problem.
- Objectives are YAHPO Gym surrogates fitted to real tuning runs on OpenML datasets, not live training.

## Method

![Study workflow](docs/figures/workflow.png)

**a**, Every method starts from the same five points and proposes the next 20 configurations one at a
time. **b**, The three label conditions, shown for one point of the SVM space. The objective is
unchanged; only the label and displayed value of each coordinate differ. **c**, A GP run on one SVM task
(OpenML 42, seed 0). Shading is surrogate accuracy at the best tolerance found, and all points are
projected onto that slice. **d**, Baselines: best-so-far regret averaged over 3 seeds, then 24 tasks.

The task is the unit of analysis (n = 24): seeds are averaged first, then compared with paired sign-flip
tests, bootstrap intervals stratified by learner, and Holm correction.

## Reproduce

Python 3.11 or later.

```bash
pip install -e ".[dev]"
bbo download              # benchmark surrogates
bbo report                # rebuild tables and figures from results/runs.jsonl
pytest
```

To rerun the study from scratch, move `results/runs.jsonl` away, start the model with
`scripts/serve_llm.sh` (needs [llama.cpp](https://github.com/ggml-org/llama.cpp)) and call
`bbo run --workers 2`. It fits on a 4 GB GPU, takes several hours, and picks up where it left off if
interrupted. Any OpenAI-compatible endpoint works through `BBO_LLM_URL`, `BBO_LLM_MODEL` and
`BBO_LLM_KEY`.

## Use the optimizers

The same optimizers are available as an ask/tell HTTP service:

```bash
docker build -t bbo-agents . && docker run -p 8000:8000 bbo-agents

curl -X POST localhost:8000/studies -H 'content-type: application/json' \
  -d '{"method": "gp", "params": [{"name": "lr", "low": 1e-5, "high": 0.1, "log": true}]}'
```

`POST /studies/{id}/ask` returns a configuration and `POST /studies/{id}/tell` records its score.
Interactive docs are at `/docs`. Studies are kept in memory, so a restart clears them.

## Related work

[LLAMBO](https://arxiv.org/abs/2402.03921) proposed LLMs as components of Bayesian optimization.
[AgenticBBO-Bench](https://arxiv.org/abs/2610.12183) compares true and anonymous names on larger models.
The benchmark is [YAHPO Gym](https://github.com/slds-lmu/yahpo_gym).

MIT license.
