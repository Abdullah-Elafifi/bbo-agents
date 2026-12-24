# bbo-agents

When an LLM agent tunes hyperparameters, does it search, or does it recall what it knows about names
such as `learning_rate`? Agent runs are in progress. The design is fixed in
[docs/protocol.md](docs/protocol.md).

![Study workflow](docs/figures/workflow.png)

**Study design.** **a**, Every method starts from the same five points and proposes the next 20
configurations one at a time. **b**, The three label conditions, shown for one point of the SVM space.
The objective is unchanged; only the label and displayed value of each coordinate differ. **c**, A GP-EI
run on one SVM task (OpenML 42, seed 0). Shading is surrogate accuracy at the best tolerance found, and
all points are projected onto that slice. **d**, Baselines: best-so-far regret averaged over 3 seeds,
then 24 tasks (0, best known score; 1, median random configuration).
