# Results

Regret: 0 is the best known score, 1 is a median random configuration.

## Leaderboard

| method | anytime | final | mlp | svm | xgboost |
|---|---|---|---|---|---|
| GP | 0.218 | 0.129 | 0.255 | 0.048 | 0.350 |
| TPE | 0.258 | 0.214 | 0.370 | 0.067 | 0.338 |
| LLM then GP | 0.263 | 0.143 | 0.348 | 0.086 | 0.356 |
| CMA-ES | 0.282 | 0.237 | 0.439 | 0.076 | 0.330 |
| Random | 0.303 | 0.274 | 0.440 | 0.083 | 0.386 |
| LLM, anonymous | 0.337 | 0.316 | 0.528 | 0.112 | 0.371 |
| LLM, permuted names | 0.370 | 0.351 | 0.547 | 0.164 | 0.398 |
| LLM, true names | 0.371 | 0.352 | 0.553 | 0.185 | 0.375 |

## Primary comparisons: anytime regret

| a | b | tasks | diff | lo | hi | a_wins | p | p_holm |
|---|---|---|---|---|---|---|---|---|
| llm-permuted | llm-anonymous | 24 | 0.0330 | 0.0170 | 0.0522 | 2 | <0.001 | <0.001 |
| llm-true | llm-anonymous | 24 | 0.0343 | 0.0138 | 0.0554 | 7 | 0.0114 | 0.0114 |
| llm-true | gp | 24 | 0.1534 | 0.1177 | 0.1900 | 2 | <0.001 | <0.001 |

## Primary comparisons: final regret

| a | b | tasks | diff | lo | hi | a_wins | p | p_holm |
|---|---|---|---|---|---|---|---|---|
| llm-permuted | llm-anonymous | 24 | 0.0349 | 0.0137 | 0.0581 | 3 | 0.0031 | 0.0061 |
| llm-true | llm-anonymous | 24 | 0.0366 | 0.0089 | 0.0635 | 6 | 0.0260 | 0.0260 |
| llm-true | gp | 24 | 0.2232 | 0.1785 | 0.2690 | 0 | <0.001 | <0.001 |

## Exploratory comparisons: anytime regret

| a | b | tasks | diff | lo | hi | a_wins | p | p_holm |
|---|---|---|---|---|---|---|---|---|
| llm-true | random | 24 | 0.0681 | 0.0448 | 0.0925 | 5 | <0.001 | 0.0013 |
| llm-anonymous | random | 24 | 0.0338 | 0.0126 | 0.0579 | 8 | 0.0227 | 0.0227 |
| llm-permuted | random | 24 | 0.0667 | 0.0437 | 0.0910 | 3 | <0.001 | <0.001 |
| gp | random | 24 | -0.0854 | -0.1231 | -0.0528 | 23 | <0.001 | <0.001 |
| llm-gp | gp | 24 | 0.0456 | 0.0247 | 0.0648 | 2 | 0.0016 | 0.0032 |
| llm-gp | llm-true | 24 | -0.1079 | -0.1305 | -0.0870 | 22 | <0.001 | <0.001 |

## Exploratory comparisons: final regret

| a | b | tasks | diff | lo | hi | a_wins | p | p_holm |
|---|---|---|---|---|---|---|---|---|
| llm-true | random | 24 | 0.0784 | 0.0440 | 0.1154 | 4 | 0.0015 | 0.0046 |
| llm-anonymous | random | 24 | 0.0418 | 0.0135 | 0.0761 | 7 | 0.0262 | 0.0525 |
| llm-permuted | random | 24 | 0.0768 | 0.0499 | 0.1059 | 2 | <0.001 | <0.001 |
| gp | random | 24 | -0.1448 | -0.1996 | -0.0948 | 24 | <0.001 | <0.001 |
| llm-gp | gp | 24 | 0.0146 | -0.0099 | 0.0392 | 7 | 0.2971 | 0.2971 |
| llm-gp | llm-true | 24 | -0.2087 | -0.2517 | -0.1666 | 22 | <0.001 | <0.001 |

## Post hoc comparison: anytime regret

| a | b | tasks | diff | lo | hi | a_wins | p | p_holm |
|---|---|---|---|---|---|---|---|---|
| llm-true | llm-permuted | 24 | 0.0014 | -0.0206 | 0.0229 | 11 | 0.9107 | 0.9107 |

## Post hoc comparison: final regret

| a | b | tasks | diff | lo | hi | a_wins | p | p_holm |
|---|---|---|---|---|---|---|---|---|
| llm-true | llm-permuted | 24 | 0.0016 | -0.0328 | 0.0355 | 9 | 0.9286 | 0.9286 |

## Agent behaviour (share of proposals, mean retries)

| method | duplicate | clipped | invalid | retries |
|---|---|---|---|---|
| llm-anonymous | 0.048 | 0.000 | 0.000 | 0.988 |
| llm-permuted | 0.393 | 0.006 | 0.000 | 1.791 |
| llm-true | 0.353 | 0.023 | 0.000 | 1.674 |
