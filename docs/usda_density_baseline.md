# USDA density estimation — exploratory baseline
Source: Bouthina_USDA_Research_Findings.md, original USDA CSV and data key. 159 rows, 20 Trial blocks, 5-fold GroupKFold (32/32/32/32/31 test rows), no Trial overlap. Raw and recomputed log10 features, species excluded as predictor. No outlier removal. Dummy median, standardized linear regression and random forest (200 trees, min leaf 3, seed 42). No tuning. Local run used scikit-learn 1.8.0 and pandas 2.2.3; source fields transferred from connector and checked against per-row numeric checksums at 1e-9 resolution (159/159). Notebook reads original CSV directly; Colab execution pending.
## Pooled out-of-fold metrics
| Model | Features | MAE | RMSE | R2 |
|---|---|---:|---:|---:|
| Dummy | raw | 11.540881 | 14.477265 | -0.046455 |
| Linear | raw | 11.081575 | 13.345118 | 0.110814 |
| Linear | log | 11.374711 | 13.391759 | 0.104588 |
| RandomForest | raw | 9.963778 | 11.868774 | 0.296670 |
| RandomForest | log | 9.964362 | 11.884060 | 0.294857 |
MAE/RMSE units insects/kg. Raw RF lowest observed MAE, essentially tied with log RF. MAE improvement over dummy 13.67%. This is exploratory model comparison, not independent final-test performance.
## Raw RF subgroup errors
| Species | n | MAE | RMSE |
|---|---:|---:|---:|
| R. dominica | 45 | 11.293694 | 13.433561 |
| S. zeamais | 55 | 10.376011 | 11.950605 |
| T. castaneum | 59 | 8.565151 | 10.433260 |
| Density | n | MAE | signed bias |
|---|---:|---:|---:|
| 5 | 45 | 11.136665 | +11.136665 |
| 20 | 56 | 7.423710 | +2.418862 |
| 40 | 58 | 11.506260 | -11.506260 |
Low density overestimated and high density underestimated. No zero-density observations. Only wheat and substrate-borne vibration features. Trial independence unknown; sensor configuration/duration unknown. No direct microphone or cross-grain transfer, no final model export. Run Notebook 07 to reproduce, generate predictions, per-fold and subgroup metrics.
