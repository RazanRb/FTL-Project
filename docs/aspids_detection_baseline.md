# ASPIDS exploratory insect-presence classification
Local execution on original Drive CSVs, SHA256 identical to executed Notebook 09, scikit-learn 1.8.0. 432 file medians, 12 features, 418 positive/14 negative files; 27 positive/3 negative groups. Same three-fold deterministic allocation as Notebook 09, verified fold counts (negative,positive): (3,140),(4,139),(7,139). One negative group per fold. 5 fixed candidates x 3 folds, no tuning. StandardScaler and imputer inside training; class_weight balanced computed on training only. RF 300 trees min leaf 2, LR C=1, seed 42, threshold .5. Each file predicted once per candidate. Group mean file probability threshold .5. Labels provisional experiment presence.
## File-level OOF
| Candidate | Accuracy | Balanced accuracy | Macro F1 | Recall absent | Recall present | TN/FP/FN/TP |
|---|---:|---:|---:|---:|---:|---|
| Dummy | .967593 | .500000 | .491765 | .000000 | 1.000000 | 0/14/0/418 |
| LR plain | .965278 | .498804 | .491166 | .000000 | .997608 | 0/14/1/417 |
| LR balanced | .837963 | .778195 | .565891 | .714286 | .842105 | 10/4/66/352 |
| RF plain | .972222 | .605947 | .659574 | .214286 | .997608 | 3/11/1/417 |
| RF balanced | .969907 | .570232 | .609973 | .142857 | .997608 | 2/12/1/417 |
LR balanced has highest observed balanced accuracy; RF plain highest observed macro F1. No universal winner. LR balanced absent precision .131579, present precision .988764. Group-level LR balanced BA .870370, macro F1 .656301, TN/FP/FN/TP 3/0/7/20; others predict all groups positive (BA .5). LR balanced fold BA .853571/.717626/.799589. Rice BA .951149 (3 negatives,174 positives); Corn Flakes .638889 (4 negatives,45 positives); single negative group per material, no reliable comparison or causal inference. Wet rice negative only. Class weighting helps LR absent recall but not RF in these data. No independent external test, no verified activity labels or deployable model. Colab reproduction pending. Notebook saves full predictions, confusion matrices (display), metrics, manifest and config locally.
