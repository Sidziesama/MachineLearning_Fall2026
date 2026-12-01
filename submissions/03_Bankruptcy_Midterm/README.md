# 03 — Bankruptcy prediction (midterm project)
Predict whether a company goes bankrupt in the next year from financial attributes, when a missed bankruptcy costs 5× a false alarm.

- **Data audit:** cross-checked ratios against their own formulas and found a consistent corruption affecting ~39% of companies. The corrupted rows also carried a different bankruptcy rate, so a model could exploit the corruption as a shortcut; this was tested explicitly.
- **Models:** logistic regression, random forest and histogram gradient boosting compared with repeated stratified CV; missing-value indicators; correlation pruning; the decision threshold tuned inside the pipeline on out-of-fold predictions.
- **Results (test split):** cost **110 vs 310** for the always-"healthy" baseline; recall 79%, precision 52%.
- **Files:** `Bankruptcy_Assignment.ipynb`, `Data/` (train and holdout CSVs, included).
