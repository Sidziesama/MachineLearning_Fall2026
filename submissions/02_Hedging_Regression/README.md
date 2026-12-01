# 02 — Using machine learning for hedging (regression)
Model a stock's returns from market/sector ETF returns, and use the fitted model to build a hedged return.

- **Approach:** prices → returns, chronological train/test split, linear regression with cross-validation, in-sample vs out-of-sample RMSE, hedged returns on the test period, then multi-feature models.
- **Results:** in-sample RMSE 1.11 pp, **out-of-sample RMSE 1.52 pp**; 24.6% lower test RMSE than the notebook's baseline (188 training / 63 test observations).
- **Files:** `Using_Machine_Learning_for_Hedging.ipynb`, `helper.py`, `Data/` (daily prices, included).
