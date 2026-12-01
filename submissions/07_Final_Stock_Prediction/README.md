# 07 — Predicting stock returns (final project)
Predict AAPL's next-day return from data up to the previous close; then, as an extension, turn what was learned into a tested allocation strategy.

**Regression (required part)**
- 14 tickers, 2005–2023 for development, 2024 as a single frozen test year. Corporate actions are handled with `(Close × Factor + Div) / previous Close − 1`.
- **Leakage controls:** causal-prefix, synthetic-split and price/date-invariance tests; 40-day gaps between splits; a checkpoint hashed before the test year was opened.
- **Models:** zero and ridge baselines; RNN, GRU and causal CNN (3 seeds each), on input of shape (20 days × 8 features).
- **Result:** the model beat ridge, but not zero (block-bootstrap interval includes 0). An audit showed the edge over zero was the stock's drift: a constant training-mean forecast scored better, and the 2024 prediction–return correlation was −0.002.

**Strategy (extension)**
- **Reframing:** the mean is unpredictable, but volatility clusters. So hold AAPL at `min(1, target / 20-day volatility)`; pre-registered, with a one-day lag and 5 bp costs.
- **Validation:** Sharpe 1.30 vs 1.10 for buy-and-hold, smaller drawdowns.
- **2024:** Sharpe 1.39 vs 1.47 for buy-and-hold (interval includes 0). The year's volatility came from large up-moves, so the rule de-risked into a rally.

**Files**
- `Stock_Prediction_Assignment.ipynb`: the full notebook, with outputs.
- `final_model.py` + `final_model.pt`: offline `predict_next(history)`.
- `strategy.py`: the strategy and `metric_test()`.
- `project_utils.py`; `final_model_ridge.npz`; `selection_manifest.json`; `development_results.csv`.
- `evaluate_strategy.py`, `submission_summary.py`: given by the course; needed to rerun.
- `Data/`: included.
