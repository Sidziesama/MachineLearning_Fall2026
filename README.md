# Machine Learning in Financial Engineering — Fall 2026 (NYU Tandon)

Coursework by **Siddhant Yadav** (MS Financial Engineering). Every assignment lives in [`submissions/`](submissions), one folder each, with the notebook as submitted (outputs saved) and any code it needs.

| # | Assignment | Topic | Methods | Key result |
|---|---|---|---|---|
| 01 | [Ships in satellite images](submissions/01_Ships_Logistic_Regression) | Image classification | Logistic regression, cross-validation, regularization, feature engineering | 88.3% test accuracy (majority baseline 75%); engineered RGB + shape features reached 96.2% CV accuracy |
| 02 | [Machine learning for hedging](submissions/02_Hedging_Regression) | Regression | Linear regression on returns, cross-validation, hedged returns | Out-of-sample RMSE 1.52 pp; 24.6% lower test RMSE than the notebook's baseline |
| 03 | [Bankruptcy prediction](submissions/03_Bankruptcy_Midterm) (midterm) | Imbalanced classification | Data-quality audit, gradient boosting, cost-based threshold | Found a corruption in ~39% of rows; test cost 110 vs 310 for the baseline (recall 79%) |
| 04 | [Ships: dense neural networks](submissions/04_Ships_Dense_NN) | Deep learning | PyTorch MLPs, depth/width grid, multi-seed noise study, L1 sparsity | 96.25% test accuracy vs 85.5% for logistic regression |
| 05 | [Ships: convolutional networks](submissions/05_Ships_CNN) | Deep learning | PyTorch CNNs, receptive fields, early stopping, ablations | 2,193-parameter CNN: 99.5% validation, 97.5% test; pixel permutation removes the CNN's edge |
| 06 | [American option via Q-learning](submissions/06_American_Option_QLearning) | Reinforcement learning | Tabular Q-learning on a binomial tree, exploring starts | 9.383 vs exact 9.623 (−2.5%); five failure-mode experiments |
| 07 | [Predicting stock returns](submissions/07_Final_Stock_Prediction) (final project) | Time series + strategy | RNN / GRU / causal CNN, leakage tests, block bootstrap, volatility-managed allocation | No predictive edge beyond drift (honest negative result); risk-sizing strategy tested with costs and lag |

## Running the notebooks
- Python 3 with `numpy`, `pandas`, `matplotlib`, `scikit-learn`, `scipy`, `torch` (CPU is enough).
- Run each notebook from inside its own folder, so relative paths like `./Data` resolve.
- **Data:** small datasets are included. The ships image file (`shipsnet.json`, 344 MB) is too large for GitHub. For folders 01, 04 and 05, put it in that folder's `Data/` (`download_data.py` fetches the public ShipsNet dataset from Kaggle).

## Notes
- Data files belong to their original sources and are included only to make the notebooks reproducible.
- Notebooks are kept as submitted; results are point-in-time outputs, not investment advice.
