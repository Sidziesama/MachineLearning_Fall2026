# 06 — Pricing an American put with Q-learning
Learn the optimal exercise policy of an American put (S₀ = K = 100, r = 6%, σ = 30%, T = 1, 25-step CRR tree) with tabular Q-learning, and check it against exact backward induction.

- **Results:** root starts 8.653 (−10.1%); **exploring starts 9.383** (−2.5%); exact tree 9.623. The exploring-starts exercise boundary is within one price level at 24/25 steps.
- **Extra experiments:**
  - visit counts (root starts never reach 90 of 118 exercise-region states);
  - decaying learning rate 1/N (worse, 5.89);
  - α = 0.9 (noisy and biased);
  - expectation backup (reproduces the tree exactly);
  - tree size 10 vs 100 steps;
  - longer training (overshoots through maximization bias).
- **Files:** `American_Option_QLearning_Assignment.ipynb`, `market_sim.py` (given environment).
