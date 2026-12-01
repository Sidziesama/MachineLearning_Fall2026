# 04 — Ships in satellite images: dense neural networks
The ship classifier again, now with fully-connected networks in PyTorch.

- **Experiments:** a depth × width grid; the no-hidden-layer network compared with logistic regression; parameter counting; noise across seeds; funnel-shaped networks; L1-sparse first layers; activation comparison.
- **Results:** chosen network (1 hidden layer, 16 units): **96.75% validation, 96.25% test**, vs 85.5% for logistic regression.
- **Files:** `Ships_Dense_NN.ipynb`, `nn_training.py` (seeded, deterministic training loop), `helper.py`, `results/` (all experiment tables), `requirements-lock.txt`.
- **Data:** `shipsnet.json` is not stored here; see folder 01.
