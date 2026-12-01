# 05 — Ships in satellite images: convolutional networks
Convolutional networks on the full color images, compared with the dense networks of folder 04.

- **Experiments:** a grid over blocks (1–3), filters (8, 16) and kernel size (3, 5) with early stopping; parameter and receptive-field functions; two 3×3 vs one 5×5 convolution; learned filters; color vs gray; noise across seeds; global average pooling; error analysis; a pixel-permutation test.
- **Results:** chosen CNN (3 blocks, 8 filters, 3×3): **2,193 parameters** (47× fewer than the best dense network), **99.5% validation, 97.5% test**. Permuting the pixel positions drops it to dense-network accuracy, so the CNN's edge comes from spatial structure.
- **Files:** `Ships_CNN.ipynb`, `helper.py`.
- **Data:** `shipsnet.json` is not stored here; see folder 01.
