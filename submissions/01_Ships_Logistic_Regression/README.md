# 01 — Ships in satellite images (logistic regression)
Classify 80×80 satellite image chips as *ship* / *no ship*.

- **Approach:** gray-scale flattening, standardization, logistic regression with 5-fold cross-validation; parameter count; coefficient maps; error analysis.
- **Results:** CV accuracy 85.5% (±1.3%); **test accuracy 88.3%** vs a 75% majority baseline.
- **Further exploration:** regularization sweep, pooled RGB features and shape/contrast features compared with paired cross-validation. RGB + shape + contrast reached **96.2% CV accuracy**.
- **Files:** `Ships_in_satellite_images.ipynb`, `helper.py`, `download_data.py`.
- **Data:** `shipsnet.json` (344 MB) is not stored here. Put it in `Data/`, or run `python download_data.py`.
