# Vehicle Classification Challenge

Classify vehicles into 4 types (bus, opel, saab, van) from 18 geometric features extracted from silhouettes.

**Goal: match or beat TabICL's 87.82% accuracy.**

## Dataset

- **846 samples**, 4 balanced classes
- **18 numeric features**: compactness, circularity, elongatedness, scatter ratio, etc.
- **5-fold CV** with pre-defined splits in `folds/`

## Evaluation

5-fold cross-validation using the provided fold splits. Primary metric: **accuracy**.

```bash
python run_xgboost.py  # baseline: 75.41%
```

### TabICL per-fold accuracy

| Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|--------|--------|--------|--------|--------|
| 88.82% | 86.98% | 86.98% | 89.35% | 86.98% |

## TabICL Predictions

Pre-computed TabICL predictions are in `tabicl_predictions.json` for participants who can't run it (requires GPU + `pip install tabicl`).

The file contains per-fold test indices, predicted labels, and class probabilities.

**Class mapping**: 0=bus, 1=opel, 2=saab, 3=van

```python
import json
preds = json.load(open("tabicl_predictions.json"))
# preds["folds"]["fold_0"]["test_indices"]  -> row indices into dataset.csv
# preds["folds"]["fold_0"]["predictions"]   -> predicted class (int)
# preds["folds"]["fold_0"]["probabilities"] -> shape (N, 4) softmax probs
```

## Quick Start

```python
import json, numpy as np, pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder

df = pd.read_csv("dataset.csv")
le = LabelEncoder()
y = le.fit_transform(df["target"])
features = [c for c in df.columns if c != "target"]
X = df[features].to_numpy(dtype=np.float32)

for i in range(5):
    fold = json.load(open(f"folds/fold_{i}.json"))
    train_idx, test_idx = fold["train"], fold["test"]
    # Train your model on X[train_idx], y[train_idx]
    # Predict on X[test_idx]
    # Score with accuracy_score(y[test_idx], preds)
```

## Files

```
dataset.csv               846 x 19 (18 features + target)
folds/fold_{0-4}.json     Pre-defined 5-fold CV splits
run_xgboost.py            XGBoost baseline (75.41%)
tabicl_predictions.json   Pre-computed TabICL predictions + probabilities
```
