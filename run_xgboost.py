"""Vehicle 5-fold CV with XGBoost — same folds as tub."""

import json
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder

# Load data
df = pd.read_csv("dataset.csv")
le = LabelEncoder()
df["target"] = le.fit_transform(df["target"].astype(str))

features = [c for c in df.columns if c != "target"]
X = df[features].to_numpy(dtype=np.float32)
y = df["target"].to_numpy()

# Run same 5 folds
accs = []
for i in range(5):
    with open(f"folds/fold_{i}.json") as f:
        fold = json.load(f)
    train_idx, test_idx = fold["train"], fold["test"]

    clf = XGBClassifier(n_estimators=100, max_depth=6, random_state=42, eval_metric="mlogloss")
    clf.fit(X[train_idx], y[train_idx])
    preds = clf.predict(X[test_idx])
    acc = accuracy_score(y[test_idx], preds)
    accs.append(acc)
    print(f"Fold {i}: {acc:.4f}")

print(f"\nMean: {np.mean(accs):.4f} ± {np.std(accs):.4f}")
