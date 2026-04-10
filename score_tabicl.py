"""Score pre-computed TabICL predictions against ground truth."""

import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score

df = pd.read_csv("dataset.csv")
le = LabelEncoder()
y = le.fit_transform(df["target"].astype(str))

preds = json.load(open("tabicl_predictions.json"))

accs = []
for i in range(5):
    fold = preds["folds"][f"fold_{i}"]
    test_idx = fold["test_indices"]
    pred = np.array(fold["predictions"])
    acc = accuracy_score(y[test_idx], pred)
    accs.append(acc)
    print(f"Fold {i}: {acc:.4f}")

print(f"\nMean: {np.mean(accs):.4f} ± {np.std(accs):.4f}")
