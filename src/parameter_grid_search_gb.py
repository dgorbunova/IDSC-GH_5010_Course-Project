
# imports
import sys
from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import f1_score, roc_auc_score

# access the project root and shared src folder
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.model_setup import (
    load_splits,
    make_prep,
    NUMERIC,
    CATEGORICAL,
    TARGET
)

# load training and validation data
train, val = load_splits()

# separate target and features
y_train = train[TARGET]
y_val = val[TARGET]
features = NUMERIC + CATEGORICAL

print("Training:", train.shape)
print("Validation:", val.shape)

# hyperparameter combinations
depths = [2, 3, 4, 5]
learning_rates = [0.10, 0.20, 0.25]
leaf_sizes = [1, 25, 100, 200]
estimators = [100, 200, 300, 400, 600]

# fit preprocessing on training data only
prep = make_prep(NUMERIC, CATEGORICAL)

X_train_prep = prep.fit_transform(train[features], y_train)
X_val_prep = prep.transform(val[features])

# set up results file
results_dir = ROOT / "results"
results_dir.mkdir(exist_ok=True)

output_path = results_dir / "gradient_boosting_grid.csv"
grid_results = []

combinations = list(product(depths, learning_rates, leaf_sizes))

print(f"Testing {len(combinations) * len(estimators)} configurations")

# evaluate every hyperparameter combination
for i, (depth, lr, leaf) in enumerate(combinations, start=1):

    print(
        f"[{i}/{len(combinations)}] "
        f"depth={depth}, lr={lr}, leaf={leaf}",
        flush=True
    )

    # warm start adds trees without restarting training
    model = GradientBoostingClassifier(
        n_estimators=100,
        max_depth=depth,
        learning_rate=lr,
        min_samples_leaf=leaf,
        random_state=7,
        warm_start=True
    )

    for n in estimators:

        model.set_params(n_estimators=n)
        model.fit(X_train_prep, y_train)

        # calculate training and validation probabilities
        train_prob = model.predict_proba(X_train_prep)[:, 1]
        val_prob = model.predict_proba(X_val_prep)[:, 1]

        # record performance for each configuration
        grid_results.append({
            "max_depth": depth,
            "learning_rate": lr,
            "min_samples_leaf": leaf,
            "n_estimators": n,
            "train_f1": f1_score(y_train, train_prob >= 0.5),
            "val_f1": f1_score(y_val, val_prob >= 0.5),
            "train_auc": roc_auc_score(y_train, train_prob),
            "val_auc": roc_auc_score(y_val, val_prob)
        })

        # save results after each configuration
        pd.DataFrame(grid_results).to_csv(output_path, index=False)

print("Hyperparameter search complete!")
print(f"Results saved to: {output_path}")
