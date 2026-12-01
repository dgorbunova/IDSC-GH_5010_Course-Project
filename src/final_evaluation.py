"""Helpers for the final validation and test evaluation."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.model_setup import (
    CATEGORICAL,
    DATA_DIR,
    NUMERIC,
    RESULTS_DIR,
    TARGET,
    make_prep,
)


THRESHOLD = 0.50
RANDOM_STATE = 42


def add_country_grouped(train_reference, *datasets):
    #Group rare countries using counts from the training only
    counts = train_reference["country"].value_counts()
    common_countries = counts[counts >= 500].index
    return [
        data.assign(
            country_grouped=data["country"].where(
                data["country"].isin(common_countries), "Other"
            )
        )
        for data in datasets
    ]


def make_model(name):
    #model using the settings chosen during validation
    settings = {
        "Logistic regression": LogisticRegression(C=0.01, max_iter=1000),
        "KNN": KNeighborsClassifier(
            n_neighbors=151,
            metric="manhattan",
            weights="distance",
            n_jobs=-1,
        ),
        "Decision tree": DecisionTreeClassifier(
            criterion="entropy",
            max_depth=9,
            min_samples_leaf=200,
            random_state=RANDOM_STATE,
        ),
        "Gradient boosting": GradientBoostingClassifier(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.20,
            min_samples_leaf=200,
            random_state=7,
        ),
    }
    return Pipeline(
        [("prep", make_prep(NUMERIC, CATEGORICAL)), ("model", settings[name])]
    )


def metrics(name, y_true, probabilities, threshold=THRESHOLD):
    predictions = (np.asarray(probabilities) >= threshold).astype(int)
    return {
        "model": name,
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(y_true, predictions, zero_division=0),
        "recall": recall_score(y_true, predictions, zero_division=0),
        "f1": f1_score(y_true, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_true, probabilities),
        "n_flagged": int(predictions.sum()),
    }


def baseline_probabilities(data, name):
    if name == "Majority baseline":
        return np.zeros(len(data), dtype=float)
    if name == "Rule: Non Refund or lead_time > 180":
        rule = data["deposit_type"].eq("Non Refund") | data["lead_time"].gt(180)
        return rule.astype(float).to_numpy()
    raise ValueError(f"Unknown baseline: {name}")


def fit_stump(x_train, y_train, x_score):
#Fit the one-split decision-tree baseline
    stump = Pipeline(
        [
            ("prep", make_prep(NUMERIC, CATEGORICAL)),
            (
                "model",
                DecisionTreeClassifier(
                    max_depth=1,
                    criterion="entropy",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    stump.fit(x_train, y_train)
    return stump.predict_proba(x_score)[:, 1]


def evaluate_baselines(x_train, y_train, x_score, y_score, split_name):
    rows = []
    for name in [
        "Majority baseline",
        "Rule: Non Refund or lead_time > 180",
    ]:
        scores = baseline_probabilities(x_score, name)
        rows.append(metrics(f"{name} ({split_name})", y_score, scores))

    stump_scores = fit_stump(x_train, y_train, x_score)
    rows.append(metrics(f"Decision stump ({split_name})", y_score, stump_scores))
    return rows


def evaluate_models(x_train, y_train, x_score, y_score, split_name):
    rows = []
    fitted_models = {}
    for name in [
        "Logistic regression",
        "KNN",
        "Decision tree",
        "Gradient boosting",
    ]:
        model = make_model(name)
        model.fit(x_train, y_train)
        scores = model.predict_proba(x_score)[:, 1]
        rows.append(metrics(f"{name} ({split_name})", y_score, scores))
        fitted_models[name] = model
    return rows, fitted_models


def load_saved_validation_comparison(validation_data=None):
    """Load the seven final validation rows and complete the rule ROC-AUC."""
    files = [
        "04_baselines.csv",
        "05_logistic_regression.csv",
        "06_knn.csv",
        "07_decision_tree.csv",
        "08_gradient_boosting.csv",
    ]
    comparison = pd.concat(
        [pd.read_csv(RESULTS_DIR / file_name) for file_name in files],
        ignore_index=True,
    )

    comparison = comparison.loc[
        ~comparison["model"].str.contains("without deposit_type", na=False)
    ].copy()
    comparison.insert(1, "feature_version", "all features")

    if validation_data is not None:
        scores = baseline_probabilities(
            validation_data,
            "Rule: Non Refund or lead_time > 180",
        )
        comparison.loc[
            comparison["model"].eq("Rule: Non Refund or lead_time > 180"),
            "roc_auc",
        ] = roc_auc_score(validation_data[TARGET], scores)

    return comparison


def plot_confusion_matrix(model, x_test, y_test):
    scores = model.predict_proba(x_test)[:, 1]
    predictions = (scores >= THRESHOLD).astype(int)
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_test,
        predictions,
        display_labels=["Not cancelled", "Cancelled"],
        values_format=",",
        cmap="Blues",
        colorbar=False,
        ax=ax,
    )
    ax.set_title("Gradient boosting: final test confusion matrix")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "final_test_confusion_matrix.png", dpi=200)
    plt.close(fig)


def follow_up_simulation(model, x_val, x_test, y_test, capacity_fraction=0.20):
    """Use validation to set a fixed capacity, then score it on test."""
    val_scores = model.predict_proba(x_val)[:, 1]
    test_scores = model.predict_proba(x_test)[:, 1]

    capacity = int(round(len(x_val) * capacity_fraction))
    capacity = max(1, min(capacity, len(x_val), len(x_test)))
    validation_cutoff = np.sort(val_scores)[-capacity]

    model_indices = np.argsort(-test_scores)[:capacity]
    random_indices = np.random.default_rng(RANDOM_STATE).choice(
        len(x_test), size=capacity, replace=False
    )
    total_cancellations = int(y_test.sum())
    model_captured = int(y_test.iloc[model_indices].sum())
    random_captured = int(y_test.iloc[random_indices].sum())

    return pd.DataFrame(
        [
            {
                "strategy": "Model top-risk bookings",
                "capacity_fraction": capacity_fraction,
                "capacity_bookings": capacity,
                "validation_cutoff": validation_cutoff,
                "test_cancellations_captured": model_captured,
                "test_capture_rate": model_captured / total_cancellations,
                "test_precision": model_captured / capacity,
            },
            {
                "strategy": "Random bookings",
                "capacity_fraction": capacity_fraction,
                "capacity_bookings": capacity,
                "validation_cutoff": np.nan,
                "test_cancellations_captured": random_captured,
                "test_capture_rate": random_captured / total_cancellations,
                "test_precision": random_captured / capacity,
            },
        ]
    )
