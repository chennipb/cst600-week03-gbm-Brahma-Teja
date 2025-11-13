"""
Model training and evaluation utilities for Gradient Boosting
Updated: Saves processed train/test data in data/processed/
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, RocCurveDisplay
)
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt
import joblib


def train_and_evaluate(X, y, preprocessor, random_state=42):
    """Train Gradient Boosting model, evaluate, and save processed data."""

    # ---------------------------
    # Step 1: Train/Test Split
    # ---------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=random_state
    )

    # ---------------------------
    # Step 2: Save Processed Data
    # ---------------------------
    processed_dir = Path("data/processed")
    processed_dir.mkdir(parents=True, exist_ok=True)

    # Fit preprocessor and transform
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    # Get feature names
    feature_names = preprocessor.get_feature_names_out()

    # Convert to DataFrames
    X_train_df = pd.DataFrame(X_train_processed, columns=feature_names)
    X_test_df = pd.DataFrame(X_test_processed, columns=feature_names)

    # Save processed splits
    X_train_df.to_csv(processed_dir / "X_train_processed.csv", index=False)
    X_test_df.to_csv(processed_dir / "X_test_processed.csv", index=False)
    pd.DataFrame({"y_train": y_train}).to_csv(processed_dir / "y_train.csv", index=False)
    pd.DataFrame({"y_test": y_test}).to_csv(processed_dir / "y_test.csv", index=False)

    print("💾 Processed data saved to data/processed/")

    # ---------------------------
    # Step 3: Define Model
    # ---------------------------
    gbm = GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.1,
        max_depth=3,
        subsample=0.8,
        n_iter_no_change=10,
        validation_fraction=0.1,
        random_state=random_state
    )

    # Combine preprocessor + model
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("gbm", gbm)
    ])

    # ---------------------------
    # Step 4: Train Model
    # ---------------------------
    print("🚀 Training Gradient Boosting Classifier...")
    model.fit(X_train, y_train)

    # Save model
    Path("models").mkdir(parents=True, exist_ok=True)
    joblib.dump(model, "models/gbm_model.pkl")

    # ---------------------------
    # Step 5: Evaluate
    # ---------------------------
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba)
    }

    # ---------------------------
    # Step 6: Confusion Matrix
    # ---------------------------
    Path("figures").mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_title("Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    for (i, j), val in np.ndenumerate(cm):
        ax.text(j, i, f"{val}", ha="center", va="center", color="black")
    plt.savefig("figures/confusion_matrix.png", dpi=200, bbox_inches="tight")
    plt.show()
    plt.close()

    # ---------------------------
    # Step 7: ROC Curve
    # ---------------------------
    fig, ax = plt.subplots()
    RocCurveDisplay.from_predictions(y_test, y_proba, ax=ax)
    plt.title("ROC Curve (Test Set)")
    plt.savefig("figures/roc_curve.png", dpi=200, bbox_inches="tight")
    plt.show()
    plt.close()

    # ---------------------------
    # Step 8: Cross-Validation
    # ---------------------------
    print("\n🧮 Running 5-Fold CV (ROC-AUC)...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
    print(f"Mean ROC-AUC (CV): {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # ---------------------------
    # Step 9: Feature Importances
    # ---------------------------
    model.fit(X_train, y_train)
    gbm_model = model.named_steps["gbm"]
    feature_names = model.named_steps["preprocessor"].get_feature_names_out()
    importances = pd.Series(gbm_model.feature_importances_, index=feature_names).sort_values(ascending=False)
    importances.to_csv("figures/feature_importances.csv")

    print("\n🔍 Top 10 Features:")
    print(importances.head(10))

    # ---------------------------
    # Step 10: Return metrics
    # ---------------------------
    return metrics
