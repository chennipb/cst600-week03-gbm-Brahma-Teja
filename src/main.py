"""
Main script for Week 3 Assignment — Disease Diagnosis with Gradient Boosting
Author: Brahma Teja
Repo: cst600-week03-gbm-Brahma Teja
"""

from pathlib import Path
from model_gbm import train_and_evaluate
from preprocessing import build_preprocessor, load_data, download_breast_cancer_dataset
from eda import run_eda


def main():
    # Step 1: Download dataset if not present
    csv_path = download_breast_cancer_dataset()

    # Step 2: EDA (for report/PPT visuals)
    run_eda(csv_path)

    # Step 3: Load and preprocess data
    X, y = load_data(csv_path)
    preprocessor = build_preprocessor(X)

    # Step 4: Train & evaluate GBM
    metrics = train_and_evaluate(X, y, preprocessor)

    print("\n✅ Training complete.")
    print("📊 Final Test Metrics:")
    for k, v in metrics.items():
        print(f"{k.capitalize()}: {v:.4f}")


if __name__ == "__main__":
    main()
