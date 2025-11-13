"""
Preprocessing utilities — load dataset, build preprocessing pipeline
"""

from sklearn.datasets import load_breast_cancer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import pandas as pd
import numpy as np
from pathlib import Path


def download_breast_cancer_dataset():
    """Download and save the Breast Cancer dataset to data/raw/"""
    data = load_breast_cancer(as_frame=True)
    df = data.frame
    df.rename(columns={"target": "diagnosis"}, inplace=True)

    raw_dir = Path("data/raw")
    raw_dir.mkdir(parents=True, exist_ok=True)

    csv_path = raw_dir / "breast_cancer.csv"
    df.to_csv(csv_path, index=False)
    print(f"✅ Dataset saved to {csv_path.resolve()}")
    return csv_path


def load_data(csv_path):
    """Load CSV and split into features and target"""
    df = pd.read_csv(csv_path)
    X = df.drop(columns=["diagnosis"])
    y = df["diagnosis"]
    return X, y


def build_preprocessor(X):
    """Create ColumnTransformer pipeline for numeric/categorical preprocessing"""
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    if categorical_cols:
        categorical_transformer = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse=False))
        ])
        preprocessor = ColumnTransformer([
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols)
        ])
    else:
        preprocessor = ColumnTransformer([
            ("num", numeric_transformer, numeric_cols)
        ])

    return preprocessor
