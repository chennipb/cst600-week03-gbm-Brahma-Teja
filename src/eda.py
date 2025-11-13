"""
Exploratory Data Analysis helpers
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


def run_eda(csv_path):
    """Perform focused EDA and save simple visuals"""
    df = pd.read_csv(csv_path)
    figures_dir = Path("figures")
    figures_dir.mkdir(parents=True, exist_ok=True)

    print("\n📊 EDA Summary:")
    print(df.info())
    print("\nClass Distribution:")
    print(df["diagnosis"].value_counts())

    # Histogram of a few features
    df.iloc[:, :5].hist(figsize=(10, 6))
    plt.suptitle("Feature Distributions (first 5 features)")
    plt.tight_layout()
    plt.savefig(figures_dir / "histograms.png", dpi=200)
    plt.show()
    plt.close()

    # Correlation heatmap
    corr = df.corr(numeric_only=True)
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, cmap="coolwarm", center=0)
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(figures_dir / "correlation_heatmap.png", dpi=200)
    plt.show()
    plt.close()

    print("✅ EDA visuals saved to figures/")
