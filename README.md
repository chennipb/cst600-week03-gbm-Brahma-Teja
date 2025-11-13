# CST600 Week 3 — Disease Diagnosis with Gradient Boosting (GBM)

**Author:** Brahma Teja  
**Repository:** `cst600-week03-gbm-Brahma Teja`  
**Environment:** Python 3.13, Visual Studio Code, GitHub

---

## 🎯 Objective

This project builds a **disease diagnosis classifier** using **Gradient Boosting Machines (GBM)** with `scikit-learn`.  
It demonstrates:
- Dataset loading and exploratory data analysis (EDA)
- Preprocessing via pipelines
- GBM model training with justified hyperparameters
- Evaluation with key metrics and ROC-AUC
- Interpretation through feature importances
- Responsible and reproducible modeling practices

---

## 🧩 Dataset

**Source:**  
- `sklearn.datasets.load_breast_cancer()` (built-in, no external data required)

**Description:**  
The dataset contains 569 instances with 30 numeric features derived from digitized images of fine needle aspirates of breast masses.  
The target variable (`diagnosis`) represents:
- `0` — Malignant  
- `1` — Benign  

The dataset is automatically downloaded and saved as:

data/raw/breast_cancer.csv


---

## 📁 Folder Structure



cst600-week03-gbm-Brahma Teja/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── src/
│ ├── main.py # Entry point: runs the pipeline end-to-end
│ ├── preprocessing.py # Data loading and preprocessing pipeline
│ ├── model_gbm.py # GBM model training, CV, evaluation
│ └── eda.py # Exploratory Data Analysis helpers
│
├── data/
│ ├── raw/ # Contains breast_cancer.csv
│ └── processed/ # Preprocessed training/testing data
│
├── figures/ # All saved plots (EDA, ROC, CM, features)
│
└── models/ # Trained model (gbm_model.pkl)


---

## ⚙️ Setup Instructions

### 1️⃣ Clone and Create Virtual Environment
```bash
git clone <your-repo-url>
cd cst600-week03-gbm-Brahma\ Teja
python -m venv .venv
.venv\Scripts\activate   # (Windows)

2️⃣ Install Dependencies
pip install -r requirements.txt

3️⃣ Run the Main Script
python src/main.py

🧠 Workflow Overview
Step	Description	File
1️⃣ Dataset Download	Loads and saves breast cancer dataset	preprocessing.py
2️⃣ EDA	Generates summary, histograms, correlation heatmap	eda.py
3️⃣ Preprocessing	Builds scikit-learn ColumnTransformer	preprocessing.py
4️⃣ Model Training	Trains Gradient Boosting Classifier	model_gbm.py
5️⃣ Evaluation	Reports metrics, ROC, confusion matrix	model_gbm.py
6️⃣ Interpretation	Saves feature importances	model_gbm.py

📊 Results
✅ Test Set Metrics
Metric	Score
Accuracy	0.9561
Precision	0.9467
Recall	0.9861
F1-score	0.9660
ROC-AUC	0.9874

🧮 5-Fold Cross-Validation (ROC-AUC)
Mean ROC-AUC (CV): 0.9906 ± 0.0051

🔍 Top 10 Most Important Features
Feature	Importance
worst perimeter	0.379
worst concave points	0.292
worst radius	0.098
worst area	0.057
mean concave points	0.053
mean texture	0.029
worst texture	0.017
area error	0.015
concavity error	0.010
texture error	0.008

🩺 Responsible Modeling Notes

Used non-sensitive and publicly available medical imaging data.

Ensured reproducibility with fixed random states and stratified splits.

Verified class balance and evaluated metrics beyond accuracy (ROC-AUC, precision/recall).

Avoided unnecessary scaling — tree-based GBM handles raw numeric features.

Saved all processed data, plots, and models for transparency and auditability.

📈 Outputs Generated
Folder	Content
data/raw/	Original dataset CSV
data/processed/	Train/test processed CSVs
figures/	Histograms, heatmap, ROC curve, confusion matrix
models/	Trained Gradient Boosting model (gbm_model.pkl)