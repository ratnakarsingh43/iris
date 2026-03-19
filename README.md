# 🌸 Iris Flower Classification

A complete end-to-end machine learning pipeline on the classic [Iris dataset](https://scikit-learn.org/stable/auto_examples/datasets/plot_iris_dataset.html), covering EDA, preprocessing, multi-model training, and evaluation.

## 📊 Project Overview

The Iris dataset contains 150 samples of iris flowers across 3 species — *setosa*, *versicolor*, and *virginica* — with 4 features each: sepal length, sepal width, petal length, and petal width.

**Goal:** Train and compare multiple classifiers to predict the species from the measurements.

---

## 📁 Project Structure

```
iris-classification/
├── notebook/
|   ├──iris.ipynb   # Main notebook (full pipeline)
├── requirements.txt            # Python dependencies
├── images/                     # Auto-generated plots
│   ├── class_distribution.png
│   ├── feature_distributions.png
│   ├── boxplots.png
│   ├── correlation_heatmap.png
│   ├── pairplot.png
│   ├── model_comparison.png
│   ├── confusion_matrix.png
│   └── feature_importance.png
└── README.md
```

---

## 🔬 Pipeline

| Step | Description |
|------|-------------|
| **1. Data Loading** | Load via `sklearn.datasets`, convert to DataFrame |
| **2. EDA** | Distributions, boxplots, correlation heatmap, pairplot |
| **3. Preprocessing** | 80/20 stratified split + StandardScaler |
| **4. Model Training** | 5 classifiers with 5-fold cross-validation |
| **5. Evaluation** | Test accuracy, classification report, confusion matrix |
| **6. Feature Importance** | Random Forest feature importances |

---

## 🤖 Models Compared

- Logistic Regression
- Decision Tree
- Random Forest
- Support Vector Machine (SVM)
- K-Nearest Neighbors (KNN)

---

## 🚀 Getting Started

### 1. Clone the repo

```bash
git clone https://github.com/ratnakarsingh43/iris.git
cd iris
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the notebook

```bash
jupyter notebook iris.ipynb
```

> No external data download needed — the Iris dataset is built into `scikit-learn`.

---

## 📈 Sample Results

All five models achieve **96–100% test accuracy** on this dataset. Petal length and petal width are the most discriminative features (as confirmed by Random Forest importances).
SVM returned greatest accuracy at 96.67%

---

## 🛠 Tech Stack

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange?logo=scikit-learn)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter)
![Pandas](https://img.shields.io/badge/Pandas-2.0+-150458?logo=pandas)
![Seaborn](https://img.shields.io/badge/Seaborn-0.12+-4C72B0)

---

## 📄 License

MIT
