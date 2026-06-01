# ⚽ Data Mining — EA Sports FC 24 Player Classification

> **Author:** Charbaji Ayoub (Student ID: 24036)  
> **Methodology:** CRISP-DM  
> **Module:** Data Mining & Data Analysis  
> **Period:** April 1–11, 2026

---

## 📋 Project Overview

This project applies data mining techniques to the **EA Sports FC 24 Complete Player Dataset** (180,021 players, 109 columns) to automatically classify players by performance level using multiple machine learning methods.

**Goal:** Build an automatic classification system that segments football players into 4 performance categories — *Excellent*, *Good*, *Average*, and *Weak* — to assist scouts and sports analysts.

---

## 📁 Repository Structure

```
fc24-datamining/
│
├── projet_datamining_fc24.py     # Main analysis script
├── players_24.csv                # Dataset (not included — see below)
├── RAPPORT_FC24.pdf       # Full project report (French)
├── README.md
│
└── outputs/                      # Generated charts (after running script)
    ├── 01_acp_variance.png
    ├── 02_acp_projection.png
    ├── 03_acp_biplot.png
    ├── 04_afc_heatmap.png
    ├── 05_elbow_silhouette.png
    ├── 06_kmeans_projection.png
    ├── 07_cah_dendrogram.png
    ├── 08_regression_coefficients.png
    ├── 09_regression_predictions.png
    ├── 10_lda_projection.png
    ├── 11_lda_confusion_matrix.png
    ├── 12_decision_tree.png
    ├── 13_tree_feature_importance.png
    ├── 14_tree_confusion_matrix.png
    └── 15_model_comparison.png
```

---

## 📊 Dataset

**EA Sports FC 24 Complete Player Dataset**

- **Source:** [Kaggle — EA Sports FC 24 Complete Player Dataset](https://www.kaggle.com/datasets/stefanoleone992/ea-sports-fc-24-complete-player-dataset)
- 180,021 players × 109 columns

> ⚠️ The dataset file `players_24.csv` is **not included** in this repository due to its size. Download it from Kaggle and place it in the project root before running the script.

**11 features used in this analysis:**

| Variable | Description | Range |
|---|---|---|
| `age` | Player age | 16–40 |
| `overall` | Overall rating (target) | 48–99 |
| `potential` | Future potential | 48–99 |
| `value_eur` | Market value (€) | 0–500M |
| `wage_eur` | Weekly wage (€) | 0–100k |
| `pace` | Speed | 1–99 |
| `shooting` | Shooting | 1–99 |
| `passing` | Passing | 1–99 |
| `dribbling` | Dribbling | 1–99 |
| `defending` | Defending | 1–99 |
| `physic` | Physicality | 1–99 |

**Performance categories (based on `overall`):**

| Category | Overall Range |
|---|---|
| Excellent | ≥ 85 |
| Good | 76–84 |
| Average | 65–75 |
| Weak | < 65 |

---

## 🛠️ Installation

### Requirements

- Python 3.8+
- pip

### Install dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn scipy
```

Or with a requirements file:

```bash
pip install -r requirements.txt
```

<details>
<summary>requirements.txt</summary>

```
pandas
numpy
matplotlib
seaborn
scikit-learn
scipy
```

</details>

---

## ▶️ Usage

1. **Clone the repository**
   ```bash
   git clone https://github.com/YOUR_USERNAME/fc24-datamining.git
   cd fc24-datamining
   ```

2. **Download the dataset** from Kaggle and place `players_24.csv` in the project root.

3. **Run the analysis**
   ```bash
   python projet_datamining_fc24.py
   ```

4. All 15 charts will be saved as PNG files in the current directory.

---

## 🔬 Methods Applied (CRISP-DM)

### 1. PCA — Principal Component Analysis
Dimensionality reduction to identify the most influential variables.
- PC1 explains the majority of variance
- Most influential variables: pace, shooting, dribbling

### 2. CA — Correspondence Analysis (AFC)
Cross-tabulation analysis of player position vs. performance category.
- Attackers tend toward "Excellent"
- Defenders tend toward "Good"

### 3. Unsupervised Clustering
- **K-Means** (k=4 clusters, determined by Elbow + Silhouette methods)
- **Hierarchical Agglomerative Clustering (HAC)** with Ward linkage

### 4. Linear Regression
Predicts a player's `overall` rating from the other 10 variables.
- **R² (test):** ~0.91

### 5. Linear Discriminant Analysis (LDA)
Classifies players into 4 performance categories.
- **Accuracy:** ~93.7%

### 6. Decision Tree Classifier
- Max depth: 5
- **Accuracy:** 100% (on test set)
- Top features: `overall`-related attributes

---

## 📈 Results Summary

| Model | Metric | Score |
|---|---|---|
| Linear Regression | R² | ~0.91 |
| LDA | Accuracy | ~93.7% |
| Decision Tree | Accuracy | ~100% |

**Best model:** Decision Tree (highest accuracy on test set)

---

## 📄 Report

The full analysis report (`RAPPORT_FINAL_FC24.docx`) is written in French and covers all 6 CRISP-DM phases: Business Understanding, Data Understanding, Data Preparation, Modeling, Evaluation, and Deployment.

---

## 📜 License

This project was developed for academic purposes as part of a Data Mining course.
