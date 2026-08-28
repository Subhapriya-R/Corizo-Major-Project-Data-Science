# Corizo Major Project - Data Science
## Semiconductor Manufacturing Process: Pass/Fail Yield Prediction Using Machine Learning

---

## Project Overview

This is a complete end-to-end Data Science & Machine Learning Capstone Project that predicts whether a semiconductor production entity will **PASS** or **FAIL** the final quality test, based on hundreds of in-process sensor signal measurements.

---

## Dataset

- **Source**: SECOM Semiconductor Manufacturing Dataset (UCI Machine Learning Repository)
- **Rows**: 1567 observations
- **Columns**: 592 (590 signal features + Pass/Fail target + Timestamp)
- **Target**: -1 = PASS, 1 = FAIL
- **Class Imbalance**: 93.4% PASS, 6.6% FAIL (ratio 14:1)

---

## Project Structure

```
├── Capstone_Project_2_Semiconductor_Yield_Prediction.ipynb  ← Main notebook
├── signal-data.csv                                           ← Dataset
├── semiconductor_yield_prediction_model.pkl                  ← Saved model
├── feature_scaler.pkl                                        ← Saved scaler
├── selected_features.pkl                                     ← Saved features
├── project_results.txt                                       ← Results summary
├── target_distribution.png                                   ← Class distribution
├── missing_value_analysis.png                               ← Missing value charts
├── histograms_top_features.png                              ← Feature histograms
├── bivariate_boxplots.png                                   ← PASS vs FAIL boxplots
├── correlation_heatmap.png                                  ← Correlation heatmap
├── mutual_information_scores.png                            ← Feature importance (MI)
├── confusion_matrices.png                                   ← All model CMs
├── roc_curves.png                                           ← ROC curves comparison
├── precision_recall_curves.png                              ← PR curves
├── rf_feature_importance.png                               ← RF feature importance
├── pca_explained_variance.png                              ← PCA analysis
└── final_confusion_matrix.png                              ← Final model CM
```

---

## Key Results

| Property | Value |
|---|---|
| Dataset rows | 1567 |
| Original features | 592 |
| Features after selection | 50 |
| PASS samples | 1463 (93.4%) |
| FAIL samples | 104 (6.6%) |
| Imbalance ratio | 14.07 : 1 |

### Model Comparison

| Model | Test Accuracy | Recall (FAIL) | F1 (FAIL) | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.7643 | 0.5238 | 0.2292 | 0.6449 |
| Random Forest | 0.9268 | 0.0476 | 0.0800 | 0.7959 |
| SVM | 0.8949 | 0.1429 | 0.1538 | 0.6637 |
| Gradient Boosting | 0.9045 | 0.0952 | 0.1176 | 0.7769 |
| Naive Bayes | 0.4045 | **0.8571** | 0.1614 | 0.6665 |

### Top 10 Important Signal Features

| Signal | Importance |
|---|---|
| Signal_34 | 0.0673 |
| Signal_60 | 0.0640 |
| Signal_206 | 0.0407 |
| Signal_511 | 0.0352 |
| Signal_527 | 0.0294 |
| Signal_127 | 0.0280 |
| Signal_125 | 0.0259 |
| Signal_40 | 0.0257 |
| Signal_126 | 0.0244 |
| Signal_123 | 0.0243 |

---

## Technologies Used

- Python 3.11
- pandas, numpy, scipy
- matplotlib, seaborn
- scikit-learn
- imbalanced-learn (SMOTE)
- joblib

---

## How to Run

```bash
# Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn scipy joblib jupyter

# Launch Jupyter
jupyter notebook

# Open and run:
# Capstone_Project_2_Semiconductor_Yield_Prediction.ipynb
```

---

## Author

**Subhapriya R**
Corizo Data Science Internship – Capstone Project 2
