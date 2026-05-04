# 🚑 Softtec 2026 ML Competition – High-Cost Patient Prediction

## 📌 Overview

This project was developed for the **Softtec 2026 Machine Learning Competition (FAST NUCES Lahore)**.

The objective is to predict whether a healthcare member will incur **high medical costs (> $30,000)** in the **next calendar year**, using historical administrative healthcare data.

The dataset consists of **multi-table longitudinal records**, including claims (CPT, DRG, ICD), utilization patterns, and demographic information.

---

## 🎯 Problem Definition

**Task:** Binary Classification  

- **Positive Class (High Cost):**  
  `HighCostLabel = 1` if `NEXT_YEAR_COST > 30,000`

- **Negative Class (Low Cost):**  
  `HighCostLabel = 0` if `NEXT_YEAR_COST ≤ 30,000`

### Label Construction
- `NEXT_YEAR_COST`: Total healthcare cost in year **Y+1**
- Labels are derived from this value using the $30k threshold

---

## ⏱️ Prediction Unit (Temporal Setup)

Predictions are made at the **member-year level**, using only:

- `MONTH = -1` → yearly aggregated record  
- `MONTH = 12` → year-end snapshot  

⚠️ Other months are excluded to maintain correct alignment with next-year labels.

---

## 🚫 Leakage Prevention

- Only **historical data available before prediction year** is used  
- Future-dependent variables are excluded  
- Consistent filtering ensures **one-to-one mapping between features and labels**

---

## 📊 Evaluation Metrics

| Metric | Description |
|--------|------------|
| **F1 Score (Primary)** | Balance of precision & recall (minority class focus) |
| Recall | Ability to identify true high-cost members |
| Precision | Accuracy of high-cost predictions |
| ROC-AUC | Overall ranking performance |
| PR-AUC | Performance on imbalanced data |

> ✅ Final ranking is based on **F1 Score (positive class)**

---

## 🗂️ Data Description

| Dataset | Granularity |
|--------|------------|
| `main_df` | Member × time (YEAR, MONTH, cost, utilization) |
| `cpt_df` | Procedure-level events |
| `drg_df` | Claim-level DRG records |
| `icd_df` | Diagnosis-level events |
| `dob_df` | Member-level demographics |

---

## 🔀 Train / Test Split

- **Training:** All years except **2024**
- **Testing:** Year **2024** (held-out for final evaluation)

⚠️ Test set is treated as **fully unseen (no tuning)**

---

## 🧠 Feature Engineering

### 1. Medical Code Aggregation
- Total and unique counts of CPT / DRG / ICD codes  
- Top frequent code indicators  
- Diversity ratios  

### 2. Cost & Utilization Features
- Total cost, visits, admissions  
- Inpatient / ED / Pharmacy cost ratios  
- Cost per visit  
- Cost per code  

### 3. Interaction Features
- Cost × utilization interactions  
- Utilization intensity signals  

### 4. Demographics
- Age (computed dynamically)  
- Age groups  
- Senior flag (≥65)  
- Gender encoding  

---

## 🤖 Model Approach

### Models Used
- **LightGBM**
- **XGBoost**

### Why Gradient Boosting?
- Strong performance on **tabular healthcare data**
- Handles **missing values and heterogeneous features**
- Captures **non-linear relationships**

### Ensemble Strategy
- **Soft voting (probability averaging)**  
- Improves robustness and generalization  

---

## ⚖️ Handling Class Imbalance

- Positive class ≈ **11%**
- Used:
  - `scale_pos_weight`
  - Threshold tuning

---

## 🎚️ Threshold Optimization

Thresholds were tuned to improve recall (key requirement):

| Threshold | F1 Score | Recall | Precision |
|-----------|----------|--------|-----------|
| 0.35      | 0.563    | **0.825** | 0.428 |
| 0.40      | 0.588    | 0.786  | 0.469 |
| 0.45      | 0.601    | 0.747  | 0.503 |
| 0.50      | 0.613    | 0.707  | 0.541 |
| 0.52      | 0.615    | 0.690  | 0.554 |
| 0.55      | 0.616    | 0.661  | 0.576 |

### ✅ Final Threshold: **0.35**
- Maximizes recall  
- Aligns with healthcare objective (identify high-risk patients)

---

## 🧪 Validation Strategy

- **Stratified 80/20 split**
- Preserves class imbalance
- Evaluated using F1 (positive class)

---

## 🧾 Test Pipeline

Same preprocessing applied to test data:

1. Filter relevant rows (`MONTH = -1, 12`)  
2. Aggregate CPT / DRG / ICD data  
3. Generate features  
4. Align columns with training set  
5. Predict using ensemble  
6. Apply threshold  
7. Generate submission  

---

## 📤 Submission Format

```csv
Member_Key,HighCostLabel
1264623,0
1015819,0
1012111,1
