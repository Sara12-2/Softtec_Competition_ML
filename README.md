# 🏥 High-Cost Patient Prediction — Softtec 2026 ML Competition

Predicting which health-plan members will become **high-cost patients (>$30,000 in medical costs)** next year, using historical claims, diagnosis, procedure, and demographic data.

Built for the **Softtec 2026 ML Competition** hosted at **FAST NUCES, Lahore Campus**.

---

## 📌 Problem Statement

Healthcare payers need to identify members who are likely to incur high medical costs *before* those costs happen — so care management teams can intervene early with proactive outreach and reduce downstream spending.

**Task:** Binary classification — predict `HighCostLabel` (1 = will cost more than **$30,000** next year, 0 = otherwise) for each health plan member.

**Why it's hard:** Only **11.18%** of members in the training data are high-cost — a significant class imbalance that makes recall (catching the actually-expensive members) much harder than raw accuracy.

---

## 📊 Dataset

The competition data is split across 5 linked tables, joined on `Member_Key`:

| File | Description |
|---|---|
| `main_df` | Core member record — costs, visit counts, admissions, HCC risk scores, `NEXT_YEAR_COST` (training target source) |
| `drg_df` | Diagnosis Related Group codes per claim |
| `cpt_df` | CPT procedure codes per claim |
| `icd_df` | ICD diagnosis codes per claim |
| `dob_df` | Member date of birth and gender |

**Training set:** 109,562 samples (after filtering) · **Test set:** 12,387 samples

Only records from `MONTH = -1` or `MONTH = 12` are kept — these snapshots were found to be the strongest predictors of next-year cost.

---

## 🧠 Approach

### 1. Target Construction
```python
HighCostLabel = 1 if NEXT_YEAR_COST > $30,000 else 0
```

### 2. Feature Engineering (336 final features)

**Medical code aggregation** — for DRG, CPT, and ICD codes per member:
- Total code count & count of unique codes
- Presence flags for the top 5 most frequent codes in each category

**Cost ratios** — inpatient / ED / pharmacy spend as a share of total cost (smoothed with `+1` to avoid divide-by-zero)

**Code diversity** — `unique codes / total codes` per category, since a wider variety of diagnoses/procedures tends to signal more complex (and costlier) patients

**Risk & efficiency features:**
- Combined Member + Plan HCC (Hierarchical Condition Category) risk score
- Cost per visit, cost per medical code
- Interaction terms: `Cost × Unique Codes`, `Visits × HCC Score`

**Demographics:**
- Age computed from date of birth (as of Jan 1, 2024)
- 5-bin age groups (child / young adult / middle-age / senior / elderly) + `Is_Senior` flag
- Gender one-hot flags (`Is_Male`, `Is_Female`)

### 3. Data Cleaning
- Dropped identifier/leakage columns (`Member_Key`, `NEXT_YEAR_COST`, `Payers_key`, etc.)
- Numeric nulls filled with column median
- Categorical columns label-encoded

### 4. Models — Ensemble of Gradient-Boosted Trees

Two models trained independently, then **averaged (soft-voting ensemble)**:

| Model | Key Hyperparameters |
|---|---|
| **LightGBM** | 800 trees · lr 0.05 · max_depth 8 · num_leaves 31 · subsample/colsample 0.8 · L1/L2 reg 0.1 |
| **XGBoost** | 800 trees · lr 0.05 · max_depth 8 · subsample/colsample 0.8 · L1/L2 reg 0.1 |

Both models use `scale_pos_weight` (ratio of negative to positive class) to counter the 11% class imbalance instead of naive resampling.

```python
ensemble_proba = (lgb_model.predict_proba(X_val)[:, 1] + xgb_model.predict_proba(X_val)[:, 1]) / 2
```

### 5. Threshold Optimization

Rather than using the default 0.5 cutoff, thresholds `[0.35, 0.40, 0.45, 0.50, 0.52, 0.55]` were swept on the validation set to find the best trade-off between precision and recall — prioritizing **recall**, since missing a genuinely high-cost patient is more costly to a care-management program than a false alarm.

---

## 📈 Results

| Metric | Score |
|---|---|
| **Validation Recall** | **0.8245** |
| **Validation F1 Score** | 0.5634 |
| **Optimal Threshold** | 0.35 |
| **Features Used** | 336 |
| **Test Predictions** | 626 high-cost (5.05%) / 11,761 low-cost (94.95%) |

The low threshold (0.35) was chosen deliberately to **maximize recall** — catching over 82% of true high-cost members — which matters more for a care-intervention use case than optimizing pure F1.

---

## 🗂️ Project Structure

```
├── Softtec_Competition_.ipynb   # Full pipeline: load → engineer → train → predict
├── submission.csv               # Final competition submission
└── README.md
```

---

## ⚙️ Pipeline Walkthrough

The notebook runs end-to-end in 6 stages:

1. **Load data** — 5 train CSVs (main, DRG, CPT, ICD, DOB)
2. **Filter & label** — keep valid months, build binary `HighCostLabel`
3. **Aggregate medical codes** — per-member counts, uniques, and top-5 code flags for DRG/CPT/ICD
4. **Merge & engineer features** — join all tables, compute cost ratios, diversity scores, HCC risk, age groups
5. **Train & ensemble** — LightGBM + XGBoost, threshold sweep on validation set
6. **Predict on test set** — identical feature pipeline applied to test data, ensemble prediction, `submission.csv` generated

---

## 🛠️ Tech Stack

- **Python 3.12**
- **Pandas / NumPy** — data wrangling & feature engineering
- **LightGBM** & **XGBoost** — gradient-boosted tree ensemble
- **Scikit-learn** — train/test split, metrics, label encoding
- Developed and run on **Kaggle Notebooks**

---

## 🚀 Running It Yourself

1. Download the competition data from the Softtec 2026 Kaggle competition page
2. Place the `train/` and `test/` folders as expected by the notebook paths (or update the paths at the top of each loading cell)
3. Install dependencies:
   ```bash
   pip install numpy pandas scikit-learn lightgbm xgboost joblib
   ```
4. Run `Softtec_Competition_.ipynb` top to bottom — it will produce `submission.csv` ready for upload

---

## 👩‍💻 Author

**Sara Manzoor**
Project Lead, Softtec 2026 ML Competition Team — FAST NUCES, Lahore Campus

- GitHub: [Sara12-2](https://github.com/Sara12-2)
- Kaggle: [sara765](https://www.kaggle.com/sara765)
- LinkedIn: [sara-manzoor-3a8a56365](https://www.linkedin.com/in/sara-manzoor-3a8a56365/)
