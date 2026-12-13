# Task 3: Predictive Customer Churn Classifier

Machine learning internship project (Datheon). This notebook predicts which telecom customers are likely to leave (churn) using **Random Forest** and **XGBoost**, and handles the class imbalance with **SMOTE**.

**Notebook:** `churn_classification.ipynb`

---

## 1. Problem Statement

Telecom companies lose money when customers leave. If we can predict who is likely to churn, the company can contact them early with offers.

This is a **binary classification** problem:
- `1` = customer churned (left)
- `0` = customer stayed

**Goal:** Train ensemble models and reach a **ROC-AUC above 80%**.

---

## 2. Dataset

- **Name:** Telco Customer Churn (IBM sample dataset)
- **Size:** about 7,000 customers, 21 columns
- **Target:** `Churn` (Yes / No)
- **Features include:** tenure, contract type, internet service, payment method, monthly charges, total charges, and more

**Class imbalance:** only about 26% of customers churned, so the classes are not equal. This is why we use SMOTE.

The notebook loads the data from a public link. If the link fails, place `Telco-Customer-Churn.csv` in the same folder as the notebook.

---

## 3. Approach

| Step | What was done |
|------|---------------|
| 1. Load data | Read the CSV with pandas |
| 2. Clean data | Converted `TotalCharges` to numbers, filled 11 blank values with the median, dropped `customerID`, mapped `Churn` to 0/1 |
| 3. Split data | 80% train, 20% test, using `stratify=y` so both parts keep the same churn ratio |
| 4. Encode features | `OneHotEncoder` on all text columns |
| 5. Balance classes | `SMOTE` on **training data only** (inside the pipeline) |
| 6. Train models | Random Forest (300 trees) and XGBoost (300 trees, learning rate 0.05, max depth 4) |
| 7. Cross-validation | 5-fold stratified CV using ROC-AUC |
| 8. Evaluate | ROC-AUC, classification report, confusion matrix on the unseen test set |
| 9. Explain | ROC curves and top 10 feature importances |
| 10. Predict | Churn probability for a new example customer |

### Avoiding data leakage

SMOTE and encoding are placed **inside an `imblearn` Pipeline**. This means they are fitted only on the training part of each fold. The test set is never used to create synthetic samples, so the test scores are honest.

---

## 4. Results

| Model | Cross-validation ROC-AUC | Test ROC-AUC |
|-------|--------------------------|--------------|
| Random Forest | 0.8185 |          0.8204 |
| XGBoost       | 0.8443 |           0.843 |

Both models are above the required **0.80** target. XGBoost performs slightly better. The cross-validation and test scores are close, which shows the models are stable and not just lucky on one split.

### Output charts (inside the notebook)
- ROC curve comparing both models
- Confusion matrix for each model
- Top 10 feature importance bar chart for each model

---

## 5. Key Findings

The most important features for predicting churn are usually:
- **Contract type:** month-to-month customers leave much more often
- **Tenure:** new customers churn more than long-time customers
- **Charges:** monthly and total charges
- **Internet service type:** for example fiber optic

---

## 6. Technologies Used

- Python 3
- pandas, NumPy
- scikit-learn
- XGBoost
- imbalanced-learn (SMOTE)
- Matplotlib

---

## 7. How to Run

**Option A: Google Colab (recommended)**
1. Open `churn_classification.ipynb` in Google Colab.
2. Click **Runtime > Run all**.

**Option B: Locally**
```bash
pip install pandas numpy scikit-learn xgboost imbalanced-learn matplotlib jupyter
jupyter notebook churn_classification.ipynb
```

---

## 8. What I Learned

- How to handle **imbalanced data** with SMOTE
- Why SMOTE must be applied only to training data
- How Random Forest and XGBoost work as ensemble models
- How to read **ROC curves**, **confusion matrices** and **feature importance**
- How cross-validation checks that a model is stable

---

## Author

**Zarmina**
BS Computer Science, University of Malakand
