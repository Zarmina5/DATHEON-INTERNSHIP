#  California House Price Prediction: OLS vs Ridge vs Lasso

Predicting **median house values** in California using linear regression models, feature engineering, multicollinearity analysis and residual error analysis.

Built as part of the **Datheon Machine Learning Internship (Task 2)**.

---

##  Problem Statement

Predict `median_house_value` using the California Housing dataset. The project:

- Imputes missing values
- Engineers interaction features
- Handles multicollinearity
- Compares **OLS**, **Ridge (L2)** and **Lasso (L1)** regression using **RMSE, MAE and R²**

---

##  Dataset

- **Source:** [California Housing dataset (housing.csv)](https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv)
- **Size:** 20,640 rows, 10 columns
- **Target:** `median_house_value`
- **Missing values:** 207 in `total_bedrooms`
- **Categorical column:** `ocean_proximity`

---

##  Methodology

1. **Load data** and inspect shape, data types and missing values
2. **Impute** the 207 missing `total_bedrooms` values with the median
3. **Correlation analysis:** `median_income` has the strongest link with the target (correlation 0.69); heatmaps were plotted before and after feature engineering
4. **Feature engineering** (6 new features)
   - `rooms_per_household`
   - `bedrooms_per_room`
   - `population_per_household`
   - `income_x_rooms` (interaction)
   - `income_x_age` (interaction)
   - `lat_x_lon` (interaction)
5. **Multicollinearity check** using VIF (Variance Inflation Factor). Several features had very high VIF (for example `lat_x_lon`, `latitude`, `longitude`, `total_bedrooms`, `households`). All features were kept, and **Ridge and Lasso regularization** were used to control the effect of correlated features
6. **Preprocessing:** StandardScaler for numeric columns, One-Hot Encoding for `ocean_proximity` (19 model features in total)
7. **Train/test split:** 80% train (16,512 rows) and 20% test (4,128 rows)
8. **Modeling**
   - OLS (`LinearRegression`)
   - Ridge (L2), tuned with `GridSearchCV`
   - Lasso (L1), tuned with `GridSearchCV`
9. **Evaluation** using RMSE, MAE and R² on train, test and cross-validation
10. **Residual analysis:** predicted vs actual plots and residual distribution curves

---

##  Results

### Test Set

| Model | RMSE | MAE | R² |
|-------|------|-----|----|
| OLS | 68,528 | 49,164 | 0.642 |
| Ridge (L2) | 68,530 | 49,166 | 0.642 |
| Lasso (L1) | 68,711 | 49,341 | 0.640 |

### Train vs Test

| Model | Train RMSE | Test RMSE | Train R² | Test R² |
|-------|-----------|-----------|----------|---------|
| OLS | 67,132 | 68,528 | 0.663 | 0.642 |
| Ridge (L2) | 67,132 | 68,530 | 0.663 | 0.642 |
| Lasso (L1) | 67,254 | 68,711 | 0.662 | 0.640 |

### Cross-Validation

| Model | CV RMSE | CV MAE | CV R² |
|-------|---------|--------|-------|
| OLS | 72,188 | 52,979 | 0.578 |
| Ridge (L2) | 72,181 | 52,969 | 0.579 |
| Lasso (L1) | 72,223 | 52,887 | 0.578 |

**Best alpha:** Ridge = 0.01, Lasso = 0.01
**Best model by test RMSE:** OLS (RMSE = 68,528, MAE = 49,164, R² = 0.642)

---

##  Key Findings

- **All three models perform almost the same** (test R² between 0.640 and 0.642). With about 20,000 rows and only 19 features, regularization gives very little extra accuracy.
- **No overfitting:** train and test scores are close (R² 0.663 vs 0.642).
- **Best alpha was very small (0.01)** for both Ridge and Lasso, so very little shrinkage was needed. Lasso did not remove any feature (0 of 19 coefficients set to zero).
- **Regularization made coefficients more stable.** Correlated features such as `latitude`, `longitude` and `lat_x_lon` had very large OLS coefficients (for example `lat_x_lon` = 729,023). Ridge reduced them slightly, and Lasso reduced them much more (`lat_x_lon` = 202,756).
- **`median_income` is the strongest predictor** of house value.
- **Limit of linear models:** an R² of about 0.64 means linear regression explains about 64% of the variation in house prices. Location and price have a non-linear relationship that these models cannot fully capture.

---

##  Tools & Libraries

- Python
- Pandas, NumPy
- Matplotlib, Seaborn
- Scikit-Learn (`LinearRegression`, `Ridge`, `Lasso`, `GridSearchCV`, `Pipeline`, `ColumnTransformer`)

---

##  How to Run

1. Clone this repository
   ```bash
   git clone https://github.com/Zarmina5/california-housing-price-prediction.git
   ```
2. Install the requirements
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn scipy jupyter
   ```
3. Put `housing.csv` in the same folder as the notebook
4. Open and run `task2_california_housing_ols_ridge_lasso.ipynb`

You can also open the notebook in **Google Colab** and upload `housing.csv` when asked.

---


---

##  Possible Improvements

- Log-transform the target to reduce skewed residuals
- Remove the capped house values (500,001) before training
- Add polynomial features
- Try Random Forest or Gradient Boosting to capture non-linear patterns

---
## 👩‍💻 Author

**Zarmina**
BS Computer Science, University of Malakand


---

*Submitted for the Datheon ML Internship.*
