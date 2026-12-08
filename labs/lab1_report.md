# Lab 1 Report – Customer Churn Prediction Baseline

**Notebook:** `labs/session1_lab1_solution.ipynb` (fully executed)

## Data
- Synthetic telecom dataset: 2,000 customers, 7 features, binary target `churn`.
- Missing values (about 2.5 %): `monthly_charges` 51, `internet_service` 55, `payment_method` 58.
- **Class imbalance:** 1,625 non-churners (81.25 %) vs 375 churners (18.75 %), about 4.3 : 1.
- Split: 80/20, `random_state=42`, stratified. Churn rate is 18.75 % in both the train set (1,600 rows) and the test set (400 rows).

## Model
`Pipeline(ColumnTransformer → LogisticRegression(max_iter=1000))`
- Numeric features: median imputation + `StandardScaler`.
- Categorical features: most-frequent imputation + `OneHotEncoder(handle_unknown="ignore")`.

## Test-set metrics (threshold 0.5)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Dummy (always "no churn") | 0.8125 | 0.000 | 0.000 | 0.000 | 0.500 |
| **Logistic Regression (baseline)** | **0.8025** | **0.300** | **0.040** | **0.071** | **0.767** |
| LogReg, `class_weight="balanced"` (for reference) | 0.6675 | 0.335 | 0.787 | 0.470 | 0.769 |

Baseline confusion matrix: TN = 318, FP = 7, FN = 72, TP = 3. The model finds only 3 of the 75 churners.

**Why accuracy alone is misleading:** the baseline's accuracy (0.80) is *below* the trivial model that never predicts churn (0.8125). Its ROC-AUC (0.77) shows that the scores do rank churners above non-churners. But at the 0.5 threshold it misses 96 % of churners. Accuracy is dominated by the majority class and treats a missed churner and a wasted offer as the same error. So for churn we must report recall, precision, F1 and ROC-AUC, and set the threshold (or class weights) based on business costs. With class re-weighting, recall rises to 0.79.

## Answers to the questions
1. **Numeric vs categorical.** Numeric: `age`, `tenure_months`, `monthly_charges`. Categorical: `contract`, `internet_service`, `payment_method`, `paperless_billing`.
2. **Split before fitting preprocessing.** Imputers, scalers and encoders learn statistics from the data (medians, means and standard deviations, category lists). If we fit them on the full data, test-set information leaks into training. The evaluation then looks better than it should. Splitting first and fitting the pipeline only on training data keeps the test set truly unseen.
3. **`handle_unknown="ignore"`.** A category not seen during fitting (for example a new payment method in production) is encoded as all zeros instead of raising an error. The pipeline keeps working, and that feature simply adds nothing for that row.
4. **Low recall vs low precision in a churn campaign.**
   - **Low recall:** many real churners are not flagged and never contacted, so they leave. This loses revenue and customer lifetime value, and is usually the most expensive error.
   - **Low precision:** many flagged customers would have stayed anyway. The retention budget (discounts, call-centre time) is wasted, margin is given away, customers may be annoyed by contacts they did not need, and trust in the model drops.
   - The right trade-off depends on the cost of a retention action compared with the value of a saved customer.
