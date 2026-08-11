# Telco Customer Churn Predictor

Predicts the probability that a telecom customer will churn, from the
[IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
dataset (7,043 customers, 26.5% churn rate).

**Live app:** _add link after deploying_

## Results

Logistic regression, evaluated once on a held-out 20% test set (1,409 customers):

| metric | value |
|---|---|
| ROC-AUC | 0.839 |
| Churn recall | 0.72 |
| Churn precision | 0.53 |
| Churn F1 | 0.61 |
| Decision threshold | 0.321 |

Majority-class baseline accuracy is 73.5%, so accuracy is not a useful metric here.

<!-- TODO: write up the following sections yourself -->

## Why logistic regression

<!-- TODO: you compared LR / RandomForest / XGBoost with 5-fold CV and got
     0.8448 +/- 0.0121, 0.8439 +/- 0.0102, 0.8432 +/- 0.0103.
     Paired t-tests: all |t| < 0.7, need 2.78 for significance.
     Explain the tie, and why you shipped the simplest model. -->

## Why threshold 0.321 instead of 0.5

<!-- TODO: at 0.5 recall was 0.55 (missing 170 of 374 churners).
     Explain the precision/recall trade and the business reasoning:
     a missed churner costs lifetime value, a false positive costs a discount. -->

## Key findings from EDA

<!-- TODO: contract type (42.7% / 11.3% / 2.8%), tenure decline
     (52.9% in first 6 months -> 9.5% after 48), fiber optic at 41.9%.
     Include the confounding analysis: raw fiber-vs-DSL odds ratio 3.08x
     drops to ~2.5x when contract is held fixed. -->

## Known limitations

<!-- TODO: cover at least these three:
     1. MonthlyCharges and InternetService are collinear -- MonthlyCharges
        flips from -0.13 to +1.03 depending on whether InternetService is
        in the model, so individual coefficients are not interpretable.
     2. The tenure effect is partly survivorship, not proven causation.
     3. ~28% of churners are still missed at the chosen threshold. -->

## Running locally

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Requires `models/churn_pipeline.joblib` and `models/churn_metadata.json`,
exported from the training notebook. scikit-learn is pinned to 1.6.1 to match
the version the pipeline was pickled with.

## Deploy

1. Push to GitHub (model artifacts must be committed — see `.gitignore`)
2. [share.streamlit.io](https://share.streamlit.io) → New app → point at `app.py`
