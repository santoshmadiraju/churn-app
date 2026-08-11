# Telco Customer Churn Predictor

Predicts the probability that a telecom customer will churn, from the
[IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
dataset (7,043 customers, 26.5% churn rate).

**Live app:** https://churn-app-8ssmtfdvytcm32hkpappd7.streamlit.app/

**Analysis:** [`notebooks/01_churn_analysis.ipynb`](notebooks/01_churn_analysis.ipynb)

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

## Why logistic regression

I compared three model families with 5-fold cross-validation on the training set:

| model | CV ROC-AUC |
|---|---|
| Logistic regression | 0.8448 ± 0.0121 |
| Random forest | 0.8439 ± 0.0102 |
| XGBoost | 0.8432 ± 0.0103 |

The spread between best and worst is 0.0016, against a fold-to-fold standard
deviation of ~0.011. Since all three ran on identical folds I compared them
paired, which cancels the shared fold difficulty: every pairwise t-statistic
came out below 0.7 against a threshold of 2.78 (df=4). The models are
statistically indistinguishable.

The fold-by-fold pattern makes this clearer — fold 2 was the worst for all three
models and folds 4 and 5 the best for all three. The variation tracks which data
was held out, not which algorithm ran.

Boosting usually wins on tabular data, so it's worth saying why it didn't here.
Trees earn their advantage on interactions and nonlinearity, and this problem has
little of either: the churn log-odds decline almost linearly with tenure, and the
main drivers combine additively. That is exactly the functional form logistic
regression assumes, so the extra flexibility had nothing to exploit and only added
variance.

Given a tie, I shipped the simplest model. It gives interpretable coefficients I
can validate against EDA, an 8 KB artifact, probabilities calibrated directly by
log loss, and two hyperparameters instead of ten.

## Why threshold 0.321 instead of 0.5

At the default 0.5 cutoff the model scores 0.80 accuracy but only **0.55 recall** —
it misses 170 of 374 churners. For a system whose purpose is triggering retention
offers, letting 45% of at-risk customers leave unflagged defeats the point.

The model isn't the problem. ROC-AUC of 0.839 says the ranking is good; the failure
is where the cut falls. With a 26.5% base rate, few customers ever exceed 50%
predicted probability, so a threshold calibrated for balanced data flags almost
nobody.

| threshold | accuracy | recall | churners caught |
|---|---|---|---|
| 0.5 | 0.80 | 0.55 | 204 / 374 |
| 0.321 | 0.76 | 0.72 | ~269 / 374 |

Four points of accuracy bought 65 more churners caught. The reasoning is asymmetric
cost: a false negative loses a customer's lifetime value, while a false positive
costs one unnecessary discount. If a lost customer is worth more than about 1.9×
a wasted offer, the trade is clearly correct.

The threshold itself was chosen from cross-validated out-of-fold predictions on the
training set, not from the test set. Tuning it on test and then reporting that score
would have been leakage — worth roughly 0.01 of optimistic F1 in this case.

Two details worth noting. First, `class_weight="balanced"` and threshold tuning are
the same operation: weighting by ratio w shifts fitted log-odds by log(w), which is
equivalent to thresholding the unweighted model at 1/(1+w), which equals the base
rate. I preferred the explicit threshold because it's tunable per business context
without refitting. Second, F1 is nearly flat between thresholds of 0.2 and 0.4 — the
optimum is a plateau, not a peak — so across that range the cost ratio should decide,
not the metric.

## Key findings from EDA

**Contract type dominates.** Month-to-month customers churn at 42.7%, one-year at
11.3%, two-year at 2.8% — a 15× difference, or an odds ratio of 25.6. A long
contract is a commitment device that makes leaving costly.

**Tenure declines monotonically.** 52.9% of customers churn within the first six
months, falling to 9.5% after four years. The log-odds decline close to linearly,
which is an early sign a linear model will fit well.

**Fiber optic churns more than DSL** — 41.9% vs 19.0%, odds ratio 3.08 — despite
being the premium product. I checked whether this was confounding, since fiber
customers are disproportionately month-to-month (68.7% vs DSL's 50.5%):

| contract held fixed | DSL | Fiber | odds ratio |
|---|---|---|---|
| Month-to-month | 32.2% | 54.6% | 2.53× |
| One year | 9.3% | 19.3% | 2.33× |
| Two year | 1.9% | 7.2% | 4.00× |
| *(uncontrolled)* | *19.0%* | *41.9%* | *3.08×* |

Confounding inflated the raw figure but doesn't explain it away — the effect survives
within every contract tier. Price is the likely mechanism: fiber averages $91.50/month
against DSL's $58.10.

**Electronic check payment predicts churn** (+0.30 log-odds). Automatic payment
methods create passive retention; customers writing checks confront the bill monthly.

The model's fitted coefficients corroborated this analysis. The fiber coefficient came
out at 2.83× against the 2.53× I'd computed by hand holding contract fixed. The
contract coefficient shrank from the univariate 25.6× to 4.31×, which is the model
correctly separating contract's own effect from the tenure it was bundled with.

## Data cleaning decisions

**`TotalCharges` had 11 disguised missing values** stored as whitespace strings, so
`isna()` reported zero nulls. Every one of the 11 has `tenure = 0` — they are new
customers who haven't completed a billing cycle, so the value is structurally absent
rather than lost. I filled with 0. Median imputation would have claimed a brand-new
customer had accumulated ~$1,400 of history and broken the
`TotalCharges ≈ MonthlyCharges × tenure` relationship the rest of the data obeys.

**I then dropped `TotalCharges` entirely.** It correlates at r = 0.9996 with
`MonthlyCharges × tenure` (R² = 0.9991), so it carries essentially no independent
information while destabilising coefficients.

**I tried and rejected a feature built from its residual.** The hypothesis was that a
customer whose bill recently increased would be more likely to leave. Both the raw
residual and a scale-free ratio version turned out to be tenure proxies — the
magnitude of a cumulative quantity is bounded by how long it has accumulated, so
near-zero drift means "new customer", not "never changed plan". Details in the
notebook.

**I collapsed the `"No internet service"` level** in six service columns. Its churn
rate (7.4%) is identical to `InternetService == "No"` because they describe the same
1,526 customers — keeping the level would have produced seven exactly-collinear dummy
columns.

## Known limitations

- **`MonthlyCharges` and `InternetService` are collinear**, and their individual
  coefficients are not interpretable. Refitting without `InternetService` flips the
  `MonthlyCharges` coefficient from −0.13 to +1.03 — sign reversed, magnitude 8×.
  Neither value is wrong; they answer different conditional questions. This is why
  the app states the limitation instead of displaying a feature-importance chart.
- **The tenure effect is partly survivorship.** Long-tenured customers are by
  definition those who already didn't churn, so the high-tenure buckets are a filtered
  population. Tenure is an excellent predictor; "keeping someone 12 months makes them
  loyal" does not follow.
- **~28% of churners are still missed** at the chosen threshold, and ~47% of flagged
  customers would have stayed. The threshold can be moved if the real cost ratio
  differs from my assumption.
- **Static 2018-era public dataset**, not validated against live data, and no
  monitoring for drift.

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

## Project structure

```
churn-app/
├── app.py                          # Streamlit app
├── models/
│   ├── churn_pipeline.joblib       # preprocessing + model in one Pipeline
│   └── churn_metadata.json         # threshold, metrics, column schema
├── notebooks/
│   └── 01_churn_analysis.ipynb     # EDA, modelling, evaluation
└── requirements.txt
```

The saved artifact is a full sklearn `Pipeline`, so preprocessing travels with the
model — a raw customer row goes in and a probability comes out, with no risk of the
app encoding differently than training did. The decision threshold is stored in
metadata because sklearn doesn't persist it: `predict()` would silently apply 0.5.

## Deploy

1. Push to GitHub (model artifacts must be committed — see `.gitignore`)
2. [share.streamlit.io](https://share.streamlit.io) → New app → point at `app.py`
3. Under **Advanced settings**, set Python to **3.12** — scikit-learn 1.6.1 has no
   wheels for 3.14, and the dependency install fails silently on the default runtime.
