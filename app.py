import json
from pathlib import Path

import joblib
import streamlit as st
import pandas as pd

MODEL_PATH = Path("models/churn_pipeline.joblib")
META_PATH = Path("models/churn_metadata.json")


@st.cache_resource
def load_model():
    pipeline = joblib.load(MODEL_PATH)
    with open(META_PATH) as f:
        meta = json.load(f)
    return pipeline, meta


pipeline, meta = load_model()

st.title("Telco Churn Predictor")
col1, col2 = st.columns(2)
with col1:
    tenure = st.slider("Tenure (months)", 0, 72, 29)
    monthly = st.number_input("Monthly charges ($)", 18.0, 120.0, 70.35)
with col2:
    contract = st.selectbox("Contract", meta["categorical_options"]["Contract"])
    internet = st.selectbox("Internet", meta["categorical_options"]["InternetService"])
payment = st.selectbox("Payment", meta["categorical_options"]["PaymentMethod"])

if st.button("Predict", type="primary"):
    # 1. sensible default for every column the pipeline expects
    row = {col: opts[0] for col, opts in meta["categorical_options"].items()}
    row.update(meta["numeric_defaults"])

    # 2. overwrite with what the user chose
    row["tenure"] = tenure
    row["Contract"] = contract
    row["InternetService"] = internet
    row["MonthlyCharges"] = monthly
    row["PaymentMethod"] = payment

    # 3. enforce column order
    input_df = pd.DataFrame([row])[meta["feature_columns"]]

    # 4. predict
    proba = pipeline.predict_proba(input_df)[0, 1]
    st.metric("Churn probability", f"{proba:.1%}")

    if proba >= meta["threshold"]:
        st.warning(f"Flagged as at-risk (threshold {meta['threshold']:.3f})")
    else:
        st.info("Not flagged")


st.divider()

with st.expander("How good is this model?"):
    st.markdown(f"""
**Held-out test set performance** (1,409 customers, evaluated once):

| metric | value |
|---|---|
| ROC-AUC | {meta['test_roc_auc']:.3f} |
| Recall (churners caught) | {meta['test_recall']:.2f} |
| Precision (flags that were right) | {meta['test_precision']:.2f} |
| F1 | {meta['test_f1']:.2f} |
| Decision threshold | {meta['threshold']:.3f} |

**What this means in practice:** the model misses about
{(1-meta['test_recall'])*100:.0f}% of customers who actually churn, and
roughly {(1-meta['test_precision'])*100:.0f}% of the customers it flags
would have stayed anyway. The threshold is set to {meta['threshold']:.3f}
rather than 0.5 deliberately — that trades precision for recall, on the
reasoning that missing a churner costs more than a wasted retention offer.

The base churn rate is {meta['base_rate']:.1%}, so always predicting
"no churn" would be {(1-meta['base_rate'])*100:.1f}% accurate while catching
nobody. Accuracy is not a useful metric here.

**Limitations:**
- `MonthlyCharges` and `InternetService` are strongly collinear. The
  MonthlyCharges coefficient flips from -0.13 to +1.03 depending on whether
  InternetService is in the model, so individual feature effects should not
  be read causally.
- The tenure effect is partly survivorship: long-tenured customers are by
  definition the ones who already didn't churn.
- Trained on a static 2018-era public dataset; not validated on live data.
""")