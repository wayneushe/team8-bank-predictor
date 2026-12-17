"""Bank Term Deposit Predictor — Team 8.

The app ONLY loads model.joblib and calls .predict()/.predict_proba().
No training occurs when the app runs or refreshes.
"""
from __future__ import annotations

from pathlib import Path
import json

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
FEATURES = [
    "age", "job", "marital", "education", "default", "balance",
    "housing", "loan", "pdays", "previous", "poutcome", "prev_contacted",
]
JOBS = ["admin.", "blue-collar", "entrepreneur", "housemaid", "management",
        "retired", "self-employed", "services", "student", "technician",
        "unemployed", "unknown"]

st.set_page_config(
    page_title="Bank Term Deposit Predictor | Team 8",
    page_icon="🏦",
    layout="wide",
)

@st.cache_resource(show_spinner="Loading saved model...")
def load_model():
    path = ROOT / "model.joblib"
    if not path.exists():
        raise FileNotFoundError("model.joblib is missing. See README for the one-time training step.")
    obj = joblib.load(path)
    if not hasattr(obj, "predict"):
        raise TypeError("Saved object must be a fitted scikit-learn pipeline with predict().")
    return obj

@st.cache_data(show_spinner=False)
def get_metrics():
    path = ROOT / "model_metrics.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

st.title("🏦 Bank Term Deposit Predictor")
st.write("Predict whether a client will subscribe to a term deposit based on "
         "customer details and previous marketing history.")
st.caption("Team 8 · UCI Bank Marketing · Educational demonstration · Binary classification")

try:
    model = load_model()
except (FileNotFoundError, TypeError, ValueError, ImportError, Exception) as e:
    st.error("The saved model could not be loaded. The app requires model.joblib, "
             "exported with the training script before deployment.")
    st.code(f"{type(e).__name__}: {e}")
    st.stop()

metrics = get_metrics()
with st.sidebar:
    st.header("About the model")
    st.write("**Algorithm:** Decision Tree (max depth 6, min 30 samples per leaf)")
    if metrics:
        st.metric("Held-out test F1 (subscriber class)", f"{metrics.get('f1_yes',0):.4f}")
        st.metric("Test recall (subscriber class)", f"{metrics.get('recall_yes',0):.1%}")
    st.caption("Predictions are estimates; they are not guarantees or financial advice.")

col_a, col_b = st.columns(2, gap="large")
with st.form("client_form"):
    with col_a:
        st.subheader("Customer details")
        age = st.number_input("Age (years)", min_value=18, max_value=100, value=40, step=1)
        job = st.selectbox("Job", JOBS, index=4)
        marital = st.selectbox("Marital status", ["married", "single", "divorced"])
        education = st.selectbox("Education", ["primary", "secondary", "tertiary", "unknown"], index=1)
        balance = st.number_input("Average annual balance (€)", min_value=-100000,
                                   max_value=1000000, value=1500, step=100)
        default = st.selectbox("Credit in default?", ["no", "yes"])
        housing = st.selectbox("Housing loan?", ["no", "yes"], index=1)
        loan = st.selectbox("Personal loan?", ["no", "yes"])
    with col_b:
        st.subheader("Previous marketing history")
        contacted = st.radio("Previously contacted in an earlier campaign?",
                             ["No", "Yes"], horizontal=True)
        if contacted == "No":
            st.caption("Previous contact: none recorded (pdays = -1).")
            pdays, previous, poutcome = -1, 0, "unknown"
        else:
            pdays = st.number_input("Days since previous contact", min_value=0,
                                    max_value=1500, value=90, step=1)
            previous = st.number_input("Previous campaign contacts", min_value=1,
                                       max_value=1000, value=2, step=1)
            poutcome = st.selectbox("Previous campaign outcome",
                                    ["failure", "other", "success", "unknown"], index=0)
        st.info("Only features available before the current campaign are used. "
                "Current call duration and contact count are excluded.")
        st.write("**Prediction target:** term deposit subscription (Yes / No)")
    clicked = st.form_submit_button("🔎 Predict subscription", type="primary", use_container_width=True)

if clicked:
    row = pd.DataFrame([{  # must match the exact original feature schema
        "age": int(age),
        "job": job,
        "marital": marital,
        "education": education,
        "default": default,
        "balance": int(balance),
        "housing": housing,
        "loan": loan,
        "pdays": int(pdays),
        "previous": int(previous),
        "poutcome": poutcome,
        "prev_contacted": int(pdays != -1),
    }], columns=FEATURES)
    try:
        prediction = int(model.predict(row)[0])
        if prediction == 1:
            st.success("**Prediction: YES — The customer is predicted to subscribe.**")
        else:
            st.warning("**Prediction: NO — The customer is predicted not to subscribe.**")
        if hasattr(model, "predict_proba"):
            yes_p = float(model.predict_proba(row)[0, 1])
            st.progress(min(max(yes_p, 0.0), 1.0), text=f"Model's uncalibrated Yes score: {yes_p:.1%}")
            st.caption("This is a model score, not a calibrated real-world probability.")
        with st.expander("Input details used by the model"):
            st.dataframe(row.T.rename(columns={0: "Value"}), use_container_width=True)
    except Exception as e:
        st.error(f"Prediction failed: {type(e).__name__}: {e}")

with st.expander("How this model was trained"):
    st.markdown("""
    - **Data:** 45,211 customers from the UCI Bank Marketing dataset.
    - **Target:** `y` = term deposit subscription (`yes` or `no`).
    - **Features:** 12 pre-contact columns (including an engineered `prev_contacted`).
    - **Training:** stratified 80/20 split, `random_state=42`.
    - **Preprocessing:** `StandardScaler` + `OneHotEncoder` inside a scikit-learn `Pipeline`.
    - **Model:** `DecisionTreeClassifier(max_depth=6, min_samples_leaf=30, class_weight="balanced", random_state=42)`.
    - **Important:** the app loads `model.joblib`; it does not train when you click Predict.
    """)
