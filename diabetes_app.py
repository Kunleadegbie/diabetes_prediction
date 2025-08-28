# app.py
import os
import pickle
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="Diabetes Prediction", page_icon="🩺", layout="centered")

# ---------- Model loader ----------
@st.cache_resource
def load_model():
    """
    Loads a pre-trained model from model.pkl if available.
    Falls back to a placeholder RandomForest fitted on a toy sample.
    """
    if os.path.exists("model.pkl"):
        with open("model.pkl", "rb") as f:
            model = pickle.load(f)
    else:
        # Placeholder so the app is immediately runnable
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        # Toy fit: columns [Age, BMI, BloodPressure, GlucoseLevel]
        X = np.array([
            [45, 25, 120, 140],
            [30, 22, 110, 90],
            [60, 31, 150, 180],
            [50, 28, 130, 160]
        ])
        y = np.array([1, 0, 1, 1])
        model.fit(X, y)
    return model

model = load_model()

REQUIRED_COLUMNS = ["Age", "BMI", "BloodPressure", "GlucoseLevel"]

# ---------- UI ----------
st.title("🩺 Diabetes Prediction")
st.markdown(
    "Enter patient metrics below or upload a CSV for batch scoring. "
    "The model predicts **Diabetes** vs **No Diabetes**."
)

with st.sidebar:
    st.header("Single Prediction Inputs")
    age = st.number_input("Age (years)", min_value=0, max_value=120, value=45, step=1)
    bmi = st.number_input("BMI (kg/m²)", min_value=10.0, max_value=70.0, value=25.0, step=0.1)
    blood_pressure = st.number_input("Blood Pressure (mmHg)", min_value=60.0, max_value=220.0, value=120.0, step=1.0)
    glucose_level = st.number_input("Glucose Level (mg/dL)", min_value=50.0, max_value=400.0, value=140.0, step=1.0)
    predict_single = st.button("Predict (Single)")

col1, col2 = st.columns(2)
with col1:
    uploaded = st.file_uploader("Upload CSV for Batch Prediction", type=["csv"])
    st.caption("Expected columns: `Age, BMI, BloodPressure, GlucoseLevel`")

with col2:
    # Excel-friendly in-memory CSV for sample download
    sample = pd.DataFrame(
        [
            {"Age": 45, "BMI": 25.0, "BloodPressure": 120.0, "GlucoseLevel": 140.0},
            {"Age": 30, "BMI": 22.0, "BloodPressure": 110.0, "GlucoseLevel": 90.0},
        ]
    )
    sample_csv_bytes = sample.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "Download Sample CSV",
        sample_csv_bytes,
        file_name="sample_input.csv",
        mime="text/csv"
    )

st.divider()

# ---------- Helpers ----------
def predict_df(df: pd.DataFrame):
    df = df[REQUIRED_COLUMNS]
    pred = model.predict(df)
    proba = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(df)[:, 1]  # probability of class "1"
    return pred, proba

# ---------- Single prediction ----------
if predict_single:
    input_df = pd.DataFrame(
        [[age, bmi, blood_pressure, glucose_level]],
        columns=REQUIRED_COLUMNS
    )
    pred, proba = predict_df(input_df)
    label = "Diabetes" if pred[0] == 1 else "No Diabetes"
    if label == "Diabetes":
        st.error(f"Prediction: **{label}**")
    else:
        st.success(f"Prediction: **{label}**")
    if proba is not None:
        st.caption(f"Estimated probability of Diabetes: **{proba[0]:.2%}**")
    with st.expander("View input data"):
        st.dataframe(input_df, use_container_width=True)

# ---------- Batch prediction ----------
if uploaded is not None:
    try:
        df_in = pd.read_csv(uploaded)
        missing = [c for c in REQUIRED_COLUMNS if c not in df_in.columns]
        if missing:
            st.warning(f"Missing required columns: {missing}")
        else:
            pred, proba = predict_df(df_in.copy())
            out = df_in.copy()
            out["Prediction"] = np.where(pred == 1, "Diabetes", "No Diabetes")
            if proba is not None:
                out["Diabetes_Prob"] = proba.round(4)
            st.subheader("Batch Results")
            st.dataframe(out, use_container_width=True)

            # Excel-friendly encoding for download
            out_csv = out.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                "Download Results CSV",
                out_csv,
                file_name="predictions.csv",
                mime="text/csv"
            )
    except Exception as e:
        st.error(f"Could not process file: {e}")

st.info(
    "This tool is for educational purposes only and demonstrates how AI can be used "
    "to predict health outcomes based on sample data."
)

# ---------- Footer (centered, subtle grey) ----------
st.markdown(
    """
    <style>
      .cc-footer {
        text-align: center;
        color: #6b7280; /* subtle grey */
        font-size: 0.95rem;
        margin-top: 2rem;
      }
    </style>
    <hr>
    <div class="cc-footer">
      Powered by <b>Chumcred Academy</b>
    </div>
    """,
    unsafe_allow_html=True
)

