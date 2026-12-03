# ui/streamlit_app.py
import os
import requests
import streamlit as st

# Defaults to localhost for local dev; overridden by Docker Compose in Step 5
API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(
    page_title="Risk Scoring Sandbox",
    page_icon="📊",
    layout="centered",
)

st.title("Real-Time Risk Scoring Sandbox")
st.caption("Decoupled Streamlit frontend communicating with FastAPI inference microservice.")

# 1. Check backend health status on page load
try:
    health_resp = requests.get(f"{API_URL}/health", timeout=2)
    if health_resp.ok:
        health_data = health_resp.json()
        st.success(
            f"Connected to Inference API (`{API_URL}`) | "
            f"Model Version: **{health_data.get('model_version', 'unknown')}**"
        )
    else:
        st.warning(f"API reachable at `{API_URL}`, but returned status {health_resp.status_code}.")
except requests.exceptions.RequestException:
    st.error(
        f"Cannot reach FastAPI backend at `{API_URL}`. "
        "Ensure Uvicorn is running (`uvicorn app.main:app --port 8000`)."
    )

st.divider()

# 2. Input Form (matches PatientFeatures schema in app/schemas.py)
with st.form("scoring_form"):
    st.subheader("Applicant / Clinical Features")
    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age (years)", min_value=18, max_value=120, value=58, step=1)
        sex = st.selectbox("Sex", options=["M", "F"], index=0)
        chest_pain = st.selectbox(
            "Chest Pain Type",
            options=["ASY", "NAP", "ATA", "TA"],
            help="ASY: Asymptomatic, NAP: Non-Anginal Pain, ATA: Atypical Angina, TA: Typical Angina",
        )
        resting_bp = st.number_input("Resting Blood Pressure (mm Hg)", min_value=0, max_value=300, value=140)
        cholesterol = st.number_input(
            "Cholesterol (mg/dl)",
            min_value=0,
            max_value=700,
            value=0,
            help="Enter 0 if unavailable; pipeline imputes missingness automatically.",
        )
        fasting_bs = st.selectbox(
            "Fasting Blood Sugar > 120 mg/dl",
            options=[0, 1],
            format_func=lambda x: "1 (Yes)" if x == 1 else "0 (No)",
        )

    with col2:
        resting_ecg = st.selectbox("Resting ECG", options=["Normal", "ST", "LVH"])
        max_hr = st.number_input("Max Heart Rate", min_value=40, max_value=250, value=118)
        ex_angina = st.selectbox("Exercise-Induced Angina", options=["Y", "N"])
        oldpeak = st.number_input("Oldpeak (ST Depression)", min_value=-5.0, max_value=10.0, value=1.8, step=0.1)
        st_slope = st.selectbox("ST Slope", options=["Flat", "Up", "Down"])

    submitted = st.form_submit_button("Score Record", type="primary", use_container_width=True)

# 3. Send HTTP POST request to FastAPI on form submission
if submitted:
    payload = {
        "Age": int(age),
        "Sex": sex,
        "ChestPainType": chest_pain,
        "RestingBP": int(resting_bp),
        "Cholesterol": int(cholesterol),
        "FastingBS": int(fasting_bs),
        "RestingECG": resting_ecg,
        "MaxHR": int(max_hr),
        "ExerciseAngina": ex_angina,
        "Oldpeak": float(oldpeak),
        "ST_Slope": st_slope,
    }

    try:
        with st.spinner("Scoring via FastAPI..."):
            response = requests.post(f"{API_URL}/predict", json=payload, timeout=5)

        if response.ok:
            result = response.json()
            prob = result["probability"]
            tier = result["risk_tier"]
            pred = result["prediction"]

            st.subheader("Scoring Decision Output")
            m1, m2, m3 = st.columns(3)
            m1.metric("Predicted Risk (PD)", f"{prob:.2%}")
            m2.metric("Risk Tier", tier)
            m3.metric("Binary Decision", "Flagged (1)" if pred == 1 else "Pass (0)")

            with st.expander("Inspect Raw API JSON Response"):
                st.json(result)
        else:
            st.error(f"API rejected request (HTTP {response.status_code}):")
            st.json(response.json())

    except requests.exceptions.Timeout:
        st.error("Request timed out waiting for the FastAPI scoring service.")
    except requests.exceptions.RequestException as exc:
        st.error(f"Network error communicating with API: {exc}")