import os
import pandas as pd
import requests
import streamlit as st

API = os.getenv("API_URL", "http://localhost:8080")
st.set_page_config(page_title="Churn Prediction", page_icon="📉", layout="wide")
st.title("📉 Customer Churn Prediction")
tab1, tab2 = st.tabs(["Predict", "Monitoring"])
YN, YNI = ["Yes", "No"], ["Yes", "No", "No internet service"]

with tab1:
    a, b, c = st.columns(3)
    with a:
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior = st.selectbox("Senior citizen", [0, 1])
        partner = st.selectbox("Partner", YN)
        dependents = st.selectbox("Dependents", YN)
        tenure = st.slider("Tenure (months)", 0, 72, 12)
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless = st.selectbox("Paperless billing", YN)
        payment = st.selectbox("Payment method", ["Electronic check", "Mailed check",
                                                  "Bank transfer (automatic)", "Credit card (automatic)"])
    with b:
        phone = st.selectbox("Phone service", YN)
        lines = st.selectbox("Multiple lines", ["No", "Yes", "No phone service"])
        internet = st.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
        sec = st.selectbox("Online security", YNI)
        backup = st.selectbox("Online backup", YNI)
        protect = st.selectbox("Device protection", YNI)
    with c:
        tech = st.selectbox("Tech support", YNI)
        tv = st.selectbox("Streaming TV", YNI)
        movies = st.selectbox("Streaming movies", YNI)
        monthly = st.number_input("Monthly charges", 0.0, 200.0, 70.0)
        total = st.number_input("Total charges", 0.0, 10000.0, float(round(70.0 * tenure, 2)))

    if st.button("Predict churn risk", type="primary"):
        payload = dict(gender=gender, SeniorCitizen=senior, Partner=partner, Dependents=dependents,
                       tenure=tenure, PhoneService=phone, MultipleLines=lines, InternetService=internet,
                       OnlineSecurity=sec, OnlineBackup=backup, DeviceProtection=protect,
                       TechSupport=tech, StreamingTV=tv, StreamingMovies=movies, Contract=contract,
                       PaperlessBilling=paperless, PaymentMethod=payment,
                       MonthlyCharges=monthly, TotalCharges=total)
        try:
            r = requests.post(f"{API}/predict", json=payload, timeout=30)
            r.raise_for_status()
            res = r.json()
            k1, k2 = st.columns(2)
            k1.metric("Churn probability", f"{res['churn_probability']:.1%}")
            k2.metric("Risk", res["churn_risk"].upper())
            st.subheader("Top reasons")
            st.dataframe(pd.DataFrame(res["top_reasons"]), hide_index=True)
            st.caption("Positive impact pushes toward churn, negative toward staying. "
                       f"Prediction id: {res['id']}")
        except Exception as e:
            st.error(f"API error: {e}")

with tab2:
    st.caption("Compares recent live traffic against the training data.")
    if st.button("Refresh drift report"):
        try:
            d = requests.get(f"{API}/drift", timeout=60).json()
            if d.get("status") != "ok":
                st.info(f"Not enough data yet: {d.get('n_predictions')} / {d.get('needed')} predictions.")
            else:
                dd, pdft, perf = d["data_drift"], d["prediction_drift"], d["performance"]
                m1, m2, m3 = st.columns(3)
                m1.metric("Predictions analysed", d["n_predictions"])
                m2.metric("Data drift", "DETECTED" if dd["dataset_drift"] else "No",
                          f"{dd['drifted_features']} features drifted", delta_color="off")
                m3.metric("Prediction drift (PSI)", pdft["psi"], pdft["status"].upper(), delta_color="off")
                df = pd.DataFrame(dd["features"])
                st.bar_chart(df.set_index("feature")["psi"])
                st.caption("PSI < 0.1 stable · 0.1–0.2 warning · > 0.2 drift")
                st.dataframe(df, hide_index=True)
                st.subheader("Model performance (needs feedback labels)")
                st.json(perf)
        except Exception as e:
            st.error(f"API error: {e}")
