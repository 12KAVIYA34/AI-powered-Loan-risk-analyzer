import streamlit as st
import requests
import pandas as pd
import matplotlib.pyplot as plt

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="Loan AI System", layout="wide")

st.title("🏦 AI Loan Risk Intelligence System")

# =========================
# 🔹 TABS (Clean UI)
# =========================
tab1, tab2, tab3 = st.tabs(["🔍 Single Prediction", "📂 Bulk Upload", "📊 Dashboard"])

# =========================
# 🔍 TAB 1: SINGLE PREDICTION
# =========================
with tab1:

    st.subheader("Enter Applicant Details")

    col1, col2, col3 = st.columns(3)

    with col1:
        income = st.number_input("Income", value=50000)
        age = st.number_input("Age", value=30)

    with col2:
        loan = st.number_input("Loan Amount", value=20000)
        employment = st.number_input("Employment Years", value=5)

    with col3:
        credit = st.number_input("Credit Score", value=700)
        existing_loans = st.number_input("Existing Loans", value=1)

    payload = {
        "income": income,
        "loan": loan,
        "credit": credit,
        "age": age,
        "employment": employment,
        "existing_loans": existing_loans
    }

    colA, colB = st.columns(2)

    # 🔹 Analyze Button
    with colA:
        if st.button("Analyze Loan", key="analyze_btn"):
            try:
                res = requests.post(f"{API_URL}/predict", json=payload)
                result = res.json()

                if "error" in result:
                    st.error(result["error"])
                else:
                    if result["prediction"] == 1:
                        st.success(f"✅ Loan Approved (Confidence: {result['confidence']:.2f})")
                    else:
                        st.error(f"❌ Loan Rejected (Risk: {1 - result['confidence']:.2f})")

                    # 🧠 AI Explanation
                    st.subheader("🧠 AI Financial Advisor")
                    st.write(result.get("ai_explanation", "No AI explanation available"))

            except:
                st.error("⚠️ Backend not running. Start FastAPI first.")

    # 🔹 Explain Button
with colB:
    if st.button("Explain Prediction", key="explain_btn"):
        try:
            res = requests.post(f"{API_URL}/explain", json=payload)

            # 🔍 DEBUG INFO (VERY IMPORTANT)
            st.write("Status Code:", res.status_code)
            st.write("Response:", res.text)

            if res.status_code != 200:
                st.error(f"API Error: {res.text}")
            else:
                result = res.json()

                if "error" in result:
                    st.error(result["error"])
                else:
                    st.subheader("📊 Feature Impact (SHAP Values)")
                    st.write(result["shap_values"])

        except Exception as e:
            st.error(f"REAL ERROR: {e}")


# =========================
# 📂 TAB 2: BULK UPLOAD
# =========================
with tab2:

    st.subheader("Upload CSV for Bulk Prediction")

    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

    if uploaded_file:

        df = pd.read_csv(uploaded_file)

        results = []

        if st.button("Run Bulk Prediction", key="bulk_btn"):

            try:
                for _, row in df.iterrows():
                    payload = {
                        "income": row["Income"],
                        "loan": row["LoanAmount"],
                        "credit": row["CreditScore"],
                        "age": row["Age"],
                        "employment": row["EmploymentYears"],
                        "existing_loans": row["ExistingLoans"]
                    }

                    res = requests.post(f"{API_URL}/predict", json=payload)
                    results.append(res.json()["prediction"])

                df["Prediction"] = results

                st.write(df)

                # Download button
                csv = df.to_csv(index=False).encode('utf-8')
                st.download_button("Download Results", csv, "predictions.csv", "text/csv")

            except:
                st.error("⚠️ Backend not running or CSV format incorrect.")


# =========================
# 📊 TAB 3: DASHBOARD
# =========================
with tab3:

    st.subheader("Analytics Dashboard")

    try:
        df = pd.read_csv("data/loan_data.csv")

        col1, col2 = st.columns(2)

        # Income distribution
        with col1:
            fig1, ax1 = plt.subplots()
            ax1.hist(df["Income"], bins=10)
            ax1.set_title("Income Distribution")
            st.pyplot(fig1)

        # Loan vs Income
        with col2:
            fig2, ax2 = plt.subplots()
            ax2.scatter(df["Income"], df["LoanAmount"])
            ax2.set_xlabel("Income")
            ax2.set_ylabel("Loan Amount")
            ax2.set_title("Income vs Loan")
            st.pyplot(fig2)

    except:
        st.warning("Dataset not found for visualization.")