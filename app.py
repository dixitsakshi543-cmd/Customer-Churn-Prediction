import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(page_title="Customer Churn Prediction", page_icon="📉", layout="wide")

# ------------------------------ Styling ------------------------------
st.markdown("""
<style>
.hero {
    background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 50%, #ec4899 100%);
    padding: 32px 36px; border-radius: 18px; color: white; margin-bottom: 24px;
    box-shadow: 0 10px 30px rgba(79,70,229,0.35);
}
.hero h1 { margin: 0; font-size: 2.2rem; color: white; }
.hero p  { margin: 6px 0 0 0; font-size: 1.05rem; opacity: 0.92; color: white; }
.section-title {
    font-size: 1.15rem; font-weight: 700; color: #4f46e5;
    border-left: 5px solid #7c3aed; padding-left: 10px; margin: 8px 0 14px 0;
}
.result-card {
    padding: 28px; border-radius: 16px; text-align: center; color: white;
    box-shadow: 0 8px 24px rgba(0,0,0,0.18); margin-top: 10px;
}
.churn   { background: linear-gradient(135deg, #ef4444, #b91c1c); }
.stay    { background: linear-gradient(135deg, #10b981, #047857); }
.result-card h2 { margin: 0; font-size: 1.8rem; color: white; }
.result-card p  { margin: 8px 0 0 0; font-size: 1.05rem; color: white; }
div.stButton > button {
    background: linear-gradient(135deg, #4f46e5, #7c3aed); color: white;
    border: none; border-radius: 12px; padding: 14px 0; font-size: 1.1rem;
    font-weight: 700; width: 100%; transition: 0.2s;
}
div.stButton > button:hover { transform: translateY(-2px); box-shadow: 0 6px 18px rgba(124,58,237,0.45); color: white; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
    <h1>📉 Customer Churn Prediction</h1>
    <p>Enter customer details to estimate the likelihood of churn and take action early.</p>
</div>
""", unsafe_allow_html=True)

# ------------------------------ Load files ------------------------------
BASE_DIR = Path(__file__).resolve().parent


@st.cache_resource
def load_files():
    try:
        model = joblib.load(BASE_DIR / "Customer_Churn_model.pkl")
        scaler = joblib.load(BASE_DIR / "Customer_Churn_scaler.pkl")
        columns = list(joblib.load(BASE_DIR / "Customer_Churn_columns.pkl"))
        return model, scaler, columns
    except Exception as e:
        st.error(f"Unable to load model files: {e}")
        st.stop()


model, scaler, columns = load_files()

# One-hot groups (e.g. "Contract_One year") vs plain numeric columns
groups, numeric = {}, []
for col in columns:
    if "_" in col:
        prefix, value = col.split("_", 1)
        groups.setdefault(prefix, []).append((value, col))
    else:
        numeric.append(col)

# Category dropped by get_dummies(drop_first=True) = first alphabetically
BASELINE = {
    "gender": "Female", "Partner": "No", "Dependents": "No", "PhoneService": "No",
    "MultipleLines": "No", "InternetService": "DSL", "OnlineSecurity": "No",
    "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No",
    "StreamingTV": "No", "StreamingMovies": "No", "Contract": "Month-to-month",
    "PaperlessBilling": "No", "PaymentMethod": "Bank transfer (automatic)",
}
LABELS = {
    "gender": "Gender", "Partner": "Has Partner", "Dependents": "Has Dependents",
    "PhoneService": "Phone Service", "MultipleLines": "Multiple Lines",
    "InternetService": "Internet Service", "OnlineSecurity": "Online Security",
    "OnlineBackup": "Online Backup", "DeviceProtection": "Device Protection",
    "TechSupport": "Tech Support", "StreamingTV": "Streaming TV",
    "StreamingMovies": "Streaming Movies", "Contract": "Contract Type",
    "PaperlessBilling": "Paperless Billing", "PaymentMethod": "Payment Method",
}

row = {c: 0.0 for c in columns}


def category_input(prefix):
    """Render a selectbox for a one-hot group and fill the row."""
    if prefix not in groups:
        return
    items = groups[prefix]
    values = [v for v, _ in items]
    base = BASELINE.get(prefix, "(baseline)")
    choice = st.selectbox(LABELS.get(prefix, prefix), [base] + values, key=prefix)
    for v, col in items:
        row[col] = 1.0 if choice == v else 0.0


# ------------------------------ Sidebar ------------------------------
with st.sidebar:
    st.markdown("## ℹ️ About")
    st.write("This app uses a trained machine learning model to predict whether "
             "a telecom customer is likely to leave.")
    st.markdown("### 🎯 Risk levels")
    st.markdown("🟢 **Low** — below 30%  \n🟠 **Medium** — 30% to 60%  \n🔴 **High** — above 60%")
    st.markdown("---")
    st.caption("Fill in all three tabs, then click **Predict**.")

# ------------------------------ Inputs ------------------------------
tab1, tab2, tab3 = st.tabs(["👤 Customer Profile", "📡 Services", "💳 Account & Billing"])

with tab1:
    st.markdown('<div class="section-title">Customer Profile</div>', unsafe_allow_html=True)
    a, b = st.columns(2)
    with a:
        category_input("gender")
        category_input("Partner")
    with b:
        if "SeniorCitizen" in columns:
            senior = st.selectbox("Senior Citizen", ["No", "Yes"])
            row["SeniorCitizen"] = 1.0 if senior == "Yes" else 0.0
        category_input("Dependents")

with tab2:
    st.markdown('<div class="section-title">Subscribed Services</div>', unsafe_allow_html=True)
    a, b, c = st.columns(3)
    with a:
        category_input("PhoneService")
        category_input("MultipleLines")
        category_input("InternetService")
    with b:
        category_input("OnlineSecurity")
        category_input("OnlineBackup")
        category_input("DeviceProtection")
    with c:
        category_input("TechSupport")
        category_input("StreamingTV")
        category_input("StreamingMovies")

with tab3:
    st.markdown('<div class="section-title">Account & Billing</div>', unsafe_allow_html=True)
    a, b = st.columns(2)
    with a:
        if "tenure" in columns:
            row["tenure"] = float(st.slider("Tenure (months)", 0, 72, 12))
        category_input("Contract")
        category_input("PaperlessBilling")
    with b:
        if "MonthlyCharges" in columns:
            row["MonthlyCharges"] = st.number_input("Monthly Charges ($)", 0.0, 500.0, 70.0, step=1.0)
        if "TotalCharges" in columns:
            row["TotalCharges"] = st.number_input("Total Charges ($)", 0.0, 20000.0, 840.0, step=10.0)
        category_input("PaymentMethod")

# Any other numeric columns not handled above
for col in numeric:
    if col not in ("SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"):
        row[col] = st.number_input(col, value=0.0)

st.markdown("<br>", unsafe_allow_html=True)
_, mid, _ = st.columns([1, 2, 1])
with mid:
    predict = st.button("🔮 Predict Churn")

# ------------------------------ Prediction ------------------------------
if predict:
    df = pd.DataFrame([row], columns=columns)

    try:
        if hasattr(scaler, "feature_names_in_"):
            cols_to_scale = list(scaler.feature_names_in_)
        elif scaler.n_features_in_ == len(columns):
            cols_to_scale = columns
        else:
            cols_to_scale = numeric
        df[cols_to_scale] = scaler.transform(df[cols_to_scale])
    except Exception as e:
        st.error(f"Scaling failed: {e}")
        st.stop()

    pred = int(model.predict(df)[0])
    prob = float(model.predict_proba(df)[0][1]) if hasattr(model, "predict_proba") else float(pred)

    if prob < 0.30:
        risk = "🟢 Low Risk"
    elif prob < 0.60:
        risk = "🟠 Medium Risk"
    else:
        risk = "🔴 High Risk"

    if pred == 1:
        st.markdown(f"""
        <div class="result-card churn">
            <h2>⚠️ Customer is likely to CHURN</h2>
            <p>Churn probability: <b>{prob:.1%}</b> &nbsp;|&nbsp; {risk}</p>
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="result-card stay">
            <h2>✅ Customer is likely to STAY</h2>
            <p>Churn probability: <b>{prob:.1%}</b> &nbsp;|&nbsp; {risk}</p>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    m1, m2, m3 = st.columns(3)
    m1.metric("Churn Probability", f"{prob:.1%}")
    m2.metric("Retention Probability", f"{1 - prob:.1%}")
    m3.metric("Risk Level", risk.split(" ", 1)[1])
    st.progress(min(max(prob, 0.0), 1.0))

    if pred == 1:
        st.info("💡 **Suggested actions:** offer a discount or loyalty plan, move the customer to a "
                "longer-term contract, or have the retention team reach out.")
