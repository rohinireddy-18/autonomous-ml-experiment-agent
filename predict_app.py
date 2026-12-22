
import streamlit as st
import pandas as pd
import joblib
import sqlite3
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "best_model.pkl"
DB_PATH = PROJECT_ROOT / "prediction_history.db"

# Initialize SQLite database
def initialize_db():
    conn = sqlite3.connect(DB_PATH)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            gender TEXT,
            tenure INTEGER,
            monthly_charges REAL,
            churn_probability REAL,
            prediction TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    conn.commit()
    conn.close()

initialize_db()

# Streamlit configuration
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="centered"
)

st.title("Customer Churn Prediction")
st.write("Enter customer details to predict whether they may leave the company.")

# Load model
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()

st.subheader("Customer Information")

# Customer inputs
gender = st.selectbox("Gender", ["Male", "Female"])
senior = st.selectbox("Senior Citizen", [0, 1])
partner = st.selectbox("Partner", ["Yes", "No"])
dependents = st.selectbox("Dependents", ["Yes", "No"])
tenure = st.number_input("Tenure (months)", 0, 72, 12)

phone = st.selectbox("Phone Service", ["Yes", "No"])

multiple = st.selectbox(
    "Multiple Lines",
    ["No", "Yes", "No phone service"]
)

internet = st.selectbox(
    "Internet Service",
    ["DSL", "Fiber optic", "No"]
)

online_security = st.selectbox(
    "Online Security",
    ["Yes", "No", "No internet service"]
)

online_backup = st.selectbox(
    "Online Backup",
    ["Yes", "No", "No internet service"]
)

device = st.selectbox(
    "Device Protection",
    ["Yes", "No", "No internet service"]
)

tech = st.selectbox(
    "Tech Support",
    ["Yes", "No", "No internet service"]
)

tv = st.selectbox(
    "Streaming TV",
    ["Yes", "No", "No internet service"]
)

movies = st.selectbox(
    "Streaming Movies",
    ["Yes", "No", "No internet service"]
)

contract = st.selectbox(
    "Contract",
    ["Month-to-month", "One year", "Two year"]
)

paperless = st.selectbox("Paperless Billing", ["Yes", "No"])

payment = st.selectbox(
    "Payment Method",
    [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ]
)

monthly = st.number_input(
    "Monthly Charges",
    min_value=0.0,
    value=70.0
)

total = st.number_input(
    "Total Charges",
    min_value=0.0,
    value=840.0
)

# Prediction button
if st.button("Predict Churn", type="primary"):

    customer = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": multiple,
        "InternetService": internet,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device,
        "TechSupport": tech,
        "StreamingTV": tv,
        "StreamingMovies": movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly,
        "TotalCharges": total
    }])

    # Predict churn probability
    probability = model.predict_proba(customer)[0][1]
    threshold = 0.31

    prediction = "CHURN" if probability >= threshold else "STAY"

    # Save prediction permanently in SQLite
    conn = sqlite3.connect(DB_PATH)

    conn.execute(
        """
        INSERT INTO predictions
        (gender, tenure, monthly_charges, churn_probability, prediction)
        VALUES (?, ?, ?, ?, ?)
        """,
        (
            gender,
            tenure,
            monthly,
            round(probability * 100, 2),
            prediction
        )
    )

    conn.commit()
    conn.close()

    # Display prediction result
    st.subheader("Prediction Result")
    st.metric("Churn Probability", f"{probability:.2%}")

    if prediction == "CHURN":
        st.error("⚠️ This customer is predicted to CHURN.")
    else:
        st.success("✅ This customer is predicted to STAY.")

# Permanent Prediction History
st.divider()
st.subheader("Prediction History")

st.subheader("Churn Analytics Dashboard")

conn = sqlite3.connect(DB_PATH)

history_df = pd.read_sql_query(
    "SELECT * FROM predictions ORDER BY id DESC",
    conn
)

conn.close()

if not history_df.empty:

    # Calculate dashboard metrics
    total_predictions = len(history_df)
    churn_count = (history_df["prediction"] == "CHURN").sum()
    stay_count = (history_df["prediction"] == "STAY").sum()
    avg_probability = history_df["churn_probability"].mean()

    # Display summary cards
    col1, col2 = st.columns(2)

    col1.metric("Total Predictions", total_predictions)
    col2.metric("Average Churn Probability", f"{avg_probability:.2f}%")

    col3, col4 = st.columns(2)

    col3.metric("Customers Likely to Churn", int(churn_count))
    col4.metric("Customers Likely to Stay", int(stay_count))

    # Churn distribution chart
    st.subheader("Churn Distribution")

    chart_data = pd.DataFrame({
        "Prediction": ["CHURN", "STAY"],
        "Customers": [churn_count, stay_count]
    })

    st.bar_chart(
        chart_data.set_index("Prediction")
    )

    # Prediction history table
    st.subheader("Prediction History")
    st.dataframe(history_df, use_container_width=True)

    # CSV download
    csv = history_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Prediction History",
        data=csv,
        file_name="churn_prediction_history.csv",
        mime="text/csv"
    )

else:
    st.info("No prediction history available yet.")
