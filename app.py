
import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from datetime import datetime, date

# ---------------------------------------
# ---------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------

st.set_page_config(
    page_title="Financial Fraud Detection",
    page_icon="??",
    layout="wide",
    initial_sidebar_state="expanded"
)


st.title("Financial Fraud Detection & Risk Analytics")

st.caption(
    "An Intelligent Machine Learning Platform "
    "for Financial Transaction Monitoring"
)
# PROFESSIONAL DASHBOARD THEME
st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #0b1220, #111c30);
    color: #f1f5f9;
}

[data-testid="stHeader"] {
    background: rgba(11, 18, 32, 0.9);
}

[data-testid="stSidebar"] {
    background: #101b2d;
    border-right: 1px solid #26364d;
}

[data-testid="stSidebar"] * {
    color: #e2e8f0;
}

h1, h2, h3 {
    color: #f8fafc;
    font-weight: 700;
}

p, label {
    color: #cbd5e1;
}

[data-testid="stMetric"] {
    background: #17263b;
    border: 1px solid #2b405c;
    padding: 18px;
    border-radius: 12px;
}

[data-testid="stMetricLabel"] {
    color: #a8bbd2;
}

[data-testid="stMetricValue"] {
    color: #38bdf8;
}

.stButton > button,
.stDownloadButton > button {
    background: #087ea4;
    color: white;
    border: none;
    border-radius: 8px;
    padding: 9px 18px;
    font-weight: 600;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background: #0ea5e9;
    color: white;
}

[data-testid="stDataFrame"] {
    border: 1px solid #2b405c;
    border-radius: 10px;
}

hr {
    border-color: #2b405c;
}

</style>
""", unsafe_allow_html=True)


DATA_PATH = "data/fraud_engineered_dataset.csv"
MODEL_PATH = "models/ensemble_fraud_model.pkl"
PREPROCESSOR_PATH = "models/preprocessor.pkl"
COMPARISON_PATH = (
    "reports/model_comparison/all_models_comparison.csv"
)
ALERT_PATH = "reports/alerts/fraud_alerts.csv"


# ---------------------------------------
# LOAD DATA AND MODELS
# ---------------------------------------

@st.cache_data
def load_dataset():
    return pd.read_csv(DATA_PATH)


@st.cache_data
def load_comparison():
    return pd.read_csv(COMPARISON_PATH)


@st.cache_resource
def load_models():
    ensemble = joblib.load(MODEL_PATH)
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    return ensemble, preprocessor


# Check required files
required_files = [
    DATA_PATH,
    MODEL_PATH,
    PREPROCESSOR_PATH,
    COMPARISON_PATH
]

missing_files = [
    file for file in required_files
    if not os.path.exists(file)
]

if missing_files:
    st.error("Required project files are missing:")
    for file in missing_files:
        st.write("- ", file)
    st.stop()


df = load_dataset()
comparison = load_comparison()
ensemble_package, preprocessor = load_models()

models = ensemble_package["models"]
model_threshold = ensemble_package["threshold"]


# ---------------------------------------
# SIDEBAR NAVIGATION
# ---------------------------------------


st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Dashboard Page",
    [
        "Overview",
        "Fraud Analytics",
        "Model Performance",
        "Fraud Prediction",
        "Fraud Alert History"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "Financial Fraud Detection & Risk Analytics\n\n"
    "Intelligent Transaction Monitoring\n\n"
    "Python | Machine Learning | Streamlit"
)


# ---------------------------------------
# PAGE 1: OVERVIEW
# ---------------------------------------

if page == "Overview":

    st.header("Project Overview")

    total_transactions = len(df)
    fraud_count = int(df["Fraudulent"].sum())
    genuine_count = total_transactions - fraud_count

    fraud_rate = (
        fraud_count / total_transactions * 100
        if total_transactions else 0
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Transactions",
        f"{total_transactions:,}"
    )

    col2.metric(
        "Fraudulent Transactions",
        f"{fraud_count:,}"
    )

    col3.metric(
        "Genuine Transactions",
        f"{genuine_count:,}"
    )

    col4.metric(
        "Fraud Rate",
        f"{fraud_rate:.2f}%"
    )

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Transaction Distribution")

        distribution = pd.DataFrame({
            "Transaction Type": ["Genuine", "Fraud"],
            "Count": [genuine_count, fraud_count]
        })

        st.bar_chart(
            distribution.set_index("Transaction Type")
        )

    with right:
        st.subheader("Average Transaction Amount")

        amount_summary = (
            df.groupby("Fraudulent")["Transaction_Amount"]
            .mean()
        )

        amount_summary.index = [
            "Genuine" if index == 0 else "Fraud"
            for index in amount_summary.index
        ]

        st.bar_chart(amount_summary)

    st.subheader("Recent Transaction Records")

    st.dataframe(
        df.tail(10),
        use_container_width=True
    )


# ---------------------------------------
# PAGE 2: FRAUD ANALYTICS
# ---------------------------------------

elif page == "Fraud Analytics":

    st.header("Fraud Analytics")
    st.write("Explore fraud patterns using interactive filters.")

    # Interactive filters
    st.subheader("Transaction Filters")

    f1, f2 = st.columns(2)
    f3, f4 = st.columns(2)

    payment_options = sorted(
        df["Payment_Method"].dropna().unique().tolist()
    )
    merchant_options = sorted(
        df["Merchant_Category"].dropna().unique().tolist()
    )
    device_options = sorted(
        df["Device_Type"].dropna().unique().tolist()
    )

    with f1:
        selected_payment = st.multiselect(
            "Payment Method",
            payment_options,
            default=payment_options
        )

    with f2:
        selected_merchant = st.multiselect(
            "Merchant Category",
            merchant_options,
            default=merchant_options
        )

    with f3:
        selected_device = st.multiselect(
            "Device Type",
            device_options,
            default=device_options
        )

    with f4:
        international_filter = st.selectbox(
            "Transaction Type",
            ["All", "Domestic", "International"]
        )

    filtered_df = df[
        df["Payment_Method"].isin(selected_payment)
        & df["Merchant_Category"].isin(selected_merchant)
        & df["Device_Type"].isin(selected_device)
    ].copy()

    if international_filter == "Domestic":
        filtered_df = filtered_df[
            filtered_df["Is_International"] == 0
        ]
    elif international_filter == "International":
        filtered_df = filtered_df[
            filtered_df["Is_International"] == 1
        ]

    st.divider()

    if filtered_df.empty:
        st.warning("No transactions match the selected filters.")

    else:
        total = len(filtered_df)
        fraud_count = int(filtered_df["Fraudulent"].sum())
        genuine_count = total - fraud_count
        fraud_rate = fraud_count / total * 100

        st.subheader("Filtered Transaction Summary")

        k1, k2, k3, k4 = st.columns(4)

        k1.metric("Total Transactions", f"{total:,}")
        k2.metric("Fraud Cases", f"{fraud_count:,}")
        k3.metric("Genuine Cases", f"{genuine_count:,}")
        k4.metric("Fraud Rate", f"{fraud_rate:.2f}%")

        def create_fraud_summary(data, column):
            summary = (
                data.groupby(column)["Fraudulent"]
                .agg(["count", "sum", "mean"])
                .reset_index()
            )

            summary.columns = [
                "Category",
                "Total Transactions",
                "Fraud Count",
                "Fraud Rate"
            ]

            summary["Fraud Rate"] *= 100

            return summary.sort_values(
                "Fraud Rate",
                ascending=False
            )

        st.divider()

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Payment Method Analysis")

            payment_summary = create_fraud_summary(
                filtered_df, "Payment_Method"
            )

            st.bar_chart(
                payment_summary.set_index("Category")["Fraud Rate"]
            )

            st.dataframe(
                payment_summary,
                use_container_width=True,
                hide_index=True
            )

        with col2:
            st.subheader("Merchant Category Analysis")

            merchant_summary = create_fraud_summary(
                filtered_df, "Merchant_Category"
            )

            st.bar_chart(
                merchant_summary.set_index("Category")["Fraud Rate"]
            )

            st.dataframe(
                merchant_summary,
                use_container_width=True,
                hide_index=True
            )

        st.divider()

        col3, col4 = st.columns(2)

        with col3:
            st.subheader("Device Type Analysis")

            device_summary = create_fraud_summary(
                filtered_df, "Device_Type"
            )

            st.bar_chart(
                device_summary.set_index("Category")["Fraud Rate"]
            )

            st.dataframe(
                device_summary,
                use_container_width=True,
                hide_index=True
            )

        with col4:
            st.subheader("Domestic vs International")

            international_summary = create_fraud_summary(
                filtered_df, "Is_International"
            )

            international_summary["Category"] = (
                international_summary["Category"]
                .map({0: "Domestic", 1: "International"})
            )

            st.bar_chart(
                international_summary.set_index("Category")["Fraud Rate"]
            )

            st.dataframe(
                international_summary,
                use_container_width=True,
                hide_index=True
            )

# PAGE 3: MODEL PERFORMANCE
# ---------------------------------------

elif page == "Model Performance":

    st.header("Machine Learning Model Performance")

    st.write(
        "Comparison of the seven trained "
        "fraud detection approaches."
    )

    display_df = comparison.drop(
        columns=["Evaluation_Setting"],
        errors="ignore"
    ).copy()

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    chart_metrics = [
        ("Accuracy", "Accuracy Comparison"),
        ("Precision", "Precision Comparison"),
        ("Recall", "Fraud Detection Recall"),
        ("F1_Score", "F1 Score Comparison"),
        ("ROC_AUC", "ROC-AUC Comparison"),
        ("PR_AUC", "PR-AUC Comparison")
    ]

    for metric, heading in chart_metrics:

        if metric not in comparison.columns:
            continue

        chart_data = comparison[
            ["Model", metric]
        ].dropna()

        if chart_data.empty:
            continue

        st.subheader(heading)

        st.bar_chart(
            chart_data.set_index("Model")
        )

    st.divider()

    st.subheader("Ensemble Model Performance")

    ensemble_report = "reports/ensemble/ensemble_metrics.csv"

    if os.path.exists(ensemble_report):
        ensemble_metrics = pd.read_csv(
            ensemble_report
        )

        st.dataframe(
            ensemble_metrics,
            use_container_width=True,
            hide_index=True
        )

    st.caption(
        "Model comparisons use the evaluation settings "
        "recorded in the saved reports. Thresholds and "
        "evaluation procedures should be considered "
        "when interpreting the results."
    )


# ---------------------------------------
# PAGE 4: FRAUD PREDICTION
# ---------------------------------------

elif page == "Fraud Prediction":

    st.header("Fraud Prediction")

    st.write(
        "Enter transaction details to estimate "
        "the probability of fraudulent activity."
    )

    st.warning(
        "This is a demonstration prediction system. "
        "Predictions depend on the quality and availability "
        "of the entered transaction information."
    )

    with st.form("fraud_prediction_form"):

        st.subheader("Transaction Details")

        col1, col2 = st.columns(2)

        with col1:

            amount = st.number_input(
                "Transaction Amount",
                min_value=0.0,
                value=5000.0,
                step=100.0
            )

            average_spend = st.number_input(
                "Customer Average Spend",
                min_value=1.0,
                value=2500.0,
                step=100.0
            )

            payment_method = st.selectbox(
                "Payment Method",
                sorted(
                    df["Payment_Method"]
                    .dropna().unique().tolist()
                )
            )

            merchant = st.selectbox(
                "Merchant Category",
                sorted(
                    df["Merchant_Category"]
                    .dropna().unique().tolist()
                )
            )

            device = st.selectbox(
                "Device Type",
                sorted(
                    df["Device_Type"]
                    .dropna().unique().tolist()
                )
            )

            suspicious_keyword = st.selectbox(
                "Suspicious Keyword",
                ["No", "Yes"]
            )

        with col2:

            international = st.selectbox(
                "International Transaction",
                ["No", "Yes"]
            )

            previous_transactions = st.number_input(
                "Previous Transactions",
                min_value=0,
                value=10,
                step=1
            )

            account_age = st.number_input(
                "Account Age (Days)",
                min_value=0,
                value=365,
                step=1
            )

            transaction_date = st.date_input(
                "Transaction Date",
                value=date.today()
            )

            transaction_hour = st.slider(
                "Transaction Hour",
                min_value=0,
                max_value=23,
                value=14
            )

        st.subheader("Additional Transaction Indicators")

        col3, col4 = st.columns(2)

        with col3:
            high_value = st.selectbox(
                "High Value Transaction",
                ["No", "Yes"]
            )

        with col4:
            new_account = st.selectbox(
                "New Account",
                ["No", "Yes"]
            )

        submitted = st.form_submit_button(
            "Analyze Transaction",
            use_container_width=True
        )

    if submitted:

        international_value = int(
            international == "Yes"
        )

        transaction_day = transaction_date.day
        transaction_month = transaction_date.month
        is_weekend = int(
            transaction_date.weekday() >= 5
        )

        spending_difference = (
            amount - average_spend
        )

        spending_ratio = (
            amount / average_spend
            if average_spend > 0 else 0
        )

        # Match the feature columns used during training
        transaction = pd.DataFrame([{
            "Transaction_Amount": amount,
            "Merchant_Category": merchant,
            "Payment_Method": payment_method,
            "Device_Type": device,
            "Is_International": international_value,
            "Previous_Transactions": previous_transactions,
            "Average_Spend": average_spend,
            "Account_Age_Days": account_age,
            "Suspicious_Keyword": suspicious_keyword,
            "Transaction_Hour": transaction_hour,
            "Transaction_Day": transaction_day,
            "Is_Weekend": is_weekend,
            "Transaction_Month": transaction_month,
            "Spending_Difference": spending_difference,
            "Spending_Ratio": spending_ratio,
            "High_Value_Transaction": int(
                high_value == "Yes"
            ),
            "New_Account": int(
                new_account == "Yes"
            ),
            "International_Risk_Flag": international_value
        }])

        try:

            processed = preprocessor.transform(
                transaction
            )

            probabilities = []

            for model in models.values():

                probability = model.predict_proba(
                    processed
                )[0, 1]

                probabilities.append(probability)

            fraud_probability = float(
                np.mean(probabilities)
            )

            if fraud_probability >= 0.70:
                risk = "HIGH RISK"
                st.error(
                    "High risk: Immediate manual review recommended."
                )

            elif fraud_probability >= 0.30:
                risk = "MEDIUM RISK"
                st.warning(
                    "Medium risk: Transaction requires review."
                )

            else:
                risk = "LOW RISK"
                st.success(
                    "Low risk: No high-risk signal detected."
                )

            st.divider()
            st.subheader("Prediction Result")

            col5, col6, col7 = st.columns(3)

            col5.metric(
                "Fraud Probability",
                f"{fraud_probability * 100:.2f}%"
            )

            col6.metric(
                "Risk Level",
                risk
            )

            col7.metric(
                "Model Threshold",
                f"{model_threshold:.2f}"
            )

            st.progress(
                min(max(fraud_probability, 0.0), 1.0)
            )

            prediction = (
                "Potential Fraud"
                if fraud_probability >= model_threshold
                else "Not Flagged as Fraud"
            )

            st.write("**Model Decision:**", prediction)

            # Save prediction as an alert record
            os.makedirs(
                "reports/alerts",
                exist_ok=True
            )

            alert_record = pd.DataFrame([{
                "Transaction_Time": datetime.now().strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),
                "Fraud_Probability": round(
                    fraud_probability * 100, 2
                ),
                "Risk_Level": risk,
                "Model_Decision": prediction,
                "Alert": (
                    "Manual review recommended"
                    if risk != "LOW RISK"
                    else "Low risk"
                )
            }])

            if os.path.exists(ALERT_PATH):
                alert_record.to_csv(
                    ALERT_PATH,
                    mode="a",
                    header=False,
                    index=False
                )
            else:
                alert_record.to_csv(
                    ALERT_PATH,
                    index=False
                )

            st.success(
                "Prediction completed and alert record saved."
            )

            # Explainability limitation
            st.caption(
                "Risk categories are demonstration bands. "
                "They are not validated bank decision rules."
            )

        except Exception as error:
            st.error(
                f"Prediction failed: {error}"
            )


# ---------------------------------------
# PAGE 5: FRAUD ALERT HISTORY
# ---------------------------------------

elif page == "Fraud Alert History":

    st.header("Fraud Alert History")
    st.write("View and download previously generated fraud alerts.")

    if os.path.exists(ALERT_PATH):

        alerts = pd.read_csv(ALERT_PATH)

        if not alerts.empty:

            col1, col2, col3, col4 = st.columns(4)

            col1.metric("Total Alerts", len(alerts))
            col2.metric(
                "High Risk",
                (alerts["Risk_Level"] == "HIGH RISK").sum()
            )
            col3.metric(
                "Medium Risk",
                (alerts["Risk_Level"] == "MEDIUM RISK").sum()
            )
            col4.metric(
                "Low Risk",
                (alerts["Risk_Level"] == "LOW RISK").sum()
            )

            st.subheader("Alert Records")

            st.dataframe(
                alerts.sort_values(
                    "Transaction_Time",
                    ascending=False
                ),
                use_container_width=True
            )

            csv_data = alerts.to_csv(index=False).encode("utf-8")

            st.download_button(
                label="Download Alert History CSV",
                data=csv_data,
                file_name="fraud_alert_history.csv",
                mime="text/csv"
            )

        else:
            st.info("No fraud alerts available.")

    else:
        st.info("Alert history file not found. Make a prediction first.")

# ---------------------------------------
# FOOTER
# ---------------------------------------

st.divider()

st.caption(
    "Financial Fraud Detection & Risk Analytics"
)
