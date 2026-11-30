import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# 1. Page configuration
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Customer Churn Prediction System")
st.write("Explore customer telecom data, evaluate model performance, and predict churn risk.")

# 2. Load saved artifacts and dataset
@st.cache_resource
def load_artifacts():
    model = pickle.load(open("model.pkl", "rb"))
    scaler = pickle.load(open("scaler.pkl", "rb"))
    encoders = pickle.load(open("encoder.pkl", "rb"))
    features = pickle.load(open("features.pkl", "rb"))
    X_test, y_test = pickle.load(open("test_data.pkl", "rb"))
    return model, scaler, encoders, features, X_test, y_test

@st.cache_data
def load_data():
    # Ensure the CSV is in the same directory as this script
    df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn (1).csv")
    df.drop("customerID", axis=1, inplace=True)
    df['SeniorCitizen'] = df['SeniorCitizen'].map({0: 'No', 1: 'Yes'})
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].mean())
    df = df[df["tenure"] != 0]
    return df

model, scaler, encoders, features, X_test, y_test = load_artifacts()
df = load_data()

# 3. Sidebar Navigation (Mirrors flower.py)
page = st.sidebar.radio(
    "Choose Page",
    ["Home & Dataset", "Model Evaluation", "Prediction"]
)

# ==========================================
# PAGE 1: HOME & DATASET OVERVIEW
# ==========================================
if page == "Home & Dataset":
    st.header("Dataset Overview")

    # Key Metrics Row
    col1, col2, col3, col4 = st.columns(4)
    churn_rate = (df["Churn"] == "Yes").mean()
    col1.metric("Total Customers", f"{len(df):,}")
    col2.metric("Input Features", len(features))
    col3.metric("Overall Churn Rate", f"{churn_rate:.1%}")
    col4.metric("Avg Monthly Charge", f"${df['MonthlyCharges'].mean():.2f}")

    st.subheader("First 10 Customer Records")
    st.dataframe(df.head(10), use_container_width=True)

    # Charts Row 1: Churn Distribution & Contract Type
    col_chart1, col_chart2 = st.columns(2)

    with col_chart1:
        st.subheader("Churn Distribution")
        churn_counts = df["Churn"].value_counts()
        st.bar_chart(churn_counts)

    with col_chart2:
        st.subheader("Churn by Contract Type")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.countplot(data=df, x="Contract", hue="Churn", palette="Set2", ax=ax)
        ax.set_ylabel("Number of Customers")
        st.pyplot(fig)
        plt.close(fig)

    # Interactive Feature Comparison
    st.subheader("Numerical Feature Comparison")
    num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    selected_num = st.selectbox("Select a numerical feature to inspect against Churn:", num_cols)

    fig, ax = plt.subplots(figsize=(8, 4))
    sns.boxplot(data=df, x="Churn", y=selected_num, palette="Pastel1", ax=ax)
    ax.set_title(f"{selected_num} Distribution by Churn Status")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Statistical Summary")
    st.dataframe(df.describe(), use_container_width=True)

# ==========================================
# PAGE 2: MODEL EVALUATION
# ==========================================
elif page == "Model Evaluation":
    st.header("Model Evaluation")

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=["Stay (No)", "Churn (Yes)"], output_dict=True)

    col1, col2, col3 = st.columns(3)
    col1.metric("Test Accuracy", f"{accuracy:.2%}")
    col2.metric("Algorithm", "XGBoost Classifier")
    col3.metric("Train / Test Split", "70% / 30%")

    col_eval1, col_eval2 = st.columns(2)

    with col_eval1:
        st.subheader("Confusion Matrix")
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Stay", "Churn"],
            yticklabels=["Stay", "Churn"],
            ax=ax
        )
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("Actual Label")
        st.pyplot(fig)
        plt.close(fig)

        with col_eval2:
            st.subheader("Top 10 Most Important Features")
            importances = pd.Series(model.feature_importances_, index=features).sort_values(ascending=True).tail(10)
            fig, ax = plt.subplots(figsize=(6, 4))
            importances.plot(kind="barh", color="teal", ax=ax)
            ax.set_xlabel("Feature Importance Score")
            st.pyplot(fig)
            plt.close(fig)

        st.subheader("Classification Report")
        
        report_df = pd.DataFrame(report).transpose()
        
        st.dataframe(
            report_df.round(3), 
            use_container_width=True
        )

# ==========================================
# PAGE 3: PREDICTION
# ==========================================
elif page == "Prediction":
    st.header("Predict Customer Churn")
    st.write("Adjust the customer profile below to estimate churn probability.")

    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        senior = st.selectbox("Senior Citizen", ["Yes", "No"])
        partner = st.selectbox("Partner", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["Yes", "No"])
        tenure = st.number_input("Tenure (Months)", 0, 72, 12)
        phone_service = st.selectbox("Phone Service", ["Yes", "No"])
        multiple_lines = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
        internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        online_security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])

    with col2:
        online_backup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
        device_protection = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
        tech_support = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
        streaming_tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
        streaming_movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
        payment_method = st.selectbox("Payment Method", [
            "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
        ])
        monthly = st.number_input("Monthly Charges ($)", value=50.0)
        total = st.number_input("Total Charges ($)", value=1000.0)

    if st.button("Predict Churn", type="primary"):
        data = pd.DataFrame([{
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly,
            "TotalCharges": total
        }])

        for col in encoders.keys():
                if col in data.columns:
                    data[col] = encoders[col].transform(data[col].astype(str))

        data = data[features]
        scaled = scaler.transform(data)

        prediction = model.predict(scaled)[0]
        probs = model.predict_proba(scaled)[0]
        stay_probability, churn_probability = probs[0], probs[1]

        st.divider()
        res_col1, res_col2 = st.columns([1, 1])

        with res_col1:
            st.subheader("Prediction Result")
            if prediction == 1:
                st.error(f"⚠️ High Risk: Customer Will Churn ({churn_probability:.2%})")
            else:
                st.success(f"✅ Low Risk: Customer Will Stay ({stay_probability:.2%})")

        with res_col2:
            st.subheader("Prediction Probabilities")
            prob_df = pd.DataFrame({
                "Outcome": ["Will Stay", "Will Churn"],
                "Probability": [stay_probability, churn_probability]
            }).set_index("Outcome")
            st.bar_chart(prob_df)

# Sidebar Footer
st.sidebar.divider()
st.sidebar.caption("Customer Churn Prediction App")
st.sidebar.caption("Built with Streamlit and XGBoost")