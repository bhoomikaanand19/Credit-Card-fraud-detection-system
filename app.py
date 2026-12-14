
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"

# Page configuration
st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)

# Load saved machine learning files
@st.cache_resource
def load_models():
    model = joblib.load(MODELS_DIR / "best_fraud_model.pkl")
    scaler = joblib.load(MODELS_DIR / "scaler.pkl")
    feature_columns = joblib.load(MODELS_DIR / "feature_columns.pkl")

    return model, scaler, feature_columns


model, scaler, feature_columns = load_models()

# Application title
st.title("💳 Credit Card Fraud Detection System")
st.write("Machine Learning Based Credit Card Transaction Fraud Detection")

st.divider()

# Upload dataset
st.subheader("Upload Transaction Dataset")

uploaded_file = st.file_uploader(
    "Upload CSV File",
    type=["csv"]
)

if uploaded_file is not None:

    data = pd.read_csv(uploaded_file)

    st.success("Dataset uploaded successfully!")

    st.subheader("Dataset Preview")
    st.dataframe(data.head())

    if st.button("Predict Fraud"):

        try:
            # Remove actual target column if present
            input_data = data.drop(
                columns=["Class"],
                errors="ignore"
            ).copy()

            # Check required columns
            missing_columns = [
                col for col in feature_columns
                if col not in input_data.columns
            ]

            if missing_columns:
                st.error(
                    f"Missing required columns: {missing_columns}"
                )

            else:
                # Select all 30 model features in correct order
                input_data = input_data[feature_columns].copy()

                # Scale ONLY the columns used when fitting the scaler
                scaler_columns = list(scaler.feature_names_in_)

                input_data.loc[:, scaler_columns] = scaler.transform(
                    input_data[scaler_columns]
                )

                # Predict transactions
                predictions = model.predict(input_data)

                # Calculate fraud probabilities
                if hasattr(model, "predict_proba"):
                    probabilities = model.predict_proba(
                        input_data
                    )[:, 1]
                else:
                    probabilities = [None] * len(predictions)

                # Prepare results
                results = data.copy()

                results["Prediction"] = predictions

                results["Fraud_Probability"] = probabilities

                results["Status"] = results["Prediction"].map({
                    0: "Normal Transaction",
                    1: "Fraudulent Transaction"
                })

                # Display results
                st.subheader("Prediction Results")

                st.dataframe(results.head(20))

                # Count transactions
                normal_count = int((predictions == 0).sum())
                fraud_count = int((predictions == 1).sum())

                col1, col2 = st.columns(2)

                col1.metric(
                    "Normal Transactions",
                    normal_count
                )

                col2.metric(
                    "Fraudulent Transactions",
                    fraud_count
                )

                # Download results
                csv_data = results.to_csv(index=False)

                st.download_button(
                    label="Download Prediction Results",
                    data=csv_data,
                    file_name="fraud_predictions.csv",
                    mime="text/csv"
                )

                st.success("Fraud prediction completed successfully!")

        except Exception as e:
            st.error(f"Prediction Error: {e}")

st.divider()

st.caption(
    "Credit Card Fraud Detection System | "
    "Developed using Python and Machine Learning"
)
