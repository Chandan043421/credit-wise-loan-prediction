
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Credit Wise",
    page_icon="🏦",
    layout="wide"
)

@st.cache_resource
def load_model():
    return joblib.load("credit_wise_model.joblib")

try:
    model = load_model()
except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()

st.title("🏦 Credit Wise")
st.subheader("Loan Approval Prediction System")

st.write(
    "Explore an experimental machine-learning model "
    "that predicts loan approval using applicant information."
)

st.warning(
    "Educational project only. Predictions are not real lending "
    "decisions and must not be used to approve or reject actual loans."
)

st.divider()

st.header("Applicant Information")

with st.form("prediction_form"):

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Personal & Employment Details")

        age = st.number_input("Age", min_value=18, max_value=100, value=25)
        marital_status = st.text_input("Marital Status")
        dependents = st.number_input("Dependents", min_value=0, value=0)
        education_level = st.text_input("Education Level")
        employment_status = st.text_input("Employment Status")
        employer_category = st.text_input("Employer Category")

        st.subheader("Income Details")

        applicant_income = st.number_input(
            "Applicant Income", min_value=0.0, value=30000.0
        )
        coapplicant_income = st.number_input(
            "Coapplicant Income", min_value=0.0, value=0.0
        )
        savings = st.number_input(
            "Savings", min_value=0.0, value=10000.0
        )

    with col2:
        st.subheader("Credit Details")

        credit_score = st.number_input(
            "Credit Score", min_value=0, max_value=1000, value=700
        )
        existing_loans = st.number_input(
            "Existing Loans", min_value=0, value=0
        )
        dti_ratio = st.number_input(
            "DTI Ratio", min_value=0.0, value=0.3
        )

        st.subheader("Loan Details")

        collateral_value = st.number_input(
            "Collateral Value", min_value=0.0, value=0.0
        )
        loan_amount = st.number_input(
            "Loan Amount", min_value=0.0, value=100000.0
        )
        loan_term = st.number_input(
            "Loan Term", min_value=1, value=12
        )
        loan_purpose = st.text_input("Loan Purpose")
        property_area = st.text_input("Property Area")

    submitted = st.form_submit_button(
        "Predict Loan Approval",
        use_container_width=True
    )

if submitted:

    categorical_values = [
        marital_status,
        education_level,
        employment_status,
        employer_category,
        loan_purpose,
        property_area
    ]

    if any(not value.strip() for value in categorical_values):
        st.warning("Please fill in all categorical fields.")

    else:
        applicant_data = {
            "Applicant_Income": applicant_income,
            "Coapplicant_Income": coapplicant_income,
            "Employment_Status": employment_status.strip(),
            "Age": age,
            "Marital_Status": marital_status.strip(),
            "Dependents": dependents,
            "Credit_Score": credit_score,
            "Existing_Loans": existing_loans,
            "DTI_Ratio": dti_ratio,
            "Savings": savings,
            "Collateral_Value": collateral_value,
            "Loan_Amount": loan_amount,
            "Loan_Term": loan_term,
            "Loan_Purpose": loan_purpose.strip(),
            "Property_Area": property_area.strip(),
            "Education_Level": education_level.strip(),
            "Employer_Category": employer_category.strip()
        }

        try:
            # Match the exact feature names and order used during training
            input_data = pd.DataFrame(
                [applicant_data],
                columns=model.feature_names_in_
            )

            prediction = model.predict(input_data)[0]

            st.divider()
            st.header("Prediction Result")

            if str(prediction).strip().lower() == "yes":
                st.success("Prediction: Loan Approved")
            else:
                st.error("Prediction: Loan Not Approved")

            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(input_data)[0]

                st.subheader("Model-estimated class probabilities")

                for label, probability in zip(
                    model.classes_, probabilities
                ):
                    st.write(f"**{label}:** {probability:.2%}")
                    st.progress(float(probability))

            st.caption(
                "These probabilities are model estimates, not guarantees "
                "or calibrated real-world lending probabilities."
            )

        except Exception as e:
            st.error(f"Prediction failed: {e}")

st.divider()

st.caption("Credit Wise | Machine Learning Project | Educational Demo")
