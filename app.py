
import streamlit as st
import pandas as pd
import joblib

# Page configuration
st.set_page_config(
    page_title="Credit Wise | Loan Prediction",
    page_icon="🏦",
    layout="wide"
)

# Load trained model
@st.cache_resource
def load_model():
    return joblib.load("credit_wise_model.joblib")

try:
    model = load_model()
except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.stop()

# Website heading
st.title("🏦 Credit Wise")
st.subheader("Loan Approval Prediction System")
st.write(
    "Enter applicant information to see an experimental "
    "machine-learning prediction."
)

st.info(
    "Educational demonstration only. This prediction is not "
    "a real loan decision or a guarantee of approval."
)

# Applicant form
with st.form("loan_prediction_form"):

    st.header("Applicant Information")

    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age", min_value=18, max_value=100, value=25)
        marital_status = st.text_input(
            "Marital Status", placeholder="Use a category from your dataset"
        )
        dependents = st.number_input(
            "Dependents", min_value=0, max_value=20, value=0
        )
        education_level = st.text_input(
            "Education Level", placeholder="Use a category from your dataset"
        )
        employment_status = st.text_input(
            "Employment Status", placeholder="Use a category from your dataset"
        )
        employer_category = st.text_input(
            "Employer Category", placeholder="Use a category from your dataset"
        )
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
        credit_score = st.number_input(
            "Credit Score", min_value=0, max_value=1000, value=700
        )
        existing_loans = st.number_input(
            "Existing Loans", min_value=0, max_value=50, value=0
        )
        dti_ratio = st.number_input(
            "DTI Ratio", min_value=0.0, value=0.3, format="%.3f"
        )
        loan_amount = st.number_input(
            "Loan Amount", min_value=0.0, value=100000.0
        )
        loan_term = st.number_input(
            "Loan Term", min_value=1, value=12
        )
        loan_purpose = st.text_input(
            "Loan Purpose", placeholder="Use a category from your dataset"
        )
        property_area = st.text_input(
            "Property Area", placeholder="Use a category from your dataset"
        )

    submitted = st.form_submit_button(
        "Predict Loan Approval",
        use_container_width=True
    )

# Prediction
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
        input_data = pd.DataFrame([{
            "Age": age,
            "Marital_Status": marital_status.strip(),
            "Dependents": dependents,
            "Education_Level": education_level.strip(),
            "Employment_Status": employment_status.strip(),
            "Employer_Category": employer_category.strip(),
            "Applicant_Income": applicant_income,
            "Coapplicant_Income": coapplicant_income,
            "Savings": savings,
            "Credit_Score": credit_score,
            "Existing_Loans": existing_loans,
            "DTI_Ratio": dti_ratio,
            "Loan_Amount": loan_amount,
            "Loan_Term": loan_term,
            "Loan_Purpose": loan_purpose.strip(),
            "Property_Area": property_area.strip()
        }])

        try:
            prediction = model.predict(input_data)[0]

            st.divider()
            st.header("Prediction Result")

            if str(prediction).strip().lower() == "yes":
                st.success("Model Prediction: Loan Approved")
            else:
                st.error("Model Prediction: Loan Not Approved")

            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(input_data)[0]
                classes = model.classes_

                st.write("Model-estimated class probabilities:")
                for label, probability in zip(classes, probabilities):
                    st.write(f"{label}: {probability:.2%}")

            st.caption(
                "These are model outputs, not verified lending decisions "
                "or calibrated real-world approval probabilities."
            )

        except Exception as e:
            st.error(f"Prediction error: {e}")
            st.warning(
                "Check that the input feature names, data types, and "
                "categorical values match the training dataset."
            )
