
import streamlit as st
import pandas as pd
import joblib

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Credit Wise",
    page_icon="🏦",
    layout="wide"
)

# ---------------- LOAD MODEL AND DATASET ----------------

@st.cache_resource
def load_model():
    return joblib.load("credit_wise_model.joblib")


@st.cache_data
def load_dataset():
    return pd.read_csv("loan_approval_data.csv")


try:
    model = load_model()
    df = load_dataset()

except Exception as e:
    st.error(f"Unable to load project files: {e}")
    st.stop()


# ---------------- VERIFY FEATURES ----------------

features = list(model.feature_names_in_)

if "Loan_Approved" not in df.columns:
    st.error("Target column Loan_Approved is missing from the dataset.")
    st.stop()

missing_features = [col for col in features if col not in df.columns]

if missing_features:
    st.error(f"Dataset is missing these model features: {missing_features}")
    st.stop()

reference_data = df.dropna(subset=["Loan_Approved"])


# ---------------- WEBSITE HEADER ----------------

st.title("🏦 Credit Wise")
st.subheader("Loan Approval Prediction System")

st.write(
    "An interactive machine-learning application "
    "for exploring loan approval predictions."
)

st.info(
    "Educational demonstration only. Predictions are not "
    "real lending decisions or guarantees of approval."
)

st.divider()


# ---------------- APPLICANT FORM ----------------

st.header("📝 Applicant Information")

st.write("Enter the applicant details below.")

form_values = {}

with st.form("credit_wise_form"):

    left_col, right_col = st.columns(2)

    for index, feature in enumerate(features):

        current_col = left_col if index % 2 == 0 else right_col

        with current_col:

            label = feature.replace("_", " ")

            if pd.api.types.is_numeric_dtype(reference_data[feature]):

                values = reference_data[feature].dropna()

                if values.empty:
                    st.error(f"No numeric reference data for {label}.")
                    st.stop()

                minimum = float(values.min())
                maximum = float(values.max())
                default = float(values.median())

                form_values[feature] = st.number_input(
                    label,
                    min_value=minimum,
                    max_value=maximum,
                    value=default,
                    key=f"input_{feature}"
                )

            else:

                categories = sorted(
                    reference_data[feature]
                    .dropna()
                    .unique()
                    .tolist(),
                    key=str
                )

                if not categories:
                    st.error(f"No categories available for {label}.")
                    st.stop()

                form_values[feature] = st.selectbox(
                    label,
                    options=categories,
                    key=f"input_{feature}"
                )

    submitted = st.form_submit_button(
        "🔍 Predict Loan Approval",
        use_container_width=True
    )


# ---------------- PREDICTION ----------------

if submitted:

    try:

        input_data = pd.DataFrame(
            [form_values],
            columns=features
        )

        prediction = model.predict(input_data)[0]

        st.divider()
        st.header("📊 Prediction Result")

        if str(prediction).strip().lower() == "yes":
            st.success("Model Prediction: Loan Approved")
        else:
            st.error("Model Prediction: Loan Not Approved")

        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(input_data)[0]

            st.subheader("Model-estimated class probabilities")

            for label, probability in zip(
                model.classes_,
                probabilities
            ):

                st.write(f"**{label}: {probability:.2%}**")
                st.progress(float(probability))

        st.caption(
            "Probabilities are model estimates, not guarantees "
            "or calibrated real-world lending probabilities."
        )

    except Exception as e:

        st.error(f"Prediction failed: {e}")


# ---------------- FOOTER ----------------

st.divider()

st.caption(
    "Credit Wise | Machine Learning Project | Educational Demo"
)
