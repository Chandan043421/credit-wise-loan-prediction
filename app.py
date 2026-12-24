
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


# ---------------- MODEL PERFORMANCE DASHBOARD ----------------

st.divider()

st.header("📊 Model Performance Dashboard")

st.write(
    "Evaluate the trained model using a separate test dataset."
)

@st.cache_data
def evaluate_model():

    # Remove records without a known target
    data = df.dropna(subset=["Loan_Approved"]).copy()

    X = data[features]
    y = data["Loan_Approved"].astype(str).str.strip()

    from sklearn.model_selection import train_test_split

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, pos_label="Yes", zero_division=0
    )
    recall = recall_score(
        y_test, predictions, pos_label="Yes", zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, pos_label="Yes", zero_division=0
    )

    matrix = confusion_matrix(
        y_test, predictions, labels=["No", "Yes"]
    )

    report = classification_report(
        y_test,
        predictions,
        labels=["No", "Yes"],
        zero_division=0
    )

    return accuracy, precision, recall, f1, matrix, report


try:

    accuracy, precision, recall, f1, matrix, report = evaluate_model()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Accuracy", f"{accuracy:.2%}")
    col2.metric("Precision", f"{precision:.2%}")
    col3.metric("Recall", f"{recall:.2%}")
    col4.metric("F1 Score", f"{f1:.2%}")

    st.subheader("Confusion Matrix")

    fig, ax = plt.subplots(figsize=(6, 4))

    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No", "Yes"],
        yticklabels=["No", "Yes"],
        ax=ax
    )

    ax.set_xlabel("Predicted Result")
    ax.set_ylabel("Actual Result")
    ax.set_title("Credit Wise Confusion Matrix")

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Classification Report")

    st.code(report)

except Exception as e:

    st.error(f"Unable to calculate model performance: {e}")


# ---------------- FOOTER ----------------

st.divider()

st.caption(
    "Credit Wise | Machine Learning Project | Educational Demo"
)


from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)
import matplotlib.pyplot as plt
import seaborn as sns
