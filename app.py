import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import io
from datetime import datetime

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

# PDF report library
try:
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False

st.set_page_config(
    page_title="Credit Scoring Dashboard",
    page_icon="💳",
    layout="wide"
)

st.markdown("""
<style>

.stApp {
    background-color: #0b1120;
    color: white;
}

[data-testid="stSidebar"] {
    background-color: #111c32;
}

[data-testid="stMetric"] {
    background-color: #17243d;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #263b5e;
}

h1, h2, h3 {
    color: #60a5fa !important;
}

p, label {
    color: #dbeafe;
}

div.stButton > button {
    background-color: #2563eb;
    color: white;
    border-radius: 8px;
    border: none;
    padding: 10px 20px;
}

div.stButton > button:hover {
    background-color: #1d4ed8;
    color: white;
}

</style>
""", unsafe_allow_html=True)

FEATURES = [
    "Age",
    "Annual_Income",
    "Loan_Amount",
    "Credit_Score",
    "Employment_Years"
]

TARGET = "Default"

DATA_PATH = "dataset/credit_data.csv"

@st.cache_data
def load_dataset():
    if os.path.exists(DATA_PATH):
        return pd.read_csv(DATA_PATH)
    return None


data = load_dataset()


if data is None:
    st.title("💳 Credit Scoring Dashboard")
    st.warning("Dataset not found. Please upload credit_data.csv.")

    uploaded_dataset = st.file_uploader(
        "Upload Credit Dataset",
        type=["csv"]
    )

    if uploaded_dataset is not None:
        data = pd.read_csv(uploaded_dataset)
    else:
        st.stop()

required_columns = FEATURES + [TARGET]

missing_columns = [
    col for col in required_columns
    if col not in data.columns
]

if missing_columns:
    st.error(
        "Dataset is missing these required columns: "
        + ", ".join(missing_columns)
    )
    st.stop()

data = data.copy()

for col in required_columns:
    data[col] = pd.to_numeric(data[col], errors="coerce")

data = data.dropna(subset=[TARGET])

data = data[data[TARGET].isin([0, 1])]

if len(data) < 6:
    st.error("At least 6 valid records are required to train the models.")
    st.stop()

if data[TARGET].nunique() != 2:
    st.error("Default column must contain both 0 and 1 classes.")
    st.stop()

data[TARGET] = data[TARGET].astype(int)

@st.cache_resource
def train_models(df):

    X = df[FEATURES]
    y = df[TARGET]

    class_counts = y.value_counts()

    stratify_value = (
        y if class_counts.min() >= 2 else None
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=42,
        stratify=stratify_value
    )

    logistic_model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ))
    ])

    rf_model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestClassifier(
            n_estimators=150,
            random_state=42,
            class_weight="balanced"
        ))
    ])

    logistic_model.fit(X_train, y_train)
    rf_model.fit(X_train, y_train)

    models = {
        "Logistic Regression": logistic_model,
        "Random Forest": rf_model
    }

    results = {}

    for name, model in models.items():

        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:, 1]

        results[name] = {
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(
                y_test, predictions, zero_division=0
            ),
            "Recall": recall_score(
                y_test, predictions, zero_division=0
            ),
            "F1 Score": f1_score(
                y_test, predictions, zero_division=0
            ),
            "ROC-AUC": (
                roc_auc_score(y_test, probabilities)
                if y_test.nunique() == 2 else np.nan
            ),
            "Predictions": predictions
        }

    return (
        models,
        results,
        X_test,
        y_test
    )


with st.spinner("Training Machine Learning Models..."):
    models, results, X_test, y_test = train_models(data)

if "history" not in st.session_state:
    st.session_state.history = []

if "selected_model" not in st.session_state:
    st.session_state.selected_model = "Random Forest"

def get_risk_level(probability):

    if probability < 30:
        return "Low Risk"

    elif probability < 60:
        return "Medium Risk"

    return "High Risk"


def get_prediction(model, values):

    input_df = pd.DataFrame(
        [values],
        columns=FEATURES
    )

    prediction = int(model.predict(input_df)[0])

    probability = float(
        model.predict_proba(input_df)[0][1]
    ) * 100

    risk = get_risk_level(probability)

    return prediction, probability, risk


def save_history(values, prediction, probability, risk, model_name):

    record = {
        "Date": datetime.now().strftime("%d-%m-%Y %H:%M"),
        **values,
        "Prediction": prediction,
        "Default Probability (%)": round(probability, 2),
        "Risk Level": risk,
        "Model": model_name
    }

    st.session_state.history.append(record)


def create_pdf_report(values, prediction, probability, risk):

    if not PDF_AVAILABLE:
        return None

    buffer = io.BytesIO()

    pdf = canvas.Canvas(buffer, pagesize=A4)

    width, height = A4

    y = height - 60

    pdf.setFont("Helvetica-Bold", 20)
    pdf.drawString(50, y, "Credit Scoring Report")

    y -= 45

    pdf.setFont("Helvetica", 11)
    pdf.drawString(
        50, y,
        "Generated: " + datetime.now().strftime("%d-%m-%Y %H:%M")
    )

    y -= 40

    pdf.setFont("Helvetica-Bold", 14)
    pdf.drawString(50, y, "Applicant Details")

    y -= 30

    pdf.setFont("Helvetica", 11)

    for key, value in values.items():

        pdf.drawString(
            60, y,
            f"{key.replace('_', ' ')}: {value}"
        )

        y -= 22

    y -= 20

    pdf.setFont("Helvetica-Bold", 14)
    pdf.drawString(50, y, "Prediction Result")

    y -= 30

    pdf.setFont("Helvetica", 11)

    pdf.drawString(
        60, y,
        f"Prediction: {prediction}"
    )

    y -= 22

    pdf.drawString(
        60, y,
        f"Default Probability: {probability:.2f}%"
    )

    y -= 22

    pdf.drawString(
        60, y,
        f"Risk Category: {risk}"
    )

    y -= 45

    pdf.setFont("Helvetica-Oblique", 9)

    pdf.drawString(
        50, y,
        "This is an educational machine learning estimate, not a lending decision."
    )

    pdf.save()

    buffer.seek(0)

    return buffer

st.sidebar.title("💳 Credit Scoring")
st.sidebar.caption("Machine Learning Dashboard")

menu = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Dataset Analysis",
        "Data Visualization",
        "Model Performance",
        "Feature Importance",
        "Credit Prediction",
        "Prediction History",
        "CSV Bulk Prediction"
    ]
)

st.sidebar.divider()

st.sidebar.write("**Select ML Model**")

selected_model_name = st.sidebar.selectbox(
    "Prediction Model",
    list(models.keys()),
    index=list(models.keys()).index(
        st.session_state.selected_model
    )
)

st.session_state.selected_model = selected_model_name

selected_model = models[selected_model_name]

st.sidebar.caption("Developed for Credit Risk Prediction")

if menu == "Home":

    st.title("💳 Credit Scoring Dashboard")

    st.write(
        "An intelligent dashboard to analyze customer credit "
        "information and estimate default risk using Machine Learning."
    )

    st.divider()

    st.subheader("Dashboard Overview")

    total_customers = len(data)
    total_features = len(FEATURES)
    missing_values = int(data[required_columns].isnull().sum().sum())
    default_cases = int((data[TARGET] == 1).sum())

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Customers", total_customers)
    c2.metric("Total Features", total_features)
    c3.metric("Missing Values", missing_values)
    c4.metric("Default Cases", default_cases)

    st.caption(
        "Total Customers: Total number of customer records in the dataset."
    )

    st.caption(
        "Total Features: Number of input variables used by the ML models."
    )

    st.caption(
        "Missing Values: Total blank cells in the required dataset columns."
    )

    st.caption(
        "Default Cases: Number of customers whose Default value is 1."
    )

    st.divider()

    st.subheader("Project Overview")

    st.write("""
    This project uses Machine Learning to estimate the possibility
    of a customer defaulting on a loan.

    **Main objectives:**

    - Analyze customer credit information.
    - Understand important credit-related features.
    - Train classification models.
    - Predict estimated default probability.
    - Categorize predictions into risk levels.
    """)

    st.subheader("Dataset Preview")

    st.dataframe(data.head(10), use_container_width=True)

    st.subheader("Default Distribution")

    counts = data[TARGET].value_counts().sort_index()

    fig, ax = plt.subplots()

    ax.bar(
        ["No Default (0)", "Default (1)"],
        [
            counts.get(0, 0),
            counts.get(1, 0)
        ]
    )

    ax.set_ylabel("Number of Customers")
    ax.set_title("Customer Default Distribution")

    st.pyplot(fig)
    plt.close(fig)

elif menu == "Dataset Analysis":

    st.title("📊 Dataset Analysis")

    st.write(
        "Explore the structure and quality of the customer dataset."
    )

    total_rows = len(data)
    total_columns = len(data.columns)
    duplicate_rows = int(data.duplicated().sum())
    missing_values = int(data.isnull().sum().sum())

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Rows", total_rows)
    c2.metric("Total Columns", total_columns)
    c3.metric("Duplicate Rows", duplicate_rows)
    c4.metric("Missing Values", missing_values)

    st.caption("Total Rows: Number of customer records.")
    st.caption("Total Columns: Number of variables in the dataset.")
    st.caption("Duplicate Rows: Records that are exact duplicates.")
    st.caption("Missing Values: Total blank cells in the dataset.")

    st.divider()

    st.subheader("Dataset Information")

    st.dataframe(
        data.describe().T,
        use_container_width=True
    )

    st.subheader("Missing Values by Column")

    missing_df = data.isnull().sum().reset_index()

    missing_df.columns = ["Column", "Missing Values"]

    st.dataframe(
        missing_df,
        use_container_width=True
    )

    st.subheader("Dataset Preview")

    st.dataframe(data, use_container_width=True)

elif menu == "Data Visualization":

    st.title("📈 Data Visualization")

    st.write(
        "Visual representation of customer credit information."
    )

    selected_column = st.selectbox(
        "Select a feature",
        FEATURES
    )

    st.subheader(f"Distribution of {selected_column}")

    fig, ax = plt.subplots()

    sns.histplot(
        data[selected_column].dropna(),
        kde=True,
        ax=ax
    )

    ax.set_title(f"{selected_column} Distribution")

    st.pyplot(fig)
    plt.close(fig)

    st.divider()

    st.subheader("Correlation Heatmap")

    fig, ax = plt.subplots(figsize=(10, 6))

    sns.heatmap(
        data[required_columns].corr(),
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        ax=ax
    )

    st.pyplot(fig)
    plt.close(fig)

    st.divider()

    st.subheader("Feature Comparison")

    x_axis = st.selectbox(
        "Select X-axis",
        FEATURES,
        index=1
    )

    y_axis = st.selectbox(
        "Select Y-axis",
        FEATURES,
        index=2
    )

    fig, ax = plt.subplots()

    sns.scatterplot(
        data=data,
        x=x_axis,
        y=y_axis,
        hue=TARGET,
        palette="coolwarm",
        ax=ax
    )

    st.pyplot(fig)
    plt.close(fig)

elif menu == "Model Performance":

    st.title("🎯 Model Performance")

    st.write(
        "Evaluate and compare the performance of trained ML models."
    )

    comparison = pd.DataFrame(results).T

    st.subheader("Model Comparison")

    st.dataframe(
        comparison.round(3),
        use_container_width=True
    )

    st.divider()

    st.subheader("Performance Metrics Explanation")

    explanations = {
        "Accuracy": "Percentage of all predictions that are correct.",
        "Precision": "Among predicted default cases, how many were actually defaults.",
        "Recall": "Among actual default cases, how many were correctly identified.",
        "F1 Score": "Balance between Precision and Recall.",
        "ROC-AUC": "Measures how well the model separates default and non-default cases."
    }

    for metric, description in explanations.items():

        st.markdown(f"**{metric}**")

        st.write(description)

    st.divider()

    st.subheader("Model Performance Chart")

    metric_choice = st.selectbox(
        "Choose metric",
        [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score",
            "ROC-AUC"
        ]
    )

    chart_values = comparison[metric_choice].dropna()

    st.bar_chart(chart_values)

    st.divider()

    st.subheader("Confusion Matrix")

    predictions = results[selected_model_name]["Predictions"]

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    fig, ax = plt.subplots()

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Default", "Default"],
        yticklabels=["No Default", "Default"],
        ax=ax
    )

    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

    st.pyplot(fig)
    plt.close(fig)

    st.caption(
        "Confusion Matrix: Shows correct and incorrect predictions "
        "for both classes."
    )

elif menu == "Feature Importance":

    st.title("⭐ Feature Importance")

    st.write(
        "Understand which input variables influence the model."
    )

    model_object = selected_model.named_steps["model"]

    if hasattr(model_object, "feature_importances_"):

        importance_values = model_object.feature_importances_

    elif hasattr(model_object, "coef_"):

        importance_values = np.abs(
            model_object.coef_[0]
        )

    else:

        st.warning("Feature importance is unavailable.")
        st.stop()

    importance_df = pd.DataFrame({
        "Feature": FEATURES,
        "Importance": importance_values
    }).sort_values(
        "Importance",
        ascending=False
    )

    st.dataframe(
        importance_df,
        use_container_width=True
    )

    fig, ax = plt.subplots()

    sns.barplot(
        data=importance_df,
        x="Importance",
        y="Feature",
        ax=ax
    )

    ax.set_title("Feature Importance Ranking")

    st.pyplot(fig)
    plt.close(fig)

    st.info(
        "Higher importance indicates a greater contribution to "
        "the model's predictions. It does not prove causation."
    )

elif menu == "Credit Prediction":

    st.title("🔍 Credit Default Prediction")

    st.write(
        "Enter applicant information to estimate credit default risk."
    )

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            age = st.number_input(
                "Age",
                min_value=18,
                max_value=100,
                value=30
            )

            income = st.number_input(
                "Annual Income",
                min_value=0.0,
                value=500000.0,
                step=10000.0
            )

            loan = st.number_input(
                "Loan Amount",
                min_value=0.0,
                value=200000.0,
                step=10000.0
            )

        with col2:

            credit_score = st.number_input(
                "Credit Score",
                min_value=300,
                max_value=900,
                value=700
            )

            employment_years = st.number_input(
                "Employment Years",
                min_value=0,
                max_value=60,
                value=5
            )

        submit = st.form_submit_button(
            "Predict Credit Risk",
            use_container_width=True
        )

    if submit:

        values = {
            "Age": age,
            "Annual_Income": income,
            "Loan_Amount": loan,
            "Credit_Score": credit_score,
            "Employment_Years": employment_years
        }

        prediction, probability, risk = get_prediction(
            selected_model,
            values
        )

        save_history(
            values,
            prediction,
            probability,
            risk,
            selected_model_name
        )

        st.divider()

        st.subheader("Prediction Result")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Default Probability",
            f"{probability:.2f}%"
        )

        c2.metric(
            "Risk Category",
            risk
        )

        c3.metric(
            "Prediction",
            "Default" if prediction == 1 else "No Default"
        )

        st.progress(
            min(max(probability / 100, 0.0), 1.0)
        )

        if risk == "Low Risk":
            st.success("The model estimates a relatively low default probability.")

        elif risk == "Medium Risk":
            st.warning("The model estimates a medium default probability.")

        else:
            st.error("The model estimates a high default probability.")

        st.caption(
            "Risk bands used in this educational demo: below 30% = Low, "
            "30% to below 60% = Medium, 60% or above = High."
        )

        st.info(
            "Prediction 1 = Default. Prediction 0 = No Default. "
            "These are model estimates, not guaranteed outcomes."
        )

        if PDF_AVAILABLE:

            pdf_file = create_pdf_report(
                values,
                prediction,
                probability,
                risk
            )

            st.download_button(
                "📄 Download PDF Report",
                data=pdf_file,
                file_name="credit_scoring_report.pdf",
                mime="application/pdf"
            )

        else:

            st.warning(
                "PDF library is unavailable. Install reportlab to enable PDF reports."
            )

elif menu == "Prediction History":

    st.title("📜 Prediction History")

    st.write(
        "View the predictions performed during the current app session."
    )

    if len(st.session_state.history) == 0:

        st.info(
            "No prediction history available. "
            "Make a prediction first from Credit Prediction."
        )

    else:

        history_df = pd.DataFrame(
            st.session_state.history
        )

        total_predictions = len(history_df)

        high_risk = int(
            (history_df["Risk Level"] == "High Risk").sum()
        )

        low_risk = int(
            (history_df["Risk Level"] == "Low Risk").sum()
        )

        c1, c2, c3 = st.columns(3)

        c1.metric("Total Predictions", total_predictions)
        c2.metric("High Risk Cases", high_risk)
        c3.metric("Low Risk Cases", low_risk)

        st.caption(
            "Total Predictions: Number of predictions made in this session."
        )

        st.caption(
            "High Risk Cases: Predictions with estimated default probability of 60% or more."
        )

        st.caption(
            "Low Risk Cases: Predictions with estimated default probability below 30%."
        )

        st.divider()

        st.subheader("Prediction Records")

        st.dataframe(
            history_df,
            use_container_width=True
        )

        st.caption(
            "Date = prediction time | Prediction = 1 means Default, "
            "0 means No Default | Default Probability = estimated probability "
            "of class 1 | Risk Level = demo risk category | Model = selected ML model."
        )

        csv_history = history_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "⬇️ Download Prediction History",
            data=csv_history,
            file_name="prediction_history.csv",
            mime="text/csv"
        )

        if st.button("Clear Prediction History"):

            st.session_state.history = []

            st.rerun()

elif menu == "CSV Bulk Prediction":

    st.title("📁 CSV Bulk Prediction")

    st.write(
        "Upload a CSV file containing multiple customers "
        "to generate predictions in bulk."
    )

    st.info(
        "Your CSV must contain these five columns: "
        "Age, Annual_Income, Loan_Amount, Credit_Score, Employment_Years"
    )

    uploaded_file = st.file_uploader(
        "Upload Customer CSV",
        type=["csv"]
    )

    if uploaded_file is not None:

        bulk_data = pd.read_csv(uploaded_file)

        missing_features = [
            col for col in FEATURES
            if col not in bulk_data.columns
        ]

        if missing_features:

            st.error(
                "Missing columns: " + ", ".join(missing_features)
            )

        else:

            st.subheader("Uploaded Data")

            st.dataframe(
                bulk_data.head(10),
                use_container_width=True
            )

            if st.button("Generate Bulk Predictions"):

                bulk_input = bulk_data[FEATURES].copy()

                for col in FEATURES:
                    bulk_input[col] = pd.to_numeric(
                        bulk_input[col],
                        errors="coerce"
                    )

                predictions = selected_model.predict(
                    bulk_input
                )

                probabilities = (
                    selected_model.predict_proba(bulk_input)[:, 1] * 100
                )

                output = bulk_data.copy()

                output["Prediction"] = predictions

                output["Default Probability (%)"] = np.round(
                    probabilities, 2
                )

                output["Risk Level"] = [
                    get_risk_level(p)
                    for p in probabilities
                ]

                output["Prediction Result"] = [
                    "Default" if p == 1 else "No Default"
                    for p in predictions
                ]

                st.session_state.bulk_output = output

                st.success(
                    "Bulk predictions generated successfully!"
                )

            if "bulk_output" in st.session_state:

                st.subheader("Bulk Prediction Results")

                st.dataframe(
                    st.session_state.bulk_output,
                    use_container_width=True
                )

                csv_output = (
                    st.session_state.bulk_output
                    .to_csv(index=False)
                    .encode("utf-8")
                )

                st.download_button(
                    "⬇️ Download Bulk Prediction Results",
                    data=csv_output,
                    file_name="credit_bulk_predictions.csv",
                    mime="text/csv"
                )

st.divider()

st.caption(
    "Credit Scoring System | Machine Learning Project | "
    "Educational use only"
)


