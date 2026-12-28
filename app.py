import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

st.set_page_config(
    page_title="Credit Scoring Dashboard",
    page_icon="💳",
    layout="wide"
)

st.markdown("""
<style>

.stApp {
    background-color: #F4F7FC;
    color: #172554;
}

h1, h2, h3, h4 {
    color: #14213D !important;
}

p, label {
    color: #334155;
}

[data-testid="stSidebar"] {
    background-color: #14213D;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span {
    color: white !important;
}

div[data-testid="stMetric"] {
    background-color: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #DCE4F0;
}

div[data-testid="stMetric"] label {
    color: #475569 !important;
}

div[data-testid="stMetricValue"] {
    color: #14213D !important;
}

.stButton > button,
.stFormSubmitButton > button {
    background-color: #2563EB;
    color: white !important;
    border-radius: 8px;
    border: none;
    padding: 10px 20px;
}

[data-testid="stDataFrame"] {
    background-color: white;
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():

    return pd.read_csv("dataset/credit_data.csv")


data = load_data()

features = [
    "Age",
    "Annual_Income",
    "Loan_Amount",
    "Credit_Score",
    "Employment_Years"
]

required_columns = features + ["Default"]

missing_columns = [
    col for col in required_columns
    if col not in data.columns
]

if missing_columns:
    st.error(f"Missing dataset columns: {missing_columns}")
    st.stop()

if data[required_columns].isnull().any().any():
    st.error(
        "Missing values detected in model columns. "
        "Please clean the dataset before model training."
    )
    st.stop()

X = data[features]
y = data["Default"]

@st.cache_resource
def load_saved_model():

    with open("credit_model.pkl", "rb") as f:
        saved_model = pickle.load(f)

    with open("scaler.pkl", "rb") as f:
        saved_scaler = pickle.load(f)

    return saved_model, saved_scaler


try:

    model, scaler = load_saved_model()

except Exception as e:

    st.error(f"Could not load saved model or scaler: {e}")
    st.stop()

@st.cache_resource
def train_models():

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y
    )

    evaluation_scaler = StandardScaler()

    X_train_scaled = evaluation_scaler.fit_transform(X_train)
    X_test_scaled = evaluation_scaler.transform(X_test)

    log_model = LogisticRegression(random_state=42)

    rf_model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    log_model.fit(X_train_scaled, y_train)
    rf_model.fit(X_train_scaled, y_train)

    log_pred = log_model.predict(X_test_scaled)
    rf_pred = rf_model.predict(X_test_scaled)

    return (
        log_model,
        rf_model,
        y_test,
        log_pred,
        rf_pred,
        accuracy_score(y_test, log_pred),
        accuracy_score(y_test, rf_pred)
    )


(
    log_model,
    rf_model,
    y_test,
    log_pred,
    rf_pred,
    log_accuracy,
    rf_accuracy
) = train_models()

if log_accuracy >= rf_accuracy:

    best_model_name = "Logistic Regression"
    best_accuracy = log_accuracy

else:

    best_model_name = "Random Forest"
    best_accuracy = rf_accuracy

st.sidebar.title("💳 Credit Scoring")

st.sidebar.write("Machine Learning Dashboard")

st.sidebar.markdown("---")

menu = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Dataset Analysis",
        "Data Visualization",
        "Model Performance",
        "Feature Importance",
        "Credit Prediction"
    ]
)

st.sidebar.markdown("---")

st.sidebar.caption("Credit Scoring ML Project")

if menu == "Home":

    st.title("💳 Credit Scoring Dashboard")

    st.write(
        "Machine Learning Based Credit Default Prediction System"
    )

    st.markdown("---")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Total Customers", len(data))

    with col2:
        st.metric("Total Features", len(features))

    with col3:
        st.metric(
            "Missing Values",
            int(data.isnull().sum().sum())
        )

    with col4:
        st.metric(
            "Default Cases",
            int((data["Default"] == 1).sum())
        )

    st.markdown("---")

    st.subheader("Project Overview")

    st.write("""
    This Credit Scoring System uses Machine Learning
    algorithms to predict customer loan default risk.

    **Machine Learning Algorithms:**

    - Logistic Regression
    - Random Forest Classifier

    The system analyses customer information such as
    annual income, loan amount, credit score and age.
    """)

    st.subheader("Best Performing Model")

    st.success(
        f"{best_model_name} | Accuracy: {best_accuracy:.2%}"
    )

    st.subheader("Dataset Preview")

    st.dataframe(
        data.head(),
        use_container_width=True
    )

elif menu == "Dataset Analysis":

    st.title("📊 Dataset Analysis")

    st.subheader("First 5 Rows")

    st.dataframe(
        data.head(),
        use_container_width=True
    )

    st.subheader("Dataset Shape")

    st.write(f"Rows: {data.shape[0]}")
    st.write(f"Columns: {data.shape[1]}")

    st.subheader("Dataset Information")

    info = pd.DataFrame({
        "Column": data.columns,
        "Data Type": data.dtypes.astype(str).values,
        "Non-Null Count": data.notnull().sum().values
    })

    st.dataframe(info, use_container_width=True)

    st.subheader("Missing Values")

    st.dataframe(
        data.isnull().sum().rename("Missing Values")
    )

    st.subheader("Statistical Summary")

    st.dataframe(
        data.describe(),
        use_container_width=True
    )

    st.subheader("Preprocessing")

    st.success("Dataset validation completed successfully.")

    st.write("Training records:", int(len(data) * 0.75))
    st.write("Testing records:", len(data) - int(len(data) * 0.75))

    st.write("Feature scaling: StandardScaler")
    st.write("Train-test split: 75% / 25%")

elif menu == "Data Visualization":

    st.title("📈 Data Visualization")

    st.subheader("Credit Score Distribution")

    fig, ax = plt.subplots(figsize=(9, 5))

    sns.histplot(
        data=data,
        x="Credit_Score",
        bins=5,
        kde=True,
        ax=ax
    )

    ax.set_title("Credit Score Distribution")
    ax.set_xlabel("Credit Score")
    ax.set_ylabel("Number of Customers")

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Income vs Loan Amount")

    fig, ax = plt.subplots(figsize=(9, 5))

    sns.scatterplot(
        data=data,
        x="Annual_Income",
        y="Loan_Amount",
        hue="Default",
        ax=ax
    )

    ax.set_title("Income vs Loan Amount")
    ax.set_xlabel("Annual Income")
    ax.set_ylabel("Loan Amount")

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Default Distribution")

    fig, ax = plt.subplots(figsize=(7, 4))

    sns.countplot(
        data=data,
        x="Default",
        ax=ax
    )

    ax.set_title("Customer Default Distribution")

    st.pyplot(fig)
    plt.close(fig)

elif menu == "Model Performance":

    from sklearn.pipeline import Pipeline
    from sklearn.model_selection import (
        train_test_split,
        StratifiedKFold,
        cross_val_score
    )
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        f1_score,
        roc_auc_score,
        classification_report,
        confusion_matrix,
        ConfusionMatrixDisplay,
        roc_curve
    )

    import matplotlib.pyplot as plt
    import pandas as pd
    import numpy as np

    st.title("Model Performance Analysis")

    st.write(
        "Evaluate and compare Logistic Regression and "
        "Random Forest models for Credit Default Prediction."
    )

    st.divider()

    # DATA SPLITTING
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y
    )

    # MODEL CREATION
    log_model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        ))
    ])

    rf_model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42
        ))
    ])

    # MODEL TRAINING
    with st.spinner("Training models..."):
        log_model.fit(X_train, y_train)
        rf_model.fit(X_train, y_train)

    # PREDICTIONS
    log_pred = log_model.predict(X_test)
    rf_pred = rf_model.predict(X_test)

    log_prob = log_model.predict_proba(X_test)[:, 1]
    rf_prob = rf_model.predict_proba(X_test)[:, 1]

    # METRICS
    def evaluate_model(y_true, prediction, probability):

        return {
            "Accuracy": accuracy_score(y_true, prediction),
            "Precision": precision_score(
                y_true, prediction, zero_division=0
            ),
            "Recall": recall_score(
                y_true, prediction, zero_division=0
            ),
            "F1-Score": f1_score(
                y_true, prediction, zero_division=0
            ),
            "ROC-AUC": roc_auc_score(y_true, probability)
        }

    log_metrics = evaluate_model(
        y_test, log_pred, log_prob
    )

    rf_metrics = evaluate_model(
        y_test, rf_pred, rf_prob
    )

    # MODEL COMPARISON
    st.subheader("Model Comparison")

    comparison = pd.DataFrame({
        "Logistic Regression": log_metrics,
        "Random Forest": rf_metrics
    })

    st.dataframe(
        comparison.style.format("{:.3f}"),
        use_container_width=True
    )

    # KPI METRICS
    st.subheader("Performance Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Logistic Accuracy",
        f"{log_metrics['Accuracy']:.2%}"
    )

    col2.metric(
        "Random Forest Accuracy",
        f"{rf_metrics['Accuracy']:.2%}"
    )

    col3.metric(
        "Logistic F1-Score",
        f"{log_metrics['F1-Score']:.3f}"
    )

    col4.metric(
        "Random Forest F1-Score",
        f"{rf_metrics['F1-Score']:.3f}"
    )

    st.divider()

    # CLASSIFICATION REPORTS
    st.subheader("Classification Reports")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Logistic Regression")

        log_report = classification_report(
            y_test,
            log_pred,
            output_dict=True,
            zero_division=0
        )

        log_report_df = pd.DataFrame(
            log_report
        ).transpose()

        st.dataframe(
            log_report_df.round(3),
            use_container_width=True
        )

    with col2:
        st.markdown("### Random Forest")

        rf_report = classification_report(
            y_test,
            rf_pred,
            output_dict=True,
            zero_division=0
        )

        rf_report_df = pd.DataFrame(
            rf_report
        ).transpose()

        st.dataframe(
            rf_report_df.round(3),
            use_container_width=True
        )

    st.divider()

    # CONFUSION MATRICES
    st.subheader("Confusion Matrix")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Logistic Regression")

        fig, ax = plt.subplots(figsize=(5, 4))

        ConfusionMatrixDisplay.from_predictions(
            y_test,
            log_pred,
            ax=ax,
            cmap="Blues",
            colorbar=False
        )

        ax.set_title("Logistic Regression")
        st.pyplot(fig)
        plt.close(fig)

    with col2:
        st.markdown("### Random Forest")

        fig, ax = plt.subplots(figsize=(5, 4))

        ConfusionMatrixDisplay.from_predictions(
            y_test,
            rf_pred,
            ax=ax,
            cmap="Greens",
            colorbar=False
        )

        ax.set_title("Random Forest")
        st.pyplot(fig)
        plt.close(fig)

    st.divider()

    # ROC CURVE
    st.subheader("ROC Curve Comparison")

    fig, ax = plt.subplots(figsize=(8, 5))

    log_fpr, log_tpr, _ = roc_curve(y_test, log_prob)
    rf_fpr, rf_tpr, _ = roc_curve(y_test, rf_prob)

    ax.plot(
        log_fpr,
        log_tpr,
        label=f"Logistic Regression (AUC = {log_metrics['ROC-AUC']:.3f})"
    )

    ax.plot(
        rf_fpr,
        rf_tpr,
        label=f"Random Forest (AUC = {rf_metrics['ROC-AUC']:.3f})"
    )

    ax.plot([0, 1], [0, 1], linestyle="--")

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend()

    st.pyplot(fig)
    plt.close(fig)

    st.divider()

    # CROSS VALIDATION
    st.subheader("5-Fold Cross Validation")

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    with st.spinner("Performing cross validation..."):

        log_cv = cross_val_score(
            log_model,
            X,
            y,
            cv=cv,
            scoring="f1",
            n_jobs=-1
        )

        rf_cv = cross_val_score(
            rf_model,
            X,
            y,
            cv=cv,
            scoring="f1",
            n_jobs=-1
        )

    cv_results = pd.DataFrame({
        "Logistic Regression": log_cv,
        "Random Forest": rf_cv
    })

    st.dataframe(
        cv_results.round(3),
        use_container_width=True
    )

    cv_col1, cv_col2 = st.columns(2)

    cv_col1.metric(
        "Logistic CV Mean F1",
        f"{log_cv.mean():.3f}"
    )

    cv_col2.metric(
        "Random Forest CV Mean F1",
        f"{rf_cv.mean():.3f}"
    )

    st.divider()

    # BEST MODEL
    st.subheader("Best Model")

    if rf_metrics["F1-Score"] > log_metrics["F1-Score"]:
        best_name = "Random Forest"
        best_score = rf_metrics["F1-Score"]
    else:
        best_name = "Logistic Regression"
        best_score = log_metrics["F1-Score"]

    st.success(f"Best Model: {best_name}")

    st.metric(
        "Best Model F1-Score",
        f"{best_score:.3f}"
    )

    st.caption(
        "Model selection is based on test-set F1-Score. "
        "Check Default-class Recall as well before interpreting "
        "credit risk performance."
    )

elif menu == "Feature Importance":

    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    import pandas as pd
    import matplotlib.pyplot as plt

    st.title("Feature Importance Analysis")

    st.write(
        "Identify which financial factors contribute most "
        "to Credit Default Prediction."
    )

    st.divider()

    # CHECK DATA
    if X is None or y is None:
        st.error("Dataset is not available.")
        st.stop()

    # TRAIN RANDOM FOREST MODEL
    with st.spinner("Calculating feature importance..."):

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.25,
            random_state=42,
            stratify=y
        )

        importance_model = RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42
        )

        importance_model.fit(X_train, y_train)

    # FEATURE IMPORTANCE DATAFRAME
    importance_df = pd.DataFrame({
        "Feature": X.columns,
        "Importance": importance_model.feature_importances_
    })

    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    )

    # DISPLAY TABLE
    st.subheader("Feature Importance Scores")

    st.dataframe(
        importance_df.style.format({
            "Importance": "{:.4f}"
        }),
        use_container_width=True
    )

    st.divider()

    # FEATURE IMPORTANCE GRAPH
    st.subheader("Feature Importance Visualization")

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.barh(
        importance_df["Feature"],
        importance_df["Importance"]
    )

    ax.set_xlabel("Importance Score")
    ax.set_ylabel("Features")
    ax.set_title("Random Forest Feature Importance")

    ax.invert_yaxis()

    plt.tight_layout()

    st.pyplot(fig)

    plt.close(fig)

    st.divider()

    # TOP FEATURE
    top_feature = importance_df.iloc[0]

    st.subheader("Most Important Feature")

    st.success(
        f"{top_feature['Feature']} "
        f"(Importance: {top_feature['Importance']:.4f})"
    )

    st.info(
        "Higher importance means the feature contributed more "
        "to the Random Forest model's predictions. "
        "It does not establish causation."
    )
elif menu == "Credit Prediction":

    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import f1_score
    import pandas as pd

    st.title("Credit Default Prediction")

    st.write(
        "Predict the possibility of credit default "
        "using Machine Learning."
    )

    st.divider()

    st.subheader("Applicant Financial Details")

    # TRAIN MODELS AND SELECT BEST MODEL
    @st.cache_resource
    def get_best_credit_model():

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.25,
            random_state=42,
            stratify=y
        )

        logistic_model = Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=42
            ))
        ])

        random_forest_model = Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", RandomForestClassifier(
                n_estimators=200,
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=42
            ))
        ])

        logistic_model.fit(X_train, y_train)
        random_forest_model.fit(X_train, y_train)

        log_prediction = logistic_model.predict(X_test)
        rf_prediction = random_forest_model.predict(X_test)

        log_f1 = f1_score(
            y_test, log_prediction, zero_division=0
        )

        rf_f1 = f1_score(
            y_test, rf_prediction, zero_division=0
        )

        if rf_f1 > log_f1:
            return random_forest_model, "Random Forest", rf_f1

        return logistic_model, "Logistic Regression", log_f1

    # INPUT FORM
    with st.form("credit_prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            age = st.number_input(
                "Age",
                min_value=18,
                max_value=100,
                value=25
            )

            income = st.number_input(
                "Annual Income (₹)",
                min_value=0.0,
                value=500000.0,
                step=10000.0
            )

            loan = st.number_input(
                "Loan Amount (₹)",
                min_value=0.0,
                value=200000.0,
                step=10000.0
            )

        with col2:

            score = st.number_input(
                "Credit Score",
                min_value=300,
                max_value=900,
                value=700
            )

            employment = st.number_input(
                "Employment Years",
                min_value=0,
                max_value=60,
                value=3
            )

        submitted = st.form_submit_button(
            "Predict Credit Risk",
            use_container_width=True
        )

    # PREDICTION
    if submitted:

        input_data = pd.DataFrame(
            [[age, income, loan, score, employment]],
            columns=[
                "Age",
                "Annual_Income",
                "Loan_Amount",
                "Credit_Score",
                "Employment_Years"
            ]
        )

        try:

            with st.spinner("Analyzing applicant details..."):

                best_model, model_name, model_f1 = (
                    get_best_credit_model()
                )

                prediction = best_model.predict(input_data)[0]

                probabilities = best_model.predict_proba(
                    input_data
                )[0]

                classes = best_model.classes_

            st.divider()

            st.subheader("Prediction Result")

            st.info(f"Model Used: {model_name}")

            if prediction == 1:

                st.error("High Credit Default Risk")

                st.write(
                    "The model predicts a higher possibility "
                    "of credit default."
                )

            else:

                st.success("Low Credit Default Risk")

                st.write(
                    "The model predicts a lower possibility "
                    "of credit default."
                )

            # PROBABILITY
            st.subheader("Prediction Probability")

            probability_df = pd.DataFrame({
                "Prediction Class": [
                    str(label) for label in classes
                ],
                "Probability (%)": [
                    round(float(p) * 100, 2)
                    for p in probabilities
                ]
            })

            st.dataframe(
                probability_df,
                use_container_width=True
            )

            st.metric(
                "Selected Model Test F1-Score",
                f"{model_f1:.3f}"
            )

            st.caption(
                "This is an educational ML prediction, "
                "not a financial or loan approval decision."
            )

        except Exception as e:

            st.error(f"Prediction Error: {e}")