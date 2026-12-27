import pandas as pd

data = pd.read_csv("dataset/credit_data.csv")

print("FIRST 5 ROWS:")
print(data.head())

print("\nDATASET INFORMATION:")
print(data.info())

print("\nDATASET SHAPE:")
print(data.shape)

print("\nMISSING VALUES:")
print(data.isnull().sum())

print("\nSTATISTICAL SUMMARY:")
print(data.describe())

import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(8, 5))

sns.histplot(data["Credit_Score"], bins=5, kde=True)

plt.title("Credit Score Distribution")
plt.xlabel("Credit Score")
plt.ylabel("Number of People")

plt.show()

plt.figure(figsize=(8, 5))

sns.scatterplot(
    data=data,
    x="Annual_Income",
    y="Loan_Amount",
    hue="Default"
)

plt.title("Income vs Loan Amount")
plt.xlabel("Annual Income")
plt.ylabel("Loan Amount")

plt.show()

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

X = data[[
    "Age",
    "Annual_Income",
    "Loan_Amount",
    "Credit_Score",
    "Employment_Years"
]]

y = data["Default"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\nTraining data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)

print("\nPreprocessing completed successfully!")

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

log_model = LogisticRegression(random_state=42)

log_model.fit(X_train_scaled, y_train)

log_predictions = log_model.predict(X_test_scaled)

log_accuracy = accuracy_score(y_test, log_predictions)

print("\nLOGISTIC REGRESSION RESULTS")
print("Accuracy:", log_accuracy)

print("\nClassification Report:")
print(classification_report(y_test, log_predictions, zero_division=0))

from sklearn.ensemble import RandomForestClassifier

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train_scaled, y_train)

rf_predictions = rf_model.predict(X_test_scaled)

rf_accuracy = accuracy_score(y_test, rf_predictions)

print("\nRANDOM FOREST RESULTS")

print("Accuracy:", rf_accuracy)

print("\nClassification Report:")

print(classification_report(
    y_test,
    rf_predictions,
    zero_division=0
))

print("\n===== MODEL COMPARISON =====")

print("Logistic Regression Accuracy:", log_accuracy)

print("Random Forest Accuracy:", rf_accuracy)

if log_accuracy > rf_accuracy:
    print("\nLogistic Regression performed better.")

elif rf_accuracy > log_accuracy:
    print("\nRandom Forest performed better.")

else:
    print("\nBoth models have equal accuracy.")

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

cm = confusion_matrix(y_test, log_predictions)

print("\nLogistic Regression Confusion Matrix:")
print(cm)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["No Default", "Default"]
)

display.plot(cmap="Blues")
plt.title("Logistic Regression Confusion Matrix")
plt.show()

import pandas as pd

importance = rf_model.feature_importances_

feature_names = X.columns

importance_data = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance
})

importance_data = importance_data.sort_values(
    by="Importance",
    ascending=False
)

print("\nFEATURE IMPORTANCE:")
print(importance_data)

plt.figure(figsize=(8, 5))

sns.barplot(
    data=importance_data,
    x="Importance",
    y="Feature"
)

plt.title("Feature Importance")
plt.xlabel("Importance Score")
plt.ylabel("Features")

plt.show()

if log_accuracy >= rf_accuracy:
    best_model = log_model
    best_model_name = "Logistic Regression"
else:
    best_model = rf_model
    best_model_name = "Random Forest"

print("\n===== BEST MODEL =====")
print("Selected Model:", best_model_name)
print("Best Accuracy:", max(log_accuracy, rf_accuracy))

import pickle

with open("credit_model.pkl", "wb") as file:
    pickle.dump(best_model, file)

with open("scaler.pkl", "wb") as file:
    pickle.dump(scaler, file)

print("\nModel and Scaler saved successfully!")

print("\n===== CREDIT SCORING PREDICTION =====")

age = float(input("Enter Age: "))
income = float(input("Enter Annual Income: "))
loan = float(input("Enter Loan Amount: "))
credit_score = float(input("Enter Credit Score: "))
employment = float(input("Enter Employment Years: "))

user_data = pd.DataFrame([{
    "Age": age,
    "Annual_Income": income,
    "Loan_Amount": loan,
    "Credit_Score": credit_score,
    "Employment_Years": employment
}])

user_data_scaled = scaler.transform(user_data)

prediction = best_model.predict(user_data_scaled)

if prediction[0] == 1:
    print("\nPrediction: Default")
else:
    print("\nPrediction: No Default")