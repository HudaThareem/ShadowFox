import pandas as pd
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import pickle

df = pd.read_csv("loan_prediction.csv")

# print("Missing values:\n")
# print(df.isnull().sum())

# Drop Loan_ID column
df = df.drop("Loan_ID", axis=1)


# Fill categorical missing values using mode
df["Gender"] = df["Gender"].fillna(df["Gender"].mode()[0])

df["Married"] = df["Married"].fillna(df["Married"].mode()[0])

df["Dependents"] = df["Dependents"].fillna(df["Dependents"].mode()[0])

df["Self_Employed"] = df["Self_Employed"].fillna(df["Self_Employed"].mode()[0])

# Fill numerical missing values using median
df["LoanAmount"] = df["LoanAmount"].fillna(df["LoanAmount"].median())

df["Loan_Amount_Term"] = df["Loan_Amount_Term"].fillna(df["Loan_Amount_Term"].median())

df["Credit_History"] = df["Credit_History"].fillna(df["Credit_History"].median())

# EDA VISUALIZATIONS

# Loan Status Distribution
# fig1 = px.histogram(
#     df,
#     x="Loan_Status",
#     title="Loan Approval Distribution"
# )

# fig1.show()

# Gender Distribution
# fig2 = px.histogram(
#     df,
#     x="Gender",
#     color="Loan_Status",
#     barmode="group",
#     title="Gender vs Loan Status"
# )

# fig2.show()

# Education vs Loan Status
# fig3 = px.histogram(
#     df,
#     x="Education",
#     color="Loan_Status",
#     barmode="group",
#     title="Education vs Loan Status"
# )

# fig3.show()

# Credit History vs Loan Status
# fig4 = px.histogram(
#     df,
#     x="Credit_History",
#     color="Loan_Status",
#     barmode="group",
#     title="Credit History vs Loan Status"
# )

# fig4.show()

# Applicant Income Distribution
# fig5 = px.histogram(
#     df,
#     x="ApplicantIncome",
#     title="Applicant Income Distribution"
# )

# fig5.show()

# FEATURE ENGINEERING

# Create LabelEncoder object
le = LabelEncoder()

# List of categorical columns
categorical_columns = [
    "Gender",
    "Married",
    "Dependents",
    "Education",
    "Self_Employed",
    "Property_Area",
    "Loan_Status"
]

# Apply label encoding
for column in categorical_columns:
    df[column] = le.fit_transform(df[column])

# Display encoded dataset
print(df.head())

# Check datatypes
print(df.info())

# Features
X = df.drop("Loan_Status", axis=1)

# Target
y = df["Loan_Status"]

print("\nFeatures Shape:", X.shape)
print("Target Shape:", y.shape)


# TRAIN TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)


# -----------------------------------------
# LOGISTIC REGRESSION
# -----------------------------------------

# Create model object
lr_model = LogisticRegression(max_iter=1000)

# Train model
lr_model.fit(X_train, y_train)

# Make predictions
lr_predictions = lr_model.predict(X_test)

# Accuracy
lr_accuracy = accuracy_score(y_test, lr_predictions)

print("\nLogistic Regression Accuracy:", lr_accuracy)

# -----------------------------------------
# RANDOM FOREST CLASSIFIER
# -----------------------------------------

# Create model object
rf_model = RandomForestClassifier()

# Train model
rf_model.fit(X_train, y_train)

# Make predictions
rf_predictions = rf_model.predict(X_test)

# Accuracy
rf_accuracy = accuracy_score(y_test, rf_predictions)

print("\nRandom Forest Accuracy:", rf_accuracy)


# -----------------------------------------
# MODEL EVALUATION
# -----------------------------------------

# Confusion Matrix
cm = confusion_matrix(y_test, rf_predictions)

print("\nConfusion Matrix:\n")
print(cm)

# Classification Report
cr = classification_report(y_test, rf_predictions)

print("\nClassification Report:\n")
print(cr)


# -----------------------------------------
# SAVE MODEL
# -----------------------------------------

with open("loan_model.pkl", "wb") as file:
    pickle.dump(rf_model, file)

print("\nModel saved successfully!")