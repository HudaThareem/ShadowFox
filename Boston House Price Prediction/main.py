#Import Libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score,mean_squared_error
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("HousingData.csv")

# Fill missing values
df = df.fillna(df.mean())

# Correlation matrix
#Exploratory data Analysis(EDA)
correlation = df.corr()

print("\nCORRELATION MATRIX:\n")
print(correlation["MEDV"].sort_values(ascending=False))

# Separate features and target
X = df.drop("MEDV", axis=1)
y = df["MEDV"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

#LINEAR REGRESSION MODEL

# Create model
model = LinearRegression()

# Train model
model.fit(X_train, y_train)

# Make predictions
predictions = model.predict(X_test)

# Compare predictions with actual values
comparison = pd.DataFrame({
    "Actual Price": y_test,
    "Predicted Price": predictions
})

print("\nACTUAL VS PREDICTED:\n")
print(comparison.head())

# Evaluate model
mae = mean_absolute_error(y_test, predictions)

mse = mean_squared_error(y_test,predictions)

rmse = mse ** 0.5

r2 = r2_score(y_test, predictions)

#-----------------------------------------------
#RANDOM FOREST REGRESSION MODEL

#Create model
rf_model = RandomForestRegressor(
    n_estimators = 100,
    random_state=42
)

#Train Model
rf_model.fit(X_train,y_train)

#Make Predictions
rf_predictions = rf_model.predict(X_test)

#Comapare Predictions
rf_comparison =pd.DataFrame({
        "Actual Price":y_test,
        "Random Forest Predictions":rf_predictions
})

print("\nRANDOM FOREST PREDICTIONS:\n")
print(rf_comparison.head())

# Evaluate Random Forest model
rf_mae = mean_absolute_error(y_test, rf_predictions)

rf_mse = mean_squared_error(y_test, rf_predictions)

rf_rmse = rf_mse ** 0.5

rf_r2 = r2_score(y_test, rf_predictions)



# Feature Importance

importance = rf_model.feature_importances_

feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": importance
})

# Sort values
feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nFEATURE IMPORTANCE:\n")
print(feature_importance)

# Feature Importance Graph

plt.bar(
    feature_importance["Feature"],
    feature_importance["Importance"]
)

plt.xlabel("Features")
plt.ylabel("Importance")

plt.title("Feature Importance in Random Forest")

plt.xticks(rotation=45)

plt.show()

# Model Comparison

comparison_table = pd.DataFrame({
    "Model": ["Linear Regression", "Random Forest"],
    
    "MAE": [
        mae,
        rf_mae
    ],
    
    "RMSE": [
        rmse,
        rf_rmse
    ],
    
    "R2 Score": [
        r2,
        rf_r2
    ]
})

print("\nMODEL COMPARISON:\n")
print(comparison_table)

#---------------------------------------
#DATA VISUALIZATION
# Actual vs Predicted Scatter Plot 

plt.scatter(y_test, predictions)

plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")

plt.title("Actual vs Predicted House Prices")

plt.show()


#------------------------------------------------
#DATA VISUALIZATION of Random Forest Regression Model

plt.scatter(y_test,rf_predictions)
plt.xlabel("Actual Prices")
plt.ylabel("Random forest Predicted Prices")
plt.title("Random Forest: Actual vs Predicted Prices")
plt.show()