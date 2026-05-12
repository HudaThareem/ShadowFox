# BOSTON HOUSE PRICE PREDICTION

# Project Overview
This Project predicts Boston house prices using Machine Learning models such as Linear Regression and Random Forest Regressor

The dataset contains housing-related features such as:
- Crime rate
- Number of rooms
- Pollution levels
- Property tax
- Student-teacher ratio
- Distance from employment centers
- Accessibility to highways
- Age of houses
- Residential zoning information
- Industrial area proportion
- Percentage of lower-income population
- River proximity information

Target variable:
- MEDV (Median house price)

Technologies used
- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn

# Workflow
1. Data Loading
2. Exploratory Data Analysis (EDA)
3. Handling Missing Values
4. Correlation Analysis
5. Data Visualization
6. Train-Test Split
7. Linear Regression Model
8. Random Forest Regression Model
9. Model Evaluation and Comparison

# Data Visualization
The project includes:
- Actual vs Predicted Price graphs
- Feature Importance visualization

# Model Evaluation

The performance of both regression models was evaluated using:
- MAE (Mean Absolute Error)
- RMSE (Root Mean Squared Error)
- R² Score

| Model | MAE | RMSE | R² Score |
|---|---|---|---|
| Linear Regression | 3.15 | 5.00 | 0.66 |
| Random Forest Regressor | 2.06 | 2.87 | 0.89 |

# Observations
- Random Forest Regressor achieved significantly lower error values compared to Linear Regression.
- The R² score improved from 0.66 to 0.89, indicating much better predictive performance.
- Random Forest handled complex and nonlinear relationships in the dataset more effectively.
- Linear Regression performed reasonably well but struggled with some extreme house prices.

# Conclusion
Random Forest Regressor performed significantly better than Linear Regression for this dataset.

The model achieved:
- lower prediction errors
- better generalization
- higher R² score

This improvement was possible because Random Forest can capture nonlinear relationships and complex feature interactions more effectively than Linear Regression.