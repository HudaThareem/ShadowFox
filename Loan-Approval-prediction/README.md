# Loan Approval Prediction

## Project Overview

This project is a Machine Learning web application that predicts whether a loan application will be approved or rejected based on applicant details such as income, education, employment status, credit history, and loan amount.

The project was developed using Python, scikit-learn, and Streamlit.


## Technologies Used

- Python
- pandas
- numpy
- scikit-learn
- matplotlib
- seaborn
- Streamlit
- pickle


## Machine Learning Models Used

### 1. Logistic Regression
- Accuracy: 78.86%

### 2. Random Forest Classifier
- Accuracy: 76.42%



## Dataset Features

The dataset contains the following features:

- Gender
- Married
- Dependents
- Education
- Self Employed
- Applicant Income
- Coapplicant Income
- Loan Amount
- Loan Amount Term
- Credit History
- Property Area

Target Variable:
- Loan_Status

## Dataset Analysis and Insights

The dataset contains historical loan application records with applicant details such as gender, marital status, education, employment status, applicant income, loan amount, credit history, and property area.

Exploratory Data Analysis (EDA) was performed to understand the distribution of applicants and identify factors influencing loan approval.

### Key Insights from EDA

- Most loan applications in the dataset were approved.
- Applicants with a good credit history had a significantly higher chance of loan approval.
- Married applicants showed a slightly higher approval rate compared to unmarried applicants.
- Graduate applicants received more loan approvals than non-graduates.
- Applicants from semiurban and urban areas had higher approval rates than rural applicants.
- Higher applicant income and stable financial history positively influenced loan approval chances.
- Credit history was identified as one of the most important factors affecting loan approval prediction.

The analysis helped in understanding feature relationships and preparing the dataset for machine learning model training.

## Project Workflow

1. Data Collection
2. Data Cleaning
3. Handling Missing Values
4. Exploratory Data Analysis (EDA)
5. Feature Engineering
6. Encoding Categorical Data
7. Train-Test Split
8. Model Training
9. Model Evaluation
10. Model Deployment using Streamlit


## Evaluation Metrics

The following evaluation metrics were used:

- Accuracy Score
- Confusion Matrix
- Classification Report



## Streamlit Web App

The Streamlit application allows users to:
- Enter applicant details
- Predict loan approval status instantly



## Model Findings, Performance, and Limitations

Two machine learning models were trained and evaluated for loan approval prediction:

### Logistic Regression
- Accuracy: 78.86%

### Random Forest Classifier
- Accuracy: 76.42%

Among the two models, Logistic Regression performed slightly better on the given dataset. This suggests that the dataset contains relatively simple and linearly separable patterns, making Logistic Regression effective for classification.

The evaluation metrics and confusion matrix revealed that the model was highly effective at identifying approved loans. The recall score for approved applications was very high, indicating that the model successfully detected most eligible applicants.

However, the model also produced some false positives, where loans were predicted as approved even though they were actually rejected. In real-world banking systems, such errors can be risky because they may lead to approval of financially unstable applicants.

### Key Findings

- Credit history was the most influential factor affecting loan approval.
- Applicants with higher income and stable financial records had better approval chances.
- Logistic Regression achieved better overall performance than Random Forest on this dataset.
- The dataset appeared moderately imbalanced, with more approved loans than rejected loans.

### Limitations

- The dataset size was relatively small, which may limit model generalization.
- Feature scaling was not applied, causing convergence warnings in Logistic Regression.
- Hyperparameter tuning was not performed.
- The Streamlit application currently uses a basic user interface.
- The model may not perform equally well on completely new or real-world banking datasets.

Despite these limitations, the project successfully demonstrates a complete machine learning workflow including preprocessing, training, evaluation, and deployment.



## Future Improvements

- Feature Scaling
- Hyperparameter Tuning
- Better UI Design
- Online Deployment
- Advanced ML Models
