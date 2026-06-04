# AI Credit Scoring and Loan Recommendation System

An explainable AI system that predicts credit scores using CatBoost, provides SHAP-based explanations, and generates loan recommendations based on financial risk analysis.

---

## Overview

Financial institutions rely on credit scoring systems to evaluate an individual's financial reliability and determine loan eligibility.

This project implements an explainable AI-based credit scoring model that predicts credit scores and provides interpretable insights into the factors affecting those scores. It also includes a loan recommendation engine based on risk assessment.

---

## Features

* Credit Score Prediction
* Explainable AI using SHAP
* Feature Engineering
* Risk Analysis
* Loan Recommendation Logic
* Synthetic Financial Data Generation
* CatBoost Regression Model

---

## Technologies Used

* Python
* NumPy
* Pandas
* Matplotlib
* Scikit-learn
* CatBoost
* SHAP

---

## Workflow

### 1. Data Generation

Synthetic financial records are generated containing information such as:

* Income
* GST Compliance
* Loan History
* Transaction Volume
* Financial Risk Indicators

---

### 2. Feature Engineering

Additional features are created to improve model performance.

Examples:

* Risk Interaction Features
* Income-GST Relationships
* Financial Stability Indicators

---

### 3. Model Training

A CatBoost Regressor is trained to predict credit scores.

```python
CatBoostRegressor()
```

---

### 4. Explainable AI

SHAP values are used to identify which factors influence the predicted credit score.

```python
shap.Explainer(model)
```

---

### 5. Loan Recommendation

Based on:

* Credit Score
* Risk Profile
* Financial Stability

the system recommends suitable loan options.

---

## Machine Learning Concepts Used

* Regression
* Feature Engineering
* Explainable AI
* Credit Risk Analysis
* CatBoost
* SHAP

---

## Project Structure

```text
ai-credit-scoring-system/
│
├── ai_credit_scoring.ipynb
├── README.md
└── requirements.txt
```

---

## Future Improvements

* Streamlit Dashboard
* FastAPI Backend
* Real-Time Credit Scoring
* User Interface for Financial Analysis
* Cloud Deployment
* Integration with Real Financial Data

---

## Learning Outcomes

Through this project, I learned:

* Explainable AI
* Credit Risk Modeling
* CatBoost Algorithms
* Feature Engineering
* Financial Data Analysis
* SHAP Interpretability

---

## Author

Dhananjay Divekar
