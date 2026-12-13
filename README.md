# Customer Churn Prediction

## Project Overview
Customer Churn Prediction is a Machine Learning project that predicts whether a customer is likely to leave a company's services. The project uses customer demographic information, service details, and billing data to identify potential customer churn.

An interactive web application is developed using Streamlit to make predictions based on customer inputs.

## Problem Statement
Customer churn is a major challenge for businesses because losing customers can affect revenue and growth. This project aims to identify customers who are likely to discontinue their services using Machine Learning techniques.

## Project Objectives
- Analyze customer data to understand churn patterns.
- Perform Exploratory Data Analysis (EDA).
- Clean and preprocess the dataset.
- Apply different Machine Learning algorithms.
- Compare model performance using accuracy.
- Develop an interactive Streamlit application for predictions.

## Dataset
**Dataset:** Telco Customer Churn

The dataset contains customer information, including:
- Customer demographics
- Internet and phone services
- Contract details
- Payment methods
- Monthly and total charges
- Customer churn status

Dataset file: `WA_Fn-UseC_-Telco-Customer-Churn.csv`

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Jupyter Notebook

## Machine Learning Algorithms
The following algorithms were implemented and evaluated:

- Logistic Regression
- Decision Tree
- Random Forest
- Support Vector Machine (SVM)
- K-Nearest Neighbors (KNN)
- XGBoost

## Model Performance

| Algorithm | Accuracy |
|---|---:|
| Logistic Regression | 80.99% |
| XGBoost | 80.81% |
| SVM | 80.19% |
| Random Forest | 79.86% |
| KNN | 76.49% |
| Decision Tree | 72.42% |

Logistic Regression achieved the highest accuracy among the evaluated models.

## Streamlit Application
The project includes an interactive Streamlit application where users can:

- Enter customer information.
- Select subscribed services.
- Provide billing and contract details.
- Generate customer churn predictions.
- View the prediction result and churn probability.

## Project Structure

```text
Customer-Churn-Prediction/
│
├── README.md
├── app.py
├── requirements.txt
├── .gitignore
│
├── dataset/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
│
├── notebooks/
│   └── Customer_Churn_Prediction.ipynb
│
└── models/
    ├── Customer_Churn_model.pkl
    ├── Customer_Churn_scaler.pkl
    └── Customer_Churn_columns.pkl
```

## Installation and Execution

### 1. Clone the Repository

```bash
git clone https://github.com/dixitsakshi543-cmd/Customer-Churn-Prediction.git
```

### 2. Navigate to the Project Directory

```bash
cd Customer-Churn-Prediction
```

### 3. Install Required Libraries

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Application

```bash
streamlit run app.py
```

## Conclusion
This project demonstrates the application of Machine Learning in identifying customers who may discontinue a service. It combines data analysis, preprocessing, model comparison, and an interactive web application to support customer retention analysis.

---

**GitHub Repository:** https://github.com/dixitsakshi543-cmd/Customer-Churn-Prediction

**Developed using Python, Machine Learning, and Streamlit.**
