
# Financial Fraud Detection & Risk Analytics

An intelligent machine learning-based platform designed to identify suspicious financial transactions, analyze fraud patterns, predict fraud risks, and generate alerts through an interactive Streamlit dashboard.

## Project Overview

Financial fraud is a major challenge in digital payment systems. This project uses machine learning and data analytics to analyze financial transactions and identify potentially fraudulent activities.

The system combines supervised and unsupervised machine learning approaches with an interactive dashboard to support fraud analysis and risk monitoring.

## Key Features

- Financial transaction data preprocessing and cleaning
- Exploratory Data Analysis (EDA)
- Feature engineering and transformation
- Multiple machine learning model training
- Ensemble-based fraud prediction
- Fraud probability and risk classification
- Transaction pattern analysis
- SQLite-based ETL pipeline
- Fraud alert generation and history
- Interactive Streamlit dashboard
- Model performance comparison and visualization

## Machine Learning Models

The project evaluates the following algorithms:

1. Logistic Regression
2. Random Forest
3. Gradient Boosting
4. Decision Tree
5. Support Vector Machine (SVM)
6. Isolation Forest
7. XGBoost
8. Soft Voting Ensemble

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn, Streamlit |
| Machine Learning | Scikit-learn, XGBoost |
| Model Storage | Joblib |
| Database | SQLite |
| Dashboard | Streamlit |

## Dataset

The project uses a financial fraud detection dataset containing 5,000 transaction records and 14 original attributes.

- Genuine transactions: 4,518
- Fraudulent transactions: 482
- Fraud percentage: 9.64%

The dataset includes transaction amount, merchant category, payment method, device type, international transaction status, account age, and other transaction-related attributes.

## Project Structure

Financial_Fraud_Detection/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── data/
│   └── fraud_engineered_dataset.csv
│
├── models/
│   ├── ensemble_fraud_model.pkl
│   └── preprocessor.pkl
│
├── reports/
│   ├── model_comparison/
│   │   └── all_models_comparison.csv
│   └── alerts/
│       └── fraud_alerts.csv
│
└── fraud_detection.db

## Dashboard Modules

### 1. Overview
Displays transaction statistics, fraud distribution, average transaction amounts, and recent transaction records.

### 2. Fraud Analytics
Analyzes fraud patterns by payment method, merchant category, device type, and domestic or international transactions. Includes interactive filters.

### 3. Model Performance
Compares machine learning algorithms using accuracy, precision, recall, F1-score, ROC-AUC, and PR-AUC where available.

### 4. Fraud Prediction
Accepts transaction details and generates a fraud probability and risk assessment using the trained ensemble model.

### 5. Fraud Alert History
Displays previous prediction alerts and provides CSV download functionality.

## Model Evaluation

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- PR-AUC
- Confusion Matrix

Because fraud datasets are imbalanced, multiple evaluation metrics are considered rather than relying only on accuracy.

## Installation and Execution

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Financial_Fraud_Detection
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

Windows:

```bash
.venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the application

```bash
python -m streamlit run app.py
```

Open the local URL displayed in the terminal.

## Future Enhancements

- Real-time transaction monitoring
- Automated email and SMS fraud notifications
- Advanced fraud network analysis
- Explainable AI integration
- Model retraining and adaptive learning
- Integration with secure financial data systems

## Disclaimer

This project is developed for educational and demonstration purposes using a dataset. Predictions are model-based risk estimates and should not be treated as confirmed financial fraud decisions.

## Author

Developed as a Financial Fraud Detection and Data Analytics project.
