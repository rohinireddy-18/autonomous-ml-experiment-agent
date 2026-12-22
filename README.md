# Autonomous ML Experiment Agent

## Project Overview

The Autonomous ML Experiment Agent is a machine learning project that automates model experimentation, hyperparameter optimization, performance evaluation, and experiment tracking.

The project uses a Telco Customer Churn dataset to predict whether a customer is likely to leave a telecom service provider.

## Objectives

- Automate machine learning experiments.
- Compare multiple classification algorithms.
- Optimize model hyperparameters.
- Track experiments using MLflow.
- Predict customer churn probability.
- Store prediction history permanently using SQLite.
- Visualize prediction analytics through a Streamlit dashboard.

## Technologies Used

- **Programming Language:** Python
- **Machine Learning:** Scikit-learn, XGBoost, LightGBM
- **Data Processing:** Pandas, NumPy
- **Experiment Tracking:** MLflow
- **Web Application:** Streamlit
- **Database:** SQLite
- **Model Storage:** Joblib
- **Development Environment:** Visual Studio Code

## Machine Learning Algorithms

1. Logistic Regression
2. Random Forest
3. XGBoost
4. LightGBM

## Project Features

### 1. Automated ML Experiments
Generates multiple model configurations and evaluates their performance.

### 2. Hyperparameter Optimization
Tests different hyperparameter combinations to identify a strong-performing model.

### 3. MLflow Tracking
Tracks experiment parameters, performance metrics, and model runs.

### 4. Customer Churn Prediction
Accepts customer information and predicts churn probability.

### 5. Prediction History
Stores customer predictions permanently in an SQLite database.

### 6. Analytics Dashboard
Displays:
- Total predictions
- Average churn probability
- Customers likely to churn
- Customers likely to stay
- Churn distribution chart

### 7. CSV Export
Allows users to download prediction history.

## Model Performance

Best recorded test results:

| Metric | Score |
|---|---:|
| F1 Score | 0.6373 |
| ROC-AUC | 0.8488 |
| Precision | 0.5323 |
| Recall | 0.7941 |

Best recorded validation F1 score: **0.6280**.

## Dataset

**Dataset:** IBM Telco Customer Churn Dataset

File location:

`data/WA_Fn-UseC_-Telco-Customer-Churn.csv`

## Project Structure

```text
ml-experiment-agent/
│
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
│
├── models/
│   └── best_model.pkl
│
├── src/
│   ├── data.py
│   ├── experiment.py
│   ├── agent.py
│   └── agent_optimizer.py
│
├── app.py
├── predict_app.py
├── prediction_history.db
├── mlflow.db
└── README.md
```

## Installation and Execution

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd ml-experiment-agent
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment (Windows)

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the ML optimizer

```bash
python -m src.agent_optimizer
```

### 6. Run the prediction application

```bash
python -m streamlit run predict_app.py
```

### 7. Run the analytics dashboard

```bash
python -m streamlit run app.py
```

### 8. Launch MLflow

```bash
mlflow ui
```

## Future Enhancements

- Add advanced hyperparameter optimization.
- Improve adaptive experiment selection.
- Add model comparison visualizations.
- Deploy the application online.
- Improve prediction explanations.

## Author

B.Tech Graduate – Artificial Intelligence and Machine Learning

## Project Status

Core experiment optimization, customer churn prediction, SQLite prediction history, and Streamlit analytics dashboard have been implemented. Further testing and enhancements are planned.