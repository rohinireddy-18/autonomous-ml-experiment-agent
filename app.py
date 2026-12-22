
import streamlit as st
import mlflow
import pandas as pd
from pathlib import Path

st.set_page_config(
    page_title="Autonomous ML Experiment Agent",
    page_icon="🤖",
    layout="wide"
)

DB_PATH = Path(__file__).resolve().parent / "mlflow.db"
mlflow.set_tracking_uri(f"sqlite:///{DB_PATH.as_posix()}")

EXPERIMENT_NAME = "telco-churn"

st.title("🤖 Autonomous ML Experiment Agent")
st.write("Monitor and compare automated machine learning experiments.")

experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)

if experiment is None:
    st.warning("No MLflow experiment found. Run your agent first.")
    st.stop()

runs = mlflow.search_runs(
    experiment_ids=[experiment.experiment_id],
    order_by=["metrics.val_f1 DESC"]
)

if runs.empty:
    st.warning("No experiment runs available.")
    st.stop()

best_run = runs.iloc[0]

col1, col2, col3 = st.columns(3)
col1.metric("Best F1 Score", round(best_run["metrics.val_f1"], 4))
col2.metric("Best ROC-AUC", round(best_run["metrics.val_roc_auc"], 4))
col3.metric("Total Experiments", len(runs))

st.divider()
st.subheader("📊 Experiment Comparison")

comparison_columns = [
    column for column in [
        "tags.mlflow.runName",
        "params.model",
        "params.C",
        "params.max_depth",
        "metrics.val_f1",
        "metrics.val_roc_auc",
        "metrics.val_precision",
        "metrics.val_recall"
    ]
    if column in runs.columns
]

comparison = runs[comparison_columns].copy()

comparison = comparison.rename(columns={
    "tags.mlflow.runName": "Experiment",
    "params.model": "Model",
    "params.C": "C",
    "params.max_depth": "Max Depth",
    "metrics.val_f1": "F1 Score",
    "metrics.val_roc_auc": "ROC-AUC",
    "metrics.val_precision": "Precision",
    "metrics.val_recall": "Recall"
})

comparison = comparison.fillna("—")
st.dataframe(comparison, width="stretch")

st.subheader("📈 F1 Score Comparison")

chart_data = runs[
    ["tags.mlflow.runName", "metrics.val_f1"]
].dropna()

chart_data = chart_data.set_index("tags.mlflow.runName")
chart_data = chart_data.rename(columns={
    "metrics.val_f1": "F1 Score"
})

st.bar_chart(chart_data)

st.subheader("🏆 Best Model Configuration")

best_model = best_run.get("params.model")

if best_model == "logistic_regression":
    st.write("**Model:** Logistic Regression")
    st.write(f"**C:** {best_run.get('params.C')}")

elif best_model == "xgboost":
    st.write("**Model:** XGBoost")
    st.write(f"**Max Depth:** {best_run.get('params.max_depth')}")
    st.write(f"**Estimators:** {best_run.get('params.n_estimators')}")
    st.write(f"**Learning Rate:** {best_run.get('params.learning_rate')}")

st.write(f"**Scale Numeric:** {best_run.get('params.scale_numeric')}")
st.write(f"**Class Weight:** {best_run.get('params.class_weight')}")
st.write(f"**Threshold:** {best_run.get('params.threshold')}")

st.success("Dashboard loaded successfully!")
