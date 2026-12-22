
from src.experiment import run_experiment


# Agent's candidate configurations
CANDIDATES = [
    {
        "model": "logistic_regression",
        "params": {"C": 0.5},
        "scale_numeric": True,
        "class_weight": "balanced",
        "threshold": 0.5
    },
    {
        "model": "logistic_regression",
        "params": {"C": 1.0},
        "scale_numeric": True,
        "class_weight": "balanced",
        "threshold": 0.5
    },
    {
        "model": "xgboost",
        "params": {
            "n_estimators": 200,
            "max_depth": 3,
            "learning_rate": 0.1
        },
        "scale_numeric": True,
        "class_weight": "balanced",
        "threshold": 0.5
    },
    {
        "model": "xgboost",
        "params": {
            "n_estimators": 200,
            "max_depth": 4,
            "learning_rate": 0.1
        },
        "scale_numeric": True,
        "class_weight": "balanced",
        "threshold": 0.5
    }
]


def run_agent():

    print("\n AUTONOMOUS ML EXPERIMENT AGENT STARTED")

    best_result = None
    best_score = -1

    for i, config in enumerate(CANDIDATES):

        print(f"\nAgent Trial {i + 1}")
        print("Testing:", config)

        result = run_experiment(
            config,
            run_name=f"agent_trial_{i + 1}"
        )

        if "error" in result:
            print("Experiment failed:", result["error"])
            continue

        metrics = result["metrics"]
        f1_score = metrics["f1"]

        print("F1 Score:", f1_score)
        print("ROC-AUC:", metrics["roc_auc"])

        if f1_score > best_score:
            best_score = f1_score
            best_result = result

    print("\n AGENT COMPLETED")

    if best_result:
        print("\nBEST CONFIGURATION:")
        print(best_result["config"])

        print("\nBEST F1 SCORE:", best_score)
    else:
        print("No successful experiments.")


if __name__ == "__main__":
    run_agent()
