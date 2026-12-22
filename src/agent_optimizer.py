
import random
from datetime import datetime

from mlflow.tracking import MlflowClient

from src.experiment import (
    run_experiment,
    SEARCH_SPACE,
    evaluate_on_test
)

EXPERIMENT_NAME = "telco-churn"
N_CANDIDATES = 8
RANDOM_SEED = 42

random.seed(RANDOM_SEED)


def get_best_previous_run():
    client = MlflowClient()

    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)

    if experiment is None:
        print("Experiment not found.")
        return None

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=["metrics.val_f1 DESC"],
        max_results=1000
    )

    agent_runs = [
        run for run in runs
        if run.info.run_name.startswith(
            ("agent_trial_", "adaptive_trial_", "adaptive_")
        )
        and "val_f1" in run.data.metrics
        and "model" in run.data.params
    ]

    if not agent_runs:
        print("No previous agent runs found.")
        return None

    best_run = agent_runs[0]

    print("\nPrevious Best Run:", best_run.info.run_name)
    print("Previous Best F1:", best_run.data.metrics["val_f1"])

    return best_run


def config_from_run(run):
    """Reconstruct model configuration from MLflow parameters."""

    params = run.data.params
    model_name = params["model"]

    model_params = {}

    for name, (param_type, low, high) in SEARCH_SPACE[model_name].items():
        if name in params:
            model_params[name] = param_type(float(params[name]))

    class_weight_value = params.get("class_weight", "None")
    class_weight = (
        None if class_weight_value in ("None", "none", "")
        else class_weight_value
    )

    return {
        "model": model_name,
        "params": model_params,
        "scale_numeric": params.get("scale_numeric", "True") == "True",
        "class_weight": class_weight,
        "threshold": float(params.get("threshold", 0.5))
    }


def generate_candidate():
    model = random.choice(list(SEARCH_SPACE.keys()))
    params = {}

    for name, (param_type, low, high) in SEARCH_SPACE[model].items():
        if param_type is int:
            params[name] = random.randint(low, high)
        else:
            params[name] = round(random.uniform(low, high), 4)

    return {
        "model": model,
        "params": params,
        "scale_numeric": random.choice([True, False]),
        "class_weight": random.choice(["balanced", None]),
        "threshold": round(random.uniform(0.3, 0.7), 2)
    }


def run_optimizer():

    print("\nAUTONOMOUS ML EXPERIMENT OPTIMIZER")
    print("=" * 45)

    previous_best = get_best_previous_run()

    if previous_best is None:
        return

    best_score = previous_best.data.metrics["val_f1"]

    # Start with the previous best configuration
    best_config = config_from_run(previous_best)

    print("\nStarting Best F1:", best_score)
    print("Previous Best Configuration:", best_config)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    for i in range(1, N_CANDIDATES + 1):

        config = generate_candidate()

        print(f"\nAdaptive Trial {i}")
        print("-" * 35)
        print("Configuration:", config)

        result = run_experiment(
            config,
            run_name=f"adaptive_{timestamp}_trial_{i}",
            mlflow_experiment=EXPERIMENT_NAME
        )

        if "error" in result:
            print("Experiment failed:", result["error"])
            continue

        metrics = result["metrics"]

        print("F1 Score:", metrics["f1"])
        print("ROC-AUC:", metrics["roc_auc"])
        print("Precision:", metrics["precision"])
        print("Recall:", metrics["recall"])
        print("Training Time:", metrics["train_seconds"])

        if metrics["f1"] > best_score:
            best_score = metrics["f1"]
            best_config = result["config"]

            print("\nNEW BEST CONFIGURATION FOUND!")

    print("\n" + "=" * 45)
    print("OPTIMIZATION COMPLETED")
    print("=" * 45)

    print("Best Validation F1 Score:", best_score)
    print("Best Configuration:", best_config)

    # Always evaluate and save the best model
    print("\nFINAL TEST DATA EVALUATION")

    try:
        test_metrics = evaluate_on_test(best_config)

        for metric, value in test_metrics.items():
            print(f"{metric}: {value:.4f}")

        print("\nModel saving process completed.")

    except Exception as error:
        print("\nFinal evaluation failed:", error)


if __name__ == "__main__":
    run_optimizer()
