"""Run every saved model on random input and summarise the predictions.

Known limitation (kept as-is on purpose): the random input is shaped
(1, 10, 21) while the trained models expect (1, 30, 14), so every model
currently reports a shape error. See "Known limitations" in the README.
"""

from __future__ import annotations

import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from optimendix.config import load_config
from optimendix.inference import load_inference_model
from optimendix.logging_utils import setup_logging
from optimendix.metrics import health_status

logger = logging.getLogger("check_models")

MODEL_TYPES = ["lstm", "gru", "transformer"]
SEQ_LEN = 10
NUM_FEATURES = 21


def check_model(path, cfg) -> dict:
    """Predict once on random input. Returns RUL and health status, or raises."""
    try:
        model = load_inference_model(path)
    except Exception as e:
        raise RuntimeError(f"Failed to load model: {e}") from e

    input_data = np.random.rand(1, SEQ_LEN, NUM_FEATURES).astype(np.float32)
    rul = float(model.predict(input_data).flatten()[0])
    status = health_status(rul, cfg.app.healthy_above, cfg.app.moderate_above)
    return {"Predicted_RUL": round(rul, 2), "Health_Status": status}


def save_bar_chart(valid: pd.DataFrame, chart_path) -> None:
    plt.figure(figsize=(10, 6))
    plt.bar(valid["Dataset"] + " - " + valid["Model"], valid["Predicted_RUL"])
    plt.xticks(rotation=45, ha="right")
    plt.xlabel("Model")
    plt.ylabel("Predicted RUL")
    plt.title("Model RUL Comparison")
    plt.tight_layout()
    plt.savefig(chart_path)
    plt.close()


def main() -> None:
    setup_logging()
    cfg = load_config()
    results_dir = cfg.paths.results_dir
    results_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Testing all models...")
    summary = []
    for dataset in cfg.data.datasets:
        for model_type in MODEL_TYPES:
            row = {"Dataset": dataset, "Model": model_type.upper()}
            model_path = cfg.paths.model_dir / dataset / f"{model_type}.keras"
            if not model_path.exists():
                summary.append({**row, "Error": f"Model not found at {model_path}"})
                continue
            try:
                result = check_model(model_path, cfg)
                logger.info(
                    "%s_%s -> RUL: %.2f, Status: %s",
                    dataset,
                    model_type,
                    result["Predicted_RUL"],
                    result["Health_Status"],
                )
                summary.append({**row, **result})
            except Exception as e:
                logger.error("%s_%s -> Error: %s", dataset, model_type, e)
                summary.append({**row, "Error": str(e)})

    df = pd.DataFrame(summary)
    csv_path = results_dir / "all_models_test_summary.csv"
    df.to_csv(csv_path, index=False)

    valid = df[df["Predicted_RUL"].notna()] if "Predicted_RUL" in df.columns else df.iloc[0:0]
    if valid.empty:
        logger.warning("No valid predictions were made; bar chart not saved.")
    else:
        logger.info(
            "Summary of all model predictions:\n%s",
            valid[["Dataset", "Model", "Predicted_RUL", "Health_Status"]],
        )
        best = valid.loc[valid["Predicted_RUL"].idxmax()]
        logger.info(
            "Highest predicted RUL: %s - %s | RUL: %s | Status: %s",
            best["Dataset"],
            best["Model"],
            best["Predicted_RUL"],
            best["Health_Status"],
        )
        chart_path = results_dir / "model_rul_comparison.png"
        save_bar_chart(valid, chart_path)
        logger.info("Saved bar chart to %s", chart_path)

    logger.info("Saved summary to %s", csv_path)


if __name__ == "__main__":
    main()
