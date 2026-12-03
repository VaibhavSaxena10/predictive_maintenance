"""Dashboard routes: pick a model and an input source, get a RUL prediction."""

from __future__ import annotations

import logging

import numpy as np
from flask import Blueprint, current_app, render_template, request
from tensorflow.keras.models import Model

from optimendix.config import Config
from optimendix.data import load_test_window
from optimendix.inference import (
    load_inference_model,
    parse_csv_input,
    parse_pdf_input,
    random_input,
)
from optimendix.metrics import health_status

logger = logging.getLogger(__name__)

bp = Blueprint("main", __name__)


def _uploaded_file(field: str, kind: str):
    upload = request.files.get(field)
    if upload is None or upload.filename == "":
        raise ValueError(f"No {kind} file uploaded.")
    return upload


def read_input(input_option: str | None, model_name: str, cfg: Config) -> np.ndarray:
    """Build the ``(1, seq_length, n_features)`` model input for the chosen source."""
    seq_length, n_features = cfg.data.seq_length, cfg.data.n_features
    if input_option == "dataset":
        dataset = model_name.split("_")[0]
        return load_test_window(dataset, cfg.paths.data_dir, cfg.data)
    if input_option == "random":
        return random_input(seq_length, n_features)
    if input_option == "csv":
        return parse_csv_input(_uploaded_file("csv_file", "CSV"), seq_length, n_features)
    if input_option == "pdf":
        return parse_pdf_input(_uploaded_file("pdf_file", "PDF"), seq_length, n_features)
    raise ValueError("Invalid input option selected.")


def validate_model_name(model_name: str | None) -> str:
    """Raise a readable error unless ``model_name`` is one of the discovered models."""
    available = current_app.config["MODEL_PATHS"]
    if not model_name:
        raise ValueError("No model selected.")
    if model_name not in available:
        raise ValueError(
            f"Unknown model '{model_name}'. Available models: {', '.join(available) or 'none'}."
        )
    return model_name


def get_model(model_name: str) -> Model:
    """Load a model on first use and cache it on the app."""
    cache = current_app.config["MODELS"]
    if model_name not in cache:
        logger.info("Loading model %s", model_name)
        cache[model_name] = load_inference_model(current_app.config["MODEL_PATHS"][model_name])
    return cache[model_name]


@bp.route("/", methods=["GET", "POST"])
def home():
    """GET: show the form. POST: run one prediction and show the result page."""
    if request.method == "GET":
        return render_template("index.html", models=list(current_app.config["MODEL_PATHS"]))

    cfg: Config = current_app.config["OPTIMENDIX"]
    try:
        model_name = validate_model_name(request.form.get("model_name"))
        input_option = request.form.get("input_option")
        input_data = read_input(input_option, model_name, cfg)

        prediction = get_model(model_name).predict(input_data)
        rul = float(prediction.flatten()[0])
        result = {
            "model_used": model_name,
            "dataset_used": input_option,
            "predicted_RUL": round(rul, 2),
            "machine_status": health_status(rul, cfg.app.healthy_above, cfg.app.moderate_above),
        }
        return render_template("result.html", result=result)

    except ValueError as e:  # bad user input: show the message as-is
        logger.warning("Prediction rejected: %s", e)
        return render_template("result.html", error=str(e))
    except Exception as e:  # unexpected failure (e.g. malformed upload): keep the page usable
        logger.exception("Prediction failed")
        return render_template("result.html", error=str(e))
