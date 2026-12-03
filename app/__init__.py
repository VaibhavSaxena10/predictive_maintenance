"""OptiMendix Flask dashboard."""

from __future__ import annotations

from flask import Flask

from optimendix.config import Config, load_config
from optimendix.inference import discover_models


def create_app(cfg: Config | None = None) -> Flask:
    """Create the dashboard app. Saved models are discovered now and loaded lazily."""
    cfg = cfg or load_config()
    app = Flask(__name__)
    app.config["OPTIMENDIX"] = cfg
    app.config["MODEL_PATHS"] = discover_models(cfg.paths.model_dir)
    app.config["MODELS"] = {}  # model name -> loaded Keras model

    from app.routes import bp

    app.register_blueprint(bp)
    return app
