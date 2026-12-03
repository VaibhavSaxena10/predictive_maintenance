from flask import Flask

from optimendix.config import load_config
from optimendix.inference import get_all_models


def create_app(cfg=None):
    cfg = cfg or load_config()
    app = Flask(__name__)
    app.config["OPTIMENDIX"] = cfg
    app.config["MODEL_PATHS"] = get_all_models(cfg.paths.model_dir)
    app.config["MODELS"] = {}

    from app.routes import bp
    app.register_blueprint(bp)
    return app
