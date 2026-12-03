from flask import Flask

from optimendix.inference import get_all_models


def create_app():
    app = Flask(__name__)
    app.config["MODEL_PATHS"] = get_all_models()
    app.config["MODELS"] = {}

    from app.routes import bp
    app.register_blueprint(bp)
    return app
