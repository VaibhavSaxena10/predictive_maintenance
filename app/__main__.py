"""Run the dashboard: ``python -m app``."""

import logging

from optimendix.logging_utils import setup_logging

setup_logging()

from app import create_app  # noqa: E402  (import after logging setup)

logger = logging.getLogger("app")

app = create_app()

if __name__ == "__main__":
    model_paths = app.config["MODEL_PATHS"]
    if model_paths:
        logger.info("Found %d models.", len(model_paths))
    else:
        logger.warning("No saved models found. Please check the saved_models folder.")
    app.run(debug=True)
