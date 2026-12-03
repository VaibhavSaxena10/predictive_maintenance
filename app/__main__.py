"""Run the dashboard: ``python -m app [--host HOST] [--port PORT] [--debug]``."""

import argparse
import logging

from optimendix.logging_utils import setup_logging

setup_logging()

from app import create_app  # noqa: E402  (import after logging setup)

logger = logging.getLogger("app")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the OptiMendix dashboard.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable Flask debug mode (auto-reload and the interactive debugger). "
        "Local development only: never expose a debug server to a network.",
    )
    args = parser.parse_args()

    app = create_app()
    model_paths = app.config["MODEL_PATHS"]
    if model_paths:
        logger.info("Found %d models.", len(model_paths))
    else:
        logger.warning("No saved models found. Please check the saved_models folder.")
    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
