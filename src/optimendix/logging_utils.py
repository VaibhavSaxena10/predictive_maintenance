"""Logging setup shared by the command-line entry points."""

import logging
import os


def setup_logging(level: int = logging.INFO) -> None:
    """Configure root logging once and quieten TensorFlow's C++ start-up messages."""
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
