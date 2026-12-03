"""Shared fixtures: synthetic C-MAPSS files and a tiny saved model.

Nothing here needs the real NASA dataset or the committed models, so the
suite runs on a clean checkout (and in CI).
"""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from optimendix.config import Config, DataConfig, ModelConfig, PathsConfig  # noqa: E402
from optimendix.data import COLUMNS  # noqa: E402

# Six well-separated operating conditions, like FD002/FD004.
REGIME_CENTERS = np.array(
    [
        [0.0, 0.0, 100.0],
        [10.0, 0.25, 100.0],
        [20.0, 0.70, 100.0],
        [25.0, 0.62, 60.0],
        [35.0, 0.84, 100.0],
        [42.0, 0.84, 100.0],
    ]
)


def make_cmapss_frame(
    lengths: list[int], multi_regime: bool = False, seed: int = 0
) -> pd.DataFrame:
    """Build a C-MAPSS-shaped frame (26 columns) with one engine per entry in ``lengths``."""
    rng = np.random.default_rng(seed)
    frames = []
    for engine_id, n_cycles in enumerate(lengths, start=1):
        cycles = np.arange(1, n_cycles + 1)
        if multi_regime:
            regimes = rng.integers(0, len(REGIME_CENTERS), n_cycles)
            settings = REGIME_CENTERS[regimes] + rng.normal(0, 0.001, (n_cycles, 3))
            offsets = regimes[:, None] * 50.0
        else:
            settings = rng.normal(0, 0.002, (n_cycles, 3))
            offsets = 0.0
        wear = (cycles / n_cycles)[:, None]
        sensors = 500 + offsets + 10 * wear + rng.normal(0, 0.5, (n_cycles, 21))
        frames.append(
            pd.DataFrame(
                np.column_stack([np.full(n_cycles, engine_id), cycles, settings, sensors]),
                columns=COLUMNS,
            )
        )
    df = pd.concat(frames, ignore_index=True)
    df[["engine_id", "cycle"]] = df[["engine_id", "cycle"]].astype(int)
    return df


def write_cmapss_file(df: pd.DataFrame, path: Path) -> Path:
    """Write a frame in the NASA text format (space-separated, trailing spaces, no header)."""
    with open(path, "w", encoding="utf-8") as f:
        for row in df.itertuples(index=False):
            f.write(" ".join(str(v) for v in row) + "  \n")
    return path


@pytest.fixture
def data_cfg() -> DataConfig:
    return DataConfig()


@pytest.fixture
def tiny_model_cfg() -> ModelConfig:
    """Same architecture family, far fewer units, so building/saving is fast."""
    return ModelConfig(rnn_units=[4, 2], d_model=8, num_heads=2, ff_dim=8, num_encoder_blocks=1)


@pytest.fixture
def app_cfg(tmp_path: Path, tiny_model_cfg: ModelConfig) -> Config:
    """Config pointing at a temp data dir (one test file) and model dir (one tiny LSTM)."""
    from optimendix.models import build_lstm

    data_dir = tmp_path / "data"
    model_dir = tmp_path / "saved_models"
    (model_dir / "FD001").mkdir(parents=True)
    data_dir.mkdir()

    cfg = Config(
        paths=PathsConfig(data_dir=data_dir, model_dir=model_dir, results_dir=tmp_path / "results")
    )
    write_cmapss_file(make_cmapss_frame([40, 35]), data_dir / "test_FD001.txt")
    model = build_lstm((cfg.data.seq_length, cfg.data.n_features), tiny_model_cfg)
    model.save(model_dir / "FD001" / "lstm.keras")
    return cfg
