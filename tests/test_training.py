"""End-to-end benchmark run on a tiny synthetic dataset."""

from __future__ import annotations

from dataclasses import replace

import pandas as pd

from optimendix.config import Config, DataConfig, PathsConfig, TrainingConfig
from optimendix.training import run_benchmark
from tests.conftest import make_cmapss_frame, write_cmapss_file


def test_run_benchmark_writes_models_and_results(tmp_path, tiny_model_cfg):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    write_cmapss_file(make_cmapss_frame([45, 50, 40, 42]), data_dir / "train_FD001.txt")
    cfg = Config(
        paths=PathsConfig(data_dir, tmp_path / "models", tmp_path / "results"),
        data=DataConfig(datasets=["FD001"]),
        training=replace(TrainingConfig(), epochs=1),
        model=tiny_model_cfg,
    )

    results = run_benchmark(cfg)

    assert sorted(results["Model"]) == ["GRU", "LSTM", "TRF"]
    assert set(results["Dataset"]) == {"FD001"}
    for name in ("lstm", "gru", "transformer"):
        assert (tmp_path / "models" / "FD001" / f"{name}.keras").exists()

    results_dir = tmp_path / "results"
    saved = pd.read_csv(results_dir / "all_datasets_comparison.csv")
    assert len(saved) == 3
    for name in ("LSTM", "GRU", "TRF"):
        assert (results_dir / "FD001" / f"{name}_live_metrics_FD001.csv").exists()
    assert (results_dir / "summary_mae_rmse_comparison.png").exists()
