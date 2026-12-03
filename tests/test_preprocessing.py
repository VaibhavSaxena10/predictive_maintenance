"""Data loading, scaling, windowing, config and metric helpers."""

from __future__ import annotations

import io
from dataclasses import replace

import numpy as np
import pytest
from sklearn.preprocessing import MinMaxScaler

from optimendix.config import DEFAULT_CONFIG_PATH, Config, load_config
from optimendix.data import COLUMNS, load_test_window, load_train_data
from optimendix.inference import parse_csv_input
from optimendix.metrics import health_status, regression_metrics
from optimendix.preprocessing import (
    add_regime_labels,
    build_sequences,
    make_windows,
    scale_global,
    scale_per_regime,
    smooth_sensors,
)
from tests.conftest import make_cmapss_frame, write_cmapss_file

# --- data loading ------------------------------------------------------------


def test_load_train_data_parses_columns_and_rul(tmp_path):
    path = write_cmapss_file(make_cmapss_frame([150, 40]), tmp_path / "train_FD001.txt")
    df = load_train_data(path, max_rul=125)

    assert list(df.columns) == COLUMNS + ["RUL"]
    assert len(df) == 190
    engine1 = df[df["engine_id"] == 1]
    assert engine1["RUL"].iloc[-1] == 0  # last cycle = failure
    assert engine1["RUL"].max() == 125  # 149 cycles to go, clipped
    engine2 = df[df["engine_id"] == 2]
    assert engine2["RUL"].tolist() == list(range(39, -1, -1))


def test_load_train_data_without_clipping(tmp_path):
    path = write_cmapss_file(make_cmapss_frame([150]), tmp_path / "train.txt")
    assert load_train_data(path, max_rul=None)["RUL"].max() == 149


def test_load_test_window_returns_first_rows_of_selected_sensors(tmp_path, data_cfg):
    frame = make_cmapss_frame([40])
    write_cmapss_file(frame, tmp_path / "test_FD001.txt")

    window = load_test_window("FD001", tmp_path, data_cfg)

    assert window.shape == (1, data_cfg.seq_length, data_cfg.n_features)
    expected = frame[data_cfg.sensor_cols].to_numpy(np.float32)[: data_cfg.seq_length]
    np.testing.assert_allclose(window[0], expected, rtol=1e-6)


def test_load_test_window_rejects_unknown_dataset(tmp_path, data_cfg):
    with pytest.raises(ValueError, match="Dataset file for FD009 not found"):
        load_test_window("FD009", tmp_path, data_cfg)


def test_load_test_window_rejects_short_file(tmp_path, data_cfg):
    write_cmapss_file(make_cmapss_frame([10]), tmp_path / "test_FD001.txt")
    with pytest.raises(ValueError, match="fewer than 30 timesteps"):
        load_test_window("FD001", tmp_path, data_cfg)


# --- scaling and windowing ---------------------------------------------------


def _with_rul(frame):
    frame = frame.copy()
    frame["RUL"] = frame.groupby("engine_id")["cycle"].transform("max") - frame["cycle"]
    return frame


def test_make_windows_shapes_and_targets(data_cfg):
    df = _with_rul(make_cmapss_frame([35, 40, 20]))  # the 20-cycle engine is too short
    X, y = make_windows(df, data_cfg.sensor_cols, seq_length=30)

    assert X.shape == (6 + 11, 30, data_cfg.n_features)
    assert X.dtype == np.float32 and y.dtype == np.float32
    # first window of engine 1 ends at cycle 30 of 35 -> RUL 5; its last window ends at failure
    assert y[0] == 5 and y[5] == 0
    np.testing.assert_allclose(X[0], df[data_cfg.sensor_cols].to_numpy(np.float32)[:30])


def test_make_windows_step(data_cfg):
    df = _with_rul(make_cmapss_frame([40]))
    X, y = make_windows(df, data_cfg.sensor_cols, seq_length=30, step=5)
    assert len(X) == 3  # starts 0, 5, 10
    assert y.tolist() == [10, 5, 0]


def test_scale_global_maps_to_unit_range(data_cfg):
    df, scaler = scale_global(make_cmapss_frame([50, 60]), data_cfg.sensor_cols)
    assert isinstance(scaler, MinMaxScaler)
    values = df[data_cfg.sensor_cols]
    assert np.allclose(values.min(), 0) and np.allclose(values.max(), 1)


def test_regimes_are_found_and_scaled_separately(data_cfg):
    df = add_regime_labels(make_cmapss_frame([80, 80], multi_regime=True), 6, random_state=42)
    assert df["regime"].nunique() == 6

    df, scalers = scale_per_regime(df, data_cfg.sensor_cols)
    assert len(scalers) == 6
    for _, group in df.groupby("regime"):
        assert np.allclose(group[data_cfg.sensor_cols].min(), 0)
        assert np.allclose(group[data_cfg.sensor_cols].max(), 1)


def test_smooth_sensors_is_trailing_mean_per_engine():
    df = make_cmapss_frame([5, 5])
    original = df["sensor_2"].to_numpy().copy()
    smoothed = smooth_sensors(df.copy(), ["sensor_2"], window=3)["sensor_2"].to_numpy()

    assert smoothed[0] == original[0]  # min_periods=1
    assert np.isclose(smoothed[2], original[:3].mean())
    assert smoothed[5] == original[5]  # restarts for engine 2


@pytest.mark.parametrize(
    ("dataset", "multi_regime", "scaler_type"),
    [("FD001", False, MinMaxScaler), ("FD002", True, dict)],
)
def test_build_sequences(dataset, multi_regime, scaler_type, data_cfg):
    df = _with_rul(make_cmapss_frame([45, 50], multi_regime=multi_regime))
    before = df.copy()

    X, y, scalers = build_sequences(df, dataset, data_cfg)

    assert X.shape == (16 + 21, data_cfg.seq_length, data_cfg.n_features)
    assert y.shape == (37,)
    assert isinstance(scalers, scaler_type)
    assert X.min() >= 0 and X.max() <= 1
    assert df.equals(before)  # input frame untouched


def test_build_sequences_is_deterministic(data_cfg):
    df = _with_rul(make_cmapss_frame([45, 50], multi_regime=True))
    X1, _, _ = build_sequences(df, "FD004", data_cfg)
    X2, _, _ = build_sequences(df, "FD004", data_cfg)
    np.testing.assert_array_equal(X1, X2)


def test_build_sequences_with_regime_scaling_disabled(data_cfg):
    df = _with_rul(make_cmapss_frame([45], multi_regime=True))
    _, _, scalers = build_sequences(df, "FD002", replace(data_cfg, regime_scaling=False))
    assert isinstance(scalers, MinMaxScaler)


# --- input parsing -----------------------------------------------------------


def test_parse_csv_input_table_uses_top_left_block():
    table = np.arange(35 * 20, dtype=float).reshape(35, 20)
    buf = io.BytesIO("\n".join(",".join(map(str, r)) for r in table).encode())
    window = parse_csv_input(buf, seq_length=30, n_features=14)
    np.testing.assert_array_equal(window[0], table[:30, :14])


def test_parse_csv_input_flat_values():
    buf = io.BytesIO(",".join(str(v) for v in range(420)).encode())
    window = parse_csv_input(buf, seq_length=30, n_features=14)
    assert window.shape == (1, 30, 14)
    assert window[0, 1, 0] == 14


def test_parse_csv_input_too_short():
    with pytest.raises(ValueError, match="expected at least 420 values"):
        parse_csv_input(io.BytesIO(b"1,2,3"), seq_length=30, n_features=14)


# --- config and metrics ------------------------------------------------------


def test_default_config_matches_dataclass_defaults():
    cfg = load_config()
    defaults = Config()
    assert cfg.data == defaults.data
    assert cfg.training == defaults.training
    assert cfg.model == defaults.model
    assert cfg.app == defaults.app
    assert cfg.paths.model_dir == DEFAULT_CONFIG_PATH.parent.parent / "saved_models"


def test_config_resolves_paths_and_rejects_unknown_keys(tmp_path):
    (tmp_path / "configs").mkdir()
    good = tmp_path / "configs" / "c.yaml"
    good.write_text("paths:\n  data_dir: my_data\ndata:\n  seq_length: 10\n")
    cfg = load_config(good)
    assert cfg.paths.data_dir == tmp_path / "my_data"
    assert cfg.data.seq_length == 10

    bad = tmp_path / "configs" / "bad.yaml"
    bad.write_text("data:\n  seq_len: 10\n")
    with pytest.raises(ValueError, match="Unknown DataConfig keys"):
        load_config(bad)


def test_regression_metrics():
    y = np.array([10.0, 20.0, 30.0])
    assert regression_metrics(y, y) == {"MAE": 0.0, "RMSE": 0.0, "R2": 1.0}
    m = regression_metrics(y, y + 2)
    assert m["MAE"] == pytest.approx(2.0) and m["RMSE"] == pytest.approx(2.0)


@pytest.mark.parametrize(
    ("rul", "label"),
    [(125, "Healthy ✅"), (80.01, "Healthy ✅"), (80, "Moderate ⚠️"), (40, "Critical 🔴")],
)
def test_health_status_thresholds(rul, label):
    assert health_status(rul) == label
