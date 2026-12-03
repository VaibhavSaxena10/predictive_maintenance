"""Typed project configuration loaded from configs/config.yaml."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


@dataclass(frozen=True)
class PathsConfig:
    data_dir: Path = Path("data")
    model_dir: Path = Path("saved_models")
    results_dir: Path = Path("results")


@dataclass(frozen=True)
class DataConfig:
    datasets: list[str] = field(default_factory=lambda: ["FD001", "FD002", "FD003", "FD004"])
    max_rul: int = 125
    seq_length: int = 30
    window_step: int = 1
    sensors: list[int] = field(
        default_factory=lambda: [2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21]
    )
    regime_scaling: bool = True
    multi_regime_datasets: list[str] = field(default_factory=lambda: ["FD002", "FD004"])
    n_regimes: int = 6
    smoothing: bool = False
    smoothing_window: int = 3

    @property
    def sensor_cols(self) -> list[str]:
        """Column names of the selected sensors, e.g. ``sensor_2``."""
        return [f"sensor_{i}" for i in self.sensors]

    @property
    def n_features(self) -> int:
        """Number of input features per time step."""
        return len(self.sensors)


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 40
    batch_size: int = 32
    val_size: float = 0.2
    random_state: int = 42
    early_stopping_patience: int = 6
    lr_reduce_factor: float = 0.5
    lr_reduce_patience: int = 3


@dataclass(frozen=True)
class ModelConfig:
    learning_rate: float = 0.001
    clipnorm: float = 1.0
    l2: float = 0.01
    rnn_units: list[int] = field(default_factory=lambda: [128, 64])
    rnn_dropout: float = 0.3
    d_model: int = 64
    num_heads: int = 4
    ff_dim: int = 256
    num_encoder_blocks: int = 2
    attention_dropout: float = 0.1
    ff_dropout: float = 0.2
    head_dropout: float = 0.3


@dataclass(frozen=True)
class AppConfig:
    healthy_above: float = 80
    moderate_above: float = 40


@dataclass(frozen=True)
class Config:
    paths: PathsConfig = field(default_factory=PathsConfig)
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    app: AppConfig = field(default_factory=AppConfig)


def _section(cls: type, values: dict):
    """Build one config section, rejecting keys the dataclass does not define."""
    known = {f.name for f in fields(cls)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"Unknown {cls.__name__} keys in config: {sorted(unknown)}")
    return cls(**values)


def load_config(path: str | Path | None = None) -> Config:
    """Load the YAML config (default: ``configs/config.yaml``).

    Missing keys fall back to the dataclass defaults; unknown keys raise
    ``ValueError``. Relative paths are resolved against the parent of the
    config file's directory (the repository root for the default file).
    """
    path = Path(path) if path else DEFAULT_CONFIG_PATH
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    unknown = set(raw) - {f.name for f in fields(Config)}
    if unknown:
        raise ValueError(f"Unknown config sections: {sorted(unknown)}")

    root = path.resolve().parent.parent
    paths = _section(PathsConfig, raw.get("paths", {}))
    paths = PathsConfig(**{f.name: root / getattr(paths, f.name) for f in fields(PathsConfig)})

    return Config(
        paths=paths,
        data=_section(DataConfig, raw.get("data", {})),
        training=_section(TrainingConfig, raw.get("training", {})),
        model=_section(ModelConfig, raw.get("model", {})),
        app=_section(AppConfig, raw.get("app", {})),
    )
