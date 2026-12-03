"""Keras model builders for RUL regression."""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import (
    GRU,
    LSTM,
    BatchNormalization,
    Bidirectional,
    Dense,
    Dropout,
    GlobalAveragePooling1D,
    Input,
    LayerNormalization,
    MultiHeadAttention,
)
from tensorflow.keras.models import Model, Sequential
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l2

from optimendix.config import ModelConfig

InputShape = tuple[int, int]


def _compile(model: Model, cfg: ModelConfig) -> Model:
    """Compile with Adam (gradient clipping), MSE loss and an MAE metric."""
    optimizer = Adam(learning_rate=cfg.learning_rate, clipnorm=cfg.clipnorm)
    model.compile(optimizer=optimizer, loss="mse", metrics=["mae"])
    return model


def _build_bidirectional_rnn(
    cell: type, input_shape: InputShape, cfg: ModelConfig, **cell_kwargs
) -> Model:
    """Stacked bidirectional recurrent layers (``cfg.rnn_units``) with a linear head.

    Each recurrent layer is followed by BatchNormalization and Dropout; only
    the last one collapses the time dimension.
    """
    layers = []
    for idx, units in enumerate(cfg.rnn_units):
        is_last = idx == len(cfg.rnn_units) - 1
        rnn = cell(
            units,
            return_sequences=not is_last,
            activation="tanh",
            recurrent_activation="sigmoid",
            kernel_regularizer=l2(cfg.l2),
            recurrent_regularizer=l2(cfg.l2),
            **cell_kwargs,
        )
        bidir = Bidirectional(rnn, input_shape=input_shape) if idx == 0 else Bidirectional(rnn)
        layers += [bidir, BatchNormalization(), Dropout(cfg.rnn_dropout)]

    model = Sequential(layers + [Dense(1, activation="linear")])
    return _compile(model, cfg)


def build_lstm(input_shape: InputShape, cfg: ModelConfig | None = None) -> Model:
    """Bidirectional LSTM regressor."""
    return _build_bidirectional_rnn(LSTM, input_shape, cfg or ModelConfig())


def build_gru(input_shape: InputShape, cfg: ModelConfig | None = None) -> Model:
    """Bidirectional GRU regressor."""
    return _build_bidirectional_rnn(GRU, input_shape, cfg or ModelConfig(), reset_after=True)


def positional_encoding(seq_len: int, d_model: int) -> tf.Tensor:
    """Sinusoidal positional encoding of shape ``(1, seq_len, d_model)``."""
    pos = np.arange(seq_len)[:, np.newaxis]
    i = np.arange(d_model)[np.newaxis, :]
    angle_rates = 1 / np.power(10000, (2 * (i // 2)) / np.float32(d_model))
    angle_rads = pos * angle_rates
    pe = np.zeros((seq_len, d_model))
    pe[:, 0::2] = np.sin(angle_rads[:, 0::2])
    pe[:, 1::2] = np.cos(angle_rads[:, 1::2])
    return tf.cast(pe[np.newaxis, :], dtype=tf.float32)


def _encoder_block(x: tf.Tensor, cfg: ModelConfig) -> tf.Tensor:
    """Post-norm Transformer encoder block: self-attention then feed-forward."""
    attn = MultiHeadAttention(
        num_heads=cfg.num_heads,
        key_dim=cfg.d_model // cfg.num_heads,
        dropout=cfg.attention_dropout,
    )(x, x)
    x = LayerNormalization(epsilon=1e-6)(x + attn)

    ff = Dense(cfg.ff_dim, activation="relu", kernel_regularizer=l2(cfg.l2))(x)
    ff = Dropout(cfg.ff_dropout)(ff)
    ff = Dense(cfg.d_model, kernel_regularizer=l2(cfg.l2))(ff)
    return LayerNormalization(epsilon=1e-6)(x + ff)


def build_transformer(input_shape: InputShape, cfg: ModelConfig | None = None) -> Model:
    """Transformer encoder regressor with average pooling over time."""
    cfg = cfg or ModelConfig()
    seq_len = input_shape[0]
    inputs = Input(shape=input_shape)

    x = Dense(cfg.d_model, kernel_regularizer=l2(cfg.l2))(inputs)
    x = x + positional_encoding(seq_len, cfg.d_model)
    for _ in range(cfg.num_encoder_blocks):
        x = _encoder_block(x, cfg)

    x = GlobalAveragePooling1D()(x)
    x = Dropout(cfg.head_dropout)(x)
    outputs = Dense(1, activation="linear")(x)
    return _compile(Model(inputs, outputs), cfg)


class ModelSpec(NamedTuple):
    label: str  # name used in results files and plots
    filename: str  # file name under saved_models/<dataset>/
    builder: Callable[[InputShape, ModelConfig | None], Model]


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "lstm": ModelSpec("LSTM", "lstm.keras", build_lstm),
    "gru": ModelSpec("GRU", "gru.keras", build_gru),
    "transformer": ModelSpec("TRF", "transformer.keras", build_transformer),
}


def build_model(key: str, input_shape: InputShape, cfg: ModelConfig | None = None) -> Model:
    """Build and compile the model registered under ``key``."""
    return MODEL_REGISTRY[key].builder(input_shape, cfg or ModelConfig())
