from collections import namedtuple

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (Input, Dense, Dropout, LSTM, GRU,
                                     LayerNormalization, MultiHeadAttention,
                                     GlobalAveragePooling1D, BatchNormalization,
                                     Bidirectional)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l2

from optimendix.config import ModelConfig


def _compile(model, cfg):
    optimizer = Adam(learning_rate=cfg.learning_rate, clipnorm=cfg.clipnorm)
    model.compile(optimizer=optimizer, loss='mse', metrics=['mae'])
    return model


def _build_bidirectional_rnn(cell, input_shape, cfg, **cell_kwargs):
    """Stacked bidirectional recurrent layers (cfg.rnn_units) and a linear head."""
    layers = []
    for idx, units in enumerate(cfg.rnn_units):
        is_last = idx == len(cfg.rnn_units) - 1
        rnn = cell(units, return_sequences=not is_last,
                   activation='tanh', recurrent_activation='sigmoid',
                   kernel_regularizer=l2(cfg.l2), recurrent_regularizer=l2(cfg.l2),
                   **cell_kwargs)
        bidir = Bidirectional(rnn, input_shape=input_shape) if idx == 0 else Bidirectional(rnn)
        layers += [bidir, BatchNormalization(), Dropout(cfg.rnn_dropout)]

    model = Sequential(layers + [Dense(1, activation='linear')])
    return _compile(model, cfg)


def build_lstm(input_shape, cfg=ModelConfig()):
    return _build_bidirectional_rnn(LSTM, input_shape, cfg)


def build_gru(input_shape, cfg=ModelConfig()):
    return _build_bidirectional_rnn(GRU, input_shape, cfg, reset_after=True)


def positional_encoding(seq_len, d_model):
    pos = np.arange(seq_len)[:, np.newaxis]
    i = np.arange(d_model)[np.newaxis, :]
    angle_rates = 1 / np.power(10000, (2 * (i // 2)) / np.float32(d_model))
    angle_rads = pos * angle_rates
    pe = np.zeros((seq_len, d_model))
    pe[:, 0::2] = np.sin(angle_rads[:, 0::2])
    pe[:, 1::2] = np.cos(angle_rads[:, 1::2])
    return tf.cast(pe[np.newaxis, :], dtype=tf.float32)


def _encoder_block(x, cfg):
    attn = MultiHeadAttention(num_heads=cfg.num_heads, key_dim=cfg.d_model // cfg.num_heads,
                              dropout=cfg.attention_dropout)(x, x)
    x = LayerNormalization(epsilon=1e-6)(x + attn)

    ff = Dense(cfg.ff_dim, activation='relu', kernel_regularizer=l2(cfg.l2))(x)
    ff = Dropout(cfg.ff_dropout)(ff)
    ff = Dense(cfg.d_model, kernel_regularizer=l2(cfg.l2))(ff)
    return LayerNormalization(epsilon=1e-6)(x + ff)


def build_transformer(input_shape, cfg=ModelConfig()):
    seq_len, n_features = input_shape
    inputs = Input(shape=input_shape)

    x = Dense(cfg.d_model, kernel_regularizer=l2(cfg.l2))(inputs)
    x = x + positional_encoding(seq_len, cfg.d_model)

    for _ in range(cfg.num_encoder_blocks):
        x = _encoder_block(x, cfg)

    x = GlobalAveragePooling1D()(x)
    x = Dropout(cfg.head_dropout)(x)
    outputs = Dense(1, activation='linear')(x)

    return _compile(Model(inputs, outputs), cfg)


ModelSpec = namedtuple("ModelSpec", ["label", "filename", "builder"])

# Model key -> label used in results files, saved model file name, builder
MODEL_REGISTRY = {
    'lstm': ModelSpec('LSTM', 'lstm.keras', build_lstm),
    'gru': ModelSpec('GRU', 'gru.keras', build_gru),
    'transformer': ModelSpec('TRF', 'transformer.keras', build_transformer),
}


def build_model(key, input_shape, cfg=ModelConfig()):
    return MODEL_REGISTRY[key].builder(input_shape, cfg)
