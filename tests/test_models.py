"""Model builders: shapes, compilation, saving, and a guard on the published architectures."""

from __future__ import annotations

import numpy as np
import pytest

from optimendix.inference import discover_models, load_inference_model
from optimendix.models import MODEL_REGISTRY, build_model, positional_encoding

INPUT_SHAPE = (30, 14)

# Parameter counts of the default architectures (the same as the committed saved_models/).
# A change here means the architecture changed and saved models / results are out of date.
EXPECTED_PARAMS = {"lstm": 312_449, "gru": 235_905, "transformer": 100_993}


@pytest.mark.parametrize("key", list(MODEL_REGISTRY))
def test_default_architecture_is_unchanged(key):
    model = build_model(key, INPUT_SHAPE)
    assert model.count_params() == EXPECTED_PARAMS[key]


@pytest.mark.parametrize("key", list(MODEL_REGISTRY))
def test_model_predicts_one_value_per_window(key, tiny_model_cfg):
    model = build_model(key, INPUT_SHAPE, tiny_model_cfg)
    preds = model.predict(np.zeros((3, *INPUT_SHAPE), np.float32), verbose=0)
    assert preds.shape == (3, 1)
    assert np.isfinite(preds).all()


@pytest.mark.parametrize("key", list(MODEL_REGISTRY))
def test_model_is_compiled_for_regression(key, tiny_model_cfg):
    model = build_model(key, INPUT_SHAPE, tiny_model_cfg)
    assert model.loss == "mse"
    assert model.optimizer.clipnorm == tiny_model_cfg.clipnorm
    assert float(model.optimizer.learning_rate) == pytest.approx(tiny_model_cfg.learning_rate)


def test_model_trains_one_step(tiny_model_cfg):
    model = build_model("gru", INPUT_SHAPE, tiny_model_cfg)
    rng = np.random.default_rng(0)
    X = rng.random((8, *INPUT_SHAPE), dtype=np.float32)
    y = rng.random(8, dtype=np.float32) * 125
    history = model.fit(X, y, epochs=1, batch_size=4, verbose=0)
    assert np.isfinite(history.history["loss"][0])


def test_unknown_model_key():
    with pytest.raises(KeyError):
        build_model("cnn", INPUT_SHAPE)


def test_positional_encoding():
    pe = positional_encoding(30, 8).numpy()
    assert pe.shape == (1, 30, 8)
    np.testing.assert_allclose(pe[0, 0, 0::2], 0)  # sin(0)
    np.testing.assert_allclose(pe[0, 0, 1::2], 1)  # cos(0)


@pytest.mark.parametrize("key", list(MODEL_REGISTRY))
def test_saved_model_round_trip(key, tiny_model_cfg, tmp_path):
    spec = MODEL_REGISTRY[key]
    model = build_model(key, INPUT_SHAPE, tiny_model_cfg)
    (tmp_path / "FD003").mkdir()
    model.save(tmp_path / "FD003" / spec.filename)

    found = discover_models(tmp_path)
    name = f"FD003_{key}"
    assert list(found) == [name]

    X = np.random.default_rng(1).random((2, *INPUT_SHAPE), dtype=np.float32)
    reloaded = load_inference_model(found[name])
    np.testing.assert_allclose(reloaded.predict(X, verbose=0), model.predict(X, verbose=0))
