"""Flask dashboard routes, against a temp model dir and data dir."""

from __future__ import annotations

import io
import re

import pytest

from app import create_app

MODEL = "FD001_lstm"


@pytest.fixture
def client(app_cfg):
    app = create_app(app_cfg)
    app.config["TESTING"] = True
    return app.test_client()


def _predict(client, **form):
    response = client.post("/", data=form, content_type="multipart/form-data")
    assert response.status_code == 200
    return response.get_data(as_text=True)


def _predicted_rul(html: str) -> float:
    match = re.search(r'Predicted RUL:</strong> <span class="hl">(-?[\d.]+)</span>', html)
    assert match, html
    return float(match.group(1))


def test_home_lists_discovered_models(client):
    response = client.get("/")
    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert "OptiMendix | Predictive Maintenance Dashboard" in html
    assert f'value="{MODEL}"' in html


@pytest.mark.parametrize("input_option", ["random", "dataset"])
def test_predict(client, input_option):
    html = _predict(client, model_name=MODEL, input_option=input_option)
    assert "OptiMendix | Prediction Result" in html
    assert MODEL in html
    _predicted_rul(html)
    assert any(s in html for s in ("Healthy", "Moderate", "Critical"))


def test_predict_from_csv_upload(client):
    csv = "\n".join(",".join(["0.5"] * 14) for _ in range(30)).encode()
    html = _predict(
        client,
        model_name=MODEL,
        input_option="csv",
        csv_file=(io.BytesIO(csv), "engine.csv"),
    )
    _predicted_rul(html)


def test_model_is_loaded_once_and_cached(client):
    _predict(client, model_name=MODEL, input_option="random")
    _predict(client, model_name=MODEL, input_option="random")
    assert list(client.application.config["MODELS"]) == [MODEL]


@pytest.mark.parametrize(
    ("form", "message"),
    [
        ({"input_option": "random"}, "No model selected."),
        ({"model_name": "FD009_cnn", "input_option": "random"}, "Unknown model &#39;FD009_cnn"),
        ({"model_name": MODEL, "input_option": "excel"}, "Invalid input option selected."),
        ({"model_name": MODEL, "input_option": "csv"}, "No CSV file uploaded."),
        ({"model_name": MODEL, "input_option": "pdf"}, "No PDF file uploaded."),
    ],
)
def test_bad_requests_show_an_error(client, form, message):
    html = _predict(client, **form)
    assert 'class="error-text"' in html
    assert message in html


def test_short_csv_shows_an_error(client):
    html = _predict(
        client,
        model_name=MODEL,
        input_option="csv",
        csv_file=(io.BytesIO(b"1,2,3"), "short.csv"),
    )
    assert "expected at least 420 values" in html


def test_dataset_input_without_test_file_shows_an_error(client, app_cfg):
    (app_cfg.paths.data_dir / "test_FD001.txt").unlink()
    html = _predict(client, model_name=MODEL, input_option="dataset")
    assert 'class="error-text"' in html
