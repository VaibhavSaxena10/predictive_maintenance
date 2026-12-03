from flask import Blueprint, current_app, request, render_template

from optimendix.data import get_dataset_sample
from optimendix.inference import (
    extract_csv_data, extract_pdf_data, load_inference_model, random_input
)
from optimendix.metrics import get_health_status

bp = Blueprint("main", __name__)


@bp.route("/", methods=["GET", "POST"])
def home():
    cfg = current_app.config["OPTIMENDIX"]
    seq_length, n_features = cfg.data.seq_length, cfg.data.n_features
    MODEL_PATHS = current_app.config["MODEL_PATHS"]
    MODELS = current_app.config["MODELS"]
    models = list(MODEL_PATHS.keys())
    if request.method == "POST":
        try:
            model_name = request.form.get("model_name")
            input_option = request.form.get("input_option")

            if input_option == "dataset":
                dataset = model_name.split("_")[0]
                input_data = get_dataset_sample(dataset, cfg.paths.data_dir, cfg.data)

            elif input_option == "random":
                input_data = random_input(seq_length, n_features)

            elif input_option == "csv":
                csv_file = request.files.get("csv_file")
                if csv_file is None or csv_file.filename == "":
                    raise ValueError("No CSV file uploaded.")
                input_data = extract_csv_data(csv_file, seq_length, n_features)

            elif input_option == "pdf":
                pdf_file = request.files.get("pdf_file")
                if pdf_file is None or pdf_file.filename == "":
                    raise ValueError("No PDF file uploaded.")
                input_data = extract_pdf_data(pdf_file, seq_length, n_features)

            else:
                raise ValueError("Invalid input option selected.")

            if model_name not in MODELS:
                MODELS[model_name] = load_inference_model(MODEL_PATHS[model_name])

            model = MODELS[model_name]
            prediction = model.predict(input_data)
            rul_value = float(prediction.flatten()[0])

            result = {
                "model_used": model_name,
                "dataset_used": input_option,
                "predicted_RUL": round(rul_value,2),
                "machine_status": get_health_status(
                    rul_value, cfg.app.healthy_above, cfg.app.moderate_above
                )
            }

            return render_template("result.html", result=result)

        except Exception as e:
            return render_template("result.html", error=str(e))
    else:
        return render_template("index.html", models=models)
