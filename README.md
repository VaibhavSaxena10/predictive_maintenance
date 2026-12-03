# OptiMendix

[![CI](https://github.com/VaibhavSaxena10/predictive_maintenance/actions/workflows/ci.yml/badge.svg)](https://github.com/VaibhavSaxena10/predictive_maintenance/actions/workflows/ci.yml)

**Remaining Useful Life (RUL) prediction for turbofan engines, with a web dashboard.**

OptiMendix trains and compares three deep-learning models (bidirectional LSTM,
bidirectional GRU and a Transformer encoder) on the four NASA C-MAPSS turbofan
datasets (FD001–FD004). A Flask dashboard loads the saved models and predicts
an engine's RUL from a test-set window, a CSV or PDF upload, or random input,
and labels the engine as Healthy, Moderate or Critical.

Final-year B.Tech capstone project by **Vaibhav Saxena**, mentored by **Ms. Rashika Bangroo**.

![Dashboard](docs/screenshots/dashboard_dark.png)

## Architecture

```mermaid
flowchart LR
    A["data/train_FD00x.txt"] --> B["preprocessing<br/>RUL cap 125 · 14 sensors<br/>MinMax scaling · 30-cycle windows"]
    B --> C["models<br/>BiLSTM · BiGRU · Transformer"]
    C --> D["saved_models/FD00x/*.keras"]
    C --> E["results/<br/>metrics CSVs · plots"]
    D --> F["Flask dashboard<br/>python -m app"]
    G["test window · CSV · PDF · random"] --> F
    F --> H["Predicted RUL + health status"]
```

**Pipeline** (`scripts/train.py` → `optimendix.training.run_benchmark`):

1. **Load** each `train_FD00x.txt` and compute RUL as cycles left until the
   engine's last cycle, capped at 125 (a piecewise-linear target).
2. **Preprocess.** Keep 14 informative sensors. FD001 and FD003 have one
   operating condition and use a single MinMax scaler. FD002 and FD004 have
   six conditions: KMeans clusters the three operational settings into six
   regimes, and each regime is scaled separately.
3. **Window** each engine into 30-cycle sequences (stride 1). The target is
   the RUL at the last cycle of the window.
4. **Train** each model with Adam (gradient clipping), MSE loss, early
   stopping and learning-rate reduction on plateau, on a random 80/20 split.
   Models already present in `saved_models/` are loaded instead of retrained.
5. **Evaluate** MAE, RMSE and R² on the validation windows, then write the
   per-epoch metrics, training curves, predicted-vs-actual plots and a
   summary table to `results/`.

**Models** (`src/optimendix/models.py`; all sizes are set in `configs/config.yaml`):

| Model | Structure |
|-------|-----------|
| LSTM | 2 bidirectional LSTM layers (128 → 64 units), BatchNorm + Dropout 0.3, L2 0.01, linear output |
| GRU | Same structure with GRU cells |
| Transformer (TRF) | Dense projection to 64 dims + sinusoidal positional encoding, 2 post-norm encoder blocks (4 heads, FF 256), global average pooling, linear output |

### Project layout

```
predictive_maintenance/
├── configs/config.yaml       # paths, preprocessing and training hyperparameters
├── src/optimendix/           # the Python package
│   ├── config.py             #   typed config loader
│   ├── data.py               #   C-MAPSS file loading
│   ├── preprocessing.py      #   regimes, scaling, windowing
│   ├── models.py             #   LSTM / GRU / Transformer builders
│   ├── training.py           #   train + evaluate + write results
│   ├── inference.py          #   model discovery and CSV/PDF input parsing
│   ├── metrics.py            #   MAE / RMSE / R², health status
│   ├── plotting.py           #   result plots
│   └── callbacks.py          #   per-epoch metrics logger
├── app/                      # Flask dashboard (templates, static assets, routes)
├── scripts/
│   ├── train.py              # train and benchmark all models
│   └── check_models.py       # load each saved model and run a prediction (see Known limitations)
├── saved_models/FD00x/       # trained models (committed)
├── results/                  # metrics and plots from the last training run (committed)
├── data/                     # C-MAPSS text files (not committed, see data/README.md)
├── docs/screenshots/
└── tests/                    # pytest suite (no dataset needed)
```

## Setup

Requires **Python 3.11**. Dependencies are pinned in `requirements.txt` (TensorFlow 2.16.2).

```bash
git clone https://github.com/VaibhavSaxena10/predictive_maintenance.git
cd predictive_maintenance

python -m venv venv
# Windows: venv\Scripts\activate    macOS/Linux: source venv/bin/activate

pip install -r requirements.txt
pip install -e .
```

For development (tests, linting) install `requirements-dev.txt` instead of `requirements.txt`.

## Getting the dataset

The NASA C-MAPSS data is not included in this repository.

1. Download **"Turbofan Engine Degradation Simulation"** (entry 6) from the
   [NASA Prognostics Center of Excellence data set repository](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/).
2. Extract the archive and copy the `train_FD00x.txt`, `test_FD00x.txt` and
   `RUL_FD00x.txt` files into `data/`.

[data/README.md](data/README.md) has the exact file layout and a description of each subset.

## Training

```bash
python scripts/train.py
```

This trains any model missing from `saved_models/`, evaluates every model and
writes the results to `results/`. The trained models are committed, so on a
fresh clone this command **only evaluates them**. To retrain from scratch,
write to a new folder:

```bash
python scripts/train.py --output-dir runs/full
```

Useful options:

| Option | Effect |
|--------|--------|
| `--datasets FD001 FD003` | run only some subsets |
| `--epochs 5` | override the number of epochs |
| `--max-engines 10` | use only the first N engines per subset (quick check) |
| `--output-dir DIR` | write models to `DIR/saved_models` and results to `DIR/results` |
| `--config PATH` | use a different YAML config |

For example, a quick smoke test:
`python scripts/train.py --datasets FD001 --epochs 1 --max-engines 5 --output-dir tmp/smoke`.

All other settings (sensors, window length, RUL cap, model sizes, learning
rate, health thresholds) are in [configs/config.yaml](configs/config.yaml).

## Running the dashboard

```bash
python -m app            # http://127.0.0.1:5000
python -m app --port 8000 --debug
```

1. Pick a model, e.g. `FD001_lstm`.
2. Pick an input source:
   - **Dataset**: the first 30 cycles of the matching `data/test_FD00x.txt`.
   - **Random**: random values in [0, 1).
   - **CSV**: a file without a header, with at least 30 rows × 14 columns, or
     at least 420 values in any layout.
   - **PDF**: a PDF whose text contains at least 420 numbers.
3. The result page shows the predicted RUL in cycles, with a status:
   above 80 is **Healthy**, above 40 is **Moderate**, otherwise **Critical**.

Models are loaded on first use and then cached.

## Results

Results of the committed models, measured on the 20% validation windows
(`results/all_datasets_comparison.csv`). RUL is in cycles, capped at 125.
Lower MAE and RMSE are better; higher R² is better.

| Dataset | Model | MAE | RMSE | R² |
|---------|-------|----:|-----:|---:|
| FD001 | LSTM | **5.94** | **8.54** | **0.958** |
| FD001 | GRU | 7.47 | 10.67 | 0.934 |
| FD001 | TRF | 9.02 | 12.78 | 0.906 |
| FD002 | LSTM | **5.37** | **7.50** | **0.968** |
| FD002 | GRU | 5.97 | 8.13 | 0.962 |
| FD002 | TRF | 10.73 | 14.89 | 0.872 |
| FD003 | LSTM | **6.80** | **10.42** | **0.936** |
| FD003 | GRU | 6.97 | 10.46 | 0.935 |
| FD003 | TRF | 7.82 | 11.82 | 0.917 |
| FD004 | LSTM | 8.57 | 13.35 | 0.897 |
| FD004 | GRU | **7.77** | **12.15** | **0.915** |
| FD004 | TRF | 9.11 | 14.04 | 0.886 |

> **These numbers are optimistic** and cannot be compared with published
> C-MAPSS benchmarks, which use the official test set. The split is random
> over overlapping windows, so the same engines appear in both training and
> validation (see [Known limitations](#known-limitations)).

![MAE and RMSE by model and dataset](results/summary_mae_rmse_comparison.png)

Per-dataset training curves and predicted-vs-actual plots are in `results/FD00x/`.

## Screenshots

| Dashboard (dark) | Dashboard (light) | Prediction result |
|---|---|---|
| ![Dashboard, dark mode](docs/screenshots/dashboard_dark.png) | ![Dashboard, light mode](docs/screenshots/dashboard_light.png) | ![Prediction result](docs/screenshots/result_dark.png) |

## Testing

```bash
pip install -r requirements-dev.txt
pip install -e .
pytest           # unit, model, training and Flask route tests (no dataset needed)
ruff check .
black --check .
```

GitHub Actions runs the same checks on every push and pull request
(`.github/workflows/ci.yml`).

## Known limitations

These issues are known and documented, and are deliberately left unfixed in this version:

1. **The dashboard sends unscaled values to the models.** The models are
   trained on MinMax-scaled sensors, but the fitted scalers are not saved,
   so the app passes raw readings (dataset, CSV and PDF inputs) straight to
   the model. Its predictions are therefore not reliable RUL estimates and
   can even be negative. Fixing this means saving the scalers (and, for
   FD002/FD004, the KMeans regime model) during training and applying them
   in the app.
2. **`scripts/check_models.py` fails on every model.** It builds random input
   of shape `(1, 10, 21)`, but the models expect `(1, 30, 14)`, so each model
   reports a shape error.
3. **Optimistic evaluation.** The scaler is fit on all training data before
   the split, and the 80/20 split is random over overlapping windows, so
   neighbouring windows from the same engine land in both sets. The official
   `test_FD00x.txt` / `RUL_FD00x.txt` files are not used for evaluation.
   Splitting by engine and scoring on the official test set would give
   numbers that can be compared with the literature.

## Credits

- **Author:** Vaibhav Saxena (final-year B.Tech capstone)
- **Mentor:** Ms. Rashika Bangroo
- **Data:** A. Saxena and K. Goebel (2008), "Turbofan Engine Degradation
  Simulation Data Set", NASA Prognostics Data Repository, NASA Ames Research
  Center, Moffett Field, CA. See also A. Saxena, K. Goebel, D. Simon and N. Eklund,
  "Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation", PHM 2008.

The name *OptiMendix* blends "optimal" with "mend": using data to find the right time to repair.
