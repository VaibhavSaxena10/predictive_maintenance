import os
import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import load_model
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

from optimendix.config import load_config
from optimendix.data import load_cmapss_train_adv
from optimendix.preprocessing import build_sequences
from optimendix.models import MODEL_REGISTRY, build_model
from optimendix.metrics import regression_metrics
from optimendix.callbacks import LiveAccuracyTrackerCSV
from optimendix.plotting import (
    save_plot, plot_training_curves, plot_training_curves_from_csv,
    plot_model_rul_comparison, plot_summary
)


def run_benchmark(cfg=None, max_engines=None):
    cfg = cfg or load_config()
    model_dir, results_dir = cfg.paths.model_dir, cfg.paths.results_dir
    train_cfg = cfg.training
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    all_results = []
    all_preds_dict = {}
    lr_scheduler = ReduceLROnPlateau(monitor='val_loss', factor=train_cfg.lr_reduce_factor,
                                     patience=train_cfg.lr_reduce_patience, verbose=1)

    for ds in cfg.data.datasets:
        print(f"\n[>>] Processing Dataset: {ds}")
        file_path = os.path.join(cfg.paths.data_dir, f"train_{ds}.txt")
        if not os.path.exists(file_path):
            print(f"[X] {file_path} not found. Skipping.")
            continue

        df = load_cmapss_train_adv(file_path, max_rul=cfg.data.max_rul)
        if max_engines is not None:
            df = df[df['engine_id'] <= max_engines]

        X, y, _ = build_sequences(df, ds, cfg.data, random_state=train_cfg.random_state)

        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=train_cfg.val_size, random_state=train_cfg.random_state
        )

        ds_model_dir = os.path.join(model_dir, ds)
        ds_result_dir = os.path.join(results_dir, ds)
        os.makedirs(ds_model_dir, exist_ok=True)
        os.makedirs(ds_result_dir, exist_ok=True)

        labels = {key: spec.label for key, spec in MODEL_REGISTRY.items()}
        paths = {key: os.path.join(ds_model_dir, spec.filename)
                 for key, spec in MODEL_REGISTRY.items()}

        models = {}
        for key, path in paths.items():
            name = labels[key]
            if os.path.exists(path):
                print(f"[LOAD] Loading {name} model for {ds}")
                models[key] = load_model(path, compile=False)
                models[key].compile(optimizer='adam', loss='mse', metrics=['mae'])
                csv_file = os.path.join(ds_result_dir, f"{name}_live_metrics_{ds}.csv")
                if os.path.exists(csv_file):
                    plot_training_curves_from_csv(csv_file, name, ds, ds_result_dir)
            else:
                print(f"[BUILD] Building new {name} model for {ds}")
                models[key] = build_model(key, (X.shape[1], X.shape[2]), cfg.model)

        for key, model in models.items():
            name = labels[key]
            if not os.path.exists(paths[key]):
                print(f"[TRAIN] Training {name} on {ds} ...")
                cb = EarlyStopping(monitor='val_loss', patience=train_cfg.early_stopping_patience,
                                   restore_best_weights=True)
                csv_tracker_path = os.path.join(ds_result_dir, f"{name}_live_metrics_{ds}.csv")
                history = model.fit(
                    X_train, y_train,
                    validation_data=(X_val, y_val),
                    epochs=train_cfg.epochs,
                    batch_size=train_cfg.batch_size,
                    callbacks=[cb, LiveAccuracyTrackerCSV(csv_tracker_path), lr_scheduler],
                    verbose=0
                )
                model.save(paths[key])
                print(f"[SAVED] Saved {name} model to {paths[key]}")
                plot_training_curves(history.history, name, ds, ds_result_dir)

        preds = {}
        for key, model in models.items():
            name = labels[key]
            print(f"[EVAL] Evaluating {name} on {ds} ...")
            y_pred = model.predict(X_val, batch_size=train_cfg.batch_size)
            preds[name] = y_pred.flatten()
            scores = regression_metrics(y_val, y_pred)
            mae, rmse, r2 = scores['MAE'], scores['RMSE'], scores['R2']
            all_results.append([ds, name, mae, rmse, r2])
            print(f"[RESULT] {name} Results -> MAE: {mae:.3f} | RMSE: {rmse:.3f} | R2: {r2:.3f}")
        all_preds_dict[ds] = preds

        plot_path = os.path.join(ds_result_dir, f"rul_comparison_{ds}.png")
        save_plot(y_val, preds, plot_path)
        print(f"[PLOT] Saved RUL comparison plot -> {plot_path}")

    results_df = pd.DataFrame(all_results, columns=['Dataset', 'Model', 'MAE', 'RMSE', 'R2'])
    csv_out = os.path.join(results_dir, "all_datasets_comparison.csv")
    results_df.to_csv(csv_out, index=False)
    print(f"\n[DONE] All done! Consolidated results saved -> {csv_out}")

    summary_plot_path = os.path.join(results_dir, "summary_mae_rmse_comparison.png")
    plot_summary(results_df, summary_plot_path)

    rul_comp_path = os.path.join(results_dir, "model_rul_comparison.png")
    plot_model_rul_comparison(all_preds_dict, rul_comp_path)
